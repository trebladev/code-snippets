#!/usr/bin/env python3
"""
Profile Qwen4-35B-A3B-FP8 routed experts per decode step across batch sizes
[1, 8, 16, 32, 64, 128, 256] using vLLM's --enable-return-routed-experts flag,
and estimate HBM decode memory bandwidth pressure on NVIDIA H100 (3.35 TB/s).
"""

import asyncio
import base64
import io
import json
import os
import signal
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import aiohttp
import numpy as np
from PIL import Image

VENV_BIN = Path("/root/vllm_test/.venv/bin")
VLLM_BIN = str(VENV_BIN / "vllm")
MODEL_PATH = Path("/root/vllm_test/models/Qwen4-35B-A3B-FP8")
RESULTS_DIR = Path("/root/vllm_test/bench_results/Qwen4-35B-A3B-FP8")

HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"

BATCH_SIZES = [1, 8, 16, 32, 64, 128, 256]
DECODE_TOKENS = 128
H100_HBM_BW_GBS = 3350.0  # H100 SXM5 HBM3 theoretical peak 3.35 TB/s

DIVERSE_PROMPTS = [
    "Describe the colors, geometric structure, and texture patterns in this image in detail, then analyze how a computer vision pipeline would segment it.",
    "Write a thorough technical essay comparing linear attention, sparse attention, and mixture-of-experts architectures for long-context multimodal LLMs.",
    "Imagine this image is a satellite map of an alien terrain. Draft a scientific mission log describing the topography, atmosphere, and rover navigation plan.",
    "Explain step-by-step how GPU HBM3 memory bandwidth, tensor core FLOPs, and arithmetic intensity determine LLM prefill versus decode latency.",
    "Compose a detailed culinary recipe and food chemistry breakdown for making authentic hand-pulled noodles from scratch, including hydration ratios.",
    "Provide a comprehensive code review checklist for distributed Rust and C++ systems covering lock-free queues, memory ordering, and tail latency.",
    "Analyze the economic trade-offs between FP8, NVFP4, and BF16 quantization for serving sparse MoE models at batch sizes from 1 to 64.",
    "Tell a gripping short story about an astronomer stationed at a deep-space radio observatory who detects a repeating prime-number pulse.",
    "Summarize the mathematical foundations of state-space models, gated delta rules, and recurrent KV state compression in modern sequence modeling.",
    "Design a complete cloud-native observability architecture using OpenTelemetry, Prometheus, and distributed tracing for high-throughput inference clusters.",
    "Explain the history and engineering challenges of extreme ultraviolet lithography, pellicles, and high-NA optics in sub-2nm semiconductor manufacturing.",
    "Create a structured 30-day study curriculum for mastering CUDA kernel optimization, shared memory bank conflicts, warp specialization, and TMA.",
    "Discuss the biology of deep-sea hydrothermal vent ecosystems, chemosynthesis, and how extremophiles adapt their enzymes to extreme pressure.",
    "Write a detailed comparative analysis of container runtimes, Linux namespaces, cgroups v2, and GPU device plugins in Kubernetes.",
    "Explain how modern video codecs like AV1 and H.265 perform motion estimation, transform coding, and entropy coding to compress 1080p streams.",
    "Draft a thorough architectural design document for an offline-first collaborative text editor using CRDTs and differential synchronization.",
]


def inspect_model_weight_bytes() -> dict:
    """Read safetensors JSON headers (zero GPU memory) to get exact weight byte sizes."""
    DTYPE_BYTES = {
        "F64": 8, "I64": 8, "U64": 8,
        "F32": 4, "I32": 4, "U32": 4,
        "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
        "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1,
    }
    config = json.loads((MODEL_PATH / "config.json").read_text())
    tc = config.get("text_config", config)
    num_layers = tc["num_hidden_layers"]
    num_experts = tc["num_experts"]
    top_k = tc["num_experts_per_tok"]

    total_routed_expert_bytes = 0
    total_dense_decode_bytes = 0
    total_vision_bytes = 0
    total_ngram_bytes = 0
    total_mtp_bytes = 0
    total_embed_bytes = 0

    for sf in sorted(MODEL_PATH.glob("*.safetensors")):
        with open(sf, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = meta["shape"]
            nbytes = int(np.prod(shape)) * DTYPE_BYTES.get(dtype, 2)
            low = name.lower()
            if "visual" in low or "vision" in low:
                total_vision_bytes += nbytes
            elif "mtp" in low:
                total_mtp_bytes += nbytes
            elif "ngram" in low or "ple" in low:
                total_ngram_bytes += nbytes
            elif "embed_tokens" in low:
                total_embed_bytes += nbytes
            elif ".experts." in low and "shared_expert" not in low:
                total_routed_expert_bytes += nbytes
            else:
                total_dense_decode_bytes += nbytes

    bytes_per_single_expert = total_routed_expert_bytes / (num_layers * num_experts)
    return {
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "total_routed_expert_bytes": total_routed_expert_bytes,
        "bytes_per_single_expert": bytes_per_single_expert,
        "total_dense_decode_bytes": total_dense_decode_bytes,
        "total_embed_bytes": total_embed_bytes,
        "total_vision_bytes": total_vision_bytes,
        "total_ngram_bytes": total_ngram_bytes,
        "total_mtp_bytes": total_mtp_bytes,
    }


def make_varied_720p_jpeg_b64(idx: int) -> str:
    """Create a varied 720p image with structured gradients + noise so each request is distinct."""
    rng = np.random.default_rng(1000 + idx)
    h, w = 720, 1280
    yy = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    c0 = (np.sin(xx / (20 + (idx % 17) * 5)) * 127 + 128).astype(np.uint8)
    c1 = (np.cos(yy / (15 + (idx % 13) * 4)) * 127 + 128).astype(np.uint8)
    c2 = ((xx + yy + idx * 19) % 256).astype(np.uint8)
    img = np.stack([
        np.broadcast_to(c0, (h, w)),
        np.broadcast_to(c1, (h, w)),
        c2,
    ], axis=-1).copy()
    noise = rng.integers(0, 32, size=(h, w, 3), dtype=np.uint8)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def wait_for_health(proc: subprocess.Popen, log_path: Path, timeout_s: int = 1800) -> None:
    start = time.time()
    url = f"{BASE_URL}/health"
    while time.time() - start < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace").splitlines()[-60:]
            raise RuntimeError(
                f"vllm serve exited prematurely with code {proc.returncode}.\n"
                + "\n".join(tail)
            )
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    print(f"[SERVER] Ready in {time.time() - start:.1f}s", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(2)
    raise TimeoutError("Server startup timed out")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    for _ in range(30):
        if not is_port_open(HOST, PORT):
            break
        time.sleep(1)
    time.sleep(3)


def start_server() -> tuple[subprocess.Popen, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "routed_experts_server.log"
    cmd = [
        VLLM_BIN,
        "serve",
        str(MODEL_PATH),
        "--host", HOST,
        "--port", str(PORT),
        "--tensor-parallel-size", "1",
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--mm-processor-cache-gb", "0",
        "--max-model-len", "8192",
        "--max-num-seqs", "256",
        "--gpu-memory-utilization", "0.90",
        "--disable-log-requests",
        "--disable-flashinfer-autotune",
        "--kv-cache-dtype", "nvfp4",
        "--attention-config.indexer_kv_dtype", "fp8",
        "--enable-return-routed-experts",
    ]
    env = os.environ.copy()
    env["PATH"] = f"{VENV_BIN}:{env.get('PATH', '')}"
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = "1800"
    print(f"[SERVER] Launching Qwen4 with --enable-return-routed-experts", flush=True)
    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, start_new_session=True
    )
    wait_for_health(proc, log_path)
    return proc, log_path


async def send_one(session: aiohttp.ClientSession, idx: int, img_url: str) -> dict:
    prompt_text = (
        DIVERSE_PROMPTS[idx % len(DIVERSE_PROMPTS)]
        + f" (Sample #{idx}, please give a rich, detailed multi-paragraph response.)"
    )
    payload = {
        "model": str(MODEL_PATH),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ],
        "max_tokens": DECODE_TOKENS,
        "ignore_eos": True,
        "temperature": 0.7,
        "top_p": 0.8,
        "seed": 42 + idx,
    }
    async with session.post(f"{BASE_URL}/v1/chat/completions", json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"HTTP {resp.status}: {body[:500]}")
        return await resp.json()


async def run_batch(batch_size: int, images: list[str], weight_info: dict) -> dict:
    timeout = aiohttp.ClientTimeout(total=1200)
    connector = aiohttp.TCPConnector(limit=batch_size + 32)
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = [send_one(session, i, images[i]) for i in range(batch_size)]
        responses = await asyncio.gather(*tasks)
    wall = time.time() - t0

    decode_arrays = []
    shapes_seen = set()
    for r in responses:
        choice = r["choices"][0]
        b64 = choice.get("routed_experts")
        if not b64:
            raise RuntimeError("routed_experts missing from response!")
        arr = np.load(io.BytesIO(base64.b64decode(b64)))
        shapes_seen.add(arr.shape)
        comp_tokens = r["usage"]["completion_tokens"]
        # arr has shape (prompt_tokens + completion_tokens - 1, num_layers, top_k)
        # The last (comp_tokens - 1) rows are the decode steps!
        dec_steps = max(1, comp_tokens - 1)
        decode_arrays.append(arr[-dec_steps:])

    min_steps = min(a.shape[0] for a in decode_arrays)
    # Stack into shape: (B, min_steps, num_layers, top_k)
    stacked = np.stack([a[:min_steps] for a in decode_arrays], axis=0)
    B, T, L, K = stacked.shape
    num_experts = weight_info["num_experts"]

    # Unique experts per (step, layer) across the B concurrent requests
    # Reshape to (T, L, B*K)
    per_step_layer = stacked.transpose(1, 2, 0, 3).reshape(T, L, B * K)
    unique_counts = np.empty((T, L), dtype=np.int32)
    for t in range(T):
        for l in range(L):
            unique_counts[t, l] = np.unique(per_step_layer[t, l]).size

    mean_uniq = float(unique_counts.mean())
    std_uniq = float(unique_counts.std())
    p50_uniq = float(np.percentile(unique_counts, 50))
    p90_uniq = float(np.percentile(unique_counts, 90))
    p99_uniq = float(np.percentile(unique_counts, 99))
    max_uniq = int(unique_counts.max())
    min_uniq = int(unique_counts.min())
    per_layer_mean = [float(x) for x in unique_counts.mean(axis=0)]

    # Theoretical uniform occupancy: E * (1 - (1 - K/E)^B)
    uniform_expected = num_experts * (1.0 - (1.0 - K / num_experts) ** B)

    # Bandwidth estimation per decode step (weights only; KV cache is nvfp4 & small at 1-2k ctx)
    active_expert_bytes = mean_uniq * L * weight_info["bytes_per_single_expert"]
    dense_bytes = weight_info["total_dense_decode_bytes"]
    total_weight_bytes_per_step = active_expert_bytes + dense_bytes
    total_weight_gb_per_step = total_weight_bytes_per_step / 1e9
    active_expert_gb_per_step = active_expert_bytes / 1e9
    dense_gb_per_step = dense_bytes / 1e9
    # Theoretical HBM-bound step latency (ms) and max per-request / system decode TPS at 100% HBM BW
    min_step_ms_at_peak_bw = (total_weight_gb_per_step / H100_HBM_BW_GBS) * 1000.0
    max_req_tps_at_peak_bw = 1000.0 / min_step_ms_at_peak_bw
    max_sys_tps_at_peak_bw = max_req_tps_at_peak_bw * B

    result = {
        "batch_size": B,
        "decode_steps_measured": T,
        "num_layers": L,
        "top_k": K,
        "num_experts": num_experts,
        "wall_s": wall,
        "mean_unique_experts_per_layer": mean_uniq,
        "std_unique_experts_per_layer": std_uniq,
        "p50_unique_experts_per_layer": p50_uniq,
        "p90_unique_experts_per_layer": p90_uniq,
        "p99_unique_experts_per_layer": p99_uniq,
        "min_unique_experts_per_layer": min_uniq,
        "max_unique_experts_per_layer": max_uniq,
        "activation_ratio_pct": (mean_uniq / num_experts) * 100.0,
        "uniform_random_expected_experts": uniform_expected,
        "per_layer_mean_unique_experts": per_layer_mean,
        "active_expert_weight_gb_per_step": active_expert_gb_per_step,
        "dense_weight_gb_per_step": dense_gb_per_step,
        "total_weight_gb_per_step": total_weight_gb_per_step,
        "min_step_ms_at_h100_peak_bw": min_step_ms_at_peak_bw,
        "roofline_req_tps_h100": max_req_tps_at_peak_bw,
        "roofline_sys_tps_h100": max_sys_tps_at_peak_bw,
    }
    print(
        f"[EXPERTS] bs={B:2d} | steps={T} layers={L} | "
        f"uniq/layer={mean_uniq:6.2f}/{num_experts} ({result['activation_ratio_pct']:5.1f}%, "
        f"p50={p50_uniq:5.1f} p90={p90_uniq:5.1f} max={max_uniq:3d}, uniform={uniform_expected:5.1f}) | "
        f"WeightRead/step={total_weight_gb_per_step:5.2f}GB (MoE={active_expert_gb_per_step:5.2f}GB + Dense={dense_gb_per_step:4.2f}GB) | "
        f"Roofline(3.35TB/s): {min_step_ms_at_peak_bw:4.2f}ms/step ({max_req_tps_at_peak_bw:5.1f} req_tps, {max_sys_tps_at_peak_bw:7.1f} sys_tps)",
        flush=True,
    )
    return result


def main() -> None:
    weight_info = inspect_model_weight_bytes()
    print("[WEIGHTS]", json.dumps({
        k: round(v / 1e9, 3) if "bytes" in k and "single" not in k else (round(v / 1e6, 3) if "single" in k else v)
        for k, v in weight_info.items()
    }, indent=2), flush=True)

    print(f"[PREP] Generating {max(BATCH_SIZES)} varied 720p JPEG images...", flush=True)
    images = [make_varied_720p_jpeg_b64(i) for i in range(max(BATCH_SIZES))]

    proc = None
    try:
        proc, _ = start_server()
        # Warmup
        asyncio.run(run_batch(1, images, weight_info))

        results = []
        for bs in BATCH_SIZES:
            res = asyncio.run(run_batch(bs, images, weight_info))
            results.append(res)

        out_path = RESULTS_DIR / "routed_experts_profile.json"
        out_path.write_text(json.dumps({
            "model": str(MODEL_PATH),
            "decode_tokens": DECODE_TOKENS,
            "h100_hbm_bw_gbs": H100_HBM_BW_GBS,
            "weight_info": weight_info,
            "batches": results,
        }, indent=2))
        print(f"[SAVED] {out_path}", flush=True)
    finally:
        stop_server(proc)


if __name__ == "__main__":
    main()
