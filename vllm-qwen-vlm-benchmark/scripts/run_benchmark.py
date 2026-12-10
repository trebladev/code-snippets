#!/usr/bin/env python3
"""
Multimodal vLLM benchmark runner for:
  - Qwen3.5-4B
  - Qwen3.8-27B-FP8
  - Qwen4-35B-A3B-FP8

Workload matrix:
  - Input: 720p (1280x720) + 256 text tokens, 1080p (1920x1080) + 256 text tokens
  - Output: 128, 256, 512, 1024 tokens (--ignore-eos)
  - Batch (max concurrency / burst size): 1, 8, 16, 32, 64, 128, 256
  - Prefix caching disabled, MTP disabled, single-GPU H100 (TP=1)
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VENV_BIN = Path("/root/vllm_test/.venv/bin")
VLLM_BIN = str(VENV_BIN / "vllm")
MODELS_DIR = Path("/root/vllm_test/models")
RESULTS_DIR = Path("/root/vllm_test/bench_results")

HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"

MODEL_CONFIGS = {
    "Qwen3.5-4B": {
        "path": str(MODELS_DIR / "Qwen3.5-4B"),
        "extra_serve_args": [],
        "extra_env": {},
    },
    "Qwen3.8-27B-FP8": {
        "path": str(MODELS_DIR / "Qwen3.8-27B-FP8"),
        "extra_serve_args": [],
        "extra_env": {},
    },
    "Qwen4-35B-A3B-FP8": {
        "path": str(MODELS_DIR / "Qwen4-35B-A3B-FP8"),
        "extra_serve_args": [
            "--disable-flashinfer-autotune",
            "--kv-cache-dtype",
            "nvfp4",
            "--attention-config.indexer_kv_dtype",
            "fp8",
        ],
        "extra_env": {
            "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
        },
    },
}

RESOLUTIONS = [
    ("720p", 720, 1280),
    ("1080p", 1080, 1920),
]
PROMPT_LEN = 256
OUTPUT_LENS = [128, 256, 512, 1024]
BATCH_SIZES = [1, 8, 16, 32, 64, 128, 256]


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
                    elapsed = time.time() - start
                    print(f"[SERVER] Ready in {elapsed:.1f}s", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vllm serve did not become healthy within {timeout_s}s")


def stop_server(proc: subprocess.Popen) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    # Wait for port to be released and GPU memory to clear
    for _ in range(30):
        if not is_port_open(HOST, PORT):
            break
        time.sleep(1)
    time.sleep(3)


def start_server(model_name: str, gpu_mem_util: float = 0.90) -> tuple[subprocess.Popen, Path]:
    cfg = MODEL_CONFIGS[model_name]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"{model_name}_server.log"

    cmd = [
        VLLM_BIN,
        "serve",
        cfg["path"],
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        "1",
        "--trust-remote-code",
        "--disable-prefix-caching",
        "--mm-processor-cache-gb",
        "0",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "256",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--disable-log-requests",
        *cfg["extra_serve_args"],
    ]

    env = os.environ.copy()
    env["PATH"] = f"{VENV_BIN}:{env.get('PATH', '')}"
    env.update(cfg["extra_env"])

    print(f"\n[SERVER] Launching {model_name}: {' '.join(cmd)}", flush=True)
    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    wait_for_health(proc, log_path)
    return proc, log_path


def run_bench_case(
    model_name: str,
    res_label: str,
    height: int,
    width: int,
    out_len: int,
    batch_size: int,
    seed: int,
    save_result: bool = True,
) -> dict | None:
    cfg = MODEL_CONFIGS[model_name]
    out_dir = RESULTS_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{res_label}_out{out_len}_bs{batch_size}.json"
    result_path = out_dir / filename

    if save_result and result_path.exists():
        try:
            existing = json.loads(result_path.read_text())
            if existing.get("completed") == batch_size and existing.get("failed", 0) == 0:
                print(
                    f"[SKIP] {model_name} | {res_label} | out={out_len} | bs={batch_size} (already completed)",
                    flush=True,
                )
                return existing
        except Exception:
            pass

    bucket_cfg = f"{{({height}, {width}, 1): 1.0}}"
    cmd = [
        VLLM_BIN,
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        BASE_URL,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        cfg["path"],
        "--trust-remote-code",
        "--dataset-name",
        "random-mm",
        "--random-input-len",
        str(PROMPT_LEN),
        "--random-output-len",
        str(out_len),
        "--random-range-ratio",
        "0.0",
        "--random-mm-base-items-per-request",
        "1",
        "--random-mm-num-mm-items-range-ratio",
        "0.0",
        "--random-mm-bucket-config",
        bucket_cfg,
        "--ignore-eos",
        "--request-rate",
        "inf",
        "--max-concurrency",
        str(batch_size),
        "--num-prompts",
        str(batch_size),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,90,99",
        "--seed",
        str(seed),
    ]
    if save_result:
        cmd.extend([
            "--save-result",
            "--result-dir",
            str(out_dir),
            "--result-filename",
            filename,
        ])

    env = os.environ.copy()
    env["PATH"] = f"{VENV_BIN}:{env.get('PATH', '')}"

    t0 = time.time()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if res.returncode != 0:
        print(
            f"[ERROR] {model_name} | {res_label} | out={out_len} | bs={batch_size} failed (rc={res.returncode}):\n"
            + res.stdout[-1500:]
            + "\n"
            + res.stderr[-1500:],
            flush=True,
        )
        return None

    if not save_result:
        print(f"[WARMUP] {model_name} | {res_label} done in {dt:.1f}s", flush=True)
        return None

    data = json.loads(result_path.read_text())
    ttft_mean = data.get("mean_ttft_ms", 0.0)
    ttft_p99 = data.get("p99_ttft_ms", 0.0)
    tpot_mean = data.get("mean_tpot_ms", 0.0)
    per_req_tps = (1000.0 / tpot_mean) if tpot_mean > 0 else 0.0
    out_tps = data.get("output_throughput", 0.0)
    e2e_mean = data.get("mean_e2el_ms", 0.0) / 1000.0
    e2e_p99 = data.get("p99_e2el_ms", 0.0) / 1000.0
    completed = data.get("completed", 0)
    failed = data.get("failed", 0)
    avg_in = (data.get("total_input_tokens", 0) / completed) if completed else 0
    avg_out = (data.get("total_output_tokens", 0) / completed) if completed else 0

    print(
        f"[DONE] {model_name:18s} | {res_label:5s} | out={out_len:4d} | bs={batch_size:2d} | "
        f"ok={completed}/{batch_size} fail={failed} | in_tok={avg_in:.0f} out_tok={avg_out:.0f} | "
        f"TTFT={ttft_mean:7.1f}ms (p99 {ttft_p99:7.1f}) | "
        f"SysTPS={out_tps:7.1f} | ReqTPS={per_req_tps:5.1f} | "
        f"E2E={e2e_mean:6.2f}s (p99 {e2e_p99:6.2f}s) | wall={dt:.1f}s",
        flush=True,
    )
    return data


def benchmark_model(model_name: str, smoke: bool = False) -> None:
    proc = None
    try:
        proc, _ = start_server(model_name)
        # Warmup both resolutions
        run_bench_case(model_name, "720p", 720, 1280, 16, 1, seed=9001, save_result=False)
        if not smoke:
            run_bench_case(model_name, "1080p", 1080, 1920, 16, 1, seed=9002, save_result=False)

        if smoke:
            run_bench_case(model_name, "720p", 720, 1280, 128, 1, seed=1001, save_result=True)
            return

        seed = 100
        for res_label, h, w in RESOLUTIONS:
            for out_len in OUTPUT_LENS:
                for bs in BATCH_SIZES:
                    seed += 1
                    run_bench_case(model_name, res_label, h, w, out_len, bs, seed=seed, save_result=True)
    finally:
        stop_server(proc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=list(MODEL_CONFIGS.keys()),
        help="Run benchmark for a specific model",
    )
    parser.add_argument("--all", action="store_true", help="Run all 3 models")
    parser.add_argument("--smoke", action="store_true", help="Run 1 quick test case only")
    args = parser.parse_args()

    if args.all:
        models = list(MODEL_CONFIGS.keys())
    elif args.model:
        models = [args.model]
    else:
        parser.error("Specify --model <name> or --all")

    for m in models:
        benchmark_model(m, smoke=args.smoke)


if __name__ == "__main__":
    main()
