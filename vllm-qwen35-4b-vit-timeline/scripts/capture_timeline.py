#!/usr/bin/env python3
"""
Timeline capture & ViT scheduling analysis script for:
  - Qwen3.5-4B
  - Qwen3.8-27B-FP8
  - Qwen4-35B-A3B-FP8

Designed to answer three concrete questions:
  1. When a concurrent burst arrives, how are ViT (mm_encoder) and LLM scheduled,
     what is their exact execution order on GPU, and is there any GPU overlap?
  2. How are Prefill (chunked prefill) and Decode interleaved step-by-step?
  3. How does the actual in-E2E ViT latency (per scheduled encoder batch & total)
     compare against standalone outside-of-server ViT benchmarks?

Outputs (under /root/vllm_test/timeline_results/):
  - <model>/traces/<case>*.pt.trace.json.gz   (Perfetto / Chrome trace files:
                                               both EngineCore GPU + APIServer CPU)
  - <model>/<case>_bench.json                 (vllm bench serve metrics)
  - <model>/<case>_iterations.json            (parsed per-step scheduler timeline)
  - <model>/<case>_trace_analysis.json        (parsed GPU ViT vs LLM spans & gaps)
  - <model>/standalone_vit.json               (standalone vLLM ViT batch sweep)
  - summary.json & summary.md                 (cross-model comparison report)

Usage examples:
  # Full run for all 3 models (default: 720p, bs=[16, 64], out=32)
  /root/vllm_test/.venv/bin/python3 capture_timeline.py --all

  # Single model, custom resolutions / batches / output length
  /root/vllm_test/.venv/bin/python3 capture_timeline.py \
      --model Qwen4-35B-A3B-FP8 --resolutions 720p 1080p --batches 8 16 64 --out-len 32

  # Only capture E2E timelines, or only run standalone ViT sweep, or re-analyze existing traces
  /root/vllm_test/.venv/bin/python3 capture_timeline.py --all --mode e2e
  /root/vllm_test/.venv/bin/python3 capture_timeline.py --all --mode vit
  /root/vllm_test/.venv/bin/python3 capture_timeline.py --all --mode analyze
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

VENV_BIN = Path("/root/vllm_test/.venv/bin")
VENV_PYTHON = str(VENV_BIN / "python3")
VLLM_BIN = str(VENV_BIN / "vllm")
MODELS_DIR = Path("/root/vllm_test/models")
RESULTS_DIR = Path("/root/vllm_test/timeline_results")

HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"

# Keep model serving flags identical to run_benchmark.py
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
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

RESOLUTION_MAP: dict[str, tuple[int, int]] = {
    "720p": (720, 1280),
    "1080p": (1080, 1920),
    "4k": (2160, 3840),
}

DEFAULT_RESOLUTIONS = ["720p", "1080p", "4k"]
DEFAULT_E2E_BATCHES = [16, 64, 128, 256]
DEFAULT_VIT_BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
DEFAULT_PROMPT_LEN = 256
DEFAULT_OUT_LEN = 32

# Matches vLLM v1 loggers.py _log_iteration output:
#   Engine 000: Iteration(12): 4 context requests, 5024 context tokens,
#   8 generation requests, 8 generation tokens, iteration elapsed time: 45.21 ms,
#   GPU KV cache usage: 3.1%, encoder inputs: 4, encoder output embeddings: 4000
ITERATION_LINE_RE = re.compile(
    r"(?:(?P<ts>\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+\[[^\]]+\]\s+)?"
    r"Engine\s+\d+:\s+Iteration\((?P<iter>\d+)\):\s+"
    r"(?P<ctx_reqs>\d+)\s+context requests,\s+"
    r"(?P<ctx_tokens>\d+)\s+context tokens,\s+"
    r"(?P<gen_reqs>\d+)\s+generation requests,\s+"
    r"(?P<gen_tokens>\d+)\s+generation tokens"
    r"(?:,\s+iteration elapsed time:\s+(?P<elapsed_ms>[0-9.]+)\s+ms)?"
    r"(?P<dummy>\s+\(dummy\))?,\s+"
    r"\w+\s+KV cache usage:\s+(?P<kv_pct>[0-9.]+)%"
    r"(?:,\s+encoder inputs:\s+(?P<enc_inputs>\d+),\s+"
    r"encoder output embeddings:\s+(?P<enc_embeds>\d+))?"
)

# Matches gpu_worker.py annotate_profile simple/detailed annotations:
#   execute_context_4(5024)_generation_8(8)
#   execute_5032_context_4(sq5024sk...)_generation_8(sq8sk...)
TRACE_STEP_RE = re.compile(
    r"^execute_(?:\d+_)?context_(?P<ctx_reqs>\d+)\((?:sq)?(?P<ctx_tokens>\d+)[^)]*\)"
    r"_generation_(?P<gen_reqs>\d+)\((?:sq)?(?P<gen_tokens>\d+)[^)]*\)$"
)


# ---------------------------------------------------------------------------
# Server lifecycle & HTTP helpers
# ---------------------------------------------------------------------------


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def post_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 600) -> int:
    data = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status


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
    raise TimeoutError(f"vllm serve did not become healthy within {timeout_s}s")


def stop_server(proc: subprocess.Popen | None) -> None:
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
    for _ in range(30):
        if not is_port_open(HOST, PORT):
            break
        time.sleep(1)
    time.sleep(3)


def start_server(
    model_name: str,
    trace_dir: Path,
    log_path: Path,
    gpu_mem_util: float = 0.90,
    max_model_len: int = 16384,
    max_num_seqs: int = 256,
    ignore_frontend: bool = False,
    record_shapes: bool = False,
) -> subprocess.Popen:
    cfg = MODEL_CONFIGS[model_name]
    trace_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    profiler_cfg = {
        "profiler": "torch",
        "torch_profiler_dir": str(trace_dir.resolve()),
        "torch_profiler_with_stack": True,
        "torch_profiler_record_shapes": record_shapes,
        "torch_profiler_use_gzip": True,
        "torch_profiler_dump_cuda_time_total": False,
        "detailed_trace_annotation": False,
        "ignore_frontend": ignore_frontend,
    }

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
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--disable-log-requests",
        "--enable-logging-iteration-details",
        "--profiler-config",
        json.dumps(profiler_cfg),
        *cfg["extra_serve_args"],
    ]

    env = os.environ.copy()
    env["PATH"] = f"{VENV_BIN}:{env.get('PATH', '')}"
    env.update(cfg["extra_env"])

    print(f"\n[SERVER] Launching {model_name}:\n  {' '.join(cmd)}", flush=True)
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    wait_for_health(proc, log_path)
    return proc


# ---------------------------------------------------------------------------
# E2E workload execution & profiler trace capture
# ---------------------------------------------------------------------------


def wait_for_trace_files(
    trace_dir: Path,
    before_files: set[Path],
    profile_prefix: str,
    expected_count: int = 2,
    timeout_s: float = 300.0,
) -> list[Path]:
    """Wait until newly written trace files for this case appear and stabilize in size."""
    deadline = time.time() + timeout_s
    last_sizes: dict[Path, int] = {}
    stable_ticks = 0

    while time.time() < deadline:
        current = {
            p
            for p in trace_dir.glob("*.json*")
            if p not in before_files or profile_prefix in p.name
        }
        new_files = sorted(p for p in current if p not in before_files)
        if len(new_files) >= expected_count:
            sizes = {p: p.stat().st_size for p in new_files if p.exists()}
            if sizes and sizes == last_sizes and all(sz > 0 for sz in sizes.values()):
                stable_ticks += 1
                if stable_ticks >= 3:
                    return new_files
            else:
                last_sizes = sizes
                stable_ticks = 0
        time.sleep(0.5)

    return sorted(p for p in trace_dir.glob("*.json*") if p not in before_files)


def run_bench_burst(
    model_name: str,
    height: int,
    width: int,
    prompt_len: int,
    out_len: int,
    batch_size: int,
    seed: int,
    result_dir: Path | None = None,
    result_filename: str | None = None,
) -> tuple[dict[str, Any] | None, float]:
    cfg = MODEL_CONFIGS[model_name]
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
        str(prompt_len),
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
    if result_dir is not None and result_filename is not None:
        result_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend([
            "--save-result",
            "--result-dir",
            str(result_dir),
            "--result-filename",
            result_filename,
        ])

    env = os.environ.copy()
    env["PATH"] = f"{VENV_BIN}:{env.get('PATH', '')}"

    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"vllm bench serve failed (rc={res.returncode}):\n"
            + res.stdout[-1500:]
            + "\n"
            + res.stderr[-1500:]
        )

    if result_dir is not None and result_filename is not None:
        return json.loads((result_dir / result_filename).read_text()), wall_s
    return None, wall_s


# ---------------------------------------------------------------------------
# Log & Chrome Trace analyzers
# ---------------------------------------------------------------------------


def classify_step(ctx_reqs: int, gen_reqs: int, enc_inputs: int) -> str:
    parts: list[str] = []
    if enc_inputs > 0:
        parts.append("ViT")
    if ctx_reqs > 0:
        parts.append("Prefill")
    if gen_reqs > 0:
        parts.append("Decode")
    return "+".join(parts) if parts else "Idle"


def parse_iteration_logs(log_text: str) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    for line in log_text.splitlines():
        m = ITERATION_LINE_RE.search(line)
        if not m:
            continue
        if m.group("dummy"):
            continue
        ctx_reqs = int(m.group("ctx_reqs"))
        ctx_tokens = int(m.group("ctx_tokens"))
        gen_reqs = int(m.group("gen_reqs"))
        gen_tokens = int(m.group("gen_tokens"))
        enc_inputs = int(m.group("enc_inputs")) if m.group("enc_inputs") else 0
        enc_embeds = int(m.group("enc_embeds")) if m.group("enc_embeds") else 0
        elapsed_ms = float(m.group("elapsed_ms")) if m.group("elapsed_ms") else None
        kv_pct = float(m.group("kv_pct"))

        if ctx_reqs == 0 and gen_reqs == 0 and enc_inputs == 0:
            continue

        steps.append(
            {
                "iteration": int(m.group("iter")),
                "phase": classify_step(ctx_reqs, gen_reqs, enc_inputs),
                "ctx_reqs": ctx_reqs,
                "ctx_tokens": ctx_tokens,
                "gen_reqs": gen_reqs,
                "gen_tokens": gen_tokens,
                "enc_inputs": enc_inputs,
                "enc_embeds": enc_embeds,
                "elapsed_ms": elapsed_ms,
                "kv_cache_pct": kv_pct,
            }
        )

    phase_counts: dict[str, int] = {}
    phase_elapsed_ms: dict[str, float] = {}
    enc_batch_sequence: list[int] = []
    for st in steps:
        ph = st["phase"]
        phase_counts[ph] = phase_counts.get(ph, 0) + 1
        if st["elapsed_ms"] is not None:
            phase_elapsed_ms[ph] = phase_elapsed_ms.get(ph, 0.0) + st["elapsed_ms"]
        if st["enc_inputs"] > 0:
            enc_batch_sequence.append(st["enc_inputs"])

    return {
        "num_steps": len(steps),
        "phase_counts": phase_counts,
        "phase_elapsed_ms": {k: round(v, 3) for k, v in phase_elapsed_ms.items()},
        "encoder_batch_sequence": enc_batch_sequence,
        "total_encoder_inputs": sum(enc_batch_sequence),
        "steps": steps,
    }


def _load_chrome_trace(trace_path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if trace_path.suffix == ".gz" else open
    with opener(trace_path, "rt", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("traceEvents", [])
    return []


def _is_vit_cpu_event(name: str) -> bool:
    return (
        "execute_mm_encoder" in name
        or "embed_multimodal" in name
        or "_process_image_input" in name
    )


def _merge_intervals(intervals: list[tuple[float, float]]) -> float:
    """Return union duration (in same units as input) of possibly overlapping intervals."""
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals)
    cur_s, cur_e = sorted_iv[0]
    total = 0.0
    for s, e in sorted_iv[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def analyze_worker_trace(
    trace_path: Path,
    iteration_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Parse a vLLM EngineCore PyTorch Chrome trace (.pt.trace.json.gz) to extract:
      - Each scheduler step's execute_context_X(Y)_generation_Z(W) CPU range
      - Within each step, the exact ViT (execute_mm_encoder / embed_multimodal)
        CPU range and all correlated GPU kernels (via cuda_runtime correlation ID)
      - The remaining LLM GPU kernels in the same step
      - Exact GPU gap/overlap between ViT end and LLM start (llm_gpu_start - vit_gpu_end)
    """
    events = _load_chrome_trace(trace_path)

    # 1. Index GPU kernel / gpu_memset / gpu_memcpy events by correlation ID
    gpu_by_corr: dict[int, list[tuple[float, float, str, Any]]] = {}
    gpu_streams: set[Any] = set()
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = ev.get("cat", "")
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        args = ev.get("args") or {}
        corr = args.get("correlation")
        if corr is None:
            continue
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        stream = args.get("stream", ev.get("tid"))
        if cat == "kernel":
            gpu_streams.add(stream)
        gpu_by_corr.setdefault(int(corr), []).append((ts, ts + dur, cat, stream))

    # 2. Collect step annotations, ViT CPU spans, and cuda_runtime launches
    step_spans: list[dict[str, Any]] = []
    vit_cpu_spans: list[tuple[Any, float, float, str]] = []
    runtime_launches: list[tuple[Any, float, float, int]] = []

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = ev.get("cat", "")
        name = ev.get("name", "")
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        tid = ev.get("tid")

        if cat in ("user_annotation", "cpu_op") and name.startswith("execute_"):
            m = TRACE_STEP_RE.match(name)
            if m:
                step_spans.append(
                    {
                        "name": name,
                        "tid": tid,
                        "cpu_start_us": ts,
                        "cpu_end_us": ts + dur,
                        "ctx_reqs": int(m.group("ctx_reqs")),
                        "ctx_tokens": int(m.group("ctx_tokens")),
                        "gen_reqs": int(m.group("gen_reqs")),
                        "gen_tokens": int(m.group("gen_tokens")),
                    }
                )
        elif cat == "python_function" and _is_vit_cpu_event(name):
            vit_cpu_spans.append((tid, ts, ts + dur, name))
        elif cat == "cuda_runtime":
            args = ev.get("args") or {}
            corr = args.get("correlation")
            if corr is not None and int(corr) in gpu_by_corr:
                runtime_launches.append((tid, ts, ts + dur, int(corr)))

    step_spans.sort(key=lambda x: x["cpu_start_us"])
    runtime_launches.sort(key=lambda x: x[1])

    # Keep only outermost ViT CPU spans per thread so nested calls don't double-count
    vit_cpu_spans.sort(key=lambda x: (str(x[0]), x[1], -(x[2] - x[1])))
    outer_vit_spans: list[tuple[Any, float, float, str]] = []
    for tid, s, e, name in vit_cpu_spans:
        if (
            outer_vit_spans
            and outer_vit_spans[-1][0] == tid
            and s >= outer_vit_spans[-1][1]
            and e <= outer_vit_spans[-1][2]
        ):
            continue
        outer_vit_spans.append((tid, s, e, name))

    # Build quick lookup from iteration_steps (aligned by matching (ctx_reqs, ctx_tokens, gen_reqs, gen_tokens))
    iter_queue = list(iteration_steps or [])
    iter_cursor = 0

    analyzed_steps: list[dict[str, Any]] = []
    t0_us = step_spans[0]["cpu_start_us"] if step_spans else 0.0

    # Sweep runtime_launches pointer per step
    launch_idx = 0
    n_launches = len(runtime_launches)

    for idx, st in enumerate(step_spans):
        s_tid = st["tid"]
        s_start = st["cpu_start_us"]
        s_end = st["cpu_end_us"]

        # Find ViT CPU spans enclosed in this step
        step_vit_spans = [
            (vs, ve, vname)
            for vtid, vs, ve, vname in outer_vit_spans
            if vtid == s_tid and vs >= s_start and ve <= s_end
        ]

        # Advance launch cursor to launches starting around or after s_start
        while launch_idx < n_launches and runtime_launches[launch_idx][1] < s_start:
            launch_idx += 1

        vit_gpu_kernels: list[tuple[float, float]] = []
        vit_gpu_all: list[tuple[float, float]] = []
        pre_vit_gpu_kernels: list[tuple[float, float]] = []
        llm_gpu_kernels: list[tuple[float, float]] = []
        vit_streams: set[Any] = set()
        llm_streams: set[Any] = set()

        vit_cpu_min = min((vs for vs, _, _ in step_vit_spans), default=None)
        vit_cpu_max = max((ve for _, ve, _ in step_vit_spans), default=None)

        k = launch_idx
        while k < n_launches and runtime_launches[k][1] <= s_end:
            ltid, ls, le, corr = runtime_launches[k]
            k += 1
            if ltid != s_tid:
                continue
            in_vit = any(vs <= ls and le <= ve for vs, ve, _ in step_vit_spans)
            before_vit = vit_cpu_min is not None and ls < vit_cpu_min
            for gs, ge, gcat, gstream in gpu_by_corr.get(corr, ()):
                if in_vit:
                    vit_gpu_all.append((gs, ge))
                    if gcat == "kernel":
                        vit_gpu_kernels.append((gs, ge))
                        vit_streams.add(gstream)
                elif before_vit:
                    if gcat == "kernel":
                        pre_vit_gpu_kernels.append((gs, ge))
                else:
                    if gcat == "kernel":
                        llm_gpu_kernels.append((gs, ge))
                        llm_streams.add(gstream)

        vit_gpu_start = min((x[0] for x in vit_gpu_kernels), default=None)
        vit_gpu_end = max((x[1] for x in vit_gpu_kernels), default=None)
        llm_gpu_start = min((x[0] for x in llm_gpu_kernels), default=None)
        llm_gpu_end = max((x[1] for x in llm_gpu_kernels), default=None)

        pre_vit_gpu_busy_ms = _merge_intervals(pre_vit_gpu_kernels) / 1000.0
        vit_gpu_busy_ms = _merge_intervals(vit_gpu_kernels) / 1000.0
        vit_gpu_with_memcpy_ms = _merge_intervals(vit_gpu_all) / 1000.0
        vit_gpu_span_ms = (
            (vit_gpu_end - vit_gpu_start) / 1000.0
            if vit_gpu_start is not None and vit_gpu_end is not None
            else 0.0
        )
        llm_gpu_busy_ms = _merge_intervals(llm_gpu_kernels) / 1000.0
        llm_gpu_span_ms = (
            (llm_gpu_end - llm_gpu_start) / 1000.0
            if llm_gpu_start is not None and llm_gpu_end is not None
            else 0.0
        )
        vit_to_llm_gap_ms = (
            (llm_gpu_start - vit_gpu_end) / 1000.0
            if vit_gpu_end is not None and llm_gpu_start is not None
            else None
        )

        # Try to align enc_inputs from server iteration log
        enc_inputs = None
        enc_embeds = None
        for probe in range(iter_cursor, min(iter_cursor + 8, len(iter_queue))):
            cand = iter_queue[probe]
            if (
                cand["ctx_reqs"] == st["ctx_reqs"]
                and cand["ctx_tokens"] == st["ctx_tokens"]
                and cand["gen_reqs"] == st["gen_reqs"]
                and cand["gen_tokens"] == st["gen_tokens"]
            ):
                enc_inputs = cand["enc_inputs"]
                enc_embeds = cand["enc_embeds"]
                iter_cursor = probe + 1
                break

        has_vit = len(vit_gpu_kernels) > 0 or bool(step_vit_spans)
        analyzed_steps.append(
            {
                "step_index": idx,
                "annotation": st["name"],
                "rel_cpu_start_ms": round((s_start - t0_us) / 1000.0, 3),
                "cpu_dur_ms": round((s_end - s_start) / 1000.0, 3),
                "ctx_reqs": st["ctx_reqs"],
                "ctx_tokens": st["ctx_tokens"],
                "gen_reqs": st["gen_reqs"],
                "gen_tokens": st["gen_tokens"],
                "enc_inputs": enc_inputs,
                "enc_embeds": enc_embeds,
                "has_vit": has_vit,
                "pre_vit_gpu_busy_ms": round(pre_vit_gpu_busy_ms, 3),
                "vit_cpu_dur_ms": round(
                    sum((ve - vs) for vs, ve, _ in step_vit_spans) / 1000.0, 3
                ),
                "vit_gpu_busy_ms": round(vit_gpu_busy_ms, 3),
                "vit_gpu_with_memcpy_ms": round(vit_gpu_with_memcpy_ms, 3),
                "vit_gpu_span_ms": round(vit_gpu_span_ms, 3),
                "llm_gpu_busy_ms": round(llm_gpu_busy_ms, 3),
                "llm_gpu_span_ms": round(llm_gpu_span_ms, 3),
                "vit_to_llm_gap_ms": (
                    round(vit_to_llm_gap_ms, 3) if vit_to_llm_gap_ms is not None else None
                ),
                "vit_streams": sorted(str(x) for x in vit_streams),
                "llm_streams": sorted(str(x) for x in llm_streams),
            }
        )

    vit_steps = [s for s in analyzed_steps if s["has_vit"]]
    by_enc_bs: dict[str, list[dict[str, Any]]] = {}
    for s in vit_steps:
        key = str(s["enc_inputs"]) if s["enc_inputs"] is not None else "unknown"
        by_enc_bs.setdefault(key, []).append(s)

    vit_by_batch_summary: dict[str, dict[str, Any]] = {}
    for k, items in sorted(by_enc_bs.items()):
        busy_vals = [x["vit_gpu_busy_ms"] for x in items]
        span_vals = [x["vit_gpu_span_ms"] for x in items]
        cpu_vals = [x["vit_cpu_dur_ms"] for x in items]
        vit_by_batch_summary[k] = {
            "count": len(items),
            "mean_vit_gpu_busy_ms": round(statistics.mean(busy_vals), 3),
            "mean_vit_gpu_span_ms": round(statistics.mean(span_vals), 3),
            "mean_vit_cpu_ms": round(statistics.mean(cpu_vals), 3),
            "total_vit_gpu_span_ms": round(sum(span_vals), 3),
        }

    gaps = [s["vit_to_llm_gap_ms"] for s in vit_steps if s["vit_to_llm_gap_ms"] is not None]
    any_gpu_overlap = any(g < -0.05 for g in gaps)

    return {
        "trace_file": str(trace_path),
        "gpu_kernel_streams": sorted(str(x) for x in gpu_streams),
        "num_traced_steps": len(analyzed_steps),
        "num_vit_steps": len(vit_steps),
        "total_vit_gpu_busy_ms": round(sum(s["vit_gpu_busy_ms"] for s in vit_steps), 3),
        "total_vit_gpu_span_ms": round(sum(s["vit_gpu_span_ms"] for s in vit_steps), 3),
        "total_llm_gpu_busy_ms": round(
            sum(s["llm_gpu_busy_ms"] for s in analyzed_steps), 3
        ),
        "vit_to_llm_gap_ms_min": round(min(gaps), 3) if gaps else None,
        "vit_to_llm_gap_ms_mean": round(statistics.mean(gaps), 3) if gaps else None,
        "any_vit_llm_gpu_overlap": any_gpu_overlap,
        "vit_by_encoder_batch_size": vit_by_batch_summary,
        "steps": analyzed_steps,
    }


def pick_worker_trace(trace_files: list[Path]) -> Path | None:
    """Distinguish EngineCore worker GPU trace from APIServer frontend CPU trace."""
    if not trace_files:
        return None
    # Worker trace is typically much larger and does not have 'frontend' / 'APIServer' in name
    candidates = [
        p
        for p in trace_files
        if "frontend" not in p.name.lower() and "apiserver" not in p.name.lower()
    ]
    pool = candidates if candidates else trace_files
    return max(pool, key=lambda p: p.stat().st_size)


# ---------------------------------------------------------------------------
# Standalone ViT benchmark worker (runs in isolated subprocess)
# ---------------------------------------------------------------------------


def _compute_grid_thw_fallback(
    height: int,
    width: int,
    patch_size: int,
    spatial_merge_size: int,
) -> tuple[int, int, int]:
    factor = patch_size * spatial_merge_size
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    return 1, h_bar // patch_size, w_bar // patch_size


def run_standalone_vit_worker(
    model_name: str,
    resolutions: list[str],
    batch_sizes: list[int],
    warmup_iters: int,
    measure_iters: int,
    output_json: Path,
) -> None:
    """
    Instantiate vLLM's Qwen3_VisionTransformer (same FlashAttention-3 + Triton
    kernels as vLLM serve) using the model's real vision_config in BF16,
    and measure standalone ViT latency across resolutions and batch sizes.
    """
    import types
    import numpy as np
    import torch
    from PIL import Image

    from vllm.config import DeviceConfig, LoadConfig, ParallelConfig, VllmConfig
    from vllm.config.vllm import set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

    model_path = Path(MODEL_CONFIGS[model_name]["path"])
    raw_cfg = json.loads((model_path / "config.json").read_text())
    vis_dict = raw_cfg["vision_config"]
    text_dict = raw_cfg.get("text_config", {})
    norm_eps = float(text_dict.get("rms_norm_eps", 1e-6))

    # Build a SimpleNamespace matching Qwen3VLVisionConfig attributes
    vision_config = types.SimpleNamespace(**vis_dict)
    patch_size = int(vis_dict["patch_size"])
    temporal_patch_size = int(vis_dict["temporal_patch_size"])
    in_channels = int(vis_dict.get("in_channels", 3))
    spatial_merge_size = int(vis_dict["spatial_merge_size"])
    patch_dim = in_channels * temporal_patch_size * patch_size * patch_size

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)

    vllm_cfg = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        device_config=DeviceConfig(device="cuda"),
        load_config=LoadConfig(),
    )

    with set_current_vllm_config(vllm_cfg):
        # Initialize minimal single-GPU vLLM distributed + config context
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{free_port}",
            local_rank=0,
        )
        initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

        visual = Qwen3_VisionTransformer(
            vision_config=vision_config,
            norm_eps=norm_eps,
            quant_config=None,  # Confirmed BF16 in all 3 models' config.json
            prefix="visual",
        ).to(device=device, dtype=torch.bfloat16)
        visual.eval()

    # Try AutoProcessor to obtain exact image_grid_thw & pixel_values shape
    processor = None
    try:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    except Exception as exc:
        print(f"[VIT-WORKER] AutoProcessor fallback for {model_name}: {exc}", flush=True)

    results: dict[str, Any] = {
        "model": model_name,
        "attn_backend": str(getattr(visual, "attn_backend", "unknown")),
        "vision_config": {
            "depth": vis_dict["depth"],
            "hidden_size": vis_dict["hidden_size"],
            "intermediate_size": vis_dict["intermediate_size"],
            "num_heads": vis_dict["num_heads"],
            "out_hidden_size": vis_dict["out_hidden_size"],
            "patch_size": patch_size,
            "spatial_merge_size": spatial_merge_size,
        },
        "resolutions": {},
    }

    rng = np.random.default_rng(42)

    with torch.inference_mode():
        for res_label in resolutions:
            height, width = RESOLUTION_MAP[res_label]
            single_pv_cpu: torch.Tensor | None = None
            grid_t, grid_h, grid_w = _compute_grid_thw_fallback(
                height, width, patch_size, spatial_merge_size
            )
            if processor is not None:
                try:
                    img = Image.fromarray(
                        rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                    )
                    proc_out = processor.image_processor(images=img, return_tensors="pt")
                    pv = proc_out["pixel_values"]
                    gthw = proc_out["image_grid_thw"][0].tolist()
                    grid_t, grid_h, grid_w = int(gthw[0]), int(gthw[1]), int(gthw[2])
                    single_pv_cpu = pv.to(dtype=torch.bfloat16).contiguous()
                except Exception as exc:
                    print(
                        f"[VIT-WORKER] image_processor fallback on {res_label}: {exc}",
                        flush=True,
                    )

            num_patches_per_img = grid_t * grid_h * grid_w
            num_visual_tokens_per_img = num_patches_per_img // (spatial_merge_size**2)
            if single_pv_cpu is None or single_pv_cpu.shape != (
                num_patches_per_img,
                patch_dim,
            ):
                single_pv_cpu = torch.randn(
                    (num_patches_per_img, patch_dim), dtype=torch.bfloat16
                )

            res_entries: dict[str, Any] = {
                "height": height,
                "width": width,
                "grid_thw": [grid_t, grid_h, grid_w],
                "patches_per_image": num_patches_per_img,
                "visual_tokens_per_image": num_visual_tokens_per_img,
                "batches": {},
            }

            for bs in sorted(set(batch_sizes)):
                grid_list = [[grid_t, grid_h, grid_w]] * bs
                pv_cpu_pinned = None
                pv_gpu = None
                try:
                    pv_cpu_pinned = (
                        single_pv_cpu.repeat(bs, 1).contiguous().pin_memory()
                    )
                    pv_gpu = pv_cpu_pinned.to(device=device)

                    # Warmup (triggers Triton JIT + cuBLAS workspace setup)
                    for _ in range(warmup_iters):
                        _ = visual(pv_gpu, grid_list)
                    torch.cuda.synchronize()

                    # 1. Pure GPU ViT forward (tensor already on GPU)
                    gpu_times_ms: list[float] = []
                    for _ in range(measure_iters):
                        start_ev = torch.cuda.Event(enable_timing=True)
                        end_ev = torch.cuda.Event(enable_timing=True)
                        start_ev.record()
                        _ = visual(pv_gpu, grid_list)
                        end_ev.record()
                        torch.cuda.synchronize()
                        gpu_times_ms.append(start_ev.elapsed_time(end_ev))

                    # 2. End-to-end ViT call including pinned CPU -> GPU H2D copy
                    #    (closer to EncoderRunner.execute_mm_encoder with pin_memory=True)
                    h2d_times_ms: list[float] = []
                    for _ in range(measure_iters):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        _ = visual(pv_cpu_pinned, grid_list)
                        torch.cuda.synchronize()
                        h2d_times_ms.append((time.perf_counter() - t0) * 1000.0)

                    gpu_mean = statistics.mean(gpu_times_ms)
                    h2d_mean = statistics.mean(h2d_times_ms)
                    res_entries["batches"][str(bs)] = {
                        "batch_size": bs,
                        "total_patches": bs * num_patches_per_img,
                        "total_visual_tokens": bs * num_visual_tokens_per_img,
                        "gpu_only_mean_ms": round(gpu_mean, 3),
                        "gpu_only_median_ms": round(statistics.median(gpu_times_ms), 3),
                        "gpu_only_min_ms": round(min(gpu_times_ms), 3),
                        "gpu_only_per_img_ms": round(gpu_mean / bs, 3),
                        "with_h2d_mean_ms": round(h2d_mean, 3),
                        "with_h2d_median_ms": round(statistics.median(h2d_times_ms), 3),
                        "with_h2d_per_img_ms": round(h2d_mean / bs, 3),
                    }
                    print(
                        f"[VIT] {model_name:18s} | {res_label:5s} | bs={bs:3d} | "
                        f"gpu_only={gpu_mean:7.2f}ms ({gpu_mean/bs:5.2f}ms/img) | "
                        f"with_h2d={h2d_mean:7.2f}ms",
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    print(
                        f"[VIT] {model_name:18s} | {res_label:5s} | bs={bs:3d} | OOM: {exc}",
                        flush=True,
                    )
                    res_entries["batches"][str(bs)] = {
                        "batch_size": bs,
                        "total_patches": bs * num_patches_per_img,
                        "total_visual_tokens": bs * num_visual_tokens_per_img,
                        "oom": True,
                    }
                finally:
                    del pv_gpu, pv_cpu_pinned
                    torch.cuda.empty_cache()

            results["resolutions"][res_label] = res_entries

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


def run_standalone_vit_subprocess(
    model_name: str,
    resolutions: list[str],
    batch_sizes: list[int],
    output_json: Path,
    warmup_iters: int = 3,
    measure_iters: int = 10,
) -> dict[str, Any]:
    cmd = [
        VENV_PYTHON,
        str(Path(__file__).resolve()),
        "--_vit-worker",
        "--model",
        model_name,
        "--resolutions",
        *resolutions,
        "--vit-batches",
        *[str(b) for b in sorted(set(batch_sizes))],
        "--vit-warmup",
        str(warmup_iters),
        "--vit-iters",
        str(measure_iters),
        "--_vit-output",
        str(output_json),
    ]
    print(f"\n[VIT-STANDALONE] Launching isolated ViT benchmark for {model_name}...", flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(
            f"Standalone ViT benchmark subprocess failed for {model_name} (rc={res.returncode})"
        )
    return json.loads(output_json.read_text())


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def build_comparison_report(
    models: list[str],
    resolutions: list[str],
    e2e_batches: list[int],
    out_len: int,
) -> None:
    summary: dict[str, Any] = {"models": {}}
    md_lines: list[str] = [
        "# Multimodal vLLM Timeline & ViT Scheduling Analysis",
        "",
        "Focus questions:",
        "1. **ViT vs LLM order & overlap**: How are ViT (`execute_mm_encoder`) and LLM scheduled on GPU when a burst arrives?",
        "2. **Prefill vs Decode interleaving**: How are chunked prefill and decode interleaved step-by-step?",
        "3. **In-E2E ViT vs Standalone ViT**: How much does in-E2E ViT GPU time differ from standalone ViT benchmarks?",
        "",
    ]

    for model_name in models:
        model_dir = RESULTS_DIR / model_name
        model_summary: dict[str, Any] = {"cases": {}, "standalone_vit": None}

        vit_json = model_dir / "standalone_vit.json"
        standalone_vit = json.loads(vit_json.read_text()) if vit_json.exists() else None
        model_summary["standalone_vit"] = standalone_vit

        md_lines.append(f"## {model_name}")
        md_lines.append("")

        if standalone_vit:
            md_lines.append(
                f"- Standalone ViT backend: `{standalone_vit.get('attn_backend')}`, "
                f"vision_config: `{standalone_vit.get('vision_config')}`"
            )
            md_lines.append("")
            for res_label, rdata in standalone_vit.get("resolutions", {}).items():
                md_lines.append(
                    f"### Standalone ViT Sweep ({res_label}, grid={rdata['grid_thw']}, "
                    f"{rdata['visual_tokens_per_image']} visual tokens/img)"
                )
                md_lines.append("")
                md_lines.append(
                    "| Batch | Total Visual Tokens | Pure GPU (ms) | Pure GPU / img (ms) | With H2D (ms) | Scaling vs bs=1 |"
                )
                md_lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
                b1 = rdata["batches"].get("1", {}).get("gpu_only_mean_ms")
                for bs_k in sorted(rdata["batches"].keys(), key=int):
                    b = rdata["batches"][bs_k]
                    if b.get("oom"):
                        md_lines.append(
                            f"| {b['batch_size']} | {b['total_visual_tokens']} | OOM | OOM | OOM | - |"
                        )
                        continue
                    scale = (
                        f"{b['gpu_only_mean_ms'] / b1:.2f}x"
                        if b1 and b1 > 0
                        else "-"
                    )
                    md_lines.append(
                        f"| {b['batch_size']} | {b['total_visual_tokens']} | "
                        f"{b['gpu_only_mean_ms']:.2f} | {b['gpu_only_per_img_ms']:.2f} | "
                        f"{b['with_h2d_mean_ms']:.2f} | {scale} |"
                    )
                md_lines.append("")

        for res_label in resolutions:
            for bs in e2e_batches:
                case_name = f"{res_label}_bs{bs}_out{out_len}"
                iter_path = model_dir / f"{case_name}_iterations.json"
                trace_path = model_dir / f"{case_name}_trace_analysis.json"
                bench_path = model_dir / f"{case_name}_bench.json"

                if not (iter_path.exists() or trace_path.exists()):
                    continue

                iter_data = json.loads(iter_path.read_text()) if iter_path.exists() else None
                trace_data = json.loads(trace_path.read_text()) if trace_path.exists() else None
                bench_data = json.loads(bench_path.read_text()) if bench_path.exists() else None

                model_summary["cases"][case_name] = {
                    "bench": bench_data,
                    "iterations_summary": (
                        {k: v for k, v in iter_data.items() if k != "steps"}
                        if iter_data
                        else None
                    ),
                    "trace_summary": (
                        {k: v for k, v in trace_data.items() if k != "steps"}
                        if trace_data
                        else None
                    ),
                }

                md_lines.append(f"### E2E Timeline Case: `{case_name}`")
                md_lines.append("")
                if bench_data:
                    md_lines.append(
                        f"- **E2E Metrics**: TTFT mean=`{bench_data.get('mean_ttft_ms', 0):.1f}ms` "
                        f"(p99 `{bench_data.get('p99_ttft_ms', 0):.1f}ms`), "
                        f"TPOT mean=`{bench_data.get('mean_tpot_ms', 0):.2f}ms`, "
                        f"E2EL mean=`{bench_data.get('mean_e2el_ms', 0):.1f}ms` "
                        f"(p99 `{bench_data.get('p99_e2el_ms', 0):.1f}ms`)"
                    )
                if iter_data:
                    md_lines.append(
                        f"- **Scheduler Steps**: total=`{iter_data['num_steps']}`, "
                        f"phase counts=`{iter_data['phase_counts']}`"
                    )
                    md_lines.append(
                        f"- **Actual Encoder Batch Sizes Scheduled**: "
                        f"`{iter_data['encoder_batch_sequence']}` "
                        f"(sum=`{iter_data['total_encoder_inputs']}` imgs across "
                        f"`{len(iter_data['encoder_batch_sequence'])}` steps)"
                    )
                if trace_data:
                    md_lines.append(
                        f"- **Perfetto Trace**: `{trace_data['trace_file']}` "
                        f"(GPU streams: `{trace_data['gpu_kernel_streams']}`)"
                    )
                    md_lines.append(
                        f"- **Q1 (ViT -> LLM GPU Order & Overlap)**: "
                        f"overlap detected=`{trace_data['any_vit_llm_gpu_overlap']}`, "
                        f"min gap=`{trace_data['vit_to_llm_gap_ms_min']}ms`, "
                        f"mean gap=`{trace_data['vit_to_llm_gap_ms_mean']}ms`"
                    )
                    md_lines.append(
                        f"- **Q3 (E2E ViT Total GPU Time)**: "
                        f"sum(busy)=`{trace_data['total_vit_gpu_busy_ms']:.2f}ms`, "
                        f"sum(span)=`{trace_data['total_vit_gpu_span_ms']:.2f}ms` "
                        f"(total LLM GPU busy=`{trace_data['total_llm_gpu_busy_ms']:.2f}ms`)"
                    )

                    # Compare against standalone ViT
                    if standalone_vit and res_label in standalone_vit.get("resolutions", {}):
                        sv_batches = standalone_vit["resolutions"][res_label]["batches"]
                        sv_full = sv_batches.get(str(bs))
                        if sv_full and not sv_full.get("oom"):
                            md_lines.append(
                                f"- **Q3 vs Standalone Single Batch (bs={bs})**: "
                                f"Standalone GPU-only=`{sv_full['gpu_only_mean_ms']:.2f}ms` "
                                f"(with H2D=`{sv_full['with_h2d_mean_ms']:.2f}ms`) vs "
                                f"E2E Sum of Split ViT Batches=`{trace_data['total_vit_gpu_span_ms']:.2f}ms`"
                            )
                        elif sv_full and sv_full.get("oom"):
                            md_lines.append(
                                f"- **Q3 vs Standalone Single Batch (bs={bs})**: "
                                f"Standalone single-batch OOM vs "
                                f"E2E Sum of Split ViT Batches=`{trace_data['total_vit_gpu_span_ms']:.2f}ms`"
                            )
                        # Compare per observed encoder batch size
                        if trace_data["vit_by_encoder_batch_size"]:
                            md_lines.append("")
                            md_lines.append(
                                "| Observed Enc Batch | Count | E2E ViT GPU Busy (ms) | E2E ViT GPU Span (ms) | Standalone GPU-only (ms) | Standalone w/ H2D (ms) |"
                            )
                            md_lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
                            for eb_k, stats in trace_data["vit_by_encoder_batch_size"].items():
                                sv_eb = sv_batches.get(eb_k)
                                if sv_eb and not sv_eb.get("oom"):
                                    sv_gpu = f"{sv_eb['gpu_only_mean_ms']:.2f}"
                                    sv_h2d = f"{sv_eb['with_h2d_mean_ms']:.2f}"
                                elif sv_eb and sv_eb.get("oom"):
                                    sv_gpu = "OOM"
                                    sv_h2d = "OOM"
                                else:
                                    sv_gpu = "N/A"
                                    sv_h2d = "N/A"
                                md_lines.append(
                                    f"| {eb_k} | {stats['count']} | "
                                    f"{stats['mean_vit_gpu_busy_ms']:.2f} | "
                                    f"{stats['mean_vit_gpu_span_ms']:.2f} | "
                                    f"{sv_gpu} | {sv_h2d} |"
                                )

                    # Show first 25 steps to visualize Q1 + Q2 scheduling directly
                    md_lines.append("")
                    md_lines.append("#### Step-by-Step Timeline (first 25 traced steps)")
                    md_lines.append("")
                    md_lines.append(
                        "| Step | Phase | Enc Imgs | Ctx (req/tok) | Gen (req/tok) | ViT GPU (ms) | Gap (ms) | LLM GPU (ms) | CPU Step (ms) |"
                    )
                    md_lines.append(
                        "| ---: | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |"
                    )
                    for st in trace_data["steps"][:25]:
                        ph = classify_step(
                            st["ctx_reqs"],
                            st["gen_reqs"],
                            st["enc_inputs"] or (1 if st["has_vit"] else 0),
                        )
                        enc_s = str(st["enc_inputs"]) if st["enc_inputs"] is not None else ("Y" if st["has_vit"] else "0")
                        gap_s = f"{st['vit_to_llm_gap_ms']:.2f}" if st["vit_to_llm_gap_ms"] is not None else "-"
                        md_lines.append(
                            f"| {st['step_index']} | {ph} | {enc_s} | "
                            f"{st['ctx_reqs']}/{st['ctx_tokens']} | "
                            f"{st['gen_reqs']}/{st['gen_tokens']} | "
                            f"{st['vit_gpu_span_ms']:.2f} | {gap_s} | "
                            f"{st['llm_gpu_span_ms']:.2f} | {st['cpu_dur_ms']:.2f} |"
                        )
                    md_lines.append("")

        summary["models"][model_name] = model_summary

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[REPORT] Written to {RESULTS_DIR / 'summary.md'} and summary.json", flush=True)


# ---------------------------------------------------------------------------
# Per-model orchestration
# ---------------------------------------------------------------------------


def run_model_e2e_timelines(
    model_name: str,
    resolutions: list[str],
    e2e_batches: list[int],
    prompt_len: int,
    out_len: int,
    gpu_mem_util: float,
    max_model_len: int,
    max_num_seqs: int,
    ignore_frontend: bool,
    record_shapes: bool,
    force: bool = False,
) -> set[int]:
    """Run E2E profiling for one model and return observed encoder batch sizes."""
    model_dir = RESULTS_DIR / model_name
    trace_dir = model_dir / "traces"
    log_path = model_dir / f"{model_name}_server.log"
    observed_enc_batches: set[int] = set()

    proc: subprocess.Popen | None = None
    try:
        proc = start_server(
            model_name=model_name,
            trace_dir=trace_dir,
            log_path=log_path,
            gpu_mem_util=gpu_mem_util,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            ignore_frontend=ignore_frontend,
            record_shapes=record_shapes,
        )

        # Warmup each resolution (profiler OFF so JIT/autotune won't pollute traces)
        for idx, res_label in enumerate(resolutions):
            h, w = RESOLUTION_MAP[res_label]
            print(f"[WARMUP] {model_name} | {res_label} (bs=1, out=8)...", flush=True)
            _, dt = run_bench_burst(
                model_name=model_name,
                height=h,
                width=w,
                prompt_len=prompt_len,
                out_len=8,
                batch_size=1,
                seed=9000 + idx,
            )
            print(f"[WARMUP] Done in {dt:.1f}s", flush=True)

        seed = 500
        for res_label in resolutions:
            h, w = RESOLUTION_MAP[res_label]
            for bs in e2e_batches:
                seed += 1
                case_name = f"{res_label}_bs{bs}_out{out_len}"
                profile_prefix = f"{model_name}_{case_name}"
                bench_filename = f"{case_name}_bench.json"
                trace_analysis_path = model_dir / f"{case_name}_trace_analysis.json"
                iter_json_path = model_dir / f"{case_name}_iterations.json"

                if not force and trace_analysis_path.exists() and iter_json_path.exists():
                    prev_iter = json.loads(iter_json_path.read_text())
                    observed_enc_batches.update(prev_iter.get("encoder_batch_sequence", []))
                    print(f"[SKIP] {model_name} | {case_name} (already completed)", flush=True)
                    continue

                print(
                    f"\n[TRACE] {model_name} | {case_name} | starting profiler...",
                    flush=True,
                )
                before_traces = set(trace_dir.glob("*.json*"))
                log_offset = log_path.stat().st_size if log_path.exists() else 0

                post_json(
                    f"{BASE_URL}/start_profile",
                    payload={"profile_prefix": profile_prefix},
                )
                case_error: str | None = None
                wall_s = 0.0
                try:
                    _, wall_s = run_bench_burst(
                        model_name=model_name,
                        height=h,
                        width=w,
                        prompt_len=prompt_len,
                        out_len=out_len,
                        batch_size=bs,
                        seed=seed,
                        result_dir=model_dir,
                        result_filename=bench_filename,
                    )
                except Exception as exc:
                    case_error = str(exc)
                    print(f"[ERROR] {model_name} | {case_name}: {exc}", flush=True)
                finally:
                    try:
                        post_json(f"{BASE_URL}/stop_profile")
                    except Exception as stop_exc:
                        print(f"[WARN] stop_profile failed: {stop_exc}", flush=True)

                # Allow server iteration logs & gzip traces to finish flushing
                time.sleep(1.5)
                expected_traces = 1 if ignore_frontend else 2
                new_traces = wait_for_trace_files(
                    trace_dir,
                    before_traces,
                    profile_prefix,
                    expected_count=expected_traces,
                )

                if case_error is not None:
                    continue

                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(log_offset)
                    case_log = f.read()

                iter_data = parse_iteration_logs(case_log)
                iter_json_path.write_text(json.dumps(iter_data, indent=2), encoding="utf-8")
                observed_enc_batches.update(iter_data["encoder_batch_sequence"])

                worker_trace = pick_worker_trace(new_traces)
                if worker_trace is not None:
                    print(
                        f"[TRACE] Analyzing worker trace: {worker_trace.name} "
                        f"({worker_trace.stat().st_size / 1e6:.1f} MB)...",
                        flush=True,
                    )
                    trace_analysis = analyze_worker_trace(
                        worker_trace, iteration_steps=iter_data["steps"]
                    )
                    trace_analysis["all_generated_traces"] = [str(p) for p in new_traces]
                    trace_analysis["wall_time_s"] = round(wall_s, 3)
                    trace_analysis_path.write_text(
                        json.dumps(trace_analysis, indent=2), encoding="utf-8"
                    )
                    print(
                        f"[DONE] {model_name} | {case_name} | wall={wall_s:.2f}s | "
                        f"enc_batches={iter_data['encoder_batch_sequence']} | "
                        f"vit_gpu_span={trace_analysis['total_vit_gpu_span_ms']:.2f}ms | "
                        f"overlap={trace_analysis['any_vit_llm_gpu_overlap']} "
                        f"(min_gap={trace_analysis['vit_to_llm_gap_ms_min']}ms)",
                        flush=True,
                    )
                else:
                    print(
                        f"[WARN] No new trace file found in {trace_dir} for {case_name}",
                        flush=True,
                    )
    finally:
        stop_server(proc)

    return observed_enc_batches


def reanalyze_existing_traces(
    models: list[str],
    resolutions: list[str],
    e2e_batches: list[int],
    out_len: int,
) -> None:
    for model_name in models:
        model_dir = RESULTS_DIR / model_name
        trace_dir = model_dir / "traces"
        if not trace_dir.exists():
            continue
        for res_label in resolutions:
            for bs in e2e_batches:
                case_name = f"{res_label}_bs{bs}_out{out_len}"
                prefix = f"{model_name}_{case_name}"
                matches = sorted(trace_dir.glob(f"*{prefix}*.json*"))
                worker_trace = pick_worker_trace(matches)
                if worker_trace is None:
                    continue
                iter_path = model_dir / f"{case_name}_iterations.json"
                iter_steps = (
                    json.loads(iter_path.read_text()).get("steps")
                    if iter_path.exists()
                    else None
                )
                print(f"[ANALYZE] {worker_trace}", flush=True)
                analysis = analyze_worker_trace(worker_trace, iteration_steps=iter_steps)
                analysis["all_generated_traces"] = [str(p) for p in matches]
                (model_dir / f"{case_name}_trace_analysis.json").write_text(
                    json.dumps(analysis, indent=2), encoding="utf-8"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture vLLM E2E timelines and compare in-E2E vs standalone ViT latency."
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_CONFIGS.keys()),
        help="Run for a single model.",
    )
    parser.add_argument("--all", action="store_true", help="Run for all 3 models.")
    parser.add_argument(
        "--mode",
        choices=["all", "e2e", "vit", "analyze"],
        default="all",
        help="e2e: capture timelines; vit: standalone ViT sweep; analyze: re-parse traces; all: e2e + vit + report.",
    )
    parser.add_argument(
        "--resolutions",
        nargs="+",
        choices=list(RESOLUTION_MAP.keys()),
        default=DEFAULT_RESOLUTIONS,
        help="Image resolutions to profile (default: 720p 1080p 4k).",
    )
    parser.add_argument(
        "--batches",
        nargs="+",
        type=int,
        default=DEFAULT_E2E_BATCHES,
        help="Concurrent burst batch sizes for E2E timeline capture (default: 16 64 128 256).",
    )
    parser.add_argument(
        "--vit-batches",
        nargs="+",
        type=int,
        default=DEFAULT_VIT_BATCHES,
        help="Batch sizes for standalone ViT sweep (default: 1 2 4 8 16 32 64 128 256).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=16384,
        help="vLLM --max-model-len (default: 16384 so 4K images + prompt + output fit).",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=256,
        help="vLLM --max-num-seqs (default: 256 to support bs=256 concurrency).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run cases even if existing results are present.",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=DEFAULT_PROMPT_LEN,
        help="Text prompt length in tokens (default: 256).",
    )
    parser.add_argument(
        "--out-len",
        type=int,
        default=DEFAULT_OUT_LEN,
        help="Decode output length for timeline capture (default: 32; keep modest so traces stay fast to open in Perfetto).",
    )
    parser.add_argument(
        "--gpu-mem-util",
        type=float,
        default=0.90,
        help="vLLM --gpu-memory-utilization (default: 0.90).",
    )
    parser.add_argument(
        "--ignore-frontend",
        action="store_true",
        help="Disable APIServer frontend CPU trace (reduces trace overhead/size).",
    )
    parser.add_argument(
        "--record-shapes",
        action="store_true",
        help="Enable torch_profiler_record_shapes in Chrome trace.",
    )
    parser.add_argument("--vit-warmup", type=int, default=3)
    parser.add_argument("--vit-iters", type=int, default=10)

    # Internal flags for isolated standalone ViT subprocess
    parser.add_argument("--_vit-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_vit-output", type=str, default="", help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args._vit_worker:
        if not args.model or not args._vit_output:
            parser.error("--_vit-worker requires --model and --_vit-output")
        run_standalone_vit_worker(
            model_name=args.model,
            resolutions=args.resolutions,
            batch_sizes=args.vit_batches,
            warmup_iters=args.vit_warmup,
            measure_iters=args.vit_iters,
            output_json=Path(args._vit_output),
        )
        return

    if args.all:
        models = list(MODEL_CONFIGS.keys())
    elif args.model:
        models = [args.model]
    else:
        parser.error("Specify --model <name> or --all")

    if args.mode == "analyze":
        reanalyze_existing_traces(models, args.resolutions, args.batches, args.out_len)
        build_comparison_report(models, args.resolutions, args.batches, args.out_len)
        return

    for model_name in models:
        observed_enc_batches: set[int] = set()
        if args.mode in ("all", "e2e"):
            observed_enc_batches = run_model_e2e_timelines(
                model_name=model_name,
                resolutions=args.resolutions,
                e2e_batches=args.batches,
                prompt_len=args.prompt_len,
                out_len=args.out_len,
                gpu_mem_util=args.gpu_mem_util,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                ignore_frontend=args.ignore_frontend,
                record_shapes=args.record_shapes,
                force=args.force,
            )

        if args.mode in ("all", "vit"):
            # Include any actual encoder batch sizes observed in E2E for 1-to-1 comparison
            all_vit_bs = sorted(set(args.vit_batches) | set(args.batches) | observed_enc_batches)
            vit_out = RESULTS_DIR / model_name / "standalone_vit.json"
            run_standalone_vit_subprocess(
                model_name=model_name,
                resolutions=args.resolutions,
                batch_sizes=all_vit_bs,
                output_json=vit_out,
                warmup_iters=args.vit_warmup,
                measure_iters=args.vit_iters,
            )

    build_comparison_report(models, args.resolutions, args.batches, args.out_len)


if __name__ == "__main__":
    main()
