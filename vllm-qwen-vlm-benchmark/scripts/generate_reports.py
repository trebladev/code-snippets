#!/usr/bin/env python3
"""Generate CSV reports and Markdown table snippets from vLLM multimodal benchmark results and Qwen4 MoE profiling."""

import csv
import json
from pathlib import Path

RESULTS_DIR = Path("/root/vllm_test/bench_results")
MODELS = ["Qwen3.5-4B", "Qwen3.8-27B-FP8", "Qwen4-35B-A3B-FP8"]
RESOLUTIONS = [("720p", "1280x720"), ("1080p", "1920x1080")]
OUTPUT_LENS = [128, 256, 512, 1024]
BASE_BATCH_SIZES = [1, 8, 16, 32, 64]
ALL_BATCH_SIZES = [1, 8, 16, 32, 64, 128, 256]
PROMPT_TEXT_TOKENS = 256
H100_HBM_BW_GBS = 3350.0


def safe_tps(tpot_ms: float) -> float:
    return round(1000.0 / tpot_ms, 2) if tpot_ms and tpot_ms > 0 else 0.0


def load_row(model: str, res_label: str, img_size: str, out_len: int, bs: int) -> dict | None:
    p = RESULTS_DIR / model / f"{res_label}_out{out_len}_bs{bs}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    completed = d.get("completed", 0)
    if completed != bs or d.get("failed", 0) != 0:
        return None
    avg_in = (d.get("total_input_tokens", 0) / completed) if completed else 0.0
    avg_out = (d.get("total_output_tokens", 0) / completed) if completed else 0.0

    mean_tpot = d.get("mean_tpot_ms", 0.0)
    p50_tpot = d.get("p50_tpot_ms", 0.0)
    p90_tpot = d.get("p90_tpot_ms", 0.0)
    p99_tpot = d.get("p99_tpot_ms", 0.0)

    return {
        "model": model,
        "resolution": res_label,
        "image_size": img_size,
        "prompt_text_tokens": PROMPT_TEXT_TOKENS,
        "avg_total_input_tokens": round(avg_in, 1),
        "output_tokens": out_len,
        "avg_actual_output_tokens": round(avg_out, 1),
        "batch_size": bs,
        "completed": completed,
        "failed": d.get("failed", 0),
        "ttft_mean_ms": round(d.get("mean_ttft_ms", 0.0), 2),
        "ttft_p50_ms": round(d.get("p50_ttft_ms", 0.0), 2),
        "ttft_p90_ms": round(d.get("p90_ttft_ms", 0.0), 2),
        "ttft_p99_ms": round(d.get("p99_ttft_ms", 0.0), 2),
        "tpot_mean_ms": round(mean_tpot, 3),
        "tpot_p50_ms": round(p50_tpot, 3),
        "tpot_p90_ms": round(p90_tpot, 3),
        "tpot_p99_ms": round(p99_tpot, 3),
        "itl_mean_ms": round(d.get("mean_itl_ms", 0.0), 3),
        "itl_p50_ms": round(d.get("p50_itl_ms", 0.0), 3),
        "itl_p99_ms": round(d.get("p99_itl_ms", 0.0), 3),
        "req_decode_tps_mean": safe_tps(mean_tpot),
        "req_decode_tps_p50": safe_tps(p50_tpot),
        "req_decode_tps_p99": safe_tps(p99_tpot),
        "sys_output_tps": round(d.get("output_throughput", 0.0), 2),
        "sys_total_tps": round(d.get("total_token_throughput", 0.0), 2),
        "request_throughput_rps": round(d.get("request_throughput", 0.0), 3),
        "e2e_mean_s": round(d.get("mean_e2el_ms", 0.0) / 1000.0, 3),
        "e2e_p50_s": round(d.get("p50_e2el_ms", 0.0) / 1000.0, 3),
        "e2e_p90_s": round(d.get("p90_e2el_ms", 0.0) / 1000.0, 3),
        "e2e_p99_s": round(d.get("p99_e2el_ms", 0.0) / 1000.0, 3),
        "batch_wall_duration_s": round(d.get("duration", 0.0), 3),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[CSV] Wrote {len(rows)} rows to {path}")


def build_benchmark_csvs() -> tuple[list[dict], list[dict], dict]:
    all_rows = []
    base_rows = []
    lookup = {}

    for model in MODELS:
        for res_label, img_size in RESOLUTIONS:
            for out_len in OUTPUT_LENS:
                for bs in ALL_BATCH_SIZES:
                    row = load_row(model, res_label, img_size, out_len, bs)
                    if row is None:
                        if bs in BASE_BATCH_SIZES:
                            raise RuntimeError(f"Missing baseline cell: {model} {res_label} out={out_len} bs={bs}")
                        continue
                    all_rows.append(row)
                    if bs in BASE_BATCH_SIZES:
                        base_rows.append(row)
                    lookup[(model, res_label, out_len, bs)] = row

    write_csv(RESULTS_DIR / "benchmark_summary.csv", all_rows)
    write_csv(RESULTS_DIR / "benchmark_matrix_bs1_64.csv", base_rows)
    return all_rows, base_rows, lookup


def build_qwen4_moe_csvs(lookup: dict) -> tuple[list[dict], list[dict]]:
    prof_path = RESULTS_DIR / "Qwen4-35B-A3B-FP8" / "routed_experts_profile.json"
    prof = json.loads(prof_path.read_text())
    wi = prof["weight_info"]
    num_layers = wi["num_layers"]
    num_experts = wi["num_experts"]
    bytes_per_expert = wi["bytes_per_single_expert"]
    dense_gb = wi["total_dense_decode_bytes"] / 1e9

    KV_BYTES_PER_TOKEN = 10 * 2 * 2 * 256 * 0.55
    GDN_STATE_RW_BYTES_PER_REQ = 30 * (16 * 128 * 128 * 2) * 2

    moe_rows = []
    per_layer_by_bs = {}
    measured_batches = []

    for b in prof["batches"]:
        bs = b["batch_size"]
        measured_batches.append(bs)
        per_layer_by_bs[bs] = b["per_layer_mean_unique_experts"]

        mean_uniq = b["mean_unique_experts_per_layer"]
        uniform_exp = b["uniform_random_expected_experts"]
        moe_gb_meas = (mean_uniq * num_layers * bytes_per_expert) / 1e9
        moe_gb_unif = (uniform_exp * num_layers * bytes_per_expert) / 1e9
        weight_gb_meas = moe_gb_meas + dense_gb
        weight_gb_unif = moe_gb_unif + dense_gb

        avg_ctx_720p = 1160 + 512
        kv_state_gb = (bs * (avg_ctx_720p * KV_BYTES_PER_TOKEN + GDN_STATE_RW_BYTES_PER_REQ)) / 1e9

        total_hbm_gb_meas = weight_gb_meas + kv_state_gb
        total_hbm_gb_unif = weight_gb_unif + kv_state_gb

        m720 = lookup[("Qwen4-35B-A3B-FP8", "720p", 1024, bs)]
        m1080 = lookup[("Qwen4-35B-A3B-FP8", "1080p", 1024, bs)]
        tpot_p50_ms = m720["tpot_p50_ms"]
        tpot_p99_ms = m720["tpot_p99_ms"]
        itl_p50_ms = m720["itl_p50_ms"]

        step_ms = itl_p50_ms if itl_p50_ms > 0 else tpot_p50_ms
        eff_bw_meas_gbs = total_hbm_gb_meas / (step_ms / 1000.0)
        eff_bw_unif_gbs = total_hbm_gb_unif / (step_ms / 1000.0)
        bw_util_meas_pct = (eff_bw_meas_gbs / H100_HBM_BW_GBS) * 100.0
        bw_util_unif_pct = (eff_bw_unif_gbs / H100_HBM_BW_GBS) * 100.0

        roofline_step_ms_meas = (total_hbm_gb_meas / H100_HBM_BW_GBS) * 1000.0
        roofline_req_tps_meas = 1000.0 / roofline_step_ms_meas
        roofline_sys_tps_meas = roofline_req_tps_meas * bs

        moe_rows.append({
            "batch_size": bs,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "top_k": wi["num_experts_per_tok"],
            "decode_steps_measured": b["decode_steps_measured"],
            "unique_experts_mean_per_layer": round(mean_uniq, 2),
            "unique_experts_std": round(b["std_unique_experts_per_layer"], 2),
            "unique_experts_p50": round(b["p50_unique_experts_per_layer"], 1),
            "unique_experts_p90": round(b["p90_unique_experts_per_layer"], 1),
            "unique_experts_p99": round(b["p99_unique_experts_per_layer"], 1),
            "unique_experts_min": b["min_unique_experts_per_layer"],
            "unique_experts_max": b["max_unique_experts_per_layer"],
            "expert_activation_ratio_pct": round(b["activation_ratio_pct"], 2),
            "uniform_random_expected_experts": round(uniform_exp, 2),
            "routing_skew_vs_uniform_ratio": round(mean_uniq / uniform_exp, 3),
            "dense_weight_gb_per_step": round(dense_gb, 3),
            "active_moe_weight_gb_measured": round(moe_gb_meas, 3),
            "active_moe_weight_gb_uniform_bound": round(moe_gb_unif, 3),
            "est_kv_and_gdn_state_gb_per_step": round(kv_state_gb, 3),
            "total_hbm_traffic_gb_measured_routing": round(total_hbm_gb_meas, 3),
            "total_hbm_traffic_gb_uniform_bound": round(total_hbm_gb_unif, 3),
            "measured_720p_out1024_itl_p50_ms": itl_p50_ms,
            "measured_720p_out1024_tpot_p50_ms": tpot_p50_ms,
            "measured_720p_out1024_tpot_p99_ms": tpot_p99_ms,
            "measured_720p_out1024_req_tps_p50": m720["req_decode_tps_p50"],
            "measured_720p_out1024_sys_tps": m720["sys_output_tps"],
            "measured_1080p_out1024_tpot_p50_ms": m1080["tpot_p50_ms"],
            "measured_1080p_out1024_sys_tps": m1080["sys_output_tps"],
            "effective_hbm_bw_gbs_measured_routing": round(eff_bw_meas_gbs, 1),
            "hbm_bw_util_pct_measured_routing": round(bw_util_meas_pct, 1),
            "effective_hbm_bw_gbs_uniform_bound": round(eff_bw_unif_gbs, 1),
            "hbm_bw_util_pct_uniform_bound": round(bw_util_unif_pct, 1),
            "roofline_min_step_ms_at_3350gbs": round(roofline_step_ms_meas, 3),
            "roofline_max_req_tps": round(roofline_req_tps_meas, 1),
            "roofline_max_sys_tps": round(roofline_sys_tps_meas, 1),
        })

    write_csv(RESULTS_DIR / "qwen4_moe_decode_analysis.csv", moe_rows)

    layer_rows = []
    for l in range(num_layers):
        r = {"layer_idx": l, "layer_type": "full_sparse_attn" if (l + 1) % 4 == 0 else "gdn_linear_attn"}
        for bs in measured_batches:
            val = per_layer_by_bs[bs][l]
            r[f"bs{bs}_mean_unique_experts"] = round(val, 2)
            r[f"bs{bs}_activation_pct"] = round(val / num_experts * 100.0, 1)
        layer_rows.append(r)

    write_csv(RESULTS_DIR / "qwen4_moe_per_layer_experts.csv", layer_rows)
    return moe_rows, layer_rows


def main() -> None:
    _, _, lookup = build_benchmark_csvs()
    build_qwen4_moe_csvs(lookup)


if __name__ == "__main__":
    main()
