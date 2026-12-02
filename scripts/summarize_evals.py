#!/usr/bin/env python3
"""Print clean Markdown summary tables directly from raw JSON logs in evals/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL_LABELS = {
    "qwen3_1.7b": "Qwen3-1.7B",
    "llama31_8b": "Llama-3.1-8B",
    "qwen3_8b": "Qwen3-8B",
}


def summarize_serving_and_longbench(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data["results"]

    lines: list[str] = []
    lines.append("## 8K Cold-Pool TTFT Scaling (k=32, p50 ms)")
    lines.append("")
    lines.append(
        "| Model | Br-5% (NP / Pipe) | CB-4K2V-5% (iso-mem) | CB-BF16-Pipe-5% | Raw-Text | Br5 vs CB-4K2V | Br5 vs CB-BF16 | Br5 vs Raw |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for key, label in MODEL_LABELS.items():
        if key not in results:
            continue
        k32 = results[key]["cold_pool_scaling_and_pipelining"]["by_k"]["k32"]
        ttft = k32["e2e_ttft_ms"]
        sp = k32["e2e_speedups_p50"]
        br5_np = ttft["bridge_5pct_non_pipelined"]["p50"]
        br5_pipe = ttft["bridge_5pct_layer_pipelined"]["p50"]
        cb4k = ttft["cacheblend_4k2v_5pct"]["p50"]
        cb_bf16 = ttft["cacheblend_bf16_pipelined_5pct"]["p50"]
        raw = ttft["raw_text"]["p50"]
        lines.append(
            f"| `{label}` | {br5_np:.1f} / {br5_pipe:.1f} | {cb4k:.1f} | {cb_bf16:.1f} | {raw:,.1f} | "
            f"{sp['pipelined_br5_vs_cb4k2v_5_iso']:.2f}x | {sp['pipelined_br5_vs_cb_bf16_pipelined_5_iso']:.2f}x | "
            f"{sp['pipelined_br5_vs_raw']:.2f}x |"
        )

    lines.append("")
    lines.append("## LongBench Multi-Doc QA (4K-8K, N=150/model, Token F1)")
    lines.append("")
    lines.append("| Model | Static 4K2V | EPIC-15% | Query-Only 15% | Bridge-Dual 15% | CB-BF16-Pipe 15% | Raw-Text | Recovery |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for key, label in MODEL_LABELS.items():
        if key not in results:
            continue
        lb = results[key]["longbench_4k8k_multidoc"]["pooled"]["arms"]
        static = lb["static_4k2v"]["token_f1"]
        epic = lb["epic_15pct"]["token_f1"]
        qonly = lb["bridge_query_only_15pct"]["token_f1"]
        dual = lb["bridge_dual_15pct"]["token_f1"]
        cb = lb["cacheblend_bf16_15pct"]["token_f1"]
        raw = lb["raw_text"]["token_f1"]
        rec = 100.0 * dual / raw if raw > 0 else 0.0
        lines.append(
            f"| `{label}` | {static:.4f} | {epic:.4f} | {qonly:.4f} | {dual:.4f} | {cb:.4f} | {raw:.4f} | {rec:.1f}% |"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ChronoKV evaluation JSON logs.")
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "evals",
        help="Path to evals/ directory",
    )
    args = parser.parse_args()
    bench_path = args.eval_dir / "longbench_and_serving" / "benchmark_master_summary.json"
    if not bench_path.is_file():
        raise FileNotFoundError(f"Missing {bench_path}")
    print(summarize_serving_and_longbench(bench_path))


if __name__ == "__main__":
    main()
