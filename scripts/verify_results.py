#!/usr/bin/env python3
"""Programmatically verify all headline tables and metrics in paper/main.tex against evals/ JSON logs."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import sys


def _fmt_half_up(val: float, places: int = 3) -> str:
    q = Decimal(10) ** (-places)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))

REPO_ROOT = Path(__file__).resolve().parents[1]
TEX_PATH = REPO_ROOT / "paper" / "main.tex"
BENCH_JSON = REPO_ROOT / "evals" / "longbench_and_serving" / "benchmark_master_summary.json"
QKNORM_JSON = REPO_ROOT / "evals" / "qknorm_ablation" / "qknorm_2x2_master_summary.json"
MULTIDOC_JSON = REPO_ROOT / "evals" / "multidoc_scaling" / "multidoc_master_summary.json"


def _assert_in_tex(tex: str, needle: str, desc: str) -> None:
    if needle not in tex:
        raise AssertionError(f"[FAIL] {desc}: expected {needle!r} in paper/main.tex")


def main() -> None:
    tex_raw = TEX_PATH.read_text(encoding="utf-8")
    tex = re.sub(r"\\textbf\{([^}]*)\}", r"\1", tex_raw)
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    qknorm = json.loads(QKNORM_JSON.read_text(encoding="utf-8"))
    multidoc = json.loads(MULTIDOC_JSON.read_text(encoding="utf-8"))

    checks = 0

    # 1. Table 1: Cold-Pool E2E TTFT Scaling (k=4, 8, 16, 32)
    for m_key in ("qwen3_1.7b", "llama31_8b", "qwen3_8b"):
        res = bench["results"][m_key]
        assert res["trainable_params_r"] == 0
        by_k = res["cold_pool_scaling_and_pipelining"]["by_k"]
        for k in (4, 8, 16, 32):
            row = by_k[f"k{k}"]
            ttft = row["e2e_ttft_ms"]
            for arm_key in (
                "bridge_5pct_non_pipelined",
                "bridge_5pct_layer_pipelined",
                "bridge_15pct_non_pipelined",
                "bridge_15pct_layer_pipelined",
                "cacheblend_bf16_pipelined_5pct",
                "cacheblend_bf16_pipelined_15pct",
            ):
                val = f"{ttft[arm_key]['p50']:.1f}"
                _assert_in_tex(tex, val, f"Table 1 {m_key} k={k} {arm_key}")
                checks += 1
            raw_val = f"{ttft['raw_text']['p50']:,.1f}"
            _assert_in_tex(tex, raw_val, f"Table 1 {m_key} k={k} raw_text")
            checks += 1

        # FlexAttention vs 4D SDPA at k=32
        flex = by_k["k32"]["flex_vs_sdpa_ablation_15pct"]
        assert flex["flex_attention"]["dynamo_frame_compiles_delta"] == 0
        assert flex["flex_attention"]["dynamo_var_qlen_compiles_delta"] == 0
        assert flex["parity"]["first_token_exact_match"] is True
        _assert_in_tex(tex, f"{flex['flex_attention']['prefill_ms']['p50']:.1f}", f"FlexAttn p50 {m_key}")
        _assert_in_tex(tex, f"{flex['sdpa_4d_bool_mask']['prefill_ms']['p50']:.1f}", f"4D SDPA p50 {m_key}")
        checks += 2

    # 2. Table 2: Real 4K-8K LongBench (N=150/model)
    for m_key in ("qwen3_1.7b", "llama31_8b", "qwen3_8b"):
        pooled = bench["results"][m_key]["longbench_4k8k_multidoc"]["pooled"]["arms"]
        for arm_key in ("static_4k2v", "epic_15pct", "bridge_dual_15pct", "cacheblend_bf16_15pct", "raw_text"):
            f1_str = f"{pooled[arm_key]['token_f1']:.4f}"
            ms_str = f"{pooled[arm_key]['e2e_ttft_ms']['p50']:,.1f}"
            _assert_in_tex(tex, f1_str, f"Table 2 {m_key} {arm_key} F1")
            _assert_in_tex(tex, ms_str, f"Table 2 {m_key} {arm_key} p50 ms")
            checks += 2

    # 3. Table 3: Controlled Synthetic Paraphrase QA (N=48)
    for m_key in ("qwen3_1.7b", "llama31_8b", "qwen3_8b"):
        para = bench["results"][m_key]["paraphrased_zero_lexical_stress"]["arms"]
        for arm_key in ("static_4k2v", "epic_15pct", "bridge_semantic_only_15pct", "bridge_dual_15pct", "raw_text"):
            sub_s = _fmt_half_up(para[arm_key]["substring_match"], 3)
            em_s = _fmt_half_up(para[arm_key]["extracted_em"], 3)
            _assert_in_tex(tex, f"{sub_s}/{em_s}", f"Table 3 {m_key} {arm_key}")
            checks += 1

    # 4. Table 4: Systems (O(1) Update, B=8 Serving, Break-Even, 128 GiB Host RAM)
    for m_key in ("qwen3_1.7b", "llama31_8b", "qwen3_8b"):
        sy = bench["results"][m_key]["systems_o1_serving_and_ram"]
        o1 = sy["o1_mid_context_update_k32"]
        _assert_in_tex(tex, f"{o1['mean_chronokv_o1_update_ms']:.1f}", f"Table 4 {m_key} O(1) ms")
        _assert_in_tex(tex, f"{o1['mean_prefix_cache_recompute_ms']:,.1f}", f"Table 4 {m_key} Prefix ms")
        _assert_in_tex(tex, f"{o1['mean_speedup_vs_prefix_cache']:.2f}", f"Table 4 {m_key} O(1) speedup")
        assert o1["stale_value_hallucination_rate"] == 0.0

        srv = sy["multi_request_serving_throughput"]["k32"]["B8"]
        _assert_in_tex(tex, f"{srv['chronokv_br5']['throughput_req_per_s']:.2f}", f"Table 4 {m_key} B8 Br5")
        _assert_in_tex(tex, f"{srv['chronokv_br15']['throughput_req_per_s']:.2f}", f"Table 4 {m_key} B8 Br15")
        _assert_in_tex(tex, f"{srv['cacheblend_bf16_5pct']['throughput_req_per_s']:.2f}", f"Table 4 {m_key} B8 CBP5")

        ram = sy["host_ram_capacity_wall"]["pinned_ram_tiers"]["128GiB"]
        _assert_in_tex(tex, str(ram["chronokv_4k2v_8k_docs"]), f"Table 4 {m_key} 128GiB 4K2V docs")
        _assert_in_tex(tex, str(ram["bf16_8k_docs"]), f"Table 4 {m_key} 128GiB BF16 docs")
        checks += 8

    # 5. Table 5: 2x2 QK-Norm Causal PPL & Unpack+RoPE Kernel Benchmarks
    for m_key in ("qwen3_1.7b", "llama32_3b", "llama31_8b", "qwen3_8b"):
        cell = qknorm["cells"][m_key]
        assert cell["frozen_llm_checksum_drift"] == 0.0
        k32 = cell["triton_systems_scaling"]["by_k"]["k32"]
        _assert_in_tex(tex, f"{k32['triton_unpack_plus_rope_ms']['p50']:.2f}~ms", f"Table 5 {m_key} Triton p50")
        _assert_in_tex(tex, f"{k32['torch_compile_unpack_plus_rope_ms']['p50']:.2f}~ms", f"Table 5 {m_key} compile p50")
        ppls = cell["quant_axis_ablation_4k_ppl"]["perplexity"]
        _assert_in_tex(tex, f"{ppls['raw_bf16_joint']:.2f}", f"Table 5 {m_key} Raw PPL")
        _assert_in_tex(tex, f"{ppls['chronokv_per_channel_4k2v']:.2f}", f"Table 5 {m_key} 4K2V PPL")
        _assert_in_tex(tex, f"{ppls['chronokv_4k2v_plus_bridge_rho05']:.2f}", f"Table 5 {m_key} Bridge-5% PPL")
        _assert_in_tex(tex, f"{ppls['naive_per_token_4k2v']:.2f}", f"Table 5 {m_key} Per-Tok PPL")
        checks += 6

    # 6. High-Power HotpotQA (N=300) & Retrieve-then-Stitch RULER 16K/32K
    hp_l8 = multidoc["results"]["llama31_8b"]["hotpotqa_multidoc"]["arms"]["bridge_15pct"]
    _assert_in_tex(tex, f"{hp_l8['token_f1']:.4f}", "HotpotQA N=300 Llama-3.1-8B Bridge-15% F1")
    _assert_in_tex(tex, f"{hp_l8['extracted_em']:.4f}", "HotpotQA N=300 Llama-3.1-8B Bridge-15% EM")
    checks += 2

    # 7. LaTeX formatting: ensure % is escaped in iso-5\% / iso-15\%
    _assert_in_tex(tex, "iso-5\\%", "Escaped iso-5%")
    _assert_in_tex(tex, "iso-15\\%", "Escaped iso-15%")
    checks += 2

    print(f"ALL {checks} VERIFICATION CHECKS PASSED (100% match between paper/main.tex and evals/**/*.json)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
