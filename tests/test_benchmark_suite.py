"""CPU verification of the end-to-end benchmark suite (cold-pool scaling, 4K-8K LongBench, paraphrase, O(1) update, serving)."""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_benchmark_suite import run_backbone  # noqa: E402


def test_benchmark_suite_full_mock_and_resume(tmp_path: Path) -> None:
    rep = run_backbone(
        "qwen3_1.7b",
        stages={"scaling", "longcontext", "systems"},
        out_dir=tmp_path,
        longbench_n=3,
        paraphrase_n=4,
        scaling_repeats=2,
        seed=2028,
        is_mock=True,
        resume=False,
    )
    assert rep["trainable_params_r"] == 0
    assert rep["frozen_llm_checksum_drift"] == 0.0
    assert "k8" in rep["cold_pool_scaling_and_pipelining"]["by_k"]
    assert "flex_attention" in rep["cold_pool_scaling_and_pipelining"]["by_k"]["k8"]["flex_vs_sdpa_ablation_15pct"]

    lc = rep["longbench_4k8k_multidoc"]
    assert set(lc["tasks"].keys()) == {"hotpotqa", "2wikimqa", "musique"}
    assert "cacheblend_bf16_15pct" in lc["pooled"]["arms"]
    assert "bridge_semantic_only_15pct" in lc["pooled"]["arms"]
    assert "holm_bonferroni_adjusted_p" in lc["pooled"]["significance_f1"]

    para = rep["paraphrased_zero_lexical_stress"]
    assert "bridge_semantic_only_15pct" in para["arms"]
    assert "bridge_lexical_idf_only_15pct" in para["arms"]

    sy = rep["systems_o1_serving_and_ram"]
    assert sy["o1_mid_context_update_k32"]["mean_speedup_vs_prefix_cache"] > 0.0
    assert "B2" in sy["multi_request_serving_throughput"]["k4"]
    assert sy["host_ram_capacity_wall"]["pinned_ram_tiers"]["64GiB"]["capacity_multiplier"] >= 4.0

    # Verify atomic resume skips recomputation
    rep2 = run_backbone(
        "qwen3_1.7b",
        stages={"scaling", "longcontext", "systems"},
        out_dir=tmp_path,
        longbench_n=3,
        paraphrase_n=4,
        scaling_repeats=2,
        seed=2028,
        is_mock=True,
        resume=True,
    )
    assert rep2["completed_at_unix"] == rep["completed_at_unix"]
