"""CPU verification of the 2x2 QK-Norm x Scale factorial study and atomic resume."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from chronokv.qknorm_eval import compute_2x2_factorial_interaction  # noqa: E402
from eval_qknorm_ablation import run_cell  # noqa: E402


def test_qknorm_2x2_full_grid_mock_and_resume(tmp_path: Path) -> None:
    cells = {}
    for k in ("qwen3_1.7b", "llama32_3b", "qwen3_8b", "llama31_8b"):
        rep = run_cell(
            k,
            out_dir=tmp_path,
            is_mock=True,
            resume=False,
            n_ppl_windows=2,
            n_copy_eps=4,
            sys_repeats=2,
        )
        assert rep["trainable_params_r"] == 0
        assert rep["frozen_llm_checksum_drift"] == 0.0
        ppls = rep["quant_axis_ablation_4k_ppl"]["perplexity"]
        for arm, val in ppls.items():
            assert math.isfinite(val) and val > 0.0, f"Invalid PPL for {k}/{arm}: {val}"
        assert "chronokv_per_channel_4k2v" in rep["copy_em_axis_ablation"]["arms"]
        assert "naive_per_token_4k2v" in rep["copy_em_axis_ablation"]["arms"]
        assert (tmp_path / f"qknorm_cell_{k}.json").is_file()
        cells[k] = rep

    # Verify 2x2 factorial ANOVA interaction computation across all 4 cells
    anova = compute_2x2_factorial_interaction(cells)
    assert anova["complete_2x2"] is True
    for key in (
        "token_kurtosis_mean",
        "channel_rms_cv_mean",
        "per_token_minus_per_channel_ppl_collapse",
        "copy_em_per_channel_minus_per_token_gain",
        "triton_k32_unpack_rope_speedup",
    ):
        assert "main_effect_qknorm" in anova[key]
        assert "main_effect_scale" in anova[key]
        assert "interaction_qknorm_x_scale" in anova[key]

    # Verify atomic --resume skips completed cell
    rep_resumed = run_cell(
        "qwen3_1.7b",
        out_dir=tmp_path,
        is_mock=True,
        resume=True,
        n_ppl_windows=2,
        n_copy_eps=4,
        sys_repeats=2,
    )
    assert rep_resumed["completed_at_unix"] == cells["qwen3_1.7b"]["completed_at_unix"]
    raw_saved = json.loads((tmp_path / "qknorm_cell_qwen3_1.7b.json").read_text(encoding="utf-8"))
    assert raw_saved["backbone_key"] == "qwen3_1.7b"
