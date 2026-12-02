#!/usr/bin/env python3
"""QK-Norm x Scale 2x2 Factorial Study (`Qwen3-1.7B`, `Llama-3.2-3B`, `Qwen3-8B`, `Llama-3.1-8B`).

Executes all 4 cells of `TWO_BY_TWO_QKNORM_GRID` with atomic per-cell JSON checkpointing (`--resume`),
frozen-LLM checksum verification, 6-arm 4K WikiText-2 PPL, per-channel vs. per-token CopyEM,
and 4-model Triton `uint4/uint2` Unpack+RoPE systems scaling.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from chronokv import (
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    MockTokenizer,
    TWO_BY_TWO_QKNORM_GRID,
    TinyMockCausalLM,
    get_git_provenance,
    load_frozen_backbone_from_spec,
    load_wikitext_val_pool,
    snapshot_frozen_llm_checksums,
    verify_frozen_llm_unchanged,
)
from chronokv.qknorm_eval import compute_2x2_factorial_interaction, run_qknorm_single_cell


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_cell(
    backbone_key: str,
    *,
    out_dir: Path,
    is_mock: bool,
    resume: bool,
    n_ppl_windows: int,
    n_copy_eps: int,
    sys_repeats: int,
) -> dict[str, Any]:
    spec = TWO_BY_TWO_QKNORM_GRID[backbone_key]
    out_json = out_dir / f"qknorm_cell_{backbone_key}.json"
    if resume and out_json.is_file():
        existing = json.loads(out_json.read_text(encoding="utf-8"))
        if existing.get("completed_at_unix"):
            print(f"[Resume] Cell {backbone_key} already complete -> {out_json}", flush=True)
            return existing

    device = torch.device("cpu" if is_mock else ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu_name = "CPU_MOCK" if is_mock else (torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    t_c0 = time.perf_counter()
    if is_mock:
        tok = MockTokenizer(vocab_size=2048)
        llm = TinyMockCausalLM(
            vocab_size=2048,
            d_llm=128,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            use_qk_norm=spec.has_qk_norm,
        ).to(device).eval()
        for p in llm.parameters():
            p.requires_grad_(False)
        resolved_model = f"mock::{spec.model_id}"
    else:
        llm, tok, resolved_model = load_frozen_backbone_from_spec(spec, device=device)

    snap = snapshot_frozen_llm_checksums(llm)
    # Audits KV quantization physics, 4K PPL, CopyEM, and Triton systems (mock CPU router saves VRAM)
    router = BGE4SpanRouter(device="cpu", is_mock=True)
    cfg = ChronoKVConfig(
        prompt_family=spec.prompt_family,
        bridge_ratio=0.05,
        use_triton_kernel=(not is_mock),
        async_h2d_pipeline=(not is_mock),
        enable_layer_pipelining=(not is_mock),
        use_flex_attention=(not is_mock),
    )
    sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device=device)
    assert sys_ckv.trainable_parameter_count() == 0

    val_pool = load_wikitext_val_pool(tok, is_mock=is_mock)
    print(
        f"[QK-Norm 2x2 | {backbone_key}] Starting 2x2 cell (qk_norm={spec.has_qk_norm}, scale={spec.scale_tier}, model={resolved_model})...",
        flush=True,
    )
    metrics = run_qknorm_single_cell(
        sys_ckv,
        val_pool,
        n_ppl_windows=n_ppl_windows,
        n_copy_eps=n_copy_eps,
        sys_repeats=sys_repeats,
        is_mock=is_mock,
    )
    drift = verify_frozen_llm_unchanged(llm, snap)
    assert drift == 0.0, f"Frozen LLM checksum drifted by {drift}!"

    report: dict[str, Any] = {
        "backbone_key": backbone_key,
        "model_loaded": resolved_model,
        "has_qk_norm": spec.has_qk_norm,
        "scale_tier": spec.scale_tier,
        "gpu_name": gpu_name,
        "is_mock": is_mock,
        "trainable_params_r": 0,
        "frozen_llm_checksum_drift": drift,
        "git_provenance": get_git_provenance(REPO_ROOT),
        **metrics,
        "elapsed_sec": round(time.perf_counter() - t_c0, 2),
        "completed_at_unix": round(time.time(), 2),
    }
    _atomic_write_json(out_json, report)
    print(
        f"[QK-Norm 2x2 | {backbone_key} DONE in {report['elapsed_sec']}s] "
        f"tok_kurt={report['k_pre_outlier_audit']['summary']['token_kurtosis_mean']} | "
        f"ppl_collapse(PT-PC)={report['quant_axis_ablation_4k_ppl']['decomposition']['per_token_minus_per_channel_ppl_collapse']} | "
        f"copy_gain(PC-PT)={report['copy_em_axis_ablation']['per_channel_minus_per_token_em_gain']}",
        flush=True,
    )

    del sys_ckv, router, llm, tok
    from chronokv.bridge_kv import reset_flex_attention_cache
    reset_flex_attention_cache()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="ChronoKV 2x2 QK-Norm x Scale Factorial Runner")
    ap.add_argument("--backbones", type=str, default="qwen3_1.7b,llama32_3b,qwen3_8b,llama31_8b")
    ap.add_argument("--out-dir", type=Path, default=Path("evals/qknorm_ablation"))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--n-ppl-windows", type=int, default=8)
    ap.add_argument("--n-copy-eps", type=int, default=32)
    ap.add_argument("--sys-repeats", type=int, default=20)
    args = ap.parse_args()

    keys = [k.strip() for k in args.backbones.split(",") if k.strip()]
    for k in keys:
        if k not in TWO_BY_TWO_QKNORM_GRID:
            raise ValueError(f"Unknown backbone {k!r}; choose from {sorted(TWO_BY_TWO_QKNORM_GRID)}")

    t0 = time.perf_counter()
    cells: dict[str, Any] = {}
    for k in keys:
        cells[k] = run_cell(
            k,
            out_dir=args.out_dir,
            is_mock=args.mock,
            resume=args.resume,
            n_ppl_windows=args.n_ppl_windows,
            n_copy_eps=args.n_copy_eps,
            sys_repeats=args.sys_repeats,
        )

    master = {
        "study": "qknorm_2x2_ablation",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "factorial_2x2_analysis": compute_2x2_factorial_interaction(cells),
        "cells": cells,
    }
    summary_path = args.out_dir / "qknorm_2x2_master_summary.json"
    _atomic_write_json(summary_path, master)
    print(f"\n=== QK-NORM 2x2 SUMMARY ({master['elapsed_sec']}s) -> {summary_path} ===", flush=True)
    print(json.dumps(master["factorial_2x2_analysis"], indent=2), flush=True)


if __name__ == "__main__":
    main()
