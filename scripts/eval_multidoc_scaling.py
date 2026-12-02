#!/usr/bin/env python3
"""High-Power Fair Multi-Document & End-to-End Scaling Benchmark Suite for ChronoKV.

Evaluates frozen LLM backbones across three zero-leakage studies:
  1. Honest End-to-End TTFT Scaling (k in {4, 8, 16, 32}, 1K-8K memory tokens):
     Includes pinned PCIe H2D + Triton uint4/uint2 unpack+RoPE (`total_assemble_ms`) + fused prefill
     comparing Static 4K2V, EPIC/LegoLink (5/15%), Dual-Mechanism Bridge-KV (5/15%), Fair Single-Pass
     CacheBlend (5/15%, FlashAttention `is_causal=True` Layer-0), and Raw-Text.
  2. High-Power Multi-Document QA (HotpotQA Distractor k=10, N=300, fresh seed=2027):
     Budget-matched head-to-head across rho in {5%, 10%, 15%}: Static 4K2V vs EPIC (LegoLink, boundary-only)
     vs Bridge-KV (query-only ablation) vs Bridge-KV (dual) vs Fair CacheBlend (is_causal=True) vs Raw-Text,
     with true E2E TTFT, paired Student-t TOST (df = N - 1), paired permutation tests, and uniform Holm-Bonferroni.
  3. High-Power Fresh-Seed Randomized-Offset RULER 16K & 32K (mk_niah N=100, vt N=60, seed=2027):
     Head-to-head across Static, EPIC (5/15%), Bridge-KV query-only (15%), Bridge-KV dual (5/15%),
     Fair CacheBlend (5/15%), and Raw-Text with exact McNemar + uniform Holm-Bonferroni.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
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
    build_ruler_episodes,
    compute_qa_metrics,
    encode_text,
    get_git_provenance,
    holm_bonferroni_adjust,
    load_frozen_backbone_from_spec,
    load_wikitext_val_pool,
    paired_bootstrap_ci95,
    sanitize_page_tokens,
    snapshot_frozen_llm_checksums,
    tost_equivalence_test,
    verify_frozen_llm_unchanged,
)
def _dist_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    s = sorted(float(x) for x in vals)
    n = len(s)
    p50 = s[n // 2] if (n % 2 == 1) else 0.5 * (s[n // 2 - 1] + s[n // 2])
    p95 = s[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    return {"mean": round(sum(s) / n, 3), "p50": round(p50, 3), "p95": round(p95, 3)}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_hotpotqa_eval(n_items: int = 300, *, seed: int = 2027, is_mock: bool = False) -> list[dict[str, Any]]:
    if is_mock:
        return [
            {
                "id": f"mock_hp_{i}",
                "type": "bridge" if i % 2 == 0 else "comparison",
                "question": f"Which city hosts the headquarters of Entity_{i}?",
                "answer": f"City_{i}",
                "passages": [
                    f"Document {j}: Unrelated entry {j} about geography and history."
                    if j not in (2, 7)
                    else (
                        f"Entity_{i}: Entity_{i} was founded by Partner_{i} in 1998."
                        if j == 2
                        else f"Partner_{i}: Partner_{i} moved its headquarters to City_{i} in 2005."
                    )
                    for j in range(10)
                ],
            }
            for i in range(4)
        ]

    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    indices = list(range(len(ds)))
    rng = random.Random(int(seed))
    rng.shuffle(indices)

    items: list[dict[str, Any]] = []
    for idx in indices:
        row = ds[int(idx)]
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        ctx = row.get("context", {})
        titles = list(ctx.get("title", []))
        sents_list = list(ctx.get("sentences", []))
        if not q or not ans or len(titles) < 4:
            continue
        passages: list[str] = []
        for title, sents in zip(titles, sents_list):
            body = " ".join(str(s).strip() for s in sents if str(s).strip())
            if body:
                passages.append(f"[{title}]\n{body}")
        if len(passages) < 4:
            continue
        items.append(
            {
                "id": str(row.get("id", idx)),
                "type": str(row.get("type", "bridge")),
                "question": q,
                "answer": ans,
                "passages": passages[:10],
            }
        )
        if len(items) >= int(n_items):
            break
    return items


@torch.no_grad()
def run_e2e_ttft_scaling(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    k_values: tuple[int, ...] = (4, 8, 16, 32),
    repeats: int = 12,
    warmup: int = 3,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Measure honest End-to-End TTFT (pinned H2D + Triton unpack+RoPE + single-pass prefill) across k=4..32."""
    tok = sys_ckv.tokenizer
    device = sys_ckv.device
    eff_ks = (2, 4) if is_mock else tuple(int(k) for k in k_values)
    eff_rep = 2 if is_mock else int(repeats)
    eff_warm = 1 if is_mock else int(warmup)
    p_sz = 48 if is_mock else int(sys_ckv.cfg.page_size)

    max_k = max(eff_ks)
    pages = [
        sanitize_page_tokens(val_pool[i * p_sz : (i + 1) * p_sz], tok, max_len=p_sz, ensure_sep=True)
        for i in range(max_k)
    ]
    # Stage pages on pinned host RAM (real offloading workload!)
    all_recs = [
        sys_ckv.encode_page_record(p, page_id=i, stage_on_cpu=(device.type == "cuda" and not is_mock))[0]
        for i, p in enumerate(pages)
    ]
    q_txt = "Summarize the key numeric facts and relationships across the retrieved context pages."
    q_ids = torch.tensor([encode_text(sys_ckv.build_closed_query_prompt(q_txt), tok)], dtype=torch.long, device=device)

    out: dict[str, Any] = {}
    for k in eff_ks:
        sel = all_recs[:k]
        raw_pages = [r.token_ids for r in sel]

        # Warmup
        for _ in range(eff_warm):
            k0, v0, _ = sys_ckv.assemble_and_bridge_kv(sel, q_ids, enable_bridge=False)
            sys_ckv.decode_from_assembled_kv(k0, v0, q_ids, max_new_tokens=1)
            sys_ckv.decode_with_query_fused_bridge(sel, k0, v0, q_ids, question_text=q_txt, bridge_ratio=0.05, selection_mode="boundary_only", max_new_tokens=1)
            sys_ckv.decode_with_query_fused_bridge(sel, k0, v0, q_ids, question_text=q_txt, bridge_ratio=0.05, selection_mode="dual", max_new_tokens=1)
            sys_ckv.decode_with_cacheblend_fused(sel, k0, v0, q_ids, recompute_ratio=0.05, max_new_tokens=1)
            sys_ckv.decode_with_cacheblend_fused(sel, k0, v0, q_ids, recompute_ratio=0.15, max_new_tokens=1)
            sys_ckv.generate_raw_text(raw_pages, q_txt, max_new_tokens=1)

        asm_ms_l: list[float] = []
        prefill_by_arm: dict[str, list[float]] = {
            a: []
            for a in (
                "static_4k2v",
                "epic_5pct",
                "epic_15pct",
                "bridge_5pct",
                "bridge_15pct",
                "cacheblend_5pct_fair",
                "cacheblend_15pct_fair",
                "raw_text",
            )
        }
        e2e_by_arm: dict[str, list[float]] = {a: [] for a in prefill_by_arm}
        t_mem = 0

        for _ in range(eff_rep):
            k0, v0, st_asm = sys_ckv.assemble_and_bridge_kv(sel, q_ids, enable_bridge=False)
            t_mem = int(k0.shape[2])
            asm_ms = float(st_asm["total_assemble_ms"])
            asm_ms_l.append(asm_ms)

            _, s_st = sys_ckv.decode_from_assembled_kv(k0, v0, q_ids, max_new_tokens=1)
            p_st = float(s_st["query_prefill_ms"])
            prefill_by_arm["static_4k2v"].append(p_st)
            e2e_by_arm["static_4k2v"].append(asm_ms + p_st)

            for name, rho, mode in (
                ("epic_5pct", 0.05, "boundary_only"),
                ("epic_15pct", 0.15, "boundary_only"),
                ("bridge_5pct", 0.05, "dual"),
                ("bridge_15pct", 0.15, "dual"),
            ):
                _, s_b = sys_ckv.decode_with_query_fused_bridge(
                    sel, k0, v0, q_ids, question_text=q_txt, bridge_ratio=rho, selection_mode=mode, max_new_tokens=1
                )
                pb = float(s_b["fused_bridge_prefill_ms"])
                prefill_by_arm[name].append(pb)
                e2e_by_arm[name].append(asm_ms + pb)

            for name, rho in (("cacheblend_5pct_fair", 0.05), ("cacheblend_15pct_fair", 0.15)):
                _, s_cb = sys_ckv.decode_with_cacheblend_fused(
                    sel, k0, v0, q_ids, recompute_ratio=rho, max_new_tokens=1
                )
                pc = float(s_cb["fused_cacheblend_prefill_ms"])
                prefill_by_arm[name].append(pc)
                e2e_by_arm[name].append(asm_ms + pc)

            _, s_rw = sys_ckv.generate_raw_text(raw_pages, q_txt, max_new_tokens=1)
            pr = float(s_rw["ttft_ms"])
            prefill_by_arm["raw_text"].append(pr)
            e2e_by_arm["raw_text"].append(pr)

        b05_e2e = _dist_stats(e2e_by_arm["bridge_5pct"])["p50"]
        b15_e2e = _dist_stats(e2e_by_arm["bridge_15pct"])["p50"]
        cb05_e2e = _dist_stats(e2e_by_arm["cacheblend_5pct_fair"])["p50"]
        cb15_e2e = _dist_stats(e2e_by_arm["cacheblend_15pct_fair"])["p50"]
        raw_e2e = _dist_stats(e2e_by_arm["raw_text"])["p50"]

        out[f"k{k}"] = {
            "k_pages": k,
            "t_mem": t_mem,
            "pinned_h2d_plus_triton_assemble_ms": _dist_stats(asm_ms_l),
            "prefill_only_ms": {a: _dist_stats(v) for a, v in prefill_by_arm.items()},
            "e2e_ttft_ms_including_h2d_triton": {a: _dist_stats(v) for a, v in e2e_by_arm.items()},
            "e2e_speedup_summary_p50": {
                "bridge5_vs_cacheblend5_iso": round(cb05_e2e / max(1e-6, b05_e2e), 3),
                "bridge15_vs_cacheblend15_iso": round(cb15_e2e / max(1e-6, b15_e2e), 3),
                "bridge5_vs_cacheblend15": round(cb15_e2e / max(1e-6, b05_e2e), 3),
                "bridge5_vs_raw_text": round(raw_e2e / max(1e-6, b05_e2e), 3),
                "bridge15_vs_raw_text": round(raw_e2e / max(1e-6, b15_e2e), 3),
            },
        }
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


@torch.no_grad()
def run_hotpotqa_head_to_head(
    sys_ckv: ChronoKVSystem,
    *,
    n_items: int = 300,
    seed: int = 2027,
    is_mock: bool = False,
) -> dict[str, Any]:
    """High-power HotpotQA k=10 head-to-head: Static vs EPIC (5/10/15%) vs Bridge-KV (query-only + dual 5/10/15%) vs Fair CacheBlend (5/10/15%) vs Raw-Text."""
    tok = sys_ckv.tokenizer
    device = sys_ckv.device
    items = load_hotpotqa_eval(n_items=n_items, seed=seed, is_mock=is_mock)

    arms = (
        "static_4k2v",
        "epic_5pct",
        "epic_10pct",
        "epic_15pct",
        "bridge_query_only_15pct",
        "bridge_5pct",
        "bridge_10pct",
        "bridge_15pct",
        "bridge_15pct_rev_order",
        "cacheblend_5pct_fair",
        "cacheblend_10pct_fair",
        "cacheblend_15pct_fair",
        "raw_text",
    )
    metrics_by_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    e2e_ttft_by_arm: dict[str, list[float]] = {a: [] for a in arms}
    prefill_by_arm: dict[str, list[float]] = {a: [] for a in arms}
    assemble_ms_list: list[float] = []
    t_mem_list: list[int] = []

    for item in items:
        q_txt = item["question"]
        gold = item["answer"]

        clean_pages = [
            sanitize_page_tokens(encode_text(p_txt, tok), tok, max_len=sys_ckv.cfg.page_size, ensure_sep=True)
            for p_txt in item["passages"]
        ]
        recs = [
            sys_ckv.encode_page_record(p_ids, page_id=i, stage_on_cpu=(device.type == "cuda" and not is_mock))[0]
            for i, p_ids in enumerate(clean_pages)
        ]
        q_ids = torch.tensor(
            [encode_text(sys_ckv.build_closed_query_prompt(q_txt), tok)], dtype=torch.long, device=device
        )

        k_0, v_0, st_asm = sys_ckv.assemble_and_bridge_kv(recs, q_ids, enable_bridge=False)
        asm_ms = float(st_asm["total_assemble_ms"])
        assemble_ms_list.append(asm_ms)
        t_mem_list.append(int(k_0.shape[2]))

        preds: dict[str, str] = {}

        pr_st, st_0 = sys_ckv.decode_from_assembled_kv(k_0, v_0, q_ids, max_new_tokens=24)
        preds["static_4k2v"] = pr_st
        prefill_by_arm["static_4k2v"].append(float(st_0["query_prefill_ms"]))
        e2e_ttft_by_arm["static_4k2v"].append(asm_ms + float(st_0["query_prefill_ms"]))

        for arm_n, rho, mode in (
            ("epic_5pct", 0.05, "boundary_only"),
            ("epic_10pct", 0.10, "boundary_only"),
            ("epic_15pct", 0.15, "boundary_only"),
            ("bridge_query_only_15pct", 0.15, "query_only"),
            ("bridge_5pct", 0.05, "dual"),
            ("bridge_10pct", 0.10, "dual"),
            ("bridge_15pct", 0.15, "dual"),
        ):
            pr_b, st_b = sys_ckv.decode_with_query_fused_bridge(
                recs, k_0, v_0, q_ids, question_text=q_txt, bridge_ratio=rho, selection_mode=mode, max_new_tokens=24, inplace=False
            )
            preds[arm_n] = pr_b
            pb = float(st_b["fused_bridge_prefill_ms"])
            prefill_by_arm[arm_n].append(pb)
            e2e_ttft_by_arm[arm_n].append(asm_ms + pb)

        # Reversed document order for paired Student-t TOST (df = N - 1)
        recs_rev = list(reversed(recs))
        k_rev, v_rev, st_asm_rev = sys_ckv.assemble_and_bridge_kv(recs_rev, q_ids, enable_bridge=False)
        pr_rev, st_rev = sys_ckv.decode_with_query_fused_bridge(
            recs_rev, k_rev, v_rev, q_ids, question_text=q_txt, bridge_ratio=0.15, selection_mode="dual", max_new_tokens=24
        )
        preds["bridge_15pct_rev_order"] = pr_rev
        prefill_by_arm["bridge_15pct_rev_order"].append(float(st_rev["fused_bridge_prefill_ms"]))
        e2e_ttft_by_arm["bridge_15pct_rev_order"].append(
            float(st_asm_rev["total_assemble_ms"]) + float(st_rev["fused_bridge_prefill_ms"])
        )
        del k_rev, v_rev

        for arm_n, rho in (
            ("cacheblend_5pct_fair", 0.05),
            ("cacheblend_10pct_fair", 0.10),
            ("cacheblend_15pct_fair", 0.15),
        ):
            pr_cb, st_cb = sys_ckv.decode_with_cacheblend_fused(
                recs, k_0, v_0, q_ids, recompute_ratio=rho, max_new_tokens=24, inplace=False
            )
            preds[arm_n] = pr_cb
            pc = float(st_cb["fused_cacheblend_prefill_ms"])
            prefill_by_arm[arm_n].append(pc)
            e2e_ttft_by_arm[arm_n].append(asm_ms + pc)

        pr_rw, st_rw = sys_ckv.generate_raw_text(clean_pages, q_txt, max_new_tokens=24)
        preds["raw_text"] = pr_rw
        prefill_by_arm["raw_text"].append(float(st_rw["ttft_ms"]))
        e2e_ttft_by_arm["raw_text"].append(float(st_rw["ttft_ms"]))

        for arm_n, pr_txt in preds.items():
            qm = compute_qa_metrics(pr_txt, gold)
            metrics_by_arm[arm_n].append(
                {
                    "token_f1": float(qm["token_f1"]),
                    "substring_match": float(qm["substring_match"]),
                    "extracted_em": float(qm["extracted_em"]),
                }
            )

    def _m(arm: str, key: str) -> float:
        vals = [r[key] for r in metrics_by_arm[arm]]
        return round(sum(vals) / max(1, len(vals)), 4)

    def _f1(arm: str) -> list[float]:
        return [r["token_f1"] for r in metrics_by_arm[arm]]

    comps = {
        "bridge15_vs_static": paired_bootstrap_ci95(_f1("bridge_15pct"), _f1("static_4k2v"), seed=seed, binary=False),
        "bridge15_vs_epic15": paired_bootstrap_ci95(_f1("bridge_15pct"), _f1("epic_15pct"), seed=seed + 1, binary=False),
        "bridge15_vs_query_only15": paired_bootstrap_ci95(_f1("bridge_15pct"), _f1("bridge_query_only_15pct"), seed=seed + 2, binary=False),
        "bridge15_vs_cacheblend15": paired_bootstrap_ci95(_f1("bridge_15pct"), _f1("cacheblend_15pct_fair"), seed=seed + 3, binary=False),
        "bridge10_vs_cacheblend10": paired_bootstrap_ci95(_f1("bridge_10pct"), _f1("cacheblend_10pct_fair"), seed=seed + 4, binary=False),
        "bridge5_vs_cacheblend5": paired_bootstrap_ci95(_f1("bridge_5pct"), _f1("cacheblend_5pct_fair"), seed=seed + 5, binary=False),
        "bridge5_vs_epic5": paired_bootstrap_ci95(_f1("bridge_5pct"), _f1("epic_5pct"), seed=seed + 6, binary=False),
    }
    holm_p = holm_bonferroni_adjust({k: float(v["p_value"]) for k, v in comps.items()})

    return {
        "benchmark": "hotpotqa_distractor_val_k10",
        "seed": int(seed),
        "n_items": len(items),
        "mean_t_mem": round(sum(t_mem_list) / max(1, len(t_mem_list)), 1),
        "pinned_h2d_plus_triton_assemble_ms": _dist_stats(assemble_ms_list),
        "arms": {
            a: {
                "token_f1": _m(a, "token_f1"),
                "substring_match": _m(a, "substring_match"),
                "extracted_em": _m(a, "extracted_em"),
                "prefill_only_ms": _dist_stats(prefill_by_arm[a]),
                "e2e_ttft_ms_including_h2d_triton": _dist_stats(e2e_ttft_by_arm[a]),
            }
            for a in arms
        },
        "significance_f1": {
            **comps,
            "holm_bonferroni_adjusted_p": holm_p,
        },
        "order_invariance_student_t_tost_f1": tost_equivalence_test(
            _f1("bridge_15pct"), _f1("bridge_15pct_rev_order"), margin=0.05
        ),
    }


@torch.no_grad()
def run_ruler_head_to_head(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    context_lengths: tuple[int, ...] = (16384, 32768),
    mk_niah_eps: int = 100,
    vt_eps: int = 60,
    seed: int = 2027,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Fresh-seed randomized-offset RULER 16K/32K comparing Static, EPIC (5/15%), Bridge query-only (15%), Bridge dual (5/15%), CacheBlend (5/15%), Raw-Text."""
    tok = sys_ckv.tokenizer
    router = sys_ckv.router
    device = sys_ckv.device

    eff_lengths = (1024, 2048) if is_mock else tuple(int(c) for c in context_lengths)
    eff_mk = 2 if is_mock else int(mk_niah_eps)
    eff_vt = 2 if is_mock else int(vt_eps)
    arms = (
        "static_4k2v",
        "epic_5pct",
        "epic_15pct",
        "bridge_query_only_15pct",
        "bridge_5pct",
        "bridge_15pct",
        "cacheblend_5pct_fair",
        "cacheblend_15pct_fair",
        "raw_text",
    )

    out_by_ctx: dict[str, Any] = {}
    for ctx_len in eff_lengths:
        ctx_key = f"{ctx_len // 1024}k" if ctx_len >= 1024 else str(ctx_len)
        eps_mk = build_ruler_episodes(
            tok, val_pool, context_tokens=ctx_len, tasks=("mk_niah",), episodes_per_task=eff_mk, page_size=sys_ckv.cfg.page_size, seed=seed, is_mock=is_mock
        )
        eps_vt = build_ruler_episodes(
            tok, val_pool, context_tokens=ctx_len, tasks=("vt",), episodes_per_task=eff_vt, page_size=sys_ckv.cfg.page_size, seed=seed + 100, is_mock=is_mock
        )
        all_eps = eps_mk + eps_vt

        by_t: dict[str, dict[str, list[dict[str, float]]]] = {t: {a: [] for a in arms} for t in ("mk_niah", "vt")}
        recalls: dict[str, list[float]] = {"mk_niah": [], "vt": []}
        e2e_lat: dict[str, list[float]] = {a: [] for a in arms}

        for ep in all_eps:
            t_name = ep["task"]
            clean_r = [sanitize_page_tokens(p, tok, max_len=sys_ckv.cfg.page_size, ensure_sep=True) for p in ep["pages"]]
            bge_r = router.encode_book_pages([tok.decode(p, skip_special_tokens=True) for p in clean_r])
            top4_r = sorted(router.route_top_k(ep["route_query"], bge_r, k=min(4, len(clean_r)))[0])
            gold_set = set(ep["gold_pages"])
            recalls[t_name].append(len(gold_set & set(top4_r)) / max(1, len(gold_set)))

            recs_r = [
                sys_ckv.encode_page_record(clean_r[i], page_id=i, stage_on_cpu=(device.type == "cuda" and not is_mock))[0]
                for i in top4_r
            ]
            q_ids = torch.tensor(
                [encode_text(sys_ckv.build_closed_query_prompt(ep["question"]), tok)], dtype=torch.long, device=device
            )

            k_0, v_0, st_asm = sys_ckv.assemble_and_bridge_kv(recs_r, q_ids, enable_bridge=False)
            asm_ms = float(st_asm["total_assemble_ms"])

            preds: dict[str, str] = {}
            pr_0, st_0 = sys_ckv.decode_from_assembled_kv(k_0, v_0, q_ids, max_new_tokens=20)
            preds["static_4k2v"] = pr_0
            e2e_lat["static_4k2v"].append(asm_ms + float(st_0["query_prefill_ms"]))

            for arm_n, rho, mode in (
                ("epic_5pct", 0.05, "boundary_only"),
                ("epic_15pct", 0.15, "boundary_only"),
                ("bridge_query_only_15pct", 0.15, "query_only"),
                ("bridge_5pct", 0.05, "dual"),
                ("bridge_15pct", 0.15, "dual"),
            ):
                pr_b, st_b = sys_ckv.decode_with_query_fused_bridge(
                    recs_r, k_0, v_0, q_ids, question_text=ep["question"], bridge_ratio=rho, selection_mode=mode, max_new_tokens=20, inplace=False
                )
                preds[arm_n] = pr_b
                e2e_lat[arm_n].append(asm_ms + float(st_b["fused_bridge_prefill_ms"]))

            for arm_n, rho in (("cacheblend_5pct_fair", 0.05), ("cacheblend_15pct_fair", 0.15)):
                pr_cb, st_cb = sys_ckv.decode_with_cacheblend_fused(
                    recs_r, k_0, v_0, q_ids, recompute_ratio=rho, max_new_tokens=20, inplace=False
                )
                preds[arm_n] = pr_cb
                e2e_lat[arm_n].append(asm_ms + float(st_cb["fused_cacheblend_prefill_ms"]))

            pr_rw, st_rw = sys_ckv.generate_raw_text([clean_r[i] for i in top4_r], ep["question"], max_new_tokens=20)
            preds["raw_text"] = pr_rw
            e2e_lat["raw_text"].append(float(st_rw["ttft_ms"]))

            for arm_n, pr_txt in preds.items():
                qm = compute_qa_metrics(pr_txt, ep["gold"])
                by_t[t_name][arm_n].append(
                    {"extracted_em": float(qm["extracted_em"]), "substring_match": float(qm["substring_match"])}
                )

        ctx_summary: dict[str, Any] = {
            "context_tokens": ctx_len,
            "seed": int(seed),
            "needle_placement": "randomized_collision_free_intra_page",
            "e2e_ttft_ms_including_h2d_triton": {a: _dist_stats(e2e_lat[a]) for a in arms},
            "tasks": {},
        }
        pvals: dict[str, float] = {}
        for t_name in ("mk_niah", "vt"):
            def _sub(a: str) -> list[float]:
                return [r["substring_match"] for r in by_t[t_name][a]]

            sigs = {
                "bridge5_vs_static": paired_bootstrap_ci95(_sub("bridge_5pct"), _sub("static_4k2v"), seed=seed + ctx_len, binary=True),
                "bridge5_vs_epic5": paired_bootstrap_ci95(_sub("bridge_5pct"), _sub("epic_5pct"), seed=seed + ctx_len + 1, binary=True),
                "bridge5_vs_cb5": paired_bootstrap_ci95(_sub("bridge_5pct"), _sub("cacheblend_5pct_fair"), seed=seed + ctx_len + 2, binary=True),
                "bridge15_vs_epic15": paired_bootstrap_ci95(_sub("bridge_15pct"), _sub("epic_15pct"), seed=seed + ctx_len + 3, binary=True),
                "bridge15_vs_cb15": paired_bootstrap_ci95(_sub("bridge_15pct"), _sub("cacheblend_15pct_fair"), seed=seed + ctx_len + 4, binary=True),
            }
            for k_s, v_s in sigs.items():
                pvals[f"{t_name}_{k_s}"] = float(v_s["p_value"])

            ctx_summary["tasks"][t_name] = {
                "n": len(by_t[t_name]["static_4k2v"]),
                "retrieval_recall_at_4": round(sum(recalls[t_name]) / max(1, len(recalls[t_name])), 4),
                "arms": {
                    a: {
                        "extracted_em": round(sum(r["extracted_em"] for r in by_t[t_name][a]) / max(1, len(by_t[t_name][a])), 4),
                        "substring_match": round(sum(r["substring_match"] for r in by_t[t_name][a]) / max(1, len(by_t[t_name][a])), 4),
                    }
                    for a in arms
                },
                "significance_sub": sigs,
            }
        ctx_summary["holm_bonferroni_adjusted_p"] = holm_bonferroni_adjust(pvals)
        out_by_ctx[ctx_key] = ctx_summary
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out_by_ctx


def _run_backbone(
    bb_key: str,
    *,
    out_dir: Path,
    hotpot_n: int,
    mk_niah_eps: int,
    vt_eps: int,
    seed: int,
    is_mock: bool,
    resume: bool,
) -> dict[str, Any]:
    out_path = out_dir / f"eval_{bb_key}.json"
    if resume and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("e2e_ttft_scaling_k4_to_k32") and existing.get("hotpotqa_multidoc") and existing.get("ruler_randomized_16k_32k"):
            print(f"[Eval | {bb_key}] Resuming completed checkpoint: {out_path}", flush=True)
            return existing

    spec = TWO_BY_TWO_QKNORM_GRID[bb_key]
    device = torch.device("cpu" if is_mock else ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu_name = "CPU_MOCK" if is_mock else (torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    t0 = time.perf_counter()

    if is_mock:
        tok = MockTokenizer(vocab_size=2048)
        llm = TinyMockCausalLM(
            vocab_size=2048, d_llm=128, num_layers=4, num_heads=4, num_kv_heads=2, use_qk_norm=spec.has_qk_norm
        ).to(device).eval()
        for p in llm.parameters():
            p.requires_grad_(False)
        model_loaded = f"mock::{spec.model_id}"
    else:
        llm, tok, model_loaded = load_frozen_backbone_from_spec(spec, device=device)

    snap = snapshot_frozen_llm_checksums(llm)
    router = BGE4SpanRouter(device=device, is_mock=is_mock)
    cfg = ChronoKVConfig(
        prompt_family=spec.prompt_family,
        bridge_ratio=0.05,
        bridge_max_tokens=0,
        use_triton_kernel=(device.type == "cuda" and not is_mock),
        async_h2d_pipeline=(device.type == "cuda" and not is_mock),
        pin_host_memory=(device.type == "cuda" and not is_mock),
    )
    sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device=device)
    assert sys_ckv.trainable_parameter_count() == 0
    val_pool = load_wikitext_val_pool(tok, is_mock=is_mock)

    # 1. Honest E2E TTFT Scaling k=4..32
    sc_partial = out_dir / f"eval_{bb_key}_scaling_partial.json"
    if resume and sc_partial.is_file():
        scaling_res = json.loads(sc_partial.read_text(encoding="utf-8"))
    else:
        print(f"[Eval | {bb_key}] Starting Honest E2E TTFT Scaling (k=4..32, pinned H2D + Triton + single-pass)...", flush=True)
        scaling_res = run_e2e_ttft_scaling(sys_ckv, val_pool, is_mock=is_mock)
        _atomic_write_json(sc_partial, scaling_res)
        if "k32" in scaling_res:
            print(f"[Eval | {bb_key}] Scaling k=32 E2E summary: {scaling_res['k32']['e2e_speedup_summary_p50']}", flush=True)

    # 2. High-Power HotpotQA k=10
    hp_partial = out_dir / f"eval_{bb_key}_hotpot_partial.json"
    if resume and hp_partial.is_file():
        hp_res = json.loads(hp_partial.read_text(encoding="utf-8"))
    else:
        print(f"[Eval | {bb_key}] Starting HotpotQA k=10 (N={hotpot_n}, seed={seed})...", flush=True)
        hp_res = run_hotpotqa_head_to_head(sys_ckv, n_items=hotpot_n, seed=seed, is_mock=is_mock)
        _atomic_write_json(hp_partial, hp_res)
        a = hp_res["arms"]
        print(
            f"[Eval | {bb_key}] HotpotQA DONE | F1: static={a['static_4k2v']['token_f1']:.4f} "
            f"epic15={a['epic_15pct']['token_f1']:.4f} qonly15={a['bridge_query_only_15pct']['token_f1']:.4f} "
            f"bridge5={a['bridge_5pct']['token_f1']:.4f} bridge15={a['bridge_15pct']['token_f1']:.4f} "
            f"cb5={a['cacheblend_5pct_fair']['token_f1']:.4f} cb15={a['cacheblend_15pct_fair']['token_f1']:.4f} "
            f"raw={a['raw_text']['token_f1']:.4f}",
            flush=True,
        )

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. High-Power Fresh-Seed Randomized RULER 16K/32K
    print(f"[Eval | {bb_key}] Starting Randomized RULER 16K/32K (mk_niah={mk_niah_eps}, vt={vt_eps}, seed={seed})...", flush=True)
    ruler_res = run_ruler_head_to_head(
        sys_ckv, val_pool, mk_niah_eps=mk_niah_eps, vt_eps=vt_eps, seed=seed, is_mock=is_mock
    )

    drift = verify_frozen_llm_unchanged(llm, snap)
    assert drift == 0.0

    report = {
        "backbone_key": bb_key,
        "model_loaded": model_loaded,
        "has_qk_norm": spec.has_qk_norm,
        "scale_tier": spec.scale_tier,
        "gpu_name": gpu_name,
        "is_mock": is_mock,
        "trainable_params_r": 0,
        "frozen_llm_checksum_drift": drift,
        "git_provenance": get_git_provenance(REPO_ROOT),
        "e2e_ttft_scaling_k4_to_k32": scaling_res,
        "hotpotqa_multidoc": hp_res,
        "ruler_randomized_16k_32k": ruler_res,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "completed_at_unix": round(time.time(), 2),
    }
    _atomic_write_json(out_path, report)
    del sys_ckv, router, llm, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="ChronoKV High-Power Fair Multi-Doc QA + RULER + Honest E2E TTFT Scaling")
    ap.add_argument("--backbones", type=str, default="qwen3_1.7b,llama31_8b")
    ap.add_argument("--out-dir", type=str, default="evals/multidoc_scaling")
    ap.add_argument("--hotpot-n", type=int, default=300)
    ap.add_argument("--mk-niah-eps", type=int, default=100)
    ap.add_argument("--vt-eps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bb_keys = [k.strip() for k in args.backbones.split(",") if k.strip()]

    t_all = time.perf_counter()
    results: dict[str, Any] = {}
    for bb_key in bb_keys:
        if bb_key not in TWO_BY_TWO_QKNORM_GRID:
            raise ValueError(f"Unknown backbone '{bb_key}'")
        results[bb_key] = _run_backbone(
            bb_key,
            out_dir=out_dir,
            hotpot_n=int(args.hotpot_n),
            mk_niah_eps=int(args.mk_niah_eps),
            vt_eps=int(args.vt_eps),
            seed=int(args.seed),
            is_mock=bool(args.mock),
            resume=bool(args.resume),
        )

    master = {
        "study": "multidoc_scaling_and_ruler",
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "backbones": list(results.keys()),
        "results": results,
    }
    master_path = out_dir / "multidoc_master_summary.json"
    _atomic_write_json(master_path, master)
    print(f"\n=== MULTIDOC MASTER SUMMARY ({master['elapsed_sec']}s) -> {master_path} ===", flush=True)


if __name__ == "__main__":
    main()
