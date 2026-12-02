#!/usr/bin/env python3
"""End-to-End Systems & Long-Context Evaluation Suite for ChronoKV (Frozen LLM Backbones).

Covers core systems and accuracy benchmarks on the 4K-8K context regime:
  1. Stage `scaling`: Cold 256-page host-pool E2E TTFT scaling (`k=4, 8, 16, 32`), unified single-pass `Static 4K2V`,
     Multi-Stage Layer-Range Pipelining (4K2V vs Native BF16 roofline), Native BF16 vs 4K2V CacheBlend (with true
     layer-by-layer EuroSys'25 pipelining), and `FlexAttention` BlockMask vs 4D Boolean SDPA ablation.
  2. Stage `longcontext`: Real 4K-8K (`k=16..32`) Multi-Doc QA across 3 LongBench benchmarks (`hotpotqa`, `2wikimqa`,
     `musique`) with 6-way mechanism ablation (`EPIC`, `Layer0-QK`, `Semantic BGE+QK`, `Lexical-IDF`, `Query-Only`,
     `Dual`), Native BF16 CacheBlend control, uniform Holm-Bonferroni significance, PLUS a zero-lexical-overlap
     Paraphrased QA stress test.
  3. Stage `systems`: Deterministic O(1) mid-context page update vs Prefix Caching (`k=32`), multi-request serving
     throughput (`B = 1, 4, 8`) with p50/p95/p99 latency & ingestion break-even, and Host-RAM Capacity Wall model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any
import zipfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from chronokv import (
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    MockTokenizer,
    StitchedPageSpan,
    TWO_BY_TWO_QKNORM_GRID,
    TinyMockCausalLM,
    apply_layer_pipelined_bridge_and_prefill,
    apply_query_fused_bridge_and_prefill,
    compute_qa_metrics,
    encode_text,
    estimate_chronokv_bytes_per_page,
    get_git_provenance,
    holm_bonferroni_adjust,
    load_frozen_backbone_from_spec,
    load_wikitext_val_pool,
    paired_bootstrap_ci95,
    sanitize_page_tokens,
    snapshot_frozen_llm_checksums,
    verify_frozen_llm_unchanged,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _dist_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    s = sorted(float(x) for x in vals)
    n = len(s)
    p50 = statistics.median(s)
    p95 = s[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    p99 = s[min(n - 1, int(math.ceil(0.99 * n)) - 1)]
    return {"mean": round(sum(s) / n, 3), "p50": round(p50, 3), "p95": round(p95, 3), "p99": round(p99, 3)}


def _load_longbench_task(task_name: str, *, n_items: int, seed: int, is_mock: bool) -> list[dict[str, Any]]:
    """Load real LongBench multi-doc QA JSONL (`hotpotqa`, `2wikimqa`, `musique`) directly via HF Hub zip."""
    if is_mock:
        items = []
        for i in range(max(2, min(n_items, 4))):
            docs = [f"Document {j}: General archival background paragraph {i}-{j} with standard notes." for j in range(16)]
            ans = f"Val{i:02d}"
            docs[9] = f"Document 9: The primary director of Initiative Orion-{i} is Leader {ans} appointed in 2024."
            items.append(
                {
                    "context": "\n\n".join(docs),
                    "question": f"Who is the primary director of Initiative Orion-{i}?",
                    "answers": [f"Leader {ans}"],
                    "task": task_name,
                }
            )
        return items

    from huggingface_hub import hf_hub_download

    zip_path = Path(hf_hub_download(repo_id="THUDM/LongBench", filename="data.zip", repo_type="dataset"))
    rows: list[dict[str, Any]] = []
    target_member = f"data/{task_name}.jsonl"
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(target_member) as fh:
            for line in fh:
                obj = json.loads(line.decode("utf-8"))
                ans_list = obj.get("answers", [])
                if isinstance(ans_list, str):
                    ans_list = [ans_list]
                ans_list = [str(a).strip() for a in ans_list if str(a).strip()]
                if obj.get("context") and obj.get("input") and ans_list:
                    rows.append(
                        {
                            "context": str(obj["context"]),
                            "question": str(obj["input"]).strip(),
                            "answers": ans_list,
                            "task": task_name,
                        }
                    )

    rng = random.Random(seed + sum(ord(c) for c in task_name) * 97)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    return [rows[i] for i in idxs[: min(int(n_items), len(idxs))]]


def _pack_context_into_pages(
    context_text: str,
    tokenizer: Any,
    *,
    page_size: int,
    max_pages: int,
    min_pages: int = 1,
) -> list[list[int]]:
    """Chunk long multi-doc context cleanly using standard LongBench middle truncation (head half + tail half)."""
    del min_pages
    toks = encode_text(context_text, tokenizer)
    sep_ids = [int(t) for t in encode_text("\n\n", tokenizer)]
    step = max(1, page_size - max(1, len(sep_ids)))
    cap_toks = max_pages * step
    if len(toks) > cap_toks:
        half = cap_toks // 2
        toks = toks[:half] + toks[-(cap_toks - half) :]
    pages: list[list[int]] = []
    for pos in range(0, len(toks), step):
        chunk = toks[pos : pos + step]
        if chunk:
            pages.append(sanitize_page_tokens(chunk, tokenizer, max_len=page_size, ensure_sep=True))
    return pages[:max_pages]


def _best_multi_answer_metrics(pred: str, answers: list[str]) -> dict[str, float]:
    best_f1, best_sub, best_em = 0.0, 0.0, 0.0
    for gold in answers:
        m = compute_qa_metrics(pred, gold)
        if m["token_f1"] > best_f1:
            best_f1 = m["token_f1"]
        if m["substring_match"] > best_sub:
            best_sub = m["substring_match"]
        if m["extracted_em"] > best_em:
            best_em = m["extracted_em"]
    return {"token_f1": best_f1, "substring_match": best_sub, "extracted_em": best_em}


# ==============================================================================
# STAGE 1: Cold-Pool E2E Scaling, Multi-Stage Layer Pipelining & FlexAttention Ablation
# ==============================================================================
@torch.no_grad()
def run_cold_pool_scaling_and_flex_bench(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    k_values: tuple[int, ...] = (4, 8, 16, 32),
    repeats: int = 10,
    is_mock: bool = False,
) -> dict[str, Any]:
    device = sys_ckv.device
    p_sz = 32 if is_mock else int(sys_ckv.cfg.page_size)
    n_pool = 16 if is_mock else 256
    n_rep = 2 if is_mock else int(repeats)
    rng = random.Random(2029)

    tmpl_ids = sanitize_page_tokens(val_pool[:p_sz], sys_ckv.tokenizer, max_len=p_sz, ensure_sep=True)
    # Warm up CUDA + BGE + quantizer once outside timer so per_page_ingestion_ms reflects steady-state!
    _ = sys_ckv.encode_page_record(tmpl_ids, page_id=0, stage_on_cpu=True, store_bf16=True)
    rec0, ing_stats = sys_ckv.encode_page_record(tmpl_ids, page_id=0, stage_on_cpu=True, store_bf16=True)

    # Cold scattered 256-page pinned host pool (eliminates warm CPU L3 cache artifact!)
    pool_4k = [rec0.packed_kv] + [
        rec0.packed_kv.clone_distinct_host_buffer(pin_memory=sys_ckv.cfg.pin_host_memory) for _ in range(n_pool - 1)
    ]
    n_bf_pool = min(n_pool, max(k_values) * 2 if not is_mock else 8)
    assert rec0.bf16_kv is not None
    pool_bf = [rec0.bf16_kv] + [
        rec0.bf16_kv.clone_distinct_host_buffer(pin_memory=sys_ckv.cfg.pin_host_memory) for _ in range(n_bf_pool - 1)
    ]

    q_txt = "Which organization launched the orbital observatory and what budget was approved?"
    q_ids = torch.tensor(
        [encode_text(sys_ckv.build_closed_query_prompt(q_txt), sys_ckv.tokenizer)],
        dtype=torch.long,
        device=device,
    )
    qc_ids = torch.tensor([encode_text(q_txt, sys_ckv.tokenizer)], dtype=torch.long, device=device)
    q_bge = sys_ckv.router.encode_texts([q_txt], is_query=True)
    # Explicitly benchmark standalone query BGE encoding latency (for non-retriever workloads)
    q_bge_ms_list: list[float] = []
    for _ in range(n_rep):
        _sync_cuda(device)
        tb0 = time.perf_counter()
        _ = sys_ckv.router.encode_texts([q_txt], is_query=True)
        _sync_cuda(device)
        q_bge_ms_list.append((time.perf_counter() - tb0) * 1000.0)
    q_bge_stats = _dist_stats(q_bge_ms_list)

    out_by_k: dict[str, Any] = {}
    for k in k_values:
        total_len = sys_ckv.sink_len + k * p_sz
        cos_t, sin_t = sys_ckv._build_cos_sin_table(total_len)
        full_mem_cpu = list(sys_ckv.sink_ids)
        spans = []
        cur = sys_ckv.sink_len
        for pi in range(k):
            spans.append(StitchedPageSpan(pi, cur, cur + p_sz))
            full_mem_cpu.extend(tmpl_ids)
            cur += p_sz
        full_mem_t = torch.tensor([full_mem_cpu], dtype=torch.long, device=device)
        bge_k = rec0.bge_keys.repeat(1, k, 1, 1)
        recs_k = [rec0] * k

        # Warmup kernels & FlexAttention outside timed window
        k_w, v_w, _ = sys_ckv.unpacker.assemble(
            sys_ckv.sink_k_pre, sys_ckv.sink_v, pool_4k[:k], cos_table=cos_t, sin_table=sin_t,
            out_dtype=sys_ckv.kv_dtype, use_triton=(not is_mock),
        )
        _ = apply_query_fused_bridge_and_prefill(
            sys_ckv.llm, full_mem_t, q_ids, k_w, v_w, spans,
            cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.05,
            full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
            delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
            use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=True,
        )
        del k_w, v_w

        arms = (
            "static_4k2v_non_pipelined",
            "static_4k2v_layer_pipelined",
            "epic_5pct_layer_pipelined",
            "epic_15pct_layer_pipelined",
            "bridge_5pct_non_pipelined",
            "bridge_5pct_layer_pipelined",
            "bridge_15pct_non_pipelined",
            "bridge_15pct_layer_pipelined",
            "bridge_5pct_layer_pipelined_bf16",
            "cacheblend_4k2v_5pct",
            "cacheblend_4k2v_15pct",
            "cacheblend_bf16_5pct",
            "cacheblend_bf16_15pct",
            "cacheblend_bf16_pipelined_5pct",
            "cacheblend_bf16_pipelined_15pct",
            "raw_text",
        )
        e2e: dict[str, list[float]] = {a: [] for a in arms}
        asm_4k_list, asm_bf_list = [], []
        used_flex_flag = False

        for r_i in range(n_rep):
            idxs4 = rng.sample(range(n_pool), k) if k <= n_pool else [rng.randrange(n_pool) for _ in range(k)]
            batch4 = [pool_4k[i] for i in idxs4]
            idxs16 = [rng.randrange(n_bf_pool) for _ in range(k)]
            batch16 = [pool_bf[i] for i in idxs16]

            # Randomize benchmark group order per repeat to eliminate cold-cache ordering bias!
            group_order = [0, 1, 2, 3, 4, 5]
            rng.shuffle(group_order)
            for grp in group_order:
                if grp == 0:
                    # 1. Multi-Stage Layer-Pipelined 4K2V arms (distinct cold host subset per arm to eliminate L3/TLB warmth!)
                    for arm_n, rho, mode in (
                        ("static_4k2v_layer_pipelined", 0.0, "dual"),
                        ("epic_5pct_layer_pipelined", 0.05, "boundary_only"),
                        ("epic_15pct_layer_pipelined", 0.15, "boundary_only"),
                        ("bridge_5pct_layer_pipelined", 0.05, "dual"),
                        ("bridge_15pct_layer_pipelined", 0.15, "dual"),
                    ):
                        arm_idxs = rng.sample(range(n_pool), k) if k <= n_pool else [rng.randrange(n_pool) for _ in range(k)]
                        arm_batch4 = [pool_4k[i] for i in arm_idxs]
                        _, _, _, st = apply_layer_pipelined_bridge_and_prefill(
                            sys_ckv.llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, arm_batch4, sys_ckv.unpacker,
                            full_mem_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t, out_dtype=sys_ckv.kv_dtype,
                            cache_factory=sys_ckv._new_empty_cache, bridge_ratio=rho,
                            full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                            delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                            selection_mode=mode, use_triton=(not is_mock),
                            use_flex_attention=sys_ckv.cfg.use_flex_attention, populate_cache=False,
                        )
                        e2e[arm_n].append(st["e2e_pipelined_ttft_ms"])
                        used_flex_flag = used_flex_flag or bool(st["used_flex_attention"])
                elif grp == 1:
                    # 2. Multi-Stage Layer-Pipelined Native BF16 Bridge-5% (roofline comparison: 4.49x heavier PCIe!)
                    _, _, _, st_pbf = apply_layer_pipelined_bridge_and_prefill(
                        sys_ckv.llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, batch16, sys_ckv.unpacker,
                        full_mem_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t, out_dtype=sys_ckv.kv_dtype,
                        cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.05,
                        full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                        delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                        selection_mode="dual", use_triton=False,
                        use_flex_attention=sys_ckv.cfg.use_flex_attention, populate_cache=False,
                    )
                    e2e["bridge_5pct_layer_pipelined_bf16"].append(st_pbf["e2e_pipelined_ttft_ms"])
                elif grp == 2:
                    # 3. Non-Pipelined 4K2V (Static, Bridge-5/15, Fair CacheBlend-4K2V 5/15 with populate_cache=False!)
                    k4, v4, st_a4 = sys_ckv.unpacker.assemble(
                        sys_ckv.sink_k_pre, sys_ckv.sink_v, batch4, cos_table=cos_t, sin_table=sin_t,
                        out_dtype=sys_ckv.kv_dtype, use_triton=(not is_mock),
                    )
                    a4_ms = float(st_a4["total_assemble_ms"])
                    asm_4k_list.append(a4_ms)
                    k4_cpu, v4_cpu = k4.cpu(), v4.cpu()

                    _, _, _, st_s0 = apply_query_fused_bridge_and_prefill(
                        sys_ckv.llm, full_mem_t, q_ids, k4, v4, spans,
                        cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.0,
                        use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=True, populate_cache=False,
                    )
                    e2e["static_4k2v_non_pipelined"].append(a4_ms + st_s0["fused_bridge_prefill_ms"])
                    del k4, v4

                    for arm_n, rho in (("bridge_5pct_non_pipelined", 0.05), ("bridge_15pct_non_pipelined", 0.15)):
                        kc, vc = k4_cpu.to(device), v4_cpu.to(device)
                        _, _, _, st_b = apply_query_fused_bridge_and_prefill(
                            sys_ckv.llm, full_mem_t, q_ids, kc, vc, spans,
                            cache_factory=sys_ckv._new_empty_cache, bridge_ratio=rho,
                            full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                            delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                            use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=True, populate_cache=False,
                        )
                        e2e[arm_n].append(a4_ms + st_b["fused_bridge_prefill_ms"])
                        del kc, vc

                    for arm_n, rho in (("cacheblend_4k2v_5pct", 0.05), ("cacheblend_4k2v_15pct", 0.15)):
                        kc, vc = k4_cpu.to(device), v4_cpu.to(device)
                        _, st_cb = sys_ckv.decode_with_cacheblend_fused(
                            recs_k, kc, vc, q_ids, recompute_ratio=rho, max_new_tokens=0, inplace=True, populate_cache=False
                        )
                        e2e[arm_n].append(a4_ms + st_cb["fused_cacheblend_prefill_ms"])
                        del kc, vc
                    del k4_cpu, v4_cpu
                elif grp == 3:
                    # 4. Fair Native BF16 CacheBlend (async H2D + BF16 RoPE + skip_layer0=True + populate_cache=False!)
                    from chronokv.kernels.triton_kivi_rope import assemble_bf16_pages

                    k16, v16, st_a16 = assemble_bf16_pages(
                        sys_ckv.sink_k_pre, sys_ckv.sink_v, batch16, cos_table=cos_t, sin_table=sin_t,
                        out_dtype=sys_ckv.kv_dtype, device=device, skip_layer0=True,
                    )
                    a16_ms = float(st_a16["total_assemble_ms"])
                    asm_bf_list.append(a16_ms)
                    k16_cpu, v16_cpu = k16.cpu(), v16.cpu()
                    del k16, v16
                    for arm_n, rho in (("cacheblend_bf16_5pct", 0.05), ("cacheblend_bf16_15pct", 0.15)):
                        kc, vc = k16_cpu.to(device), v16_cpu.to(device)
                        _, st_cb = sys_ckv.decode_with_cacheblend_fused(
                            recs_k, kc, vc, q_ids, recompute_ratio=rho, max_new_tokens=0, inplace=True, populate_cache=False
                        )
                        e2e[arm_n].append(a16_ms + st_cb["fused_cacheblend_prefill_ms"])
                        del kc, vc
                    del k16_cpu, v16_cpu
                elif grp == 4:
                    # 5. True Layer-by-Layer Loading-Recomputation Pipelined Native BF16 CacheBlend (EuroSys 2025)
                    from chronokv.baselines import apply_cacheblend_pipelined_prefill

                    for arm_n, rho in (
                        ("cacheblend_bf16_pipelined_5pct", 0.05),
                        ("cacheblend_bf16_pipelined_15pct", 0.15),
                    ):
                        arm_idxs16 = [rng.randrange(n_bf_pool) for _ in range(k)]
                        arm_batch16 = [pool_bf[i] for i in arm_idxs16]
                        _, _, _, st_cbp = apply_cacheblend_pipelined_prefill(
                            sys_ckv.llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, arm_batch16, sys_ckv.unpacker,
                            full_mem_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t, out_dtype=sys_ckv.kv_dtype,
                            cache_factory=sys_ckv._new_empty_cache, recompute_ratio=rho,
                            use_flex_attention=sys_ckv.cfg.use_flex_attention, populate_cache=False,
                        )
                        e2e[arm_n].append(st_cbp["e2e_cacheblend_pipelined_ms"])
                else:
                    # 6. Raw-Text full prefill TTFT
                    if r_i < min(4, n_rep):
                        raw_in = torch.cat((full_mem_t, q_ids), dim=1)
                        _sync_cuda(device)
                        tr0 = time.perf_counter()
                        _ = sys_ckv.llm(input_ids=raw_in, use_cache=False, **sys_ckv._logits_keep_kwarg)
                        _sync_cuda(device)
                        e2e["raw_text"].append((time.perf_counter() - tr0) * 1000.0)

        # FlexAttention vs 4D Boolean SDPA micro-ablation at k=16, 32 (with logit parity + Dynamo recompile logging)
        flex_ablation: dict[str, Any] = {}
        if k >= 16 or is_mock:
            k_ab, v_ab, _ = sys_ckv.unpacker.assemble(
                sys_ckv.sink_k_pre, sys_ckv.sink_v, pool_4k[:k], cos_table=cos_t, sin_table=sin_t,
                out_dtype=sys_ckv.kv_dtype, use_triton=(not is_mock),
            )
            k_ab_cpu, v_ab_cpu = k_ab.cpu(), v_ab.cpu()
            del k_ab, v_ab
            ref_logits_map: dict[str, torch.Tensor] = {}
            ref_tok_map: dict[str, int] = {}
            for label, flg in (("flex_attention", True), ("sdpa_4d_bool_mask", False)):
                ms_l = []
                peak_mb = 0.0
                dynamo_before = int(torch._dynamo.utils.counters["frames"]["total"]) if hasattr(torch, "_dynamo") else 0
                for rep_ab in range(max(2, n_rep // 2)):
                    kc, vc = k_ab_cpu.to(device), v_ab_cpu.to(device)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    tok_ab, logits_ab, _, st_ab = apply_query_fused_bridge_and_prefill(
                        sys_ckv.llm, full_mem_t, q_ids, kc, vc, spans,
                        cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.15,
                        full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                        delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                        use_flex_attention=flg, inplace=True, populate_cache=False,
                    )
                    if rep_ab == 0:
                        ref_logits_map[label] = logits_ab.detach().float().cpu()
                        ref_tok_map[label] = int(tok_ab)
                    ms_l.append(st_ab["fused_bridge_prefill_ms"])
                    if device.type == "cuda":
                        peak_mb = max(peak_mb, torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
                    del kc, vc
                dynamo_after = int(torch._dynamo.utils.counters["frames"]["total"]) if hasattr(torch, "_dynamo") else 0
                # Also verify zero Dynamo recompiles across a variable query length (Q_LEN + 8)
                q_var_ids = torch.cat((q_ids, q_ids[:, : min(8, int(q_ids.shape[1]))]), dim=1)
                dynamo_var_before = int(torch._dynamo.utils.counters["frames"]["total"]) if hasattr(torch, "_dynamo") else 0
                kc_v, vc_v = k_ab_cpu.to(device), v_ab_cpu.to(device)
                _ = apply_query_fused_bridge_and_prefill(
                    sys_ckv.llm, full_mem_t, q_var_ids, kc_v, vc_v, spans,
                    cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.15,
                    full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                    delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                    use_flex_attention=flg, inplace=True, populate_cache=False,
                )
                del kc_v, vc_v
                dynamo_var_after = int(torch._dynamo.utils.counters["frames"]["total"]) if hasattr(torch, "_dynamo") else 0
                flex_ablation[label] = {
                    "prefill_ms": _dist_stats(ms_l),
                    "peak_vram_mib": round(peak_mb, 1),
                    "used_flex": bool(st_ab["used_flex_attention"]),
                    "dynamo_frame_compiles_delta": max(0, dynamo_after - dynamo_before),
                    "dynamo_var_qlen_compiles_delta": max(0, dynamo_var_after - dynamo_var_before),
                }
            if "flex_attention" in ref_logits_map and "sdpa_4d_bool_mask" in ref_logits_map:
                max_diff = float((ref_logits_map["flex_attention"] - ref_logits_map["sdpa_4d_bool_mask"]).abs().max().item())
                flex_ablation["parity"] = {
                    "max_abs_logit_diff": round(max_diff, 5),
                    "first_token_exact_match": bool(ref_tok_map["flex_attention"] == ref_tok_map["sdpa_4d_bool_mask"]),
                }
            del k_ab_cpu, v_ab_cpu

        stats_e2e = {a: _dist_stats(v) for a, v in e2e.items()}
        p_br5 = stats_e2e["bridge_5pct_layer_pipelined"]["p50"]
        p_br15 = stats_e2e["bridge_15pct_layer_pipelined"]["p50"]
        p_cb4_5 = stats_e2e["cacheblend_4k2v_5pct"]["p50"]
        p_cb4_15 = stats_e2e["cacheblend_4k2v_15pct"]["p50"]
        p_cb16_5 = stats_e2e["cacheblend_bf16_5pct"]["p50"]
        p_cb16_15 = stats_e2e["cacheblend_bf16_15pct"]["p50"]
        p_cbp16_5 = stats_e2e["cacheblend_bf16_pipelined_5pct"]["p50"]
        p_cbp16_15 = stats_e2e["cacheblend_bf16_pipelined_15pct"]["p50"]
        p_raw = stats_e2e["raw_text"]["p50"]
        np_br5 = stats_e2e["bridge_5pct_non_pipelined"]["p50"]
        a4_p50 = _dist_stats(asm_4k_list)["p50"]
        q_bge_p50 = q_bge_stats["p50"]

        out_by_k[f"k{k}"] = {
            "k_pages": k,
            "t_mem": total_len,
            "used_flex_attention": used_flex_flag,
            "assemble_4k2v_ms": _dist_stats(asm_4k_list),
            "assemble_bf16_ms": _dist_stats(asm_bf_list),
            "q_bge_encode_ms": q_bge_stats,
            "e2e_ttft_ms": stats_e2e,
            "flex_vs_sdpa_ablation_15pct": flex_ablation,
            "e2e_speedups_p50": {
                "pipelined_br5_vs_cb4k2v_5_iso": round(p_cb4_5 / max(0.01, p_br5), 3),
                "pipelined_br5_vs_cb_bf16_5_iso": round(p_cb16_5 / max(0.01, p_br5), 3),
                "pipelined_br5_vs_cb_bf16_pipelined_5_iso": round(p_cbp16_5 / max(0.01, p_br5), 3),
                "pipelined_br15_vs_cb4k2v_15_iso": round(p_cb4_15 / max(0.01, p_br15), 3),
                "pipelined_br15_vs_cb_bf16_15_iso": round(p_cb16_15 / max(0.01, p_br15), 3),
                "pipelined_br15_vs_cb_bf16_pipelined_15_iso": round(p_cbp16_15 / max(0.01, p_br15), 3),
                "pipelined_br5_vs_cb_bf16_15": round(p_cb16_15 / max(0.01, p_br5), 3),
                "pipelined_br5_vs_raw": round(p_raw / max(0.01, p_br5), 3),
                "pipelined_br15_vs_raw": round(p_raw / max(0.01, p_br15), 3),
                "standalone_br5_plus_qbge_vs_cb_bf16_pipelined_5_iso": round(p_cbp16_5 / max(0.01, p_br5 + q_bge_p50), 3),
                "standalone_br15_plus_qbge_vs_cb_bf16_pipelined_15_iso": round(p_cbp16_15 / max(0.01, p_br15 + q_bge_p50), 3),
                "h2d_hidden_ms_br5": round(max(0.0, np_br5 - p_br5), 3),
                "h2d_hidden_pct_br5": round(min(100.0, max(0.0, (np_br5 - p_br5) / max(0.01, a4_p50) * 100.0)), 1),
                "break_even_queries_bridge5_vs_raw": round(
                    (k * float(ing_stats["total_ingest_ms"])) / max(0.01, p_raw - p_br5), 2
                ),
            },
        }
    return {
        "cold_host_pool_pages": n_pool,
        "per_page_ingestion_ms": ing_stats,
        "q_bge_encode_ms": q_bge_stats,
        "by_k": out_by_k,
    }


# ==============================================================================
# STAGE 2: Real 4K-8K LongBench Multi-Doc QA (3 Datasets) + 6-Way Ablation + Paraphrased Stress Test
# ==============================================================================
@torch.no_grad()
def run_longbench_4k8k_multidoc_eval(
    sys_ckv: ChronoKVSystem,
    *,
    tasks: tuple[str, ...] = ("hotpotqa", "2wikimqa", "musique"),
    n_per_task: int = 50,
    seed: int = 2028,
    is_mock: bool = False,
) -> dict[str, Any]:
    p_sz = 32 if is_mock else int(sys_ckv.cfg.page_size)
    max_pages = 8 if is_mock else 32
    min_pages = 4 if is_mock else 12
    eff_n = 3 if is_mock else int(n_per_task)

    arms = (
        "static_4k2v",
        "epic_5pct",
        "epic_15pct",
        "bridge_layer0_qk_only_15pct",
        "bridge_semantic_only_15pct",
        "bridge_lexical_idf_only_15pct",
        "bridge_query_only_15pct",
        "bridge_dual_5pct",
        "bridge_dual_15pct",
        "cacheblend_4k2v_15pct",
        "cacheblend_bf16_15pct",
        "raw_text",
    )

    per_task: dict[str, Any] = {}
    pooled_f1: dict[str, list[float]] = {a: [] for a in arms}
    pooled_sub: dict[str, list[float]] = {a: [] for a in arms}
    pooled_em: dict[str, list[float]] = {a: [] for a in arms}
    pooled_e2e: dict[str, list[float]] = {a: [] for a in arms}
    pooled_t_mem: list[int] = []

    for task in tasks:
        items = _load_longbench_task(task, n_items=eff_n, seed=seed, is_mock=is_mock)
        f1s: dict[str, list[float]] = {a: [] for a in arms}
        subs: dict[str, list[float]] = {a: [] for a in arms}
        ems: dict[str, list[float]] = {a: [] for a in arms}
        e2es: dict[str, list[float]] = {a: [] for a in arms}
        t_mems: list[int] = []

        for item in items:
            pages_ids = _pack_context_into_pages(
                item["context"], sys_ckv.tokenizer, page_size=p_sz, min_pages=min_pages, max_pages=max_pages
            )
            if len(pages_ids) < 2:
                continue
            book = sys_ckv.encode_book(pages_ids, stage_on_cpu=True, store_bf16=True)
            recs = book.pages
            q_txt = item["question"]
            q_ids = torch.tensor(
                [encode_text(sys_ckv.build_closed_query_prompt(q_txt), sys_ckv.tokenizer)],
                dtype=torch.long,
                device=sys_ckv.device,
            )
            q_bge = sys_ckv.router.encode_texts([q_txt], is_query=True)
            t_mem_item = sys_ckv.sink_len + sum(r.valid_len for r in recs)
            t_mems.append(t_mem_item)
            pooled_t_mem.append(t_mem_item)

            # Assemble 4K2V once and stage on CPU so GPU holds at most ONE 4K-8K KV cache at a time (OOM-proof on 24GB L4!)
            k4, v4, st_a4 = sys_ckv.assemble_and_bridge_kv(recs, q_ids, enable_bridge=False)
            a4_ms = float(st_a4["total_assemble_ms"])
            k4_cpu, v4_cpu = k4.cpu(), v4.cpu()
            del k4, v4

            preds: dict[str, str] = {}
            lat_map: dict[str, float] = {}

            # Layer-pipelined ChronoKV arms (TRUE E2E latency: H2D + Triton + single-pass prefill overlapped!)
            for arm_n, rho, mode in (
                ("static_4k2v", 0.0, "dual"),
                ("epic_5pct", 0.05, "boundary_only"),
                ("epic_15pct", 0.15, "boundary_only"),
                ("bridge_dual_5pct", 0.05, "dual"),
                ("bridge_dual_15pct", 0.15, "dual"),
            ):
                pr, st = sys_ckv.decode_with_layer_pipelined_bridge(
                    recs, q_ids, question_text=q_txt, query_bge_emb=q_bge,
                    bridge_ratio=rho, selection_mode=mode, max_new_tokens=24,
                )
                preds[arm_n] = pr
                lat_map[arm_n] = float(st["e2e_pipelined_ttft_ms"])

            # Component ablation arms (load from CPU outside timer, inplace=True)
            for arm_n, mode in (
                ("bridge_layer0_qk_only_15pct", "layer0_qk_only"),
                ("bridge_semantic_only_15pct", "semantic_only"),
                ("bridge_lexical_idf_only_15pct", "lexical_idf_only"),
                ("bridge_query_only_15pct", "query_only"),
            ):
                kc, vc = k4_cpu.to(sys_ckv.device), v4_cpu.to(sys_ckv.device)
                pr, st = sys_ckv.decode_with_query_fused_bridge(
                    recs, kc, vc, q_ids, question_text=q_txt, query_bge_emb=q_bge,
                    bridge_ratio=0.15, selection_mode=mode, max_new_tokens=24, inplace=True,
                )
                preds[arm_n] = pr
                lat_map[arm_n] = a4_ms + float(st["fused_bridge_prefill_ms"])
                del kc, vc

            # Fair CacheBlend-4K2V (iso-memory)
            kc, vc = k4_cpu.to(sys_ckv.device), v4_cpu.to(sys_ckv.device)
            pr_cb4, st_cb4 = sys_ckv.decode_with_cacheblend_fused(
                recs, kc, vc, q_ids, recompute_ratio=0.15, max_new_tokens=24, inplace=True
            )
            preds["cacheblend_4k2v_15pct"] = pr_cb4
            lat_map["cacheblend_4k2v_15pct"] = a4_ms + float(st_cb4["fused_cacheblend_prefill_ms"])
            del kc, vc, k4_cpu, v4_cpu

            # Native BF16 CacheBlend (Symmetric True Layer-by-Layer Pipelined EuroSys '25 baseline!)
            pr_cb16, st_cb16 = sys_ckv.decode_with_cacheblend_pipelined(
                recs, q_ids, recompute_ratio=0.15, max_new_tokens=24
            )
            preds["cacheblend_bf16_15pct"] = pr_cb16
            lat_map["cacheblend_bf16_15pct"] = float(st_cb16["e2e_cacheblend_pipelined_ms"])

            # Raw-Text upper bound
            pr_raw, st_raw = sys_ckv.generate_raw_text([r.token_ids for r in recs], q_txt, max_new_tokens=24)
            preds["raw_text"] = pr_raw
            lat_map["raw_text"] = float(st_raw["ttft_ms"])

            for a in arms:
                m = _best_multi_answer_metrics(preds[a], item["answers"])
                f1s[a].append(m["token_f1"])
                subs[a].append(m["substring_match"])
                ems[a].append(m["extracted_em"])
                e2es[a].append(lat_map[a])
                pooled_f1[a].append(m["token_f1"])
                pooled_sub[a].append(m["substring_match"])
                pooled_em[a].append(m["extracted_em"])
                pooled_e2e[a].append(lat_map[a])

            del book
            if len(t_mems) % 10 == 0:
                gc.collect()
            if sys_ckv.device.type == "cuda":
                torch.cuda.empty_cache()

        task_arms = {
            a: {
                "token_f1": round(sum(f1s[a]) / max(1, len(f1s[a])), 4),
                "substring_match": round(sum(subs[a]) / max(1, len(subs[a])), 4),
                "extracted_em": round(sum(ems[a]) / max(1, len(ems[a])), 4),
                "e2e_ttft_ms": _dist_stats(e2es[a]),
            }
            for a in arms
        }
        per_task[task] = {
            "n_items": len(t_mems),
            "mean_t_mem": round(sum(t_mems) / max(1, len(t_mems)), 1),
            "arms": task_arms,
        }

    # Pooled statistical tests across all 3 datasets with uniform Holm-Bonferroni adjustment
    pairs = {
        "dual15_vs_static": ("bridge_dual_15pct", "static_4k2v"),
        "dual15_vs_epic15": ("bridge_dual_15pct", "epic_15pct"),
        "dual15_vs_cb4k2v_15": ("bridge_dual_15pct", "cacheblend_4k2v_15pct"),
        "dual15_vs_cb_bf16_15": ("bridge_dual_15pct", "cacheblend_bf16_15pct"),
        "dual15_vs_layer0_qk": ("bridge_dual_15pct", "bridge_layer0_qk_only_15pct"),
        "dual15_vs_semantic_only": ("bridge_dual_15pct", "bridge_semantic_only_15pct"),
        "dual15_vs_lexical_only": ("bridge_dual_15pct", "bridge_lexical_idf_only_15pct"),
        "dual15_vs_query_only": ("bridge_dual_15pct", "bridge_query_only_15pct"),
        "semantic_only_vs_epic15": ("bridge_semantic_only_15pct", "epic_15pct"),
        "dual5_vs_epic5": ("bridge_dual_5pct", "epic_5pct"),
    }
    sig: dict[str, Any] = {}
    p_raw_map: dict[str, float] = {}
    for pname, (a, b) in pairs.items():
        res = paired_bootstrap_ci95(pooled_f1[a], pooled_f1[b], binary=False)
        sig[pname] = res
        p_raw_map[pname] = float(res["p_value"])
    sig["holm_bonferroni_adjusted_p"] = holm_bonferroni_adjust(p_raw_map)

    pooled_summary = {
        a: {
            "token_f1": round(sum(pooled_f1[a]) / max(1, len(pooled_f1[a])), 4),
            "substring_match": round(sum(pooled_sub[a]) / max(1, len(pooled_sub[a])), 4),
            "extracted_em": round(sum(pooled_em[a]) / max(1, len(pooled_em[a])), 4),
            "e2e_ttft_ms": _dist_stats(pooled_e2e[a]),
        }
        for a in arms
    }
    return {
        "tasks": per_task,
        "pooled": {
            "n_items_total": len(pooled_t_mem),
            "mean_t_mem": round(sum(pooled_t_mem) / max(1, len(pooled_t_mem)), 1),
            "arms": pooled_summary,
            "significance_f1": sig,
        },
    }


@torch.no_grad()
def run_paraphrased_zero_lexical_stress_test(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    n_episodes: int = 40,
    seed: int = 2033,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Zero-lexical-overlap paraphrased multi-doc QA (`k=16`, 4K tokens) isolating neural BGE+Layer0-QK vs Lexical-IDF."""
    p_sz = 32 if is_mock else int(sys_ckv.cfg.page_size)
    k_pages = 4 if is_mock else 16
    eff_n = 4 if is_mock else int(n_episodes)
    tok = sys_ckv.tokenizer
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)

    # Strictly disjoint surface vocabulary between fact sentence (in doc) and paraphrased question (32 unique templates, 0 content overlap!)
    templates = [
        ("The cardiac surgeon based in Geneva prescribed {val} milligrams each morning.", "What regular medication dosage did the Swiss heart doctor recommend?"),
        ("Our lunar rover departed Tycho crater carrying {val} kilograms of regolith.", "How heavy was the moon soil sample transported by the spacecraft?"),
        ("The subterranean geothermal turbine generates {val} megawatts for Reykjavik.", "What electrical power output comes from the underground volcanic plant in Iceland?"),
        ("An alpine botanical conservatory catalogued {val} endangered orchids this spring.", "How many rare flowering plants were recorded at the mountain greenhouse?"),
        ("The maritime freighter docked at Rotterdam unloaded {val} containers of cobalt.", "How many shipping boxes of metal cargo arrived at the Dutch seaport?"),
        ("A medieval astronomical clock in Prague requires {val} brass gears to chime.", "How many metallic cogs operate the ancient Czech celestial timepiece?"),
        ("The stratospheric weather balloon ascended to {val} meters above Antarctica.", "What maximum altitude was reached by the polar atmospheric probe?"),
        ("Our acoustic restoration laboratory archived {val} vinyl symphonies last autumn.", "How many orchestral records were preserved electronically by the sound studio?"),
        ("The Andean copper refinery smelted {val} metric tons of ore in Valparaiso.", "What mass of raw mineral did the Chilean foundry process?"),
        ("An Arctic oceanographic vessel mapped {val} nautical leagues of pack ice.", "How far across the frozen northern sea did the research ship chart?"),
        ("The Kyoto ceramicist fired {val} porcelain teacups inside a wood kiln.", "How many clay drinking vessels were baked by the Japanese potter?"),
        ("A Saharan solar array supplied {val} gigawatt-hours to Marrakech households.", "What total clean electricity reached residences in the Moroccan city?"),
        ("The Venetian glassblower crafted {val} crystal chandeliers for the palazzo.", "How many ornate ceiling lamps were shaped by the Italian artisan?"),
        ("An Ethiopian highland cooperative roasted {val} sacks of arabica beans.", "How many burlap bags of coffee harvest did the East African farmers prepare?"),
        ("The Norwegian fjord ferry transported {val} commuter bicycles across Bergen.", "How many two-wheeled cycles rode aboard the Scandinavian harbor boat?"),
        ("A Bavarian luthier varnished {val} spruce violins in his Munich workshop.", "How many wooden stringed instruments were finished by the German craftsman?"),
        ("The Patagonian ornithologist banded {val} migrating condors near Ushuaia.", "How many soaring mountain birds did the southern wildlife biologist tag?"),
        ("An Australian coral sanctuary transplanted {val} staghorn polyps off Cairns.", "How many marine reef organisms were relocated along the Queensland coast?"),
        ("The Flemish tapestry guild wove {val} indigo wool panels in Bruges.", "How many dyed fabric hangings did the Belgian weavers produce?"),
        ("A Canadian glaciologist extracted {val} ice cores from Yukon permafrost.", "How many frozen cylindrical samples were drilled in the northern territory?"),
        ("The Lisbon tramway depot refurbished {val} vintage streetcars this winter.", "How many classic urban railcars did the Portuguese transit yard restore?"),
        ("An Oaxacan mezcal distillery bottled {val} earthen flasks of agave spirit.", "How many ceramic jugs of traditional Mexican liquor were sealed?"),
        ("The Scottish hydrographer sounded {val} fathoms beneath Loch Ness.", "What water depth was measured inside the famous Highland lake?"),
        ("A Taiwanese wafer foundry etched {val} silicon dies per cleanroom shift.", "How many semiconductor chips did the East Asian fabrication plant pattern?"),
        ("The Peruvian textile museum conserved {val} alpaca ponchos from Cusco.", "How many woven camelid garments were protected by the heritage institute?"),
        ("An Austrian railway tunnel boring machine advanced {val} yards through granite.", "What horizontal distance did the Alpine excavation drill cut into rock?"),
        ("The Kenyan apiary collective harvested {val} jars of acacia honey.", "How many glass pots of sweet nectar did the Nairobi beekeepers fill?"),
        ("A Finnish icebreaker escorted {val} timber barges through Bothnian waters.", "How many lumber vessels were guided by the Nordic winter ship?"),
        ("The Moroccan leather tannery cured {val} saffron hides in Fez vats.", "How many dyed animal pelts were treated at the North African workshop?"),
        ("An Irish lighthouse keeper logged {val} foggy nights along Galway Bay.", "How many misty evenings were recorded at the Atlantic coastal beacon?"),
        ("The Korean celadon studio glazed {val} jade bowls before October.", "How many green stoneware dishes were coated by the Seoul workshop?"),
        ("A Brazilian rainforest canopy crane hoisted {val} botanists above Manaus.", "How many jungle plant scientists were lifted into the Amazon treetops?"),
    ]

    arms = (
        "static_4k2v",
        "epic_15pct",
        "bridge_lexical_idf_only_15pct",
        "bridge_layer0_qk_only_15pct",
        "bridge_semantic_only_15pct",
        "bridge_dual_15pct",
        "cacheblend_bf16_15pct",
        "raw_text",
    )
    sub_scores: dict[str, list[float]] = {a: [] for a in arms}
    em_scores: dict[str, list[float]] = {a: [] for a in arms}

    for i in range(eff_n):
        rng = random.Random(seed + i * 3571)
        fact_tpl, q_txt = templates[i % len(templates)]
        val = str(rng.randint(1042, 9876))
        fact_sent = fact_tpl.format(val=val)

        raw_pages = []
        for _ in range(k_pages):
            st = rng.randint(0, max(0, len(val_pool) - p_sz))
            raw_pages.append(list(val_pool[st : st + p_sz]))
        # Place fact inside pages 1..k-1 at a uniformly randomized intra-page offset (fair to EPIC when near boundary!)
        tgt_p = rng.randint(1, k_pages - 1)
        needle_ids = encode_text(f"\n{fact_sent}\n", tok)
        off = 8 if is_mock else rng.randint(8, max(9, p_sz - len(needle_ids) - 12))
        raw_pages[tgt_p][off : off + min(len(needle_ids), p_sz - off)] = needle_ids[: p_sz - off]
        clean_pages = [sanitize_page_tokens(p, tok, max_len=p_sz, ensure_sep=True) for p in raw_pages]

        book = sys_ckv.encode_book(clean_pages, stage_on_cpu=True, store_bf16=True)
        recs = book.pages
        q_ids = torch.tensor(
            [encode_text(sys_ckv.build_closed_query_prompt(q_txt), tok)],
            dtype=torch.long,
            device=sys_ckv.device,
        )
        q_bge = sys_ckv.router.encode_texts([q_txt], is_query=True)

        k4, v4, _ = sys_ckv.assemble_and_bridge_kv(recs, q_ids, enable_bridge=False)
        k4_cpu, v4_cpu = k4.cpu(), v4.cpu()
        del k4, v4
        preds: dict[str, str] = {}
        for arm_n, rho, mode in (
            ("static_4k2v", 0.0, "dual"),
            ("epic_15pct", 0.15, "boundary_only"),
            ("bridge_lexical_idf_only_15pct", 0.15, "lexical_idf_only"),
            ("bridge_layer0_qk_only_15pct", 0.15, "layer0_qk_only"),
            ("bridge_semantic_only_15pct", 0.15, "semantic_only"),
            ("bridge_dual_15pct", 0.15, "dual"),
        ):
            kc, vc = k4_cpu.to(sys_ckv.device), v4_cpu.to(sys_ckv.device)
            pr, _ = sys_ckv.decode_with_query_fused_bridge(
                recs, kc, vc, q_ids, question_text=q_txt, query_bge_emb=q_bge,
                bridge_ratio=rho, selection_mode=mode, max_new_tokens=16, inplace=True,
            )
            preds[arm_n] = pr
            del kc, vc
        del k4_cpu, v4_cpu

        k16, v16, _ = sys_ckv.assemble_bf16_records(recs, skip_layer0=True)
        preds["cacheblend_bf16_15pct"], _ = sys_ckv.decode_with_cacheblend_fused(
            recs, k16, v16, q_ids, recompute_ratio=0.15, max_new_tokens=16, inplace=True
        )
        del k16, v16

        preds["raw_text"], _ = sys_ckv.generate_raw_text([r.token_ids for r in recs], q_txt, max_new_tokens=16)

        for a in arms:
            m = compute_qa_metrics(preds[a], val)
            sub_scores[a].append(m["substring_match"])
            em_scores[a].append(m["extracted_em"])

    sig_pairs = {
        "semantic_vs_lexical": ("bridge_semantic_only_15pct", "bridge_lexical_idf_only_15pct"),
        "semantic_vs_epic15": ("bridge_semantic_only_15pct", "epic_15pct"),
        "dual_vs_lexical": ("bridge_dual_15pct", "bridge_lexical_idf_only_15pct"),
        "dual_vs_epic15": ("bridge_dual_15pct", "epic_15pct"),
        "dual_vs_cb_bf16": ("bridge_dual_15pct", "cacheblend_bf16_15pct"),
    }
    sig: dict[str, Any] = {}
    p_raw_map: dict[str, float] = {}
    for pname, (a, b) in sig_pairs.items():
        res = paired_bootstrap_ci95(sub_scores[a], sub_scores[b], binary=True)
        sig[pname] = res
        p_raw_map[pname] = float(res["p_value"])
    sig["holm_bonferroni_adjusted_p"] = holm_bonferroni_adjust(p_raw_map)

    return {
        "n_episodes": eff_n,
        "n_unique_templates": len(templates),
        "k_pages": k_pages,
        "arms": {
            a: {
                "substring_match": round(sum(sub_scores[a]) / max(1, len(sub_scores[a])), 4),
                "extracted_em": round(sum(em_scores[a]) / max(1, len(em_scores[a])), 4),
            }
            for a in arms
        },
        "significance_sub": sig,
    }


def _get_cache_kv_layer(cache: Any, l_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "key_cache") and len(cache.key_cache) > l_idx:
        return cache.key_cache[l_idx], cache.value_cache[l_idx]
    if hasattr(cache, "layers") and len(cache.layers) > l_idx:
        return cache.layers[l_idx].keys, cache.layers[l_idx].values
    return cache[l_idx][0], cache[l_idx][1]


@torch.no_grad()
def _prefill_suffix_with_prefix_cache(
    sys_ckv: ChronoKVSystem,
    cached_pkv: Any,
    suf_t: torch.Tensor,
    p_len: int,
) -> float:
    """Fair rectangular-causal suffix recomputation using FlexAttention BlockMask (avoids HF 4D mask slowdown!)."""
    from chronokv.bridge_kv import (
        _build_sparse_causal_mask_or_block_mask,
        _get_rotary_cos_sin,
        _sparse_causal_attention,
    )
    from chronokv.mock_models import resolve_decoder_layers, rotate_half

    device = suf_t.device
    s_len = int(suf_t.shape[1])
    total_cols = p_len + s_len
    layers = resolve_decoder_layers(sys_ckv.llm)
    h_dim = int(sys_ckv.head_dim)
    n_kv = int(sys_ckv.num_kv_heads)

    pos_suf = torch.arange(p_len, total_cols, device=device, dtype=torch.long)
    block_mask, allow_mask, _ = _build_sparse_causal_mask_or_block_mask(
        pos_suf, total_cols, device=device, head_dim=h_dim, use_flex_attention=sys_ckv.cfg.use_flex_attention
    )

    _sync_cuda(device)
    t0 = time.perf_counter()
    h = sys_ckv.llm.get_input_embeddings()(suf_t)
    cs = _get_rotary_cos_sin(sys_ckv.llm, h, pos_suf.unsqueeze(0))
    for l_idx, layer in enumerate(layers):
        attn = layer.self_attn
        n_q = int(attn.q_proj.out_features // h_dim)
        n_groups = max(1, n_q // n_kv)

        hn = layer.input_layernorm(h)
        q_s = attn.q_proj(hn).view(1, s_len, n_q, h_dim)
        k_s = attn.k_proj(hn).view(1, s_len, n_kv, h_dim)
        v_s = attn.v_proj(hn).view(1, s_len, n_kv, h_dim)
        if getattr(attn, "q_norm", None) is not None:
            q_s = attn.q_norm(q_s)
        if getattr(attn, "k_norm", None) is not None:
            k_s = attn.k_norm(k_s)
        q_s = q_s.transpose(1, 2)
        k_s = k_s.transpose(1, 2)
        v_s = v_s.transpose(1, 2)
        if cs is not None:
            cc = cs[0].unsqueeze(1).to(q_s.dtype)
            sc = cs[1].unsqueeze(1).to(q_s.dtype)
            q_s = (q_s * cc) + (rotate_half(q_s) * sc)
            k_s = (k_s * cc) + (rotate_half(k_s) * sc)

        pk_l, pv_l = _get_cache_kv_layer(cached_pkv, l_idx)
        k_all = torch.cat((pk_l, k_s.to(pk_l.dtype)), dim=2)
        v_all = torch.cat((pv_l, v_s.to(pv_l.dtype)), dim=2)
        attn_out = _sparse_causal_attention(
            q_s,
            k_all.to(q_s.dtype),
            v_all.to(q_s.dtype),
            block_mask=block_mask,
            allow_mask=allow_mask,
            n_groups=n_groups,
        )
        h = h + attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, s_len, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    _sync_cuda(device)
    return (time.perf_counter() - t0) * 1000.0


# ==============================================================================
# STAGE 3: Systems Benchmarks (O(1) Update, B=1/4/8 Serving Throughput, Host-RAM Capacity Wall)
# ==============================================================================
@torch.no_grad()
def run_o1_page_update_and_serving_bench(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    is_mock: bool = False,
) -> dict[str, Any]:
    device = sys_ckv.device
    p_sz = 32 if is_mock else int(sys_ckv.cfg.page_size)
    k_pages = 6 if is_mock else 32
    tok = sys_ckv.tokenizer

    # 3A. Dynamic O(1) Mid-Context Page Update Benchmark (k=32, 8K tokens, stale-value OVERWRITE test!)
    edit_positions = [1, 3, 5] if is_mock else [0, 8, 16, 24, 31]
    raw_pages = [
        sanitize_page_tokens(val_pool[(i * p_sz) % max(1, len(val_pool) - p_sz) :][:p_sz], tok, max_len=p_sz, ensure_sep=True)
        for i in range(k_pages)
    ]
    # Pre-seed every edit position with an INITIAL value so update_page tests true stale-value overwrite resistance!
    old_vals: dict[int, str] = {}
    for e_i, pos in enumerate(edit_positions):
        old_val = str(14200 + e_i * 113)
        old_vals[pos] = old_val
        key_tag = f"PROJECT-DELTA-{e_i}"
        init_toks = encode_text(f"\nPOLICY: Current ceiling for {key_tag} is {old_val}.\n", tok)
        off = 4 if is_mock else 48
        raw_pages[pos][off : off + min(len(init_toks), p_sz - off)] = init_toks[: p_sz - off]
        raw_pages[pos] = sanitize_page_tokens(raw_pages[pos], tok, max_len=p_sz, ensure_sep=True)

    book = sys_ckv.encode_book(raw_pages, stage_on_cpu=True, store_bf16=False)

    chronokv_update_ms: list[float] = []
    prefix_cache_recompute_ms: list[float] = []
    full_reprefill_ms: list[float] = []
    post_update_hits = 0
    stale_hallucinations = 0
    per_pos: list[dict[str, Any]] = []

    for e_i, pos in enumerate(edit_positions):
        # Clear prior mutated_span_ranges so every update position is evaluated independently!
        for p_rec in book.pages:
            p_rec.mutated_span_ranges = []

        old_val = old_vals[pos]
        new_val = str(71000 + e_i * 137)
        key_tag = f"PROJECT-DELTA-{e_i}"
        new_page = list(raw_pages[pos])
        upd_toks = encode_text(f"\nUPDATE: Revised ceiling for {key_tag} is {new_val}.\n", tok)
        off = 4 if is_mock else 48
        new_page[off : off + min(len(upd_toks), p_sz - off)] = upd_toks[: p_sz - off]

        # 1. ChronoKV O(1) single-page update (overwriting stale value)
        u_st = sys_ckv.update_page(book, pos, new_page, stage_on_cpu=True)
        chronokv_update_ms.append(u_st["total_update_ms"])

        # Verify updated fact is retrieved AND old stale value is NOT hallucinated via Bridge-5%
        q_txt = f"What is the revised ceiling for {key_tag}?"
        q_ids = torch.tensor(
            [encode_text(sys_ckv.build_closed_query_prompt(q_txt), tok)], dtype=torch.long, device=device
        )
        pr, st_q = sys_ckv.decode_with_layer_pipelined_bridge(
            book.pages, q_ids, question_text=q_txt, bridge_ratio=0.05, max_new_tokens=24
        )
        hit = compute_qa_metrics(pr, new_val)["substring_match"]
        stale = compute_qa_metrics(pr, old_val)["substring_match"]
        post_update_hits += int(hit >= 1.0)
        stale_hallucinations += int(stale >= 1.0)

        # 2. Fair Prefix Caching baseline: cache prefix [0..pos-1] first, then re-prefill suffix [pos..k-1]
        #    using rectangular-causal FlexAttention BlockMask (avoids HF's O(N^2) 4D-mask slowdown!)
        suffix_pages = k_pages - pos
        if pos > 0:
            pref_ids = list(sys_ckv.sink_ids)
            for p_j in range(pos):
                pref_ids.extend(book.pages[p_j].token_ids)
            pref_t = torch.tensor([pref_ids], dtype=torch.long, device=device)
            pref_out = sys_ckv.llm(input_ids=pref_t, use_cache=True, **sys_ckv._logits_keep_kwarg)
            cached_pkv = pref_out.past_key_values
            del pref_out, pref_t
            suffix_ids: list[int] = []
            for p_j in range(pos, k_pages):
                suffix_ids.extend(book.pages[p_j].token_ids)
            suf_t = torch.tensor([suffix_ids], dtype=torch.long, device=device)
            pref_ms = _prefill_suffix_with_prefix_cache(sys_ckv, cached_pkv, suf_t, len(pref_ids))
            del cached_pkv, suf_t
        else:
            suffix_ids = list(sys_ckv.sink_ids)
            for p_j in range(k_pages):
                suffix_ids.extend(book.pages[p_j].token_ids)
            suf_t = torch.tensor([suffix_ids], dtype=torch.long, device=device)
            _sync_cuda(device)
            tp0 = time.perf_counter()
            _ = sys_ckv.llm(input_ids=suf_t, use_cache=True, **sys_ckv._logits_keep_kwarg)
            _sync_cuda(device)
            pref_ms = (time.perf_counter() - tp0) * 1000.0
            del suf_t
        prefix_cache_recompute_ms.append(pref_ms)

        # 3. Full Raw-Text re-prefill of all k pages
        full_ids = list(sys_ckv.sink_ids)
        for r in book.pages:
            full_ids.extend(r.token_ids)
        full_t = torch.tensor([full_ids], dtype=torch.long, device=device)
        _sync_cuda(device)
        tf0 = time.perf_counter()
        _ = sys_ckv.llm(input_ids=full_t, use_cache=True, **sys_ckv._logits_keep_kwarg)
        _sync_cuda(device)
        full_ms = (time.perf_counter() - tf0) * 1000.0
        full_reprefill_ms.append(full_ms)
        del full_t

        per_pos.append(
            {
                "edited_page_idx": pos,
                "suffix_pages_invalidated_by_prefix_cache": suffix_pages,
                "chronokv_o1_update_ms": u_st["total_update_ms"],
                "prefix_cache_recompute_ms": round(pref_ms, 3),
                "full_reprefill_ms": round(full_ms, 3),
                "speedup_vs_prefix_cache": round(pref_ms / max(0.01, u_st["total_update_ms"]), 2),
                "post_update_bridge5_hit": hit,
                "stale_value_hallucinated": stale,
                "post_update_query_e2e_ms": st_q["e2e_pipelined_ttft_ms"],
            }
        )

    mean_ckv_u = sum(chronokv_update_ms) / max(1, len(chronokv_update_ms))
    mean_pref_u = sum(prefix_cache_recompute_ms) / max(1, len(prefix_cache_recompute_ms))
    mean_full_u = sum(full_reprefill_ms) / max(1, len(full_reprefill_ms))

    # 3B. Multi-Request Burst Serving Throughput (B = 1, 4, 8) with Distinct Cold Requests + True Batched 16-Token Decode!
    # Symmetric pipelined prefill (Multi-Stage ChronoKV vs Layer-by-Layer CB-BF16 EuroSys'25) + in-timer q_bge + batched decode.
    serve_ks = (4,) if is_mock else (16, 32)
    batch_sizes = (1, 2) if is_mock else (1, 4, 8)
    decode_toks = 4 if is_mock else 16
    serving_res: dict[str, Any] = {}

    q_prompts = [
        f"Question {i}: Summarize the primary numerical policy figure and key date." for i in range(max(batch_sizes))
    ]
    raw_q_ids = [encode_text(sys_ckv.build_closed_query_prompt(q), tok) for q in q_prompts]
    min_q_len = min(len(x) for x in raw_q_ids)
    q_ids_list = [torch.tensor([x[:min_q_len]], dtype=torch.long, device=device) for x in raw_q_ids]

    # Build a distinct 64-page cold pool (4K2V + Native BF16) so every burst request reads distinct page permutations!
    n_serve_pool = 8 if is_mock else 64
    serve_pool_raw = [
        sanitize_page_tokens(
            val_pool[((k_pages + i) * p_sz) % max(1, len(val_pool) - p_sz) :][:p_sz],
            tok,
            max_len=p_sz,
            ensure_sep=True,
        )
        for i in range(n_serve_pool)
    ]
    serve_pool_recs = [
        sys_ckv.encode_page_record(p_ids, page_id=i, stage_on_cpu=True, store_bf16=True)[0]
        for i, p_ids in enumerate(serve_pool_raw)
    ]

    def _run_batched_decode(caches: list[Any], first_toks: list[int], start_pos: int, n_steps: int) -> int:
        """Stack `mb` single-request KV caches into one `[mb, H_kv, T, D]` DynamicCache and run true batched decode."""
        mb = len(caches)
        if mb == 0 or n_steps <= 1:
            return mb
        batched_cache = sys_ckv._new_empty_cache()
        for l_idx in range(sys_ckv.num_layers):
            ks, vs = [], []
            for c_obj in caches:
                kl, vl = _get_cache_kv_layer(c_obj, l_idx)
                ks.append(kl)
                vs.append(vl)
                # Release single-request layer slice immediately to avoid 2x peak KV VRAM during stacking!
                if hasattr(c_obj, "key_cache") and len(c_obj.key_cache) > l_idx:
                    c_obj.key_cache[l_idx] = torch.empty(0)
                    c_obj.value_cache[l_idx] = torch.empty(0)
                elif hasattr(c_obj, "layers") and len(c_obj.layers) > l_idx:
                    c_obj.layers[l_idx].keys = None
                    c_obj.layers[l_idx].values = None
            batched_cache.update(torch.cat(ks, dim=0), torch.cat(vs, dim=0), l_idx)
            del ks, vs
        del caches[:]
        cur_ids = torch.tensor([[ft] for ft in first_toks], dtype=torch.long, device=device)
        cur_pos = int(start_pos)
        gen_total = mb
        for _ in range(n_steps - 1):
            pos_ids = torch.full((mb, 1), cur_pos, dtype=torch.long, device=device)
            out = sys_ckv.llm(
                input_ids=cur_ids,
                position_ids=pos_ids,
                past_key_values=batched_cache,
                use_cache=True,
                **sys_ckv._logits_keep_kwarg,
            )
            cur_ids = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            cur_pos += 1
            gen_total += mb
        del batched_cache
        return gen_total

    rng_s = random.Random(2028)
    for sk in serve_ks:
        k_entry: dict[str, Any] = {}
        # Cap concurrent GPU decode micro-batch so peak VRAM fits safely on 22 GiB L4 across all 8B models:
        # 8B @ k=32 (8K): max_mb=2 (~18.3 GiB); 8B @ k=16 (4K): max_mb=4 (~18.3 GiB); 1.7B: up to 8
        is_large = sys_ckv.num_layers >= 32
        max_mb = 2 if is_mock else ((2 if sk >= 32 else 4) if is_large else (4 if sk >= 32 else 8))
        for bsz in batch_sizes:
            req_batches = [
                [serve_pool_recs[idx] for idx in rng_s.sample(range(n_serve_pool), min(sk, n_serve_pool))]
                for _ in range(bsz)
            ]

            def _bench_burst_chronokv(rho: float) -> dict[str, Any]:
                ttfts: list[float] = []
                e2es: list[float] = []
                tot_gen = 0
                peak_mb = 0.0
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                _sync_cuda(device)
                t0 = time.perf_counter()
                for mb_start in range(0, bsz, max_mb):
                    mb_end = min(bsz, mb_start + max_mb)
                    caches_mb: list[Any] = []
                    ftoks_mb: list[int] = []
                    mb_t0 = time.perf_counter()
                    total_cols_mb = 0
                    for r_i in range(mb_start, mb_end):
                        # Include standalone q_bge encoding inside burst timer for 100% E2E honesty!
                        tb0 = time.perf_counter()
                        qb = sys_ckv.router.encode_texts([q_prompts[r_i]], is_query=True)
                        recs_r = req_batches[r_i]
                        spans_r, fmem_t, fmem_cpu = sys_ckv._build_page_spans_and_mem_ids(recs_r)
                        qc_ids_r = torch.tensor([encode_text(q_prompts[r_i], tok)], dtype=torch.long, device=device)
                        t_mem_r = sys_ckv.sink_len + sum(r.valid_len for r in recs_r)
                        cos_r, sin_r = sys_ckv._build_cos_sin_table(t_mem_r)
                        ft, _, cache_r, st_p = apply_layer_pipelined_bridge_and_prefill(
                            sys_ckv.llm, sys_ckv.sink_k_pre, sys_ckv.sink_v,
                            [r.packed_kv for r in recs_r], sys_ckv.unpacker,
                            fmem_t, q_ids_list[r_i], spans_r, cos_table=cos_r, sin_table=sin_r,
                            out_dtype=sys_ckv.kv_dtype, cache_factory=sys_ckv._new_empty_cache,
                            bridge_ratio=rho, full_mem_ids_cpu=fmem_cpu, query_content_token_ids=qc_ids_r,
                            delimiter_token_ids=sys_ckv._clause_delim_ids,
                            page_bge_keys=sys_ckv._collect_page_bge_keys(recs_r), query_bge_emb=qb,
                            use_triton=(not is_mock), use_flex_attention=sys_ckv.cfg.use_flex_attention,
                            populate_cache=True,
                        )
                        ttfts.append((time.perf_counter() - tb0) * 1000.0)
                        caches_mb.append(cache_r)
                        ftoks_mb.append(ft)
                        total_cols_mb = t_mem_r + int(q_ids_list[r_i].shape[1])
                    tot_gen += _run_batched_decode(caches_mb, ftoks_mb, total_cols_mb, decode_toks)
                    _sync_cuda(device)
                    mb_ms = (time.perf_counter() - mb_t0) * 1000.0
                    for _ in range(mb_end - mb_start):
                        e2es.append(mb_ms)
                _sync_cuda(device)
                wall_s = max(1e-4, time.perf_counter() - t0)
                if device.type == "cuda":
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                return {
                    "throughput_req_per_s": round(bsz / wall_s, 2),
                    "decode_tok_per_s": round(tot_gen / wall_s, 2),
                    "ttft_ms": _dist_stats(ttfts),
                    "e2e_completion_ms": _dist_stats(e2es),
                    "decode_micro_batch_size": min(bsz, max_mb),
                    "peak_vram_mib": round(peak_mb, 1),
                }

            def _bench_burst_cb_bf16(rho: float) -> dict[str, Any]:
                from chronokv.baselines import apply_cacheblend_pipelined_prefill

                ttfts: list[float] = []
                e2es: list[float] = []
                tot_gen = 0
                peak_mb = 0.0
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                _sync_cuda(device)
                t0 = time.perf_counter()
                for mb_start in range(0, bsz, max_mb):
                    mb_end = min(bsz, mb_start + max_mb)
                    caches_mb: list[Any] = []
                    ftoks_mb: list[int] = []
                    mb_t0 = time.perf_counter()
                    total_cols_mb = 0
                    for r_i in range(mb_start, mb_end):
                        recs_r = req_batches[r_i]
                        spans_r, fmem_t, _ = sys_ckv._build_page_spans_and_mem_ids(recs_r)
                        t_mem_r = sys_ckv.sink_len + sum(r.valid_len for r in recs_r)
                        cos_r, sin_r = sys_ckv._build_cos_sin_table(t_mem_r)
                        ft, _, cache_r, st_cbp = apply_cacheblend_pipelined_prefill(
                            sys_ckv.llm, sys_ckv.sink_k_pre, sys_ckv.sink_v,
                            [r.bf16_kv for r in recs_r],  # type: ignore[misc]
                            sys_ckv.unpacker, fmem_t, q_ids_list[r_i], spans_r,
                            cos_table=cos_r, sin_table=sin_r, out_dtype=sys_ckv.kv_dtype,
                            cache_factory=sys_ckv._new_empty_cache, recompute_ratio=rho,
                            use_flex_attention=sys_ckv.cfg.use_flex_attention, populate_cache=True,
                        )
                        ttfts.append(float(st_cbp["e2e_cacheblend_pipelined_ms"]))
                        caches_mb.append(cache_r)
                        ftoks_mb.append(ft)
                        total_cols_mb = t_mem_r + int(q_ids_list[r_i].shape[1])
                    tot_gen += _run_batched_decode(caches_mb, ftoks_mb, total_cols_mb, decode_toks)
                    _sync_cuda(device)
                    mb_ms = (time.perf_counter() - mb_t0) * 1000.0
                    for _ in range(mb_end - mb_start):
                        e2es.append(mb_ms)
                _sync_cuda(device)
                wall_s = max(1e-4, time.perf_counter() - t0)
                if device.type == "cuda":
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                return {
                    "throughput_req_per_s": round(bsz / wall_s, 2),
                    "decode_tok_per_s": round(tot_gen / wall_s, 2),
                    "ttft_ms": _dist_stats(ttfts),
                    "e2e_completion_ms": _dist_stats(e2es),
                    "decode_micro_batch_size": min(bsz, max_mb),
                    "peak_vram_mib": round(peak_mb, 1),
                }

            def _bench_burst_raw() -> dict[str, Any]:
                ttfts: list[float] = []
                e2es: list[float] = []
                tot_gen = 0
                peak_mb = 0.0
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                _sync_cuda(device)
                t0 = time.perf_counter()
                for mb_start in range(0, bsz, max_mb):
                    mb_end = min(bsz, mb_start + max_mb)
                    caches_mb: list[Any] = []
                    ftoks_mb: list[int] = []
                    mb_t0 = time.perf_counter()
                    total_cols_mb = 0
                    for r_i in range(mb_start, mb_end):
                        recs_r = req_batches[r_i]
                        _, fmem_t, _ = sys_ckv._build_page_spans_and_mem_ids(recs_r)
                        raw_in = torch.cat((fmem_t, q_ids_list[r_i]), dim=1)
                        _sync_cuda(device)
                        tp0 = time.perf_counter()
                        out_r = sys_ckv.llm(input_ids=raw_in, use_cache=True, **sys_ckv._logits_keep_kwarg)
                        _sync_cuda(device)
                        ttfts.append((time.perf_counter() - tp0) * 1000.0)
                        ft = int(torch.argmax(out_r.logits[:, -1, :], dim=-1).item())
                        caches_mb.append(out_r.past_key_values)
                        ftoks_mb.append(ft)
                        total_cols_mb = int(raw_in.shape[1])
                        del out_r
                    tot_gen += _run_batched_decode(caches_mb, ftoks_mb, total_cols_mb, decode_toks)
                    _sync_cuda(device)
                    mb_ms = (time.perf_counter() - mb_t0) * 1000.0
                    for _ in range(mb_end - mb_start):
                        e2es.append(mb_ms)
                _sync_cuda(device)
                wall_s = max(1e-4, time.perf_counter() - t0)
                if device.type == "cuda":
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                return {
                    "throughput_req_per_s": round(bsz / wall_s, 2),
                    "decode_tok_per_s": round(tot_gen / wall_s, 2),
                    "ttft_ms": _dist_stats(ttfts),
                    "e2e_completion_ms": _dist_stats(e2es),
                    "decode_micro_batch_size": min(bsz, max_mb),
                    "peak_vram_mib": round(peak_mb, 1),
                }

            res_br5 = _bench_burst_chronokv(0.05)
            res_br15 = _bench_burst_chronokv(0.15)
            res_cb5 = _bench_burst_cb_bf16(0.05)
            res_cb15 = _bench_burst_cb_bf16(0.15)
            res_raw = _bench_burst_raw()

            k_entry[f"B{bsz}"] = {
                "batch_requests": bsz,
                "decode_tokens_per_req": decode_toks,
                "serving_mode": "distinct_cold_requests_pipelined_prefill_batched_decode",
                "chronokv_br5": res_br5,
                "chronokv_br15": res_br15,
                "cacheblend_bf16_5pct": res_cb5,
                "cacheblend_bf16_15pct": res_cb15,
                "raw_text": res_raw,
                "throughput_speedup_br5_vs_cb_bf16_5_iso": round(
                    res_br5["throughput_req_per_s"] / max(1e-4, res_cb5["throughput_req_per_s"]), 3
                ),
                "throughput_speedup_br15_vs_cb_bf16_15_iso": round(
                    res_br15["throughput_req_per_s"] / max(1e-4, res_cb15["throughput_req_per_s"]), 3
                ),
                "throughput_speedup_br5_vs_cb_bf16_15": round(
                    res_br5["throughput_req_per_s"] / max(1e-4, res_cb15["throughput_req_per_s"]), 3
                ),
                "throughput_speedup_br5_vs_raw": round(
                    res_br5["throughput_req_per_s"] / max(1e-4, res_raw["throughput_req_per_s"]), 3
                ),
                "throughput_speedup_br15_vs_raw": round(
                    res_br15["throughput_req_per_s"] / max(1e-4, res_raw["throughput_req_per_s"]), 3
                ),
            }
        serving_res[f"k{sk}"] = k_entry

    # 3C. Analytical Pinned Host-RAM Capacity Model (exact measured page sizes in MiB vs GiB tiers)
    byte_acct = estimate_chronokv_bytes_per_page(
        num_layers=sys_ckv.num_layers,
        num_kv_heads=sys_ckv.num_kv_heads,
        valid_len=sys_ckv.cfg.page_size,
        head_dim=sys_ckv.head_dim,
        k_bits=sys_ckv.cfg.k_bits,
        v_bits=sys_ckv.cfg.v_bits,
        g_k=sys_ckv.cfg.g_k,
        g_v=sys_ckv.cfg.g_v,
    )
    mib_4k2v = byte_acct["total_mib_per_page"]
    mib_bf16 = byte_acct["bf16_kv_mib_per_page"]
    ram_tiers = {}
    for ram_gib in (16, 32, 64, 128):
        ram_mib = ram_gib * 1024.0
        pages_4k2v = int(ram_mib // max(1e-6, mib_4k2v))
        pages_bf16 = int(ram_mib // max(1e-6, mib_bf16))
        ram_tiers[f"{ram_gib}GiB"] = {
            "chronokv_4k2v_pages": pages_4k2v,
            "bf16_pages": pages_bf16,
            "chronokv_4k2v_8k_docs": pages_4k2v // 32,
            "bf16_8k_docs": pages_bf16 // 32,
            "capacity_multiplier": round(pages_4k2v / max(1, pages_bf16), 2),
        }

    return {
        "o1_mid_context_update_k32": {
            "k_pages": k_pages,
            "per_position": per_pos,
            "mean_chronokv_o1_update_ms": round(mean_ckv_u, 3),
            "mean_prefix_cache_recompute_ms": round(mean_pref_u, 3),
            "mean_full_reprefill_ms": round(mean_full_u, 3),
            "mean_speedup_vs_prefix_cache": round(mean_pref_u / max(0.01, mean_ckv_u), 2),
            "mean_speedup_vs_full_reprefill": round(mean_full_u / max(0.01, mean_ckv_u), 2),
            "post_update_bridge5_hit_rate": round(post_update_hits / max(1, len(edit_positions)), 4),
            "stale_value_hallucination_rate": round(stale_hallucinations / max(1, len(edit_positions)), 4),
        },
        "multi_request_serving_throughput": serving_res,
        "host_ram_capacity_wall": {
            "byte_accounting": byte_acct,
            "pinned_ram_tiers": ram_tiers,
        },
    }


def run_backbone(
    backbone_key: str,
    *,
    stages: set[str],
    out_dir: Path,
    longbench_n: int,
    paraphrase_n: int,
    scaling_repeats: int,
    seed: int,
    is_mock: bool,
    resume: bool,
) -> dict[str, Any]:
    spec = TWO_BY_TWO_QKNORM_GRID[backbone_key]
    out_path = out_dir / f"eval_{backbone_key}.json"
    if resume and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("completed_at_unix"):
            print(f"[ChronoKV | {backbone_key}] Resuming completed checkpoint -> {out_path}", flush=True)
            return existing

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
        router = BGE4SpanRouter(device="cpu", is_mock=True)
    else:
        llm, tok, model_loaded = load_frozen_backbone_from_spec(spec, device=device)
        router = BGE4SpanRouter(device=device, is_mock=False)

    snap = snapshot_frozen_llm_checksums(llm)
    cfg = ChronoKVConfig(
        prompt_family=spec.prompt_family,
        bridge_ratio=0.05,
        bridge_max_tokens=0,
        use_triton_kernel=(not is_mock),
        async_h2d_pipeline=(not is_mock),
        enable_layer_pipelining=(not is_mock),
        use_flex_attention=(not is_mock),
    )
    sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device=device)
    assert sys_ckv.trainable_parameter_count() == 0
    val_pool = load_wikitext_val_pool(tok, is_mock=is_mock)

    report: dict[str, Any] = {
        "backbone_key": backbone_key,
        "model_loaded": model_loaded,
        "has_qk_norm": spec.has_qk_norm,
        "scale_tier": spec.scale_tier,
        "gpu_name": gpu_name,
        "is_mock": is_mock,
        "trainable_params_r": 0,
        "git_provenance": get_git_provenance(REPO_ROOT),
    }

    # Stage 1: Cold-Pool Scaling + Layer-Pipelining + FlexAttention
    if "scaling" in stages:
        sc_p = out_dir / f"eval_{backbone_key}_scaling_partial.json"
        if resume and sc_p.is_file():
            report["cold_pool_scaling_and_pipelining"] = json.loads(sc_p.read_text(encoding="utf-8"))
        else:
            print(f"[ChronoKV | {backbone_key}] Stage 1: Cold-Pool Scaling, Layer-Pipelining & FlexAttention...", flush=True)
            ks = (4, 8) if is_mock else (4, 8, 16, 32)
            sc = run_cold_pool_scaling_and_flex_bench(
                sys_ckv, val_pool, k_values=ks, repeats=scaling_repeats, is_mock=is_mock
            )
            _atomic_write_json(sc_p, sc)
            report["cold_pool_scaling_and_pipelining"] = sc
            k_hi = f"k{ks[-1]}"
            print(f"[ChronoKV | {backbone_key}] Stage 1 DONE ({k_hi}): {sc['by_k'][k_hi]['e2e_speedups_p50']}", flush=True)

    # Stage 2: Real 4K-8K LongBench (HotpotQA, 2WikiMQA, MuSiQue) + Paraphrased Zero-Lexical Stress Test
    if "longcontext" in stages:
        lc_p = out_dir / f"eval_{backbone_key}_longcontext_partial.json"
        if resume and lc_p.is_file():
            report["longbench_4k8k_multidoc"] = json.loads(lc_p.read_text(encoding="utf-8"))
        else:
            print(f"[ChronoKV | {backbone_key}] Stage 2A: Real 4K-8K LongBench (HotpotQA, 2WikiMQA, MuSiQue, N={longbench_n}/task)...", flush=True)
            lc = run_longbench_4k8k_multidoc_eval(
                sys_ckv, tasks=("hotpotqa", "2wikimqa", "musique"), n_per_task=longbench_n, seed=seed, is_mock=is_mock
            )
            _atomic_write_json(lc_p, lc)
            report["longbench_4k8k_multidoc"] = lc
            pa = lc["pooled"]["arms"]
            print(
                f"[ChronoKV | {backbone_key}] LongBench 4K-8K POOLED F1: "
                f"static={pa['static_4k2v']['token_f1']:.4f} epic15={pa['epic_15pct']['token_f1']:.4f} "
                f"qk={pa['bridge_layer0_qk_only_15pct']['token_f1']:.4f} sem={pa['bridge_semantic_only_15pct']['token_f1']:.4f} "
                f"lex={pa['bridge_lexical_idf_only_15pct']['token_f1']:.4f} dual15={pa['bridge_dual_15pct']['token_f1']:.4f} "
                f"cb4k={pa['cacheblend_4k2v_15pct']['token_f1']:.4f} cb16={pa['cacheblend_bf16_15pct']['token_f1']:.4f} "
                f"raw={pa['raw_text']['token_f1']:.4f}",
                flush=True,
            )

        para_p = out_dir / f"eval_{backbone_key}_paraphrase_partial.json"
        if resume and para_p.is_file():
            report["paraphrased_zero_lexical_stress"] = json.loads(para_p.read_text(encoding="utf-8"))
        else:
            print(f"[ChronoKV | {backbone_key}] Stage 2B: Zero-Lexical-Overlap Paraphrased QA Stress Test (N={paraphrase_n})...", flush=True)
            para = run_paraphrased_zero_lexical_stress_test(
                sys_ckv, val_pool, n_episodes=paraphrase_n, seed=seed + 5, is_mock=is_mock
            )
            _atomic_write_json(para_p, para)
            report["paraphrased_zero_lexical_stress"] = para
            print(f"[ChronoKV | {backbone_key}] Paraphrase Stress DONE: { {k: v['substring_match'] for k, v in para['arms'].items()} }", flush=True)

    # Stage 3: O(1) Page Update + Multi-Request Serving Throughput (B=1,4,8) + Host-RAM Capacity Wall
    if "systems" in stages:
        sy_p = out_dir / f"eval_{backbone_key}_systems_partial.json"
        if resume and sy_p.is_file():
            report["systems_o1_serving_and_ram"] = json.loads(sy_p.read_text(encoding="utf-8"))
        else:
            print(f"[ChronoKV | {backbone_key}] Stage 3: O(1) Update, B=1/4/8 Serving Throughput & Host-RAM Wall...", flush=True)
            sy = run_o1_page_update_and_serving_bench(sys_ckv, val_pool, is_mock=is_mock)
            _atomic_write_json(sy_p, sy)
            report["systems_o1_serving_and_ram"] = sy
            o1 = sy["o1_mid_context_update_k32"]
            print(
                f"[ChronoKV | {backbone_key}] O(1) Update DONE: ckv={o1['mean_chronokv_o1_update_ms']}ms "
                f"vs prefix={o1['mean_prefix_cache_recompute_ms']}ms ({o1['mean_speedup_vs_prefix_cache']}x) | hit={o1['post_update_bridge5_hit_rate']}",
                flush=True,
            )

    drift = verify_frozen_llm_unchanged(llm, snap)
    assert drift == 0.0, f"Frozen LLM checksum drifted by {drift}!"
    report["frozen_llm_checksum_drift"] = drift
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    report["completed_at_unix"] = round(time.time(), 2)
    _atomic_write_json(out_path, report)

    del sys_ckv, router, llm, tok
    from chronokv.bridge_kv import reset_flex_attention_cache
    reset_flex_attention_cache()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="ChronoKV End-to-End Evaluation Suite")
    ap.add_argument("--backbones", type=str, default="qwen3_1.7b,llama31_8b,qwen3_8b")
    ap.add_argument("--stages", type=str, default="scaling,longcontext,systems")
    ap.add_argument("--out-dir", type=Path, default=Path("evals/longbench_and_serving"))
    ap.add_argument("--longbench-n", type=int, default=50, help="Questions per LongBench dataset (x3 datasets)")
    ap.add_argument("--paraphrase-n", type=int, default=48)
    ap.add_argument("--scaling-repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    keys = [k.strip() for k in args.backbones.split(",") if k.strip()]
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    for k in keys:
        if k not in TWO_BY_TWO_QKNORM_GRID:
            raise ValueError(f"Unknown backbone {k!r}; valid: {sorted(TWO_BY_TWO_QKNORM_GRID)}")

    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    for k in keys:
        results[k] = run_backbone(
            k,
            stages=stages,
            out_dir=args.out_dir,
            longbench_n=args.longbench_n,
            paraphrase_n=args.paraphrase_n,
            scaling_repeats=args.scaling_repeats,
            seed=args.seed,
            is_mock=args.mock,
            resume=args.resume,
        )

    master = {
        "study": "chronokv_benchmark_suite",
        "stages": sorted(stages),
        "seed": args.seed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    summary_path = args.out_dir / "benchmark_master_summary.json"
    _atomic_write_json(summary_path, master)
    print(f"\n=== BENCHMARK MASTER SUMMARY ({master['elapsed_sec']}s) -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
