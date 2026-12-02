"""Observational 2x2 QK-Norm x Scale Diagnostic, Fair Kernel Baselines (`bf16_eager`, `fp32_eager`, `torch.compile`),
and Multi-Stage Layer-Range Pipelining Roofline Study (`Qwen3-1.7B`, `Qwen3-8B`, `Llama-3.2-3B`, `Llama-3.1-8B`).
"""

from __future__ import annotations

import gc
import math
import random
import statistics
import time
from typing import Any

import torch
import torch.nn.functional as F

from .benchmarks import RULER_WORDS
from .bridge_kv import (
    StitchedPageSpan,
    apply_layer_pipelined_bridge_and_prefill,
    apply_query_fused_bridge_and_prefill,
    apply_query_guided_bridge_kv,
)
from .kernels.triton_kivi_rope import assemble_bf16_pages, eager_assemble_bitpacked_pages
from .mock_models import encode_text, pad_or_trim, rotate_half
from .quant_store import (
    BF16KVPage,
    BitPackedKVPage,
    compute_k_pre_outlier_stats,
    estimate_chronokv_bytes_per_page,
    kivi_dequantize,
    kivi_quantize_k_per_channel,
    kivi_quantize_v_per_token,
    sanitize_page_tokens,
)
from .stats import compute_qa_metrics
from .system import ChronoKVSystem


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _dist_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    s = sorted(float(x) for x in vals)
    n = len(s)
    p50 = statistics.median(s)
    p95 = s[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    return {"mean": round(sum(s) / n, 3), "p50": round(p50, 3), "p95": round(p95, 3)}


def _apply_rope_stacked(
    k_pre: torch.Tensor,
    cos_t: torch.Tensor | None,
    sin_t: torch.Tensor | None,
) -> torch.Tensor:
    if cos_t is None or sin_t is None:
        return k_pre
    c = cos_t.to(device=k_pre.device, dtype=k_pre.dtype).unsqueeze(0).unsqueeze(0)
    s = sin_t.to(device=k_pre.device, dtype=k_pre.dtype).unsqueeze(0).unsqueeze(0)
    return (k_pre * c) + (rotate_half(k_pre) * s)


@torch.no_grad()
def _eval_continuation_nll_from_kv(
    sys_ckv: ChronoKVSystem,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    cont_ids: torch.Tensor,
) -> tuple[float, int]:
    """Compute exact sum of cross-entropy NLL over `cont_ids[:, 1:]` conditioned on assembled KV cache."""
    t_mem = int(k_mem.shape[2])
    t_eval = int(cont_ids.shape[1])
    assert t_eval >= 2
    cache = sys_ckv._build_dynamic_cache(k_mem, v_mem)
    pos = torch.arange(t_mem, t_mem + t_eval, device=sys_ckv.device, dtype=torch.long).unsqueeze(0)
    cpos = torch.arange(t_mem, t_mem + t_eval, device=sys_ckv.device, dtype=torch.long)
    out = sys_ckv.llm(
        input_ids=cont_ids,
        position_ids=pos,
        cache_position=cpos,
        past_key_values=cache,
        use_cache=False,
    )
    logits = out.logits[0, :-1, :].float()
    targets = cont_ids[0, 1:].long()
    loss_sum = float(F.cross_entropy(logits, targets, reduction="sum").item())
    del cache, out, logits
    return loss_sum, t_eval - 1


@torch.no_grad()
def _eval_continuation_nll_raw(
    sys_ckv: ChronoKVSystem,
    prefix_ids: list[int],
    cont_ids: list[int],
) -> tuple[float, int]:
    """Exact full-context causal BF16 NLL on `cont_ids[1:]` conditioned on `prefix_ids` (OOM-safe via logits_to_keep)."""
    full = prefix_ids + cont_ids
    inp = torch.tensor([full], dtype=torch.long, device=sys_ckv.device)
    p_len = len(prefix_ids)
    t_eval = len(cont_ids)
    kw: dict[str, int] = {}
    if "logits_to_keep" in sys_ckv._logits_keep_kwarg:
        kw["logits_to_keep"] = t_eval
    elif "num_logits_to_keep" in sys_ckv._logits_keep_kwarg:
        kw["num_logits_to_keep"] = t_eval
    out = sys_ckv.llm(input_ids=inp, use_cache=False, **kw)
    if kw:
        logits = out.logits[0, :-1, :].float()
    else:
        logits = out.logits[0, p_len : p_len + t_eval - 1, :].float()
    targets = inp[0, p_len + 1 : p_len + t_eval].long()
    loss_sum = float(F.cross_entropy(logits, targets, reduction="sum").item())
    del inp, out, logits
    return loss_sum, t_eval - 1


@torch.no_grad()
def _extract_pages_and_build_quant_variants(
    sys_ckv: ChronoKVSystem,
    clean_pages: list[list[int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[StitchedPageSpan]]:
    """Extract Pre-RoPE KV per page once and build 3 matched stitched caches: BF16, Per-Channel 4K/2V, Per-Token 4K/2V."""
    k_bf16_list = [sys_ckv.sink_k_pre]
    v_bf16_list = [sys_ckv.sink_v]
    k_pc_list = [sys_ckv.sink_k_pre]
    v_pc_list = [sys_ckv.sink_v]
    k_pt_list = [sys_ckv.sink_k_pre]
    v_pt_list = [sys_ckv.sink_v]

    spans: list[StitchedPageSpan] = []
    cursor = sys_ckv.sink_len

    for idx, p_ids in enumerate(clean_pages):
        full_t = torch.tensor([sys_ckv.sink_ids + p_ids], dtype=torch.long, device=sys_ckv.device)
        raw = sys_ckv._extract_stacked_prerope_kv(full_t)
        k_sl = raw["k_pre"][:, :, sys_ckv.sink_len :, :].contiguous()
        v_sl = raw["v"][:, :, sys_ckv.sink_len :, :].contiguous()

        k_bf16_list.append(k_sl)
        v_bf16_list.append(v_sl)

        kq_pc = kivi_quantize_k_per_channel(k_sl, bits=4, group_size=sys_ckv.cfg.g_k)
        vq_pt = kivi_quantize_v_per_token(v_sl, bits=2, group_size=sys_ckv.cfg.g_v)
        k_pc_list.append(kivi_dequantize(kq_pc, out_dtype=sys_ckv.kv_dtype))
        v_deq = kivi_dequantize(vq_pt, out_dtype=sys_ckv.kv_dtype)
        v_pc_list.append(v_deq)

        kq_pt = kivi_quantize_v_per_token(k_sl, bits=4, group_size=32)
        k_pt_list.append(kivi_dequantize(kq_pt, out_dtype=sys_ckv.kv_dtype))
        v_pt_list.append(v_deq)

        spans.append(StitchedPageSpan(page_order_idx=idx, start_idx=cursor, end_idx=cursor + len(p_ids)))
        cursor += len(p_ids)
        del full_t, raw

    total_len = cursor
    cos_t, sin_t = sys_ckv._build_cos_sin_table(total_len)

    k_bf16 = _apply_rope_stacked(torch.cat(k_bf16_list, dim=2), cos_t, sin_t).cpu()
    v_bf16 = torch.cat(v_bf16_list, dim=2).cpu()
    k_pc = _apply_rope_stacked(torch.cat(k_pc_list, dim=2), cos_t, sin_t).cpu()
    v_pc = torch.cat(v_pc_list, dim=2).cpu()
    k_pt = _apply_rope_stacked(torch.cat(k_pt_list, dim=2), cos_t, sin_t).cpu()
    v_pt = torch.cat(v_pt_list, dim=2).cpu()
    return k_bf16, v_bf16, k_pc, v_pc, k_pt, v_pt, spans


@torch.no_grad()
def run_triton_systems_and_pipelining_bench(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    k_values: tuple[int, ...] = (1, 4, 16, 32),
    repeats: int = 12,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Cold-pool Triton benchmark vs `bf16_eager`, exact `fp32_eager`, and `torch.compile` + Layer-Pipelining roofline."""
    device = sys_ckv.device
    p_sz = 32 if is_mock else int(sys_ckv.cfg.page_size)
    n_pool = 12 if is_mock else 256
    n_rep = 2 if is_mock else int(repeats)
    rng = random.Random(2028)

    # Encode 1 template page (both 4K2V and BF16) + measure exact per-page ingestion cost
    tmpl_ids = sanitize_page_tokens(val_pool[:p_sz], sys_ckv.tokenizer, max_len=p_sz, ensure_sep=True)
    _ = sys_ckv.encode_page_record(tmpl_ids, page_id=0, stage_on_cpu=True, store_bf16=True)
    rec0, ing_stats = sys_ckv.encode_page_record(tmpl_ids, page_id=0, stage_on_cpu=True, store_bf16=True)

    # Scatter distinct pinned host buffers across RAM so PCIe H2D never rides hot CPU L3 cache!
    pool_4k2v: list[BitPackedKVPage] = [rec0.packed_kv]
    for _ in range(n_pool - 1):
        pool_4k2v.append(rec0.packed_kv.clone_distinct_host_buffer(pin_memory=sys_ckv.cfg.pin_host_memory))

    # Build a smaller BF16 pool (k_max distinct pages) for fair native BF16 roofline comparison
    n_bf_pool = min(n_pool, max(k_values) if not is_mock else 8)
    assert rec0.bf16_kv is not None
    pool_bf16: list[BF16KVPage] = [rec0.bf16_kv]
    for _ in range(n_bf_pool - 1):
        pool_bf16.append(rec0.bf16_kv.clone_distinct_host_buffer(pin_memory=sys_ckv.cfg.pin_host_memory))

    q_txt = "Summarize the key numeric facts across the retrieved documents."
    q_ids = torch.tensor(
        [encode_text(sys_ckv.build_closed_query_prompt(q_txt), sys_ckv.tokenizer)],
        dtype=torch.long,
        device=device,
    )
    qc_ids = torch.tensor([encode_text(q_txt, sys_ckv.tokenizer)], dtype=torch.long, device=device)
    q_bge = sys_ckv.router.encode_texts([q_txt], is_query=True)

    # Warmup Triton & torch.compile outside timed loops
    w_len = sys_ckv.sink_len + p_sz
    w_cos, w_sin = sys_ckv._build_cos_sin_table(w_len)
    _ = sys_ckv.unpacker.assemble(
        sys_ckv.sink_k_pre, sys_ckv.sink_v, [pool_4k2v[0]], cos_table=w_cos, sin_table=w_sin,
        out_dtype=sys_ckv.kv_dtype, use_triton=(not is_mock),
    )
    _ = eager_assemble_bitpacked_pages(
        sys_ckv.sink_k_pre, sys_ckv.sink_v, [pool_4k2v[0]], cos_table=w_cos, sin_table=w_sin,
        out_dtype=sys_ckv.kv_dtype, device=device, mode="bf16_eager",
    )
    _ = eager_assemble_bitpacked_pages(
        sys_ckv.sink_k_pre, sys_ckv.sink_v, [pool_4k2v[0]], cos_table=w_cos, sin_table=w_sin,
        out_dtype=sys_ckv.kv_dtype, device=device, mode="fp32_eager",
    )
    run_compile = (device.type == "cuda") and (not is_mock)
    if run_compile:
        try:
            for wk in (1, min(4, len(pool_4k2v))):
                wk_len = sys_ckv.sink_len + wk * p_sz
                wk_cos, wk_sin = sys_ckv._build_cos_sin_table(wk_len)
                for _ in range(2):
                    _ = eager_assemble_bitpacked_pages(
                        sys_ckv.sink_k_pre, sys_ckv.sink_v, pool_4k2v[:wk], cos_table=wk_cos, sin_table=wk_sin,
                        out_dtype=sys_ckv.kv_dtype, device=device, mode="torch_compile",
                    )
        except Exception:
            run_compile = False

    by_k: dict[str, Any] = {}
    for k in k_values:
        total_len = sys_ckv.sink_len + k * p_sz
        cos_t, sin_t = sys_ckv._build_cos_sin_table(total_len)

        bf16_eager_kern, bf16_eager_tot = [], []
        fp32_eager_kern, fp32_eager_tot = [], []
        compile_kern, compile_tot = [], []
        triton_sync_kern, triton_async_tot = [], []
        non_pipe_4k2v_e2e, pipe_4k2v_e2e = [], []
        non_pipe_bf16_e2e, pipe_bf16_e2e = [], []
        raw_ttft_ms = []
        exact_matches = 0
        max_kv_diff = 0.0
        max_kv_diff_compile = 0.0
        used_triton_flag = False
        used_flex_flag = False

        # Build reusable spans + full_mem_ids for k pages
        full_mem_cpu = list(sys_ckv.sink_ids)
        spans: list[StitchedPageSpan] = []
        cur = sys_ckv.sink_len
        for pi in range(k):
            spans.append(StitchedPageSpan(pi, cur, cur + p_sz))
            full_mem_cpu.extend(tmpl_ids)
            cur += p_sz
        full_mem_t = torch.tensor([full_mem_cpu], dtype=torch.long, device=device)
        bge_k = rec0.bge_keys.repeat(1, k, 1, 1)

        # Warmup pipelined + FlexAttention + torch.compile for this exact k outside timer (zero tail spikes!)
        if not is_mock:
            _ = apply_layer_pipelined_bridge_and_prefill(
                sys_ckv.llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, pool_4k2v[:k], sys_ckv.unpacker,
                full_mem_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t, out_dtype=sys_ckv.kv_dtype,
                cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.05 if k > 1 else 0.0,
                full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                use_triton=True, use_flex_attention=sys_ckv.cfg.use_flex_attention, populate_cache=False,
            )
            if run_compile:
                _ = eager_assemble_bitpacked_pages(
                    sys_ckv.sink_k_pre, sys_ckv.sink_v, pool_4k2v[:k], cos_table=cos_t, sin_table=sin_t,
                    out_dtype=sys_ckv.kv_dtype, device=device, mode="torch_compile",
                )

        for r_i in range(n_rep):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            idxs = rng.sample(range(n_pool), k) if k <= n_pool else [rng.randrange(n_pool) for _ in range(k)]
            batch_4k = [pool_4k2v[i] for i in idxs]

            # 1. Exact FP32 eager baseline (offload reference to CPU immediately to keep peak 8B VRAM < 19 GiB!)
            k_ef, v_ef, st_ef = eager_assemble_bitpacked_pages(
                sys_ckv.sink_k_pre, sys_ckv.sink_v, batch_4k, cos_table=cos_t, sin_table=sin_t,
                out_dtype=sys_ckv.kv_dtype, device=device, mode="fp32_eager",
            )
            fp32_eager_kern.append(st_ef["unpack_plus_rope_ms"])
            fp32_eager_tot.append(st_ef["total_assemble_ms"])
            t1_e, _, _, _ = apply_query_fused_bridge_and_prefill(
                sys_ckv.llm, full_mem_t, q_ids, k_ef, v_ef, spans,
                cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.0,
                use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=True, populate_cache=False,
            )
            k_ef_cpu, v_ef_cpu = k_ef.cpu(), v_ef.cpu()
            del k_ef, v_ef

            # 2. BF16 eager baseline
            k_eb, v_eb, st_eb = eager_assemble_bitpacked_pages(
                sys_ckv.sink_k_pre, sys_ckv.sink_v, batch_4k, cos_table=cos_t, sin_table=sin_t,
                out_dtype=sys_ckv.kv_dtype, device=device, mode="bf16_eager",
            )
            bf16_eager_kern.append(st_eb["unpack_plus_rope_ms"])
            bf16_eager_tot.append(st_eb["total_assemble_ms"])
            del k_eb, v_eb

            # 3. torch.compile (Inductor) baseline + full-tensor parity check against FP32 reference
            if run_compile:
                k_ec, v_ec, st_ec = eager_assemble_bitpacked_pages(
                    sys_ckv.sink_k_pre, sys_ckv.sink_v, batch_4k, cos_table=cos_t, sin_table=sin_t,
                    out_dtype=sys_ckv.kv_dtype, device=device, mode="torch_compile",
                )
                compile_kern.append(st_ec["unpack_plus_rope_ms"])
                compile_tot.append(st_ec["total_assemble_ms"])
                kv_diff_c = max(
                    float((k_ec.cpu() - k_ef_cpu).abs().max().item()),
                    float((v_ec.cpu() - v_ef_cpu).abs().max().item()),
                )
                max_kv_diff_compile = max(max_kv_diff_compile, kv_diff_c)
                del k_ec, v_ec

            # 4. Sync Triton (isolates pure kernel unpack_rope_ms) + exact full-tensor parity check on CPU
            orig_async = sys_ckv.unpacker.enable_async
            sys_ckv.unpacker.enable_async = False
            k_ts, v_ts, st_ts = sys_ckv.unpacker.assemble(
                sys_ckv.sink_k_pre, sys_ckv.sink_v, batch_4k, cos_table=cos_t, sin_table=sin_t,
                out_dtype=sys_ckv.kv_dtype, use_triton=(not is_mock),
            )
            sys_ckv.unpacker.enable_async = orig_async
            triton_sync_kern.append(st_ts["unpack_rope_ms"])
            used_triton_flag = used_triton_flag or bool(st_ts["used_triton"])

            kv_diff = max(
                float((k_ts.cpu() - k_ef_cpu).abs().max().item()),
                float((v_ts.cpu() - v_ef_cpu).abs().max().item()),
            )
            max_kv_diff = max(max_kv_diff, kv_diff)
            del k_ef_cpu, v_ef_cpu
            t1_t, _, _, _ = apply_query_fused_bridge_and_prefill(
                sys_ckv.llm, full_mem_t, q_ids, k_ts, v_ts, spans,
                cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.0,
                use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=True, populate_cache=False,
            )
            if t1_e == t1_t:
                exact_matches += 1
            del k_ts, v_ts

            # 5. Async Non-Pipelined 4K2V E2E (whole-page assemble + single-pass Bridge-5%)
            k_ta, v_ta, st_ta = sys_ckv.unpacker.assemble(
                sys_ckv.sink_k_pre, sys_ckv.sink_v, batch_4k, cos_table=cos_t, sin_table=sin_t,
                out_dtype=sys_ckv.kv_dtype, use_triton=(not is_mock),
            )
            triton_async_tot.append(st_ta["total_assemble_ms"])
            _, _, _, st_np4 = apply_query_fused_bridge_and_prefill(
                sys_ckv.llm, full_mem_t, q_ids, k_ta, v_ta, spans,
                cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.05 if k > 1 else 0.0,
                full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=True, populate_cache=False,
            )
            non_pipe_4k2v_e2e.append(st_ta["total_assemble_ms"] + st_np4["fused_bridge_prefill_ms"])
            used_flex_flag = used_flex_flag or bool(st_np4["used_flex_attention"])
            del k_ta, v_ta

            # 6. Cross-Stage Coarse Layer-Pipelined 4K2V E2E (hides Stage-1 H2D+Triton behind LLM Layers 0..s-1!)
            _, _, _, st_p4 = apply_layer_pipelined_bridge_and_prefill(
                sys_ckv.llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, batch_4k, sys_ckv.unpacker,
                full_mem_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t, out_dtype=sys_ckv.kv_dtype,
                cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.05 if k > 1 else 0.0,
                full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                use_triton=(not is_mock), use_flex_attention=sys_ckv.cfg.use_flex_attention, populate_cache=False,
            )
            pipe_4k2v_e2e.append(st_p4["e2e_pipelined_ttft_ms"])

            # 7. Native BF16 Roofline Controls (Non-Pipelined & Layer-Pipelined on same k)
            bf_idxs = [rng.randrange(n_bf_pool) for _ in range(k)]
            batch_bf = [pool_bf16[i] for i in bf_idxs]
            k_bf, v_bf, st_bfa = assemble_bf16_pages(
                sys_ckv.sink_k_pre, sys_ckv.sink_v, batch_bf, cos_table=cos_t, sin_table=sin_t,
                out_dtype=sys_ckv.kv_dtype, device=device,
            )
            _, _, _, st_npb = apply_query_fused_bridge_and_prefill(
                sys_ckv.llm, full_mem_t, q_ids, k_bf, v_bf, spans,
                cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.05 if k > 1 else 0.0,
                full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=True, populate_cache=False,
            )
            non_pipe_bf16_e2e.append(st_bfa["total_assemble_ms"] + st_npb["fused_bridge_prefill_ms"])
            del k_bf, v_bf

            _, _, _, st_pb = apply_layer_pipelined_bridge_and_prefill(
                sys_ckv.llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, batch_bf, sys_ckv.unpacker,
                full_mem_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t, out_dtype=sys_ckv.kv_dtype,
                cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.05 if k > 1 else 0.0,
                full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
                delimiter_token_ids=sys_ckv._clause_delim_ids, page_bge_keys=bge_k, query_bge_emb=q_bge,
                use_triton=False, use_flex_attention=sys_ckv.cfg.use_flex_attention, populate_cache=False,
            )
            pipe_bf16_e2e.append(st_pb["e2e_pipelined_ttft_ms"])

            # 8. Matched Raw-Text full prefill TTFT (measure 3 repeats for speed)
            if r_i < min(3, n_rep):
                raw_in = torch.cat((full_mem_t, q_ids), dim=1)
                _sync_cuda(device)
                tr0 = time.perf_counter()
                _ = sys_ckv.llm(input_ids=raw_in, use_cache=False, **sys_ckv._logits_keep_kwarg)
                _sync_cuda(device)
                raw_ttft_ms.append((time.perf_counter() - tr0) * 1000.0)

        t_triton_s = _dist_stats(triton_sync_kern)
        t_bf16_s = _dist_stats(bf16_eager_kern)
        t_fp32_s = _dist_stats(fp32_eager_kern)
        t_comp_s = _dist_stats(compile_kern) if compile_kern else None
        t_triton_m, t_triton_p50 = t_triton_s["mean"], t_triton_s["p50"]
        t_bf16_m, t_bf16_p50 = t_bf16_s["mean"], t_bf16_s["p50"]
        t_fp32_m, t_fp32_p50 = t_fp32_s["mean"], t_fp32_s["p50"]
        t_comp_m = t_comp_s["mean"] if t_comp_s else 0.0
        t_comp_p50 = t_comp_s["p50"] if t_comp_s else 0.0
        np4_m = _dist_stats(non_pipe_4k2v_e2e)["p50"]
        p4_m = _dist_stats(pipe_4k2v_e2e)["p50"]
        npb_m = _dist_stats(non_pipe_bf16_e2e)["p50"]
        pb_m = _dist_stats(pipe_bf16_e2e)["p50"]
        raw_m = _dist_stats(raw_ttft_ms)["p50"]
        asm_m = _dist_stats(triton_async_tot)["p50"]

        ingest_k_ms = k * ing_stats["total_ingest_ms"]
        saved_per_query_ms = max(0.01, raw_m - p4_m)
        by_k[f"k{k}"] = {
            "k_pages": k,
            "t_mem": total_len,
            "used_triton_kernel": used_triton_flag,
            "used_flex_attention": used_flex_flag,
            "max_abs_kv_diff_vs_fp32_eager": round(max_kv_diff, 5),
            "max_abs_kv_diff_torch_compile_vs_fp32_eager": round(max_kv_diff_compile, 5) if run_compile else None,
            "first_token_exact_match_rate": round(exact_matches / max(1, n_rep), 4),
            "triton_unpack_plus_rope_ms": t_triton_s,
            "bf16_eager_unpack_plus_rope_ms": t_bf16_s,
            "fp32_eager_unpack_plus_rope_ms": t_fp32_s,
            "torch_compile_unpack_plus_rope_ms": t_comp_s,
            "speedup_triton_vs_bf16_eager": round(t_bf16_m / max(1e-4, t_triton_m), 2),
            "speedup_triton_vs_fp32_eager": round(t_fp32_m / max(1e-4, t_triton_m), 2),
            "speedup_triton_vs_torch_compile": round(t_comp_m / max(1e-4, t_triton_m), 2) if t_comp_m > 0 else None,
            "speedup_triton_vs_bf16_eager_p50": round(t_bf16_p50 / max(1e-4, t_triton_p50), 2),
            "speedup_triton_vs_fp32_eager_p50": round(t_fp32_p50 / max(1e-4, t_triton_p50), 2),
            "speedup_triton_vs_torch_compile_p50": round(t_comp_p50 / max(1e-4, t_triton_p50), 2) if t_comp_p50 > 0 else None,
            "unpack_plus_rope_speedup_mean": round(t_fp32_m / max(1e-4, t_triton_m), 2),
            "chronokv_async_assemble_ms": _dist_stats(triton_async_tot),
            "bf16_eager_total_assemble_ms": _dist_stats(bf16_eager_tot),
            "fp32_eager_total_assemble_ms": _dist_stats(fp32_eager_tot),
            "e2e_non_pipelined_4k2v_bridge5_ms": _dist_stats(non_pipe_4k2v_e2e),
            "e2e_layer_pipelined_4k2v_bridge5_ms": _dist_stats(pipe_4k2v_e2e),
            "e2e_non_pipelined_bf16_bridge5_ms": _dist_stats(non_pipe_bf16_e2e),
            "e2e_layer_pipelined_bf16_bridge5_ms": _dist_stats(pipe_bf16_e2e),
            "raw_text_ttft_ms": _dist_stats(raw_ttft_ms),
            "layer_pipelining_h2d_hidden_ms": round(max(0.0, np4_m - p4_m), 3),
            "layer_pipelining_h2d_hidden_pct": round(min(100.0, max(0.0, (np4_m - p4_m) / max(0.01, asm_m) * 100.0)), 1),
            "speedup_pipelined_4k2v_vs_pipelined_bf16": round(pb_m / max(0.01, p4_m), 3),
            "speedup_pipelined_4k2v_vs_raw": round(raw_m / max(0.01, p4_m), 2),
            "ingestion_break_even_queries": round(ingest_k_ms / saved_per_query_ms, 2),
        }

    return {
        "host_pinned_pages": n_pool,
        "total_host_packed_mib": round(sum(p.nbytes_kv_packed for p in pool_4k2v) / (1024.0 * 1024.0), 2),
        "per_page_ingestion_ms": ing_stats,
        "repeats": n_rep,
        "by_k": by_k,
    }


@torch.no_grad()
def run_qknorm_5arm_4k_ppl(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    n_windows: int = 8,
    k_pages: int = 16,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Strictly causal 6-arm 4K WikiText-2 PPL (zero future continuation leakage)."""
    p_sz = 32 if is_mock else int(sys_ckv.cfg.page_size)
    eff_k = 4 if is_mock else int(k_pages)
    eff_w = 2 if is_mock else int(n_windows)
    win_toks = eff_k * p_sz

    arms = (
        "raw_bf16_joint",
        "stitched_bf16_no_quant",
        "chronokv_per_channel_4k2v",
        "naive_per_token_4k2v",
        "epic_boundary_4k2v_rho05",
        "chronokv_4k2v_plus_bridge_rho05",
    )
    nll_sums = {a: 0.0 for a in arms}
    tok_counts = {a: 0 for a in arms}

    stride = max(win_toks, (len(val_pool) - win_toks) // max(1, eff_w))
    for w_i in range(eff_w):
        st = (w_i * stride) % max(1, len(val_pool) - win_toks)
        chunk = val_pool[st : st + win_toks]
        raw_pages = [chunk[j * p_sz : (j + 1) * p_sz] for j in range(eff_k)]
        clean_ctx_pages = [
            sanitize_page_tokens(p, sys_ckv.tokenizer, max_len=p_sz, ensure_sep=False) for p in raw_pages[:-1]
        ]
        cont_ids = sanitize_page_tokens(raw_pages[-1], sys_ckv.tokenizer, max_len=p_sz, ensure_sep=False)
        if len(cont_ids) < 4:
            continue
        cont_t = torch.tensor([cont_ids], dtype=torch.long, device=sys_ckv.device)

        k_bf, v_bf, k_pc, v_pc, k_pt, v_pt, spans = _extract_pages_and_build_quant_variants(sys_ckv, clean_ctx_pages)

        l2, n2 = _eval_continuation_nll_from_kv(sys_ckv, k_bf.to(sys_ckv.device), v_bf.to(sys_ckv.device), cont_t)
        nll_sums["stitched_bf16_no_quant"] += l2
        tok_counts["stitched_bf16_no_quant"] += n2
        del k_bf, v_bf

        k_pc_g = k_pc.to(sys_ckv.device)
        v_pc_g = v_pc.to(sys_ckv.device)
        del k_pc, v_pc
        l3, n3 = _eval_continuation_nll_from_kv(sys_ckv, k_pc_g, v_pc_g, cont_t)
        nll_sums["chronokv_per_channel_4k2v"] += l3
        tok_counts["chronokv_per_channel_4k2v"] += n3

        full_mem_ids = list(sys_ckv.sink_ids)
        for cp in clean_ctx_pages:
            full_mem_ids.extend(cp)
        full_mem_t = torch.tensor([full_mem_ids], dtype=torch.long, device=sys_ckv.device)
        ctx_tail_ids = clean_ctx_pages[-1][-min(32, len(clean_ctx_pages[-1])) :]
        ctx_probe_t = torch.tensor([ctx_tail_ids], dtype=torch.long, device=sys_ckv.device)

        k_ep, v_ep, _ = apply_query_guided_bridge_kv(
            sys_ckv.llm, full_mem_t, ctx_probe_t, k_pc_g, v_pc_g, spans,
            bridge_ratio=0.05, min_tokens=4, max_tokens=0, anchor_bonus=sys_ckv.cfg.bridge_anchor_bonus,
            full_mem_ids_cpu=full_mem_ids, query_content_token_ids=ctx_probe_t,
            delimiter_token_ids=sys_ckv._clause_delim_ids, selection_mode="boundary_only",
            use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=False,
        )
        l_ep, n_ep = _eval_continuation_nll_from_kv(sys_ckv, k_ep, v_ep, cont_t)
        nll_sums["epic_boundary_4k2v_rho05"] += l_ep
        tok_counts["epic_boundary_4k2v_rho05"] += n_ep
        del k_ep, v_ep

        k_br, v_br, _ = apply_query_guided_bridge_kv(
            sys_ckv.llm, full_mem_t, ctx_probe_t, k_pc_g, v_pc_g, spans,
            bridge_ratio=0.05, min_tokens=4, max_tokens=0, anchor_bonus=sys_ckv.cfg.bridge_anchor_bonus,
            full_mem_ids_cpu=full_mem_ids, query_content_token_ids=ctx_probe_t,
            delimiter_token_ids=sys_ckv._clause_delim_ids, selection_mode="dual",
            use_flex_attention=sys_ckv.cfg.use_flex_attention, inplace=True,
        )
        del k_pc_g, v_pc_g
        l5, n5 = _eval_continuation_nll_from_kv(sys_ckv, k_br, v_br, cont_t)
        nll_sums["chronokv_4k2v_plus_bridge_rho05"] += l5
        tok_counts["chronokv_4k2v_plus_bridge_rho05"] += n5
        del k_br, v_br

        l4, n4 = _eval_continuation_nll_from_kv(sys_ckv, k_pt.to(sys_ckv.device), v_pt.to(sys_ckv.device), cont_t)
        nll_sums["naive_per_token_4k2v"] += l4
        tok_counts["naive_per_token_4k2v"] += n4
        del k_pt, v_pt

        if sys_ckv.device.type == "cuda":
            torch.cuda.empty_cache()

        l1, n1 = _eval_continuation_nll_raw(sys_ckv, full_mem_ids, cont_ids)
        nll_sums["raw_bf16_joint"] += l1
        tok_counts["raw_bf16_joint"] += n1

        if sys_ckv.device.type == "cuda":
            torch.cuda.empty_cache()

    ppls: dict[str, float] = {}
    mean_nlls: dict[str, float] = {}
    for a in arms:
        mn = nll_sums[a] / max(1, tok_counts[a])
        mean_nlls[a] = round(mn, 5)
        ppls[a] = round(math.exp(min(mn, 30.0)), 4)

    p_raw = ppls["raw_bf16_joint"]
    p_st = ppls["stitched_bf16_no_quant"]
    p_pc = ppls["chronokv_per_channel_4k2v"]
    p_pt = ppls["naive_per_token_4k2v"]
    p_ep = ppls["epic_boundary_4k2v_rho05"]
    p_br = ppls["chronokv_4k2v_plus_bridge_rho05"]

    return {
        "n_windows": eff_w,
        "context_tokens_per_window": (eff_k - 1) * p_sz,
        "eval_tokens_total": tok_counts["raw_bf16_joint"],
        "causal_protocol": "strictly_zero_future_continuation_leakage",
        "mean_nll": mean_nlls,
        "perplexity": ppls,
        "decomposition": {
            "page_boundary_ppl_delta": round(p_st - p_raw, 4),
            "kivi_per_channel_4k2v_quant_ppl_delta": round(p_pc - p_st, 4),
            "naive_per_token_4k2v_quant_ppl_delta": round(p_pt - p_st, 4),
            "per_token_minus_per_channel_ppl_collapse": round(p_pt - p_pc, 4),
            "epic_boundary_rho05_ppl_reduction": round(p_pc - p_ep, 4),
            "bridge_rho05_ppl_reduction": round(p_pc - p_br, 4),
        },
    }


@torch.no_grad()
def run_qknorm_copy_em_axis_ablation(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    n_episodes: int = 32,
    seed: int = 2031,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Controlled 4-page exact key-value CopyEM ablation: Per-Channel KIVI vs. Naive Per-Token INT4."""
    tok = sys_ckv.tokenizer
    p_sz = 48 if is_mock else int(sys_ckv.cfg.page_size)
    eff_n = 4 if is_mock else int(n_episodes)
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)

    arms = (
        "raw_bf16_joint",
        "stitched_bf16_no_quant",
        "chronokv_per_channel_4k2v",
        "naive_per_token_4k2v",
        "chronokv_4k2v_plus_bridge_rho05",
    )
    em_scores: dict[str, list[float]] = {a: [] for a in arms}
    sub_scores: dict[str, list[float]] = {a: [] for a in arms}

    for i in range(eff_n):
        rng = random.Random(seed + i * 7919)
        pages = [
            pad_or_trim(val_pool[rng.randint(0, max(0, len(val_pool) - p_sz)) :][:p_sz], p_sz, pad_id)
            for _ in range(4)
        ]
        tgt_p = i % 4
        key = f"{RULER_WORDS[i % len(RULER_WORDS)]}-code-{i:02d}"
        val = str(rng.randint(100000, 999999))
        needle = encode_text(f"\nVERIFY: The access token for {key} is {val}.\n", tok)
        off = 8 if is_mock else 32
        pages[tgt_p][off : off + min(len(needle), p_sz - off)] = needle[: p_sz - off]
        clean_pages = [sanitize_page_tokens(p, tok, max_len=p_sz, ensure_sep=True) for p in pages]

        q_txt = f"What is the exact 6-digit access token for {key}?"
        q_ids = torch.tensor([encode_text(sys_ckv.build_closed_query_prompt(q_txt), tok)], dtype=torch.long, device=sys_ckv.device)
        qc_ids = torch.tensor([encode_text(q_txt, tok)], dtype=torch.long, device=sys_ckv.device)

        k_bf, v_bf, k_pc, v_pc, k_pt, v_pt, spans = _extract_pages_and_build_quant_variants(sys_ckv, clean_pages)
        full_mem_ids = list(sys_ckv.sink_ids)
        for cp in clean_pages:
            full_mem_ids.extend(cp)

        pr_bf, _ = sys_ckv.decode_from_assembled_kv(k_bf.to(sys_ckv.device), v_bf.to(sys_ckv.device), q_ids, max_new_tokens=16)
        del k_bf, v_bf

        k_pc_g = k_pc.to(sys_ckv.device)
        v_pc_g = v_pc.to(sys_ckv.device)
        del k_pc, v_pc
        pr_pc, _ = sys_ckv.decode_from_assembled_kv(k_pc_g, v_pc_g, q_ids, max_new_tokens=16)

        k_br, v_br, _ = apply_query_guided_bridge_kv(
            sys_ckv.llm,
            torch.tensor([full_mem_ids], dtype=torch.long, device=sys_ckv.device),
            q_ids,
            k_pc_g,
            v_pc_g,
            spans,
            bridge_ratio=0.05,
            min_tokens=4,
            max_tokens=0,
            anchor_bonus=sys_ckv.cfg.bridge_anchor_bonus,
            full_mem_ids_cpu=full_mem_ids,
            query_content_token_ids=qc_ids,
            delimiter_token_ids=sys_ckv._clause_delim_ids,
            use_flex_attention=sys_ckv.cfg.use_flex_attention,
            inplace=True,
        )
        del k_pc_g, v_pc_g
        pr_br, _ = sys_ckv.decode_from_assembled_kv(k_br, v_br, q_ids, max_new_tokens=16)
        del k_br, v_br

        pr_pt, _ = sys_ckv.decode_from_assembled_kv(k_pt.to(sys_ckv.device), v_pt.to(sys_ckv.device), q_ids, max_new_tokens=16)
        del k_pt, v_pt

        pr_raw, _ = sys_ckv.generate_raw_text(clean_pages, q_txt, max_new_tokens=16)

        for arm_n, pr_txt in (
            ("raw_bf16_joint", pr_raw),
            ("stitched_bf16_no_quant", pr_bf),
            ("chronokv_per_channel_4k2v", pr_pc),
            ("naive_per_token_4k2v", pr_pt),
            ("chronokv_4k2v_plus_bridge_rho05", pr_br),
        ):
            qm = compute_qa_metrics(pr_txt, val)
            em_scores[arm_n].append(qm["extracted_em"])
            sub_scores[arm_n].append(qm["substring_match"])

    summary = {
        a: {
            "extracted_em": round(sum(em_scores[a]) / max(1, len(em_scores[a])), 4),
            "substring_match": round(sum(sub_scores[a]) / max(1, len(sub_scores[a])), 4),
        }
        for a in arms
    }
    return {
        "n_episodes": eff_n,
        "arms": summary,
        "per_channel_minus_per_token_em_gain": round(
            summary["chronokv_per_channel_4k2v"]["extracted_em"] - summary["naive_per_token_4k2v"]["extracted_em"], 4
        ),
        "bridge_minus_stitched_kivi_em_gain": round(
            summary["chronokv_4k2v_plus_bridge_rho05"]["extracted_em"] - summary["chronokv_per_channel_4k2v"]["extracted_em"],
            4,
        ),
    }


def compute_2x2_factorial_interaction(cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute observational 2x2 cross-family main effects (QK-Norm, Scale) and interaction across all 4 cells."""
    req = ("qwen3_1.7b", "qwen3_8b", "llama32_3b", "llama31_8b")
    if not all(k in cells for k in req):
        return {"complete_2x2": False, "present_cells": sorted(cells.keys())}

    def _extract(metric_fn: Any) -> dict[str, float]:
        q_s = float(metric_fn(cells["qwen3_1.7b"]))
        q_l = float(metric_fn(cells["qwen3_8b"]))
        l_s = float(metric_fn(cells["llama32_3b"]))
        l_l = float(metric_fn(cells["llama31_8b"]))
        qknorm_main = 0.5 * ((q_s + q_l) - (l_s + l_l))
        scale_main = 0.5 * ((q_l + l_l) - (q_s + l_s))
        interaction = (q_l - q_s) - (l_l - l_s)
        return {
            "qwen3_1.7b_qknorm_small": round(q_s, 4),
            "qwen3_8b_qknorm_large": round(q_l, 4),
            "llama32_3b_noqknorm_small": round(l_s, 4),
            "llama31_8b_noqknorm_large": round(l_l, 4),
            "main_effect_qknorm": round(qknorm_main, 4),
            "main_effect_scale": round(scale_main, 4),
            "interaction_qknorm_x_scale": round(interaction, 4),
        }

    return {
        "complete_2x2": True,
        "token_kurtosis_mean": _extract(lambda c: c["k_pre_outlier_audit"]["summary"]["token_kurtosis_mean"]),
        "channel_rms_cv_mean": _extract(lambda c: c["k_pre_outlier_audit"]["summary"]["channel_rms_cv_mean"]),
        "per_token_minus_per_channel_ppl_collapse": _extract(
            lambda c: c["quant_axis_ablation_4k_ppl"]["decomposition"]["per_token_minus_per_channel_ppl_collapse"]
        ),
        "kivi_per_channel_quant_ppl_delta": _extract(
            lambda c: c["quant_axis_ablation_4k_ppl"]["decomposition"]["kivi_per_channel_4k2v_quant_ppl_delta"]
        ),
        "copy_em_per_channel_minus_per_token_gain": _extract(
            lambda c: c["copy_em_axis_ablation"]["per_channel_minus_per_token_em_gain"]
        ),
        "triton_k32_vs_bf16_eager_speedup": _extract(
            lambda c: c["triton_systems_scaling"]["by_k"].get("k32", c["triton_systems_scaling"]["by_k"]["k4"])[
                "speedup_triton_vs_bf16_eager"
            ]
        ),
        "triton_k32_unpack_rope_speedup": _extract(
            lambda c: c["triton_systems_scaling"]["by_k"].get("k32", c["triton_systems_scaling"]["by_k"]["k4"])[
                "speedup_triton_vs_fp32_eager"
            ]
        ),
    }


@torch.no_grad()
def run_qknorm_single_cell(
    sys_ckv: ChronoKVSystem,
    val_pool: list[int],
    *,
    n_ppl_windows: int = 16,
    n_copy_eps: int = 32,
    sys_repeats: int = 12,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Run all 4 diagnostic & kernel/pipelining roofline blocks on one cell of the 2x2 QK-Norm x Scale grid."""
    n_p = 2 if is_mock else 16
    p_sz = 32 if is_mock else int(sys_ckv.cfg.page_size)
    chunks = []
    for i in range(n_p):
        st = (i * p_sz) % max(1, len(val_pool) - p_sz)
        raw = sys_ckv._extract_stacked_prerope_kv(
            torch.tensor([val_pool[st : st + p_sz]], dtype=torch.long, device=sys_ckv.device)
        )
        chunks.append(raw["k_pre"].cpu())
        del raw
    k_pre_stats = compute_k_pre_outlier_stats(torch.cat(chunks, dim=2), sys_ckv.llm)
    del chunks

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

    ppl_res = run_qknorm_5arm_4k_ppl(sys_ckv, val_pool, n_windows=n_ppl_windows, k_pages=16, is_mock=is_mock)
    copy_res = run_qknorm_copy_em_axis_ablation(sys_ckv, val_pool, n_episodes=n_copy_eps, is_mock=is_mock)

    gc.collect()
    if sys_ckv.device.type == "cuda":
        torch.cuda.empty_cache()

    sys_ks = (1, 2, 4) if is_mock else (1, 4, 16, 32)
    triton_res = run_triton_systems_and_pipelining_bench(
        sys_ckv, val_pool, k_values=sys_ks, repeats=sys_repeats, is_mock=is_mock
    )

    return {
        "byte_accounting": byte_acct,
        "k_pre_outlier_audit": k_pre_stats,
        "quant_axis_ablation_4k_ppl": ppl_res,
        "copy_em_axis_ablation": copy_res,
        "triton_systems_scaling": triton_res,
    }
