"""Fair same-harness `CacheBlend` baseline (Yao et al., EuroSys 2025) supporting both 4K2V and Native BF16 caches."""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn

from .bridge_kv import (
    StitchedPageSpan,
    _build_sparse_causal_mask_or_block_mask,
    _get_rotary_cos_sin,
    _resolve_final_norm_and_head,
    _sdpa_gqa,
    _sparse_causal_attention,
    _sync_cuda,
    apply_query_guided_bridge_kv,
)
from .mock_models import resolve_decoder_layers, rotate_half


@torch.no_grad()
def apply_cacheblend_fused_prefill(
    llm: nn.Module,
    full_mem_token_ids: torch.Tensor,  # [1, T_mem]
    query_token_ids: torch.Tensor,     # [1, T_q]
    k_rot: torch.Tensor,               # [L, H_kv, T_mem, D]
    v_cat: torch.Tensor,               # [L, H_kv, T_mem, D]
    page_spans: list[StitchedPageSpan],
    *,
    cache_factory: Any,
    recompute_ratio: float = 0.15,
    use_flex_attention: bool = True,
    inplace: bool = True,
    populate_cache: bool = True,
) -> tuple[int, torch.Tensor, Any | None, dict[str, Any]]:
    """Fair single-pass query-fused CacheBlend baseline (Yao et al., EuroSys 2025).

    Runs Layer 0 ONCE across `[Mem | Query]` using FlashAttention (`is_causal=True, attn_mask=None`), ranks top-`r%`
    HKVD tokens strictly within pages `1..k-1` by Layer-1 V-deviation vs. stored `v_cat[1]`, reuses the computed
    Layer-1 `hn1` / `v1_true` without redundant projection, and runs Layers `1 .. L-1` on the identical single-pass
    engine (`FlexAttention` BlockMask on CUDA) as `Bridge-KV` and `EPIC`.
    """
    device = k_rot.device
    _sync_cuda(device)
    t0 = time.perf_counter()

    t_mem = int(k_rot.shape[2])
    t_q = int(query_token_ids.shape[1])
    total_cols = t_mem + t_q

    layers = resolve_decoder_layers(llm)
    final_norm, lm_head = _resolve_final_norm_and_head(llm)
    k_mem = k_rot if inplace else k_rot.clone()
    v_mem = v_cat if inplace else v_cat.clone()
    h_dim = int(k_mem.shape[-1])
    n_kv = int(k_mem.shape[1])
    cache = cache_factory() if populate_cache else None

    # Layer 0: single dense FlashAttention pass over [Mem | Query] (required by CacheBlend for Layer-1 V-drift)
    all_ids = torch.cat((full_mem_token_ids, query_token_ids), dim=1)  # [1, T_mem + T_q]
    h_all = llm.get_input_embeddings()(all_ids)
    pos_all = torch.arange(total_cols, device=device, dtype=torch.long)
    cs_all = _get_rotary_cos_sin(llm, h_all, pos_all.unsqueeze(0))

    l0 = layers[0]
    a0 = l0.self_attn
    n_q0 = int(a0.q_proj.out_features // h_dim)
    n_g0 = max(1, n_q0 // n_kv)

    hn0 = l0.input_layernorm(h_all)
    q0 = a0.q_proj(hn0).view(1, total_cols, n_q0, h_dim)
    k0 = a0.k_proj(hn0).view(1, total_cols, n_kv, h_dim)
    v0 = a0.v_proj(hn0).view(1, total_cols, n_kv, h_dim)
    if getattr(a0, "q_norm", None) is not None:
        q0 = a0.q_norm(q0)
    if getattr(a0, "k_norm", None) is not None:
        k0 = a0.k_norm(k0)
    q0 = q0.transpose(1, 2)
    k0 = k0.transpose(1, 2)
    v0 = v0.transpose(1, 2)
    if cs_all is not None:
        c0 = cs_all[0].unsqueeze(1).to(q0.dtype)
        s0 = cs_all[1].unsqueeze(1).to(q0.dtype)
        q0 = (q0 * c0) + (rotate_half(q0) * s0)
        k0 = (k0 * c0) + (rotate_half(k0) * s0)

    k_mem[0] = k0[0, :, :t_mem, :].to(k_mem.dtype)
    v_mem[0] = v0[0, :, :t_mem, :].to(v_mem.dtype)
    if cache is not None:
        cache.update(k0.to(k_mem.dtype), v0.to(v_mem.dtype), 0)

    attn0 = _sdpa_gqa(q0, k0.to(q0.dtype), v0.to(q0.dtype), attn_mask=None, n_groups=n_g0, is_causal=True)
    h1_all = h_all + a0.o_proj(attn0.transpose(1, 2).contiguous().view(1, total_cols, -1))
    h1_all = h1_all + l0.mlp(l0.post_attention_layernorm(h1_all))

    # Select top-r% HKVD tokens strictly within pages 1..k-1 using Layer-1 V-deviation (reused in Layer 1 below!)
    p1_start = int(page_spans[1].start_idx) if len(page_spans) > 1 else t_mem
    cached_hn1_cat: torch.Tensor | None = None
    cached_v1_hkvd: torch.Tensor | None = None
    if len(layers) > 1 and len(page_spans) > 1 and recompute_ratio > 0.0 and p1_start < t_mem:
        l1 = layers[1]
        a1 = l1.self_attn
        hn1_mem = l1.input_layernorm(h1_all[:, :t_mem, :])
        v1_true = a1.v_proj(hn1_mem).view(1, t_mem, n_kv, h_dim).transpose(1, 2)[0]
        drift = (v1_true.float() - v_mem[1].float()).norm(dim=-1).mean(dim=0)
        drift[:p1_start] = -1e9
        m_keep = max(1, min(t_mem - p1_start, math.ceil(float(recompute_ratio) * t_mem)))
        hkvd_idx = torch.sort(torch.topk(drift, k=m_keep, largest=True).indices).values
        hn1_q = l1.input_layernorm(h1_all[:, t_mem:, :])
        cached_hn1_cat = torch.cat((hn1_mem[:, hkvd_idx, :], hn1_q), dim=1)
        cached_v1_hkvd = v1_true[:, hkvd_idx, :].unsqueeze(0)
    else:
        hkvd_idx = torch.empty(0, dtype=torch.long, device=device)

    m_tok = int(hkvd_idx.numel())
    n_cat = m_tok + t_q
    q_pos = torch.arange(t_mem, total_cols, device=device, dtype=torch.long)

    if m_tok > 0:
        h_cat = torch.cat((h1_all[:, hkvd_idx, :], h1_all[:, t_mem:, :]), dim=1)
        pos_cat = torch.cat((hkvd_idx, q_pos), dim=0)
    else:
        h_cat = h1_all[:, t_mem:, :]
        pos_cat = q_pos

    cs_cat = _get_rotary_cos_sin(llm, h_cat, pos_cat.unsqueeze(0))
    block_mask, allow_mask, used_flex = _build_sparse_causal_mask_or_block_mask(
        pos_cat, total_cols, device=device, head_dim=h_dim, use_flex_attention=use_flex_attention
    )

    # Layers 1..L-1: single fused pass over [HKVD_M | Query_Tq]
    for l_idx in range(1, len(layers)):
        layer = layers[l_idx]
        attn = layer.self_attn
        n_q = int(attn.q_proj.out_features // h_dim)
        n_groups = max(1, n_q // n_kv)

        if l_idx == 1 and cached_hn1_cat is not None and cached_v1_hkvd is not None:
            hn = cached_hn1_cat
            q_c = attn.q_proj(hn).view(1, n_cat, n_q, h_dim)
            k_c = attn.k_proj(hn).view(1, n_cat, n_kv, h_dim)
            v_q_raw = attn.v_proj(hn[:, m_tok:, :]).view(1, t_q, n_kv, h_dim).transpose(1, 2)
            v_c = torch.cat((cached_v1_hkvd, v_q_raw), dim=2)
        else:
            hn = layer.input_layernorm(h_cat)
            q_c = attn.q_proj(hn).view(1, n_cat, n_q, h_dim)
            k_c = attn.k_proj(hn).view(1, n_cat, n_kv, h_dim)
            v_c = attn.v_proj(hn).view(1, n_cat, n_kv, h_dim).transpose(1, 2)

        if getattr(attn, "q_norm", None) is not None:
            q_c = attn.q_norm(q_c)
        if getattr(attn, "k_norm", None) is not None:
            k_c = attn.k_norm(k_c)

        q_c = q_c.transpose(1, 2)
        k_c = k_c.transpose(1, 2)

        if cs_cat is not None:
            cc = cs_cat[0].unsqueeze(1).to(q_c.dtype)
            sc = cs_cat[1].unsqueeze(1).to(q_c.dtype)
            q_c = (q_c * cc) + (rotate_half(q_c) * sc)
            k_c = (k_c * cc) + (rotate_half(k_c) * sc)

        if m_tok > 0:
            k_mem[l_idx, :, hkvd_idx, :] = k_c[0, :, :m_tok, :].to(k_mem.dtype)
            v_mem[l_idx, :, hkvd_idx, :] = v_c[0, :, :m_tok, :].to(v_mem.dtype)
            k_q_l = k_c[:, :, m_tok:, :].to(k_mem.dtype)
            v_q_l = v_c[:, :, m_tok:, :].to(v_mem.dtype)
        else:
            k_q_l = k_c.to(k_mem.dtype)
            v_q_l = v_c.to(v_mem.dtype)

        k_all = torch.cat((k_mem[l_idx : l_idx + 1], k_q_l), dim=2)
        v_all = torch.cat((v_mem[l_idx : l_idx + 1], v_q_l), dim=2)
        if cache is not None:
            cache.update(k_all, v_all, l_idx)

        attn_out = _sparse_causal_attention(
            q_c,
            k_all.to(q_c.dtype),
            v_all.to(q_c.dtype),
            block_mask=block_mask,
            allow_mask=allow_mask,
            n_groups=n_groups,
        )
        h_cat = h_cat + attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, n_cat, -1))
        h_cat = h_cat + layer.mlp(layer.post_attention_layernorm(h_cat))

    last_h = h_cat[:, -1:, :]
    if final_norm is not None:
        last_h = final_norm(last_h)
    first_logits = lm_head(last_h)[:, -1, :]
    first_tok = int(torch.argmax(first_logits, dim=-1).item())

    _sync_cuda(device)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return first_tok, first_logits, cache, {
        "recomputed_tokens": m_tok,
        "recompute_effective_ratio": round(m_tok / max(1, t_mem), 4),
        "fused_cacheblend_prefill_ms": ms,
        "cacheblend_ms": ms,
        "used_flex_attention": used_flex,
    }


@torch.no_grad()
def apply_cacheblend_pipelined_prefill(
    llm: nn.Module,
    sink_k_pre: torch.Tensor,
    sink_v: torch.Tensor,
    pages: list[Any],  # list[BF16KVPage]
    unpacker: Any,     # AsyncLayerPipelinedUnpacker
    full_mem_token_ids: torch.Tensor,  # [1, T_mem]
    query_token_ids: torch.Tensor,     # [1, T_q]
    page_spans: list[StitchedPageSpan],
    *,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
    out_dtype: torch.dtype,
    cache_factory: Any,
    recompute_ratio: float = 0.15,
    use_flex_attention: bool = True,
    populate_cache: bool = True,
) -> tuple[int, torch.Tensor, Any | None, dict[str, Any]]:
    """True loading-recomputation pipelined Native BF16 CacheBlend baseline (Yao et al., EuroSys 2025).

    Overlaps Layer-1 (`[1..2)`) and Layers `[2..L)` pinned BF16 H2D + BF16 RoPE on `unpacker.copy_stream`
    concurrently behind Layer-0 dense FlashAttention prefill on `compute_stream`, syncing Layer 1 before
    HKVD V-drift selection and Layers `2..L` before Layer 2 attention.
    """
    device = sink_k_pre.device
    layers = resolve_decoder_layers(llm)
    final_norm, lm_head = _resolve_final_norm_and_head(llm)
    num_layers = len(layers)
    _, n_kv, sink_len, h_dim = sink_k_pre.shape
    t_mem = sink_len + sum(int(p.valid_len) for p in pages)
    t_q = int(query_token_ids.shape[1])
    total_cols = t_mem + t_q

    _sync_cuda(device)
    t0 = time.perf_counter()

    k_mem = torch.empty((num_layers, n_kv, t_mem, h_dim), dtype=out_dtype, device=device)
    v_mem = torch.empty((num_layers, n_kv, t_mem, h_dim), dtype=out_dtype, device=device)
    cache = cache_factory() if populate_cache else None

    use_async = bool(unpacker.enable_async and unpacker.copy_stream is not None and device.type == "cuda")
    compute_stream = torch.cuda.current_stream(device) if use_async else None
    copy_stream = unpacker.copy_stream if use_async else None

    # Multi-stage EuroSys '25 loading-recomputation pipelining:
    # Stage 0 = [1, 2) for Layer-1 HKVD V-drift, followed by balanced ~6-layer chunks across [2, L)
    # on copy_stream with per-stage CUDA events. Avoids both the Layer-2 monolithic stall AND
    # the 1,120-call Python GIL launch storm of per-layer single-page loops!
    cb_stages: list[tuple[int, int]] = []
    if num_layers > 1:
        cb_stages.append((1, 2))
    if num_layers > 2:
        rem_l = num_layers - 2
        cb_step = max(2, (rem_l + 4) // 5)  # 5 balanced stages across [2, L)
        cur_l = 2
        while cur_l < num_layers:
            nxt_l = min(num_layers, cur_l + cb_step)
            cb_stages.append((cur_l, nxt_l))
            cur_l = nxt_l
    cb_stage_start_to_idx = {l0: s_idx for s_idx, (l0, _l1) in enumerate(cb_stages)}

    ev_stages: dict[int, Any] = {}
    if use_async and copy_stream is not None and compute_stream is not None:
        init_ev = torch.cuda.Event()
        init_ev.record(compute_stream)
        copy_stream.wait_event(init_ev)
        with torch.cuda.stream(copy_stream):
            for s_idx, (l0_s, l1_s) in enumerate(cb_stages):
                unpacker.unpack_bf16_layer_range_into(
                    l0_s,
                    l1_s,
                    sink_k_pre[l0_s:l1_s],
                    sink_v[l0_s:l1_s],
                    pages,
                    k_mem[l0_s:l1_s],
                    v_mem[l0_s:l1_s],
                    cos_table=cos_table,
                    sin_table=sin_table,
                )
                ev_s = torch.cuda.Event()
                ev_s.record(copy_stream)
                ev_stages[s_idx] = ev_s
    else:
        if num_layers > 1:
            unpacker.unpack_bf16_layer_range_into(
                1, num_layers, sink_k_pre[1:], sink_v[1:], pages, k_mem[1:], v_mem[1:],
                cos_table=cos_table, sin_table=sin_table,
            )

    # Layer 0 dense prefill runs on compute_stream CONCURRENTLY with Layers 1..L-1 H2D+RoPE on copy_stream!
    all_ids = torch.cat((full_mem_token_ids, query_token_ids), dim=1)
    h_all = llm.get_input_embeddings()(all_ids)
    pos_all = torch.arange(total_cols, device=device, dtype=torch.long)
    cs_all = _get_rotary_cos_sin(llm, h_all, pos_all.unsqueeze(0))

    l0 = layers[0]
    a0 = l0.self_attn
    n_q0 = int(a0.q_proj.out_features // h_dim)
    n_g0 = max(1, n_q0 // n_kv)

    hn0 = l0.input_layernorm(h_all)
    q0 = a0.q_proj(hn0).view(1, total_cols, n_q0, h_dim)
    k0 = a0.k_proj(hn0).view(1, total_cols, n_kv, h_dim)
    v0 = a0.v_proj(hn0).view(1, total_cols, n_kv, h_dim)
    if getattr(a0, "q_norm", None) is not None:
        q0 = a0.q_norm(q0)
    if getattr(a0, "k_norm", None) is not None:
        k0 = a0.k_norm(k0)
    q0 = q0.transpose(1, 2)
    k0 = k0.transpose(1, 2)
    v0 = v0.transpose(1, 2)
    if cs_all is not None:
        c0 = cs_all[0].unsqueeze(1).to(q0.dtype)
        s0 = cs_all[1].unsqueeze(1).to(q0.dtype)
        q0 = (q0 * c0) + (rotate_half(q0) * s0)
        k0 = (k0 * c0) + (rotate_half(k0) * s0)

    k_mem[0] = k0[0, :, :t_mem, :].to(k_mem.dtype)
    v_mem[0] = v0[0, :, :t_mem, :].to(v_mem.dtype)
    if cache is not None:
        cache.update(k0.to(k_mem.dtype), v0.to(v_mem.dtype), 0)

    attn0 = _sdpa_gqa(q0, k0.to(q0.dtype), v0.to(q0.dtype), attn_mask=None, n_groups=n_g0, is_causal=True)
    h1_all = h_all + a0.o_proj(attn0.transpose(1, 2).contiguous().view(1, total_cols, -1))
    h1_all = h1_all + l0.mlp(l0.post_attention_layernorm(h1_all))

    # Sync only Layer-1 KV before computing HKVD V-drift (Layers 2..L-1 continue loading on copy_stream!)
    if 0 in ev_stages and compute_stream is not None:
        compute_stream.wait_event(ev_stages[0])

    p1_start = int(page_spans[1].start_idx) if len(page_spans) > 1 else t_mem
    cached_hn1_cat: torch.Tensor | None = None
    cached_v1_hkvd: torch.Tensor | None = None
    if num_layers > 1 and len(page_spans) > 1 and recompute_ratio > 0.0 and p1_start < t_mem:
        l1 = layers[1]
        a1 = l1.self_attn
        hn1_mem = l1.input_layernorm(h1_all[:, :t_mem, :])
        v1_true = a1.v_proj(hn1_mem).view(1, t_mem, n_kv, h_dim).transpose(1, 2)[0]
        drift = (v1_true.float() - v_mem[1].float()).norm(dim=-1).mean(dim=0)
        drift[:p1_start] = -1e9
        m_keep = max(1, min(t_mem - p1_start, math.ceil(float(recompute_ratio) * t_mem)))
        hkvd_idx = torch.sort(torch.topk(drift, k=m_keep, largest=True).indices).values
        hn1_q = l1.input_layernorm(h1_all[:, t_mem:, :])
        cached_hn1_cat = torch.cat((hn1_mem[:, hkvd_idx, :], hn1_q), dim=1)
        cached_v1_hkvd = v1_true[:, hkvd_idx, :].unsqueeze(0)
    else:
        hkvd_idx = torch.empty(0, dtype=torch.long, device=device)

    m_tok = int(hkvd_idx.numel())
    n_cat = m_tok + t_q
    q_pos = torch.arange(t_mem, total_cols, device=device, dtype=torch.long)

    if m_tok > 0:
        h_cat = torch.cat((h1_all[:, hkvd_idx, :], h1_all[:, t_mem:, :]), dim=1)
        pos_cat = torch.cat((hkvd_idx, q_pos), dim=0)
    else:
        h_cat = h1_all[:, t_mem:, :]
        pos_cat = q_pos

    cs_cat = _get_rotary_cos_sin(llm, h_cat, pos_cat.unsqueeze(0))
    block_mask, allow_mask, used_flex = _build_sparse_causal_mask_or_block_mask(
        pos_cat, total_cols, device=device, head_dim=h_dim, use_flex_attention=use_flex_attention
    )

    for l_idx in range(1, num_layers):
        if l_idx > 1 and l_idx in cb_stage_start_to_idx and compute_stream is not None:
            s_idx = cb_stage_start_to_idx[l_idx]
            if s_idx in ev_stages:
                compute_stream.wait_event(ev_stages[s_idx])

        layer = layers[l_idx]
        attn = layer.self_attn
        n_q = int(attn.q_proj.out_features // h_dim)
        n_groups = max(1, n_q // n_kv)

        if l_idx == 1 and cached_hn1_cat is not None and cached_v1_hkvd is not None:
            hn = cached_hn1_cat
            q_c = attn.q_proj(hn).view(1, n_cat, n_q, h_dim)
            k_c = attn.k_proj(hn).view(1, n_cat, n_kv, h_dim)
            v_q_raw = attn.v_proj(hn[:, m_tok:, :]).view(1, t_q, n_kv, h_dim).transpose(1, 2)
            v_c = torch.cat((cached_v1_hkvd, v_q_raw), dim=2)
        else:
            hn = layer.input_layernorm(h_cat)
            q_c = attn.q_proj(hn).view(1, n_cat, n_q, h_dim)
            k_c = attn.k_proj(hn).view(1, n_cat, n_kv, h_dim)
            v_c = attn.v_proj(hn).view(1, n_cat, n_kv, h_dim).transpose(1, 2)

        if getattr(attn, "q_norm", None) is not None:
            q_c = attn.q_norm(q_c)
        if getattr(attn, "k_norm", None) is not None:
            k_c = attn.k_norm(k_c)

        q_c = q_c.transpose(1, 2)
        k_c = k_c.transpose(1, 2)

        if cs_cat is not None:
            cc = cs_cat[0].unsqueeze(1).to(q_c.dtype)
            sc = cs_cat[1].unsqueeze(1).to(q_c.dtype)
            q_c = (q_c * cc) + (rotate_half(q_c) * sc)
            k_c = (k_c * cc) + (rotate_half(k_c) * sc)

        if m_tok > 0:
            k_mem[l_idx, :, hkvd_idx, :] = k_c[0, :, :m_tok, :].to(k_mem.dtype)
            v_mem[l_idx, :, hkvd_idx, :] = v_c[0, :, :m_tok, :].to(v_mem.dtype)
            k_q_l = k_c[:, :, m_tok:, :].to(k_mem.dtype)
            v_q_l = v_c[:, :, m_tok:, :].to(v_mem.dtype)
        else:
            k_q_l = k_c.to(k_mem.dtype)
            v_q_l = v_c.to(v_mem.dtype)

        k_all = torch.cat((k_mem[l_idx : l_idx + 1], k_q_l), dim=2)
        v_all = torch.cat((v_mem[l_idx : l_idx + 1], v_q_l), dim=2)
        if cache is not None:
            cache.update(k_all, v_all, l_idx)

        attn_out = _sparse_causal_attention(
            q_c,
            k_all.to(q_c.dtype),
            v_all.to(q_c.dtype),
            block_mask=block_mask,
            allow_mask=allow_mask,
            n_groups=n_groups,
        )
        h_cat = h_cat + attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, n_cat, -1))
        h_cat = h_cat + layer.mlp(layer.post_attention_layernorm(h_cat))

    last_h = h_cat[:, -1:, :]
    if final_norm is not None:
        last_h = final_norm(last_h)
    first_logits = lm_head(last_h)[:, -1, :]
    first_tok = int(torch.argmax(first_logits, dim=-1).item())

    _sync_cuda(device)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return first_tok, first_logits, cache, {
        "recomputed_tokens": m_tok,
        "recompute_effective_ratio": round(m_tok / max(1, t_mem), 4),
        "e2e_cacheblend_pipelined_ms": ms,
        "used_flex_attention": used_flex,
    }


@torch.no_grad()
def apply_cacheblend_baseline(
    llm: nn.Module,
    full_mem_token_ids: torch.Tensor,
    query_token_ids: torch.Tensor,
    k_rot: torch.Tensor,
    v_cat: torch.Tensor,
    page_spans: list[StitchedPageSpan],
    *,
    recompute_ratio: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Standalone KV-only CacheBlend helper retained for KV-level parity tests."""
    device = k_rot.device
    _sync_cuda(device)
    t0 = time.perf_counter()
    t_mem = int(k_rot.shape[2])
    if len(page_spans) <= 1 or recompute_ratio <= 0.0:
        return k_rot, v_cat, {"recomputed_tokens": 0, "cacheblend_ms": 0.0}

    layers = resolve_decoder_layers(llm)
    h0 = llm.get_input_embeddings()(full_mem_token_ids)
    pos_all = torch.arange(t_mem, device=device, dtype=torch.long).unsqueeze(0)
    pos_emb_all = _get_rotary_cos_sin(llm, h0, pos_all)
    out0 = layers[0](h0, position_embeddings=pos_emb_all, use_cache=False)
    h1 = out0[0] if isinstance(out0, tuple) else out0

    if len(layers) > 1:
        l1 = layers[1]
        a1 = l1.self_attn
        hd = int(k_rot.shape[-1])
        nkv = int(k_rot.shape[1])
        hn1 = l1.input_layernorm(h1)
        v1_true = a1.v_proj(hn1).view(1, t_mem, nkv, hd).transpose(1, 2)[0]
        drift = (v1_true.float() - v_cat[1].float()).norm(dim=-1).mean(dim=0)
    else:
        drift = torch.ones(t_mem, device=device)

    p1_start = int(page_spans[1].start_idx)
    drift[:p1_start] = -1e9
    m_keep = max(1, min(t_mem - p1_start, math.ceil(recompute_ratio * t_mem)))
    top_idx = torch.sort(torch.topk(drift, k=m_keep, largest=True).indices).values

    k_out, v_out, br_stats = apply_query_guided_bridge_kv(
        llm,
        full_mem_token_ids,
        query_token_ids,
        k_rot,
        v_cat,
        page_spans,
        explicit_bridge_indices=top_idx,
    )
    _sync_cuda(device)
    return k_out, v_out, {
        "recomputed_tokens": br_stats["bridge_tokens"],
        "cacheblend_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
