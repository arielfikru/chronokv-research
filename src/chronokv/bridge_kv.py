"""Single-Pass Query-Fused Cross-Page Bridge (`Bridge-KV`) with FlexAttention & Layer-by-Layer Pipelining.

Core Systems & Algorithmic Components:
  1. Zero-Layer-0 Hybrid Neural-Lexical Token Selection (`select_bridge_token_indices`):
     Computes a unified additive salience score across candidate tokens in stitched pages `1..k-1`:
       score(t) = z(Layer0_QK(t))                                 [neural attention salience]
                + w_bge * z(BGE_4Span_Sim(span(t)))               [zero-extra-cost semantic span salience]
                + Lexical_IDF_Clause_Bonus(t)                     [proportional-peak entity clause anchors]
                + Boundary_Ramp_Bonus(t)                          [budget-proportional leading-token sink reset]
                + Mutated_Span_Bonus(t)                           [O(1) edited-page priority]
     Supports 6 isolated modes for clean ablations: `"dual"`, `"boundary_only"` (EPIC / LegoLink),
     `"layer0_qk_only"`, `"semantic_only"` (Layer-0 QK + BGE, zero lexical), `"lexical_idf_only"`, and `"query_only"`.
  2. Single-Pass Query Fusion (`apply_query_fused_bridge_and_prefill`):
     Concatenates `[Bridge_M | Query_Tq]` under exact causal isolation (`kv_idx <= pos_cat[q_idx]`) using
     PyTorch `FlexAttention` BlockMask on CUDA (zero O((M+T_q)(T_mem+T_q)) dense boolean mask) with exact SDPA fallback.
     Handles `M = 0` (`Static 4K2V`) on the identical single-pass engine for 100% symmetric latency comparisons.
  3. 3-Stage Balanced Layer-Range Pipelining (`apply_layer_pipelined_bridge_and_prefill`):
     Partitions layers into Stage 0 `[0, split_l)` (~12% startup, `split_l = min(max(2, L // 8), L - 1)`)
     followed by 2 balanced chunks across `[split_l, L)` on `copy_stream` behind LLM compute on `compute_stream`
     into pre-allocated `[L, H_kv, T_mem, D]` GPU buffers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels.triton_kivi_rope import AsyncLayerPipelinedUnpacker, reset_compiled_unpack_cache
from .mock_models import resolve_decoder_layers, rotate_half
from .quant_store import BF16KVPage, BitPackedKVPage


def _detect_sdpa_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 1, 4))
        kv = torch.zeros((1, 1, 1, 4))
        _ = F.scaled_dot_product_attention(q, kv, kv, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA: bool = _detect_sdpa_gqa()

try:
    from torch.nn.attention.flex_attention import create_block_mask as _flex_create_block_mask
    from torch.nn.attention.flex_attention import flex_attention as _raw_flex_attention

    FLEX_ATTENTION_AVAILABLE = True
except Exception:
    _flex_create_block_mask = None  # type: ignore[assignment]
    _raw_flex_attention = None  # type: ignore[assignment]
    FLEX_ATTENTION_AVAILABLE = False

_COMPILED_FLEX_ATTN: Any = None
_FLEX_POS_BUF: dict[torch.device, torch.Tensor] = {}
_ACTIVE_FLEX_POS_CAT: list[torch.Tensor | None] = [None]
_FLEX_MAX_Q_LEN: int = 16384


def _global_sparse_causal_mask_mod(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    """Module-level mask_mod reading a persistent fixed-shape GPU buffer so `torch.compile(flex_attention)` never recompiles."""
    pos = _ACTIVE_FLEX_POS_CAT[0]
    assert pos is not None
    return kv_idx <= pos[q_idx]


def reset_flex_attention_cache() -> None:
    """Reset Dynamo/FlexAttention cache cleanly when switching between distinct LLM backbones."""
    global _COMPILED_FLEX_ATTN
    _COMPILED_FLEX_ATTN = None
    _ACTIVE_FLEX_POS_CAT[0] = None
    _FLEX_POS_BUF.clear()
    reset_compiled_unpack_cache()
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
        try:
            torch._dynamo.reset()
        except Exception:
            pass


def _get_compiled_flex_attention() -> Any:
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None and _raw_flex_attention is not None:
        try:
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
                torch._dynamo.config.accumulated_cache_size_limit = max(
                    1024, int(getattr(torch._dynamo.config, "accumulated_cache_size_limit", 256))
                )
            _COMPILED_FLEX_ATTN = torch.compile(_raw_flex_attention, dynamic=True)
        except Exception:
            _COMPILED_FLEX_ATTN = _raw_flex_attention
    return _COMPILED_FLEX_ATTN


@dataclass(frozen=True)
class StitchedPageSpan:
    """Global token span `[start_idx, end_idx)` of one page inside `[SINK | Page_0 | ... | Page_{k-1}]`."""

    page_order_idx: int
    start_idx: int
    end_idx: int
    mutated_local_ranges: tuple[tuple[int, int], ...] = ()


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _repeat_kv(kv: torch.Tensor, num_groups: int) -> torch.Tensor:
    if num_groups == 1:
        return kv
    b, h_kv, t, d = kv.shape
    return kv[:, :, None, :, :].expand(b, h_kv, num_groups, t, d).reshape(b, h_kv * num_groups, t, d)


def _sdpa_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    n_groups: int,
    is_causal: bool = False,
) -> torch.Tensor:
    use_causal = bool(is_causal and attn_mask is None)
    if n_groups > 1 and _SDPA_SUPPORTS_GQA:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=use_causal, enable_gqa=True)
    k_full = _repeat_kv(k, n_groups)
    v_full = _repeat_kv(v, n_groups)
    return F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask, is_causal=use_causal)


def _build_sparse_causal_mask_or_block_mask(
    pos_cat: torch.Tensor,  # [N_cat]
    total_cols: int,
    *,
    device: torch.device,
    head_dim: int,
    use_flex_attention: bool,
) -> tuple[Any | None, torch.Tensor | None, bool]:
    """Build a PyTorch `FlexAttention` BlockMask on CUDA (zero O(N_cat*T) mask tensor) or fall back to boolean mask."""
    n_cat = int(pos_cat.shape[0])
    is_pow2_d = head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    # Use FlexAttention BlockMask for non-trivial sequence lengths (>=1 full 128-row Q block)
    # so `block_mask.full_kv_indices` is consistently non-None and never triggers Dynamo None/Tensor guard thrashing.
    if (
        use_flex_attention
        and FLEX_ATTENTION_AVAILABLE
        and device.type == "cuda"
        and is_pow2_d
        and 128 <= n_cat <= _FLEX_MAX_Q_LEN
        and total_cols >= 1024
        and _flex_create_block_mask is not None
    ):
        try:
            buf = _FLEX_POS_BUF.get(device)
            if buf is None:
                buf = torch.zeros(_FLEX_MAX_Q_LEN, dtype=torch.long, device=device)
                _FLEX_POS_BUF[device] = buf
            buf[:n_cat].copy_(pos_cat)
            _ACTIVE_FLEX_POS_CAT[0] = buf
            block_mask = _flex_create_block_mask(
                _global_sparse_causal_mask_mod, B=None, H=None, Q_LEN=n_cat, KV_LEN=total_cols, device=device
            )
            if getattr(block_mask, "full_kv_indices", None) is not None:
                return block_mask, None, True
        except Exception:
            pass

    all_cols = torch.arange(total_cols, device=device, dtype=torch.long).unsqueeze(0)
    allow_mask = (all_cols <= pos_cat.unsqueeze(1)).view(1, 1, n_cat, total_cols)
    return None, allow_mask, False


def _sparse_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_mask: Any | None,
    allow_mask: torch.Tensor | None,
    n_groups: int,
) -> torch.Tensor:
    if block_mask is not None:
        flex_fn = _get_compiled_flex_attention()
        if flex_fn is not None:
            try:
                return flex_fn(q, k, v, block_mask=block_mask, enable_gqa=(n_groups > 1))
            except Exception:
                # Fallback if kernel compilation fails on an unsupported GPU/shape
                pass
    return _sdpa_gqa(q, k, v, attn_mask=allow_mask, n_groups=n_groups)


def _get_rotary_cos_sin(
    llm: nn.Module, x_ref: torch.Tensor, position_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    model_core = getattr(llm, "model", None)
    rotary = getattr(model_core, "rotary_emb", None) if model_core is not None else None
    if rotary is None:
        return None
    cos, sin = rotary(x_ref, position_ids)
    return cos, sin


def _resolve_final_norm_and_head(llm: nn.Module) -> tuple[nn.Module | None, nn.Module]:
    model_core = getattr(llm, "model", None)
    final_norm = getattr(model_core, "norm", None) if model_core is not None else None
    lm_head = getattr(llm, "lm_head", None)
    if lm_head is None:
        raise ValueError(f"Unsupported CausalLM without lm_head: {type(llm).__name__}")
    return final_norm, lm_head


@torch.no_grad()
def select_bridge_token_indices(
    llm: nn.Module,
    query_token_ids: torch.Tensor,
    k_rot_layer0: torch.Tensor,  # [H_kv, T_mem, D]
    page_spans: list[StitchedPageSpan],
    *,
    bridge_ratio: float = 0.05,
    min_tokens: int = 4,
    max_tokens: int | None = None,
    anchor_bonus: float = 1.50,
    bge_span_weight: float = 0.85,
    full_mem_token_ids: torch.Tensor | None = None,
    full_mem_ids_cpu: list[int] | None = None,
    query_content_token_ids: torch.Tensor | None = None,
    delimiter_token_ids: set[int] | None = None,
    page_bge_keys: torch.Tensor | None = None,   # [k, 4, D_bge] or [1, k, 4, D_bge]
    query_bge_emb: torch.Tensor | None = None,   # [1, D_bge] or [D_bge]
    selection_mode: str = "dual",
) -> torch.Tensor:
    """Select sorted global bridge token indices strictly within stitched pages `1 .. k-1`.

    Supported `selection_mode` values (for clean 6-way component ablations):
      - `"boundary_only"`: EPIC / LegoLink baseline (Hu et al., ICML 2025) — leading tokens of pages `1..k-1`.
      - `"layer0_qk_only"`: Pure neural Layer-0 query-key dot-product salience (no BGE, no lexical IDF, no boundary).
      - `"semantic_only"`: Pure neural Layer-0 Q·K + zero-cost BGE 4-span semantic salience (no lexical IDF, no boundary).
      - `"lexical_idf_only"`: Pure lexical sharp-IDF clause bridging (no Layer-0 Q·K, no BGE, no boundary).
      - `"query_only"`: Layer-0 Q·K + BGE 4-span semantic + lexical-IDF clause bridging (no boundary sink-reset).
      - `"dual"` (default): Full Bridge-KV (Boundary sink-reset + Layer-0 Q·K + BGE 4-span + lexical-IDF + mutated spans).
    """
    device = k_rot_layer0.device
    t_mem = int(k_rot_layer0.shape[1])
    if len(page_spans) <= 1 or bridge_ratio <= 0.0:
        return torch.empty(0, dtype=torch.long, device=device)

    p1_start = int(page_spans[1].start_idx)
    n_cand = max(0, t_mem - p1_start)
    if n_cand == 0:
        return torch.empty(0, dtype=torch.long, device=device)

    if bridge_ratio >= 1.0:
        return torch.arange(p1_start, t_mem, device=device, dtype=torch.long)

    target_m = math.ceil(float(bridge_ratio) * t_mem)
    if max_tokens is not None and int(max_tokens) > 0:
        m_keep = min(n_cand, max(int(min_tokens), min(int(max_tokens), target_m)))
    else:
        m_keep = min(n_cand, max(int(min_tokens), target_m))

    # 1. EPIC / LegoLink pure boundary-prefix selection (zero Layer-0 compute, zero query dependence)
    if selection_mode == "boundary_only":
        n_stitched = max(1, len(page_spans) - 1)
        base_per = m_keep // n_stitched
        rem = m_keep - base_per * n_stitched
        chosen: list[int] = []
        for idx_s, sp in enumerate(page_spans[1:]):
            want = base_per + (1 if idx_s < rem else 0)
            take = min(sp.end_idx - sp.start_idx, want)
            if take > 0:
                chosen.extend(range(sp.start_idx, sp.start_idx + take))
        if len(chosen) < m_keep:
            chosen_set = set(chosen)
            for sp in page_spans[1:]:
                for pos in range(sp.start_idx, sp.end_idx):
                    if pos not in chosen_set:
                        chosen.append(pos)
                        chosen_set.add(pos)
                        if len(chosen) >= m_keep:
                            break
                if len(chosen) >= m_keep:
                    break
        chosen.sort()
        return torch.tensor(chosen[:m_keep], device=device, dtype=torch.long)

    q_for_score = (
        query_content_token_ids
        if (query_content_token_ids is not None and int(query_content_token_ids.shape[1]) > 0)
        else query_token_ids
    )

    use_layer0_qk = selection_mode in ("dual", "query_only", "layer0_qk_only", "semantic_only")
    use_bge_span = selection_mode in ("dual", "query_only", "semantic_only")
    use_lexical_idf = selection_mode in ("dual", "query_only", "lexical_idf_only")
    use_boundary = selection_mode == "dual"

    # 2. Neural Layer-0 Q·K salience (z-scored across candidate tokens in pages 1..k-1)
    if use_layer0_qk:
        layers = resolve_decoder_layers(llm)
        layer0 = layers[0]
        attn0 = layer0.self_attn
        h_dim = int(k_rot_layer0.shape[-1])
        n_kv = int(k_rot_layer0.shape[0])
        n_q = int(attn0.q_proj.out_features // h_dim)
        n_groups = max(1, n_q // n_kv)

        t_q = int(q_for_score.shape[1])
        h_q = llm.get_input_embeddings()(q_for_score)
        hn_q = layer0.input_layernorm(h_q)
        q0 = attn0.q_proj(hn_q).view(1, t_q, n_q, h_dim)
        if getattr(attn0, "q_norm", None) is not None:
            q0 = attn0.q_norm(q0)
        q0 = q0.transpose(1, 2)  # [1, H_q, T_q, D]

        pos_q = torch.arange(t_mem, t_mem + t_q, device=device, dtype=torch.long).unsqueeze(0)
        cs_q = _get_rotary_cos_sin(llm, q0, pos_q)
        if cs_q is not None:
            cq = cs_q[0].unsqueeze(1).to(q0.dtype)
            sq = cs_q[1].unsqueeze(1).to(q0.dtype)
            q0 = (q0 * cq) + (rotate_half(q0) * sq)

        k0_cand = _repeat_kv(k_rot_layer0[:, p1_start:, :].unsqueeze(0), n_groups)  # [1, H_q, N_cand, D]
        logits = torch.matmul(q0.float(), k0_cand.float().transpose(-2, -1)) / math.sqrt(h_dim)
        salience = logits.amax(dim=(0, 1, 2))  # [N_cand]
        sal_std = salience.std().clamp_min(1e-6)
        salience = (salience - salience.mean()) / sal_std
    else:
        salience = torch.zeros(n_cand, device=device, dtype=torch.float32)

    # 3. Zero-extra-cost BGE 4-Span Semantic Salience (reuses already-indexed page bge_keys, handles paraphrased queries!)
    if use_bge_span and bge_span_weight > 0.0 and page_bge_keys is not None and query_bge_emb is not None:
        pk = page_bge_keys[0] if page_bge_keys.ndim == 4 else page_bge_keys  # [k, 4, D_bge]
        if int(pk.shape[0]) == len(page_spans) and int(pk.shape[0]) > 1:
            stitched_pk = pk[1:].to(device=device, dtype=torch.float32)  # [k-1, 4, D_bge]
            q_vec = query_bge_emb.reshape(-1).to(device=device, dtype=torch.float32)
            q_vec = F.normalize(q_vec, dim=-1)
            pk_norm = F.normalize(stitched_pk, dim=-1)
            span_sims = torch.einsum("psd,d->ps", pk_norm, q_vec)  # [k-1, 4]
            s_std = span_sims.std().clamp_min(1e-6)
            span_z = (span_sims - span_sims.mean()) / s_std
            n_spans = int(span_z.shape[1])
            for p_i, sp in enumerate(page_spans[1:]):
                rel_st = int(sp.start_idx) - p1_start
                rel_en = int(sp.end_idx) - p1_start
                plen = max(1, rel_en - rel_st)
                for s_i in range(n_spans):
                    s_lo = rel_st + (plen * s_i) // n_spans
                    s_hi = rel_st + (plen * (s_i + 1)) // n_spans
                    if s_hi > s_lo:
                        salience[s_lo:s_hi] += float(bge_span_weight) * span_z[p_i, s_i]

    # 4. Proportional-peak delimiter-bounded Lexical-IDF Clause Bridging (avoids full-sequence GPU->CPU transfer when full_mem_ids_cpu given)
    page_bounds = [(int(sp.start_idx) - p1_start, int(sp.end_idx) - p1_start) for sp in page_spans[1:]]
    if use_lexical_idf and full_mem_token_ids is not None and int(full_mem_token_ids.shape[1]) == t_mem:
        cand_ids = full_mem_token_ids[0, p1_start:]  # [N_cand]
        q_unique = torch.unique(q_for_score[0])
        if int(q_unique.numel()) > 0:
            matches = cand_ids.unsqueeze(1) == q_unique.unsqueeze(0)  # [N_cand, U]
            freq = matches.sum(dim=0)  # [U]
            max_allowed_freq = max(4, int(0.04 * n_cand))
            valid_mask = (freq >= 1) & (freq <= max_allowed_freq)
            if bool(valid_mask.any()):
                denom_log = math.log(float(n_cand) + 1.0)
                idf_weights = torch.log((float(n_cand) + 1.0) / (freq[valid_mask].float() + 1.0)) / max(1e-6, denom_log)
                idf_sharp = idf_weights.pow(2.5)
                tok_bonus = (matches[:, valid_mask].float() * idf_sharp.unsqueeze(0)).amax(dim=1)  # [N_cand]

                if n_cand >= 8:
                    cluster_score = (
                        F.avg_pool1d(tok_bonus.view(1, 1, n_cand), kernel_size=7, stride=1, padding=3).view(n_cand) * 7.0
                    )
                else:
                    cluster_score = tok_bonus.clone()
                anchor_score = tok_bonus + 0.65 * cluster_score

                # Scale max_peaks proportionally to bridge budget M (prevents saturation at 4K-8K+ contexts!)
                max_peaks = max(3, min(16, int(round(m_keep / 32.0))))
                eligible = tok_bonus > 0.25
                masked_anchor = torch.where(eligible, anchor_score, torch.full_like(anchor_score, -1e9))
                k_short = min(max(32, max_peaks * 8), n_cand)
                top_vals, top_pos = torch.topk(masked_anchor, k=k_short, largest=True)
                top_pos_cpu = top_pos.cpu().tolist()
                top_vals_cpu = top_vals.cpu().tolist()

                peaks: list[tuple[int, float]] = []
                for pos, val in zip(top_pos_cpu, top_vals_cpu):
                    if val <= -1e8:
                        break
                    if all(abs(pos - p_prev) >= 16 for p_prev, _ in peaks):
                        peaks.append((int(pos), float(val)))
                        if len(peaks) >= max_peaks:
                            break

                if peaks:
                    delims = delimiter_token_ids or set()
                    # Zero GPU->CPU full-sequence transfer when full_mem_ids_cpu is provided from CPU page store!
                    if delims:
                        if full_mem_ids_cpu is not None and len(full_mem_ids_cpu) == t_mem:
                            cand_list: list[int] | None = full_mem_ids_cpu[p1_start:]
                        else:
                            cand_list = cand_ids.cpu().tolist()
                    else:
                        cand_list = None
                    for hp, peak_w in peaks:
                        p_lo, p_hi = 0, n_cand
                        for b_lo, b_hi in page_bounds:
                            if b_lo <= hp < b_hi:
                                p_lo, p_hi = b_lo, b_hi
                                break
                        lo = max(p_lo, hp - 5)
                        hi = min(p_hi, hp + 22)
                        if cand_list is not None:
                            for off in range(hp - 1, lo - 1, -1):
                                if cand_list[off] in delims:
                                    lo = off + 1
                                    break
                            for off in range(hp + 1, hi):
                                if cand_list[off] in delims:
                                    hi = off + 1
                                    break
                        w_eff = min(3.5, peak_w)
                        salience[lo:hi] += 1.65 * w_eff
                        salience[hp] += 0.75 * w_eff

    # 5. Calibrated Boundary Sink-Reset Ramp + O(1) Mutated-Span Priority
    # Cap boundary ramp to <=8 leading tokens/page (~15% of M) with moderate weight so it neutralizes
    # independent-encoding pseudo-sinks without starving query-salient passages on 8K (k=32) multi-doc QA.
    if anchor_bonus > 0.0:
        n_stitched = max(1, len(page_spans) - 1)
        boundary_per_page = max(2, min(8, int(round(0.15 * m_keep / n_stitched))))
        for sp in page_spans[1:]:
            if use_boundary:
                b_len = min(sp.end_idx - sp.start_idx, boundary_per_page)
                if b_len > 0:
                    rel_st = sp.start_idx - p1_start
                    ramp = torch.linspace(1.25, 0.85, steps=b_len, device=device, dtype=salience.dtype)
                    salience[rel_st : rel_st + b_len] += float(anchor_bonus) * 0.55 * ramp
            if selection_mode in ("dual", "query_only"):
                for m_lo, m_hi in sp.mutated_local_ranges:
                    span_hi = m_hi if (m_hi - m_lo) <= 48 else (m_lo + 12)
                    g_lo = max(p1_start, sp.start_idx + m_lo)
                    g_hi = min(sp.end_idx, sp.start_idx + span_hi)
                    if g_hi > g_lo:
                        salience[g_lo - p1_start : g_hi - p1_start] += float(anchor_bonus) * 2.20

    top_rel = torch.topk(salience, k=m_keep, largest=True).indices
    bridge_idx = torch.sort(top_rel + p1_start).values
    return bridge_idx


@torch.no_grad()
def apply_query_guided_bridge_kv(
    llm: nn.Module,
    full_mem_token_ids: torch.Tensor,  # [1, T_mem]
    query_token_ids: torch.Tensor,     # [1, T_q]
    k_rot: torch.Tensor,               # [L, H_kv, T_mem, D]
    v_cat: torch.Tensor,               # [L, H_kv, T_mem, D]
    page_spans: list[StitchedPageSpan],
    *,
    bridge_ratio: float = 0.05,
    min_tokens: int = 4,
    max_tokens: int | None = None,
    anchor_bonus: float = 1.50,
    bge_span_weight: float = 0.85,
    explicit_bridge_indices: torch.Tensor | None = None,
    full_mem_ids_cpu: list[int] | None = None,
    query_content_token_ids: torch.Tensor | None = None,
    delimiter_token_ids: set[int] | None = None,
    page_bge_keys: torch.Tensor | None = None,
    query_bge_emb: torch.Tensor | None = None,
    selection_mode: str = "dual",
    use_flex_attention: bool = True,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Selectively re-materialize causal cross-page KV for `M` bridge tokens across layers `0..L-1`."""
    device = k_rot.device
    _sync_cuda(device)
    t0 = time.perf_counter()

    if explicit_bridge_indices is not None:
        bridge_idx = torch.sort(explicit_bridge_indices.to(device=device, dtype=torch.long)).values
    else:
        bridge_idx = select_bridge_token_indices(
            llm,
            query_token_ids,
            k_rot[0],
            page_spans,
            bridge_ratio=bridge_ratio,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            anchor_bonus=anchor_bonus,
            bge_span_weight=bge_span_weight,
            full_mem_token_ids=full_mem_token_ids,
            full_mem_ids_cpu=full_mem_ids_cpu,
            query_content_token_ids=query_content_token_ids,
            delimiter_token_ids=delimiter_token_ids,
            page_bge_keys=page_bge_keys,
            query_bge_emb=query_bge_emb,
            selection_mode=selection_mode,
        )

    m_tok = int(bridge_idx.numel())
    t_mem = int(k_rot.shape[2])
    if m_tok == 0:
        _sync_cuda(device)
        return k_rot, v_cat, {
            "bridge_tokens": 0,
            "bridge_effective_ratio": 0.0,
            "bridge_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "used_flex_attention": False,
        }

    layers = resolve_decoder_layers(llm)
    k_out = k_rot if inplace else k_rot.clone()
    v_out = v_cat if inplace else v_cat.clone()

    b_tok_ids = full_mem_token_ids[:, bridge_idx]
    h_b = llm.get_input_embeddings()(b_tok_ids)
    pos_b = bridge_idx.unsqueeze(0)
    cs_b = _get_rotary_cos_sin(llm, h_b, pos_b)

    h_dim = int(k_out.shape[-1])
    n_kv = int(k_out.shape[1])
    block_mask, allow_mask, used_flex = _build_sparse_causal_mask_or_block_mask(
        bridge_idx, t_mem, device=device, head_dim=h_dim, use_flex_attention=use_flex_attention
    )

    for l_idx, layer in enumerate(layers):
        attn = layer.self_attn
        n_q = int(attn.q_proj.out_features // h_dim)
        n_groups = max(1, n_q // n_kv)

        hn = layer.input_layernorm(h_b)
        q_b = attn.q_proj(hn).view(1, m_tok, n_q, h_dim)
        k_b = attn.k_proj(hn).view(1, m_tok, n_kv, h_dim)
        v_b = attn.v_proj(hn).view(1, m_tok, n_kv, h_dim)
        if getattr(attn, "q_norm", None) is not None:
            q_b = attn.q_norm(q_b)
        if getattr(attn, "k_norm", None) is not None:
            k_b = attn.k_norm(k_b)

        q_b = q_b.transpose(1, 2)
        k_b = k_b.transpose(1, 2)
        v_b = v_b.transpose(1, 2)

        if cs_b is not None:
            cb = cs_b[0].unsqueeze(1).to(q_b.dtype)
            sb = cs_b[1].unsqueeze(1).to(q_b.dtype)
            q_b = (q_b * cb) + (rotate_half(q_b) * sb)
            k_b = (k_b * cb) + (rotate_half(k_b) * sb)

        k_out[l_idx, :, bridge_idx, :] = k_b[0].to(k_out.dtype)
        v_out[l_idx, :, bridge_idx, :] = v_b[0].to(v_out.dtype)

        attn_out = _sparse_causal_attention(
            q_b,
            k_out[l_idx : l_idx + 1].to(q_b.dtype),
            v_out[l_idx : l_idx + 1].to(q_b.dtype),
            block_mask=block_mask,
            allow_mask=allow_mask,
            n_groups=n_groups,
        )
        proj_out = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, m_tok, -1))
        h_b = h_b + proj_out
        h_b = h_b + layer.mlp(layer.post_attention_layernorm(h_b))

    _sync_cuda(device)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return k_out, v_out, {
        "bridge_tokens": m_tok,
        "bridge_effective_ratio": round(m_tok / max(1, t_mem), 4),
        "bridge_ms": ms,
        "used_flex_attention": used_flex,
    }


@torch.no_grad()
def apply_query_fused_bridge_and_prefill(
    llm: nn.Module,
    full_mem_token_ids: torch.Tensor,  # [1, T_mem]
    query_token_ids: torch.Tensor,     # [1, T_q]
    k_rot: torch.Tensor,               # [L, H_kv, T_mem, D]
    v_cat: torch.Tensor,               # [L, H_kv, T_mem, D]
    page_spans: list[StitchedPageSpan],
    *,
    cache_factory: Any,
    bridge_ratio: float = 0.05,
    min_tokens: int = 4,
    max_tokens: int | None = None,
    anchor_bonus: float = 1.50,
    bge_span_weight: float = 0.85,
    explicit_bridge_indices: torch.Tensor | None = None,
    full_mem_ids_cpu: list[int] | None = None,
    query_content_token_ids: torch.Tensor | None = None,
    delimiter_token_ids: set[int] | None = None,
    page_bge_keys: torch.Tensor | None = None,
    query_bge_emb: torch.Tensor | None = None,
    selection_mode: str = "dual",
    use_flex_attention: bool = True,
    inplace: bool = True,
    populate_cache: bool = True,
) -> tuple[int, torch.Tensor, Any | None, dict[str, Any]]:
    """Single-Pass Query-Fused `Bridge-KV` (`[Bridge_M | Query_Tq]`) reading frozen LLM weights ONCE from HBM.

    Supports `M = 0` (`bridge_ratio=0.0`, i.e., `Static 4K2V`) on the EXACT same lean decoder loop for 100%
    symmetric latency measurements across `Static`, `EPIC`, `Bridge-KV`, and `CacheBlend`.
    """
    device = k_rot.device
    _sync_cuda(device)
    t0 = time.perf_counter()

    t_mem = int(k_rot.shape[2])
    t_q = int(query_token_ids.shape[1])

    if explicit_bridge_indices is not None:
        bridge_idx = torch.sort(explicit_bridge_indices.to(device=device, dtype=torch.long)).values
    else:
        bridge_idx = select_bridge_token_indices(
            llm,
            query_token_ids,
            k_rot[0],
            page_spans,
            bridge_ratio=bridge_ratio,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            anchor_bonus=anchor_bonus,
            bge_span_weight=bge_span_weight,
            full_mem_token_ids=full_mem_token_ids,
            full_mem_ids_cpu=full_mem_ids_cpu,
            query_content_token_ids=query_content_token_ids,
            delimiter_token_ids=delimiter_token_ids,
            page_bge_keys=page_bge_keys,
            query_bge_emb=query_bge_emb,
            selection_mode=selection_mode,
        )

    m_tok = int(bridge_idx.numel())
    n_cat = m_tok + t_q

    layers = resolve_decoder_layers(llm)
    final_norm, lm_head = _resolve_final_norm_and_head(llm)

    k_mem = k_rot if (inplace or m_tok == 0) else k_rot.clone()
    v_mem = v_cat if (inplace or m_tok == 0) else v_cat.clone()

    q_pos = torch.arange(t_mem, t_mem + t_q, device=device, dtype=torch.long)
    if m_tok > 0:
        cat_ids = torch.cat((full_mem_token_ids[:, bridge_idx], query_token_ids), dim=1)  # [1, M + T_q]
        pos_cat = torch.cat((bridge_idx, q_pos), dim=0)
    else:
        cat_ids = query_token_ids
        pos_cat = q_pos

    h_cat = llm.get_input_embeddings()(cat_ids)
    cs_cat = _get_rotary_cos_sin(llm, h_cat, pos_cat.unsqueeze(0))

    total_cols = t_mem + t_q
    h_dim = int(k_mem.shape[-1])
    n_kv = int(k_mem.shape[1])
    block_mask, allow_mask, used_flex = _build_sparse_causal_mask_or_block_mask(
        pos_cat, total_cols, device=device, head_dim=h_dim, use_flex_attention=use_flex_attention
    )
    cache = cache_factory() if populate_cache else None

    for l_idx, layer in enumerate(layers):
        attn = layer.self_attn
        n_q = int(attn.q_proj.out_features // h_dim)
        n_groups = max(1, n_q // n_kv)

        hn = layer.input_layernorm(h_cat)
        q_c = attn.q_proj(hn).view(1, n_cat, n_q, h_dim)
        k_c = attn.k_proj(hn).view(1, n_cat, n_kv, h_dim)
        v_c = attn.v_proj(hn).view(1, n_cat, n_kv, h_dim)
        if getattr(attn, "q_norm", None) is not None:
            q_c = attn.q_norm(q_c)
        if getattr(attn, "k_norm", None) is not None:
            k_c = attn.k_norm(k_c)

        q_c = q_c.transpose(1, 2)
        k_c = k_c.transpose(1, 2)
        v_c = v_c.transpose(1, 2)

        if cs_cat is not None:
            cc = cs_cat[0].unsqueeze(1).to(q_c.dtype)
            sc = cs_cat[1].unsqueeze(1).to(q_c.dtype)
            q_c = (q_c * cc) + (rotate_half(q_c) * sc)
            k_c = (k_c * cc) + (rotate_half(k_c) * sc)

        if m_tok > 0:
            k_mem[l_idx, :, bridge_idx, :] = k_c[0, :, :m_tok, :].to(k_mem.dtype)
            v_mem[l_idx, :, bridge_idx, :] = v_c[0, :, :m_tok, :].to(v_mem.dtype)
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
        proj_out = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, n_cat, -1))
        h_cat = h_cat + proj_out
        h_cat = h_cat + layer.mlp(layer.post_attention_layernorm(h_cat))

    last_h = h_cat[:, -1:, :]
    if final_norm is not None:
        last_h = final_norm(last_h)
    first_logits = lm_head(last_h)[:, -1, :]
    first_tok = int(torch.argmax(first_logits, dim=-1).item())

    _sync_cuda(device)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return first_tok, first_logits, cache, {
        "bridge_tokens": m_tok,
        "bridge_effective_ratio": round(m_tok / max(1, t_mem), 4),
        "fused_bridge_prefill_ms": ms,
        "bridge_ms": ms,
        "used_flex_attention": used_flex,
    }


@torch.no_grad()
def apply_layer_pipelined_bridge_and_prefill(
    llm: nn.Module,
    sink_k_pre: torch.Tensor,          # [L, H_kv, sink_len, D]
    sink_v: torch.Tensor,              # [L, H_kv, sink_len, D]
    pages: list[BitPackedKVPage] | list[BF16KVPage],
    unpacker: AsyncLayerPipelinedUnpacker,
    full_mem_token_ids: torch.Tensor,  # [1, T_mem]
    query_token_ids: torch.Tensor,     # [1, T_q]
    page_spans: list[StitchedPageSpan],
    *,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
    out_dtype: torch.dtype,
    cache_factory: Any,
    bridge_ratio: float = 0.05,
    min_tokens: int = 4,
    max_tokens: int | None = None,
    anchor_bonus: float = 1.50,
    bge_span_weight: float = 0.85,
    explicit_bridge_indices: torch.Tensor | None = None,
    full_mem_ids_cpu: list[int] | None = None,
    query_content_token_ids: torch.Tensor | None = None,
    delimiter_token_ids: set[int] | None = None,
    page_bge_keys: torch.Tensor | None = None,
    query_bge_emb: torch.Tensor | None = None,
    selection_mode: str = "dual",
    use_triton: bool = True,
    use_flex_attention: bool = True,
    populate_cache: bool = True,
) -> tuple[int, torch.Tensor, Any | None, dict[str, Any]]:
    """3-Stage Balanced Layer-Range Pipelined Execution (`[0..split_l)` startup + 2 balanced stages across `[split_l..L)`).

    Allocates `[L, H_kv, T_mem, D]` GPU KV buffers up front, transfers + unpacks Stage 0 (`[0..split_l)`,
    ~12% of layers) before launching LLM Layer 0, and overlaps the 2 remaining layer-range stages on
    `copy_stream` behind LLM compute on `compute_stream` with per-stage CUDA events.
    Works identically for `BitPackedKVPage` (`4K2V`) and `BF16KVPage` (native BF16 roofline comparison) as well
    as `bridge_ratio=0.0` (`Static`), `EPIC`, and `Bridge-KV`.
    """
    device = sink_k_pre.device
    layers = resolve_decoder_layers(llm)
    num_layers = len(layers)
    _, n_kv, sink_len, h_dim = sink_k_pre.shape
    t_mem = sink_len + sum(int(p.valid_len) for p in pages)
    t_q = int(query_token_ids.shape[1])
    total_cols = t_mem + t_q
    is_bf16_pages = bool(pages and isinstance(pages[0], BF16KVPage))

    _sync_cuda(device)
    t0 = time.perf_counter()

    # 3-Stage Balanced Layer-Range Pipelining:
    #   Stage 0 = [0, split_l) with ~12% of layers (minimal startup wait)
    #   Stages 1..2 = 2 balanced chunks across [split_l, num_layers) on copy_stream with per-stage CUDA events.
    #   Minimizes Python/Triton launch overhead while eliminating the monolithic remaining-layers stall!
    split_l = min(max(2, num_layers // 8), num_layers - 1) if num_layers > 2 else max(1, num_layers // 2)
    stage_ranges: list[tuple[int, int]] = [(0, split_l)]
    if split_l < num_layers:
        rem = num_layers - split_l
        if rem >= 6:
            mid_l = split_l + rem // 2
            stage_ranges.append((split_l, mid_l))
            stage_ranges.append((mid_l, num_layers))
        else:
            stage_ranges.append((split_l, num_layers))
    stage_start_to_idx = {l0: s_idx for s_idx, (l0, _l1) in enumerate(stage_ranges)}

    out_k = torch.empty((num_layers, n_kv, t_mem, h_dim), dtype=out_dtype, device=device)
    out_v = torch.empty((num_layers, n_kv, t_mem, h_dim), dtype=out_dtype, device=device)

    use_async = bool(unpacker.enable_async and unpacker.copy_stream is not None and device.type == "cuda")
    compute_stream = torch.cuda.current_stream(device) if use_async else None
    copy_stream = unpacker.copy_stream if use_async else None

    def _enqueue_range(l0: int, l1: int) -> bool:
        if is_bf16_pages:
            unpacker.unpack_bf16_layer_range_into(
                l0, l1, sink_k_pre[l0:l1], sink_v[l0:l1],
                pages,  # type: ignore[arg-type]
                out_k[l0:l1], out_v[l0:l1], cos_table=cos_table, sin_table=sin_table,
            )
            return False
        return unpacker.unpack_layer_range_into(
            l0, l1, sink_k_pre[l0:l1], sink_v[l0:l1],
            pages,  # type: ignore[arg-type]
            out_k[l0:l1], out_v[l0:l1], cos_table=cos_table, sin_table=sin_table, use_triton=use_triton,
        )

    used_triton_any = False
    stage_events: dict[int, Any] = {}

    if use_async and copy_stream is not None and compute_stream is not None:
        init_ev = torch.cuda.Event()
        init_ev.record(compute_stream)
        copy_stream.wait_event(init_ev)
        with torch.cuda.stream(copy_stream):
            for s_idx, (l0, l1) in enumerate(stage_ranges):
                ran_s = _enqueue_range(l0, l1)
                used_triton_any = used_triton_any or ran_s
                ev_s = torch.cuda.Event()
                ev_s.record(copy_stream)
                stage_events[s_idx] = ev_s
        compute_stream.wait_event(stage_events[0])
    else:
        ran0 = _enqueue_range(0, split_l)
        used_triton_any = used_triton_any or ran0

    # Select bridge tokens using freshly unpacked Layer-0 keys (while Stage 1 is streaming in asynchronously!)
    if explicit_bridge_indices is not None:
        bridge_idx = torch.sort(explicit_bridge_indices.to(device=device, dtype=torch.long)).values
    else:
        bridge_idx = select_bridge_token_indices(
            llm,
            query_token_ids,
            out_k[0],
            page_spans,
            bridge_ratio=bridge_ratio,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            anchor_bonus=anchor_bonus,
            bge_span_weight=bge_span_weight,
            full_mem_token_ids=full_mem_token_ids,
            full_mem_ids_cpu=full_mem_ids_cpu,
            query_content_token_ids=query_content_token_ids,
            delimiter_token_ids=delimiter_token_ids,
            page_bge_keys=page_bge_keys,
            query_bge_emb=query_bge_emb,
            selection_mode=selection_mode,
        )

    m_tok = int(bridge_idx.numel())
    n_cat = m_tok + t_q
    q_pos = torch.arange(t_mem, total_cols, device=device, dtype=torch.long)
    if m_tok > 0:
        cat_ids = torch.cat((full_mem_token_ids[:, bridge_idx], query_token_ids), dim=1)
        pos_cat = torch.cat((bridge_idx, q_pos), dim=0)
    else:
        cat_ids = query_token_ids
        pos_cat = q_pos

    h_cat = llm.get_input_embeddings()(cat_ids)
    cs_cat = _get_rotary_cos_sin(llm, h_cat, pos_cat.unsqueeze(0))
    block_mask, allow_mask, used_flex = _build_sparse_causal_mask_or_block_mask(
        pos_cat, total_cols, device=device, head_dim=h_dim, use_flex_attention=use_flex_attention
    )
    final_norm, lm_head = _resolve_final_norm_and_head(llm)
    cache = cache_factory() if populate_cache else None

    for l_idx, layer in enumerate(layers):
        if l_idx > 0 and l_idx in stage_start_to_idx:
            s_idx = stage_start_to_idx[l_idx]
            if use_async and compute_stream is not None and s_idx in stage_events:
                compute_stream.wait_event(stage_events[s_idx])
            elif not use_async:
                l0_s, l1_s = stage_ranges[s_idx]
                ran_s = _enqueue_range(l0_s, l1_s)
                used_triton_any = used_triton_any or ran_s

        attn = layer.self_attn
        n_q = int(attn.q_proj.out_features // h_dim)
        n_groups = max(1, n_q // n_kv)

        hn = layer.input_layernorm(h_cat)
        q_c = attn.q_proj(hn).view(1, n_cat, n_q, h_dim)
        k_c = attn.k_proj(hn).view(1, n_cat, n_kv, h_dim)
        v_c = attn.v_proj(hn).view(1, n_cat, n_kv, h_dim)
        if getattr(attn, "q_norm", None) is not None:
            q_c = attn.q_norm(q_c)
        if getattr(attn, "k_norm", None) is not None:
            k_c = attn.k_norm(k_c)

        q_c = q_c.transpose(1, 2)
        k_c = k_c.transpose(1, 2)
        v_c = v_c.transpose(1, 2)

        if cs_cat is not None:
            cc = cs_cat[0].unsqueeze(1).to(q_c.dtype)
            sc = cs_cat[1].unsqueeze(1).to(q_c.dtype)
            q_c = (q_c * cc) + (rotate_half(q_c) * sc)
            k_c = (k_c * cc) + (rotate_half(k_c) * sc)

        if m_tok > 0:
            out_k[l_idx, :, bridge_idx, :] = k_c[0, :, :m_tok, :].to(out_k.dtype)
            out_v[l_idx, :, bridge_idx, :] = v_c[0, :, :m_tok, :].to(out_v.dtype)
            k_q_l = k_c[:, :, m_tok:, :].to(out_k.dtype)
            v_q_l = v_c[:, :, m_tok:, :].to(out_v.dtype)
        else:
            k_q_l = k_c.to(out_k.dtype)
            v_q_l = v_c.to(out_v.dtype)

        k_all = torch.cat((out_k[l_idx : l_idx + 1], k_q_l), dim=2)
        v_all = torch.cat((out_v[l_idx : l_idx + 1], v_q_l), dim=2)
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
        proj_out = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, n_cat, -1))
        h_cat = h_cat + proj_out
        h_cat = h_cat + layer.mlp(layer.post_attention_layernorm(h_cat))

    last_h = h_cat[:, -1:, :]
    if final_norm is not None:
        last_h = final_norm(last_h)
    first_logits = lm_head(last_h)[:, -1, :]
    first_tok = int(torch.argmax(first_logits, dim=-1).item())

    _sync_cuda(device)
    e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return first_tok, first_logits, cache, {
        "bridge_tokens": m_tok,
        "bridge_effective_ratio": round(m_tok / max(1, t_mem), 4),
        "e2e_pipelined_ttft_ms": e2e_ms,
        "fused_bridge_prefill_ms": e2e_ms,
        "pipeline_split_layer": split_l,
        "pipeline_num_stages": len(stage_ranges),
        "used_triton": used_triton_any,
        "used_flex_attention": used_flex,
        "layer_pipelined": use_async,
        "page_precision": "bf16" if is_bf16_pages else "4k2v",
    }
