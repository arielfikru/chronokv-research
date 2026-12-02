"""Fused 2D Register-Tiled Triton `uint4`/`uint2` Unpack + Affine KIVI Dequant + Contiguous RoPE Kernel.

Supports both whole-page assembly AND cross-stage single-layer unpack (`triton_unpack_dequant_rope_layer`)
for layer-by-layer H2D + Triton pipelining overlapped with LLM transformer computation.

Provides three clean, reproducible PyTorch baselines in `eager_assemble_bitpacked_pages`:
  - `mode="bf16_eager"`: Vectorized BF16 unpack + dequant + RoPE (zero inner CUDA syncs).
  - `mode="fp32_eager"`: Exact FP32 unpack + dequant + RoPE with single final cast (zero FP32->BF16->FP32 round-trip;
    matches Triton's in-register FP32 arithmetic to <= 1 BF16 ULP).
  - `mode="torch_compile"`: `torch.compile` (Inductor) fused unpack + dequant + RoPE baseline.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from ..mock_models import rotate_half
from ..quant_store import BF16KVPage, BitPackedKVLayerView, BitPackedKVPage, unpack_quant_codes

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


if TRITON_AVAILABLE:

    @triton.jit
    def _triton_unpack_dequant_rope_k_tiled_kernel(
        k_packed_ptr,
        k_scale_ptr,
        k_min_ptr,
        cos_ptr,
        sin_ptr,
        out_k_ptr,
        valid_len,
        total_len,
        pos_offset,
        g_k,
        num_kv_heads: tl.constexpr,
        k_layer_byte_stride,
        ks_layer_stride,
        n_grp_k: tl.constexpr,
        head_dim: tl.constexpr,
        half_dim: tl.constexpr,
        block_t: tl.constexpr,
        has_rope: tl.constexpr,
    ):
        """2D register-tiled K kernel handling both whole-page `[L*H_kv, n_tb]` and single-layer `[H_kv, n_tb]`."""
        pid_lh = tl.program_id(0)
        pid_tb = tl.program_id(1)

        l_idx = pid_lh // num_kv_heads
        h_idx = pid_lh % num_kv_heads

        t_offs = (pid_tb * block_t + tl.arange(0, block_t))[:, None]  # [BLOCK_T, 1]
        t_mask = t_offs < valid_len

        d1 = tl.arange(0, half_dim)[None, :]  # [1, HALF_D]
        d2 = d1 + half_dim

        k_layer_base = l_idx * k_layer_byte_stride
        row_local = (h_idx * valid_len + t_offs) * head_dim
        flat1 = row_local + d1
        flat2 = row_local + d2

        b1 = tl.load(k_packed_ptr + k_layer_base + (flat1 >> 1), mask=t_mask, other=0)
        c1 = ((b1 >> ((flat1 & 1) * 4)) & 0x0F).to(tl.float32)

        b2 = tl.load(k_packed_ptr + k_layer_base + (flat2 >> 1), mask=t_mask, other=0)
        c2 = ((b2 >> ((flat2 & 1) * 4)) & 0x0F).to(tl.float32)

        if n_grp_k == 1:
            sc_base = l_idx * ks_layer_stride + h_idx * head_dim
            sc1 = tl.load(k_scale_ptr + sc_base + d1).to(tl.float32)
            mn1 = tl.load(k_min_ptr + sc_base + d1).to(tl.float32)
            sc2 = tl.load(k_scale_ptr + sc_base + d2).to(tl.float32)
            mn2 = tl.load(k_min_ptr + sc_base + d2).to(tl.float32)
        else:
            grp_t = t_offs // g_k
            sc_base = l_idx * ks_layer_stride + (h_idx * n_grp_k + grp_t) * head_dim
            sc1 = tl.load(k_scale_ptr + sc_base + d1, mask=t_mask, other=0.0).to(tl.float32)
            mn1 = tl.load(k_min_ptr + sc_base + d1, mask=t_mask, other=0.0).to(tl.float32)
            sc2 = tl.load(k_scale_ptr + sc_base + d2, mask=t_mask, other=0.0).to(tl.float32)
            mn2 = tl.load(k_min_ptr + sc_base + d2, mask=t_mask, other=0.0).to(tl.float32)

        k1 = c1 * sc1 + mn1
        k2 = c2 * sc2 + mn2

        global_pos = pos_offset + t_offs
        if has_rope:
            cs_base = global_pos * head_dim
            cos1 = tl.load(cos_ptr + cs_base + d1, mask=t_mask, other=1.0).to(tl.float32)
            sin1 = tl.load(sin_ptr + cs_base + d1, mask=t_mask, other=0.0).to(tl.float32)
            cos2 = tl.load(cos_ptr + cs_base + d2, mask=t_mask, other=1.0).to(tl.float32)
            sin2 = tl.load(sin_ptr + cs_base + d2, mask=t_mask, other=0.0).to(tl.float32)
            rot1 = k1 * cos1 - k2 * sin1
            rot2 = k2 * cos2 + k1 * sin2
        else:
            rot1 = k1
            rot2 = k2

        out_base = (pid_lh * total_len + global_pos) * head_dim
        tl.store(out_k_ptr + out_base + d1, rot1, mask=t_mask)
        tl.store(out_k_ptr + out_base + d2, rot2, mask=t_mask)

    @triton.jit
    def _triton_unpack_dequant_v_tiled_kernel(
        v_packed_ptr,
        v_scale_ptr,
        v_min_ptr,
        out_v_ptr,
        valid_len,
        total_len,
        pos_offset,
        num_kv_heads: tl.constexpr,
        v_layer_byte_stride,
        vs_layer_stride,
        g_v: tl.constexpr,
        n_grp_v: tl.constexpr,
        head_dim: tl.constexpr,
        block_t: tl.constexpr,
        v_bits: tl.constexpr,
    ):
        """2D register-tiled V kernel handling both whole-page `[L*H_kv, n_tb]` and single-layer `[H_kv, n_tb]`."""
        pid_lh = tl.program_id(0)
        pid_tb = tl.program_id(1)

        l_idx = pid_lh // num_kv_heads
        h_idx = pid_lh % num_kv_heads

        t_offs = (pid_tb * block_t + tl.arange(0, block_t))[:, None]  # [BLOCK_T, 1]
        t_mask = t_offs < valid_len
        d = tl.arange(0, head_dim)[None, :]  # [1, HEAD_DIM]

        v_layer_base = l_idx * v_layer_byte_stride
        flat = (h_idx * valid_len + t_offs) * head_dim + d
        if v_bits == 2:
            b = tl.load(v_packed_ptr + v_layer_base + (flat >> 2), mask=t_mask, other=0)
            codes = ((b >> ((flat & 3) * 2)) & 0x03).to(tl.float32)
        else:
            b = tl.load(v_packed_ptr + v_layer_base + (flat >> 1), mask=t_mask, other=0)
            codes = ((b >> ((flat & 1) * 4)) & 0x0F).to(tl.float32)

        grp_d = d // g_v
        sc_idx = l_idx * vs_layer_stride + (h_idx * valid_len + t_offs) * n_grp_v + grp_d
        sc = tl.load(v_scale_ptr + sc_idx, mask=t_mask, other=0.0).to(tl.float32)
        mn = tl.load(v_min_ptr + sc_idx, mask=t_mask, other=0.0).to(tl.float32)
        val = codes * sc + mn

        global_pos = pos_offset + t_offs
        out_base = (pid_lh * total_len + global_pos) * head_dim
        tl.store(out_v_ptr + out_base + d, val, mask=t_mask)


def pytorch_unpack_dequant_rope_layer(
    lv_gpu: BitPackedKVLayerView,
    out_k_l: torch.Tensor,  # [H_kv, total_len, D]
    out_v_l: torch.Tensor,  # [H_kv, total_len, D]
    *,
    pos_offset: int,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
) -> None:
    """Exact single-layer PyTorch reference writing `[H_kv, vlen, D]` into `out_k_l/out_v_l` in-place."""
    vlen = lv_gpu.valid_len
    out_dtype = out_k_l.dtype

    if lv_gpu.k_bits >= 16:
        k_deq = lv_gpu.k_packed.to(torch.float32)
    else:
        kc = unpack_quant_codes(lv_gpu.k_packed, lv_gpu.k_numel, lv_gpu.k_codes_shape, lv_gpu.k_bits)
        k_deq = (kc.to(torch.float32) * lv_gpu.k_scale.to(torch.float32) + lv_gpu.k_min.to(torch.float32)).view(
            lv_gpu.k_orig_shape
        )

    if cos_table is not None and sin_table is not None:
        c_slice = cos_table[pos_offset : pos_offset + vlen].float().unsqueeze(0)
        s_slice = sin_table[pos_offset : pos_offset + vlen].float().unsqueeze(0)
        k_rot = (k_deq * c_slice) + (rotate_half(k_deq) * s_slice)
    else:
        k_rot = k_deq

    if lv_gpu.v_bits >= 16:
        v_deq = lv_gpu.v_packed.to(torch.float32)
    else:
        vc = unpack_quant_codes(lv_gpu.v_packed, lv_gpu.v_numel, lv_gpu.v_codes_shape, lv_gpu.v_bits)
        v_deq = (vc.to(torch.float32) * lv_gpu.v_scale.to(torch.float32) + lv_gpu.v_min.to(torch.float32)).view(
            lv_gpu.v_orig_shape
        )

    out_k_l[:, pos_offset : pos_offset + vlen, :] = k_rot.to(out_dtype)
    out_v_l[:, pos_offset : pos_offset + vlen, :] = v_deq.to(out_dtype)


def pytorch_unpack_dequant_rope_page(
    bp_gpu: BitPackedKVPage,
    out_k: torch.Tensor,
    out_v: torch.Tensor,
    *,
    pos_offset: int,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
) -> None:
    """Exact PyTorch FP32 reference writing unpacked + dequantized + RoPE-rotated page into `out_k/out_v` in-place."""
    vlen = bp_gpu.valid_len
    out_dtype = out_k.dtype

    if bp_gpu.k_bits >= 16:
        k_deq = bp_gpu.k_packed.to(torch.float32)
    else:
        kp_c = bp_gpu.k_packed.contiguous()
        kc = unpack_quant_codes(kp_c, bp_gpu.k_numel, bp_gpu.k_codes_shape, bp_gpu.k_bits)
        k_deq = (kc.to(torch.float32) * bp_gpu.k_scale.to(torch.float32) + bp_gpu.k_min.to(torch.float32)).view(
            bp_gpu.k_orig_shape
        )

    if cos_table is not None and sin_table is not None:
        c_slice = cos_table[pos_offset : pos_offset + vlen].float().view(1, 1, vlen, -1)
        s_slice = sin_table[pos_offset : pos_offset + vlen].float().view(1, 1, vlen, -1)
        k_rot = (k_deq * c_slice) + (rotate_half(k_deq) * s_slice)
    else:
        k_rot = k_deq

    if bp_gpu.v_bits >= 16:
        v_deq = bp_gpu.v_packed.to(torch.float32)
    else:
        vp_c = bp_gpu.v_packed.contiguous()
        vc = unpack_quant_codes(vp_c, bp_gpu.v_numel, bp_gpu.v_codes_shape, bp_gpu.v_bits)
        v_deq = (vc.to(torch.float32) * bp_gpu.v_scale.to(torch.float32) + bp_gpu.v_min.to(torch.float32)).view(
            bp_gpu.v_orig_shape
        )

    out_k[:, :, pos_offset : pos_offset + vlen, :] = k_rot.to(out_dtype)
    out_v[:, :, pos_offset : pos_offset + vlen, :] = v_deq.to(out_dtype)


def _unpack_dequant_rope_page_core(
    k_packed: torch.Tensor,
    k_scale: torch.Tensor,
    k_min: torch.Tensor,
    v_packed: torch.Tensor,
    v_scale: torch.Tensor,
    v_min: torch.Tensor,
    c_slice: torch.Tensor | None,
    s_slice: torch.Tensor | None,
    k_numel: int,
    k_codes_shape: tuple[int, ...],
    k_orig_shape: tuple[int, ...],
    k_bits: int,
    v_numel: int,
    v_codes_shape: tuple[int, ...],
    v_orig_shape: tuple[int, ...],
    v_bits: int,
    compute_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure tensor op for BF16-eager, exact FP32-eager, and `torch.compile` (Inductor) baselines."""
    if k_bits == 4:
        lo = k_packed & 0x0F
        hi = (k_packed >> 4) & 0x0F
        kc = torch.stack((lo, hi), dim=-1).reshape(-1)[:k_numel].view(k_codes_shape)
    elif k_bits == 2:
        c0 = k_packed & 0x03
        c1 = (k_packed >> 2) & 0x03
        c2 = (k_packed >> 4) & 0x03
        c3 = (k_packed >> 6) & 0x03
        kc = torch.stack((c0, c1, c2, c3), dim=-1).reshape(-1)[:k_numel].view(k_codes_shape)
    else:
        kc = k_packed.view(k_codes_shape)

    k_deq = (kc.to(compute_dtype) * k_scale.to(compute_dtype) + k_min.to(compute_dtype)).view(k_orig_shape)
    if c_slice is not None and s_slice is not None:
        half = k_deq.shape[-1] // 2
        k_rot_half = torch.cat((-k_deq[..., half:], k_deq[..., :half]), dim=-1)
        k_out = (k_deq * c_slice) + (k_rot_half * s_slice)
    else:
        k_out = k_deq

    if v_bits == 2:
        c0 = v_packed & 0x03
        c1 = (v_packed >> 2) & 0x03
        c2 = (v_packed >> 4) & 0x03
        c3 = (v_packed >> 6) & 0x03
        vc = torch.stack((c0, c1, c2, c3), dim=-1).reshape(-1)[:v_numel].view(v_codes_shape)
    elif v_bits == 4:
        lo = v_packed & 0x0F
        hi = (v_packed >> 4) & 0x0F
        vc = torch.stack((lo, hi), dim=-1).reshape(-1)[:v_numel].view(v_codes_shape)
    else:
        vc = v_packed.view(v_codes_shape)

    v_out = (vc.to(compute_dtype) * v_scale.to(compute_dtype) + v_min.to(compute_dtype)).view(v_orig_shape)
    return k_out.to(out_dtype), v_out.to(out_dtype)


def _unpack_dequant_rope_4k2v_compiled_inplace(
    k_packed: torch.Tensor,
    k_scale: torch.Tensor,
    k_min: torch.Tensor,
    v_packed: torch.Tensor,
    v_scale: torch.Tensor,
    v_min: torch.Tensor,
    c_slice: torch.Tensor | None,
    s_slice: torch.Tensor | None,
    k_out_slice: torch.Tensor,
    v_out_slice: torch.Tensor,
) -> None:
    """In-place, strided-input 4K2V BF16 unpack + dequant + RoPE for fair `torch.compile` Inductor baseline.

    Avoids both eager `.contiguous()` pre-copies on layer-major strided blobs and out-of-place HBM round-trips
    by writing directly into `k_out_slice` and `v_out_slice` inside the compiled graph.
    """
    out_dtype = k_out_slice.dtype
    n_l, n_h, n_gk, d = k_scale.shape
    t_len = v_scale.shape[2]
    n_gv = v_scale.shape[3]
    g_k = t_len // n_gk
    g_v = d // n_gv

    kp = k_packed.view(n_l, -1) if k_packed.ndim == 1 else k_packed
    kc = torch.stack((kp & 0x0F, (kp >> 4) & 0x0F), dim=-1).reshape(n_l, n_h, n_gk, g_k, d)
    k_deq = (kc.to(out_dtype) * k_scale.to(out_dtype).unsqueeze(3) + k_min.to(out_dtype).unsqueeze(3)).reshape(
        n_l, n_h, t_len, d
    )
    if c_slice is not None and s_slice is not None:
        half = d // 2
        k_rot_half = torch.cat((-k_deq[..., half:], k_deq[..., :half]), dim=-1)
        k_out = (k_deq * c_slice) + (k_rot_half * s_slice)
    else:
        k_out = k_deq
    k_out_slice.copy_(k_out)

    vp = v_packed.view(n_l, -1) if v_packed.ndim == 1 else v_packed
    vc = torch.stack(
        (vp & 0x03, (vp >> 2) & 0x03, (vp >> 4) & 0x03, (vp >> 6) & 0x03), dim=-1
    ).reshape(n_l, n_h, t_len, n_gv, g_v)
    v_out = (vc.to(out_dtype) * v_scale.to(out_dtype).unsqueeze(-1) + v_min.to(out_dtype).unsqueeze(-1)).reshape(
        n_l, n_h, t_len, d
    )
    v_out_slice.copy_(v_out)


_COMPILED_UNPACK_FN: Any = None


def reset_compiled_unpack_cache() -> None:
    global _COMPILED_UNPACK_FN
    _COMPILED_UNPACK_FN = None


def _get_compiled_unpack_fn() -> Any:
    global _COMPILED_UNPACK_FN
    if _COMPILED_UNPACK_FN is None:
        if hasattr(torch, "compile"):
            try:
                _COMPILED_UNPACK_FN = torch.compile(_unpack_dequant_rope_4k2v_compiled_inplace)
            except Exception:
                _COMPILED_UNPACK_FN = _unpack_dequant_rope_4k2v_compiled_inplace
        else:
            _COMPILED_UNPACK_FN = _unpack_dequant_rope_4k2v_compiled_inplace
    return _COMPILED_UNPACK_FN


def eager_assemble_bitpacked_pages(
    sink_k_pre: torch.Tensor,
    sink_v: torch.Tensor,
    pages: list[BitPackedKVPage],
    *,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
    out_dtype: torch.dtype,
    device: torch.device,
    mode: str = "fp32_eager",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Reproducible batched PyTorch baselines with 3 total CUDA sync boundaries (zero inner-loop syncs).

    Supported `mode`:
      - `"bf16_eager"`: Vectorized BF16 unpack + dequant + RoPE (matches out_dtype precision, lowest eager HBM traffic).
      - `"fp32_eager"`: Exact FP32 unpack + dequant + RoPE with single final cast to `out_dtype` (zero FP32->BF16->FP32
        round-trip; matches Triton's in-register FP32 precision to <= 1 BF16 ULP!).
      - `"torch_compile"`: `torch.compile` (Inductor) fused BF16 unpack + dequant + RoPE (fair compiler baseline!).
    """
    if mode not in ("bf16_eager", "fp32_eager", "torch_compile"):
        raise ValueError(f"Unsupported eager baseline mode: {mode!r}")

    nb = device.type == "cuda"
    num_layers, num_kv_heads, sink_len, head_dim = sink_k_pre.shape
    total_len = sink_len + sum(int(bp.valid_len) for bp in pages)
    k_rot = torch.empty((num_layers, num_kv_heads, total_len, head_dim), device=device, dtype=out_dtype)
    v_cat = torch.empty((num_layers, num_kv_heads, total_len, head_dim), device=device, dtype=out_dtype)

    if cos_table is not None and sin_table is not None:
        sk_f = sink_k_pre.float()
        c_s = cos_table[:sink_len].view(1, 1, sink_len, head_dim).float()
        s_s = sin_table[:sink_len].view(1, 1, sink_len, head_dim).float()
        k_rot[:, :, :sink_len, :] = ((sk_f * c_s) + (rotate_half(sk_f) * s_s)).to(out_dtype)
    else:
        k_rot[:, :, :sink_len, :] = sink_k_pre.to(out_dtype)
    v_cat[:, :, :sink_len, :] = sink_v.to(out_dtype)

    # 1. Pure batched H2D transfer (no GPU-side .contiguous() inside h2d_ms timer!)
    _sync_cuda(device)
    t_h2d0 = time.perf_counter()
    gpu_pages: list[BitPackedKVPage] = [bp.to_device(device, non_blocking=nb) for bp in pages]
    _sync_cuda(device)
    t_h2d1 = time.perf_counter()

    # 2. Vectorized unpack + dequant + RoPE directly into output slices (zero inner syncs)
    compute_dtype = out_dtype if mode in ("bf16_eager", "torch_compile") else torch.float32
    compiled_fn = _get_compiled_unpack_fn() if mode == "torch_compile" else None

    cursor = sink_len
    for bp_g in gpu_pages:
        vlen = int(bp_g.valid_len)
        if cos_table is not None and sin_table is not None:
            c_sl = cos_table[cursor : cursor + vlen].to(compute_dtype).view(1, 1, vlen, head_dim)
            s_sl = sin_table[cursor : cursor + vlen].to(compute_dtype).view(1, 1, vlen, head_dim)
        else:
            c_sl, s_sl = None, None
        if (
            compiled_fn is not None
            and bp_g.k_bits == 4
            and bp_g.v_bits == 2
            and bp_g.k_scale.ndim == 5
            and bp_g.v_scale.ndim == 5
        ):
            compiled_fn(
                bp_g.k_packed,
                bp_g.k_scale.squeeze(3),
                bp_g.k_min.squeeze(3),
                bp_g.v_packed,
                bp_g.v_scale.squeeze(-1),
                bp_g.v_min.squeeze(-1),
                c_sl,
                s_sl,
                k_rot[:, :, cursor : cursor + vlen, :],
                v_cat[:, :, cursor : cursor + vlen, :],
            )
        else:
            kp_g = bp_g.k_packed.contiguous()
            vp_g = bp_g.v_packed.contiguous()
            ko, vo = _unpack_dequant_rope_page_core(
                kp_g,
                bp_g.k_scale,
                bp_g.k_min,
                vp_g,
                bp_g.v_scale,
                bp_g.v_min,
                c_sl,
                s_sl,
                bp_g.k_numel,
                bp_g.k_codes_shape,
                bp_g.k_orig_shape,
                bp_g.k_bits,
                bp_g.v_numel,
                bp_g.v_codes_shape,
                bp_g.v_orig_shape,
                bp_g.v_bits,
                compute_dtype,
                out_dtype,
            )
            k_rot[:, :, cursor : cursor + vlen, :] = ko
            v_cat[:, :, cursor : cursor + vlen, :] = vo
        cursor += vlen
    _sync_cuda(device)
    t_rot1 = time.perf_counter()

    h2d_ms = (t_h2d1 - t_h2d0) * 1000.0
    kern_ms = (t_rot1 - t_h2d1) * 1000.0
    return k_rot, v_cat, {
        "mode": mode,
        "h2d_ms": round(h2d_ms, 3),
        "unpack_plus_rope_ms": round(kern_ms, 3),
        "total_assemble_ms": round(h2d_ms + kern_ms, 3),
    }


def eager_legacy_assemble_bitpacked_pages(
    sink_k_pre: torch.Tensor,
    sink_v: torch.Tensor,
    pages: list[BitPackedKVPage],
    *,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
    out_dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Backwards-compatible alias for exact FP32 eager baseline (`mode='fp32_eager'`)."""
    return eager_assemble_bitpacked_pages(
        sink_k_pre,
        sink_v,
        pages,
        cos_table=cos_table,
        sin_table=sin_table,
        out_dtype=out_dtype,
        device=device,
        mode="fp32_eager",
    )


_BF16_COPY_STREAMS: dict[int, Any] = {}


def _get_bf16_copy_stream(device: torch.device) -> Any:
    idx = int(device.index) if device.index is not None else 0
    st = _BF16_COPY_STREAMS.get(idx)
    if st is None:
        st = torch.cuda.Stream(device=device)
        _BF16_COPY_STREAMS[idx] = st
    return st


def assemble_bf16_pages(
    sink_k_pre: torch.Tensor,
    sink_v: torch.Tensor,
    pages: list[BF16KVPage],
    *,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
    out_dtype: torch.dtype,
    device: torch.device,
    skip_layer0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Fair async double-buffered Native BF16 Pre-RoPE page assembler (`[L, 2, H_kv, T, D]`) with BF16 RoPE.

    Overlaps page `i+1` pinned H2D on a dedicated transfer stream with page `i` BF16 RoPE on compute stream,
    and optionally skips Layer-0 H2D (`skip_layer0=True`) for CacheBlend which overwrites Layer-0 KV anyway.
    """
    nb = device.type == "cuda"
    num_layers, num_kv_heads, sink_len, head_dim = sink_k_pre.shape
    total_len = sink_len + sum(int(p.valid_len) for p in pages)
    l_start = 1 if (skip_layer0 and num_layers > 1) else 0

    _sync_cuda(device)
    t0 = time.perf_counter()
    out_k = torch.empty((num_layers, num_kv_heads, total_len, head_dim), dtype=out_dtype, device=device)
    out_v = torch.empty((num_layers, num_kv_heads, total_len, head_dim), dtype=out_dtype, device=device)

    if cos_table is not None and sin_table is not None:
        sk_d = sink_k_pre.to(out_dtype)
        c_s = cos_table[:sink_len].to(out_dtype).view(1, 1, sink_len, head_dim)
        s_s = sin_table[:sink_len].to(out_dtype).view(1, 1, sink_len, head_dim)
        out_k[:, :, :sink_len, :] = (sk_d * c_s) + (rotate_half(sk_d) * s_s)
    else:
        out_k[:, :, :sink_len, :] = sink_k_pre.to(out_dtype)
    out_v[:, :, :sink_len, :] = sink_v.to(out_dtype)

    if not pages:
        _sync_cuda(device)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return out_k, out_v, {"h2d_ms": 0.0, "rope_ms": 0.0, "total_assemble_ms": ms}

    def _xfer(pg: BF16KVPage) -> torch.Tensor:
        src = pg.layer_kv[l_start:] if l_start > 0 else pg.layer_kv
        return src if src.device == device else src.to(device, non_blocking=nb)

    if nb:
        copy_stream = _get_bf16_copy_stream(device)
        compute_stream = torch.cuda.current_stream(device)
        init_ev = torch.cuda.Event()
        init_ev.record(compute_stream)
        copy_stream.wait_event(init_ev)
        ready_events: list[torch.cuda.Event] = []
        gpu_bufs: list[torch.Tensor | None] = [None] * len(pages)

        with torch.cuda.stream(copy_stream):
            gpu_bufs[0] = _xfer(pages[0])
            ev0 = torch.cuda.Event()
            ev0.record(copy_stream)
            ready_events.append(ev0)

        cursor = sink_len
        for idx, pg in enumerate(pages):
            if idx + 1 < len(pages):
                with torch.cuda.stream(copy_stream):
                    gpu_bufs[idx + 1] = _xfer(pages[idx + 1])
                    ev_next = torch.cuda.Event()
                    ev_next.record(copy_stream)
                    ready_events.append(ev_next)

            compute_stream.wait_event(ready_events[idx])
            lkv = gpu_bufs[idx]
            assert lkv is not None
            lkv.record_stream(compute_stream)
            vlen = pg.valid_len
            kp = lkv[:, 0].to(out_dtype)
            vp = lkv[:, 1].to(out_dtype)
            if cos_table is not None and sin_table is not None:
                c_sl = cos_table[cursor : cursor + vlen].to(out_dtype).view(1, 1, vlen, head_dim)
                s_sl = sin_table[cursor : cursor + vlen].to(out_dtype).view(1, 1, vlen, head_dim)
                out_k[l_start:, :, cursor : cursor + vlen, :] = (kp * c_sl) + (rotate_half(kp) * s_sl)
            else:
                out_k[l_start:, :, cursor : cursor + vlen, :] = kp
            out_v[l_start:, :, cursor : cursor + vlen, :] = vp
            gpu_bufs[idx] = None
            cursor += vlen
        _sync_cuda(device)
        t1 = time.perf_counter()
        tot_ms = round((t1 - t0) * 1000.0, 3)
        return out_k, out_v, {"h2d_ms": tot_ms, "rope_ms": 0.0, "total_assemble_ms": tot_ms}

    th0 = time.perf_counter()
    gpu_bufs_cpu = [_xfer(p) for p in pages]
    th1 = time.perf_counter()
    cursor = sink_len
    for pg, lkv in zip(pages, gpu_bufs_cpu):
        vlen = pg.valid_len
        kp = lkv[:, 0].to(out_dtype)
        vp = lkv[:, 1].to(out_dtype)
        if cos_table is not None and sin_table is not None:
            c_sl = cos_table[cursor : cursor + vlen].to(out_dtype).view(1, 1, vlen, head_dim)
            s_sl = sin_table[cursor : cursor + vlen].to(out_dtype).view(1, 1, vlen, head_dim)
            out_k[l_start:, :, cursor : cursor + vlen, :] = (kp * c_sl) + (rotate_half(kp) * s_sl)
        else:
            out_k[l_start:, :, cursor : cursor + vlen, :] = kp
        out_v[l_start:, :, cursor : cursor + vlen, :] = vp
        cursor += vlen
    t1 = time.perf_counter()
    return out_k, out_v, {
        "h2d_ms": round((th1 - th0) * 1000.0, 3),
        "rope_ms": round((t1 - th1) * 1000.0, 3),
        "total_assemble_ms": round((t1 - t0) * 1000.0, 3),
    }


def _can_run_triton_meta(k_bits: int, v_bits: int, v_group_size: int, head_dim: int, device: torch.device) -> bool:
    if not (TRITON_AVAILABLE and device.type == "cuda"):
        return False
    if k_bits != 4 or v_bits not in (2, 4):
        return False
    half_dim = head_dim // 2
    is_pow2 = (head_dim > 0 and (head_dim & (head_dim - 1)) == 0) and (half_dim > 0 and (half_dim & (half_dim - 1)) == 0)
    return is_pow2 and (head_dim % v_group_size == 0)


def triton_unpack_dequant_rope_layer(
    lv_gpu: BitPackedKVLayerView,
    out_k_l: torch.Tensor,  # [H_kv, total_len, D]
    out_v_l: torch.Tensor,  # [H_kv, total_len, D]
    *,
    pos_offset: int,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
    block_t: int = 32,
) -> bool:
    """Launch 2D register-tiled Triton K+V unpack/dequant/RoPE for a SINGLE layer `[H_kv, total_len, D]`."""
    num_kv_heads, total_len, head_dim = out_k_l.shape
    if not _can_run_triton_meta(lv_gpu.k_bits, lv_gpu.v_bits, lv_gpu.v_group_size, head_dim, out_k_l.device):
        pytorch_unpack_dequant_rope_layer(
            lv_gpu, out_k_l, out_v_l, pos_offset=pos_offset, cos_table=cos_table, sin_table=sin_table
        )
        return False

    half_dim = head_dim // 2
    vlen = int(lv_gpu.valid_len)
    g_k = int(lv_gpu.k_group_size)
    n_grp_k = max(1, vlen // g_k)
    g_v = int(lv_gpu.v_group_size)
    n_grp_v = head_dim // g_v
    has_rope = (cos_table is not None) and (sin_table is not None)

    cos_c = cos_table.contiguous() if cos_table is not None else out_k_l
    sin_c = sin_table.contiguous() if sin_table is not None else out_k_l
    n_tb = (vlen + block_t - 1) // block_t
    grid = (num_kv_heads, n_tb)

    _triton_unpack_dequant_rope_k_tiled_kernel[grid](
        lv_gpu.k_packed,
        lv_gpu.k_scale,
        lv_gpu.k_min,
        cos_c,
        sin_c,
        out_k_l,
        valid_len=vlen,
        total_len=total_len,
        pos_offset=int(pos_offset),
        g_k=g_k,
        num_kv_heads=num_kv_heads,
        k_layer_byte_stride=0,
        ks_layer_stride=0,
        n_grp_k=n_grp_k,
        head_dim=head_dim,
        half_dim=half_dim,
        block_t=block_t,
        has_rope=has_rope,
        num_warps=4,
    )
    _triton_unpack_dequant_v_tiled_kernel[grid](
        lv_gpu.v_packed,
        lv_gpu.v_scale,
        lv_gpu.v_min,
        out_v_l,
        valid_len=vlen,
        total_len=total_len,
        pos_offset=int(pos_offset),
        num_kv_heads=num_kv_heads,
        v_layer_byte_stride=0,
        vs_layer_stride=0,
        g_v=g_v,
        n_grp_v=n_grp_v,
        head_dim=head_dim,
        block_t=block_t,
        v_bits=int(lv_gpu.v_bits),
        num_warps=4,
    )
    return True


def triton_unpack_dequant_rope_page(
    bp_gpu: BitPackedKVPage,
    out_k: torch.Tensor,
    out_v: torch.Tensor,
    *,
    pos_offset: int,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
    block_t: int = 32,
) -> bool:
    """Launch 2D register-tiled Triton K (unpack+dequant+RoPE) and V (unpack+dequant) across all `L` layers."""
    num_layers, num_kv_heads, total_len, head_dim = out_k.shape
    if not _can_run_triton_meta(bp_gpu.k_bits, bp_gpu.v_bits, bp_gpu.v_group_size, head_dim, out_k.device):
        pytorch_unpack_dequant_rope_page(
            bp_gpu, out_k, out_v, pos_offset=pos_offset, cos_table=cos_table, sin_table=sin_table
        )
        return False

    half_dim = head_dim // 2
    vlen = int(bp_gpu.valid_len)
    g_k = int(bp_gpu.k_group_size)
    n_grp_k = max(1, vlen // g_k)
    g_v = int(bp_gpu.v_group_size)
    n_grp_v = head_dim // g_v
    has_rope = (cos_table is not None) and (sin_table is not None)

    cos_c = cos_table.contiguous() if cos_table is not None else out_k
    sin_c = sin_table.contiguous() if sin_table is not None else out_k

    # Support BOTH layer-major strided blobs (zero copy!) and flat contiguous buffers
    if bp_gpu.k_packed.ndim == 2:
        k_layer_stride = int(bp_gpu.k_packed.stride(0))
    else:
        k_layer_stride = (num_kv_heads * vlen * head_dim) // 2
    if bp_gpu.v_packed.ndim == 2:
        v_layer_stride = int(bp_gpu.v_packed.stride(0))
    else:
        v_layer_stride = (num_kv_heads * vlen * head_dim * int(bp_gpu.v_bits)) // 8
    ks_layer_stride = int(bp_gpu.k_scale.stride(0)) if bp_gpu.k_scale.ndim >= 2 else (num_kv_heads * n_grp_k * head_dim)
    vs_layer_stride = int(bp_gpu.v_scale.stride(0)) if bp_gpu.v_scale.ndim >= 2 else (num_kv_heads * vlen * n_grp_v)

    n_tb = (vlen + block_t - 1) // block_t
    grid = (num_layers * num_kv_heads, n_tb)
    _triton_unpack_dequant_rope_k_tiled_kernel[grid](
        bp_gpu.k_packed,
        bp_gpu.k_scale,
        bp_gpu.k_min,
        cos_c,
        sin_c,
        out_k,
        valid_len=vlen,
        total_len=total_len,
        pos_offset=int(pos_offset),
        g_k=g_k,
        num_kv_heads=num_kv_heads,
        k_layer_byte_stride=k_layer_stride,
        ks_layer_stride=ks_layer_stride,
        n_grp_k=n_grp_k,
        head_dim=head_dim,
        half_dim=half_dim,
        block_t=block_t,
        has_rope=has_rope,
        num_warps=4,
    )
    _triton_unpack_dequant_v_tiled_kernel[grid](
        bp_gpu.v_packed,
        bp_gpu.v_scale,
        bp_gpu.v_min,
        out_v,
        valid_len=vlen,
        total_len=total_len,
        pos_offset=int(pos_offset),
        num_kv_heads=num_kv_heads,
        v_layer_byte_stride=v_layer_stride,
        vs_layer_stride=vs_layer_stride,
        g_v=g_v,
        n_grp_v=n_grp_v,
        head_dim=head_dim,
        block_t=block_t,
        v_bits=int(bp_gpu.v_bits),
        num_warps=4,
    )
    return True


class AsyncLayerPipelinedUnpacker:
    """Double-buffered async CUDA stream H2D + 2D-tiled Triton unpack+RoPE (whole-page AND layer-by-layer)."""

    def __init__(self, device: torch.device, *, enable_async: bool = True) -> None:
        self.device = device
        self.enable_async = bool(enable_async and device.type == "cuda" and torch.cuda.is_available())
        self.copy_stream = torch.cuda.Stream(device=device) if self.enable_async else None

    def unpack_layer_range_into(
        self,
        l_start: int,
        l_end: int,
        sink_k_sub: torch.Tensor,  # [n_sub, H_kv, sink_len, D]
        sink_v_sub: torch.Tensor,  # [n_sub, H_kv, sink_len, D]
        pages: list[BitPackedKVPage],
        out_k_sub: torch.Tensor,   # [n_sub, H_kv, total_len, D]
        out_v_sub: torch.Tensor,   # [n_sub, H_kv, total_len, D]
        *,
        cos_table: torch.Tensor | None,
        sin_table: torch.Tensor | None,
        use_triton: bool = True,
    ) -> bool:
        """Coarse multi-layer H2D + 2D-tiled Triton unpack+RoPE for layers `[l_start, l_end)` on current stream."""
        out_dtype = out_k_sub.dtype
        sink_len = int(sink_k_sub.shape[2])
        head_dim = int(sink_k_sub.shape[3])

        if cos_table is not None and sin_table is not None:
            cs_s = cos_table[:sink_len].float().view(1, 1, sink_len, head_dim)
            sn_s = sin_table[:sink_len].float().view(1, 1, sink_len, head_dim)
            sk_f = sink_k_sub.float()
            out_k_sub[:, :, :sink_len, :] = ((sk_f * cs_s) + (rotate_half(sk_f) * sn_s)).to(out_dtype)
        else:
            out_k_sub[:, :, :sink_len, :] = sink_k_sub.to(out_dtype)
        out_v_sub[:, :, :sink_len, :] = sink_v_sub.to(out_dtype)

        nb = self.device.type == "cuda"
        used_triton = False
        cursor = sink_len
        for p in pages:
            sub_g = p.layer_range_to_device(l_start, l_end, self.device, non_blocking=nb)
            if use_triton:
                ran_t = triton_unpack_dequant_rope_page(
                    sub_g, out_k_sub, out_v_sub, pos_offset=cursor, cos_table=cos_table, sin_table=sin_table
                )
                used_triton = used_triton or ran_t
            else:
                pytorch_unpack_dequant_rope_page(
                    sub_g, out_k_sub, out_v_sub, pos_offset=cursor, cos_table=cos_table, sin_table=sin_table
                )
            cursor += p.valid_len
        return used_triton

    def unpack_bf16_layer_range_into(
        self,
        l_start: int,
        l_end: int,
        sink_k_sub: torch.Tensor,
        sink_v_sub: torch.Tensor,
        pages: list[BF16KVPage],
        out_k_sub: torch.Tensor,
        out_v_sub: torch.Tensor,
        *,
        cos_table: torch.Tensor | None,
        sin_table: torch.Tensor | None,
    ) -> None:
        """Coarse multi-layer H2D + fast BF16 RoPE for native BF16 layers `[l_start, l_end)` on current stream."""
        out_dtype = out_k_sub.dtype
        sink_len = int(sink_k_sub.shape[2])
        head_dim = int(sink_k_sub.shape[3])

        if cos_table is not None and sin_table is not None:
            cs_s = cos_table[:sink_len].to(out_dtype).view(1, 1, sink_len, head_dim)
            sn_s = sin_table[:sink_len].to(out_dtype).view(1, 1, sink_len, head_dim)
            sk_b = sink_k_sub.to(out_dtype)
            out_k_sub[:, :, :sink_len, :] = (sk_b * cs_s) + (rotate_half(sk_b) * sn_s)
        else:
            out_k_sub[:, :, :sink_len, :] = sink_k_sub.to(out_dtype)
        out_v_sub[:, :, :sink_len, :] = sink_v_sub.to(out_dtype)

        nb = self.device.type == "cuda"
        cursor = sink_len
        for p in pages:
            sub_g = p.layer_range_to_device(l_start, l_end, self.device, non_blocking=nb)
            vlen = p.valid_len
            kp = sub_g.layer_kv[:, 0].to(out_dtype)
            vp = sub_g.layer_kv[:, 1].to(out_dtype)
            if cos_table is not None and sin_table is not None:
                c_sl = cos_table[cursor : cursor + vlen].to(out_dtype).view(1, 1, vlen, head_dim)
                s_sl = sin_table[cursor : cursor + vlen].to(out_dtype).view(1, 1, vlen, head_dim)
                out_k_sub[:, :, cursor : cursor + vlen, :] = (kp * c_sl) + (rotate_half(kp) * s_sl)
            else:
                out_k_sub[:, :, cursor : cursor + vlen, :] = kp
            out_v_sub[:, :, cursor : cursor + vlen, :] = vp
            cursor += vlen

    def unpack_single_layer_into(
        self,
        layer_idx: int,
        sink_k_l: torch.Tensor,  # [H_kv, sink_len, D]
        sink_v_l: torch.Tensor,  # [H_kv, sink_len, D]
        pages: list[BitPackedKVPage],
        out_k_l: torch.Tensor,   # [H_kv, total_len, D]
        out_v_l: torch.Tensor,   # [H_kv, total_len, D]
        *,
        cos_table: torch.Tensor | None,
        sin_table: torch.Tensor | None,
        use_triton: bool = True,
    ) -> bool:
        """H2D + Triton unpack+RoPE for ONE layer across `k` pages into `[H_kv, total_len, D]` on current stream."""
        out_dtype = out_k_l.dtype
        sink_len = int(sink_k_l.shape[1])
        head_dim = int(sink_k_l.shape[2])

        if cos_table is not None and sin_table is not None:
            cs_s = cos_table[:sink_len].float().unsqueeze(0)
            sn_s = sin_table[:sink_len].float().unsqueeze(0)
            sk_f = sink_k_l.float()
            out_k_l[:, :sink_len, :] = ((sk_f * cs_s) + (rotate_half(sk_f) * sn_s)).to(out_dtype)
        else:
            out_k_l[:, :sink_len, :] = sink_k_l.to(out_dtype)
        out_v_l[:, :sink_len, :] = sink_v_l.to(out_dtype)

        nb = self.device.type == "cuda"
        used_triton = False
        cursor = sink_len
        for p in pages:
            lv_g = p.layer_to_device(layer_idx, self.device, non_blocking=nb)
            if use_triton:
                ran_t = triton_unpack_dequant_rope_layer(
                    lv_g, out_k_l, out_v_l, pos_offset=cursor, cos_table=cos_table, sin_table=sin_table
                )
                used_triton = used_triton or ran_t
            else:
                pytorch_unpack_dequant_rope_layer(
                    lv_g, out_k_l, out_v_l, pos_offset=cursor, cos_table=cos_table, sin_table=sin_table
                )
            cursor += p.valid_len
        return used_triton

    def unpack_bf16_single_layer_into(
        self,
        layer_idx: int,
        sink_k_l: torch.Tensor,
        sink_v_l: torch.Tensor,
        pages: list[BF16KVPage],
        out_k_l: torch.Tensor,
        out_v_l: torch.Tensor,
        *,
        cos_table: torch.Tensor | None,
        sin_table: torch.Tensor | None,
    ) -> None:
        """H2D + fast BF16 RoPE for ONE layer of native BF16 pages into `[H_kv, total_len, D]` on current stream."""
        out_dtype = out_k_l.dtype
        sink_len = int(sink_k_l.shape[1])

        if cos_table is not None and sin_table is not None:
            cs_s = cos_table[:sink_len].to(out_dtype).unsqueeze(0)
            sn_s = sin_table[:sink_len].to(out_dtype).unsqueeze(0)
            sk_b = sink_k_l.to(out_dtype)
            out_k_l[:, :sink_len, :] = (sk_b * cs_s) + (rotate_half(sk_b) * sn_s)
        else:
            out_k_l[:, :sink_len, :] = sink_k_l.to(out_dtype)
        out_v_l[:, :sink_len, :] = sink_v_l.to(out_dtype)

        nb = self.device.type == "cuda"
        cursor = sink_len
        for p in pages:
            kp, vp = p.layer_to_device(layer_idx, self.device, non_blocking=nb)
            vlen = p.valid_len
            kp_d = kp.to(out_dtype)
            vp_d = vp.to(out_dtype)
            if cos_table is not None and sin_table is not None:
                c_sl = cos_table[cursor : cursor + vlen].to(out_dtype).unsqueeze(0)
                s_sl = sin_table[cursor : cursor + vlen].to(out_dtype).unsqueeze(0)
                out_k_l[:, cursor : cursor + vlen, :] = (kp_d * c_sl) + (rotate_half(kp_d) * s_sl)
            else:
                out_k_l[:, cursor : cursor + vlen, :] = kp_d
            out_v_l[:, cursor : cursor + vlen, :] = vp_d
            cursor += vlen

    def assemble(
        self,
        sink_k_pre: torch.Tensor,
        sink_v: torch.Tensor,
        pages: list[BitPackedKVPage],
        *,
        cos_table: torch.Tensor | None,
        sin_table: torch.Tensor | None,
        out_dtype: torch.dtype,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        num_layers, num_kv_heads, sink_len, head_dim = sink_k_pre.shape
        total_len = sink_len + sum(p.valid_len for p in pages)

        _sync_cuda(self.device)
        t0 = time.perf_counter()

        out_k = torch.empty((num_layers, num_kv_heads, total_len, head_dim), dtype=out_dtype, device=self.device)
        out_v = torch.empty((num_layers, num_kv_heads, total_len, head_dim), dtype=out_dtype, device=self.device)

        if cos_table is not None and sin_table is not None:
            cs_s = cos_table[:sink_len].float().view(1, 1, sink_len, head_dim)
            sn_s = sin_table[:sink_len].float().view(1, 1, sink_len, head_dim)
            sk_f = sink_k_pre.float()
            out_k[:, :, :sink_len, :] = ((sk_f * cs_s) + (rotate_half(sk_f) * sn_s)).to(out_dtype)
        else:
            out_k[:, :, :sink_len, :] = sink_k_pre.to(out_dtype)
        out_v[:, :, :sink_len, :] = sink_v.to(out_dtype)

        used_triton_any = False
        h2d_ms = 0.0
        kernel_ms = 0.0

        if not pages:
            _sync_cuda(self.device)
            tot_ms = (time.perf_counter() - t0) * 1000.0
            return out_k, out_v, {
                "h2d_ms": 0.0,
                "unpack_rope_ms": round(tot_ms, 3),
                "total_assemble_ms": round(tot_ms, 3),
                "used_triton": False,
                "overlapped_h2d": False,
            }

        if self.enable_async and self.copy_stream is not None:
            default_stream = torch.cuda.current_stream(self.device)
            init_ev = torch.cuda.Event()
            init_ev.record(default_stream)
            self.copy_stream.wait_event(init_ev)

            staged: list[tuple[BitPackedKVPage, Any] | None] = [None] * len(pages)
            with torch.cuda.stream(self.copy_stream):
                bp0 = pages[0].to_device(self.device, non_blocking=True)
                ev0 = torch.cuda.Event()
                ev0.record(self.copy_stream)
                staged[0] = (bp0, ev0)

            cursor = sink_len
            for idx in range(len(pages)):
                if idx + 1 < len(pages):
                    with torch.cuda.stream(self.copy_stream):
                        bp_next = pages[idx + 1].to_device(self.device, non_blocking=True)
                        ev_next = torch.cuda.Event()
                        ev_next.record(self.copy_stream)
                        staged[idx + 1] = (bp_next, ev_next)

                entry = staged[idx]
                assert entry is not None
                bp_cur, ev_cur = entry
                default_stream.wait_event(ev_cur)
                if bp_cur.layer_blobs is not None:
                    bp_cur.layer_blobs.record_stream(default_stream)
                elif bp_cur.packed_blob is not None:
                    bp_cur.packed_blob.record_stream(default_stream)
                else:
                    for _t in (bp_cur.k_packed, bp_cur.k_scale, bp_cur.k_min, bp_cur.v_packed, bp_cur.v_scale, bp_cur.v_min):
                        if _t.is_cuda:
                            _t.record_stream(default_stream)
                if use_triton:
                    ran_t = triton_unpack_dequant_rope_page(
                        bp_cur, out_k, out_v, pos_offset=cursor, cos_table=cos_table, sin_table=sin_table
                    )
                    used_triton_any = used_triton_any or ran_t
                else:
                    pytorch_unpack_dequant_rope_page(
                        bp_cur, out_k, out_v, pos_offset=cursor, cos_table=cos_table, sin_table=sin_table
                    )
                staged[idx] = None
                cursor += bp_cur.valid_len

            _sync_cuda(self.device)
            tot_ms = (time.perf_counter() - t0) * 1000.0
            return out_k, out_v, {
                "h2d_ms": 0.0,
                "unpack_rope_ms": round(tot_ms, 3),
                "total_assemble_ms": round(tot_ms, 3),
                "used_triton": used_triton_any,
                "overlapped_h2d": True,
            }

        cursor = sink_len
        for p in pages:
            _sync_cuda(self.device)
            tc0 = time.perf_counter()
            bp_g = p.to_device(self.device, non_blocking=(self.device.type == "cuda"))
            _sync_cuda(self.device)
            tc1 = time.perf_counter()
            if use_triton:
                ran_t = triton_unpack_dequant_rope_page(
                    bp_g, out_k, out_v, pos_offset=cursor, cos_table=cos_table, sin_table=sin_table
                )
                used_triton_any = used_triton_any or ran_t
            else:
                pytorch_unpack_dequant_rope_page(
                    bp_g, out_k, out_v, pos_offset=cursor, cos_table=cos_table, sin_table=sin_table
                )
            _sync_cuda(self.device)
            tc2 = time.perf_counter()
            h2d_ms += (tc1 - tc0) * 1000.0
            kernel_ms += (tc2 - tc1) * 1000.0
            cursor += p.valid_len

        tot_ms = (time.perf_counter() - t0) * 1000.0
        return out_k, out_v, {
            "h2d_ms": round(h2d_ms, 3),
            "unpack_rope_ms": round(kernel_ms, 3),
            "total_assemble_ms": round(tot_ms, 3),
            "used_triton": used_triton_any,
            "overlapped_h2d": False,
        }


def fused_assemble_bitpacked_pages(
    sink_k_pre: torch.Tensor,
    sink_v: torch.Tensor,
    pages: list[BitPackedKVPage],
    *,
    cos_table: torch.Tensor | None,
    sin_table: torch.Tensor | None,
    out_dtype: torch.dtype,
    device: torch.device,
    use_triton: bool = True,
    enable_async: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    unpacker = AsyncLayerPipelinedUnpacker(device=device, enable_async=enable_async)
    return unpacker.assemble(
        sink_k_pre,
        sink_v,
        pages,
        cos_table=cos_table,
        sin_table=sin_table,
        out_dtype=out_dtype,
        use_triton=use_triton,
    )
