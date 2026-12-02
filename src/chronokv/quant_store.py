"""Pre-RoPE KIVI uint4/uint2 layer-major single-blob page storage, native BF16 control pages, and QK-Norm diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mock_models import encode_text, resolve_decoder_layers


@dataclass(frozen=True)
class PromptFraming:
    prompt_family: str
    sink_text: str
    close_system_prefix: str


def build_prompt_framing(prompt_family: str = "qwen3-chatml") -> PromptFraming:
    """Architecture-agnostic framing so [SINK | Pages | close_system_prefix + user_prompt] has 100% single-BOS symmetry."""
    fam = str(prompt_family).lower()
    if "llama" in fam:
        return PromptFraming(
            prompt_family=prompt_family,
            sink_text="<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nMemory:\n",
            close_system_prefix="<|eot_id|>",
        )
    return PromptFraming(
        prompt_family=prompt_family,
        sink_text="<|im_start|>system\nMemory:\n",
        close_system_prefix="<|im_end|>\n",
    )


def get_forbidden_page_token_ids(tokenizer: Any) -> set[int]:
    """Return special EOS/PAD token IDs that must NEVER appear inside cached KV pages."""
    forb: set[int] = set()
    for attr in ("pad_token_id", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            if isinstance(val, (list, tuple, set)):
                forb.update(int(x) for x in val if x is not None)
            else:
                forb.add(int(val))
    return forb


def get_benign_space_token_id(tokenizer: Any) -> int:
    forb = get_forbidden_page_token_ids(tokenizer)
    for cand in (" ", "\n", " ."):
        ids = encode_text(cand, tokenizer)
        for tid in ids:
            if int(tid) not in forb:
                return int(tid)
    return 10


def sanitize_page_tokens(
    raw_ids: list[int],
    tokenizer: Any,
    *,
    max_len: int = 256,
    ensure_sep: bool = True,
) -> list[int]:
    """Strip ALL pad/eos tokens, append clean '\\n\\n' page separator, guarantee 1 <= len <= max_len."""
    forb = get_forbidden_page_token_ids(tokenizer)
    clean = [int(t) for t in raw_ids if int(t) not in forb and int(t) >= 0]

    sep_ids = [int(t) for t in encode_text("\n\n", tokenizer) if int(t) not in forb]
    if not sep_ids:
        sep_ids = [get_benign_space_token_id(tokenizer)]

    if not clean:
        clean = list(sep_ids)
    elif ensure_sep:
        tail_txt = tokenizer.decode(clean[-min(3, len(clean)) :], skip_special_tokens=True)
        if not tail_txt.endswith("\n\n"):
            if len(clean) + len(sep_ids) > max_len:
                clean = clean[: max(1, max_len - len(sep_ids))]
            clean = clean + sep_ids

    clean = clean[:max_len]
    for tid in forb:
        assert tid not in clean, f"Forbidden token {tid} leaked into sanitized KV page!"
    return clean


@dataclass
class KIVIQuantTensor:
    """Asymmetric KIVI quantized tensor (uint8 codes + FP16 scale/min)."""

    codes: torch.Tensor
    scale: torch.Tensor
    x_min: torch.Tensor
    orig_shape: tuple[int, ...]
    axis: str  # "channel" (dim=-2) or "token" (dim=-1)
    bits: int
    group_size: int


def kivi_quantize_k_per_channel(x: torch.Tensor, *, bits: int = 4, group_size: int = 256) -> KIVIQuantTensor:
    """Vectorized KIVI per-channel quantization of K_pre_rope [L, H_kv, T, D] along token axis T."""
    t_len = int(x.shape[-2])
    if bits >= 16:
        return KIVIQuantTensor(
            codes=x,
            scale=torch.empty(0, device=x.device),
            x_min=torch.empty(0, device=x.device),
            orig_shape=tuple(x.shape),
            axis="channel",
            bits=16,
            group_size=t_len,
        )
    xf = x.float()
    g = min(int(group_size), t_len)
    if t_len % g != 0:
        g = t_len
    xg = xf.view(*xf.shape[:-2], t_len // g, g, xf.shape[-1])
    qmax = float((1 << int(bits)) - 1)
    x_min = xg.amin(dim=-2, keepdim=True)
    x_max = xg.amax(dim=-2, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-8) / qmax
    codes = torch.round((xg - x_min) / scale).clamp(0.0, qmax).to(torch.uint8)
    return KIVIQuantTensor(
        codes=codes,
        scale=scale.to(torch.float16),
        x_min=x_min.to(torch.float16),
        orig_shape=tuple(x.shape),
        axis="channel",
        bits=int(bits),
        group_size=int(g),
    )


def kivi_quantize_v_per_token(x: torch.Tensor, *, bits: int = 2, group_size: int = 32) -> KIVIQuantTensor:
    """Vectorized KIVI per-token quantization of V [L, H_kv, T, D] along head_dim D."""
    d = int(x.shape[-1])
    if bits >= 16:
        return KIVIQuantTensor(
            codes=x,
            scale=torch.empty(0, device=x.device),
            x_min=torch.empty(0, device=x.device),
            orig_shape=tuple(x.shape),
            axis="token",
            bits=16,
            group_size=d,
        )
    xf = x.float()
    g = min(int(group_size), d)
    if d % g != 0:
        g = d
    xg = xf.view(*xf.shape[:-1], d // g, g)
    qmax = float((1 << int(bits)) - 1)
    x_min = xg.amin(dim=-1, keepdim=True)
    x_max = xg.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-8) / qmax
    codes = torch.round((xg - x_min) / scale).clamp(0.0, qmax).to(torch.uint8)
    return KIVIQuantTensor(
        codes=codes,
        scale=scale.to(torch.float16),
        x_min=x_min.to(torch.float16),
        orig_shape=tuple(x.shape),
        axis="token",
        bits=int(bits),
        group_size=int(g),
    )


def kivi_dequantize(qt: KIVIQuantTensor, *, out_dtype: torch.dtype) -> torch.Tensor:
    """Reference vectorized dequantization across all L layers."""
    if qt.bits >= 16:
        return qt.codes.to(out_dtype)
    deq = qt.codes.to(torch.float32) * qt.scale.to(torch.float32) + qt.x_min.to(torch.float32)
    return deq.view(qt.orig_shape).to(out_dtype)


def pack_uint4(codes: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack 4-bit uint8 codes (0..15) 2-per-byte into uint8 without loops."""
    flat = (codes.to(torch.uint8) & 0x0F).reshape(-1)
    orig_numel = int(flat.numel())
    if orig_numel % 2 != 0:
        flat = F.pad(flat, (0, 1))
    pairs = flat.view(-1, 2)
    packed = (pairs[:, 0] | (pairs[:, 1] << 4)).contiguous()
    return packed, orig_numel


def unpack_uint4(packed: torch.Tensor, orig_numel: int, orig_shape: tuple[int, ...]) -> torch.Tensor:
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    return torch.stack((lo, hi), dim=-1).reshape(-1)[:orig_numel].view(orig_shape)


def pack_uint2(codes: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack 2-bit uint8 codes (0..3) 4-per-byte into uint8 without loops."""
    flat = (codes.to(torch.uint8) & 0x03).reshape(-1)
    orig_numel = int(flat.numel())
    rem = orig_numel % 4
    if rem != 0:
        flat = F.pad(flat, (0, 4 - rem))
    quads = flat.view(-1, 4)
    packed = (quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)).contiguous()
    return packed, orig_numel


def unpack_uint2(packed: torch.Tensor, orig_numel: int, orig_shape: tuple[int, ...]) -> torch.Tensor:
    c0 = packed & 0x03
    c1 = (packed >> 2) & 0x03
    c2 = (packed >> 4) & 0x03
    c3 = (packed >> 6) & 0x03
    return torch.stack((c0, c1, c2, c3), dim=-1).reshape(-1)[:orig_numel].view(orig_shape)


def pack_quant_codes(codes: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    if bits == 4:
        return pack_uint4(codes)
    if bits == 2:
        return pack_uint2(codes)
    return codes.contiguous(), int(codes.numel())


def unpack_quant_codes(packed: torch.Tensor, orig_numel: int, codes_shape: tuple[int, ...], bits: int) -> torch.Tensor:
    if bits == 4:
        return unpack_uint4(packed, orig_numel, codes_shape)
    if bits == 2:
        return unpack_uint2(packed, orig_numel, codes_shape)
    return packed.view(codes_shape)


def _to_cpu_pinned(t: torch.Tensor, pin_memory: bool) -> torch.Tensor:
    c = t.detach().cpu().contiguous()
    if pin_memory and torch.cuda.is_available():
        c = c.pin_memory()
    return c


@dataclass
class BitPackedKVLayerView:
    """Zero-copy single-layer view `[H_kv, T, D]` carved from a layer-major `BitPackedKVPage` blob."""

    layer_idx: int
    k_packed: torch.Tensor
    k_scale: torch.Tensor
    k_min: torch.Tensor
    k_numel: int
    k_codes_shape: tuple[int, ...]
    k_orig_shape: tuple[int, ...]
    k_bits: int
    k_group_size: int
    v_packed: torch.Tensor
    v_scale: torch.Tensor
    v_min: torch.Tensor
    v_numel: int
    v_codes_shape: tuple[int, ...]
    v_orig_shape: tuple[int, ...]
    v_bits: int
    v_group_size: int
    valid_len: int


@dataclass
class BitPackedKVPage:
    """Bit-packed Pre-RoPE KIVI page supporting BOTH whole-page 1-DMA AND layer-by-layer 1-DMA H2D transfer.

    When `layer_blobs` (`[L, layer_stride_bytes]`, 2-byte aligned per layer) is populated:
      - Whole-page H2D transfers the single contiguous `[L, layer_stride_bytes]` buffer in ONE `cudaMemcpyAsync`.
      - Per-layer H2D (`layer_to_device(l_idx)`) transfers ONLY `layer_blobs[l_idx]` (`1/L` of page bytes) in
        ONE `cudaMemcpyAsync` for cross-stage layer-by-layer H2D + Triton overlap with LLM compute!
    """

    k_packed: torch.Tensor
    k_scale: torch.Tensor
    k_min: torch.Tensor
    k_numel: int
    k_codes_shape: tuple[int, ...]
    k_orig_shape: tuple[int, ...]
    k_bits: int
    k_group_size: int
    v_packed: torch.Tensor
    v_scale: torch.Tensor
    v_min: torch.Tensor
    v_numel: int
    v_codes_shape: tuple[int, ...]
    v_orig_shape: tuple[int, ...]
    v_bits: int
    v_group_size: int
    token_ids: list[int]
    valid_len: int
    nbytes_kv_packed: int
    # Tensor-major whole-page blob (optional) and/or layer-major `[L, layer_stride]` blob (default for sub-byte)
    packed_blob: torch.Tensor | None = None
    blob_offsets: tuple[int, int, int, int, int, int] | None = None
    layer_blobs: torch.Tensor | None = None
    layer_offsets: tuple[int, int, int, int, int, int] | None = None

    @property
    def num_layers(self) -> int:
        return int(self.k_orig_shape[0])

    def layer_range_to_device(
        self, l_start: int, l_end: int, device: torch.device, *, non_blocking: bool = False
    ) -> "BitPackedKVPage":
        """Transfer contiguous layer slice `[l_start, l_end)` in ONE DMA per page for coarse layer pipelining."""
        l0, l1 = int(l_start), int(l_end)
        n_sub = l1 - l0
        n_tot = self.num_layers
        k_orig_sub = (n_sub,) + tuple(self.k_orig_shape[1:])
        v_orig_sub = (n_sub,) + tuple(self.v_orig_shape[1:])
        k_codes_sub = (n_sub,) + tuple(self.k_codes_shape[1:])
        v_codes_sub = (n_sub,) + tuple(self.v_codes_shape[1:])
        k_numel_sub = (self.k_numel // n_tot) * n_sub
        v_numel_sub = (self.v_numel // n_tot) * n_sub
        ks_shape = (n_sub,) + tuple(self.k_scale.shape[1:]) if self.k_scale.ndim > 1 else ()
        vs_shape = (n_sub,) + tuple(self.v_scale.shape[1:]) if self.v_scale.ndim > 1 else ()

        if self.layer_blobs is not None and self.layer_offsets is not None:
            src_sub = self.layer_blobs[l0:l1]
            g_lb = src_sub if src_sub.device == device else src_sub.to(device, non_blocking=non_blocking)
            o1, o2, o3, o4, o5, o6 = self.layer_offsets
            ks = g_lb[:, 0:o1].view(torch.float16).unflatten(1, ks_shape[1:])
            km = g_lb[:, o1:o2].view(torch.float16).unflatten(1, ks_shape[1:])
            vs = g_lb[:, o2:o3].view(torch.float16).unflatten(1, vs_shape[1:])
            vm = g_lb[:, o3:o4].view(torch.float16).unflatten(1, vs_shape[1:])
            kp = g_lb[:, o4:o5]
            vp = g_lb[:, o5:o6]
            return BitPackedKVPage(
                k_packed=kp,
                k_scale=ks,
                k_min=km,
                k_numel=k_numel_sub,
                k_codes_shape=k_codes_sub,
                k_orig_shape=k_orig_sub,
                k_bits=self.k_bits,
                k_group_size=self.k_group_size,
                v_packed=vp,
                v_scale=vs,
                v_min=vm,
                v_numel=v_numel_sub,
                v_codes_shape=v_codes_sub,
                v_orig_shape=v_orig_sub,
                v_bits=self.v_bits,
                v_group_size=self.v_group_size,
                token_ids=self.token_ids,
                valid_len=self.valid_len,
                nbytes_kv_packed=int(g_lb.nbytes),
                layer_blobs=g_lb,
                layer_offsets=self.layer_offsets,
            )

        # Fallback for 16-bit or flat pages
        if self.k_bits >= 16:
            kp_sub = self.k_packed[l0:l1].to(device, non_blocking=non_blocking)
            ks_sub = torch.empty(0, device=device)
            km_sub = torch.empty(0, device=device)
        else:
            bpl_k = self.k_packed.numel() // n_tot
            kp_sub = self.k_packed[l0 * bpl_k : l1 * bpl_k].to(device, non_blocking=non_blocking)
            ks_sub = self.k_scale[l0:l1].to(device, non_blocking=non_blocking)
            km_sub = self.k_min[l0:l1].to(device, non_blocking=non_blocking)
        if self.v_bits >= 16:
            vp_sub = self.v_packed[l0:l1].to(device, non_blocking=non_blocking)
            vs_sub = torch.empty(0, device=device)
            vm_sub = torch.empty(0, device=device)
        else:
            bpl_v = self.v_packed.numel() // n_tot
            vp_sub = self.v_packed[l0 * bpl_v : l1 * bpl_v].to(device, non_blocking=non_blocking)
            vs_sub = self.v_scale[l0:l1].to(device, non_blocking=non_blocking)
            vm_sub = self.v_min[l0:l1].to(device, non_blocking=non_blocking)
        return BitPackedKVPage(
            k_packed=kp_sub,
            k_scale=ks_sub,
            k_min=km_sub,
            k_numel=k_numel_sub,
            k_codes_shape=k_codes_sub,
            k_orig_shape=k_orig_sub,
            k_bits=self.k_bits,
            k_group_size=self.k_group_size,
            v_packed=vp_sub,
            v_scale=vs_sub,
            v_min=vm_sub,
            v_numel=v_numel_sub,
            v_codes_shape=v_codes_sub,
            v_orig_shape=v_orig_sub,
            v_bits=self.v_bits,
            v_group_size=self.v_group_size,
            token_ids=self.token_ids,
            valid_len=self.valid_len,
            nbytes_kv_packed=int(kp_sub.nbytes + vp_sub.nbytes),
        )

    def layer_to_device(
        self, layer_idx: int, device: torch.device, *, non_blocking: bool = False
    ) -> BitPackedKVLayerView:
        """Transfer ONLY `layer_idx` (`1/L` of page bytes) in a single contiguous DMA and return zero-copy views."""
        l_idx = int(layer_idx)
        k_orig_l = tuple(self.k_orig_shape[1:])
        v_orig_l = tuple(self.v_orig_shape[1:])
        k_codes_l = tuple(self.k_codes_shape[1:])
        v_codes_l = tuple(self.v_codes_shape[1:])
        k_numel_l = self.k_numel // self.num_layers
        v_numel_l = self.v_numel // self.num_layers
        k_scale_l_shape = tuple(self.k_scale.shape[1:]) if self.k_scale.ndim > 1 else ()
        v_scale_l_shape = tuple(self.v_scale.shape[1:]) if self.v_scale.ndim > 1 else ()

        if self.layer_blobs is not None and self.layer_offsets is not None:
            src_l = self.layer_blobs[l_idx]
            g_l = src_l if src_l.device == device else src_l.to(device, non_blocking=non_blocking)
            o1, o2, o3, o4, o5, o6 = self.layer_offsets
            ks = g_l[0:o1].view(torch.float16).view(k_scale_l_shape)
            km = g_l[o1:o2].view(torch.float16).view(k_scale_l_shape)
            vs = g_l[o2:o3].view(torch.float16).view(v_scale_l_shape)
            vm = g_l[o3:o4].view(torch.float16).view(v_scale_l_shape)
            kp = g_l[o4:o5]
            vp = g_l[o5:o6]
            return BitPackedKVLayerView(
                layer_idx=l_idx,
                k_packed=kp,
                k_scale=ks,
                k_min=km,
                k_numel=k_numel_l,
                k_codes_shape=k_codes_l,
                k_orig_shape=k_orig_l,
                k_bits=self.k_bits,
                k_group_size=self.k_group_size,
                v_packed=vp,
                v_scale=vs,
                v_min=vm,
                v_numel=v_numel_l,
                v_codes_shape=v_codes_l,
                v_orig_shape=v_orig_l,
                v_bits=self.v_bits,
                v_group_size=self.v_group_size,
                valid_len=self.valid_len,
            )

        # Fallback for 16-bit or non-layer-major pages
        if self.k_bits >= 16:
            kp_src = self.k_packed[l_idx]
            ks = torch.empty(0, device=device)
            km = torch.empty(0, device=device)
        else:
            k_bpl = self.k_packed.numel() // self.num_layers
            kp_src = self.k_packed[l_idx * k_bpl : (l_idx + 1) * k_bpl]
            ks = self.k_scale[l_idx].to(device, non_blocking=non_blocking)
            km = self.k_min[l_idx].to(device, non_blocking=non_blocking)
        if self.v_bits >= 16:
            vp_src = self.v_packed[l_idx]
            vs = torch.empty(0, device=device)
            vm = torch.empty(0, device=device)
        else:
            v_bpl = self.v_packed.numel() // self.num_layers
            vp_src = self.v_packed[l_idx * v_bpl : (l_idx + 1) * v_bpl]
            vs = self.v_scale[l_idx].to(device, non_blocking=non_blocking)
            vm = self.v_min[l_idx].to(device, non_blocking=non_blocking)

        return BitPackedKVLayerView(
            layer_idx=l_idx,
            k_packed=kp_src.to(device, non_blocking=non_blocking),
            k_scale=ks,
            k_min=km,
            k_numel=k_numel_l,
            k_codes_shape=k_codes_l,
            k_orig_shape=k_orig_l,
            k_bits=self.k_bits,
            k_group_size=self.k_group_size,
            v_packed=vp_src.to(device, non_blocking=non_blocking),
            v_scale=vs,
            v_min=vm,
            v_numel=v_numel_l,
            v_codes_shape=v_codes_l,
            v_orig_shape=v_orig_l,
            v_bits=self.v_bits,
            v_group_size=self.v_group_size,
            valid_len=self.valid_len,
        )

    def to_device(self, device: torch.device, *, non_blocking: bool = False) -> "BitPackedKVPage":
        if self.layer_blobs is not None and self.layer_blobs.device == device:
            return self
        if self.layer_blobs is None and self.k_packed.device == device:
            return self

        # Fast path 1: Layer-major single contiguous DMA (`[L, layer_stride]`)
        if self.layer_blobs is not None and self.layer_offsets is not None:
            g_lb = self.layer_blobs.to(device, non_blocking=non_blocking)
            o1, o2, o3, o4, o5, o6 = self.layer_offsets
            ks = g_lb[:, 0:o1].view(torch.float16).unflatten(1, self.k_scale.shape[1:])
            km = g_lb[:, o1:o2].view(torch.float16).unflatten(1, self.k_min.shape[1:])
            vs = g_lb[:, o2:o3].view(torch.float16).unflatten(1, self.v_scale.shape[1:])
            vm = g_lb[:, o3:o4].view(torch.float16).unflatten(1, self.v_min.shape[1:])
            kp = g_lb[:, o4:o5]
            vp = g_lb[:, o5:o6]
            return BitPackedKVPage(
                k_packed=kp,
                k_scale=ks,
                k_min=km,
                k_numel=self.k_numel,
                k_codes_shape=self.k_codes_shape,
                k_orig_shape=self.k_orig_shape,
                k_bits=self.k_bits,
                k_group_size=self.k_group_size,
                v_packed=vp,
                v_scale=vs,
                v_min=vm,
                v_numel=self.v_numel,
                v_codes_shape=self.v_codes_shape,
                v_orig_shape=self.v_orig_shape,
                v_bits=self.v_bits,
                v_group_size=self.v_group_size,
                token_ids=self.token_ids,
                valid_len=self.valid_len,
                nbytes_kv_packed=self.nbytes_kv_packed,
                layer_blobs=g_lb,
                layer_offsets=self.layer_offsets,
            )

        # Fast path 2: Tensor-major single contiguous DMA
        if self.packed_blob is not None and self.blob_offsets is not None:
            g_blob = self.packed_blob.to(device, non_blocking=non_blocking)
            o1, o2, o3, o4, o5, o6 = self.blob_offsets
            ks = g_blob[0:o1].view(torch.float16).view(self.k_scale.shape)
            km = g_blob[o1:o2].view(torch.float16).view(self.k_min.shape)
            vs = g_blob[o2:o3].view(torch.float16).view(self.v_scale.shape)
            vm = g_blob[o3:o4].view(torch.float16).view(self.v_min.shape)
            kp = g_blob[o4:o5]
            vp = g_blob[o5:o6]
            return BitPackedKVPage(
                k_packed=kp,
                k_scale=ks,
                k_min=km,
                k_numel=self.k_numel,
                k_codes_shape=self.k_codes_shape,
                k_orig_shape=self.k_orig_shape,
                k_bits=self.k_bits,
                k_group_size=self.k_group_size,
                v_packed=vp,
                v_scale=vs,
                v_min=vm,
                v_numel=self.v_numel,
                v_codes_shape=self.v_codes_shape,
                v_orig_shape=self.v_orig_shape,
                v_bits=self.v_bits,
                v_group_size=self.v_group_size,
                token_ids=self.token_ids,
                valid_len=self.valid_len,
                nbytes_kv_packed=self.nbytes_kv_packed,
                packed_blob=g_blob,
                blob_offsets=self.blob_offsets,
            )

        return BitPackedKVPage(
            k_packed=self.k_packed.to(device, non_blocking=non_blocking),
            k_scale=self.k_scale.to(device, non_blocking=non_blocking),
            k_min=self.k_min.to(device, non_blocking=non_blocking),
            k_numel=self.k_numel,
            k_codes_shape=self.k_codes_shape,
            k_orig_shape=self.k_orig_shape,
            k_bits=self.k_bits,
            k_group_size=self.k_group_size,
            v_packed=self.v_packed.to(device, non_blocking=non_blocking),
            v_scale=self.v_scale.to(device, non_blocking=non_blocking),
            v_min=self.v_min.to(device, non_blocking=non_blocking),
            v_numel=self.v_numel,
            v_codes_shape=self.v_codes_shape,
            v_orig_shape=self.v_orig_shape,
            v_bits=self.v_bits,
            v_group_size=self.v_group_size,
            token_ids=list(self.token_ids),
            valid_len=self.valid_len,
            nbytes_kv_packed=self.nbytes_kv_packed,
        )

    def clone_distinct_host_buffer(self, *, pin_memory: bool = True) -> "BitPackedKVPage":
        """Clone into an independent host memory allocation for cold-cache scattered-address PCIe benchmarks."""
        if self.layer_blobs is not None and self.layer_offsets is not None:
            new_lb = _to_cpu_pinned(self.layer_blobs.clone(), pin_memory)
            o1, o2, o3, o4, o5, o6 = self.layer_offsets
            ks = new_lb[:, 0:o1].view(torch.float16).unflatten(1, self.k_scale.shape[1:])
            km = new_lb[:, o1:o2].view(torch.float16).unflatten(1, self.k_min.shape[1:])
            vs = new_lb[:, o2:o3].view(torch.float16).unflatten(1, self.v_scale.shape[1:])
            vm = new_lb[:, o3:o4].view(torch.float16).unflatten(1, self.v_min.shape[1:])
            kp = new_lb[:, o4:o5]
            vp = new_lb[:, o5:o6]
            return BitPackedKVPage(
                k_packed=kp,
                k_scale=ks,
                k_min=km,
                k_numel=self.k_numel,
                k_codes_shape=self.k_codes_shape,
                k_orig_shape=self.k_orig_shape,
                k_bits=self.k_bits,
                k_group_size=self.k_group_size,
                v_packed=vp,
                v_scale=vs,
                v_min=vm,
                v_numel=self.v_numel,
                v_codes_shape=self.v_codes_shape,
                v_orig_shape=self.v_orig_shape,
                v_bits=self.v_bits,
                v_group_size=self.v_group_size,
                token_ids=list(self.token_ids),
                valid_len=self.valid_len,
                nbytes_kv_packed=self.nbytes_kv_packed,
                layer_blobs=new_lb,
                layer_offsets=self.layer_offsets,
            )
        if self.packed_blob is not None and self.blob_offsets is not None:
            new_blob = _to_cpu_pinned(self.packed_blob.clone(), pin_memory)
            o1, o2, o3, o4, o5, o6 = self.blob_offsets
            ks = new_blob[0:o1].view(torch.float16).view(self.k_scale.shape)
            km = new_blob[o1:o2].view(torch.float16).view(self.k_min.shape)
            vs = new_blob[o2:o3].view(torch.float16).view(self.v_scale.shape)
            vm = new_blob[o3:o4].view(torch.float16).view(self.v_min.shape)
            kp = new_blob[o4:o5]
            vp = new_blob[o5:o6]
            return BitPackedKVPage(
                k_packed=kp,
                k_scale=ks,
                k_min=km,
                k_numel=self.k_numel,
                k_codes_shape=self.k_codes_shape,
                k_orig_shape=self.k_orig_shape,
                k_bits=self.k_bits,
                k_group_size=self.k_group_size,
                v_packed=vp,
                v_scale=vs,
                v_min=vm,
                v_numel=self.v_numel,
                v_codes_shape=self.v_codes_shape,
                v_orig_shape=self.v_orig_shape,
                v_bits=self.v_bits,
                v_group_size=self.v_group_size,
                token_ids=list(self.token_ids),
                valid_len=self.valid_len,
                nbytes_kv_packed=self.nbytes_kv_packed,
                packed_blob=new_blob,
                blob_offsets=self.blob_offsets,
            )
        return BitPackedKVPage(
            k_packed=_to_cpu_pinned(self.k_packed.clone(), pin_memory),
            k_scale=_to_cpu_pinned(self.k_scale.clone(), pin_memory),
            k_min=_to_cpu_pinned(self.k_min.clone(), pin_memory),
            k_numel=self.k_numel,
            k_codes_shape=self.k_codes_shape,
            k_orig_shape=self.k_orig_shape,
            k_bits=self.k_bits,
            k_group_size=self.k_group_size,
            v_packed=_to_cpu_pinned(self.v_packed.clone(), pin_memory),
            v_scale=_to_cpu_pinned(self.v_scale.clone(), pin_memory),
            v_min=_to_cpu_pinned(self.v_min.clone(), pin_memory),
            v_numel=self.v_numel,
            v_codes_shape=self.v_codes_shape,
            v_orig_shape=self.v_orig_shape,
            v_bits=self.v_bits,
            v_group_size=self.v_group_size,
            token_ids=list(self.token_ids),
            valid_len=self.valid_len,
            nbytes_kv_packed=self.nbytes_kv_packed,
        )


@dataclass
class BF16KVPage:
    """Native unquantized BF16 Pre-RoPE page (`[L, 2, H_kv, T, D]`) for fair CacheBlend/EPIC BF16 control & roofline."""

    layer_kv: torch.Tensor  # [L, 2, H_kv, T, D] (dim1: 0=k_pre, 1=v), pinned CPU or GPU
    token_ids: list[int]
    valid_len: int
    nbytes_kv: int

    @property
    def num_layers(self) -> int:
        return int(self.layer_kv.shape[0])

    def layer_range_to_device(
        self, l_start: int, l_end: int, device: torch.device, *, non_blocking: bool = False
    ) -> "BF16KVPage":
        src = self.layer_kv[int(l_start) : int(l_end)]
        g = src if src.device == device else src.to(device, non_blocking=non_blocking)
        return BF16KVPage(layer_kv=g, token_ids=self.token_ids, valid_len=self.valid_len, nbytes_kv=int(g.nbytes))

    def layer_to_device(
        self, layer_idx: int, device: torch.device, *, non_blocking: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src = self.layer_kv[int(layer_idx)]
        g = src if src.device == device else src.to(device, non_blocking=non_blocking)
        return g[0], g[1]

    def to_device(self, device: torch.device, *, non_blocking: bool = False) -> "BF16KVPage":
        if self.layer_kv.device == device:
            return self
        return BF16KVPage(
            layer_kv=self.layer_kv.to(device, non_blocking=non_blocking),
            token_ids=self.token_ids,
            valid_len=self.valid_len,
            nbytes_kv=self.nbytes_kv,
        )

    def clone_distinct_host_buffer(self, *, pin_memory: bool = True) -> "BF16KVPage":
        return BF16KVPage(
            layer_kv=_to_cpu_pinned(self.layer_kv.clone(), pin_memory),
            token_ids=list(self.token_ids),
            valid_len=self.valid_len,
            nbytes_kv=self.nbytes_kv,
        )


def build_bf16_page(
    k_pre: torch.Tensor,  # [L, H_kv, T, D]
    v_raw: torch.Tensor,  # [L, H_kv, T, D]
    token_ids: list[int],
    *,
    stage_on_cpu: bool = True,
    pin_memory: bool = True,
) -> BF16KVPage:
    stacked = torch.stack((k_pre.contiguous(), v_raw.contiguous()), dim=1).contiguous()
    if stage_on_cpu:
        stacked = _to_cpu_pinned(stacked, pin_memory)
    return BF16KVPage(
        layer_kv=stacked,
        token_ids=list(token_ids),
        valid_len=len(token_ids),
        nbytes_kv=int(stacked.nbytes),
    )


def build_bitpacked_page(
    k_q: KIVIQuantTensor,
    v_q: KIVIQuantTensor,
    token_ids: list[int],
    *,
    stage_on_cpu: bool = False,
    pin_memory: bool = False,
) -> BitPackedKVPage:
    """Pack quantized KIVI K_pre and V into a 2-byte-aligned layer-major `[L, layer_stride]` pinned byte blob."""
    num_layers = int(k_q.orig_shape[0])
    k_numel = int(k_q.codes.numel())
    v_numel = int(v_q.codes.numel())
    k_per_layer = k_numel // max(1, num_layers)
    v_per_layer = v_numel // max(1, num_layers)
    can_layer_pack = (
        k_q.bits < 16
        and v_q.bits < 16
        and num_layers >= 1
        and (k_per_layer % (8 // k_q.bits) == 0)
        and (v_per_layer % (8 // v_q.bits) == 0)
    )

    if can_layer_pack:
        ks_2d = k_q.scale.contiguous().view(num_layers, -1).view(torch.uint8)
        km_2d = k_q.x_min.contiguous().view(num_layers, -1).view(torch.uint8)
        vs_2d = v_q.scale.contiguous().view(num_layers, -1).view(torch.uint8)
        vm_2d = v_q.x_min.contiguous().view(num_layers, -1).view(torch.uint8)

        kp_flat, _ = pack_quant_codes(k_q.codes, k_q.bits)
        vp_flat, _ = pack_quant_codes(v_q.codes, v_q.bits)
        kp_2d = kp_flat.view(num_layers, -1)
        vp_2d = vp_flat.view(num_layers, -1)

        o1 = int(ks_2d.shape[1])
        o2 = o1 + int(km_2d.shape[1])
        o3 = o2 + int(vs_2d.shape[1])
        o4 = o3 + int(vm_2d.shape[1])
        o5 = o4 + int(kp_2d.shape[1])
        o6 = o5 + int(vp_2d.shape[1])

        # Guarantee every row starts on a 2-byte boundary for FP16 scale/min views
        pad_b = o6 % 2
        if pad_b:
            pad_t = torch.zeros((num_layers, pad_b), dtype=torch.uint8, device=kp_2d.device)
            lb = torch.cat((ks_2d, km_2d, vs_2d, vm_2d, kp_2d, vp_2d, pad_t), dim=1).contiguous()
        else:
            lb = torch.cat((ks_2d, km_2d, vs_2d, vm_2d, kp_2d, vp_2d), dim=1).contiguous()

        if stage_on_cpu:
            lb = _to_cpu_pinned(lb, pin_memory)

        l_offsets = (o1, o2, o3, o4, o5, o6)
        ks_v = lb[:, 0:o1].view(torch.float16).unflatten(1, k_q.scale.shape[1:])
        km_v = lb[:, o1:o2].view(torch.float16).unflatten(1, k_q.x_min.shape[1:])
        vs_v = lb[:, o2:o3].view(torch.float16).unflatten(1, v_q.scale.shape[1:])
        vm_v = lb[:, o3:o4].view(torch.float16).unflatten(1, v_q.x_min.shape[1:])
        kp_v = lb[:, o4:o5]
        vp_v = lb[:, o5:o6]

        return BitPackedKVPage(
            k_packed=kp_v,
            k_scale=ks_v,
            k_min=km_v,
            k_numel=k_numel,
            k_codes_shape=tuple(k_q.codes.shape),
            k_orig_shape=tuple(k_q.orig_shape),
            k_bits=int(k_q.bits),
            k_group_size=int(k_q.group_size),
            v_packed=vp_v,
            v_scale=vs_v,
            v_min=vm_v,
            v_numel=v_numel,
            v_codes_shape=tuple(v_q.codes.shape),
            v_orig_shape=tuple(v_q.orig_shape),
            v_bits=int(v_q.bits),
            v_group_size=int(v_q.group_size),
            token_ids=list(token_ids),
            valid_len=len(token_ids),
            nbytes_kv_packed=int(lb.nbytes),
            layer_blobs=lb,
            layer_offsets=l_offsets,
        )

    kp, k_numel = pack_quant_codes(k_q.codes, k_q.bits)
    vp, v_numel = pack_quant_codes(v_q.codes, v_q.bits)
    if stage_on_cpu:
        kp = _to_cpu_pinned(kp, pin_memory)
        ks = _to_cpu_pinned(k_q.scale, pin_memory)
        km = _to_cpu_pinned(k_q.x_min, pin_memory)
        vp = _to_cpu_pinned(vp, pin_memory)
        vs = _to_cpu_pinned(v_q.scale, pin_memory)
        vm = _to_cpu_pinned(v_q.x_min, pin_memory)
    else:
        ks = k_q.scale.contiguous()
        km = k_q.x_min.contiguous()
        vs = v_q.scale.contiguous()
        vm = v_q.x_min.contiguous()

    nbytes = int(kp.nbytes + ks.nbytes + km.nbytes + vp.nbytes + vs.nbytes + vm.nbytes)
    return BitPackedKVPage(
        k_packed=kp,
        k_scale=ks,
        k_min=km,
        k_numel=k_numel,
        k_codes_shape=tuple(k_q.codes.shape),
        k_orig_shape=tuple(k_q.orig_shape),
        k_bits=int(k_q.bits),
        k_group_size=int(k_q.group_size),
        v_packed=vp,
        v_scale=vs,
        v_min=vm,
        v_numel=v_numel,
        v_codes_shape=tuple(v_q.codes.shape),
        v_orig_shape=tuple(v_q.orig_shape),
        v_bits=int(v_q.bits),
        v_group_size=int(v_q.group_size),
        token_ids=list(token_ids),
        valid_len=len(token_ids),
        nbytes_kv_packed=nbytes,
    )


@dataclass
class PageRecord:
    """Cached Pre-RoPE KV page record with 4-span BGE keys and deterministic O(1) mutation tracking."""

    page_id: int
    packed_kv: BitPackedKVPage
    bge_keys: torch.Tensor  # [1, 1, 4, 384] BF16
    version_id: int = 0
    arrival_ts: tuple[int, int] = (0, 0)
    mutated_span_ranges: list[tuple[int, int]] = field(default_factory=list)
    bf16_kv: BF16KVPage | None = None

    @property
    def token_ids(self) -> list[int]:
        return self.packed_kv.token_ids

    @property
    def valid_len(self) -> int:
        return self.packed_kv.valid_len


# Backwards-compatible alias for clean imports
VersionedPageRecord = PageRecord


def estimate_chronokv_bytes_per_page(
    num_layers: int,
    num_kv_heads: int,
    valid_len: int,
    head_dim: int,
    *,
    k_bits: int = 4,
    v_bits: int = 2,
    g_k: int = 256,
    g_v: int = 32,
    bge_spans: int = 4,
    bge_dim: int = 384,
) -> dict[str, float]:
    """Exact per-page byte accounting (KIVI 4K2V codes + FP16 scale/min + token IDs + 4-span BGE keys)."""
    elems = num_layers * num_kv_heads * max(1, int(valid_len)) * head_dim

    def _mat_b(bits: int, g: int, axis_len: int) -> float:
        if bits >= 16:
            return float(elems * 2)
        g_eff = min(int(g), max(1, int(axis_len)))
        if axis_len % g_eff != 0:
            g_eff = max(1, int(axis_len))
        return float(elems * bits) / 8.0 + float((elems // g_eff) * 4)

    kv_b = _mat_b(k_bits, g_k, valid_len) + _mat_b(v_bits, g_v, head_dim)
    tok_b = float(valid_len * 4)
    bge_b = float(bge_spans * bge_dim * 2)
    bf16_b = float(2 * elems * 2)
    tot_b = kv_b + tok_b + bge_b
    return {
        "valid_len": float(valid_len),
        "kivi_kv_mib": round(kv_b / (1024.0 * 1024.0), 4),
        "raw_tokens_bytes": tok_b,
        "bge_keys_bytes": bge_b,
        "total_mib_per_page": round(tot_b / (1024.0 * 1024.0), 4),
        "bf16_kv_mib_per_page": round(bf16_b / (1024.0 * 1024.0), 4),
        "compression_ratio_vs_bf16_kv": round(bf16_b / max(tot_b, 1.0), 2),
    }


@torch.no_grad()
def compute_k_pre_outlier_stats(k_pre_stacked: torch.Tensor, llm: nn.Module | None = None) -> dict[str, Any]:
    """Compute per-layer channel-wise vs. token-wise kurtosis and RMS CV on K_pre [L, H_kv, N_tok, D]."""
    has_qk_norm = False
    if llm is not None:
        layers = resolve_decoder_layers(llm)
        has_qk_norm = bool(
            layers and hasattr(layers[0], "self_attn") and getattr(layers[0].self_attn, "k_norm", None) is not None
        )

    k_all = k_pre_stacked.float()
    num_layers, _, n_tok, h_dim = k_all.shape
    per_layer: list[dict[str, float]] = []

    for l_idx in range(num_layers):
        kl = k_all[l_idx]
        mu_c = kl.mean(dim=1, keepdim=True)
        var_c = ((kl - mu_c) ** 2).mean(dim=1, keepdim=True).clamp_min(1e-12)
        kurt_c = (((kl - mu_c) ** 4).mean(dim=1, keepdim=True) / (var_c ** 2)).squeeze(1)
        rms_c = (kl ** 2).mean(dim=1).sqrt().clamp_min(1e-12)
        max_rms_c = kl.abs().amax(dim=1) / rms_c
        ch_rms_cv = float((rms_c.std(dim=-1) / rms_c.mean(dim=-1).clamp_min(1e-12)).mean().item())

        mu_t = kl.mean(dim=2, keepdim=True)
        var_t = ((kl - mu_t) ** 2).mean(dim=2, keepdim=True).clamp_min(1e-12)
        kurt_t = (((kl - mu_t) ** 4).mean(dim=2, keepdim=True) / (var_t ** 2)).squeeze(2)
        rms_t = (kl ** 2).mean(dim=2).sqrt().clamp_min(1e-12)
        max_rms_t = kl.abs().amax(dim=2) / rms_t

        per_layer.append(
            {
                "layer": float(l_idx),
                "channel_kurtosis_mean": round(float(kurt_c.mean().item()), 3),
                "channel_kurtosis_max": round(float(kurt_c.max().item()), 3),
                "channel_max_over_rms_mean": round(float(max_rms_c.mean().item()), 3),
                "token_kurtosis_mean": round(float(kurt_t.mean().item()), 3),
                "token_kurtosis_max": round(float(kurt_t.max().item()), 3),
                "token_max_over_rms_mean": round(float(max_rms_t.mean().item()), 3),
                "channel_rms_cv": round(ch_rms_cv, 4),
            }
        )

    return {
        "summary": {
            "has_qk_norm": has_qk_norm,
            "num_tokens": int(n_tok),
            "head_dim": int(h_dim),
            "channel_kurtosis_mean": round(sum(x["channel_kurtosis_mean"] for x in per_layer) / max(1, num_layers), 4),
            "channel_kurtosis_max": round(max(x["channel_kurtosis_max"] for x in per_layer), 4),
            "token_kurtosis_mean": round(sum(x["token_kurtosis_mean"] for x in per_layer) / max(1, num_layers), 4),
            "token_kurtosis_max": round(max(x["token_kurtosis_max"] for x in per_layer), 4),
            "channel_rms_cv_mean": round(sum(x["channel_rms_cv"] for x in per_layer) / max(1, num_layers), 4),
        },
        "per_layer": per_layer,
    }
