"""Triton & PyTorch kernels for fused bit-packed Pre-RoPE KIVI unpack + dequant + RoPE and layer-pipelined DMA."""

from .triton_kivi_rope import (
    AsyncLayerPipelinedUnpacker,
    TRITON_AVAILABLE,
    assemble_bf16_pages,
    eager_assemble_bitpacked_pages,
    eager_legacy_assemble_bitpacked_pages,
    fused_assemble_bitpacked_pages,
    pytorch_unpack_dequant_rope_layer,
    pytorch_unpack_dequant_rope_page,
    triton_unpack_dequant_rope_layer,
    triton_unpack_dequant_rope_page,
)

__all__ = [
    "AsyncLayerPipelinedUnpacker",
    "TRITON_AVAILABLE",
    "assemble_bf16_pages",
    "eager_assemble_bitpacked_pages",
    "eager_legacy_assemble_bitpacked_pages",
    "fused_assemble_bitpacked_pages",
    "pytorch_unpack_dequant_rope_layer",
    "pytorch_unpack_dequant_rope_page",
    "triton_unpack_dequant_rope_layer",
    "triton_unpack_dequant_rope_page",
]
