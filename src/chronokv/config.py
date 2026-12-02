"""Unified configuration and 2x2 QK-Norm x Scale checkpoint grid for ChronoKV."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackboneSpec:
    """Metadata for a frozen LLM checkpoint in the 2x2 Architecture x Scale diagnostic grid."""

    key: str
    model_id: str
    fallback_mirrors: tuple[str, ...]
    prompt_family: str
    has_qk_norm: bool
    scale_tier: str  # "small" (1.7B-3B) or "large" (8B)


TWO_BY_TWO_QKNORM_GRID: dict[str, BackboneSpec] = {
    "qwen3_1.7b": BackboneSpec(
        key="qwen3_1.7b",
        model_id="Qwen/Qwen3-1.7B",
        fallback_mirrors=("Qwen/Qwen3-1.7B",),
        prompt_family="qwen3-chatml",
        has_qk_norm=True,
        scale_tier="small",
    ),
    "qwen3_8b": BackboneSpec(
        key="qwen3_8b",
        model_id="Qwen/Qwen3-8B",
        fallback_mirrors=("Qwen/Qwen3-8B",),
        prompt_family="qwen3-chatml",
        has_qk_norm=True,
        scale_tier="large",
    ),
    "llama32_3b": BackboneSpec(
        key="llama32_3b",
        model_id="unsloth/Llama-3.2-3B-Instruct",
        fallback_mirrors=(
            "unsloth/Llama-3.2-3B-Instruct",
            "meta-llama/Llama-3.2-3B-Instruct",
        ),
        prompt_family="llama-3.1-instruct",
        has_qk_norm=False,
        scale_tier="small",
    ),
    "llama31_8b": BackboneSpec(
        key="llama31_8b",
        model_id="unsloth/Meta-Llama-3.1-8B-Instruct",
        fallback_mirrors=(
            "unsloth/Meta-Llama-3.1-8B-Instruct",
            "meta-llama/Llama-3.1-8B-Instruct",
            "NousResearch/Meta-Llama-3.1-8B-Instruct",
        ),
        prompt_family="llama-3.1-instruct",
        has_qk_norm=False,
        scale_tier="large",
    ),
}


@dataclass
class ChronoKVConfig:
    """Master configuration for ChronoKV (frozen LLM backbone)."""

    # Page & Pre-RoPE KIVI quantization geometry
    page_size: int = 256
    span_size: int = 16
    k_bits: int = 4
    v_bits: int = 2
    g_k: int = 256
    g_v: int = 32
    prompt_family: str = "qwen3-chatml"

    # Single-Pass Query-Fused Cross-Page Bridge (Bridge-KV)
    enable_bridge_kv: bool = True
    bridge_ratio: float = 0.05
    bridge_min_tokens: int = 4
    bridge_max_tokens: int = 0  # 0 = uncapped proportional to ceil(rho * T_mem)
    bridge_anchor_bonus: float = 1.50
    bridge_bge_span_weight: float = 0.85
    bridge_selection_mode: str = "dual"

    # Execution & Kernel Optimizations
    use_triton_kernel: bool = True
    async_h2d_pipeline: bool = True
    enable_layer_pipelining: bool = False
    use_flex_attention: bool = True
    pin_host_memory: bool = True
