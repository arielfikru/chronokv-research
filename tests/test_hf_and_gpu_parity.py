"""Real HuggingFace CausalLM smoke tests and GPU-marked Triton/FlexAttention parity tests."""

from __future__ import annotations

import pytest
import torch

from chronokv import (
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    FLEX_ATTENTION_AVAILABLE,
    MockTokenizer,
    TRITON_AVAILABLE,
    TinyMockCausalLM,
    build_bitpacked_page,
    encode_text,
    pytorch_unpack_dequant_rope_page,
    triton_unpack_dequant_rope_page,
)


def test_real_hf_llama_config_end_to_end_cpu() -> None:
    """Exercise the real HuggingFace LlamaForCausalLM self_attn / DynamicCache path on CPU."""
    transformers = pytest.importorskip("transformers")
    cfg_hf = transformers.LlamaConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    llm = transformers.LlamaForCausalLM(cfg_hf).eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    tok = MockTokenizer(vocab_size=512)
    router = BGE4SpanRouter(is_mock=True)
    cfg = ChronoKVConfig(
        page_size=32,
        bridge_ratio=0.15,
        use_triton_kernel=False,
        use_flex_attention=False,
        pin_host_memory=False,
    )
    system = ChronoKVSystem(llm, tok, router, cfg, device=torch.device("cpu"))
    pages = [
        encode_text("Document alpha sets timeout to 42 seconds.", tok),
        encode_text("Document beta sets retry count to 3.", tok),
    ]
    book = system.encode_book(pages, stage_on_cpu=True)
    assert len(book.pages) == 2

    system.update_page(book, page_idx=0, new_page_token_ids=encode_text("Document alpha sets timeout to 99 seconds.", tok))
    pred, meta = system.query_book(
        book,
        "What is the timeout?",
        explicit_page_indices=[0, 1],
        max_new_tokens=4,
    )
    assert isinstance(pred, str)
    assert "e2e_ttft_ms" in meta or len(meta) > 0


@pytest.mark.gpu
def test_gpu_triton_unpack_rope_matches_pytorch() -> None:
    """Verify Triton fused 4K2V unpack+RoPE matches PyTorch reference on CUDA."""
    if not torch.cuda.is_available() or not TRITON_AVAILABLE:
        pytest.skip("Requires CUDA GPU and Triton")

    dev = torch.device("cuda")
    llm = TinyMockCausalLM(num_layers=2, d_llm=128, num_heads=4, num_kv_heads=2).to(dev).eval()
    tok = MockTokenizer()
    ids = encode_text("GPU parity test page for fused 4K2V unpack and RoPE kernel.", tok)
    page = build_bitpacked_page(
        llm,
        ids,
        page_size=64,
        pad_id=tok.pad_token_id,
        k_bits=4,
        v_bits=2,
        g_k=64,
        g_v=32,
        device=dev,
        stage_on_cpu=False,
        pin_host_memory=False,
    )
    cos = torch.ones((1, 64, 32), device=dev, dtype=torch.bfloat16)
    sin = torch.zeros((1, 64, 32), device=dev, dtype=torch.bfloat16)

    k_ref, v_ref = pytorch_unpack_dequant_rope_page(page, layer_idx=0, cos=cos, sin=sin, out_dtype=torch.bfloat16)
    k_tri, v_tri = triton_unpack_dequant_rope_page(page, layer_idx=0, cos=cos, sin=sin, out_dtype=torch.bfloat16)

    assert torch.allclose(k_tri.float(), k_ref.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(v_tri.float(), v_ref.float(), atol=2e-2, rtol=1e-2)


@pytest.mark.gpu
def test_gpu_flex_attention_matches_sdpa() -> None:
    """Verify FlexAttention BlockMask bridge path matches 4D SDPA on CUDA."""
    if not torch.cuda.is_available() or not FLEX_ATTENTION_AVAILABLE:
        pytest.skip("Requires CUDA GPU and PyTorch FlexAttention")

    dev = torch.device("cuda")
    llm = TinyMockCausalLM(num_layers=2, d_llm=128, num_heads=4, num_kv_heads=2).to(dev).eval()
    tok = MockTokenizer()
    router = BGE4SpanRouter(is_mock=True)
    pages = [
        encode_text("Alpha node runs on port 8080.", tok),
        encode_text("Beta node runs on port 9090.", tok),
    ]

    cfg_sdpa = ChronoKVConfig(page_size=64, bridge_ratio=0.15, use_triton_kernel=False, use_flex_attention=False)
    cfg_flex = ChronoKVConfig(page_size=64, bridge_ratio=0.15, use_triton_kernel=False, use_flex_attention=True)

    sys_sdpa = ChronoKVSystem(llm, tok, router, cfg_sdpa, device=dev)
    sys_flex = ChronoKVSystem(llm, tok, router, cfg_flex, device=dev)

    book_sdpa = sys_sdpa.encode_book(pages, stage_on_cpu=False)
    book_flex = sys_flex.encode_book(pages, stage_on_cpu=False)

    pred_sdpa, _ = sys_sdpa.query_book(book_sdpa, "Which port is Beta on?", explicit_page_indices=[0, 1], max_new_tokens=4)
    pred_flex, _ = sys_flex.query_book(book_flex, "Which port is Beta on?", explicit_page_indices=[0, 1], max_new_tokens=4)
    assert pred_flex == pred_sdpa
