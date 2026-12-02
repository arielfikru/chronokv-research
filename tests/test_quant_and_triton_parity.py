"""Unit & mathematical parity tests for Pre-RoPE KIVI uint4/uint2 layer-major packing, 3 kernel baselines, and QK-Norm stats."""

from __future__ import annotations

import torch

from chronokv import (
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    MockTokenizer,
    TinyMockCausalLM,
    assemble_bf16_pages,
    build_bitpacked_page,
    compute_k_pre_outlier_stats,
    eager_assemble_bitpacked_pages,
    estimate_chronokv_bytes_per_page,
    fused_assemble_bitpacked_pages,
    get_benign_space_token_id,
    get_forbidden_page_token_ids,
    kivi_dequantize,
    kivi_quantize_k_per_channel,
    kivi_quantize_v_per_token,
    pack_uint2,
    pack_uint4,
    pytorch_unpack_dequant_rope_layer,
    rotate_half,
    unpack_uint2,
    unpack_uint4,
)


def test_uint4_and_uint2_pack_unpack_odd_and_even_lengths() -> None:
    rng = torch.Generator().manual_seed(2026)
    for length in (1, 7, 16, 35, 127, 256):
        c4 = torch.randint(0, 16, (2, 3, length), generator=rng, dtype=torch.uint8)
        p4, n4 = pack_uint4(c4)
        u4 = unpack_uint4(p4, n4, tuple(c4.shape))
        assert torch.equal(c4, u4)
        assert p4.numel() == (c4.numel() + 1) // 2

        c2 = torch.randint(0, 4, (2, 3, length), generator=rng, dtype=torch.uint8)
        p2, n2 = pack_uint2(c2)
        u2 = unpack_uint2(p2, n2, tuple(c2.shape))
        assert torch.equal(c2, u2)
        assert p2.numel() == (c2.numel() + 3) // 4


def test_fused_and_layer_major_unpack_dequant_rope_exact_parity() -> None:
    tok = MockTokenizer(vocab_size=2048)
    llm = TinyMockCausalLM(vocab_size=2048, d_llm=128, num_layers=6, num_heads=4, num_kv_heads=2, use_qk_norm=True).eval()
    router = BGE4SpanRouter(device="cpu", is_mock=True)
    cfg = ChronoKVConfig(page_size=256, k_bits=4, v_bits=2, g_k=256, g_v=16, use_triton_kernel=False, async_h2d_pipeline=False)
    sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device="cpu")

    forb = get_forbidden_page_token_ids(tok)
    base_tok = get_benign_space_token_id(tok)

    raw_pages = []
    for vlen in (19, 41, 128, 256):
        seq = [(base_tok + i * 3) % 1024 for i in range(vlen)]
        seq = [t if t not in forb else base_tok for t in seq]
        raw_pages.append(seq)

    book = sys_ckv.encode_book(raw_pages, stage_on_cpu=True, store_bf16=True)
    total_len = sys_ckv.sink_len + sum(r.valid_len for r in book.pages)
    cos_t, sin_t = sys_ckv._build_cos_sin_table(total_len)
    assert cos_t is not None and sin_t is not None

    # Verify layer-major blob is populated on every page
    for rec in book.pages:
        assert rec.packed_kv.layer_blobs is not None
        assert rec.packed_kv.layer_blobs.shape[0] == 6
        assert rec.bf16_kv is not None

    # 1. Fused assembly path
    k_fused, v_fused, _ = fused_assemble_bitpacked_pages(
        sys_ckv.sink_k_pre,
        sys_ckv.sink_v,
        [r.packed_kv for r in book.pages],
        cos_table=cos_t,
        sin_table=sin_t,
        out_dtype=torch.float32,
        device=torch.device("cpu"),
        use_triton=False,
        enable_async=False,
    )

    # 2. Exact FP32 eager & BF16 eager baselines
    k_fp32, v_fp32, st_fp32 = eager_assemble_bitpacked_pages(
        sys_ckv.sink_k_pre,
        sys_ckv.sink_v,
        [r.packed_kv for r in book.pages],
        cos_table=cos_t,
        sin_table=sin_t,
        out_dtype=torch.float32,
        device=torch.device("cpu"),
        mode="fp32_eager",
    )
    k_bf16, v_bf16, st_bf16 = eager_assemble_bitpacked_pages(
        sys_ckv.sink_k_pre,
        sys_ckv.sink_v,
        [r.packed_kv for r in book.pages],
        cos_table=cos_t,
        sin_table=sin_t,
        out_dtype=torch.float32,
        device=torch.device("cpu"),
        mode="bf16_eager",
    )
    assert st_fp32["mode"] == "fp32_eager" and st_bf16["mode"] == "bf16_eager"
    assert float((k_fused - k_fp32).abs().max().item()) < 1e-6
    assert float((v_fused - v_fp32).abs().max().item()) < 1e-6
    assert float((k_fused - k_bf16).abs().max().item()) < 1e-6

    # 3. Single-layer unpack parity against whole-page fused assembly
    for l_idx in range(6):
        out_kl = torch.zeros((2, total_len, 32), dtype=torch.float32)
        out_vl = torch.zeros((2, total_len, 32), dtype=torch.float32)
        sys_ckv.unpacker.unpack_single_layer_into(
            l_idx,
            sys_ckv.sink_k_pre[l_idx],
            sys_ckv.sink_v[l_idx],
            [r.packed_kv for r in book.pages],
            out_kl,
            out_vl,
            cos_table=cos_t,
            sin_table=sin_t,
            use_triton=False,
        )
        assert float((out_kl - k_fused[l_idx]).abs().max().item()) < 1e-6
        assert float((out_vl - v_fused[l_idx]).abs().max().item()) < 1e-6

    # 4. Step-by-step reference path + Native BF16 assembly parity
    k_parts = [sys_ckv.sink_k_pre.float()]
    v_parts = [sys_ckv.sink_v.float()]
    for rec in book.pages:
        full_t = torch.tensor([sys_ckv.sink_ids + rec.token_ids], dtype=torch.long)
        raw = sys_ckv._extract_stacked_prerope_kv(full_t)
        kq = kivi_quantize_k_per_channel(raw["k_pre"][:, :, sys_ckv.sink_len :, :], bits=4, group_size=256)
        vq = kivi_quantize_v_per_token(raw["v"][:, :, sys_ckv.sink_len :, :], bits=2, group_size=16)
        bp_chk = build_bitpacked_page(kq, vq, rec.token_ids)
        assert bp_chk.nbytes_kv_packed == rec.packed_kv.nbytes_kv_packed
        k_parts.append(kivi_dequantize(kq, out_dtype=torch.float32))
        v_parts.append(kivi_dequantize(vq, out_dtype=torch.float32))

    k_cat = torch.cat(k_parts, dim=2)
    v_cat = torch.cat(v_parts, dim=2)
    c4 = cos_t.float().view(1, 1, total_len, -1)
    s4 = sin_t.float().view(1, 1, total_len, -1)
    k_ref = (k_cat * c4) + (rotate_half(k_cat) * s4)

    assert float((k_fused - k_ref).abs().max().item()) < 1e-6
    assert float((v_fused - v_cat).abs().max().item()) < 1e-6

    # Native BF16 page assembly runs cleanly
    k_raw_bf, v_raw_bf, _ = assemble_bf16_pages(
        sys_ckv.sink_k_pre,
        sys_ckv.sink_v,
        [r.bf16_kv for r in book.pages],  # type: ignore[arg-type]
        cos_table=cos_t,
        sin_table=sin_t,
        out_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert k_raw_bf.shape == k_fused.shape and v_raw_bf.shape == v_fused.shape


def test_qwen3_byte_accounting_and_2x2_qknorm_outlier_stats() -> None:
    stats = estimate_chronokv_bytes_per_page(
        num_layers=28, num_kv_heads=8, valid_len=256, head_dim=128, k_bits=4, v_bits=2, g_k=256, g_v=32
    )
    assert abs(stats["bf16_kv_mib_per_page"] - 28.0) < 1e-3
    assert 6.20 <= stats["kivi_kv_mib"] <= 6.26
    assert stats["compression_ratio_vs_bf16_kv"] >= 4.48

    tok = MockTokenizer(vocab_size=2048)
    router = BGE4SpanRouter(device="cpu", is_mock=True)
    sample_ids = torch.tensor([[10 + (i % 80) for i in range(64)]], dtype=torch.long)

    for qk_flag in (True, False):
        llm = TinyMockCausalLM(vocab_size=2048, d_llm=128, num_layers=4, num_heads=4, num_kv_heads=2, use_qk_norm=qk_flag).eval()
        sys_ckv = ChronoKVSystem(llm, tok, router, ChronoKVConfig(), device="cpu")
        raw = sys_ckv._extract_stacked_prerope_kv(sample_ids)
        out = compute_k_pre_outlier_stats(raw["k_pre"], llm)
        assert out["summary"]["has_qk_norm"] is qk_flag
        assert out["summary"]["channel_kurtosis_mean"] > 0.0
        assert out["summary"]["token_kurtosis_mean"] > 0.0


def test_zero_copy_layer_blobs_and_compiled_inplace_parity() -> None:
    """Verify zero-copy strided scale views in `layer_blobs` and exact parity of `_unpack_dequant_rope_4k2v_compiled_inplace`."""
    from chronokv.kernels.triton_kivi_rope import (
        _unpack_dequant_rope_4k2v_compiled_inplace,
        pytorch_unpack_dequant_rope_page,
    )

    torch.manual_seed(17)
    num_l, n_kv, t_len, h_dim = 4, 2, 32, 32
    k_pre = torch.randn((num_l, n_kv, t_len, h_dim), dtype=torch.float32)
    v_raw = torch.randn((num_l, n_kv, t_len, h_dim), dtype=torch.float32)
    kq = kivi_quantize_k_per_channel(k_pre, bits=4, group_size=32)
    vq = kivi_quantize_v_per_token(v_raw, bits=2, group_size=16)
    bp = build_bitpacked_page(kq, vq, list(range(t_len)), stage_on_cpu=False)

    assert bp.layer_blobs is not None
    # True zero-copy: k_scale shares exact underlying storage pointer with layer_blobs!
    assert bp.k_scale.data_ptr() == bp.layer_blobs.data_ptr()
    sub = bp.layer_range_to_device(1, 3, torch.device("cpu"))
    assert sub.layer_blobs is not None and sub.k_scale.data_ptr() == sub.layer_blobs.data_ptr()

    cos = torch.cos(torch.linspace(0.0, 2.0, t_len)).unsqueeze(-1).expand(t_len, h_dim).contiguous()
    sin = torch.sin(torch.linspace(0.0, 2.0, t_len)).unsqueeze(-1).expand(t_len, h_dim).contiguous()

    k_ref = torch.empty((num_l, n_kv, t_len, h_dim), dtype=torch.float32)
    v_ref = torch.empty((num_l, n_kv, t_len, h_dim), dtype=torch.float32)
    pytorch_unpack_dequant_rope_page(bp, k_ref, v_ref, pos_offset=0, cos_table=cos, sin_table=sin)

    k_cmp = torch.empty((num_l, n_kv, t_len, h_dim), dtype=torch.float32)
    v_cmp = torch.empty((num_l, n_kv, t_len, h_dim), dtype=torch.float32)
    _unpack_dequant_rope_4k2v_compiled_inplace(
        bp.k_packed,
        bp.k_scale.squeeze(3),
        bp.k_min.squeeze(3),
        bp.v_packed,
        bp.v_scale.squeeze(-1),
        bp.v_min.squeeze(-1),
        cos.view(1, 1, t_len, h_dim),
        sin.view(1, 1, t_len, h_dim),
        k_cmp,
        v_cmp,
    )
    assert float((k_cmp - k_ref).abs().max().item()) < 1e-5
    assert float((v_cmp - v_ref).abs().max().item()) < 1e-5
