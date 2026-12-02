"""Unit & mathematical exactness tests for Bridge-KV, Layer-by-Layer Pipelining, Static Single-Pass Parity,
6-Mode Selection Ablations, O(1) Page Updates, Fair CacheBlend, and Stats.
"""

from __future__ import annotations

import json

import torch

from chronokv import (
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    MockTokenizer,
    StitchedPageSpan,
    TinyMockCausalLM,
    apply_cacheblend_baseline,
    apply_layer_pipelined_bridge_and_prefill,
    apply_query_fused_bridge_and_prefill,
    apply_query_guided_bridge_kv,
    cluster_tost_equivalence_test,
    cohens_kappa,
    compute_stale_penalized_em,
    compute_value_em,
    encode_text,
    exact_mcnemar_test,
    get_git_provenance,
    holm_bonferroni_adjust,
    paired_bootstrap_ci95,
    paired_permutation_test,
    snapshot_frozen_llm_checksums,
    tost_equivalence_test,
    verify_frozen_llm_unchanged,
)


def test_bridge_kv_100pct_ratio_matches_full_joint_prefill_on_qknorm_and_non_qknorm() -> None:
    """When k_bits=v_bits=16 and bridge_ratio=1.0, Bridge-KV must match full joint prefill to < 1e-5."""
    tok = MockTokenizer(vocab_size=2048)
    router = BGE4SpanRouter(device="cpu", is_mock=True)

    for use_qk_norm in (False, True):
        torch.manual_seed(42)
        llm = TinyMockCausalLM(
            vocab_size=2048, d_llm=128, num_layers=4, num_heads=4, num_kv_heads=2, use_qk_norm=use_qk_norm
        ).eval()
        for p in llm.parameters():
            p.requires_grad_(False)

        cfg = ChronoKVConfig(
            k_bits=16,
            v_bits=16,
            bridge_ratio=1.0,
            use_triton_kernel=False,
            async_h2d_pipeline=False,
            use_flex_attention=False,
        )
        sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device="cpu")
        pages = [
            encode_text("Page zero introduces entity Alpha with baseline factor 12.", tok),
            encode_text("Page one links entity Beta to Alpha factor.", tok),
            encode_text("Page two summarizes combined Alpha and Beta rules.", tok),
        ]
        book = sys_ckv.encode_book(pages, stage_on_cpu=False)

        q_ids = torch.tensor([encode_text(sys_ckv.build_closed_query_prompt("Summarize Alpha and Beta."), tok)], dtype=torch.long)
        k_bridged, v_bridged, stats = sys_ckv.assemble_and_bridge_kv(book.pages, q_ids, enable_bridge=True, bridge_ratio=1.0)
        assert stats["bridge_tokens"] == book.pages[1].valid_len + book.pages[2].valid_len

        joint_ids = list(sys_ckv.sink_ids) + book.pages[0].token_ids + book.pages[1].token_ids + book.pages[2].token_ids
        out_joint = llm(input_ids=torch.tensor([joint_ids], dtype=torch.long), use_cache=True)
        k_joint = torch.stack([kv[0][0] for kv in out_joint.past_key_values], dim=0)
        v_joint = torch.stack([kv[1][0] for kv in out_joint.past_key_values], dim=0)

        assert float((k_bridged - k_joint).abs().max().item()) < 1e-5
        assert float((v_bridged - v_joint).abs().max().item()) < 1e-5


def test_bridge_kv_strict_causality_no_future_page_leakage() -> None:
    """Changing tokens in Page 2 must NEVER affect Bridge-KV representations in Page 1."""
    tok = MockTokenizer(vocab_size=2048)
    llm = TinyMockCausalLM(vocab_size=2048, d_llm=128, num_layers=4, num_heads=4, num_kv_heads=2, use_qk_norm=True).eval()
    router = BGE4SpanRouter(device="cpu", is_mock=True)
    cfg = ChronoKVConfig(k_bits=16, v_bits=16, use_triton_kernel=False, async_h2d_pipeline=False)
    sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device="cpu")

    p0 = encode_text("Alpha base context.", tok)
    p1 = encode_text("Beta middle context.", tok)
    p2_a = encode_text("Gamma tail version A.", tok)
    p2_b = encode_text("Zebra completely different tail version B.", tok)

    book_a = sys_ckv.encode_book([p0, p1, p2_a], stage_on_cpu=False)
    book_b = sys_ckv.encode_book([p0, p1, p2_b], stage_on_cpu=False)

    q_ids = torch.tensor([encode_text("Query", tok)], dtype=torch.long)
    k_a, v_a, _ = sys_ckv.assemble_and_bridge_kv(book_a.pages, q_ids, enable_bridge=False)
    k_b, v_b, _ = sys_ckv.assemble_and_bridge_kv(book_b.pages, q_ids, enable_bridge=False)

    p0_end = sys_ckv.sink_len + book_a.pages[0].valid_len
    p1_end = p0_end + book_a.pages[1].valid_len
    spans_a = [
        StitchedPageSpan(0, sys_ckv.sink_len, p0_end),
        StitchedPageSpan(1, p0_end, p1_end),
        StitchedPageSpan(2, p1_end, p1_end + book_a.pages[2].valid_len),
    ]
    spans_b = [
        StitchedPageSpan(0, sys_ckv.sink_len, p0_end),
        StitchedPageSpan(1, p0_end, p1_end),
        StitchedPageSpan(2, p1_end, p1_end + book_b.pages[2].valid_len),
    ]
    forced_idx = torch.tensor([p0_end, p0_end + 1, p1_end], dtype=torch.long)

    ids_a = torch.tensor([sys_ckv.sink_ids + book_a.pages[0].token_ids + book_a.pages[1].token_ids + book_a.pages[2].token_ids])
    ids_b = torch.tensor([sys_ckv.sink_ids + book_b.pages[0].token_ids + book_b.pages[1].token_ids + book_b.pages[2].token_ids])

    kb_a, vb_a, _ = apply_query_guided_bridge_kv(llm, ids_a, q_ids, k_a, v_a, spans_a, explicit_bridge_indices=forced_idx)
    kb_b, vb_b, _ = apply_query_guided_bridge_kv(llm, ids_b, q_ids, k_b, v_b, spans_b, explicit_bridge_indices=forced_idx)

    assert float((kb_a[:, :, :p1_end, :] - kb_b[:, :, :p1_end, :]).abs().max().item()) < 1e-5
    assert float((vb_a[:, :, :p1_end, :] - vb_b[:, :, :p1_end, :]).abs().max().item()) < 1e-5


def test_single_pass_and_layer_pipelined_bridge_exact_equivalence() -> None:
    """Single-Pass Query-Fused Bridge-KV AND Cross-Stage Layer-Pipelined Bridge-KV must match 2-pass reference to < 1e-4."""
    tok = MockTokenizer(vocab_size=2048)
    router = BGE4SpanRouter(device="cpu", is_mock=True)

    for use_qk_norm in (False, True):
        torch.manual_seed(7)
        llm = TinyMockCausalLM(
            vocab_size=2048, d_llm=128, num_layers=4, num_heads=4, num_kv_heads=2, use_qk_norm=use_qk_norm
        ).eval()
        for p in llm.parameters():
            p.requires_grad_(False)

        cfg = ChronoKVConfig(k_bits=4, v_bits=2, g_k=256, g_v=16, bridge_ratio=0.20, use_triton_kernel=False, async_h2d_pipeline=False)
        sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device="cpu")
        pages = [
            encode_text("Page 0 states Project Orion budget is 30M.", tok),
            encode_text("Page 1 states Project Orion budget updated to 85M.", tok),
            encode_text("Page 2 states unrelated harbor notes.", tok),
        ]
        book = sys_ckv.encode_book(pages, stage_on_cpu=True, store_bf16=True)
        q_txt = "What is the budget for Project Orion?"
        q_ids = torch.tensor([encode_text(sys_ckv.build_closed_query_prompt(q_txt), tok)], dtype=torch.long)
        qc_ids = torch.tensor([encode_text(q_txt, tok)], dtype=torch.long)
        q_bge = router.encode_texts([q_txt], is_query=True)

        k0, v0, _ = sys_ckv.assemble_and_bridge_kv(book.pages, q_ids, enable_bridge=False)
        spans, full_mem_t, full_mem_cpu = sys_ckv._build_page_spans_and_mem_ids(book.pages)
        bge_k = sys_ckv._collect_page_bge_keys(book.pages)

        # 1. Reference 2-pass: standalone Bridge-KV -> DynamicCache -> Query Prefill
        kb_ref, vb_ref, _ = apply_query_guided_bridge_kv(
            llm, full_mem_t, q_ids, k0, v0, spans,
            bridge_ratio=0.20, full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
            page_bge_keys=bge_k, query_bge_emb=q_bge, inplace=False,
        )
        cache_ref = sys_ckv._build_dynamic_cache(kb_ref, vb_ref)
        t_mem, t_q = int(kb_ref.shape[2]), int(q_ids.shape[1])
        pos_q = torch.arange(t_mem, t_mem + t_q, dtype=torch.long).unsqueeze(0)
        out_ref = llm(input_ids=q_ids, position_ids=pos_q, past_key_values=cache_ref, use_cache=True)
        logits_ref = out_ref.logits[:, -1, :]

        # 2. Single-Pass Query-Fused Bridge-KV
        tok_fused, logits_fused, cache_fused, st = apply_query_fused_bridge_and_prefill(
            llm, full_mem_t, q_ids, k0, v0, spans,
            cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.20,
            full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
            page_bge_keys=bge_k, query_bge_emb=q_bge, inplace=False,
        )
        assert st["bridge_tokens"] >= 4
        assert tok_fused == int(logits_ref.argmax(dim=-1).item())
        assert float((logits_fused - logits_ref).abs().max().item()) < 1e-4
        assert cache_fused.get_seq_length(0) == t_mem + t_q

        # 3. Cross-Stage Layer-by-Layer Pipelined Bridge-KV (exact bit-for-bit parity!)
        cos_t, sin_t = sys_ckv._build_cos_sin_table(t_mem)
        tok_pipe, logits_pipe, cache_pipe, st_pipe = apply_layer_pipelined_bridge_and_prefill(
            llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, [r.packed_kv for r in book.pages], sys_ckv.unpacker,
            full_mem_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t, out_dtype=sys_ckv.kv_dtype,
            cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.20,
            full_mem_ids_cpu=full_mem_cpu, query_content_token_ids=qc_ids,
            page_bge_keys=bge_k, query_bge_emb=q_bge, use_triton=False, populate_cache=True,
        )
        assert tok_pipe == tok_fused
        assert float((logits_pipe - logits_fused).abs().max().item()) < 1e-4
        assert cache_pipe.get_seq_length(0) == t_mem + t_q
        assert st_pipe["page_precision"] == "4k2v"

        # 4. Unified Static 4K2V (bridge_ratio=0.0 on single-pass engine) matches HF DynamicCache exactly!
        pred_sp, st_sp = sys_ckv.decode_from_assembled_kv(k0, v0, q_ids, max_new_tokens=4, use_single_pass_engine=True)
        pred_hf, st_hf = sys_ckv.decode_from_assembled_kv(k0, v0, q_ids, max_new_tokens=4, use_single_pass_engine=False)
        assert st_sp["first_token_id"] == st_hf["first_token_id"]
        assert pred_sp == pred_hf


def test_six_mode_ablations_o1_update_native_bf16_cacheblend_and_stats(tmp_path) -> None:
    """Verify 6 selection modes, deterministic O(1) update_page, Native BF16 CacheBlend, and stats."""
    tok = MockTokenizer(vocab_size=2048)
    router = BGE4SpanRouter(device="cpu", is_mock=True)
    llm = TinyMockCausalLM(vocab_size=2048, d_llm=128, num_layers=4, num_heads=4, num_kv_heads=2).eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    snap = snapshot_frozen_llm_checksums(llm)

    cfg = ChronoKVConfig(prompt_family="llama-3.1-instruct", k_bits=4, v_bits=2, g_k=256, g_v=16, use_triton_kernel=False, async_h2d_pipeline=False)
    sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device="cpu")

    pages = [encode_text(" ".join(f"tok_{p}_{i}" for i in range(180)), tok) for p in range(4)]
    book = sys_ckv.encode_book(pages, stage_on_cpu=True, store_bf16=True)

    # Single-BOS framing invariant
    raw_ids = sys_ckv.build_full_raw_prompt_ids(book.pages, "What is tok_2_50?")
    decoded = tok.decode(raw_ids, skip_special_tokens=False).replace(" ", "")
    assert decoded.count("<|begin_of_text|>") == 1

    # Deterministic O(1) page update mutates ONLY page 2 without touching pages 0, 1, 3
    p1_ref_blob = book.pages[1].packed_kv.layer_blobs.clone()  # type: ignore[union-attr]
    new_p2 = encode_text(" ".join(f"tok_2_{i}" if i != 50 else "UPDATED_VALUE_999" for i in range(180)), tok)
    upd_stats = sys_ckv.update_page(book, 2, new_p2, stage_on_cpu=True, store_bf16=True)
    assert upd_stats["new_version_id"] == 1.0
    assert book.pages[2].version_id == 1 and len(book.pages[2].mutated_span_ranges) == 1
    assert torch.equal(book.pages[1].packed_kv.layer_blobs, p1_ref_blob)  # type: ignore[arg-type]

    q_txt = "What is tok_2_50?"
    q_ids = torch.tensor([encode_text(sys_ckv.build_closed_query_prompt(q_txt), tok)], dtype=torch.long)
    k0, v0, _ = sys_ckv.assemble_and_bridge_kv(book.pages, q_ids, enable_bridge=False)

    # All 6 selection modes run cleanly with identical budget M
    modes = ("boundary_only", "layer0_qk_only", "semantic_only", "lexical_idf_only", "query_only", "dual")
    m_counts = []
    for mode in modes:
        _, st_m = sys_ckv.decode_with_query_fused_bridge(
            book.pages, k0.clone(), v0.clone(), q_ids, question_text=q_txt, bridge_ratio=0.10, selection_mode=mode, max_new_tokens=2
        )
        m_counts.append(st_m["bridge_tokens"])
    assert len(set(m_counts)) == 1 and m_counts[0] > 0

    # Uncapped scaling check (rho=0.15 > 0.10 > 0.05)
    _, st05 = sys_ckv.decode_with_query_fused_bridge(book.pages, k0.clone(), v0.clone(), q_ids, question_text=q_txt, bridge_ratio=0.05, max_new_tokens=2)
    _, st15 = sys_ckv.decode_with_query_fused_bridge(book.pages, k0.clone(), v0.clone(), q_ids, question_text=q_txt, bridge_ratio=0.15, max_new_tokens=2)
    assert st15["bridge_tokens"] > m_counts[0] > st05["bridge_tokens"] and st15["bridge_tokens"] > 64

    # Fair 4K2V CacheBlend AND Native BF16 CacheBlend both run cleanly
    _, st_cb4 = sys_ckv.decode_with_cacheblend_fused(book.pages, k0.clone(), v0.clone(), q_ids, recompute_ratio=0.15, max_new_tokens=2)
    k_bf, v_bf, _ = sys_ckv.assemble_bf16_records(book.pages)
    _, st_cb16 = sys_ckv.decode_with_cacheblend_fused(book.pages, k_bf.clone(), v_bf.clone(), q_ids, recompute_ratio=0.15, max_new_tokens=2)
    assert st_cb4["recomputed_tokens"] == st_cb16["recomputed_tokens"] > 64

    # Standalone CacheBlend baseline parity helper
    spans, full_t, _ = sys_ckv._build_page_spans_and_mem_ids(book.pages)
    k_cb_ref, _, cb_ref_st = apply_cacheblend_baseline(llm, full_t, q_ids, k0.clone(), v0.clone(), spans, recompute_ratio=0.15)
    assert k_cb_ref.shape == k0.shape and cb_ref_st["recomputed_tokens"] >= 1

    # End-to-end query_book (whole-page non-pipelined default + explicit layer-pipelined mode)
    pred_qb, st_qb = sys_ckv.query_book(book, q_txt, max_new_tokens=2)
    assert isinstance(pred_qb, str) and "unpack_rope_ms" in st_qb
    pred_qb_pipe, st_qb_pipe = sys_ckv.query_book(book, q_txt, max_new_tokens=2, use_layer_pipelining=True)
    assert isinstance(pred_qb_pipe, str) and "e2e_pipelined_ttft_ms" in st_qb_pipe

    # Stats, provenance, and frozen checksum verification
    assert compute_value_em("The budget is 85 million.", "85M", question="Project 3 budget?") == 1.0
    assert compute_stale_penalized_em("Changed from 30M to 85M", "85M", {"30M"}) == 0.0
    assert compute_stale_penalized_em("85M", "85M", {"30M"}) == 1.0
    mc = exact_mcnemar_test([1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0])
    assert mc["a_only_wins"] == 2 and mc["b_only_wins"] == 0
    hb = holm_bonferroni_adjust({"p1": 0.01, "p2": 0.04})
    assert hb["p1"] == 0.02 and hb["p2"] == 0.04
    cont_sig = paired_bootstrap_ci95([0.32, 0.41, 0.28, 0.35, 0.44], [0.20, 0.21, 0.19, 0.22, 0.25], binary=False)
    assert cont_sig["test_type"] == "paired_permutation"
    perm = paired_permutation_test([0.32, 0.41, 0.28, 0.35], [0.20, 0.21, 0.19, 0.22])
    assert 0.0 <= perm["p_value_perm"] <= 1.0
    tost_t = tost_equivalence_test([0.5, 0.6, 0.55, 0.52, 0.58], [0.51, 0.59, 0.54, 0.53, 0.57], margin=0.05)
    assert tost_t["df"] == 4 and tost_t["equivalent"] is True
    tost_c = cluster_tost_equivalence_test([1.0] * 20, [1.0] * 20, [f"c{i // 2}" for i in range(20)], margin=0.05)
    assert tost_c["equivalent"] is True and tost_c["equivalent_cluster"] is True
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0])["kappa"] == 1.0

    prov_file = tmp_path / ".chronokv_provenance.json"
    prov_file.write_text(json.dumps({"git_sha": "deadbeef1234", "clean_tree": True}), encoding="utf-8")
    prov = get_git_provenance(tmp_path)
    assert prov["git_sha"] == "deadbeef1234" and prov["clean_tree"] is True

    assert verify_frozen_llm_unchanged(llm, snap) == 0.0


def test_cacheblend_pipelined_and_multistage_bridge_exact_parity() -> None:
    """Verify layer-by-layer `apply_cacheblend_pipelined_prefill` and multi-stage `apply_layer_pipelined_bridge_and_prefill`
    match their non-pipelined single-pass counterparts to `< 1e-4` logits and 100% first-token parity."""
    from chronokv.baselines import apply_cacheblend_fused_prefill, apply_cacheblend_pipelined_prefill
    from chronokv.bridge_kv import apply_layer_pipelined_bridge_and_prefill, apply_query_fused_bridge_and_prefill

    torch.manual_seed(42)
    tok = MockTokenizer(vocab_size=2048)
    llm = TinyMockCausalLM(vocab_size=2048, d_llm=128, num_layers=8, num_heads=4, num_kv_heads=2, use_qk_norm=True).eval()
    router = BGE4SpanRouter(device="cpu", is_mock=True)
    cfg = ChronoKVConfig(page_size=32, g_k=32, g_v=16, bridge_ratio=0.15, use_triton_kernel=False, use_flex_attention=False)
    sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device="cpu")

    pages = [encode_text(f"Document {i}: budget allocation is {100 + i} million dollars.\n", tok) for i in range(4)]
    book = sys_ckv.encode_book(pages, stage_on_cpu=True, store_bf16=True)
    q_txt = "What is the budget allocation for Document 2?"
    q_ids = torch.tensor([encode_text(sys_ckv.build_closed_query_prompt(q_txt), tok)], dtype=torch.long)
    spans, full_t, full_cpu = sys_ckv._build_page_spans_and_mem_ids(book.pages)
    total_len = sys_ckv.sink_len + sum(r.valid_len for r in book.pages)
    cos_t, sin_t = sys_ckv._build_cos_sin_table(total_len)

    # 1. CacheBlend pipelined vs non-pipelined fused parity (< 1e-4 logits, exact first token)
    k_bf, v_bf, _ = sys_ckv.assemble_bf16_records(book.pages, skip_layer0=True)
    t_f, l_f, _, st_f = apply_cacheblend_fused_prefill(
        llm, full_t, q_ids, k_bf.clone(), v_bf.clone(), spans,
        cache_factory=sys_ckv._new_empty_cache, recompute_ratio=0.15, use_flex_attention=False, inplace=True,
    )
    t_p, l_p, _, st_p = apply_cacheblend_pipelined_prefill(
        llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, [r.bf16_kv for r in book.pages],  # type: ignore[misc]
        sys_ckv.unpacker, full_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t,
        out_dtype=sys_ckv.kv_dtype, cache_factory=sys_ckv._new_empty_cache, recompute_ratio=0.15, use_flex_attention=False,
    )
    assert t_f == t_p
    assert float((l_f - l_p).abs().max().item()) < 1e-4
    assert st_f["recomputed_tokens"] == st_p["recomputed_tokens"]

    # 2. Multi-stage Bridge-KV pipelined vs non-pipelined fused parity (< 1e-4 logits, exact first token)
    k4, v4, _ = sys_ckv.assemble_and_bridge_kv(book.pages, q_ids, enable_bridge=False)
    q_bge = router.encode_texts([q_txt], is_query=True)
    bge_k = sys_ckv._collect_page_bge_keys(book.pages)
    t_bf, l_bf, _, _ = apply_query_fused_bridge_and_prefill(
        llm, full_t, q_ids, k4.clone(), v4.clone(), spans,
        cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.15,
        full_mem_ids_cpu=full_cpu, page_bge_keys=bge_k, query_bge_emb=q_bge, use_flex_attention=False,
    )
    t_bp, l_bp, _, st_bp = apply_layer_pipelined_bridge_and_prefill(
        llm, sys_ckv.sink_k_pre, sys_ckv.sink_v, [r.packed_kv for r in book.pages],
        sys_ckv.unpacker, full_t, q_ids, spans, cos_table=cos_t, sin_table=sin_t,
        out_dtype=sys_ckv.kv_dtype, cache_factory=sys_ckv._new_empty_cache, bridge_ratio=0.15,
        full_mem_ids_cpu=full_cpu, page_bge_keys=bge_k, query_bge_emb=q_bge, use_triton=False, use_flex_attention=False,
    )
    assert t_bf == t_bp
    assert float((l_bf - l_bp).abs().max().item()) < 1e-4
    assert st_bp["pipeline_num_stages"] >= 2
