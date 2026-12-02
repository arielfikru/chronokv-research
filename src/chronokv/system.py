"""End-to-End ChronoKV System: Layer-Pipelined Sub-Byte Pre-RoPE KV Caching & Single-Pass Sparse Cross-Page Bridging."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import time
from typing import Any

import torch
import torch.nn as nn

from .baselines import apply_cacheblend_fused_prefill, apply_cacheblend_pipelined_prefill
from .bridge_kv import (
    StitchedPageSpan,
    _get_rotary_cos_sin,
    apply_layer_pipelined_bridge_and_prefill,
    apply_query_fused_bridge_and_prefill,
    apply_query_guided_bridge_kv,
)
from .config import BackboneSpec, ChronoKVConfig
from .kernels.triton_kivi_rope import AsyncLayerPipelinedUnpacker, assemble_bf16_pages
from .utils import encode_text, resolve_decoder_layers
from .quant_store import (
    BF16KVPage,
    BitPackedKVPage,
    PageRecord,
    build_bf16_page,
    build_bitpacked_page,
    build_prompt_framing,
    kivi_quantize_k_per_channel,
    kivi_quantize_v_per_token,
    sanitize_page_tokens,
)
from .router import BGE4SpanRouter


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def format_qa_prompt(
    question: str,
    prompt_family: str = "qwen3-chatml",
    *,
    include_bos: bool = True,
    extra_context_prefix: str = "",
) -> str:
    if "llama" in str(prompt_family).lower():
        bos = "<|begin_of_text|>" if include_bos else ""
        return (
            f"{bos}<|start_header_id|>user<|end_header_id|>\n\n"
            f"{extra_context_prefix}# Question:\n{question.strip()}\n"
            f"Answer concisely with only the exact answer."
            f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    return (
        f"<|im_start|>user\n{extra_context_prefix}# Question:\n{question.strip()}\n"
        f"Answer concisely with only the exact answer.<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def get_stop_token_ids(tokenizer: Any) -> set[int]:
    stops: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, (list, tuple, set)):
        stops.update(int(x) for x in eos if x is not None and int(x) >= 0)
    elif eos is not None and int(eos) >= 0:
        stops.add(int(eos))
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        for s in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
            try:
                tid = conv(s)
                if isinstance(tid, int) and tid >= 0:
                    stops.add(tid)
            except Exception:
                pass
    return stops


def load_frozen_backbone_from_spec(
    spec: BackboneSpec,
    device: torch.device | str = "cuda",
) -> tuple[nn.Module, Any, str]:
    """Load frozen BF16/FP16 LLM checkpoint from BackboneSpec with mirror fallback."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device)
    dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if dev.type == "cuda" else torch.float32)
    )
    last_err: Exception | None = None
    candidates = tuple(dict.fromkeys((spec.model_id, *spec.fallback_mirrors)))
    for model_id in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, trust_remote_code=True).to(dev)
            for p in llm.parameters():
                p.requires_grad_(False)
            llm.eval()
            if hasattr(llm, "config"):
                llm.config.use_cache = False
            return llm, tok, model_id
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load frozen backbone for {spec.key}: {last_err}") from last_err


class _FallbackDynamicCache:
    """Zero-dependency DynamicCache fallback when `transformers` is not installed in offline CPU test envs."""

    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor] = []
        self.value_cache: list[torch.Tensor] = []

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx < len(self.key_cache):
            return int(self.key_cache[layer_idx].shape[2])
        return 0

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(torch.empty(0, device=key_states.device, dtype=key_states.dtype))
            self.value_cache.append(torch.empty(0, device=value_states.device, dtype=value_states.dtype))
        if self.key_cache[layer_idx].numel() == 0:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat((self.key_cache[layer_idx], key_states), dim=2)
            self.value_cache[layer_idx] = torch.cat((self.value_cache[layer_idx], value_states), dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


@dataclass
class ChronoBook:
    """Mutable page-indexed Pre-RoPE KV store holding bit-packed pages + 4-span BGE routing keys."""

    pages: list[PageRecord] = field(default_factory=list)

    def bge_matrix(self, device: torch.device | None = None) -> torch.Tensor:
        if not self.pages:
            return torch.empty((1, 0, 4, 384))
        mat = torch.cat([p.bge_keys for p in self.pages], dim=1)
        return mat.to(device) if device is not None else mat


class ChronoKVSystem:
    """Unified ChronoKV Runtime (Frozen LLM Backbone)."""

    def __init__(
        self,
        llm: nn.Module,
        tokenizer: Any,
        router: BGE4SpanRouter,
        cfg: ChronoKVConfig,
        device: torch.device | str = "cpu",
    ) -> None:
        self.llm = llm
        self.tokenizer = tokenizer
        self.router = router
        self.cfg = cfg
        self.device = torch.device(device)
        self.framing = build_prompt_framing(cfg.prompt_family)

        self._logits_keep_kwarg: dict[str, int] = {}
        try:
            sig = inspect.signature(llm.forward).parameters
            if "logits_to_keep" in sig:
                self._logits_keep_kwarg = {"logits_to_keep": 1}
            elif "num_logits_to_keep" in sig:
                self._logits_keep_kwarg = {"num_logits_to_keep": 1}
        except (TypeError, ValueError):
            pass

        layers = resolve_decoder_layers(llm)
        self.num_layers = len(layers)
        a0 = layers[0].self_attn
        self.head_dim = int(getattr(a0, "head_dim", getattr(llm.config, "head_dim", 128)))
        self.num_kv_heads = int(getattr(llm.config, "num_key_value_heads", a0.k_proj.out_features // self.head_dim))
        self.kv_dtype = next(llm.parameters()).dtype

        self.unpacker = AsyncLayerPipelinedUnpacker(self.device, enable_async=cfg.async_h2d_pipeline)
        self._clause_delim_ids: set[int] = set()
        for ch in ("\n", ".", "!", "?", ";"):
            for tid in encode_text(ch, tokenizer):
                self._clause_delim_ids.add(int(tid))

        self.sink_ids: list[int] = [int(t) for t in encode_text(self.framing.sink_text, tokenizer)]
        self.sink_len = len(self.sink_ids)
        sink_raw = self._extract_stacked_prerope_kv(
            torch.tensor([self.sink_ids], dtype=torch.long, device=self.device)
        )
        self.sink_k_pre = sink_raw["k_pre"]
        self.sink_v = sink_raw["v"]

    def trainable_parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.llm.parameters() if p.requires_grad))

    @torch.no_grad()
    def _extract_stacked_prerope_kv(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        layers = resolve_decoder_layers(self.llm)
        num_layers = len(layers)
        bsz, seq_len = input_ids.shape
        assert bsz == 1
        pos_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)

        k_list: list[torch.Tensor] = [torch.empty(0)] * num_layers
        v_list: list[torch.Tensor] = [torch.empty(0)] * num_layers
        handles: list[Any] = []

        for l_idx, layer in enumerate(layers):
            h_dim = self.head_dim
            n_kv = self.num_kv_heads

            def _mk_hook(idx: int, dec_l: nn.Module, hd: int, nkv: int):
                def _hk(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
                    hs = args[0] if args else kwargs["hidden_states"]
                    hn = dec_l.input_layernorm(hs)
                    a = dec_l.self_attn
                    k = a.k_proj(hn).view(1, seq_len, nkv, hd)
                    if getattr(a, "k_norm", None) is not None:
                        k = a.k_norm(k)
                    k_list[idx] = k.transpose(1, 2)[0].detach()
                    v_list[idx] = a.v_proj(hn).view(1, seq_len, nkv, hd).transpose(1, 2)[0].detach()

                return _hk

            handles.append(layer.register_forward_pre_hook(_mk_hook(l_idx, layer, h_dim, n_kv), with_kwargs=True))

        try:
            _ = self.llm(input_ids=input_ids, position_ids=pos_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        return {"k_pre": torch.stack(k_list, dim=0), "v": torch.stack(v_list, dim=0)}

    @torch.no_grad()
    def encode_page_record(
        self,
        page_token_ids: list[int],
        *,
        page_id: int = 0,
        version_id: int = 0,
        arrival_ts: tuple[int, int] = (0, 0),
        bge_keys: torch.Tensor | None = None,
        stage_on_cpu: bool = True,
        store_bf16: bool = False,
    ) -> tuple[PageRecord, dict[str, float]]:
        valid_ids = sanitize_page_tokens(page_token_ids, self.tokenizer, max_len=self.cfg.page_size, ensure_sep=True)
        full_t = torch.tensor([self.sink_ids + valid_ids], dtype=torch.long, device=self.device)

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        raw = self._extract_stacked_prerope_kv(full_t)
        _sync_cuda(self.device)
        t1 = time.perf_counter()

        k_slice = raw["k_pre"][:, :, self.sink_len :, :].contiguous()
        v_slice = raw["v"][:, :, self.sink_len :, :].contiguous()
        k_q = kivi_quantize_k_per_channel(k_slice, bits=self.cfg.k_bits, group_size=self.cfg.g_k)
        v_q = kivi_quantize_v_per_token(v_slice, bits=self.cfg.v_bits, group_size=self.cfg.g_v)
        bp = build_bitpacked_page(
            k_q,
            v_q,
            valid_ids,
            stage_on_cpu=stage_on_cpu,
            pin_memory=(stage_on_cpu and self.cfg.pin_host_memory),
        )
        _sync_cuda(self.device)
        t2 = time.perf_counter()

        bf16_pg: BF16KVPage | None = None
        if store_bf16:
            bf16_pg = build_bf16_page(
                k_slice,
                v_slice,
                valid_ids,
                stage_on_cpu=stage_on_cpu,
                pin_memory=(stage_on_cpu and self.cfg.pin_host_memory),
            )

        bge_ms = 0.0
        if bge_keys is None:
            tb0 = time.perf_counter()
            txt = self.tokenizer.decode(valid_ids, skip_special_tokens=True)
            bge_keys = self.router.encode_book_pages([txt])
            _sync_cuda(self.device)
            bge_ms = (time.perf_counter() - tb0) * 1000.0

        rec = PageRecord(
            page_id=page_id,
            packed_kv=bp,
            bge_keys=bge_keys,
            version_id=version_id,
            arrival_ts=arrival_ts,
            bf16_kv=bf16_pg,
        )
        return rec, {
            "page_prefill_ms": round((t1 - t0) * 1000.0, 3),
            "quant_pack_ms": round((t2 - t1) * 1000.0, 3),
            "bge_reindex_ms": round(bge_ms, 3),
            "total_ingest_ms": round((t2 - t0) * 1000.0 + bge_ms, 3),
        }

    @torch.no_grad()
    def encode_book(
        self,
        pages_token_ids: list[list[int]],
        *,
        arrival_timestamps: list[tuple[int, int]] | None = None,
        stage_on_cpu: bool = True,
        store_bf16: bool = False,
    ) -> ChronoBook:
        clean_pages = [
            sanitize_page_tokens(p, self.tokenizer, max_len=self.cfg.page_size, ensure_sep=True)
            for p in pages_token_ids
        ]
        txts = [self.tokenizer.decode(p, skip_special_tokens=True) for p in clean_pages]
        bge_all = self.router.encode_book_pages(txts) if clean_pages else torch.empty((1, 0, 4, 384))
        records: list[PageRecord] = []
        for idx, c_ids in enumerate(clean_pages):
            ts = arrival_timestamps[idx] if arrival_timestamps is not None else (idx, 0)
            rec, _ = self.encode_page_record(
                c_ids,
                page_id=idx,
                version_id=0,
                arrival_ts=ts,
                bge_keys=bge_all[:, idx : idx + 1],
                stage_on_cpu=stage_on_cpu,
                store_bf16=store_bf16,
            )
            records.append(rec)
        return ChronoBook(pages=records)

    @torch.no_grad()
    def update_page(
        self,
        book: ChronoBook,
        page_idx: int,
        new_page_token_ids: list[int],
        *,
        mutated_local_range: tuple[int, int] | None = None,
        stage_on_cpu: bool = True,
        store_bf16: bool = False,
    ) -> dict[str, float]:
        """Deterministic O(1) single-page invalidation & re-encoding without invalidating any other cached page."""
        old_rec = book.pages[int(page_idx)]
        new_rec, stats = self.encode_page_record(
            new_page_token_ids,
            page_id=old_rec.page_id,
            version_id=old_rec.version_id + 1,
            arrival_ts=(old_rec.arrival_ts[0], old_rec.arrival_ts[1] + 1),
            stage_on_cpu=stage_on_cpu,
            store_bf16=store_bf16,
        )
        if mutated_local_range is not None:
            new_rec.mutated_span_ranges = [mutated_local_range]
        else:
            # Automatically detect differing local token span between old and new page versions
            old_ids = old_rec.token_ids
            new_ids = new_rec.token_ids
            lo = 0
            while lo < min(len(old_ids), len(new_ids)) and old_ids[lo] == new_ids[lo]:
                lo += 1
            hi = len(new_ids)
            o_hi = len(old_ids)
            while hi > lo and o_hi > lo and old_ids[o_hi - 1] == new_ids[hi - 1]:
                hi -= 1
                o_hi -= 1
            if hi > lo:
                new_rec.mutated_span_ranges = [(lo, hi)]
        book.pages[int(page_idx)] = new_rec
        return {
            **stats,
            "total_update_ms": stats["total_ingest_ms"],
            "new_version_id": float(new_rec.version_id),
        }

    def _build_cos_sin_table(self, total_len: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        pos_2d = torch.arange(total_len, device=self.device, dtype=torch.long).unsqueeze(0)
        cs = _get_rotary_cos_sin(self.llm, self.sink_k_pre[0:1], pos_2d)
        if cs is None:
            return None, None
        return cs[0][0].contiguous(), cs[1][0].contiguous()

    @staticmethod
    def _new_empty_cache() -> Any:
        try:
            from transformers.cache_utils import DynamicCache

            return DynamicCache()
        except ImportError:
            return _FallbackDynamicCache()

    @staticmethod
    def _build_dynamic_cache(k_rot: torch.Tensor, v_cat: torch.Tensor) -> Any:
        cache = ChronoKVSystem._new_empty_cache()
        for l_idx in range(int(k_rot.shape[0])):
            cache.update(k_rot[l_idx : l_idx + 1].contiguous(), v_cat[l_idx : l_idx + 1].contiguous(), l_idx)
        return cache

    def build_closed_query_prompt(self, question: str, *, history_prefix: str = "") -> str:
        return self.framing.close_system_prefix + format_qa_prompt(
            question,
            prompt_family=self.cfg.prompt_family,
            include_bos=False,
            extra_context_prefix=history_prefix,
        )

    def build_full_raw_prompt_ids(
        self,
        selected_records: list[PageRecord],
        question: str,
        *,
        history_prefix: str = "",
    ) -> list[int]:
        seq = list(self.sink_ids)
        for rec in selected_records:
            seq.extend(rec.token_ids)
        seq.extend(encode_text(self.build_closed_query_prompt(question, history_prefix=history_prefix), self.tokenizer))
        return seq

    def _build_page_spans_and_mem_ids(
        self, selected_records: list[PageRecord]
    ) -> tuple[list[StitchedPageSpan], torch.Tensor, list[int]]:
        page_spans: list[StitchedPageSpan] = []
        full_mem_ids: list[int] = list(self.sink_ids)
        cursor = self.sink_len
        for idx, rec in enumerate(selected_records):
            vlen = rec.valid_len
            page_spans.append(
                StitchedPageSpan(
                    page_order_idx=idx,
                    start_idx=cursor,
                    end_idx=cursor + vlen,
                    mutated_local_ranges=tuple(rec.mutated_span_ranges),
                )
            )
            full_mem_ids.extend(rec.token_ids)
            cursor += vlen
        return page_spans, torch.tensor([full_mem_ids], dtype=torch.long, device=self.device), full_mem_ids

    def _collect_page_bge_keys(self, selected_records: list[PageRecord]) -> torch.Tensor | None:
        if not selected_records:
            return None
        return torch.cat([r.bge_keys for r in selected_records], dim=1)  # [1, k, 4, D]

    @torch.no_grad()
    def assemble_bf16_records(
        self, selected_records: list[PageRecord], *, skip_layer0: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Assemble native unquantized BF16 Pre-RoPE pages for fair Native-BF16 CacheBlend / EPIC controls."""
        bf_pages = [r.bf16_kv for r in selected_records]
        if any(p is None for p in bf_pages):
            raise ValueError("Selected PageRecords were not encoded with store_bf16=True.")
        total_len = self.sink_len + sum(r.valid_len for r in selected_records)
        cos_t, sin_t = self._build_cos_sin_table(total_len)
        return assemble_bf16_pages(
            self.sink_k_pre,
            self.sink_v,
            bf_pages,  # type: ignore[arg-type]
            cos_table=cos_t,
            sin_table=sin_t,
            out_dtype=self.kv_dtype,
            device=self.device,
            skip_layer0=skip_layer0,
        )

    @torch.no_grad()
    def assemble_and_bridge_kv(
        self,
        selected_records: list[PageRecord],
        query_token_ids: torch.Tensor,
        *,
        enable_bridge: bool | None = None,
        bridge_ratio: float | None = None,
        question_text: str = "",
        query_bge_emb: torch.Tensor | None = None,
        selection_mode: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Assemble bit-packed pages via fused Triton/PyTorch unpack+RoPE, then optionally apply Bridge-KV."""
        total_len = self.sink_len + sum(r.valid_len for r in selected_records)
        cos_t, sin_t = self._build_cos_sin_table(total_len)

        k_rot, v_cat, asm_stats = self.unpacker.assemble(
            self.sink_k_pre,
            self.sink_v,
            [r.packed_kv for r in selected_records],
            cos_table=cos_t,
            sin_table=sin_t,
            out_dtype=self.kv_dtype,
            use_triton=self.cfg.use_triton_kernel,
        )

        use_br = self.cfg.enable_bridge_kv if enable_bridge is None else bool(enable_bridge)
        rho = self.cfg.bridge_ratio if bridge_ratio is None else float(bridge_ratio)

        if not use_br or len(selected_records) <= 1 or rho <= 0.0:
            return k_rot, v_cat, {
                **asm_stats,
                "bridge_tokens": 0,
                "bridge_effective_ratio": 0.0,
                "bridge_ms": 0.0,
            }

        page_spans, full_mem_t, full_mem_cpu = self._build_page_spans_and_mem_ids(selected_records)
        q_content_t: torch.Tensor | None = None
        if question_text.strip():
            qc_ids = encode_text(question_text.strip(), self.tokenizer)
            if qc_ids:
                q_content_t = torch.tensor([qc_ids], dtype=torch.long, device=self.device)
        if query_bge_emb is None and question_text.strip():
            query_bge_emb = self.router.encode_texts([question_text.strip()], is_query=True)

        k_bridged, v_bridged, br_stats = apply_query_guided_bridge_kv(
            self.llm,
            full_mem_t,
            query_token_ids,
            k_rot,
            v_cat,
            page_spans,
            bridge_ratio=rho,
            min_tokens=self.cfg.bridge_min_tokens,
            max_tokens=(self.cfg.bridge_max_tokens if self.cfg.bridge_max_tokens > 0 else None),
            anchor_bonus=self.cfg.bridge_anchor_bonus,
            bge_span_weight=self.cfg.bridge_bge_span_weight,
            full_mem_ids_cpu=full_mem_cpu,
            query_content_token_ids=q_content_t,
            delimiter_token_ids=self._clause_delim_ids,
            page_bge_keys=self._collect_page_bge_keys(selected_records),
            query_bge_emb=query_bge_emb,
            selection_mode=selection_mode or self.cfg.bridge_selection_mode,
            use_flex_attention=self.cfg.use_flex_attention,
        )
        return k_bridged, v_bridged, {**asm_stats, **br_stats}

    def _greedy_decode_from_cache(
        self,
        first_tok: int,
        cache: Any,
        start_pos: int,
        *,
        max_new_tokens: int,
        ignore_eos: bool,
    ) -> tuple[str, int]:
        stops = set() if ignore_eos else get_stop_token_ids(self.tokenizer)
        nxt = int(first_tok)
        gen_ids: list[int] = []
        cur_pos = int(start_pos)
        for _ in range(int(max_new_tokens)):
            if (not ignore_eos) and (nxt in stops):
                break
            gen_ids.append(nxt)
            if len(gen_ids) >= int(max_new_tokens):
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            pos_s = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
            cpos_s = torch.tensor([cur_pos], dtype=torch.long, device=self.device)
            out = self.llm(
                input_ids=nxt_t,
                position_ids=pos_s,
                cache_position=cpos_s,
                past_key_values=cache,
                use_cache=True,
                **self._logits_keep_kwarg,
            )
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax(dim=-1).item())
            cur_pos += 1
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), len(gen_ids)

    @torch.no_grad()
    def query_book(
        self,
        book: ChronoBook,
        question: str,
        *,
        k_retrieve: int = 4,
        explicit_page_indices: list[int] | None = None,
        order_by_arrival_ts: bool = True,
        max_new_tokens: int = 24,
        ignore_eos: bool = False,
        enable_bridge: bool | None = None,
        bridge_ratio: float | None = None,
        selection_mode: str | None = None,
        use_layer_pipelining: bool | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Route top-k pages (caching query BGE embedding for zero-cost span bridging!), run pipelined Bridge-KV, and decode."""
        _sync_cuda(self.device)
        t_route0 = time.perf_counter()
        q_bge = self.router.encode_texts([question.strip()], is_query=True)

        if explicit_page_indices is not None:
            sel_idxs = list(explicit_page_indices)
        else:
            bge_mat = book.bge_matrix(self.device)
            scores = self.router.score_book(q_bge.to(self.device), bge_mat)[0]
            k_eff = min(int(k_retrieve), len(book.pages))
            sel_idxs = [int(i) for i in torch.topk(scores, k=k_eff, largest=True).indices.tolist()]
            if order_by_arrival_ts:
                sel_idxs = sorted(sel_idxs, key=lambda i: book.pages[i].arrival_ts)

        selected_records = [book.pages[i] for i in sel_idxs]
        _sync_cuda(self.device)
        route_ms = (time.perf_counter() - t_route0) * 1000.0

        q_prompt = self.build_closed_query_prompt(question)
        q_ids = torch.tensor([encode_text(q_prompt, self.tokenizer)], dtype=torch.long, device=self.device)

        use_br = self.cfg.enable_bridge_kv if enable_bridge is None else bool(enable_bridge)
        rho = (self.cfg.bridge_ratio if bridge_ratio is None else float(bridge_ratio)) if use_br else 0.0
        do_pipe = self.cfg.enable_layer_pipelining if use_layer_pipelining is None else bool(use_layer_pipelining)

        if do_pipe:
            pred, dec_stats = self.decode_with_layer_pipelined_bridge(
                selected_records,
                q_ids,
                question_text=question,
                query_bge_emb=q_bge,
                bridge_ratio=rho,
                selection_mode=selection_mode or self.cfg.bridge_selection_mode,
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
            )
            return pred, {
                "selected_page_ids": [r.page_id for r in selected_records],
                "route_ms": round(route_ms, 3),
                **dec_stats,
                "post_route_ttft_ms": dec_stats["e2e_pipelined_ttft_ms"],
                "total_gen_ms": dec_stats["decode_total_ms"],
            }

        k_mem, v_mem, asm_stats = self.assemble_and_bridge_kv(selected_records, q_ids, enable_bridge=False)
        pred, dec_stats = self.decode_with_query_fused_bridge(
            selected_records,
            k_mem,
            v_mem,
            q_ids,
            question_text=question,
            query_bge_emb=q_bge,
            bridge_ratio=rho,
            selection_mode=selection_mode or self.cfg.bridge_selection_mode,
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
            inplace=True,
        )
        post_route_ttft = asm_stats["total_assemble_ms"] + float(dec_stats["fused_bridge_prefill_ms"])
        return pred, {
            "selected_page_ids": [r.page_id for r in selected_records],
            "route_ms": round(route_ms, 3),
            **asm_stats,
            **dec_stats,
            "post_route_ttft_ms": round(post_route_ttft, 3),
            "total_gen_ms": round(asm_stats["total_assemble_ms"] + float(dec_stats["decode_total_ms"]), 3),
        }

    @torch.no_grad()
    def decode_from_assembled_kv(
        self,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        q_ids: torch.Tensor,
        *,
        max_new_tokens: int = 24,
        ignore_eos: bool = False,
        use_single_pass_engine: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """Greedy decode over assembled `[L, H_kv, T_mem, D]` KV using the identical single-pass lean engine (`M=0`)."""
        t_mem = int(k_mem.shape[2])
        t_q = int(q_ids.shape[1])

        if use_single_pass_engine:
            _sync_cuda(self.device)
            t_all0 = time.perf_counter()
            dummy_mem = torch.empty((1, 0), dtype=torch.long, device=self.device)
            first_tok, _logits, cache, br_stats = apply_query_fused_bridge_and_prefill(
                self.llm,
                dummy_mem,
                q_ids,
                k_mem,
                v_mem,
                [],
                cache_factory=self._new_empty_cache,
                bridge_ratio=0.0,
                use_flex_attention=self.cfg.use_flex_attention,
                inplace=True,
            )
            pred, n_gen = self._greedy_decode_from_cache(
                first_tok, cache, t_mem + t_q, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
            )
            _sync_cuda(self.device)
            decode_total_ms = (time.perf_counter() - t_all0) * 1000.0
            return pred, {
                "query_prefill_ms": br_stats["fused_bridge_prefill_ms"],
                "fused_bridge_prefill_ms": br_stats["fused_bridge_prefill_ms"],
                "decode_total_ms": round(decode_total_ms, 3),
                "first_token_id": first_tok,
                "n_gen_tokens": n_gen,
                "used_flex_attention": br_stats["used_flex_attention"],
            }

        # Optional legacy HF DynamicCache path (only for explicit parity verification)
        _sync_cuda(self.device)
        tq0 = time.perf_counter()
        cache = self._build_dynamic_cache(k_mem, v_mem)
        pos_q = torch.arange(t_mem, t_mem + t_q, device=self.device, dtype=torch.long).unsqueeze(0)
        cpos_q = torch.arange(t_mem, t_mem + t_q, device=self.device, dtype=torch.long)
        out = self.llm(
            input_ids=q_ids,
            position_ids=pos_q,
            cache_position=cpos_q,
            past_key_values=cache,
            use_cache=True,
            **self._logits_keep_kwarg,
        )
        _sync_cuda(self.device)
        q_prefill_ms = (time.perf_counter() - tq0) * 1000.0
        first_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        pred, n_gen = self._greedy_decode_from_cache(
            first_tok, out.past_key_values, t_mem + t_q, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
        )
        _sync_cuda(self.device)
        return pred, {
            "query_prefill_ms": round(q_prefill_ms, 3),
            "decode_total_ms": round((time.perf_counter() - tq0) * 1000.0, 3),
            "first_token_id": first_tok,
            "n_gen_tokens": n_gen,
        }

    @torch.no_grad()
    def decode_with_query_fused_bridge(
        self,
        selected_records: list[PageRecord],
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        q_ids: torch.Tensor,
        *,
        question_text: str = "",
        query_bge_emb: torch.Tensor | None = None,
        bridge_ratio: float | None = None,
        selection_mode: str = "dual",
        max_new_tokens: int = 24,
        ignore_eos: bool = False,
        inplace: bool = True,
        use_flex_attention: bool | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Single-Pass Query-Fused `Bridge-KV` (also executes `Static 4K2V` when `bridge_ratio=0.0`) + greedy decode."""
        rho = self.cfg.bridge_ratio if bridge_ratio is None else float(bridge_ratio)
        eff_rho = rho if len(selected_records) > 1 else 0.0
        page_spans, full_mem_t, full_mem_cpu = self._build_page_spans_and_mem_ids(selected_records)

        q_content_t: torch.Tensor | None = None
        if eff_rho > 0.0 and question_text.strip():
            qc_ids = encode_text(question_text.strip(), self.tokenizer)
            if qc_ids:
                q_content_t = torch.tensor([qc_ids], dtype=torch.long, device=self.device)
        if eff_rho > 0.0 and query_bge_emb is None and question_text.strip() and selection_mode in ("dual", "query_only", "semantic_only"):
            query_bge_emb = self.router.encode_texts([question_text.strip()], is_query=True)

        use_flex = self.cfg.use_flex_attention if use_flex_attention is None else bool(use_flex_attention)
        _sync_cuda(self.device)
        t_all0 = time.perf_counter()
        first_tok, _logits, cache, br_stats = apply_query_fused_bridge_and_prefill(
            self.llm,
            full_mem_t,
            q_ids,
            k_mem,
            v_mem,
            page_spans,
            cache_factory=self._new_empty_cache,
            bridge_ratio=eff_rho,
            min_tokens=self.cfg.bridge_min_tokens,
            max_tokens=(self.cfg.bridge_max_tokens if self.cfg.bridge_max_tokens > 0 else None),
            anchor_bonus=self.cfg.bridge_anchor_bonus,
            bge_span_weight=self.cfg.bridge_bge_span_weight,
            full_mem_ids_cpu=full_mem_cpu,
            query_content_token_ids=q_content_t,
            delimiter_token_ids=self._clause_delim_ids,
            page_bge_keys=self._collect_page_bge_keys(selected_records) if eff_rho > 0.0 else None,
            query_bge_emb=query_bge_emb if eff_rho > 0.0 else None,
            selection_mode=selection_mode,
            use_flex_attention=use_flex,
            inplace=inplace,
        )

        t_mem = int(k_mem.shape[2])
        t_q = int(q_ids.shape[1])
        pred, n_gen = self._greedy_decode_from_cache(
            first_tok, cache, t_mem + t_q, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
        )
        _sync_cuda(self.device)
        decode_total_ms = (time.perf_counter() - t_all0) * 1000.0
        return pred, {
            **br_stats,
            "query_prefill_ms": br_stats["fused_bridge_prefill_ms"],
            "decode_total_ms": round(decode_total_ms, 3),
            "first_token_id": first_tok,
            "n_gen_tokens": n_gen,
        }

    @torch.no_grad()
    def decode_with_layer_pipelined_bridge(
        self,
        selected_records: list[PageRecord],
        q_ids: torch.Tensor,
        *,
        question_text: str = "",
        query_bge_emb: torch.Tensor | None = None,
        bridge_ratio: float | None = None,
        selection_mode: str = "dual",
        max_new_tokens: int = 24,
        ignore_eos: bool = False,
        use_bf16_pages: bool = False,
        use_flex_attention: bool | None = None,
        populate_cache: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """End-to-End Multi-Stage Layer-Range Pipelined H2D + Triton Unpack + Single-Pass Bridge-KV + Decode."""
        rho = self.cfg.bridge_ratio if bridge_ratio is None else float(bridge_ratio)
        eff_rho = rho if len(selected_records) > 1 else 0.0
        page_spans, full_mem_t, full_mem_cpu = self._build_page_spans_and_mem_ids(selected_records)

        q_content_t: torch.Tensor | None = None
        if eff_rho > 0.0 and question_text.strip():
            qc_ids = encode_text(question_text.strip(), self.tokenizer)
            if qc_ids:
                q_content_t = torch.tensor([qc_ids], dtype=torch.long, device=self.device)
        if eff_rho > 0.0 and query_bge_emb is None and question_text.strip() and selection_mode in ("dual", "query_only", "semantic_only"):
            query_bge_emb = self.router.encode_texts([question_text.strip()], is_query=True)

        total_len = self.sink_len + sum(r.valid_len for r in selected_records)
        cos_t, sin_t = self._build_cos_sin_table(total_len)
        use_flex = self.cfg.use_flex_attention if use_flex_attention is None else bool(use_flex_attention)

        if use_bf16_pages:
            pages_arg: list[BitPackedKVPage] | list[BF16KVPage] = [r.bf16_kv for r in selected_records]  # type: ignore[misc]
            if any(p is None for p in pages_arg):
                raise ValueError("Selected PageRecords were not encoded with store_bf16=True.")
        else:
            pages_arg = [r.packed_kv for r in selected_records]

        _sync_cuda(self.device)
        t_all0 = time.perf_counter()
        first_tok, _logits, cache, pipe_stats = apply_layer_pipelined_bridge_and_prefill(
            self.llm,
            self.sink_k_pre,
            self.sink_v,
            pages_arg,
            self.unpacker,
            full_mem_t,
            q_ids,
            page_spans,
            cos_table=cos_t,
            sin_table=sin_t,
            out_dtype=self.kv_dtype,
            cache_factory=self._new_empty_cache,
            bridge_ratio=eff_rho,
            min_tokens=self.cfg.bridge_min_tokens,
            max_tokens=(self.cfg.bridge_max_tokens if self.cfg.bridge_max_tokens > 0 else None),
            anchor_bonus=self.cfg.bridge_anchor_bonus,
            bge_span_weight=self.cfg.bridge_bge_span_weight,
            full_mem_ids_cpu=full_mem_cpu,
            query_content_token_ids=q_content_t,
            delimiter_token_ids=self._clause_delim_ids,
            page_bge_keys=self._collect_page_bge_keys(selected_records) if eff_rho > 0.0 else None,
            query_bge_emb=query_bge_emb if eff_rho > 0.0 else None,
            selection_mode=selection_mode,
            use_triton=self.cfg.use_triton_kernel,
            use_flex_attention=use_flex,
            populate_cache=populate_cache,
        )

        if populate_cache and cache is not None and max_new_tokens > 0:
            t_q = int(q_ids.shape[1])
            pred, n_gen = self._greedy_decode_from_cache(
                first_tok, cache, total_len + t_q, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
            )
        else:
            pred = self.tokenizer.decode([first_tok], skip_special_tokens=True).strip()
            n_gen = 1

        _sync_cuda(self.device)
        decode_total_ms = (time.perf_counter() - t_all0) * 1000.0
        return pred, {
            **pipe_stats,
            "query_prefill_ms": pipe_stats["e2e_pipelined_ttft_ms"],
            "decode_total_ms": round(decode_total_ms, 3),
            "first_token_id": first_tok,
            "n_gen_tokens": n_gen,
        }

    @torch.no_grad()
    def decode_with_cacheblend_fused(
        self,
        selected_records: list[PageRecord],
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        q_ids: torch.Tensor,
        *,
        recompute_ratio: float = 0.15,
        max_new_tokens: int = 24,
        ignore_eos: bool = False,
        inplace: bool = True,
        use_flex_attention: bool | None = None,
        populate_cache: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """Fair Single-Pass Query-Fused `CacheBlend` baseline + greedy decode (supports both 4K2V and Native BF16)."""
        if len(selected_records) <= 1 or recompute_ratio <= 0.0:
            pred, st = self.decode_from_assembled_kv(
                k_mem, v_mem, q_ids, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
            )
            return pred, {
                **st,
                "recomputed_tokens": 0,
                "recompute_effective_ratio": 0.0,
                "fused_cacheblend_prefill_ms": st["query_prefill_ms"],
                "cacheblend_ms": st["query_prefill_ms"],
            }

        page_spans, full_mem_t, _ = self._build_page_spans_and_mem_ids(selected_records)
        use_flex = self.cfg.use_flex_attention if use_flex_attention is None else bool(use_flex_attention)
        _sync_cuda(self.device)
        t_all0 = time.perf_counter()
        first_tok, _logits, cache, cb_stats = apply_cacheblend_fused_prefill(
            self.llm,
            full_mem_t,
            q_ids,
            k_mem,
            v_mem,
            page_spans,
            cache_factory=self._new_empty_cache,
            recompute_ratio=recompute_ratio,
            use_flex_attention=use_flex,
            inplace=inplace,
            populate_cache=populate_cache,
        )

        if populate_cache and cache is not None and max_new_tokens > 0:
            t_mem = int(k_mem.shape[2])
            t_q = int(q_ids.shape[1])
            pred, n_gen = self._greedy_decode_from_cache(
                first_tok, cache, t_mem + t_q, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
            )
        else:
            pred = self.tokenizer.decode([first_tok], skip_special_tokens=True).strip()
            n_gen = 1
        _sync_cuda(self.device)
        decode_total_ms = (time.perf_counter() - t_all0) * 1000.0
        return pred, {
            **cb_stats,
            "query_prefill_ms": cb_stats["fused_cacheblend_prefill_ms"],
            "decode_total_ms": round(decode_total_ms, 3),
            "first_token_id": first_tok,
            "n_gen_tokens": n_gen,
        }

    @torch.no_grad()
    def decode_with_cacheblend_pipelined(
        self,
        selected_records: list[PageRecord],
        q_ids: torch.Tensor,
        *,
        recompute_ratio: float = 0.15,
        max_new_tokens: int = 24,
        ignore_eos: bool = False,
        use_flex_attention: bool | None = None,
        populate_cache: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """True Layer-by-Layer Loading-Recomputation Pipelined Native BF16 CacheBlend (EuroSys '25) + greedy decode."""
        bf16_pages: list[BF16KVPage] = [r.bf16_kv for r in selected_records]  # type: ignore[misc]
        if any(p is None for p in bf16_pages):
            raise ValueError("Selected PageRecords were not encoded with store_bf16=True.")
        page_spans, full_mem_t, _ = self._build_page_spans_and_mem_ids(selected_records)
        total_len = self.sink_len + sum(r.valid_len for r in selected_records)
        cos_t, sin_t = self._build_cos_sin_table(total_len)
        use_flex = self.cfg.use_flex_attention if use_flex_attention is None else bool(use_flex_attention)

        _sync_cuda(self.device)
        t_all0 = time.perf_counter()
        first_tok, _logits, cache, cb_stats = apply_cacheblend_pipelined_prefill(
            self.llm,
            self.sink_k_pre,
            self.sink_v,
            bf16_pages,
            self.unpacker,
            full_mem_t,
            q_ids,
            page_spans,
            cos_table=cos_t,
            sin_table=sin_t,
            out_dtype=self.kv_dtype,
            cache_factory=self._new_empty_cache,
            recompute_ratio=recompute_ratio,
            use_flex_attention=use_flex,
            populate_cache=populate_cache,
        )

        if populate_cache and cache is not None and max_new_tokens > 0:
            t_q = int(q_ids.shape[1])
            pred, n_gen = self._greedy_decode_from_cache(
                first_tok, cache, total_len + t_q, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
            )
        else:
            pred = self.tokenizer.decode([first_tok], skip_special_tokens=True).strip()
            n_gen = 1
        _sync_cuda(self.device)
        decode_total_ms = (time.perf_counter() - t_all0) * 1000.0
        return pred, {
            **cb_stats,
            "query_prefill_ms": cb_stats["e2e_cacheblend_pipelined_ms"],
            "decode_total_ms": round(decode_total_ms, 3),
            "first_token_id": first_tok,
            "n_gen_tokens": n_gen,
        }

    @torch.no_grad()
    def generate_raw_text(
        self,
        selected_page_token_ids: list[list[int]],
        question: str,
        *,
        history_prefix: str = "",
        max_new_tokens: int = 24,
        ignore_eos: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Matched Raw-Text baseline with 100% syntactically identical [SINK | Pages | ClosedQuery] framing."""
        seq = list(self.sink_ids)
        for p_ids in selected_page_token_ids:
            seq.extend(sanitize_page_tokens(p_ids, self.tokenizer, max_len=self.cfg.page_size, ensure_sep=True))
        seq.extend(encode_text(self.build_closed_query_prompt(question, history_prefix=history_prefix), self.tokenizer))
        q_ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        stops = set() if ignore_eos else get_stop_token_ids(self.tokenizer)

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        out = self.llm(input_ids=q_ids, use_cache=True, **self._logits_keep_kwarg)
        _sync_cuda(self.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax(dim=-1).item())
        first_tok = nxt
        gen_ids: list[int] = []
        for _ in range(int(max_new_tokens)):
            if (not ignore_eos) and (nxt in stops):
                break
            gen_ids.append(nxt)
            if len(gen_ids) >= int(max_new_tokens):
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            out = self.llm(input_ids=nxt_t, past_key_values=cache, use_cache=True, **self._logits_keep_kwarg)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax(dim=-1).item())

        _sync_cuda(self.device)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        pred = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return pred, {
            "ttft_ms": round(ttft_ms, 3),
            "total_gen_ms": round(tot_ms, 3),
            "first_token_id": first_tok,
            "n_gen_tokens": len(gen_ids),
        }
