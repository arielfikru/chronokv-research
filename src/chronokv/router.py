"""Frozen BAAI/bge-small-en-v1.5 4-Span BF16 Router (3 KiB/page) with deterministic offline mock."""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn.functional as F


class BGE4SpanRouter:
    """Frozen BGE-small 4-span BF16 page router (4 * 384 * 2 B = 3 KiB/page)."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: torch.device | str = "cpu",
        *,
        is_mock: bool = False,
        num_spans: int = 4,
    ) -> None:
        self.model_name = str(model_name)
        self.device = torch.device(device)
        self.is_mock = bool(is_mock)
        self.num_spans = max(1, int(num_spans))
        self.dim = 384

        if self.is_mock:
            self.tokenizer = None
            self.model = None
        else:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            dtype = (
                torch.bfloat16
                if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
                else (torch.float16 if self.device.type == "cuda" else torch.float32)
            )
            self.model = AutoModel.from_pretrained(self.model_name, torch_dtype=dtype).to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.dim = int(getattr(self.model.config, "hidden_size", 384))

    def _mock_embed(self, texts: list[str]) -> torch.Tensor:
        out = torch.zeros((len(texts), self.dim), dtype=torch.float32, device=self.device)
        for i, txt in enumerate(texts):
            clean_t = txt[len(self.QUERY_PREFIX) :] if txt.startswith(self.QUERY_PREFIX) else txt
            toks = re.findall(r"[a-z0-9_]+", clean_t.lower())
            if not toks:
                out[i, 0] = 1.0
                continue
            for t in toks:
                h1 = sum((k + 1) * ord(ch) for k, ch in enumerate(t)) % self.dim
                out[i, h1] += 1.0
                if len(t) >= 3:
                    for j in range(len(t) - 2):
                        tri = t[j : j + 3]
                        h2 = (ord(tri[0]) * 131 + ord(tri[1]) * 17 + ord(tri[2])) % self.dim
                        out[i, h2] += 0.5
        return F.normalize(out, dim=-1)

    @torch.no_grad()
    def encode_texts(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 64,
        max_length: int = 256,
    ) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim), dtype=torch.float32, device=self.device)
        prefixed = [f"{self.QUERY_PREFIX}{t.strip()}" if is_query else t.strip() for t in texts]
        if self.is_mock or self.model is None or self.tokenizer is None:
            return self._mock_embed(prefixed)

        outs: list[torch.Tensor] = []
        for s in range(0, len(prefixed), batch_size):
            batch = prefixed[s : s + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            res = self.model(**enc)
            cls_emb = res.last_hidden_state[:, 0].float()
            outs.append(F.normalize(cls_emb, p=2, dim=-1))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def encode_book_pages(
        self,
        page_texts: list[str],
        *,
        num_spans: int | None = None,
        batch_size: int = 128,
        store_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Encode P page texts into [1, P, S, 384] normalized keys (BF16 = 3 KiB/page at S=4)."""
        spans = self.num_spans if num_spans is None else max(1, int(num_spans))
        span_texts: list[str] = []
        num_p = len(page_texts)
        for txt in page_texts:
            words = txt.split()
            if len(words) < spans:
                for _ in range(spans):
                    span_texts.append(txt or ".")
            else:
                for sp_i in range(spans):
                    st = (sp_i * len(words)) // spans
                    en = max(st + 1, ((sp_i + 1) * len(words)) // spans)
                    span_texts.append(" ".join(words[st:en]))
        vecs = self.encode_texts(span_texts, is_query=False, batch_size=batch_size, max_length=160)
        return vecs.view(1, num_p, spans, self.dim).to(store_dtype)

    @staticmethod
    def max_span_similarity(page_a_spans: torch.Tensor, page_b_spans: torch.Tensor) -> tuple[int, float]:
        """Compute max span-to-span cosine similarity between [S, D] and [M, S, D] candidate pages."""
        a = F.normalize(page_a_spans.float(), dim=-1)  # [S, D]
        b = F.normalize(page_b_spans.float(), dim=-1)  # [M, S, D]
        sims = torch.einsum("sd,mtd->mst", a, b).amax(dim=(-1, -2))  # [M]
        best_idx = int(sims.argmax().item())
        return best_idx, float(sims[best_idx].item())

    @staticmethod
    def score_book(q_vec: torch.Tensor, page_vecs: torch.Tensor) -> torch.Tensor:
        q_f = q_vec.float()
        if q_f.dim() == 1:
            q_f = q_f.unsqueeze(0)
        p_f = page_vecs.float()
        if p_f.dim() == 4:
            return torch.einsum("bd,bpsd->bps", q_f, p_f).amax(dim=-1)
        return torch.einsum("bd,bpd->bp", q_f, p_f)

    @torch.no_grad()
    def route_top_k(
        self,
        query_text: str,
        page_keys_bf16: torch.Tensor,
        k: int = 4,
        *,
        excluded_indices: set[int] | None = None,
    ) -> tuple[list[int], torch.Tensor]:
        q_vec = self.encode_texts([query_text], is_query=True)
        scores = self.score_book(q_vec, page_keys_bf16)[0]  # [P]
        if excluded_indices:
            scores = scores.clone()
            for idx in excluded_indices:
                if 0 <= int(idx) < scores.shape[0]:
                    scores[int(idx)] = -1e9
        k_eff = min(int(k), int(scores.shape[0]))
        top_idx = torch.argsort(scores, descending=True)[:k_eff].tolist()
        return [int(i) for i in top_idx], scores
