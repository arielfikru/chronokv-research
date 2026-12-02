"""Deterministic offline mock CausalLM (with optional per-head QK-Norm & 1D RoPE) and provenance helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def encode_text(text: str, tokenizer: Any) -> list[int]:
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


def pad_or_trim(tokens: list[int], length: int, pad_id: int) -> list[int]:
    if len(tokens) >= length:
        return list(tokens[:length])
    return list(tokens) + [int(pad_id)] * (length - len(tokens))


def get_git_provenance(repo_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    cwd = str(root)
    sha = "unknown"
    clean: bool | None = None
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL).decode().strip()
        st = subprocess.check_output(["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL).decode().strip()
        clean = not bool(st)
    except Exception:
        import json

        for cand in (root / ".chronokv_provenance.json", Path(__file__).resolve().parents[2] / ".chronokv_provenance.json"):
            if cand.is_file():
                try:
                    data = json.loads(cand.read_text(encoding="utf-8"))
                    sha = str(data.get("git_sha", "unknown"))
                    clean = data.get("clean_tree")
                    break
                except Exception:
                    pass
    return {"git_sha": sha, "clean_tree": clean}


def snapshot_frozen_llm_checksums(llm: nn.Module) -> dict[str, tuple[float, float, float]]:
    """O(1)-RAM exact float64 checksum (sum, max_abs, l2_norm) across every frozen LLM parameter."""
    snap: dict[str, tuple[float, float, float]] = {}
    with torch.no_grad():
        for name, p in llm.named_parameters():
            pf = p.detach().cpu().to(torch.float64)
            snap[name] = (float(pf.sum().item()), float(pf.abs().max().item()), float(pf.norm().item()))
            del pf
    return snap


def verify_frozen_llm_unchanged(
    llm: nn.Module,
    before: dict[str, tuple[float, float, float]],
) -> float:
    """Return max absolute checksum drift across all frozen LLM parameters (must be 0.0)."""
    max_diff = 0.0
    with torch.no_grad():
        for name, p in llm.named_parameters():
            pf = p.detach().cpu().to(torch.float64)
            s_now, m_now, n_now = float(pf.sum().item()), float(pf.abs().max().item()), float(pf.norm().item())
            del pf
            s_old, m_old, n_old = before[name]
            max_diff = max(max_diff, abs(s_now - s_old), abs(m_now - m_old), abs(n_now - n_old))
    return max_diff


def resolve_decoder_layers(llm: nn.Module) -> nn.ModuleList:
    """Resolve the Transformer decoder layer stack across Qwen3, Llama-3.x, and TinyMockCausalLM."""
    backbone = getattr(llm, "model", None)
    if backbone is not None and hasattr(backbone, "layers"):
        return backbone.layers
    if hasattr(llm, "layers"):
        return llm.layers
    raise AttributeError(
        f"Cannot locate decoder layers on {type(llm).__name__} (expected `.model.layers` or `.layers`)."
    )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class _PerHeadRMSNorm(nn.Module):
    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


class _MockRotaryEmbedding(nn.Module):
    """HF-compatible rotary embedding returning (cos, sin) of shape [B, T, D]."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (float(base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, T] -> freqs: [B, T, D/2] -> emb: [B, T, D]
        pos = position_ids.to(device=x.device, dtype=torch.float32)
        freqs = torch.einsum("bt,d->btd", pos, self.inv_freq.to(device=x.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class _MockSelfAttn(nn.Module):
    """HF-style GQA self-attention with optional per-head QK-Norm (`q_norm`, `k_norm`)."""

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, *, use_qk_norm: bool = False) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)
        self.q_norm = _PerHeadRMSNorm(self.head_dim) if use_qk_norm else None
        self.k_norm = _PerHeadRMSNorm(self.head_dim) if use_qk_norm else None

    def repeat_kv(self, kv: torch.Tensor) -> torch.Tensor:
        if self.num_kv_groups == 1:
            return kv
        b, h_kv, t, d = kv.shape
        return kv[:, :, None, :, :].expand(b, h_kv, self.num_kv_groups, t, d).reshape(b, h_kv * self.num_kv_groups, t, d)


class _MockDecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, *, use_qk_norm: bool = False) -> None:
        super().__init__()
        self.input_layernorm = _PerHeadRMSNorm(d_model)
        self.self_attn = _MockSelfAttn(d_model, num_heads, num_kv_heads, use_qk_norm=use_qk_norm)
        self.post_attention_layernorm = _PerHeadRMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2, bias=False),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, bias=False),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_key_values: Any = None,
        layer_idx: int = 0,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        del kwargs
        bsz, seq_len, dim = hidden_states.shape
        hn = self.input_layernorm(hidden_states)
        attn = self.self_attn
        q = attn.q_proj(hn).view(bsz, seq_len, attn.num_heads, attn.head_dim)
        k = attn.k_proj(hn).view(bsz, seq_len, attn.num_kv_heads, attn.head_dim)
        v = attn.v_proj(hn).view(bsz, seq_len, attn.num_kv_heads, attn.head_dim)
        if attn.q_norm is not None:
            q = attn.q_norm(q)
        if attn.k_norm is not None:
            k = attn.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            c4 = cos.unsqueeze(1)
            s4 = sin.unsqueeze(1)
            q = (q * c4) + (rotate_half(q) * s4)
            k = (k * c4) + (rotate_half(k) * s4)

        past_len = 0
        if past_key_values is not None:
            if hasattr(past_key_values, "update"):
                k_prev_len = past_key_values.get_seq_length(layer_idx)
                past_len = int(k_prev_len)
                k, v = past_key_values.update(k, v, layer_idx)
            elif isinstance(past_key_values, (list, tuple)) and past_key_values[layer_idx] is not None:
                pk, pv = past_key_values[layer_idx]
                past_len = int(pk.shape[2])
                k = torch.cat((pk, k), dim=2)
                v = torch.cat((pv, v), dim=2)

        k_full = attn.repeat_kv(k)
        v_full = attn.repeat_kv(v)
        total_len = int(k_full.shape[2])

        if attention_mask is not None and attention_mask.dim() == 4:
            out_a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attention_mask, is_causal=False)
        elif past_len > 0:
            scale = 1.0 / (attn.head_dim ** 0.5)
            scores = torch.matmul(q, k_full.transpose(-2, -1)) * scale
            if seq_len > 1:
                q_pos = torch.arange(past_len, past_len + seq_len, device=hidden_states.device).unsqueeze(1)
                k_pos = torch.arange(total_len, device=hidden_states.device).unsqueeze(0)
                scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), float("-inf"))
            out_a = torch.matmul(F.softmax(scores.float(), dim=-1).to(q.dtype), v_full)
        else:
            out_a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        h = hidden_states + attn.o_proj(out_a.transpose(1, 2).contiguous().view(bsz, seq_len, dim))
        h = h + self.mlp(self.post_attention_layernorm(h))
        present = (k, v) if (use_cache and not hasattr(past_key_values, "update")) else None
        return h, present


class _MockModelCore(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_llm: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        *,
        use_qk_norm: bool,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_llm)
        self.layers = nn.ModuleList(
            [_MockDecoderLayer(d_llm, num_heads, num_kv_heads, use_qk_norm=use_qk_norm) for _ in range(num_layers)]
        )
        self.norm = _PerHeadRMSNorm(d_llm)
        self.rotary_emb = _MockRotaryEmbedding(d_llm // num_heads)


class TinyMockCausalLM(nn.Module):
    """HF-compatible GQA CausalLM mock supporting DynamicCache, RoPE, and optional per-head QK-Norm."""

    def __init__(
        self,
        vocab_size: int = 2048,
        d_llm: int = 128,
        num_layers: int = 6,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        *,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=d_llm,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=d_llm // num_heads,
            use_cache=False,
        )
        self.model = _MockModelCore(
            vocab_size, d_llm, num_layers, num_heads, num_kv_heads, use_qk_norm=use_qk_norm
        )
        self.lm_head = nn.Linear(d_llm, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
        past_key_values: Any = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool = False,
        logits_to_keep: int | None = None,
    ) -> SimpleNamespace:
        del cache_position
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            x = self.model.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        bsz, seq_len, _ = x.shape
        want_cache = bool(self.config.use_cache if use_cache is None else use_cache)
        past_len = 0
        if past_key_values is not None:
            if hasattr(past_key_values, "get_seq_length"):
                past_len = int(past_key_values.get_seq_length(0))
            elif isinstance(past_key_values, (list, tuple)) and len(past_key_values) > 0 and past_key_values[0] is not None:
                past_len = int(past_key_values[0][0].shape[2])

        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_len, device=x.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.model.rotary_emb(x, position_ids)

        all_hidden: list[torch.Tensor] | None = [x] if output_hidden_states else None
        tuple_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = (
            [] if (want_cache and not hasattr(past_key_values, "update")) else None
        )

        for idx, layer in enumerate(self.model.layers):
            x, present = layer(
                x,
                position_embeddings=pos_emb,
                past_key_values=past_key_values,
                layer_idx=idx,
                use_cache=want_cache,
                attention_mask=attention_mask,
            )
            if all_hidden is not None:
                all_hidden.append(x)
            if tuple_cache is not None and present is not None:
                tuple_cache.append(present)

        x_norm = self.model.norm(x)
        if logits_to_keep is not None and int(logits_to_keep) > 0:
            x_norm = x_norm[:, -int(logits_to_keep) :, :]
        logits = self.lm_head(x_norm)
        out_cache = past_key_values if hasattr(past_key_values, "update") else (tuple(tuple_cache) if tuple_cache is not None else None)
        return SimpleNamespace(
            logits=logits,
            past_key_values=out_cache if want_cache else None,
            hidden_states=tuple(all_hidden) if all_hidden is not None else None,
        )


class MockTokenizer:
    """Deterministic reversible word/symbol tokenizer for offline CPU tests & dry-runs."""

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self._tok2id: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "\n": 3}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>", 3: "\n"}

    def __len__(self) -> int:
        return self.vocab_size

    def _assign_id(self, piece: str) -> int:
        if piece in self._tok2id:
            return self._tok2id[piece]
        digest = hashlib.sha256(piece.encode("utf-8")).digest()
        base = 4 + (int.from_bytes(digest[:4], "little") % (self.vocab_size - 4))
        tid = base
        for _ in range(self.vocab_size - 4):
            if tid not in self._id2tok:
                self._tok2id[piece] = tid
                self._id2tok[tid] = piece
                return tid
            tid = 4 + ((tid - 4 + 1) % (self.vocab_size - 4))
        return base

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        pieces = re.findall(r"\n|[A-Za-z0-9_.-]+|[^\sA-Za-z0-9_.-]", str(text))
        return [self._assign_id(p) for p in pieces]

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out: list[str] = []
        no_space_before = {":", ".", ",", ";", "!", "?", ")", "]"}
        no_space_after = {"(", "["}
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t in (0, 1, 2):
                continue
            piece = self._id2tok.get(t, f"tok{t}")
            if piece == "\n":
                out.append("\n")
            elif not out or out[-1] == "\n" or out[-1] in no_space_after or piece in no_space_before:
                out.append(piece)
            else:
                out.append(" " + piece)
        return "".join(out)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, -1)
