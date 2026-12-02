"""Shared runtime utilities: tokenization helpers, model introspection, RoPE, and git provenance."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

import torch
import torch.nn as nn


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
    """O(1)-RAM float64 checksum (sum, max_abs, l2_norm) across every frozen LLM parameter."""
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
