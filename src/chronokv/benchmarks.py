"""Benchmark dataset loaders and episode generators (WikiText-2, RULER)."""

from __future__ import annotations

import random
from typing import Any

from .mock_models import encode_text, pad_or_trim

RULER_WORDS: tuple[str, ...] = (
    "cobalt", "falcon", "granite", "harbor", "indigo", "jasper", "kestrel", "lantern",
    "marble", "nebula", "obsidian", "prism", "quartz", "redwood", "saffron", "timber",
)
RULER_DEPTHS: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)


def load_wikitext_val_pool(tokenizer: Any, *, is_mock: bool = False) -> list[int]:
    """Load WikiText-2 validation token stream (or deterministic mock pool when `is_mock=True`)."""
    if is_mock:
        return [4 + ((i * 13) % 1024) for i in range(16384)]
    from datasets import load_dataset

    for ds_name in ("Salesforce/wikitext", "wikitext"):
        try:
            ds = load_dataset(ds_name, "wikitext-2-raw-v1", split="validation")
            toks: list[int] = []
            for row in ds:
                t = str(row.get("text", "")).strip()
                if t:
                    toks.extend(encode_text(t + "\n", tokenizer))
            if len(toks) >= 8192:
                return toks
        except Exception:
            continue
    raise RuntimeError("Failed to load wikitext-2-raw-v1 validation split (>=8192 tokens).")


def build_ruler_episodes(
    tokenizer: Any,
    val_pool: list[int],
    *,
    context_tokens: int = 16384,
    tasks: tuple[str, ...] = ("mk_niah", "vt"),
    episodes_per_task: int = 24,
    page_size: int = 256,
    seed: int = 2026,
    is_mock: bool = False,
) -> list[dict[str, Any]]:
    """Build collision-free RULER `mk_niah` (49 keys) and 4-page cross-reference `vt` episodes."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eff_ctx = 1024 if is_mock else int(context_tokens)
    eff_eps = 2 if is_mock else int(episodes_per_task)
    num_p = max(4, eff_ctx // page_size)

    episodes: list[dict[str, Any]] = []
    for t_name in tasks:
        for idx in range(eff_eps):
            rng = random.Random(seed + eff_ctx * 17 + idx * 1009 + sum(ord(c) for c in t_name))
            pages = [
                pad_or_trim(val_pool[rng.randint(0, max(0, len(val_pool) - page_size)) :][:page_size], page_size, pad_id)
                for _ in range(num_p)
            ]
            gold_pages: set[int] = set()
            if t_name == "mk_niah":
                depth = RULER_DEPTHS[idx % len(RULER_DEPTHS)]
                tgt_p = min(num_p - 1, int(round(depth * (num_p - 1))))
                n_keys = 4 if is_mock else 49
                tgt_slot = rng.randrange(n_keys)
                tgt_key, tgt_val = "", ""
                # Collision-free randomized intra-page placement
                page_occupied: dict[int, list[tuple[int, int]]] = {}
                for k_i in range(n_keys):
                    kn = f"{RULER_WORDS[k_i % len(RULER_WORDS)]}-node-{k_i:02d}"
                    vn = str(rng.randint(1000000, 9999999))
                    p_i = tgt_p if k_i == tgt_slot else (k_i * 7 + idx) % num_p
                    n_toks = encode_text(f"\nOne of the special magic numbers for {kn} is: {vn}.\n", tokenizer)
                    span_len = min(len(n_toks), page_size - 12)
                    max_off = max(8, page_size - span_len - 4)
                    placed_off: int | None = None
                    for _attempt in range(24):
                        cand_off = rng.randint(8, max_off)
                        occ = page_occupied.get(p_i, [])
                        if all((cand_off + span_len + 2 <= s) or (cand_off >= e + 2) for s, e in occ):
                            placed_off = cand_off
                            break
                    if placed_off is None:
                        p_i = (p_i + 1) % num_p
                        occ = page_occupied.get(p_i, [])
                        placed_off = 8
                        for s, e in sorted(occ):
                            if placed_off + span_len + 2 <= s:
                                break
                            placed_off = e + 2
                        placed_off = min(placed_off, max_off)
                    pages[p_i][placed_off : placed_off + span_len] = n_toks[:span_len]
                    page_occupied.setdefault(p_i, []).append((placed_off, placed_off + span_len))
                    if k_i == tgt_slot:
                        tgt_key, tgt_val = kn, vn
                        gold_pages.add(p_i)
                question = f"What is the special magic number for {tgt_key} mentioned in the provided text?"
                route_q = f"special magic number for {tgt_key}"
                gold = tgt_val
            else:
                n_vars = 4
                c_pages = sorted(rng.sample(range(num_p), min(n_vars, num_p)))
                var_names = [f"VAR_{chr(65 + i)}{idx % 10}" for i in range(n_vars)]
                gold = str(rng.randint(10000, 99999))
                for h_i, v_n in enumerate(var_names):
                    stmt = f"\nASSIGN {v_n} = {gold} .\n" if h_i == 0 else f"\nASSIGN {v_n} = {var_names[h_i - 1]} .\n"
                    s_toks = encode_text(stmt, tokenizer)
                    p_i = c_pages[h_i]
                    off = min(max(0, page_size - len(s_toks) - 2), 12 + h_i * 24)
                    pages[p_i][off : off + min(len(s_toks), page_size - off)] = s_toks[: page_size - off]
                    gold_pages.add(p_i)
                question = f"Trace the variable assignments in the text above. What numeric value is assigned to {var_names[-1]}?"
                # Strictly zero leakage: route using only the visible target variable from the question
                route_q = f"ASSIGN {var_names[-1]}"

            episodes.append(
                {
                    "task": t_name,
                    "context_tokens": eff_ctx,
                    "pages": pages,
                    "gold_pages": sorted(gold_pages),
                    "question": question,
                    "route_query": route_q,
                    "gold": gold,
                }
            )
    return episodes
