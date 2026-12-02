"""QA normalization and statistical hypothesis tests (McNemar, Holm-Bonferroni, Cluster Bootstrap, CR1 TOST, Cohen's kappa)."""

from __future__ import annotations

from collections import Counter
from math import comb
import math
import random
import re
from typing import Any


_W2N_UNITS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_W2N_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_W2N_MULT: dict[str, str] = {"thousand": "k", "million": "m", "billion": "b"}

_UNIT_GROUPS: tuple[tuple[str, str], ...] = (
    ("second", r"\b(?:second|seconds|sec|secs)\b"),
    ("minute", r"\b(?:minute|minutes|min|mins)\b"),
    ("hour", r"\b(?:hour|hours|hr|hrs)\b"),
    ("day", r"\b(?:day|days)\b"),
    ("week", r"\b(?:week|weeks)\b"),
    ("month", r"\b(?:month|months)\b"),
    ("year", r"\b(?:year|years|yr|yrs)\b"),
    ("mile", r"\b(?:mile|miles)\b"),
    ("km", r"\b(?:km|kilometer|kilometers|kilometre|kilometres)\b"),
)


def strip_think_tags(text: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in s.lower():
        s = re.sub(r"^.*?</think>\s*", "", s, flags=re.DOTALL | re.IGNORECASE)
    return s.strip()


def _replace_number_word_phrases(text: str) -> str:
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?|[^a-z\d]+", text.lower())
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _W2N_TENS:
            val = _W2N_TENS[tok]
            if (
                i + 2 < len(tokens)
                and tokens[i + 1] in (" ", "-")
                and tokens[i + 2] in _W2N_UNITS
                and _W2N_UNITS[tokens[i + 2]] < 10
            ):
                val += _W2N_UNITS[tokens[i + 2]]
                i += 3
            else:
                i += 1
            out.append(str(val))
            continue
        if tok in _W2N_UNITS:
            out.append(str(_W2N_UNITS[tok]))
            i += 1
            continue
        out.append(tok)
        i += 1
    return "".join(out)


def canonicalize_numeric_answer(text: str) -> str:
    s = strip_think_tags(text).lower()
    if "\n" in s:
        s = s.splitlines()[0].strip()
    s = s.replace("$", "").replace("usd", "").replace(",", "").strip()
    s = re.sub(r"^(?:the\s+answer\s+is|answer\s*[:=])\s*", "", s).strip()
    s = s.rstrip(" .,:;\"'`")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(thousand|million|billion|[kmb])", s)
    if m:
        num = float(m.group(1))
        unit = _W2N_MULT.get(m.group(2), m.group(2))
        num_str = str(int(num)) if num.is_integer() else f"{num:g}"
        return f"{num_str}{unit}"
    m_raw = re.fullmatch(r"(\d+(?:\.\d+)?)", s)
    if m_raw:
        num = float(m_raw.group(1))
        for div, suf in ((1_000_000_000, "b"), (1_000_000, "m"), (1_000, "k")):
            if num >= div and (num / div).is_integer():
                return f"{int(num // div)}{suf}"
        return str(int(num)) if num.is_integer() else f"{num:g}"
    return re.sub(r"\s+", " ", s).strip()


def canonicalize_w2n_answer(text: str) -> str:
    s = strip_think_tags(text).lower()
    if "\n" in s:
        s = s.splitlines()[0].strip()
    s = s.replace("$", "").replace("usd", "").replace(",", "").strip()
    s = re.sub(r"^(?:the\s+answer\s+is|answer\s*[:=])\s*", "", s).strip()
    s = s.rstrip(" .,:;\"'`")
    return canonicalize_numeric_answer(_replace_number_word_phrases(s).strip())


def normalize_qa_text(text: str) -> str:
    s = strip_think_tags(text).lower()
    s = re.sub(r"[^a-z0-9\s\-_./]", " ", s)
    s_no_art = re.sub(r"\b(?:a|an|the)\b", " ", s)
    s_no_art = re.sub(r"\s+", " ", s_no_art).strip().rstrip(" .,:;\"'`").strip()
    if s_no_art:
        return s_no_art
    s = re.sub(r"\s+", " ", s).strip()
    return s.rstrip(" .,:;\"'`").strip()


def compute_qa_metrics(pred: str, gold: str) -> dict[str, float]:
    p_clean = strip_think_tags(pred)
    first_line = p_clean.splitlines()[0].strip() if p_clean else ""
    first_line = re.sub(r"^(?:the\s+answer\s+is|answer\s*[:=])\s*", "", first_line, flags=re.IGNORECASE).strip()
    p_norm = normalize_qa_text(first_line)
    g_norm = normalize_qa_text(gold)
    full_norm = normalize_qa_text(p_clean)

    em = 1.0 if (g_norm and p_norm == g_norm) else 0.0
    sub = 1.0 if (g_norm and g_norm in full_norm) else 0.0

    p_toks = full_norm.split()
    g_toks = g_norm.split()
    if not p_toks or not g_toks:
        f1 = 1.0 if p_toks == g_toks else 0.0
    else:
        common = sum((Counter(p_toks) & Counter(g_toks)).values())
        if common == 0:
            f1 = 0.0
        else:
            prec = common / len(p_toks)
            rec = common / len(g_toks)
            f1 = 2 * prec * rec / (prec + rec)
    return {"extracted_em": em, "substring_match": sub, "token_f1": round(f1, 4)}


def compute_value_em(pred: str, gold: str, *, question: str = "") -> float:
    s_g = _replace_number_word_phrases(str(gold).lower().replace(",", ""))
    s_p = _replace_number_word_phrases(strip_think_tags(pred).lower().replace(",", ""))
    num_pat = r"\b\d+(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kmb]))?\b"
    g_nums = re.findall(num_pat, s_g)
    if g_nums:
        p_nums = re.findall(num_pat, s_p)
        if not p_nums:
            return 0.0
        g_set = {canonicalize_w2n_answer(x) for x in g_nums}
        p_set = {canonicalize_w2n_answer(x) for x in p_nums}
        if question:
            s_q = _replace_number_word_phrases(str(question).lower().replace(",", ""))
            q_set = {canonicalize_w2n_answer(x) for x in re.findall(num_pat, s_q)}
            p_filtered = {x for x in p_set if (x not in q_set) or (x in g_set)}
            if p_filtered:
                p_set = p_filtered
        if g_set != p_set:
            return 0.0
        g_units = {u for u, pat in _UNIT_GROUPS if re.search(pat, s_g)}
        if g_units:
            p_units = {u for u, pat in _UNIT_GROUPS if re.search(pat, s_p)}
            if p_units and not (g_units & p_units):
                return 0.0
        return 1.0
    g_clean = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", canonicalize_w2n_answer(gold))).strip()
    p_clean = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", canonicalize_w2n_answer(pred))).strip()
    if not g_clean:
        return 0.0
    if p_clean == g_clean or (len(g_clean) >= 3 and re.search(rf"(?<!\w){re.escape(g_clean)}(?!\w)", p_clean)):
        return 1.0
    return 0.0


def compute_stale_penalized_em(
    pred: str,
    gold: str,
    stale_values: list[str] | set[str] | tuple[str, ...],
    *,
    question: str = "",
) -> float:
    if compute_value_em(pred, gold, question=question) < 0.5:
        return 0.0
    g_canon = canonicalize_w2n_answer(gold)
    p_norm = normalize_qa_text(pred)
    for sv in stale_values:
        sc = canonicalize_w2n_answer(sv)
        sn = normalize_qa_text(sv)
        if not sn or sc == g_canon:
            continue
        if re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", p_norm):
            return 0.0
    return 1.0


def exact_mcnemar_test(scores_a: list[float], scores_b: list[float]) -> dict[str, Any]:
    b = sum(1 for a, x in zip(scores_a, scores_b) if a >= 0.5 and x < 0.5)
    c = sum(1 for a, x in zip(scores_a, scores_b) if x >= 0.5 and a < 0.5)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"a_only_wins": b, "b_only_wins": c, "discordant": n, "p_value_exact": p}


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    if not p_values:
        return {}
    m = len(p_values)
    ranked = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    out: dict[str, float] = {}
    running = 0.0
    for idx, (k, raw_p) in enumerate(ranked):
        running = max(running, min(1.0, float(raw_p) * (m - idx)))
        out[k] = round(running, 6)
    return out


def paired_permutation_test(
    scores_a: list[float], scores_b: list[float], *, n_perm: int = 10000, seed: int = 2026
) -> dict[str, Any]:
    """Two-sided paired sign-flip permutation test valid for continuous metrics (e.g. token_f1)."""
    n = min(len(scores_a), len(scores_b))
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "p_value_perm": 1.0}
    diffs = [float(a) - float(b) for a, b in zip(scores_a[:n], scores_b[:n])]
    obs = abs(sum(diffs) / n)
    if obs <= 1e-12:
        return {"n": n, "mean_diff": 0.0, "p_value_perm": 1.0}
    rng = random.Random(int(seed) + n * 31)
    ge = 0
    for _ in range(int(n_perm)):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs) / n
        if abs(s) >= obs - 1e-12:
            ge += 1
    p_val = (ge + 1.0) / (float(n_perm) + 1.0)
    return {"n": n, "mean_diff": round(sum(diffs) / n, 4), "p_value_perm": round(p_val, 6)}


def paired_bootstrap_ci95(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
    binary: bool | None = None,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI paired with exact McNemar (binary {0,1} outcomes) or paired permutation (continuous)."""
    n = min(len(scores_a), len(scores_b))
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "diff_ci95": [0.0, 0.0], "test_type": "none", "p_value": 1.0}
    sa = [float(x) for x in scores_a[:n]]
    sb = [float(x) for x in scores_b[:n]]
    if binary is None:
        is_bin = all(v in (0.0, 1.0) for v in sa) and all(v in (0.0, 1.0) for v in sb)
    else:
        is_bin = bool(binary)

    diffs = [a - b for a, b in zip(sa, sb)]
    mean_d = sum(diffs) / n
    rng = random.Random(int(seed) + n * 19)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(int(n_boot)))
    lo = boots[max(0, int(0.025 * (n_boot - 1)))]
    hi = boots[min(n_boot - 1, int(0.975 * (n_boot - 1)))]

    out: dict[str, Any] = {
        "n": n,
        "mean_diff": round(mean_d, 4),
        "diff_ci95": [round(lo, 4), round(hi, 4)],
    }
    if is_bin:
        mc = exact_mcnemar_test(sa, sb)
        out["test_type"] = "exact_mcnemar"
        out["p_value"] = round(float(mc["p_value_exact"]), 6)
        out["mcnemar"] = mc
    else:
        pm = paired_permutation_test(sa, sb, seed=seed)
        out["test_type"] = "paired_permutation"
        out["p_value"] = float(pm["p_value_perm"])
        out["permutation"] = pm
    return out


def tost_equivalence_test(scores_a: list[float], scores_b: list[float], *, margin: float = 0.05) -> dict[str, Any]:
    n = len(scores_a)
    if n <= 1:
        return {"n": n, "margin": margin, "mean_diff": 0.0, "se": 0.0, "tost_p": 1.0, "ci90": [0.0, 0.0], "equivalent": False}
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var_d / n)
    if se <= 1e-12:
        eq = abs(mean_d) < margin
        return {
            "n": n,
            "margin": margin,
            "mean_diff": round(mean_d, 4),
            "se": 0.0,
            "tost_p": 0.0 if eq else 1.0,
            "ci90": [round(mean_d, 4), round(mean_d, 4)],
            "equivalent": eq,
        }

    df = n - 1
    try:
        from scipy import stats as _sp_stats

        p_lo = float(_sp_stats.t.sf((mean_d + margin) / se, df))
        p_hi = float(_sp_stats.t.sf((margin - mean_d) / se, df))
        t_crit = float(_sp_stats.t.ppf(0.95, df))
    except Exception:
        def _sf(z: float) -> float:
            return 0.5 * math.erfc(z / math.sqrt(2.0))

        p_lo = _sf((mean_d + margin) / se)
        p_hi = _sf((margin - mean_d) / se)
        t_crit = 1.64485

    tost_p = max(p_lo, p_hi)
    ci90 = [round(mean_d - t_crit * se, 4), round(mean_d + t_crit * se, 4)]
    return {
        "n": n,
        "df": df,
        "margin": float(margin),
        "mean_diff": round(mean_d, 4),
        "se": round(se, 5),
        "tost_p": round(tost_p, 6),
        "ci90": ci90,
        "equivalent": bool(tost_p < 0.05),
    }


def cluster_tost_equivalence_test(
    scores_a: list[float],
    scores_b: list[float],
    cluster_ids: list[str],
    *,
    margin: float = 0.05,
) -> dict[str, Any]:
    """Paired TOST reporting BOTH i.i.d. SE and CR1 cluster-robust SE (df = G - 1)."""
    iid = tost_equivalence_test(scores_a, scores_b, margin=margin)
    n = len(scores_a)
    if n <= 1 or len(cluster_ids) != n:
        return {**iid, "num_clusters": 0, "se_cluster": iid["se"], "tost_p_cluster": iid["tost_p"], "equivalent_cluster": iid["equivalent"]}

    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    mean_d = sum(diffs) / n
    by_cl: dict[str, list[float]] = {}
    for d, cid in zip(diffs, cluster_ids):
        by_cl.setdefault(str(cid), []).append(d - mean_d)
    g = len(by_cl)
    if g <= 1:
        return {**iid, "num_clusters": g, "se_cluster": 0.0, "tost_p_cluster": 1.0, "equivalent_cluster": False}

    sum_sq = sum((sum(resids)) ** 2 for resids in by_cl.values())
    var_cl = (g / float(g - 1)) * sum_sq / float(n * n)
    se_cl = math.sqrt(max(0.0, var_cl))
    if se_cl <= 1e-12:
        eq_cl = abs(mean_d) < margin
        return {**iid, "num_clusters": g, "se_cluster": 0.0, "tost_p_cluster": 0.0 if eq_cl else 1.0, "equivalent_cluster": eq_cl}

    def _sf(t_val: float) -> float:
        try:
            from scipy import stats

            return float(stats.t.sf(t_val, g - 1))
        except Exception:
            return 0.5 * math.erfc(t_val / math.sqrt(2.0))

    tost_p_cl = max(_sf((mean_d + margin) / se_cl), _sf((margin - mean_d) / se_cl))
    return {
        **iid,
        "num_clusters": g,
        "se_cluster": round(se_cl, 5),
        "tost_p_cluster": round(tost_p_cl, 6),
        "equivalent_cluster": bool(tost_p_cl < 0.05),
    }


def cohens_kappa(labels_a: list[int | float], labels_b: list[int | float]) -> dict[str, Any]:
    n = min(len(labels_a), len(labels_b))
    if n == 0:
        return {"n": 0, "raw_agreement": 0.0, "kappa": 0.0}
    yy = yn = ny = nn = 0
    for a, b in zip(labels_a[:n], labels_b[:n]):
        ba, bb = (float(a) >= 0.5), (float(b) >= 0.5)
        if ba and bb:
            yy += 1
        elif ba and not bb:
            yn += 1
        elif not ba and bb:
            ny += 1
        else:
            nn += 1
    po = (yy + nn) / float(n)
    pa_yes = (yy + yn) / float(n)
    pb_yes = (yy + ny) / float(n)
    pe = pa_yes * pb_yes + (1.0 - pa_yes) * (1.0 - pb_yes)
    kappa = 1.0 if abs(1.0 - pe) <= 1e-12 else (po - pe) / (1.0 - pe)
    return {"n": n, "yy": yy, "yn": yn, "ny": ny, "nn": nn, "raw_agreement": round(po, 4), "kappa": round(kappa, 4)}
