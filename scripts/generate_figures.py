#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for the ChronoKV paper from evals/ JSON logs.

Builds data-driven TikZ vector PDFs compiled via tectonic for deterministic offline reproducibility.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_JSON = REPO_ROOT / "evals" / "longbench_and_serving" / "benchmark_master_summary.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"

MODELS = [
    ("qwen3_1.7b", "Qwen3-1.7B"),
    ("llama31_8b", "Llama-3.1-8B"),
    ("qwen3_8b", "Qwen3-8B"),
]


def _compile_tikz_pdf(tex_source: str, out_pdf: Path) -> Path:
    tectonic = shutil.which("tectonic") or "/opt/homebrew/bin/tectonic"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tex_path = Path(td) / (out_pdf.stem + ".tex")
        tex_path.write_text(tex_source, encoding="utf-8")
        subprocess.run([tectonic, str(tex_path)], check=True, cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        shutil.copy2(Path(td) / (out_pdf.stem + ".pdf"), out_pdf)
    return out_pdf


def _generate_ttft_scaling_tikz(data: dict) -> Path:
    """Build 3-panel log-scale TTFT scaling figure (k=4, 8, 16, 32) directly from JSON."""
    ks = [4, 8, 16, 32]
    x_pos = {4: 0.0, 8: 1.0, 16: 2.0, 32: 3.0}

    series_spec = [
        ("raw_text", "Raw-Text (Full Prefill)", "colRaw", "dashed", "square", "1.1pt"),
        ("cacheblend_bf16_pipelined_15pct", "CacheBlend BF16-Pipe 15\\%", "colCB15", "densely dashdotted", "triup", "1.1pt"),
        ("bridge_15pct_non_pipelined", "ChronoKV Br-15\\% (NP)", "colBr15", "solid", "diamond", "1.25pt"),
        ("cacheblend_bf16_pipelined_5pct", "CacheBlend BF16-Pipe 5\\%", "colCB5", "densely dashdotted", "tridown", "1.1pt"),
        ("bridge_5pct_non_pipelined", "ChronoKV Br-5\\% (NP)", "colBr5", "solid", "circle", "1.35pt"),
        ("static_4k2v_non_pipelined", "Static 4K2V ($M=0$)", "colStat", "densely dotted", "plus", "1.0pt"),
    ]

    pw, ph = 1.94, 1.48  # panel width/height in inches
    gap = 0.38
    left_m = 0.54
    bot_m = 0.42

    lines = [
        r"\documentclass[10pt]{article}",
        r"\usepackage[paperwidth=7.25in,paperheight=2.56in,margin=0pt]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath}",
        r"\usepackage{xcolor}",
        r"\usepackage{tikz}",
        r"\usetikzlibrary{arrows.meta}",
        r"\pagestyle{empty}",
        r"\definecolor{colRaw}{HTML}{4D4D4D}",
        r"\definecolor{colCB15}{HTML}{D55E00}",
        r"\definecolor{colBr15}{HTML}{E69F00}",
        r"\definecolor{colCB5}{HTML}{CC79A7}",
        r"\definecolor{colBr5}{HTML}{0072B2}",
        r"\definecolor{colStat}{HTML}{009E73}",
        r"\begin{document}",
        r"\noindent\begin{tikzpicture}[x=1in,y=1in,>=Stealth]",
    ]

    # Top legend (2 rows x 3 cols)
    leg_y = [2.43, 2.26]
    leg_x = [0.64, 2.82, 5.00]
    for idx, (_, label, col, ls, mk, lw) in enumerate(series_spec):
        r, c = divmod(idx, 3)
        lx, ly = leg_x[c], leg_y[r]
        lines.append(rf"\draw[{col},{ls},line width={lw}] ({lx:.3f},{ly:.3f}) -- ({lx+0.26:.3f},{ly:.3f});")
        mx = lx + 0.13
        if mk == "circle":
            lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({mx:.3f},{ly:.3f}) circle (1.7pt);")
        elif mk == "square":
            lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({mx-0.02:.3f},{ly-0.02:.3f}) rectangle ({mx+0.02:.3f},{ly+0.02:.3f});")
        elif mk == "diamond":
            lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({mx:.3f},{ly+0.026:.3f}) -- ({mx+0.026:.3f},{ly:.3f}) -- ({mx:.3f},{ly-0.026:.3f}) -- ({mx-0.026:.3f},{ly:.3f}) -- cycle;")
        elif mk == "triup":
            lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({mx:.3f},{ly+0.026:.3f}) -- ({mx+0.024:.3f},{ly-0.02:.3f}) -- ({mx-0.024:.3f},{ly-0.02:.3f}) -- cycle;")
        elif mk == "tridown":
            lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({mx:.3f},{ly-0.026:.3f}) -- ({mx+0.024:.3f},{ly+0.02:.3f}) -- ({mx-0.024:.3f},{ly+0.02:.3f}) -- cycle;")
        else:
            lines.append(rf"\draw[{col},line width=0.9pt] ({mx-0.022:.3f},{ly:.3f}) -- ({mx+0.022:.3f},{ly:.3f}) ({mx:.3f},{ly-0.022:.3f}) -- ({mx:.3f},{ly+0.022:.3f});")
        lines.append(rf"\node[anchor=west,font=\scriptsize] at ({lx+0.29:.3f},{ly:.3f}) {{{label}}};")

    # Y-range per panel (log10)
    y_bounds = {
        "qwen3_1.7b": (math.log10(35.0), math.log10(1150.0), [50, 100, 200, 500, 1000]),
        "llama31_8b": (math.log10(60.0), math.log10(4200.0), [100, 300, 1000, 3000]),
        "qwen3_8b": (math.log10(65.0), math.log10(4500.0), [100, 300, 1000, 3000]),
    }

    for p_idx, (m_key, m_title) in enumerate(MODELS):
        ox = left_m + p_idx * (pw + gap)
        oy = bot_m
        by_k = data["results"][m_key]["cold_pool_scaling_and_pipelining"]["by_k"]
        y_lo, y_hi, y_ticks = y_bounds[m_key]

        def map_x(k_val: int) -> float:
            return ox + 0.14 + (x_pos[k_val] / 3.0) * (pw - 0.24)

        def map_y(ms_val: float) -> float:
            return oy + ((math.log10(ms_val) - y_lo) / (y_hi - y_lo)) * ph

        # Axes
        lines.append(rf"\draw[black!75,line width=0.6pt] ({ox:.3f},{oy:.3f}) -- ({ox+pw:.3f},{oy:.3f});")
        lines.append(rf"\draw[black!75,line width=0.6pt] ({ox:.3f},{oy:.3f}) -- ({ox:.3f},{oy+ph:.3f});")
        lines.append(rf"\node[font=\small\bfseries] at ({ox+pw/2:.3f},{oy+ph+0.11:.3f}) {{{m_title}}};")

        # Y grid & ticks
        for yt in y_ticks:
            yy = map_y(float(yt))
            lines.append(rf"\draw[black!15,dashed,line width=0.4pt] ({ox:.3f},{yy:.3f}) -- ({ox+pw:.3f},{yy:.3f});")
            lines.append(rf"\draw[black!75,line width=0.5pt] ({ox-0.03:.3f},{yy:.3f}) -- ({ox:.3f},{yy:.3f});")
            lbl = f"{yt:,}"
            lines.append(rf"\node[anchor=east,font=\tiny] at ({ox-0.04:.3f},{yy:.3f}) {{{lbl}}};")

        # X grid & ticks
        k_sub = {4: "1K", 8: "2K", 16: "4K", 32: "8K"}
        for k_val in ks:
            xx = map_x(k_val)
            lines.append(rf"\draw[black!12,dashed,line width=0.4pt] ({xx:.3f},{oy:.3f}) -- ({xx:.3f},{oy+ph:.3f});")
            lines.append(rf"\draw[black!75,line width=0.5pt] ({xx:.3f},{oy-0.03:.3f}) -- ({xx:.3f},{oy:.3f});")
            lines.append(rf"\node[anchor=north,align=center,font=\tiny,inner sep=1pt] at ({xx:.3f},{oy-0.045:.3f}) {{{k_val}\\[-1pt]({k_sub[k_val]})}};")

        lines.append(rf"\node[font=\scriptsize] at ({ox+pw/2:.3f},{oy-0.31:.3f}) {{Context Pages $k$ (Tokens)}};")
        if p_idx == 0:
            lines.append(rf"\node[rotate=90,font=\scriptsize] at ({ox-0.44:.3f},{oy+ph/2:.3f}) {{Cold-Pool E2E TTFT p50 (ms, log)}};")

        # Plot series
        for arm_key, _, col, ls, mk, lw in series_spec:
            coords = [(map_x(k), map_y(by_k[f"k{k}"]["e2e_ttft_ms"][arm_key]["p50"])) for k in ks]
            path_str = " -- ".join(f"({cx:.3f},{cy:.3f})" for cx, cy in coords)
            lines.append(rf"\draw[{col},{ls},line width={lw}] {path_str};")
            for cx, cy in coords:
                if mk == "circle":
                    lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({cx:.3f},{cy:.3f}) circle (1.7pt);")
                elif mk == "square":
                    lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({cx-0.019:.3f},{cy-0.019:.3f}) rectangle ({cx+0.019:.3f},{cy+0.019:.3f});")
                elif mk == "diamond":
                    lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({cx:.3f},{cy+0.025:.3f}) -- ({cx+0.025:.3f},{cy:.3f}) -- ({cx:.3f},{cy-0.025:.3f}) -- ({cx-0.025:.3f},{cy:.3f}) -- cycle;")
                elif mk == "triup":
                    lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({cx:.3f},{cy+0.024:.3f}) -- ({cx+0.022:.3f},{cy-0.018:.3f}) -- ({cx-0.022:.3f},{cy-0.018:.3f}) -- cycle;")
                elif mk == "tridown":
                    lines.append(rf"\filldraw[fill={col},draw=white,line width=0.3pt] ({cx:.3f},{cy-0.024:.3f}) -- ({cx+0.022:.3f},{cy+0.018:.3f}) -- ({cx-0.022:.3f},{cy+0.018:.3f}) -- cycle;")
                else:
                    lines.append(rf"\draw[{col},line width=0.85pt] ({cx-0.02:.3f},{cy:.3f}) -- ({cx+0.02:.3f},{cy:.3f}) ({cx:.3f},{cy-0.02:.3f}) -- ({cx:.3f},{cy+0.02:.3f});")

        # Callout box at k=32 for Br-5% (NP) placed in open upper-middle whitespace
        br5_32 = by_k["k32"]["e2e_ttft_ms"]["bridge_5pct_non_pipelined"]["p50"]
        raw_32 = by_k["k32"]["e2e_ttft_ms"]["raw_text"]["p50"]
        cb5_32 = by_k["k32"]["e2e_ttft_ms"]["cacheblend_bf16_pipelined_5pct"]["p50"]
        sp_raw = raw_32 / br5_32
        sp_cb = cb5_32 / br5_32
        tx, ty = map_x(32), map_y(br5_32)
        bx, by_box = ox + pw * 0.36, oy + ph * 0.80 if m_key == "qwen3_1.7b" else oy + ph * 0.54
        lines.append(
            rf"\node[draw=colBr5,fill=colBr5!8,rounded corners=1.5pt,inner sep=1.8pt,align=center,font=\scriptsize\bfseries,text=colBr5!90!black] (ann{p_idx}) at ({bx:.3f},{by_box:.3f}) {{{sp_raw:.1f}$\times$ vs Raw\\[-1pt]{sp_cb:.2f}$\times$ vs CB5}};"
        )
        lines.append(rf"\draw[->,colBr5,line width=0.65pt] (ann{p_idx}.east) to[out=-15,in=130] ({tx-0.02:.3f},{ty+0.03:.3f});")

    lines.extend([r"\end{tikzpicture}", r"\end{document}"])
    return _compile_tikz_pdf("\n".join(lines), FIG_DIR / "ttft_scaling.pdf")


def _generate_longbench_pareto_tikz(data: dict) -> Path:
    """Build 3-panel LongBench Pooled F1 vs. E2E TTFT Pareto frontier figure directly from JSON."""
    arm_styles = [
        ("static_4k2v", "Static 4K2V", "colStat", "plus"),
        ("epic_5pct", "EPIC-5\\%", "colE5", "tridown"),
        ("epic_15pct", "EPIC-15\\%", "colE15", "triup"),
        ("bridge_dual_5pct", "Bridge-Dual 5\\%", "colBr5", "circle"),
        ("bridge_dual_15pct", "Bridge-Dual 15\\%", "colBr15", "star"),
        ("bridge_query_only_15pct", "Query-Only 15\\%", "colQO", "diamond"),
        ("cacheblend_4k2v_15pct", "CB-4K2V 15\\%", "colCB4", "cross"),
        ("cacheblend_bf16_15pct", "CB-BF16-Pipe 15\\%", "colCB16", "square"),
    ]

    pw, ph = 1.94, 1.48
    gap = 0.38
    left_m = 0.54
    bot_m = 0.36

    lines = [
        r"\documentclass[10pt]{article}",
        r"\usepackage[paperwidth=7.25in,paperheight=2.54in,margin=0pt]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath}",
        r"\usepackage{xcolor}",
        r"\usepackage{tikz}",
        r"\usetikzlibrary{arrows.meta,shapes.geometric}",
        r"\pagestyle{empty}",
        r"\definecolor{colStat}{HTML}{009E73}",
        r"\definecolor{colE5}{HTML}{56B4E9}",
        r"\definecolor{colE15}{HTML}{0072B2}",
        r"\definecolor{colBr5}{HTML}{E69F00}",
        r"\definecolor{colBr15}{HTML}{D55E00}",
        r"\definecolor{colQO}{HTML}{CC79A7}",
        r"\definecolor{colCB4}{HTML}{8C564B}",
        r"\definecolor{colCB16}{HTML}{6E6E6E}",
        r"\begin{document}",
        r"\noindent\begin{tikzpicture}[x=1in,y=1in,>=Stealth]",
    ]

    def draw_marker(cx: float, cy: float, col: str, mk: str) -> str:
        if mk == "star":
            return rf"\node[star,star points=5,star point ratio=2.2,fill={col},draw=black,line width=0.35pt,inner sep=1.5pt] at ({cx:.3f},{cy:.3f}) {{}};"
        if mk == "circle":
            return rf"\filldraw[fill={col},draw=black,line width=0.35pt] ({cx:.3f},{cy:.3f}) circle (2.0pt);"
        if mk == "square":
            return rf"\filldraw[fill={col},draw=black,line width=0.35pt] ({cx-0.022:.3f},{cy-0.022:.3f}) rectangle ({cx+0.022:.3f},{cy+0.022:.3f});"
        if mk == "diamond":
            return rf"\filldraw[fill={col},draw=black,line width=0.35pt] ({cx:.3f},{cy+0.028:.3f}) -- ({cx+0.028:.3f},{cy:.3f}) -- ({cx:.3f},{cy-0.028:.3f}) -- ({cx-0.028:.3f},{cy:.3f}) -- cycle;"
        if mk == "triup":
            return rf"\filldraw[fill={col},draw=black,line width=0.35pt] ({cx:.3f},{cy+0.027:.3f}) -- ({cx+0.025:.3f},{cy-0.02:.3f}) -- ({cx-0.025:.3f},{cy-0.02:.3f}) -- cycle;"
        if mk == "tridown":
            return rf"\filldraw[fill={col},draw=black,line width=0.35pt] ({cx:.3f},{cy-0.027:.3f}) -- ({cx+0.025:.3f},{cy+0.02:.3f}) -- ({cx-0.025:.3f},{cy+0.02:.3f}) -- cycle;"
        if mk == "cross":
            return rf"\draw[{col},line width=1.1pt] ({cx-0.024:.3f},{cy-0.024:.3f}) -- ({cx+0.024:.3f},{cy+0.024:.3f}) ({cx-0.024:.3f},{cy+0.024:.3f}) -- ({cx+0.024:.3f},{cy-0.024:.3f});"
        return rf"\draw[{col},line width=1.1pt] ({cx-0.025:.3f},{cy:.3f}) -- ({cx+0.025:.3f},{cy:.3f}) ({cx:.3f},{cy-0.025:.3f}) -- ({cx:.3f},{cy+0.025:.3f});"

    # Legend (2 rows x 4 cols)
    leg_y = [2.41, 2.23]
    leg_x = [0.46, 2.12, 3.78, 5.38]
    for idx, (_, label, col, mk) in enumerate(arm_styles):
        r, c = divmod(idx, 4)
        lx, ly = leg_x[c], leg_y[r]
        lines.append(draw_marker(lx, ly, col, mk))
        lines.append(rf"\node[anchor=west,font=\scriptsize] at ({lx+0.07:.3f},{ly:.3f}) {{{label}}};")

    panel_axes = {
        "qwen3_1.7b": (60.0, 260.0, [80, 120, 160, 200, 240], 0.16, 0.33, [0.18, 0.22, 0.26, 0.30]),
        "llama31_8b": (100.0, 640.0, [150, 300, 450, 600], 0.35, 0.50, [0.36, 0.40, 0.44, 0.48]),
        "qwen3_8b": (100.0, 670.0, [150, 300, 450, 600], 0.22, 0.50, [0.25, 0.32, 0.39, 0.46]),
    }

    for p_idx, (m_key, m_title) in enumerate(MODELS):
        ox = left_m + p_idx * (pw + gap)
        oy = bot_m
        pooled = data["results"][m_key]["longbench_4k8k_multidoc"]["pooled"]["arms"]
        x_lo, x_hi, x_ticks, y_lo, y_hi, y_ticks = panel_axes[m_key]

        def map_x(ms: float) -> float:
            return ox + ((ms - x_lo) / (x_hi - x_lo)) * pw

        def map_y(f1: float) -> float:
            return oy + ((f1 - y_lo) / (y_hi - y_lo)) * ph

        # Axes & title
        lines.append(rf"\draw[black!75,line width=0.6pt] ({ox:.3f},{oy:.3f}) -- ({ox+pw:.3f},{oy:.3f});")
        lines.append(rf"\draw[black!75,line width=0.6pt] ({ox:.3f},{oy:.3f}) -- ({ox:.3f},{oy+ph:.3f});")
        lines.append(rf"\node[font=\small\bfseries] at ({ox+pw/2:.3f},{oy+ph+0.11:.3f}) {{{m_title}}};")

        for yt in y_ticks:
            yy = map_y(yt)
            lines.append(rf"\draw[black!15,dashed,line width=0.4pt] ({ox:.3f},{yy:.3f}) -- ({ox+pw:.3f},{yy:.3f});")
            lines.append(rf"\draw[black!75,line width=0.5pt] ({ox-0.03:.3f},{yy:.3f}) -- ({ox:.3f},{yy:.3f});")
            lines.append(rf"\node[anchor=east,font=\tiny] at ({ox-0.04:.3f},{yy:.3f}) {{{yt:.2f}}};")

        for xt in x_ticks:
            xx = map_x(float(xt))
            lines.append(rf"\draw[black!12,dashed,line width=0.4pt] ({xx:.3f},{oy:.3f}) -- ({xx:.3f},{oy+ph:.3f});")
            lines.append(rf"\draw[black!75,line width=0.5pt] ({xx:.3f},{oy-0.03:.3f}) -- ({xx:.3f},{oy:.3f});")
            lines.append(rf"\node[anchor=north,font=\tiny] at ({xx:.3f},{oy-0.04:.3f}) {{{xt}}};")

        lines.append(rf"\node[font=\scriptsize] at ({ox+pw/2:.3f},{oy-0.26:.3f}) {{LongBench E2E TTFT p50 (ms)}};")
        if p_idx == 0:
            lines.append(rf"\node[rotate=90,font=\scriptsize] at ({ox-0.44:.3f},{oy+ph/2:.3f}) {{LongBench Pooled F1 ($N=150$)}};")

        # Raw-Text dashed reference line
        raw_f1 = pooled["raw_text"]["token_f1"]
        raw_ms = pooled["raw_text"]["e2e_ttft_ms"]["p50"]
        ry = map_y(raw_f1)
        lines.append(rf"\draw[black!65,dashed,line width=0.8pt] ({ox:.3f},{ry:.3f}) -- ({ox+pw:.3f},{ry:.3f});")
        lines.append(
            rf"\node[anchor=north east,font=\tiny,text=black!80,fill=white,fill opacity=0.85,text opacity=1,inner sep=1pt] at ({ox+pw-0.02:.3f},{ry-0.02:.3f}) {{Raw-Text: {raw_f1:.3f} ({raw_ms:,.0f}\,ms)}};"
        )

        # Compute Pareto frontier
        pts = [(pooled[a]["e2e_ttft_ms"]["p50"], pooled[a]["token_f1"]) for a, _, _, _ in arm_styles]
        frontier = []
        best = -1.0
        for ms, f1 in sorted(pts, key=lambda t: t[0]):
            if f1 > best:
                frontier.append((map_x(ms), map_y(f1)))
                best = f1
        if len(frontier) >= 2:
            f_path = " -- ".join(f"({fx:.3f},{fy:.3f})" for fx, fy in frontier)
            lines.append(rf"\draw[colBr15,densely dotted,line width=0.9pt] {f_path};")

        # Draw scatter points
        for arm_key, _, col, mk in arm_styles:
            cx = map_x(pooled[arm_key]["e2e_ttft_ms"]["p50"])
            cy = map_y(pooled[arm_key]["token_f1"])
            lines.append(draw_marker(cx, cy, col, mk))

        # Annotate Bridge-Dual 15%
        bd_f1 = pooled["bridge_dual_15pct"]["token_f1"]
        bd_ms = pooled["bridge_dual_15pct"]["e2e_ttft_ms"]["p50"]
        rec_pct = 100.0 * bd_f1 / raw_f1
        tx, ty = map_x(bd_ms), map_y(bd_f1)
        if m_key == "qwen3_1.7b":
            ax_x, ax_y = ox + pw * 0.42, oy + ph * 0.14
        elif m_key == "llama31_8b":
            ax_x, ax_y = ox + pw * 0.42, oy + ph * 0.67
        else:
            ax_x, ax_y = ox + pw * 0.44, oy + ph * 0.65
        lines.append(
            rf"\node[draw=colBr15,fill=colBr15!8,rounded corners=1.5pt,inner sep=1.6pt,align=center,font=\scriptsize\bfseries,text=colBr15!85!black] (bd{p_idx}) at ({ax_x:.3f},{ax_y:.3f}) {{Dual-15\%: {bd_f1:.3f}\\[-1pt]({rec_pct:.1f}\% of Raw)}};"
        )
        lines.append(rf"\draw[->,colBr15,line width=0.65pt] (bd{p_idx}.east) -- ({tx-0.03:.3f},{ty:.3f});")

    lines.extend([r"\end{tikzpicture}", r"\end{document}"])
    return _compile_tikz_pdf("\n".join(lines), FIG_DIR / "longbench_pareto.pdf")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    p1 = _generate_ttft_scaling_tikz(data)
    p2 = _generate_longbench_pareto_tikz(data)
    print(f"Generated vector PDFs:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()
