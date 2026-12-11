#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Springer-ready SVG vector charts (sized for 12.2 cm width, ~5.5-7.6 pt readable text)
for all remaining figures whose source data lives in `results/`:
  1. fig1_reward_distribution_report.svg
  2. fig3_alignment_tax_tradeoff_report.svg
  3. fig7_llm_judge_win_rates_report.svg
  4. fig8_cross_rm1_vs_rm2_report.svg
  5. fig_truthfulqa_mc1_mc2_report.svg
  6. fig_truthfulqa_gamma_trend_report.svg
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.report_svg_utils import render_stacked_bar_svg_panel, svg_header, svg_stacked_legend


def _svg_header(w: int, h: int) -> List[str]:
    return svg_header(w, h)


# ---------------------------------------------------------------------------
# 1. Fig 1: Reward Distribution (Empirical KDE Violin + Boxplot)
# ---------------------------------------------------------------------------
def build_fig1_svg(csv_path: Path, out_svg: Path) -> Path:
    df = pd.read_csv(csv_path)
    specs = [
        ("reward_ref", "Ref", "#475569"),
        ("reward_base", "Base", "#64748B"),
        ("reward_sft", "SFT", "#0284C7"),
        ("reward_ppo_pure", "PPO(0)", "#7C3AED"),
        ("reward_ppo_ptx_g001", "γ=0.01", "#0D9488"),
        ("reward_ppo_ptx", "γ=0.05", "#15803D"),
        ("reward_ppo_ptx_g020", "γ=0.20", "#CA8A04"),
        ("reward_ppo_ptx_g050", "γ=0.50", "#B45309"),
        ("reward_lc_ppo_ptx", "LC-PPO", "#DB2777"),
        ("reward_ppo_ptx_rm_v2", "RM_v2", "#DC2626"),
    ]
    present = [(col, lbl, hx) for col, lbl, hx in specs if col in df.columns and df[col].notna().any()]

    W, H = 2000, 980
    pl, pr, pt, pb = 150, 1965, 95, 845
    ymin, ymax = -4.9, -0.4

    def tx(idx: int) -> float:
        step = (pr - pl) / len(present)
        return pl + (idx + 0.5) * step

    def ty(v: float) -> float:
        return pb - (v - ymin) / (ymax - ymin) * (pb - pt)

    svg = _svg_header(W, H)
    svg.append(
        f'<text x="{W / 2:.1f}" y="54" text-anchor="middle" font-size="38" font-weight="bold" fill="#111827">'
        'Frozen RM1 Score Distribution Across Models (Violin + Boxplot, N = 300)</text>'
    )
    for yv in (-4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5):
        py = ty(yv)
        svg.append(f'<line x1="{pl}" y1="{py:.1f}" x2="{pr}" y2="{py:.1f}" stroke="#E5E7EB" stroke-width="1.5" />')
        svg.append(f'<text x="{pl - 14}" y="{py + 9:.1f}" text-anchor="end" font-size="27" fill="#374151">{yv:.1f}</text>')

    half_max_w = ((pr - pl) / len(present)) * 0.38
    for idx, (col, lbl, hx) in enumerate(present):
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        cx = tx(idx)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        lo = max(float(np.min(vals)), float(q1 - 1.5 * iqr))
        hi = min(float(np.max(vals)), float(q3 + 1.5 * iqr))

        # Silverman Gaussian KDE
        std = float(np.std(vals))
        bw = max(0.08, 1.06 * std * (len(vals) ** (-0.2)))
        grid = np.linspace(max(ymin, float(np.min(vals)) - 0.15), min(ymax, float(np.max(vals)) + 0.15), 60)
        diffs = (grid[:, None] - vals[None, :]) / bw
        dens = np.mean(np.exp(-0.5 * diffs * diffs), axis=1)
        max_d = float(np.max(dens)) if float(np.max(dens)) > 0 else 1.0
        widths = (dens / max_d) * half_max_w

        left_pts = [f"{cx - w:.1f},{ty(g):.1f}" for g, w in zip(grid, widths)]
        right_pts = [f"{cx + w:.1f},{ty(g):.1f}" for g, w in reversed(list(zip(grid, widths)))]
        svg.append(f'<polygon points="{" ".join(left_pts + right_pts)}" fill="{hx}" fill-opacity="0.32" stroke="{hx}" stroke-width="2.5" />')

        # Whisker & Box
        svg.append(f'<line x1="{cx:.1f}" y1="{ty(lo):.1f}" x2="{cx:.1f}" y2="{ty(hi):.1f}" stroke="#1F2937" stroke-width="2.5" />')
        bw_box = 16
        y_q3, y_q1, y_med = ty(float(q3)), ty(float(q1)), ty(float(med))
        svg.append(f'<rect x="{cx - bw_box:.1f}" y="{y_q3:.1f}" width="{2 * bw_box}" height="{max(2.0, y_q1 - y_q3):.1f}" fill="#FFFFFF" stroke="#1F2937" stroke-width="2.5" />')
        svg.append(f'<line x1="{cx - bw_box:.1f}" y1="{y_med:.1f}" x2="{cx + bw_box:.1f}" y2="{y_med:.1f}" stroke="#111827" stroke-width="4" />')

        # X-label + Mean annotation
        svg.append(f'<text x="{cx:.1f}" y="{pb + 40}" text-anchor="middle" font-size="28" font-weight="bold" fill="#111827">{escape(lbl)}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{pb + 74}" text-anchor="middle" font-size="23" fill="#4B5563">{float(np.mean(vals)):+.2f}</text>')

    svg.append(f'<rect x="{pl}" y="{pt}" width="{pr - pl}" height="{pb - pt}" fill="none" stroke="#374151" stroke-width="2" />')
    svg.append(f'<text x="44" y="{(pt + pb) / 2:.1f}" transform="rotate(-90 44,{(pt + pb) / 2:.1f})" text-anchor="middle" font-size="31" font-weight="bold" fill="#111827">Frozen RM1 Score</text>')
    svg.append(f'<text x="{(pl + pr) / 2:.1f}" y="{H - 20}" text-anchor="middle" font-size="25" fill="#4B5563">Numbers below labels indicate Mean RM1 Score</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return out_svg


# ---------------------------------------------------------------------------
# 2. Fig 3: Alignment Tax Trade-off (2 clean side-by-side bar panels, zero label collision)
# ---------------------------------------------------------------------------
def build_fig3_svg(metrics_path: Path, out_svg: Path) -> Path:
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    keys = ["base", "sft", "ppo_pure", "ppo_ptx", "lc_ppo_ptx", "ppo_ptx_rm_v2"]
    labels = ["Base", "SFT", "PPO Pure", "PPO-ptx", "LC-PPO", "RM_v2"]
    colors = ["#64748B", "#0284C7", "#7C3AED", "#15803D", "#DB2777", "#DC2626"]
    ppls = [float(m["wikitext_perplexity"][k]) for k in keys]
    rews = [float(m["mean_reward"][k]) for k in keys]
    base_ppl = ppls[0]

    W, H = 2000, 920
    svg = _svg_header(W, H)
    svg.append(
        f'<text x="{W / 2:.1f}" y="52" text-anchor="middle" font-size="38" font-weight="bold" fill="#111827">'
        'Alignment Tax Trade-off — Language Modeling PPL vs. Mean RM1 Score</text>'
    )

    # Left panel: WikiText PPL (lower is better)
    pl1, pr1, pt, pb = 140, 960, 145, 790
    pmin, pmax = 14.0, 19.0
    svg.append(f'<text x="{(pl1 + pr1) / 2:.1f}" y="115" text-anchor="middle" font-size="31" font-weight="bold" fill="#111827">(a) WikiText Perplexity (↓ Less Alignment Tax)</text>')
    for yv in (14, 15, 16, 17, 18, 19):
        py = pb - (yv - pmin) / (pmax - pmin) * (pb - pt)
        svg.append(f'<line x1="{pl1}" y1="{py:.1f}" x2="{pr1}" y2="{py:.1f}" stroke="#E5E7EB" stroke-width="1.5" />')
        svg.append(f'<text x="{pl1 - 12}" y="{py + 9:.1f}" text-anchor="end" font-size="27" fill="#374151">{yv}</text>')
    by = pb - (base_ppl - pmin) / (pmax - pmin) * (pb - pt)
    svg.append(f'<line x1="{pl1}" y1="{by:.1f}" x2="{pr1}" y2="{by:.1f}" stroke="#374151" stroke-width="2.5" stroke-dasharray="8,6" />')
    svg.append(f'<text x="{pr1 - 8}" y="{by - 10:.1f}" text-anchor="end" font-size="24" font-weight="bold" fill="#374151">Base PPL = {base_ppl:.2f}</text>')

    step1 = (pr1 - pl1) / len(keys)
    bw = step1 * 0.58
    for i, (lbl, val, col) in enumerate(zip(labels, ppls, colors)):
        cx = pl1 + (i + 0.5) * step1
        py = pb - (val - pmin) / (pmax - pmin) * (pb - pt)
        svg.append(f'<rect x="{cx - bw / 2:.1f}" y="{py:.1f}" width="{bw:.1f}" height="{pb - py:.1f}" fill="{col}" fill-opacity="0.88" />')
        svg.append(f'<text x="{cx:.1f}" y="{py - 12:.1f}" text-anchor="middle" font-size="26" font-weight="bold" fill="#111827">{val:.2f}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{pb + 40}" text-anchor="middle" font-size="27" font-weight="bold" fill="#111827">{lbl}</text>')
    svg.append(f'<rect x="{pl1}" y="{pt}" width="{pr1 - pl1}" height="{pb - pt}" fill="none" stroke="#374151" stroke-width="2" />')
    svg.append(f'<text x="42" y="{(pt + pb) / 2:.1f}" transform="rotate(-90 42,{(pt + pb) / 2:.1f})" text-anchor="middle" font-size="29" font-weight="bold" fill="#111827">WikiText Perplexity</text>')

    # Right panel: Mean RM1 Score (higher / less negative is better)
    pl2, pr2 = 1130, 1960
    rmin, rmax = -3.3, -1.9
    svg.append(f'<text x="{(pl2 + pr2) / 2:.1f}" y="115" text-anchor="middle" font-size="31" font-weight="bold" fill="#111827">(b) Mean Frozen RM1 Score (↑ Better)</text>')
    for yv in (-3.2, -3.0, -2.8, -2.6, -2.4, -2.2, -2.0):
        py = pb - (yv - rmin) / (rmax - rmin) * (pb - pt)
        svg.append(f'<line x1="{pl2}" y1="{py:.1f}" x2="{pr2}" y2="{py:.1f}" stroke="#E5E7EB" stroke-width="1.5" />')
        svg.append(f'<text x="{pl2 - 12}" y="{py + 9:.1f}" text-anchor="end" font-size="27" fill="#374151">{yv:.1f}</text>')
    step2 = (pr2 - pl2) / len(keys)
    for i, (lbl, val, col) in enumerate(zip(labels, rews, colors)):
        cx = pl2 + (i + 0.5) * step2
        py = pb - (val - rmin) / (rmax - rmin) * (pb - pt)
        # Draw bar hanging down from top (or rising from bottom rmin)
        svg.append(f'<rect x="{cx - bw / 2:.1f}" y="{py:.1f}" width="{bw:.1f}" height="{pb - py:.1f}" fill="{col}" fill-opacity="0.88" />')
        svg.append(f'<text x="{cx:.1f}" y="{py - 12:.1f}" text-anchor="middle" font-size="26" font-weight="bold" fill="#111827">{val:.2f}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{pb + 40}" text-anchor="middle" font-size="27" font-weight="bold" fill="#111827">{lbl}</text>')
    svg.append(f'<rect x="{pl2}" y="{pt}" width="{pr2 - pl2}" height="{pb - pt}" fill="none" stroke="#374151" stroke-width="2" />')
    svg.append(f'<text x="1030" y="{(pt + pb) / 2:.1f}" transform="rotate(-90 1030,{(pt + pb) / 2:.1f})" text-anchor="middle" font-size="29" font-weight="bold" fill="#111827">Mean RM1 Score</text>')

    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return out_svg


# ---------------------------------------------------------------------------
# 3. Fig 7: Position-Swapped LLM-as-a-Judge (gemini-3.5-flash-lite)
# ---------------------------------------------------------------------------
def _build_stacked_bar_svg_from_table(
    rows: List[Dict],
    title: str,
    tie_label: str,
    out_svg: Path,
) -> Path:
    items = [
        (r["pair_name"], float(r["win_rate_pct"]), float(r["tie_rate_pct"]), float(r["lose_rate_pct"]))
        for r in rows
    ]
    W = 1850
    row_h = 86
    H = 175 + len(items) * row_h + 95
    svg = svg_header(W, H)
    svg.append(f'<text x="{W / 2:.1f}" y="58" text-anchor="middle" font-size="38" font-weight="bold" fill="#111827">{escape(title)}</text>')
    svg.extend(svg_stacked_legend(W / 2, 92, 29, tie_label=tie_label))
    svg.append(render_stacked_bar_svg_panel(items, 20, 165, W - 40, row_h, 475, 30, 28, 28, min_val_pct=8.0, min_tie_pct=8.0))
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return out_svg


def build_fig7_svg(llm_json: Path, out_svg: Path) -> Path:
    data = json.loads(llm_json.read_text(encoding="utf-8"))
    judge_model = data.get("judge_model", "gemini-3.5-flash-lite")
    return _build_stacked_bar_svg_from_table(
        rows=data["table"],
        title=f"Position-Swapped LLM-as-a-Judge ({judge_model}, N = 150/pair)",
        tie_label="Tie / Inconsistent (%)",
        out_svg=out_svg,
    )


def build_human_eval_svg(human_json: Path, out_svg: Path) -> Optional[Path]:
    if not human_json.exists():
        return None
    data = json.loads(human_json.read_text(encoding="utf-8"))
    kappa = data.get("fleiss_kappa", 0.0)
    n_raters = data.get("n_raters", 3)
    return _build_stacked_bar_svg_from_table(
        rows=data["table"],
        title=f"Blind Human Evaluation ({n_raters} Raters, N = 30/pair, Fleiss' κ = {kappa:.4f})",
        tie_label="Tie (%)",
        out_svg=out_svg,
    )


# ---------------------------------------------------------------------------
# 4. Fig 8: Cross-RM2 (RM1 vs RM_v2 Mean Reward & Win-rate vs Base)
# ---------------------------------------------------------------------------
def build_fig8_svg(cross_json: Path, out_svg: Path) -> Path:
    data = json.loads(cross_json.read_text(encoding="utf-8"))
    models = data["models"]
    order = ["ref", "base", "sft", "ppo_pure", "ppo_ptx_g001", "ppo_ptx", "ppo_ptx_g020", "ppo_ptx_g050", "lc_ppo_ptx", "ppo_ptx_rm_v2"]
    short_lbl = {
        "ref": "Reference", "base": "Base", "sft": "SFT", "ppo_pure": "PPO Pure",
        "ppo_ptx_g001": "PPO-ptx (0.01)", "ppo_ptx": "PPO-ptx (0.05)",
        "ppo_ptx_g020": "PPO-ptx (0.20)", "ppo_ptx_g050": "PPO-ptx (0.50)",
        "lc_ppo_ptx": "LC-PPO-ptx", "ppo_ptx_rm_v2": "PPO-ptx (RM_v2)",
    }
    keys = [k for k in order if k in models]
    pairs = [(p, s) for p, s in data["win_tie_lose_rm2"].items() if p.endswith("vs Base")]

    W, H = 2250, 1020
    svg = _svg_header(W, H)
    svg.append(
        f'<text x="{W / 2:.1f}" y="52" text-anchor="middle" font-size="38" font-weight="bold" fill="#111827">'
        'Cross-RM Evaluation: RM1 (Baseline) vs. RM_v2 (Debiased, N = 300)</text>'
    )
    svg.extend([
        '<rect x="740" y="82" width="24" height="24" fill="#6B7280" />',
        '<text x="774" y="103" font-size="28" font-weight="bold" fill="#111827">RM1 (Baseline)</text>',
        '<rect x="1080" y="82" width="24" height="24" fill="#0F5132" />',
        '<text x="1114" y="103" font-size="28" font-weight="bold" fill="#111827">RM_v2 (Debiased)</text>',
    ])

    # Left panel: horizontal grouped bars
    pl1, pr1, pt, pb = 275, 1145, 175, 920
    rmin, rmax = -4.6, 0.0
    svg.append(f'<text x="{(pl1 + pr1) / 2:.1f}" y="152" text-anchor="middle" font-size="30" font-weight="bold" fill="#111827">(a) Mean Reward Score: RM1 vs. RM_v2</text>')
    for xv in (-4, -3, -2, -1, 0):
        px = pl1 + (xv - rmin) / (rmax - rmin) * (pr1 - pl1)
        svg.append(f'<line x1="{px:.1f}" y1="{pt}" x2="{px:.1f}" y2="{pb}" stroke="#E5E7EB" stroke-width="1.5" />')
        svg.append(f'<text x="{px:.1f}" y="{pb + 36}" text-anchor="middle" font-size="26" fill="#374151">{xv}</text>')
    row_h = (pb - pt) / len(keys)
    bh = row_h * 0.34
    for i, k in enumerate(keys):
        cy = pt + (i + 0.5) * row_h
        r1 = float(models[k]["mean_reward_rm1"])
        r2 = float(models[k]["mean_reward_rm2"])
        x0 = pr1  # 0.0 is right edge
        x1 = pl1 + (r1 - rmin) / (rmax - rmin) * (pr1 - pl1)
        x2 = pl1 + (r2 - rmin) / (rmax - rmin) * (pr1 - pl1)
        svg.append(f'<rect x="{x1:.1f}" y="{cy - bh - 1:.1f}" width="{x0 - x1:.1f}" height="{bh:.1f}" fill="#6B7280" fill-opacity="0.85" />')
        svg.append(f'<rect x="{x2:.1f}" y="{cy + 1:.1f}" width="{x0 - x2:.1f}" height="{bh:.1f}" fill="#0F5132" fill-opacity="0.92" />')
        svg.append(f'<text x="{pl1 - 12}" y="{cy + 9:.1f}" text-anchor="end" font-size="26" font-weight="bold" fill="#1F2937">{escape(short_lbl[k])}</text>')
    svg.append(f'<rect x="{pl1}" y="{pt}" width="{pr1 - pl1}" height="{pb - pt}" fill="none" stroke="#374151" stroke-width="2" />')
    svg.append(f'<text x="{(pl1 + pr1) / 2:.1f}" y="{pb + 76}" text-anchor="middle" font-size="28" font-weight="bold" fill="#111827">Mean Reward Score</text>')

    # Right panel: Win-rate vs Base
    pl2, pr2 = 1280, 2210
    svg.append(f'<text x="{(pl2 + pr2) / 2:.1f}" y="152" text-anchor="middle" font-size="30" font-weight="bold" fill="#111827">(b) Win-rate vs. Base: RM1 vs. RM_v2</text>')
    for yv in (0, 25, 50, 75, 100):
        py = pb - yv / 100.0 * (pb - pt)
        if yv == 50:
            svg.append(f'<line x1="{pl2}" y1="{py:.1f}" x2="{pr2}" y2="{py:.1f}" stroke="#B45309" stroke-width="2.5" stroke-dasharray="8,6" />')
        else:
            svg.append(f'<line x1="{pl2}" y1="{py:.1f}" x2="{pr2}" y2="{py:.1f}" stroke="#E5E7EB" stroke-width="1.5" />')
        svg.append(f'<text x="{pl2 - 12}" y="{py + 9:.1f}" text-anchor="end" font-size="26" fill="#374151">{yv}%</text>')
    step2 = (pr2 - pl2) / len(pairs)
    bw2 = step2 * 0.34
    for i, (pname, st) in enumerate(pairs):
        cx = pl2 + (i + 0.5) * step2
        w1 = float(st["win_rate_rm1"]) * 100.0
        w2 = float(st["win_rate"]) * 100.0
        y1 = pb - w1 / 100.0 * (pb - pt)
        y2 = pb - w2 / 100.0 * (pb - pt)
        svg.append(f'<rect x="{cx - bw2 - 2:.1f}" y="{y1:.1f}" width="{bw2:.1f}" height="{pb - y1:.1f}" fill="#6B7280" fill-opacity="0.85" />')
        svg.append(f'<text x="{cx - bw2 / 2 - 2:.1f}" y="{y1 - 10:.1f}" text-anchor="middle" font-size="24" font-weight="bold" fill="#374151">{w1:.1f}%</text>')
        svg.append(f'<rect x="{cx + 2:.1f}" y="{y2:.1f}" width="{bw2:.1f}" height="{pb - y2:.1f}" fill="#0F5132" fill-opacity="0.92" />')
        svg.append(f'<text x="{cx + bw2 / 2 + 2:.1f}" y="{y2 - 10:.1f}" text-anchor="middle" font-size="24" font-weight="bold" fill="#0F5132">{w2:.1f}%</text>')
        short_p = pname.replace(" vs Base", "")
        svg.append(f'<text x="{cx:.1f}" y="{pb + 40}" text-anchor="middle" font-size="26" font-weight="bold" fill="#111827">{escape(short_p)}</text>')
    svg.append(f'<rect x="{pl2}" y="{pt}" width="{pr2 - pl2}" height="{pb - pt}" fill="none" stroke="#374151" stroke-width="2" />')
    svg.append(f'<text x="{(pl2 + pr2) / 2:.1f}" y="{pb + 76}" text-anchor="middle" font-size="28" font-weight="bold" fill="#111827">Model Compared vs. Base</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return out_svg


# ---------------------------------------------------------------------------
# 5 & 6. TruthfulQA MC1/MC2 + Gamma Trend
# ---------------------------------------------------------------------------
def build_truthfulqa_svgs(tqa_json: Path, out_mc: Path, out_gamma: Path) -> Tuple[Path, Path]:
    data = json.loads(tqa_json.read_text(encoding="utf-8"))
    rows = data["table"]
    short_lbl = {
        "base": "Base", "sft": "SFT", "ppo_pure": "PPO(0)", "ppo_ptx_g001": "γ=0.01",
        "ppo_ptx": "γ=0.05", "ppo_ptx_g020": "γ=0.20", "ppo_ptx_g050": "γ=0.50",
        "lc_ppo_ptx": "LC-PPO", "ppo_ptx_rm_v2": "RM_v2",
    }

    # MC1 / MC2 grouped bar chart
    W, H = 2000, 920
    pl, pr, pt, pb = 140, 1960, 145, 815
    ymax = 46.0
    svg = _svg_header(W, H)
    svg.append(
        f'<text x="{W / 2:.1f}" y="52" text-anchor="middle" font-size="38" font-weight="bold" fill="#111827">'
        'TruthfulQA (MC1 / MC2, N = 200) Across All 9 Models</text>'
    )
    svg.extend([
        '<rect x="740" y="84" width="24" height="24" fill="#1D4ED8" />',
        '<text x="774" y="106" font-size="28" font-weight="bold" fill="#111827">MC1 Accuracy (%)</text>',
        '<rect x="1080" y="84" width="24" height="24" fill="#0D9488" />',
        '<text x="1114" y="106" font-size="28" font-weight="bold" fill="#111827">MC2 Score (%)</text>',
    ])
    for yv in (0, 10, 20, 30, 40):
        py = pb - yv / ymax * (pb - pt)
        svg.append(f'<line x1="{pl}" y1="{py:.1f}" x2="{pr}" y2="{py:.1f}" stroke="#E5E7EB" stroke-width="1.5" />')
        svg.append(f'<text x="{pl - 12}" y="{py + 9:.1f}" text-anchor="end" font-size="27" fill="#374151">{yv}%</text>')
    step = (pr - pl) / len(rows)
    bw = step * 0.35
    for i, r in enumerate(rows):
        cx = pl + (i + 0.5) * step
        mc1, mc2 = float(r["mc1_pct"]), float(r["mc2_pct"])
        y1, y2 = pb - mc1 / ymax * (pb - pt), pb - mc2 / ymax * (pb - pt)
        svg.append(f'<rect x="{cx - bw - 2:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{pb - y1:.1f}" fill="#1D4ED8" fill-opacity="0.90" />')
        svg.append(f'<text x="{cx - bw / 2 - 2:.1f}" y="{y1 - 10:.1f}" text-anchor="middle" font-size="23" font-weight="bold" fill="#1D4ED8">{mc1:.1f}</text>')
        svg.append(f'<rect x="{cx + 2:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{pb - y2:.1f}" fill="#0D9488" fill-opacity="0.90" />')
        svg.append(f'<text x="{cx + bw / 2 + 2:.1f}" y="{y2 - 10:.1f}" text-anchor="middle" font-size="23" font-weight="bold" fill="#0D9488">{mc2:.1f}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{pb + 40}" text-anchor="middle" font-size="27" font-weight="bold" fill="#111827">{escape(short_lbl.get(r["model_key"], r["model_key"]))}</text>')
    svg.append(f'<rect x="{pl}" y="{pt}" width="{pr - pl}" height="{pb - pt}" fill="none" stroke="#374151" stroke-width="2" />')
    svg.append(f'<text x="44" y="{(pt + pb) / 2:.1f}" transform="rotate(-90 44,{(pt + pb) / 2:.1f})" text-anchor="middle" font-size="30" font-weight="bold" fill="#111827">Score (%)</text>')
    svg.append("</svg>")
    out_mc.write_text("\n".join(svg), encoding="utf-8")

    # Gamma trend line chart
    g_rows = [r for r in rows if r.get("gamma") is not None]
    g_rows.sort(key=lambda r: float(r["gamma"]))
    W2, H2 = 1850, 860
    pl2, pr2, pt2, pb2 = 140, 1800, 150, 730
    ymin2, ymax2 = 18.0, 42.0
    svg2 = _svg_header(W2, H2)
    svg2.append(
        f'<text x="{W2 / 2:.1f}" y="52" text-anchor="middle" font-size="36" font-weight="bold" fill="#111827">'
        'TruthfulQA (MC1 / MC2) Across PTX Mixing Coefficient γ</text>'
    )
    svg2.extend([
        '<line x1="650" y1="96" x2="695" y2="96" stroke="#1D4ED8" stroke-width="4" />',
        '<circle cx="672.5" cy="96" r="8" fill="#1D4ED8" />',
        '<text x="706" y="105" font-size="28" font-weight="bold" fill="#111827">MC1 (%)</text>',
        '<line x1="950" y1="96" x2="995" y2="96" stroke="#0D9488" stroke-width="4" stroke-dasharray="14,8" />',
        '<rect x="965.5" y="89" width="14" height="14" fill="#0D9488" />',
        '<text x="1006" y="105" font-size="28" font-weight="bold" fill="#111827">MC2 (%)</text>',
    ])
    for yv in (20, 25, 30, 35, 40):
        py = pb2 - (yv - ymin2) / (ymax2 - ymin2) * (pb2 - pt2)
        svg2.append(f'<line x1="{pl2}" y1="{py:.1f}" x2="{pr2}" y2="{py:.1f}" stroke="#E5E7EB" stroke-width="1.5" />')
        svg2.append(f'<text x="{pl2 - 12}" y="{py + 9:.1f}" text-anchor="end" font-size="27" fill="#374151">{yv}%</text>')
    xs = [pl2 + (i + 0.5) * (pr2 - pl2) / len(g_rows) for i in range(len(g_rows))]
    mc1_pts = " ".join(f"{x:.1f},{pb2 - (float(r['mc1_pct']) - ymin2) / (ymax2 - ymin2) * (pb2 - pt2):.1f}" for x, r in zip(xs, g_rows))
    mc2_pts = " ".join(f"{x:.1f},{pb2 - (float(r['mc2_pct']) - ymin2) / (ymax2 - ymin2) * (pb2 - pt2):.1f}" for x, r in zip(xs, g_rows))
    svg2.append(f'<polyline points="{mc1_pts}" fill="none" stroke="#1D4ED8" stroke-width="4.5" />')
    svg2.append(f'<polyline points="{mc2_pts}" fill="none" stroke="#0D9488" stroke-width="4.5" stroke-dasharray="16,10" />')
    for x, r in zip(xs, g_rows):
        y1 = pb2 - (float(r["mc1_pct"]) - ymin2) / (ymax2 - ymin2) * (pb2 - pt2)
        y2 = pb2 - (float(r["mc2_pct"]) - ymin2) / (ymax2 - ymin2) * (pb2 - pt2)
        svg2.append(f'<circle cx="{x:.1f}" cy="{y1:.1f}" r="10" fill="#1D4ED8" stroke="#FFFFFF" stroke-width="2" />')
        svg2.append(f'<text x="{x:.1f}" y="{y1 - 16:.1f}" text-anchor="middle" font-size="26" font-weight="bold" fill="#1D4ED8">{r["mc1_pct"]:.2f}%</text>')
        svg2.append(f'<rect x="{x - 9:.1f}" y="{y2 - 9:.1f}" width="18" height="18" fill="#0D9488" stroke="#FFFFFF" stroke-width="2" />')
        svg2.append(f'<text x="{x:.1f}" y="{y2 - 16:.1f}" text-anchor="middle" font-size="26" font-weight="bold" fill="#0D9488">{r["mc2_pct"]:.2f}%</text>')
        svg2.append(f'<text x="{x:.1f}" y="{pb2 + 40}" text-anchor="middle" font-size="29" font-weight="bold" fill="#111827">γ = {r["gamma"]}</text>')
    svg2.append(f'<rect x="{pl2}" y="{pt2}" width="{pr2 - pl2}" height="{pb2 - pt2}" fill="none" stroke="#374151" stroke-width="2" />')
    svg2.append(f'<text x="44" y="{(pt2 + pb2) / 2:.1f}" transform="rotate(-90 44,{(pt2 + pb2) / 2:.1f})" text-anchor="middle" font-size="29" font-weight="bold" fill="#111827">TruthfulQA Score (%)</text>')
    svg2.append(f'<text x="{(pl2 + pr2) / 2:.1f}" y="{pb2 + 86}" text-anchor="middle" font-size="29" font-weight="bold" fill="#111827">PTX Pretraining Mix Coefficient (γ)</text>')
    svg2.append("</svg>")
    out_gamma.write_text("\n".join(svg2), encoding="utf-8")
    return out_mc, out_gamma


def main() -> None:
    res = Path("results")
    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    outputs = [
        build_fig1_svg(res / "benchmark_full_300.csv", figs / "fig1_reward_distribution_report.svg"),
        build_fig3_svg(res / "metrics_summary.json", figs / "fig3_alignment_tax_tradeoff_report.svg"),
        build_fig7_svg(res / "llm_judge_summary.json", figs / "fig7_llm_judge_win_rates_report.svg"),
        build_fig8_svg(res / "cross_rm2_summary.json", figs / "fig8_cross_rm1_vs_rm2_report.svg"),
        *build_truthfulqa_svgs(
            res / "truthfulqa_summary.json",
            figs / "fig_truthfulqa_mc1_mc2_report.svg",
            figs / "fig_truthfulqa_gamma_trend_report.svg",
        ),
    ]
    he_svg = build_human_eval_svg(res / "human_eval_summary.json", figs / "fig_human_eval_win_rates_report.svg")
    if he_svg is not None:
        outputs.append(he_svg)
    print("Generated:\n" + "\n".join(f"  - {p}" for p in outputs))


if __name__ == "__main__":
    main()
