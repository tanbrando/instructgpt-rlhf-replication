#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Springer-ready horizontal Win/Tie/Lose bar charts from `results/metrics_summary.json`.

Produces PNG (300 DPI) + SVG vector versions:
  - `fig2_win_rate_compact_report.{png,svg}` (13 key pairwise comparisons)
  - `fig2_win_rate_2col_report.{png,svg}` (all 32 comparisons in 2 columns)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.report_svg_utils import (
    LOSE_COLOR,
    TIE_COLOR,
    WIN_COLOR,
    hex_rgb,
    load_font,
    render_stacked_bar_svg_panel,
    svg_header,
    svg_stacked_legend,
    text_size,
)


COMPACT_PAIRS: List[str] = [
    "PPO vs Base",
    "PPO vs SFT",
    "PPO-ptx vs Base",
    "PPO-ptx vs SFT",
    "PPO-ptx vs PPO",
    "PPO-ptx vs Ref",
    "LC-PPO-ptx vs Base",
    "LC-PPO-ptx vs PPO",
    "LC-PPO-ptx vs PPO-ptx",
    "PPO-ptx (RM_v2) vs Base",
    "PPO-ptx (RM_v2) vs SFT",
    "PPO-ptx (RM_v2) vs PPO-ptx",
    "PPO-ptx (RM_v2) vs LC-PPO-ptx",
]


def _to_pct_tuples(items: Sequence[Tuple[str, Dict[str, float]]]) -> List[Tuple[str, float, float, float]]:
    return [
        (lbl, float(st["win_rate"]) * 100.0, float(st["tie_rate"]) * 100.0, float(st["lose_rate"]) * 100.0)
        for lbl, st in items
    ]


def _draw_panel_pil(
    draw: ImageDraw.ImageDraw,
    items: Sequence[Tuple[str, Dict[str, float]]],
    x0: int,
    y0: int,
    panel_w: int,
    row_h: int,
    label_w: int,
    font_lbl: ImageFont.ImageFont,
    font_val: ImageFont.ImageFont,
    font_ax: ImageFont.ImageFont,
    panel_title: str | None = None,
) -> int:
    pad_right = 24
    bar_x0 = x0 + label_w
    bar_w = panel_w - label_w - pad_right
    cur_y = y0

    if panel_title:
        tw, th = text_size(draw, panel_title, font_lbl)
        draw.text((bar_x0 + (bar_w - tw) // 2, cur_y), panel_title, fill="#111827", font=font_lbl)
        cur_y += th + 16

    chart_top = cur_y
    bar_h = max(22, int(row_h * 0.64))

    for pct in (0, 25, 50, 75, 100):
        gx = bar_x0 + int(round(bar_w * pct / 100.0))
        if pct == 50:
            y_end = chart_top + len(items) * row_h
            for dy in range(chart_top, y_end, 14):
                draw.line([(gx, dy), (gx, min(dy + 8, y_end))], fill="#374151", width=3)
        else:
            draw.line([(gx, chart_top), (gx, chart_top + len(items) * row_h)], fill="#E5E7EB", width=2)

    win_rgb, tie_rgb, lose_rgb = hex_rgb(WIN_COLOR), hex_rgb(TIE_COLOR), hex_rgb(LOSE_COLOR)
    for idx, (label, w_pct, t_pct, l_pct) in enumerate(_to_pct_tuples(items)):
        cy = chart_top + idx * row_h
        by0 = cy + (row_h - bar_h) // 2
        by1 = by0 + bar_h

        w_px = int(round(bar_w * w_pct / 100.0))
        t_px = int(round(bar_w * t_pct / 100.0))
        l_px = bar_w - w_px - t_px

        lw, lh = text_size(draw, label, font_lbl)
        draw.text((bar_x0 - lw - 16, cy + (row_h - lh) // 2), label, fill="#1F2937", font=font_lbl)

        if w_px > 0:
            draw.rectangle([bar_x0, by0, bar_x0 + w_px, by1], fill=win_rgb)
        if t_px > 0:
            draw.rectangle([bar_x0 + w_px, by0, bar_x0 + w_px + t_px, by1], fill=tie_rgb)
        if l_px > 0:
            draw.rectangle([bar_x0 + w_px + t_px, by0, bar_x0 + bar_w, by1], fill=lose_rgb)
        draw.rectangle([bar_x0, by0, bar_x0 + bar_w, by1], outline="#FFFFFF", width=2)

        if w_pct >= 11.0:
            txt = f"{w_pct:.1f}%"
            tw, th = text_size(draw, txt, font_val)
            if tw + 8 <= w_px:
                draw.text((bar_x0 + (w_px - tw) // 2, by0 + (bar_h - th) // 2 - 1), txt, fill="#FFFFFF", font=font_val)
        if t_pct >= 9.0:
            txt = f"{t_pct:.1f}%"
            tw, th = text_size(draw, txt, font_val)
            if tw + 6 <= t_px:
                draw.text((bar_x0 + w_px + (t_px - tw) // 2, by0 + (bar_h - th) // 2 - 1), txt, fill="#111827", font=font_val)
        if l_pct >= 11.0:
            txt = f"{l_pct:.1f}%"
            tw, th = text_size(draw, txt, font_val)
            if tw + 8 <= l_px:
                draw.text((bar_x0 + w_px + t_px + (l_px - tw) // 2, by0 + (bar_h - th) // 2 - 1), txt, fill="#111827", font=font_val)

    chart_bot = chart_top + len(items) * row_h
    draw.line([(bar_x0, chart_bot), (bar_x0 + bar_w, chart_bot)], fill="#4B5563", width=2)
    draw.line([(bar_x0, chart_top), (bar_x0, chart_bot)], fill="#4B5563", width=2)

    for pct in (0, 25, 50, 75, 100):
        gx = bar_x0 + int(round(bar_w * pct / 100.0))
        draw.line([(gx, chart_bot), (gx, chart_bot + 8)], fill="#4B5563", width=2)
        ptxt = f"{pct}%"
        pw, _ = text_size(draw, ptxt, font_ax)
        draw.text((gx - pw // 2, chart_bot + 12), ptxt, fill="#374151", font=font_ax)

    return chart_bot + 54


def _draw_legend_pil(draw: ImageDraw.ImageDraw, cx: int, y: int, font: ImageFont.ImageFont) -> int:
    entries = [
        (WIN_COLOR, "Model 1 Win (%)"),
        (TIE_COLOR, "Tie (%)"),
        (LOSE_COLOR, "Model 2 Win (%)"),
    ]
    box, gap = 24, 42
    widths = [text_size(draw, lbl, font) for _, lbl in entries]
    total_w = sum(box + 10 + lw + gap for lw, _ in widths) - gap
    cur_x = cx - total_w // 2
    max_h = 0
    for (color, lbl), (lw, lh) in zip(entries, widths):
        draw.rectangle([cur_x, y + 2, cur_x + box, y + 2 + box], fill=hex_rgb(color))
        draw.text((cur_x + box + 10, y), lbl, fill="#111827", font=font)
        cur_x += box + 10 + lw + gap
        max_h = max(max_h, lh, box)
    return y + max_h + 24


def render_compact(wtl: Dict[str, Dict[str, float]], out_path: Path) -> Path:
    items = [(k, wtl[k]) for k in COMPACT_PAIRS if k in wtl]
    width, row_h, label_w = 1800, 78, 485
    height = 170 + len(items) * row_h + 126
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    font_title = load_font(42, bold=True)
    title = "Pairwise Win / Tie / Lose by Frozen RM1 (Key Comparisons, N = 300)"
    tw, th = text_size(draw, title, font_title)
    draw.text(((width - tw) // 2, 26), title, fill="#111827", font=font_title)
    y_after_legend = _draw_legend_pil(draw, width // 2, 26 + th + 20, load_font(31, bold=True))

    _draw_panel_pil(
        draw, items, 16, y_after_legend + 8, width - 32, row_h, label_w,
        load_font(33, bold=True), load_font(31, bold=True), load_font(31, bold=False),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, dpi=(300, 300))
    return out_path


def render_two_columns(wtl: Dict[str, Dict[str, float]], out_path: Path) -> Path:
    all_items = list(wtl.items())
    mid = (len(all_items) + 1) // 2
    left_items, right_items = all_items[:mid], all_items[mid:]
    width, row_h = 2380, 64
    label_w_left, label_w_right = 375, 445
    height = 190 + max(len(left_items), len(right_items)) * row_h + 146

    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    font_title = load_font(42, bold=True)
    title = "Pairwise Win / Tie / Lose by Frozen RM1 — All 32 Pairs (N = 300)"
    tw, th = text_size(draw, title, font_title)
    draw.text(((width - tw) // 2, 22), title, fill="#111827", font=font_title)
    y_after_legend = _draw_legend_pil(draw, width // 2, 22 + th + 16, load_font(29, bold=True))

    col_gap, left_panel_w = 18, 1120
    right_panel_w = width - 32 - col_gap - left_panel_w
    fl, fv, fa = load_font(29, bold=True), load_font(25, bold=True), load_font(27, bold=False)
    _draw_panel_pil(draw, left_items, 16, y_after_legend + 8, left_panel_w, row_h, label_w_left, fl, fv, fa, "(a) Baseline & γ-Sweep (0.01 – 0.20)")
    _draw_panel_pil(draw, right_items, 16 + left_panel_w + col_gap, y_after_legend + 8, right_panel_w, row_h, label_w_right, fl, fv, fa, "(b) γ = 0.50, LC-PPO-ptx & PPO-ptx (RM_v2)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, dpi=(300, 300))
    return out_path


def render_compact_svg(wtl: Dict[str, Dict[str, float]], out_path: Path) -> Path:
    items = _to_pct_tuples([(k, wtl[k]) for k in COMPACT_PAIRS if k in wtl])
    width, row_h, label_w = 1800, 78, 485
    height = 170 + len(items) * row_h + 126
    svg = svg_header(width, height)
    svg.append(f'<text x="{width / 2}" y="62" text-anchor="middle" font-size="40" font-weight="bold" fill="#111827">Pairwise Win / Tie / Lose by Frozen RM1 (Key Comparisons, N = 300)</text>')
    svg.extend(svg_stacked_legend(width / 2, 96, 30))
    svg.append(render_stacked_bar_svg_panel(items, 16, 170, width - 32, row_h, label_w, 32, 30, 30))
    svg.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg), encoding="utf-8")
    return out_path


def render_two_columns_svg(wtl: Dict[str, Dict[str, float]], out_path: Path) -> Path:
    all_items = list(wtl.items())
    mid = (len(all_items) + 1) // 2
    left_items, right_items = _to_pct_tuples(all_items[:mid]), _to_pct_tuples(all_items[mid:])
    width, row_h = 2380, 64
    label_w_left, label_w_right = 375, 445
    height = 190 + max(len(left_items), len(right_items)) * row_h + 146
    col_gap, left_panel_w = 18, 1120
    right_panel_w = width - 32 - col_gap - left_panel_w

    svg = svg_header(width, height)
    svg.append(f'<text x="{width / 2}" y="58" text-anchor="middle" font-size="40" font-weight="bold" fill="#111827">Pairwise Win / Tie / Lose by Frozen RM1 — All 32 Pairs (N = 300)</text>')
    svg.extend(svg_stacked_legend(width / 2, 92, 28))
    svg.append(render_stacked_bar_svg_panel(left_items, 16, 148, left_panel_w, row_h, label_w_left, 28, 24, 26, panel_title="(a) Baseline & γ-Sweep (0.01 – 0.20)"))
    svg.append(render_stacked_bar_svg_panel(right_items, 16 + left_panel_w + col_gap, 148, right_panel_w, row_h, label_w_right, 28, 24, 26, panel_title="(b) γ = 0.50, LC-PPO-ptx & PPO-ptx (RM_v2)"))
    svg.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Springer-friendly Win/Tie/Lose charts (PNG + SVG)")
    parser.add_argument("--metrics", type=str, default="results/metrics_summary.json")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()

    wtl = json.loads(Path(args.metrics).read_text(encoding="utf-8"))["win_tie_lose"]
    out_dir = Path(args.out_dir)
    outputs = [
        render_compact(wtl, out_dir / "fig2_win_rate_compact_report.png"),
        render_compact_svg(wtl, out_dir / "fig2_win_rate_compact_report.svg"),
        render_two_columns(wtl, out_dir / "fig2_win_rate_2col_report.png"),
        render_two_columns_svg(wtl, out_dir / "fig2_win_rate_2col_report.svg"),
    ]
    print("Generated:\n" + "\n".join(f"  - {p}" for p in outputs))


if __name__ == "__main__":
    main()
