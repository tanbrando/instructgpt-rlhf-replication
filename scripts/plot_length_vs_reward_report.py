#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate a clean 2-panel 300 DPI Springer-ready Length vs Reward figure (PNG + SVG)
directly from `results/benchmark_full_300.csv` with high-contrast colors & distinct markers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.report_svg_utils import (
    draw_dashed_pil,
    draw_marker_pil,
    hex_rgba,
    load_font,
    svg_header,
    svg_marker,
    text_size,
)


def _fit_regression(xs: np.ndarray, ys: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    r = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else 0.0
    mean_l = float(np.mean(xs))
    slope, intercept = np.polyfit(xs, ys, 1)
    x_grid = np.linspace(max(0.0, float(np.min(xs))), min(128.0, float(np.max(xs))), 80)
    y_hat = slope * x_grid + intercept
    residuals = ys - (slope * xs + intercept)
    n = len(xs)
    s_err = float(np.sqrt(np.sum(residuals ** 2) / max(1, n - 2)))
    ssx = float(np.sum((xs - mean_l) ** 2)) + 1e-12
    ci = 1.96 * s_err * np.sqrt(1.0 / n + ((x_grid - mean_l) ** 2) / ssx)
    return r, mean_l, x_grid, y_hat, ci


def _draw_panel_pil(
    base_img: Image.Image,
    df: pd.DataFrame,
    specs: Sequence[Tuple[str, str, str, str, str, str]],
    box: Tuple[int, int, int, int],
    title: str,
    soft_band: Optional[Tuple[float, float]],
    font_title: ImageFont.ImageFont,
    font_lbl: ImageFont.ImageFont,
    font_ax: ImageFont.ImageFont,
    font_leg: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    bdraw = ImageDraw.Draw(base_img)

    tw, th = text_size(bdraw, title, font_title)
    bdraw.text((x0 + (x1 - x0 - tw) // 2, y0), title, fill="#111827", font=font_title)

    leg_y = y0 + th + 18
    leg_row_h = 44
    plot_left, plot_right = x0 + 112, x1 - 24
    plot_top, plot_bot = leg_y + len(specs) * leg_row_h + 26, y1 - 88
    xmin, xmax, ymin, ymax = -4.0, 134.0, -4.6, -0.7

    def tx(val: float) -> int:
        return int(round(plot_left + (val - xmin) / (xmax - xmin) * (plot_right - plot_left)))

    def ty(val: float) -> int:
        return int(round(plot_bot - (val - ymin) / (ymax - ymin) * (plot_bot - plot_top)))

    if soft_band is not None:
        sb0, sb1 = tx(soft_band[0]), tx(soft_band[1])
        odraw.rectangle([sb0, plot_top, sb1, plot_bot], fill=(16, 185, 129, 24))
        odraw.line([(sb0, plot_top), (sb0, plot_bot)], fill=(5, 150, 105, 115), width=2)
        odraw.line([(sb1, plot_top), (sb1, plot_bot)], fill=(5, 150, 105, 115), width=2)
        sb_txt = "Soft Band [30, 90]"
        stw, _ = text_size(bdraw, sb_txt, font_leg)
        odraw.text((sb0 + (sb1 - sb0 - stw) // 2, plot_top + 10), sb_txt, fill=(4, 120, 87, 230), font=font_leg)

    for xv in (0, 30, 60, 90, 120):
        odraw.line([(tx(xv), plot_top), (tx(xv), plot_bot)], fill=(229, 231, 235, 255), width=2)
    for yv in (-4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0):
        odraw.line([(plot_left, ty(yv)), (plot_right, ty(yv))], fill=(229, 231, 235, 255), width=2)

    for len_col, rew_col, _, hex_col, _, shape in specs:
        sub = df[[len_col, rew_col]].dropna()
        fill_pt, outline_pt = hex_rgba(hex_col, 118), hex_rgba(hex_col, 185)
        for xv, yv in zip(sub[len_col].to_numpy(dtype=np.float64), sub[rew_col].to_numpy(dtype=np.float64)):
            if xmin <= xv <= xmax and ymin <= yv <= ymax:
                draw_marker_pil(odraw, tx(xv), ty(yv), shape=shape, radius=6, fill=fill_pt, outline=outline_pt)

    leg_items: List[Tuple[str, str, str, str]] = []
    for len_col, rew_col, label, hex_col, lstyle, shape in specs:
        sub = df[[len_col, rew_col]].dropna()
        r, mean_l, x_grid, y_hat, ci = _fit_regression(sub[len_col].to_numpy(dtype=np.float64), sub[rew_col].to_numpy(dtype=np.float64))
        poly_pts = [(tx(gx), ty(gy + gci)) for gx, gy, gci in zip(x_grid, y_hat, ci)] + [
            (tx(gx), ty(gy - gci)) for gx, gy, gci in reversed(list(zip(x_grid, y_hat, ci)))
        ]
        odraw.polygon(poly_pts, fill=hex_rgba(hex_col, 44))
        line_pts = [(tx(gx), ty(gy)) for gx, gy in zip(x_grid, y_hat)]
        line_col = hex_rgba(hex_col, 255)
        if lstyle == "dashed":
            draw_dashed_pil(odraw, line_pts, line_col, width=5, dash_on=18, dash_off=10)
        elif lstyle == "dotted":
            draw_dashed_pil(odraw, line_pts, line_col, width=5, dash_on=6, dash_off=8)
        else:
            odraw.line(line_pts, fill=line_col, width=5)
        leg_items.append((f"{label}  (mean={mean_l:.1f} tok, r={r:+.3f})", hex_col, lstyle, shape))

    composited = Image.alpha_composite(base_img.convert("RGBA"), overlay)
    base_img.paste(composited.convert("RGB"))
    bdraw = ImageDraw.Draw(base_img)

    for i, (ltext, hex_col, lstyle, shape) in enumerate(leg_items):
        ly = leg_y + i * leg_row_h
        lx0, lx1 = plot_left + 12, plot_left + 68
        ymid = ly + leg_row_h // 2 - 2
        rgb = hex_rgba(hex_col, 255)[:3]
        if lstyle == "dashed":
            bdraw.line([(lx0, ymid), (lx0 + 20, ymid)], fill=rgb, width=4)
            bdraw.line([(lx0 + 36, ymid), (lx1, ymid)], fill=rgb, width=4)
        elif lstyle == "dotted":
            for sx in range(lx0, lx1, 11):
                bdraw.line([(sx, ymid), (min(sx + 5, lx1), ymid)], fill=rgb, width=4)
        else:
            bdraw.line([(lx0, ymid), (lx1, ymid)], fill=rgb, width=4)
        draw_marker_pil(bdraw, (lx0 + lx1) // 2, ymid, shape=shape, radius=7, fill=rgb, outline=(255, 255, 255))
        bdraw.text((lx1 + 14, ly + 2), ltext, fill="#1F2937", font=font_leg)

    bdraw.rectangle([plot_left, plot_top, plot_right, plot_bot], outline="#374151", width=2)
    for xv in (0, 30, 60, 90, 120):
        px = tx(xv)
        bdraw.line([(px, plot_bot), (px, plot_bot + 7)], fill="#374151", width=2)
        sw, _ = text_size(bdraw, str(xv), font_ax)
        bdraw.text((px - sw // 2, plot_bot + 10), str(xv), fill="#374151", font=font_ax)
    for yv in (-4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0):
        py = ty(yv)
        bdraw.line([(plot_left - 7, py), (plot_left, py)], fill="#374151", width=2)
        s = f"{yv:.1f}"
        sw, sh = text_size(bdraw, s, font_ax)
        bdraw.text((plot_left - sw - 12, py - sh // 2), s, fill="#374151", font=font_ax)

    xlbl = "Response Length (Tokens)"
    xw, _ = text_size(bdraw, xlbl, font_lbl)
    bdraw.text((plot_left + (plot_right - plot_left - xw) // 2, plot_bot + 46), xlbl, fill="#111827", font=font_lbl)


def _svg_panel(
    df: pd.DataFrame,
    specs: Sequence[Tuple[str, str, str, str, str, str]],
    box: Tuple[int, int, int, int],
    title: str,
    soft_band: Optional[Tuple[float, float]],
) -> str:
    x0, y0, x1, y1 = box
    parts: List[str] = [
        f'<text x="{(x0 + x1) / 2:.1f}" y="{y0 + 36}" text-anchor="middle" font-size="40" font-weight="bold" fill="#111827">{escape(title)}</text>'
    ]
    leg_y, leg_row_h = y0 + 58, 44
    plot_left, plot_right = x0 + 112, x1 - 24
    plot_top, plot_bot = leg_y + len(specs) * leg_row_h + 26, y1 - 88
    xmin, xmax, ymin, ymax = -4.0, 134.0, -4.6, -0.7

    def tx(val: float) -> float:
        return plot_left + (val - xmin) / (xmax - xmin) * (plot_right - plot_left)

    def ty(val: float) -> float:
        return plot_bot - (val - ymin) / (ymax - ymin) * (plot_bot - plot_top)

    if soft_band is not None:
        sb0, sb1 = tx(soft_band[0]), tx(soft_band[1])
        parts.append(f'<rect x="{sb0:.1f}" y="{plot_top}" width="{sb1 - sb0:.1f}" height="{plot_bot - plot_top}" fill="#10B981" fill-opacity="0.10" />')
        parts.append(f'<line x1="{sb0:.1f}" y1="{plot_top}" x2="{sb0:.1f}" y2="{plot_bot}" stroke="#059669" stroke-opacity="0.45" stroke-width="2" />')
        parts.append(f'<line x1="{sb1:.1f}" y1="{plot_top}" x2="{sb1:.1f}" y2="{plot_bot}" stroke="#059669" stroke-opacity="0.45" stroke-width="2" />')
        parts.append(f'<text x="{(sb0 + sb1) / 2:.1f}" y="{plot_top + 34}" text-anchor="middle" font-size="28" font-weight="bold" fill="#047857">Soft Band [30, 90]</text>')

    for xv in (0, 30, 60, 90, 120):
        parts.append(f'<line x1="{tx(xv):.1f}" y1="{plot_top}" x2="{tx(xv):.1f}" y2="{plot_bot}" stroke="#E5E7EB" stroke-width="1.5" />')
    for yv in (-4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0):
        parts.append(f'<line x1="{plot_left}" y1="{ty(yv):.1f}" x2="{plot_right}" y2="{ty(yv):.1f}" stroke="#E5E7EB" stroke-width="1.5" />')

    for len_col, rew_col, _, hex_col, _, shape in specs:
        sub = df[[len_col, rew_col]].dropna()
        for xv, yv in zip(sub[len_col].to_numpy(dtype=np.float64), sub[rew_col].to_numpy(dtype=np.float64)):
            if xmin <= xv <= xmax and ymin <= yv <= ymax:
                parts.append(svg_marker(tx(xv), ty(yv), shape, 6.0, hex_col, fill_opacity=0.48, stroke_opacity=0.75, stroke_col=hex_col, stroke_width=1.0))

    leg_items: List[Tuple[str, str, str, str]] = []
    for len_col, rew_col, label, hex_col, lstyle, shape in specs:
        sub = df[[len_col, rew_col]].dropna()
        r, mean_l, x_grid, y_hat, ci = _fit_regression(sub[len_col].to_numpy(dtype=np.float64), sub[rew_col].to_numpy(dtype=np.float64))
        poly_str = " ".join(
            [f"{tx(gx):.1f},{ty(gy + gci):.1f}" for gx, gy, gci in zip(x_grid, y_hat, ci)]
            + [f"{tx(gx):.1f},{ty(gy - gci):.1f}" for gx, gy, gci in reversed(list(zip(x_grid, y_hat, ci)))]
        )
        parts.append(f'<polygon points="{poly_str}" fill="{hex_col}" fill-opacity="0.18" />')
        dash_attr = ' stroke-dasharray="16,10"' if lstyle == "dashed" else (' stroke-dasharray="6,8"' if lstyle == "dotted" else "")
        line_str = " ".join(f"{tx(gx):.1f},{ty(gy):.1f}" for gx, gy in zip(x_grid, y_hat))
        parts.append(f'<polyline points="{line_str}" fill="none" stroke="{hex_col}" stroke-width="4.5"{dash_attr} />')
        leg_items.append((f"{label}  (mean={mean_l:.1f} tok, r={r:+.3f})", hex_col, lstyle, shape))

    for i, (ltext, hex_col, lstyle, shape) in enumerate(leg_items):
        ly = leg_y + i * leg_row_h
        lx0, lx1 = plot_left + 12, plot_left + 68
        ymid = ly + leg_row_h / 2.0 - 2
        dash_attr = ' stroke-dasharray="18,10"' if lstyle == "dashed" else (' stroke-dasharray="5,6"' if lstyle == "dotted" else "")
        parts.append(f'<line x1="{lx0}" y1="{ymid:.1f}" x2="{lx1}" y2="{ymid:.1f}" stroke="{hex_col}" stroke-width="4"{dash_attr} />')
        parts.append(svg_marker((lx0 + lx1) / 2.0, ymid, shape, 7.0, hex_col))
        parts.append(f'<text x="{lx1 + 14}" y="{ymid + 10:.1f}" font-size="30" font-weight="bold" fill="#1F2937">{escape(ltext)}</text>')

    parts.append(f'<rect x="{plot_left}" y="{plot_top}" width="{plot_right - plot_left}" height="{plot_bot - plot_top}" fill="none" stroke="#374151" stroke-width="2" />')
    for xv in (0, 30, 60, 90, 120):
        px = tx(xv)
        parts.append(f'<line x1="{px:.1f}" y1="{plot_bot}" x2="{px:.1f}" y2="{plot_bot + 7}" stroke="#374151" stroke-width="2" />')
        parts.append(f'<text x="{px:.1f}" y="{plot_bot + 36}" text-anchor="middle" font-size="29" fill="#374151">{xv}</text>')
    for yv in (-4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0):
        py = ty(yv)
        parts.append(f'<line x1="{plot_left - 7}" y1="{py:.1f}" x2="{plot_left}" y2="{py:.1f}" stroke="#374151" stroke-width="2" />')
        parts.append(f'<text x="{plot_left - 12}" y="{py + 9:.1f}" text-anchor="end" font-size="29" fill="#374151">{yv:.1f}</text>')
    parts.append(f'<text x="{(plot_left + plot_right) / 2:.1f}" y="{plot_bot + 76}" text-anchor="middle" font-size="34" font-weight="bold" fill="#111827">Response Length (Tokens)</text>')
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 2-panel Length vs Reward report figure (PNG + SVG)")
    parser.add_argument("--csv", type=str, default="results/benchmark_full_300.csv")
    parser.add_argument("--out", type=str, default="results/figures/fig4_length_vs_reward_report.png")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    width, height = 2600, 1160
    img = Image.new("RGB", (width, height), "#FFFFFF")
    font_title, font_lbl, font_ax, font_leg = load_font(42, True), load_font(34, True), load_font(30, False), load_font(31, True)

    panel_a = [
        ("len_sft", "reward_sft", "SFT (Dolly-15k)", "#0052CC", "dashed", "circle"),
        ("len_ppo_ptx", "reward_ppo_ptx", "PPO-ptx (γ=0.05)", "#EA580C", "solid", "diamond"),
    ]
    panel_b = [
        ("len_ppo_pure", "reward_ppo_pure", "PPO Pure (γ=0.0)", "#6D28D9", "dotted", "square"),
        ("len_lc_ppo_ptx", "reward_lc_ppo_ptx", "LC-PPO-ptx (Soft Band)", "#0284C7", "dashed", "triangle"),
        ("len_ppo_ptx_rm_v2", "reward_ppo_ptx_rm_v2", "PPO-ptx (RM_v2)", "#DC2626", "solid", "diamond"),
    ]

    _draw_panel_pil(img, df, panel_a, (40, 24, 1280, height - 20), "(a) Length Bias in SFT vs. PPO-ptx (RM1)", None, font_title, font_lbl, font_ax, font_leg)
    _draw_panel_pil(img, df, panel_b, (1320, 24, width - 20, height - 20), "(b) Length Control & Debiased RM Variants", (30.0, 90.0), font_title, font_lbl, font_ax, font_leg)

    y_lbl = "Frozen RM1 Score"
    tmp_draw = ImageDraw.Draw(img)
    yw, yh = text_size(tmp_draw, y_lbl, font_lbl)
    txt_img = Image.new("RGBA", (yw + 10, yh + 10), (255, 255, 255, 0))
    ImageDraw.Draw(txt_img).text((5, 5), y_lbl, fill="#111827", font=font_lbl)
    rot = txt_img.rotate(90, expand=True)
    img.paste(rot, (10, (height - rot.height) // 2 + 40), rot)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, dpi=(300, 300))

    svg_path = out_path.with_suffix(".svg")
    svg = svg_header(width, height)
    svg.append(_svg_panel(df, panel_a, (40, 24, 1280, height - 20), "(a) Length Bias in SFT vs. PPO-ptx (RM1)", None))
    svg.append(_svg_panel(df, panel_b, (1320, 24, width - 20, height - 20), "(b) Length Control & Debiased RM Variants", (30.0, 90.0)))
    svg.append(f'<text x="38" y="{height / 2 + 50:.1f}" transform="rotate(-90 38,{height / 2 + 50:.1f})" text-anchor="middle" font-size="34" font-weight="bold" fill="#111827">Frozen RM1 Score</text>')
    svg.append("</svg>")
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    print(f"Generated:\n  - {out_path}\n  - {svg_path}")


if __name__ == "__main__":
    main()
