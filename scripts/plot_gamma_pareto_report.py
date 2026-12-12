#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate a clean, zero-overlap Springer-ready gamma-Sweep Pareto figure (PNG 300 DPI + SVG)
from `results/gamma_sweep_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.report_svg_utils import (
    draw_dashed_pil,
    draw_marker_pil,
    hex_rgb,
    load_font,
    svg_header,
    svg_marker,
    text_size,
)


def render_both(data: Dict, out_png: Path, out_svg: Path) -> None:
    pts = data["gamma_sweep_points"]
    lc = data.get("lc_ppo_ptx_point")
    rm2 = data.get("ppo_ptx_rm_v2_point")
    base_ppl = float(data["base_wikitext_ppl"])

    x_labels = ["γ = 0.0", "γ = 0.01", "γ = 0.05", "γ = 0.20", "γ = 0.50"]
    xs_idx = [0.0, 1.0, 2.0, 3.0, 4.0]
    rews = [float(p["mean_reward"]) for p in pts]
    ppls = [float(p["wikitext_ppl"]) for p in pts]

    W, H = 2200, 1220
    plot_left, plot_right, plot_top, plot_bot = 205, 1985, 235, 1045
    xmin, xmax = -0.35, 4.35
    y_l_min, y_l_max = -3.18, -2.18
    y_r_min, y_r_max = 14.2, 19.2

    def tx(x: float) -> float:
        return plot_left + (x - xmin) / (xmax - xmin) * (plot_right - plot_left)

    def ty_l(y: float) -> float:
        return plot_bot - (y - y_l_min) / (y_l_max - y_l_min) * (plot_bot - plot_top)

    def ty_r(y: float) -> float:
        return plot_bot - (y - y_r_min) / (y_r_max - y_r_min) * (plot_bot - plot_top)

    COL_REW, COL_PPL, COL_BASE = "#0F4C81", "#C62828", "#6B7280"
    COL_LC_R, COL_LC_P = "#059669", "#D97706"
    COL_V2_R, COL_V2_P = "#7C3AED", "#0284C7"

    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    f_title, f_ax_lbl = load_font(42, True), load_font(34, True)
    f_tick, f_val, f_leg = load_font(30, False), load_font(28, True), load_font(28, True)

    title = "γ-Sweep Pareto Trade-off — Mean Reward (↑) vs. WikiText Perplexity (↓)"
    tw, _ = text_size(draw, title, f_title)
    draw.text(((W - tw) // 2, 22), title, fill="#111827", font=f_title)

    leg_row1 = [
        (COL_REW, "circle", "solid", "Mean RM1 Reward (↑)"),
        (COL_PPL, "diamond", "dashed", "WikiText PPL (↓)"),
        (COL_BASE, None, "dotted", f"Base PPL ({base_ppl:.2f})"),
    ]
    leg_row2 = []
    if lc:
        leg_row2.append((COL_LC_R, "star", None, f"LC-PPO-ptx RM1 ({lc['mean_reward']:.3f})"))
        leg_row2.append((COL_LC_P, "square", None, f"LC-PPO-ptx PPL ({lc['wikitext_ppl']:.2f})"))
    if rm2:
        leg_row2.append((COL_V2_R, "triangle_up", None, f"PPO-ptx RM_v2 RM1 ({rm2['mean_reward']:.3f})"))
        leg_row2.append((COL_V2_P, "triangle_down", None, f"PPO-ptx RM_v2 PPL ({rm2['wikitext_ppl']:.2f})"))

    def draw_leg_row_pil(entries, y_mid: int) -> None:
        gap = 36
        sizes = [text_size(draw, lbl, f_leg)[0] for _, _, _, lbl in entries]
        total = sum(48 + lw + gap for lw in sizes) - gap
        cx = (W - total) // 2
        for (hx, shp, ls, lbl), lw in zip(entries, sizes):
            rgb = hex_rgb(hx)
            if ls == "solid":
                draw.line([(cx, y_mid), (cx + 38, y_mid)], fill=rgb, width=4)
            elif ls == "dashed":
                draw.line([(cx, y_mid), (cx + 14, y_mid)], fill=rgb, width=4)
                draw.line([(cx + 22, y_mid), (cx + 38, y_mid)], fill=rgb, width=4)
            elif ls == "dotted":
                for sx in range(cx, cx + 38, 10):
                    draw.line([(sx, y_mid), (sx + 4, y_mid)], fill=rgb, width=4)
            if shp:
                draw_marker_pil(draw, cx + 19, y_mid, shp, 9, rgb)
            draw.text((cx + 46, y_mid - 13), lbl, fill="#1F2937", font=f_leg)
            cx += 48 + lw + gap

    draw_leg_row_pil(leg_row1, 102)
    draw_leg_row_pil(leg_row2, 156)

    for xv in xs_idx:
        px = int(round(tx(xv)))
        draw.line([(px, plot_top), (px, plot_bot)], fill="#E5E7EB", width=2)
    for yv in (-3.0, -2.8, -2.6, -2.4, -2.2):
        py = int(round(ty_l(yv)))
        draw.line([(plot_left, py), (plot_right, py)], fill="#E5E7EB", width=2)

    by = int(round(ty_r(base_ppl)))
    draw_dashed_pil(draw, [(plot_left, by), (plot_right, by)], hex_rgb(COL_BASE), width=3, dash_on=6, dash_off=8)

    rew_pts_px = [(int(round(tx(x))), int(round(ty_l(y)))) for x, y in zip(xs_idx, rews)]
    ppl_pts_px = [(int(round(tx(x))), int(round(ty_r(y)))) for x, y in zip(xs_idx, ppls)]
    draw.line(rew_pts_px, fill=hex_rgb(COL_REW), width=5)
    draw_dashed_pil(draw, ppl_pts_px, hex_rgb(COL_PPL), width=5, dash_on=18, dash_off=10)

    for (px, py), val in zip(rew_pts_px, rews):
        draw_marker_pil(draw, px, py, "circle", 12, hex_rgb(COL_REW))
        txt = f"{val:.3f}"
        tw0, th0 = text_size(draw, txt, f_val)
        draw.text((px - tw0 // 2, py - th0 - 16), txt, fill=hex_rgb(COL_REW), font=f_val)

    for (px, py), val in zip(ppl_pts_px, ppls):
        draw_marker_pil(draw, px, py, "diamond", 12, hex_rgb(COL_PPL))
        txt = f"{val:.2f}"
        tw0, th0 = text_size(draw, txt, f_val)
        ly = py + 18
        draw.rectangle([px - tw0 // 2 - 6, ly - 3, px + tw0 // 2 + 6, ly + th0 + 4], fill="#FFFFFF", outline=hex_rgb(COL_PPL), width=2)
        draw.text((px - tw0 // 2, ly), txt, fill=hex_rgb(COL_PPL), font=f_val)

    if lc:
        lx = int(round(tx(1.82)))
        lry, lpy = int(round(ty_l(float(lc["mean_reward"])))), int(round(ty_r(float(lc["wikitext_ppl"]))))
        draw_marker_pil(draw, lx, lry, "star", 13, hex_rgb(COL_LC_R))
        t1 = f"{lc['mean_reward']:.3f}"
        w1, h1 = text_size(draw, t1, f_val)
        draw.text((lx - w1 // 2, lry - h1 - 16), t1, fill=hex_rgb(COL_LC_R), font=f_val)
        draw_marker_pil(draw, lx, lpy, "square", 11, hex_rgb(COL_LC_P))
        t2 = f"{lc['wikitext_ppl']:.2f}"
        w2, h2 = text_size(draw, t2, f_val)
        draw.text((lx - w2 - 16, lpy - h2 // 2), t2, fill=hex_rgb(COL_LC_P), font=f_val)

    if rm2:
        rx = int(round(tx(2.18)))
        rry, rpy = int(round(ty_l(float(rm2["mean_reward"])))), int(round(ty_r(float(rm2["wikitext_ppl"]))))
        draw_marker_pil(draw, rx, rry, "triangle_up", 12, hex_rgb(COL_V2_R))
        t1 = f"{rm2['mean_reward']:.3f}"
        _, h1 = text_size(draw, t1, f_val)
        draw.text((rx + 18, rry - h1 // 2), t1, fill=hex_rgb(COL_V2_R), font=f_val)
        draw_marker_pil(draw, rx, rpy, "triangle_down", 12, hex_rgb(COL_V2_P))
        t2 = f"{rm2['wikitext_ppl']:.2f}"
        _, h2 = text_size(draw, t2, f_val)
        draw.text((rx + 18, rpy - h2 // 2), t2, fill=hex_rgb(COL_V2_P), font=f_val)

    draw.rectangle([plot_left, plot_top, plot_right, plot_bot], outline="#374151", width=2)
    for xv, lbl in zip(xs_idx, x_labels):
        px = int(round(tx(xv)))
        draw.line([(px, plot_bot), (px, plot_bot + 8)], fill="#374151", width=2)
        tw0, _ = text_size(draw, lbl, f_ax_lbl)
        draw.text((px - tw0 // 2, plot_bot + 16), lbl, fill="#111827", font=f_ax_lbl)
    for yv in (-3.0, -2.8, -2.6, -2.4, -2.2):
        py = int(round(ty_l(yv)))
        draw.line([(plot_left - 8, py), (plot_left, py)], fill=hex_rgb(COL_REW), width=2)
        s = f"{yv:.1f}"
        sw, sh = text_size(draw, s, f_tick)
        draw.text((plot_left - sw - 14, py - sh // 2), s, fill=hex_rgb(COL_REW), font=f_tick)
    for yv in (15, 16, 17, 18, 19):
        py = int(round(ty_r(yv)))
        draw.line([(plot_right, py), (plot_right + 8, py)], fill=hex_rgb(COL_PPL), width=2)
        _, sh = text_size(draw, str(yv), f_tick)
        draw.text((plot_right + 14, py - sh // 2), str(yv), fill=hex_rgb(COL_PPL), font=f_tick)

    xl = "PTX Pretraining Mix Coefficient (γ)"
    xw, _ = text_size(draw, xl, f_ax_lbl)
    draw.text((plot_left + (plot_right - plot_left - xw) // 2, plot_bot + 62), xl, fill="#111827", font=f_ax_lbl)

    def paste_rot(text: str, x_pos: int, angle: int, col: Tuple[int, int, int]) -> None:
        tw0, th0 = text_size(draw, text, f_ax_lbl)
        ti = Image.new("RGBA", (tw0 + 12, th0 + 12), (255, 255, 255, 0))
        ImageDraw.Draw(ti).text((6, 6), text, fill=col, font=f_ax_lbl)
        rot = ti.rotate(angle, expand=True)
        img.paste(rot, (x_pos, (plot_top + plot_bot - rot.height) // 2), rot)

    paste_rot("Mean RM1 Score (↑ Better)", 36, 90, hex_rgb(COL_REW))
    paste_rot("WikiText Perplexity (↓ Better)", W - 82, 270, hex_rgb(COL_PPL))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, dpi=(300, 300))

    # --- SVG Render ---
    svg: List[str] = svg_header(W, H)
    svg.append(f'<text x="{W / 2:.1f}" y="58" text-anchor="middle" font-size="40" font-weight="bold" fill="#111827">{escape(title)}</text>')

    def svg_leg_row(entries, y_mid: float) -> None:
        approx_w = sum(52 + len(lbl) * 15.0 + 30 for _, _, _, lbl in entries) - 30
        cx = (W - approx_w) / 2.0
        for hx, shp, ls, lbl in entries:
            if ls == "solid":
                svg.append(f'<line x1="{cx:.1f}" y1="{y_mid:.1f}" x2="{cx + 38:.1f}" y2="{y_mid:.1f}" stroke="{hx}" stroke-width="4" />')
            elif ls == "dashed":
                svg.append(f'<line x1="{cx:.1f}" y1="{y_mid:.1f}" x2="{cx + 38:.1f}" y2="{y_mid:.1f}" stroke="{hx}" stroke-width="4" stroke-dasharray="14,8" />')
            elif ls == "dotted":
                svg.append(f'<line x1="{cx:.1f}" y1="{y_mid:.1f}" x2="{cx + 38:.1f}" y2="{y_mid:.1f}" stroke="{hx}" stroke-width="4" stroke-dasharray="5,7" />')
            if shp:
                svg.append(svg_marker(cx + 19, y_mid, shp, 9, hx))
            svg.append(f'<text x="{cx + 46:.1f}" y="{y_mid + 9:.1f}" font-size="27" font-weight="bold" fill="#1F2937">{escape(lbl)}</text>')
            cx += 52 + len(lbl) * 15.0 + 30

    svg_leg_row(leg_row1, 102)
    svg_leg_row(leg_row2, 156)

    for xv in xs_idx:
        svg.append(f'<line x1="{tx(xv):.1f}" y1="{plot_top}" x2="{tx(xv):.1f}" y2="{plot_bot}" stroke="#E5E7EB" stroke-width="1.5" />')
    for yv in (-3.0, -2.8, -2.6, -2.4, -2.2):
        svg.append(f'<line x1="{plot_left}" y1="{ty_l(yv):.1f}" x2="{plot_right}" y2="{ty_l(yv):.1f}" stroke="#E5E7EB" stroke-width="1.5" />')

    svg.append(f'<line x1="{plot_left}" y1="{ty_r(base_ppl):.1f}" x2="{plot_right}" y2="{ty_r(base_ppl):.1f}" stroke="{COL_BASE}" stroke-width="3" stroke-dasharray="6,8" />')
    svg.append(f'<polyline points="{" ".join(f"{tx(x):.1f},{ty_l(y):.1f}" for x, y in zip(xs_idx, rews))}" fill="none" stroke="{COL_REW}" stroke-width="4.5" />')
    svg.append(f'<polyline points="{" ".join(f"{tx(x):.1f},{ty_r(y):.1f}" for x, y in zip(xs_idx, ppls))}" fill="none" stroke="{COL_PPL}" stroke-width="4.5" stroke-dasharray="16,10" />')

    for x, val in zip(xs_idx, rews):
        px, py = tx(x), ty_l(val)
        svg.append(svg_marker(px, py, "circle", 12, COL_REW))
        svg.append(f'<text x="{px:.1f}" y="{py - 20:.1f}" text-anchor="middle" font-size="27" font-weight="bold" fill="{COL_REW}">{val:.3f}</text>')
    for x, val in zip(xs_idx, ppls):
        px, py = tx(x), ty_r(val)
        svg.append(svg_marker(px, py, "diamond", 12, COL_PPL))
        svg.append(f'<rect x="{px - 44:.1f}" y="{py + 16:.1f}" width="88" height="34" rx="4" fill="#FFFFFF" stroke="{COL_PPL}" stroke-width="1.5" />')
        svg.append(f'<text x="{px:.1f}" y="{py + 42:.1f}" text-anchor="middle" font-size="26" font-weight="bold" fill="{COL_PPL}">{val:.2f}</text>')

    if lc:
        lx = tx(1.82)
        lry, lpy = ty_l(float(lc["mean_reward"])), ty_r(float(lc["wikitext_ppl"]))
        svg.append(svg_marker(lx, lry, "star", 13, COL_LC_R))
        svg.append(f'<text x="{lx:.1f}" y="{lry - 18:.1f}" text-anchor="middle" font-size="27" font-weight="bold" fill="{COL_LC_R}">{lc["mean_reward"]:.3f}</text>')
        svg.append(svg_marker(lx, lpy, "square", 11, COL_LC_P))
        svg.append(f'<text x="{lx - 18:.1f}" y="{lpy + 9:.1f}" text-anchor="end" font-size="27" font-weight="bold" fill="{COL_LC_P}">{lc["wikitext_ppl"]:.2f}</text>')

    if rm2:
        rx = tx(2.18)
        rry, rpy = ty_l(float(rm2["mean_reward"])), ty_r(float(rm2["wikitext_ppl"]))
        svg.append(svg_marker(rx, rry, "triangle_up", 12, COL_V2_R))
        svg.append(f'<text x="{rx + 18:.1f}" y="{rry + 9:.1f}" text-anchor="start" font-size="27" font-weight="bold" fill="{COL_V2_R}">{rm2["mean_reward"]:.3f}</text>')
        svg.append(svg_marker(rx, rpy, "triangle_down", 12, COL_V2_P))
        svg.append(f'<text x="{rx + 18:.1f}" y="{rpy + 9:.1f}" text-anchor="start" font-size="27" font-weight="bold" fill="{COL_V2_P}">{rm2["wikitext_ppl"]:.2f}</text>')

    svg.append(f'<rect x="{plot_left}" y="{plot_top}" width="{plot_right - plot_left}" height="{plot_bot - plot_top}" fill="none" stroke="#374151" stroke-width="2" />')
    for xv, lbl in zip(xs_idx, x_labels):
        px = tx(xv)
        svg.append(f'<line x1="{px:.1f}" y1="{plot_bot}" x2="{px:.1f}" y2="{plot_bot + 8}" stroke="#374151" stroke-width="2" />')
        svg.append(f'<text x="{px:.1f}" y="{plot_bot + 44}" text-anchor="middle" font-size="32" font-weight="bold" fill="#111827">{escape(lbl)}</text>')
    for yv in (-3.0, -2.8, -2.6, -2.4, -2.2):
        py = ty_l(yv)
        svg.append(f'<line x1="{plot_left - 8}" y1="{py:.1f}" x2="{plot_left}" y2="{py:.1f}" stroke="{COL_REW}" stroke-width="2" />')
        svg.append(f'<text x="{plot_left - 14}" y="{py + 10:.1f}" text-anchor="end" font-size="29" fill="{COL_REW}">{yv:.1f}</text>')
    for yv in (15, 16, 17, 18, 19):
        py = ty_r(yv)
        svg.append(f'<line x1="{plot_right}" y1="{py:.1f}" x2="{plot_right + 8}" y2="{py:.1f}" stroke="{COL_PPL}" stroke-width="2" />')
        svg.append(f'<text x="{plot_right + 14}" y="{py + 10:.1f}" text-anchor="start" font-size="29" fill="{COL_PPL}">{yv}</text>')

    svg.append(f'<text x="{(plot_left + plot_right) / 2:.1f}" y="{plot_bot + 96}" text-anchor="middle" font-size="33" font-weight="bold" fill="#111827">PTX Pretraining Mix Coefficient (γ)</text>')
    svg.append(f'<text x="58" y="{(plot_top + plot_bot) / 2:.1f}" transform="rotate(-90 58,{(plot_top + plot_bot) / 2:.1f})" text-anchor="middle" font-size="33" font-weight="bold" fill="{COL_REW}">Mean RM1 Score (↑ Better)</text>')
    svg.append(f'<text x="{W - 58}" y="{(plot_top + plot_bot) / 2:.1f}" transform="rotate(90 {W - 58},{(plot_top + plot_bot) / 2:.1f})" text-anchor="middle" font-size="33" font-weight="bold" fill="{COL_PPL}">WikiText Perplexity (↓ Better)</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render clean gamma-Sweep Pareto figure (PNG + SVG)")
    parser.add_argument("--json", type=str, default="results/gamma_sweep_summary.json")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()

    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_png, out_svg = out_dir / "fig6_gamma_pareto_report.png", out_dir / "fig6_gamma_pareto_report.svg"
    render_both(data, out_png, out_svg)
    print(f"Generated:\n  - {out_png}\n  - {out_svg}")


if __name__ == "__main__":
    main()
