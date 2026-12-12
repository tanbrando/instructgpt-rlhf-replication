#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared SVG & Pillow rendering primitives for Springer-ready report figures.
Provides consistent typography, grayscale-safe palettes, marker shapes,
dashed lines, and stacked Win/Tie/Lose bar panels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

from PIL import ImageDraw, ImageFont


FONT_REG = (
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
)
FONT_BOLD = (
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
)

# Grayscale-distinct 3-tier palette for Win / Tie / Lose stacked bars
WIN_COLOR = "#1B5E20"   # Deep emerald (darkest, white text)
TIE_COLOR = "#E5E7EB"   # Very light gray (lightest, dark text)
LOSE_COLOR = "#F87171"  # Bright coral red (medium luminance, dark text)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load TrueType Arial/Segoe/Calibri font with default fallback."""
    for path in (FONT_BOLD if bold else FONT_REG):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    """Return `(width, height)` bounding box for `text`."""
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def hex_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert `#RRGGBB` to `(r, g, b)`."""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def hex_rgba(hex_color: str, alpha: int) -> Tuple[int, int, int, int]:
    """Convert `#RRGGBB` and `alpha` in `[0, 255]` to `(r, g, b, a)`."""
    r, g, b = hex_rgb(hex_color)
    return (r, g, b, alpha)


def svg_header(width: int, height: int) -> List[str]:
    """Return opening `<svg>` tag and white background `<rect>`."""
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="Arial, Helvetica, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" />',
    ]


def draw_marker_pil(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    shape: str,
    radius: int,
    fill: Tuple[int, ...],
    outline: Optional[Tuple[int, ...]] = (255, 255, 255),
) -> None:
    """Draw a vector-like marker shape (`circle`, `square`, `diamond`, `triangle`, `triangle_up`, `triangle_down`, `star`) on PIL."""
    if shape == "circle":
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=fill, outline=outline, width=2)
    elif shape == "square":
        s = int(round(radius * 0.9))
        draw.rectangle([cx - s, cy - s, cx + s, cy + s], fill=fill, outline=outline, width=2)
    elif shape == "diamond":
        d = int(round(radius * 1.18))
        draw.polygon([(cx, cy - d), (cx + d, cy), (cx, cy + d), (cx - d, cy)], fill=fill, outline=outline)
    elif shape in ("triangle", "triangle_up"):
        d = int(round(radius * 1.18))
        draw.polygon([(cx, cy - d), (cx + d, cy + d - 1), (cx - d, cy + d - 1)], fill=fill, outline=outline)
    elif shape == "triangle_down":
        d = int(round(radius * 1.18))
        draw.polygon([(cx - d, cy - d + 1), (cx + d, cy - d + 1), (cx, cy + d)], fill=fill, outline=outline)
    elif shape == "star":
        d = int(round(radius * 1.28))
        m = int(round(radius * 0.48))
        pts = [
            (cx, cy - d), (cx + m, cy - m), (cx + d, cy), (cx + m, cy + m),
            (cx, cy + d), (cx - m, cy + m), (cx - d, cy), (cx - m, cy - m),
        ]
        draw.polygon(pts, fill=fill, outline=outline)


def svg_marker(
    cx: float,
    cy: float,
    shape: str,
    radius: float,
    hex_col: str,
    fill_opacity: float = 1.0,
    stroke_opacity: float = 1.0,
    stroke_col: str = "#FFFFFF",
    stroke_width: float = 2.0,
) -> str:
    """Return an SVG element string for the requested marker shape."""
    style = (
        f'fill="{hex_col}" fill-opacity="{fill_opacity}" '
        f'stroke="{stroke_col}" stroke-opacity="{stroke_opacity}" stroke-width="{stroke_width}"'
    )
    if shape == "circle":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" {style} />'
    if shape == "square":
        s = radius * 0.9
        return f'<rect x="{cx - s:.1f}" y="{cy - s:.1f}" width="{2 * s:.1f}" height="{2 * s:.1f}" {style} />'
    if shape == "diamond":
        d = radius * 1.18
        pts = f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} {cx:.1f},{cy + d:.1f} {cx - d:.1f},{cy:.1f}"
        return f'<polygon points="{pts}" {style} />'
    if shape in ("triangle", "triangle_up"):
        d = radius * 1.18
        pts = f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy + d - 1:.1f} {cx - d:.1f},{cy + d - 1:.1f}"
        return f'<polygon points="{pts}" {style} />'
    if shape == "triangle_down":
        d = radius * 1.18
        pts = f"{cx - d:.1f},{cy - d + 1:.1f} {cx + d:.1f},{cy - d + 1:.1f} {cx:.1f},{cy + d:.1f}"
        return f'<polygon points="{pts}" {style} />'
    d, m = radius * 1.28, radius * 0.48
    pts = " ".join(
        f"{px:.1f},{py:.1f}"
        for px, py in [
            (cx, cy - d), (cx + m, cy - m), (cx + d, cy), (cx + m, cy + m),
            (cx, cy + d), (cx - m, cy + m), (cx - d, cy), (cx - m, cy - m),
        ]
    )
    return f'<polygon points="{pts}" {style} />'


def draw_dashed_pil(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[int, int]],
    fill: Tuple[int, ...],
    width: int,
    dash_on: int = 16,
    dash_off: int = 10,
) -> None:
    """Draw a dashed polyline on PIL Draw context."""
    if len(pts) < 2:
        return
    acc = 0.0
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        dx, dy = x2 - x1, y2 - y1
        seg = float((dx * dx + dy * dy) ** 0.5)
        if seg < 1e-6:
            continue
        pos = 0.0
        while pos < seg:
            cyc = dash_on + dash_off
            mod = (acc + pos) % cyc
            if mod < dash_on:
                step = min(dash_on - mod, seg - pos)
                draw.line(
                    [(x1 + dx * pos / seg, y1 + dy * pos / seg), (x1 + dx * (pos + step) / seg, y1 + dy * (pos + step) / seg)],
                    fill=fill,
                    width=width,
                )
            else:
                step = min(cyc - mod, seg - pos)
            pos += step
        acc += seg


def svg_stacked_legend(
    cx: float,
    y: float,
    font_size: int,
    tie_label: str = "Tie (%)",
) -> List[str]:
    """Return centered SVG legend elements for Win / Tie / Lose stacked bars."""
    entries = [
        (WIN_COLOR, "Model 1 Win (%)", False),
        (TIE_COLOR, tie_label, True),
        (LOSE_COLOR, "Model 2 Win (%)", False),
    ]
    char_w = font_size * 0.54
    gap = 34
    total_w = sum(24 + 10 + len(lbl) * char_w + gap for _, lbl, _ in entries) - gap
    cur_x = cx - total_w / 2.0
    parts: List[str] = []
    for col, lbl, border in entries:
        stroke = ' stroke="#9CA3AF" stroke-width="1"' if border else ""
        parts.append(f'<rect x="{cur_x:.1f}" y="{y:.1f}" width="24" height="24" fill="{col}"{stroke} />')
        parts.append(
            f'<text x="{cur_x + 34:.1f}" y="{y + 21:.1f}" font-size="{font_size}" '
            f'font-weight="bold" fill="#111827">{escape(lbl)}</text>'
        )
        cur_x += 24 + 10 + len(lbl) * char_w + gap
    return parts


def render_stacked_bar_svg_panel(
    items: Sequence[Tuple[str, float, float, float]],
    x0: int,
    y0: int,
    panel_w: int,
    row_h: int,
    label_w: int,
    lbl_size: int,
    val_size: int,
    ax_size: int,
    min_val_pct: float = 10.5,
    min_tie_pct: float = 8.5,
    panel_title: Optional[str] = None,
) -> str:
    """
    Render a horizontal 100%-stacked Win/Tie/Lose bar panel in SVG.
    `items`: sequence of `(pair_label, win_pct, tie_pct, lose_pct)` in `[0, 100]`.
    """
    pad_right = 24
    bar_x0 = x0 + label_w
    bar_w = panel_w - label_w - pad_right
    cur_y = y0
    parts: List[str] = []

    if panel_title:
        parts.append(
            f'<text x="{bar_x0 + bar_w / 2:.1f}" y="{cur_y + lbl_size}" '
            f'text-anchor="middle" font-size="{lbl_size}" font-weight="bold" fill="#111827">{escape(panel_title)}</text>'
        )
        cur_y += lbl_size + 22

    chart_top = cur_y
    chart_bot = chart_top + len(items) * row_h
    bar_h = max(24, int(row_h * 0.64))

    for pct in (0, 25, 50, 75, 100):
        gx = bar_x0 + bar_w * pct / 100.0
        if pct == 50:
            parts.append(
                f'<line x1="{gx:.1f}" y1="{chart_top}" x2="{gx:.1f}" y2="{chart_bot}" '
                f'stroke="#374151" stroke-width="2.5" stroke-dasharray="8,6" />'
            )
        else:
            parts.append(
                f'<line x1="{gx:.1f}" y1="{chart_top}" x2="{gx:.1f}" y2="{chart_bot}" '
                f'stroke="#E5E7EB" stroke-width="1.5" />'
            )

    for idx, (label, w_pct, t_pct, l_pct) in enumerate(items):
        cy = chart_top + idx * row_h
        by0 = cy + (row_h - bar_h) / 2.0
        ymid = cy + row_h / 2.0 + lbl_size * 0.34

        w_px = bar_w * w_pct / 100.0
        t_px = bar_w * t_pct / 100.0
        l_px = bar_w - w_px - t_px

        parts.append(
            f'<text x="{bar_x0 - 16}" y="{ymid:.1f}" text-anchor="end" '
            f'font-size="{lbl_size}" font-weight="bold" fill="#1F2937">{escape(label)}</text>'
        )
        if w_px > 0:
            parts.append(f'<rect x="{bar_x0:.1f}" y="{by0:.1f}" width="{w_px:.1f}" height="{bar_h}" fill="{WIN_COLOR}" />')
        if t_px > 0:
            parts.append(f'<rect x="{bar_x0 + w_px:.1f}" y="{by0:.1f}" width="{t_px:.1f}" height="{bar_h}" fill="{TIE_COLOR}" />')
        if l_px > 0:
            parts.append(f'<rect x="{bar_x0 + w_px + t_px:.1f}" y="{by0:.1f}" width="{l_px:.1f}" height="{bar_h}" fill="{LOSE_COLOR}" />')
        parts.append(
            f'<rect x="{bar_x0:.1f}" y="{by0:.1f}" width="{bar_w:.1f}" height="{bar_h}" '
            f'fill="none" stroke="#FFFFFF" stroke-width="2" />'
        )

        val_y = by0 + bar_h / 2.0 + val_size * 0.35
        if w_pct >= min_val_pct:
            parts.append(
                f'<text x="{bar_x0 + w_px / 2:.1f}" y="{val_y:.1f}" text-anchor="middle" '
                f'font-size="{val_size}" font-weight="bold" fill="#FFFFFF">{w_pct:.1f}%</text>'
            )
        if t_pct >= min_tie_pct:
            parts.append(
                f'<text x="{bar_x0 + w_px + t_px / 2:.1f}" y="{val_y:.1f}" text-anchor="middle" '
                f'font-size="{val_size}" font-weight="bold" fill="#111827">{t_pct:.1f}%</text>'
            )
        if l_pct >= min_val_pct:
            parts.append(
                f'<text x="{bar_x0 + w_px + t_px + l_px / 2:.1f}" y="{val_y:.1f}" text-anchor="middle" '
                f'font-size="{val_size}" font-weight="bold" fill="#111827">{l_pct:.1f}%</text>'
            )

    parts.append(f'<line x1="{bar_x0}" y1="{chart_bot}" x2="{bar_x0 + bar_w}" y2="{chart_bot}" stroke="#4B5563" stroke-width="2" />')
    parts.append(f'<line x1="{bar_x0}" y1="{chart_top}" x2="{bar_x0}" y2="{chart_bot}" stroke="#4B5563" stroke-width="2" />')
    for pct in (0, 25, 50, 75, 100):
        gx = bar_x0 + bar_w * pct / 100.0
        parts.append(f'<line x1="{gx:.1f}" y1="{chart_bot}" x2="{gx:.1f}" y2="{chart_bot + 8}" stroke="#4B5563" stroke-width="2" />')
        parts.append(
            f'<text x="{gx:.1f}" y="{chart_bot + 14 + ax_size}" text-anchor="middle" '
            f'font-size="{ax_size}" fill="#374151">{pct}%</text>'
        )
    return "\n".join(parts)
