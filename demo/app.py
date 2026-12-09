#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InstructGPT RLHF Replication — Interactive 5-Model Comparison Demo (Work Package N4).

Giao diện web Gradio theo phong cách ChatGPT / Gemini Studio để so sánh song song 5 mô hình:
    Base (Pythia-1.4B) | SFT | PPO Pure (gamma=0) | PPO-ptx (gamma=0.05) | LC-PPO-ptx (Soft Band [30, 90])

Hỗ trợ 2 chế độ vận hành liền mạch:
  1. Live Mode: Gọi endpoint `POST /generate` trên Modal Tesla T4 (`MODAL_ENDPOINT_URL` trong `.env`).
  2. Offline Fallback Mode: Tự động kích hoạt khi `MODAL_ENDPOINT_URL` rỗng, mất mạng hoặc Modal timeout,
     đọc dữ liệu từ `results/benchmark_full_300.csv` (hoặc bộ mẫu dự phòng tích hợp sẵn nếu chưa có CSV)
     và tuyệt đối không phát sinh exception trên UI.

Khởi chạy cục bộ:
    python demo/app.py
"""

from __future__ import annotations

import html
import inspect
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.backend.config import (
    BUILTIN_OFFLINE_SAMPLES,
    LC_BAND_MAX,
    LC_BAND_MIN,
    LEGACY_MODEL_ORDER as MODEL_ORDER,
    MODEL_LABELS,
    PRESET_PROMPTS,
    Settings,
)
from demo.backend.schemas import CompareRequest
from demo.backend.services.benchmark_store import BenchmarkStore
from demo.backend.services.inference_service import (
    InferenceService,
    query_live_modal_endpoint as _backend_query_live_modal_endpoint,
)
from demo.backend.services.metrics_service import MetricsService

DEFAULT_BENCHMARK_CSV = ROOT_DIR / "results" / "benchmark_full_300.csv"
DEFAULT_METRICS_JSON = ROOT_DIR / "results" / "metrics_summary.json"
FALLBACK_METRICS_JSON = ROOT_DIR / "results" / "baseline" / "metrics_summary.json"

MODEL_SHORT_BADGES: Dict[str, str] = {
    "base": "B",
    "sft": "S",
    "ppo_pure": "P0",
    "ppo_ptx": "P+",
    "lc_ppo_ptx": "LC",
}
MODEL_SUBTITLES: Dict[str, str] = {
    "base": "Chưa căn chỉnh RLHF",
    "sft": "Supervised Fine-Tuning",
    "ppo_pure": "RLHF thuần (không PTX)",
    "ppo_ptx": "RLHF + Pretraining Mix",
    "lc_ppo_ptx": "Cải tiến Soft Band Penalty",
}


# =============================================================================
# 1. LOGIC LÕI: ỦY QUYỀN SANG `demo/backend/` (SINGLE SOURCE OF TRUTH)
# =============================================================================
def load_offline_benchmark(csv_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Đọc `results/benchmark_full_300.csv` thông qua `BenchmarkStore`."""
    target = Path(csv_path) if csv_path is not None else DEFAULT_BENCHMARK_CSV
    return BenchmarkStore(csv_path=target).load()


def select_offline_record(
    instruction: str,
    records: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    """Chọn mẫu khớp nhất trong tập Offline Fallback."""
    store = BenchmarkStore(csv_path=None)
    if records:
        store._cached_records = records
        store._cached_mtime = -1.0
        rec, _ = store.select_best(instruction)
        return rec, "results/benchmark_full_300.csv"
    return store.select_best(instruction)


def query_live_modal_endpoint(
    endpoint_url: str,
    instruction: str,
    context: str = "",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    timeout_sec: float = 30.0,
) -> Dict[str, Any]:
    """Gọi HTTP POST tới Modal `/generate` thông qua `demo.backend.services.inference_service`."""
    return _backend_query_live_modal_endpoint(
        endpoint_url=endpoint_url,
        instruction=instruction,
        context=context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        timeout_sec=timeout_sec,
        requests_module=requests,
    )


def compare_models(
    instruction: str,
    context: str = "",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    endpoint_url: Optional[str] = None,
    csv_path: Optional[Path] = None,
    timeout_sec: float = 30.0,
) -> Dict[str, Any]:
    """Ủy quyền so sánh 5 mô hình sang `demo.backend.services.inference_service.InferenceService`."""
    clean_instruction = str(instruction or "").strip() or PRESET_PROMPTS[0]["instruction"]
    target_csv = Path(csv_path) if csv_path is not None else DEFAULT_BENCHMARK_CSV
    settings = Settings(
        modal_endpoint_url=(endpoint_url or "").strip(),
        benchmark_csv_path=target_csv,
        request_timeout_sec=float(timeout_sec),
    )
    service = InferenceService(settings=settings, store=BenchmarkStore(csv_path=target_csv))
    req = CompareRequest(
        instruction=clean_instruction,
        context=context,
        max_new_tokens=int(max(16, min(int(max_new_tokens), 256))),
        temperature=float(max(0.0, min(float(temperature), 1.0))),
        force_offline=False,
        include_gamma_sweep=False,
    )
    res = service.compare(req, requests_module=requests)

    responses: Dict[str, str] = {}
    rm_scores: Dict[str, Optional[float]] = {}
    token_lengths: Dict[str, int] = {}
    for key in MODEL_ORDER:
        out = res.outputs[key]
        resp_text = out.response
        if not resp_text and key == "lc_ppo_ptx":
            resp_text = "(Chưa có cột lc_ppo_ptx_response trong benchmark_full_300.csv — cập nhật sau WP2.1)"
        responses[key] = resp_text
        rm_scores[key] = out.rm_score
        token_lengths[key] = out.token_length

    return {
        "mode": res.mode,
        "status_banner": res.status_banner,
        "matched_prompt": res.matched_prompt,
        "responses": responses,
        "rm_scores": rm_scores,
        "token_lengths": token_lengths,
        "latency_sec": res.latency_sec,
        "fallback_reason": res.fallback_reason,
    }


def load_metrics_summary(metrics_path: Optional[Path] = None) -> Dict[str, Any]:
    """Đọc bảng tổng hợp chỉ số thông qua `MetricsService`."""
    settings = Settings(
        metrics_json_path=Path(metrics_path) if metrics_path is not None else DEFAULT_METRICS_JSON,
        fallback_metrics_json_path=FALLBACK_METRICS_JSON,
    )
    return MetricsService(settings=settings).load_raw_metrics()


def format_model_header(model_key: str, rm_score: Optional[float], token_len: int) -> str:
    """Tạo dòng tiêu đề gọn hiển thị RM score, độ dài token và trạng thái Soft Band [30, 90]."""
    label = MODEL_LABELS.get(model_key, model_key)
    score_str = f"{rm_score:+.4f}" if rm_score is not None else "N/A"
    if LC_BAND_MIN <= token_len <= LC_BAND_MAX:
        band_note = "trong dải [30, 90]"
    elif token_len < LC_BAND_MIN:
        band_note = "ngắn (<30)"
    else:
        band_note = "dài (>90)"
    return f"### {label}\n**RM Score:** `{score_str}` | **Độ dài:** `{token_len}` tokens ({band_note})"


def build_summary_markdown(metrics: Dict[str, Any]) -> str:
    """Dựng bảng Markdown tóm tắt chỉ số đánh giá từ `metrics_summary.json`."""
    if not metrics:
        return "Chưa tìm thấy file `results/metrics_summary.json`."
    mean_r = metrics.get("mean_reward", {})
    ppl = metrics.get("wikitext_perplexity", {})
    lens = metrics.get("mean_token_length", {})
    tax = metrics.get("alignment_tax_analysis", {})

    lines = [
        "| Mô hình | WikiText PPL (↓) | Mean RM Score (↑) | Mean Token Length |",
        "|---|---:|---:|---:|",
    ]
    for key in MODEL_ORDER:
        if key not in mean_r and key not in ppl and key not in lens:
            continue
        p_val = f"{ppl[key]:.4f}" if key in ppl and ppl[key] is not None else "—"
        r_val = f"{mean_r[key]:+.4f}" if key in mean_r and mean_r[key] is not None else "—"
        l_val = f"{lens[key]:.2f}" if key in lens and lens[key] is not None else "—"
        lines.append(f"| **{MODEL_LABELS[key]}** | `{p_val}` | `{r_val}` | `{l_val}` |")

    if tax:
        rec = tax.get("tax_recovery_pct")
        if rec is not None:
            lines.append(
                f"\n**Alignment Tax Recovery (PPO-ptx vs PPO Pure):** `{rec:.2f}%` "
                f"(ΔPPL giảm từ `+{tax.get('tax_ppo_pure_delta_ppl', 0):.4f}` xuống `+{tax.get('tax_ppo_ptx_delta_ppl', 0):.4f}`)."
            )
    return "\n".join(lines)


# =============================================================================
# 2. RENDERER GIAO DIỆN PHONG CÁCH CHATGPT / GEMINI STUDIO
# =============================================================================
def _render_status_pill(mode: str, status_banner: str, matched_prompt: str = "") -> str:
    is_live = mode == "live"
    dot_cls = "dot-live" if is_live else "dot-offline"
    badge_text = "Live GPU (Modal T4)" if is_live else "Offline Fallback"
    extra = ""
    if not is_live and matched_prompt:
        extra = (
            f'<div class="matched-note">'
            f'Đang đối chiếu với mẫu Offline: <span>{html.escape(matched_prompt)}</span>'
            f"</div>"
        )
    return (
        f'<div class="studio-status-wrap">'
        f'  <div class="studio-status-line">'
        f'    <span class="status-pill"><span class="status-dot {dot_cls}"></span>{badge_text}</span>'
        f'    <span class="status-detail">{html.escape(status_banner)}</span>'
        f"  </div>"
        f"  {extra}"
        f"</div>"
    )


def _render_single_card(
    model_key: str,
    response_text: str,
    rm_score: Optional[float],
    token_len: int,
    featured: bool = False,
) -> str:
    label = html.escape(MODEL_LABELS[model_key])
    subtitle = html.escape(MODEL_SUBTITLES[model_key])
    short = html.escape(MODEL_SHORT_BADGES[model_key])
    score_str = f"{rm_score:+.4f}" if rm_score is not None else "N/A"

    if LC_BAND_MIN <= token_len <= LC_BAND_MAX:
        band_cls = "pill-ok"
        band_label = f"{token_len} tokens · trong [30, 90]"
    elif token_len < LC_BAND_MIN:
        band_cls = "pill-warn"
        band_label = f"{token_len} tokens · ngắn (<30)"
    else:
        band_cls = "pill-warn"
        band_label = f"{token_len} tokens · dài (>90)"

    safe_resp = html.escape(response_text or "(Không có phản hồi)").replace("\n", "<br>")
    card_cls = "resp-card resp-card-hero" if featured else "resp-card"
    avatar_cls = "avatar-badge avatar-hero" if featured else "avatar-badge"

    return (
        f'<article class="{card_cls}">'
        f'  <header class="resp-head">'
        f'    <div class="resp-identity">'
        f'      <span class="{avatar_cls}">{short}</span>'
        f'      <div>'
        f'        <div class="resp-title">{label}</div>'
        f'        <div class="resp-sub">{subtitle}</div>'
        f"      </div>"
        f"    </div>"
        f'    <div class="resp-metrics">'
        f'      <span class="metric-pill pill-neutral">RM {score_str}</span>'
        f'      <span class="metric-pill {band_cls}">{band_label}</span>'
        f"    </div>"
        f"  </header>"
        f'  <div class="resp-body">{safe_resp}</div>'
        f"</article>"
    )


def render_comparison_stage(result: Dict[str, Any], user_prompt: str, user_context: str = "") -> str:
    """Dựng khung đối thoại kiểu ChatGPT / Gemini: Bong bóng câu hỏi ở trên + 5 thẻ phản hồi phía dưới."""
    q_text = html.escape((user_prompt or result.get("matched_prompt") or "").strip())
    ctx_html = ""
    if (user_context or "").strip():
        ctx_html = (
            f'<div class="user-context-box">'
            f'<div class="context-label">Ngữ cảnh đính kèm</div>'
            f'{html.escape(user_context.strip()).replace(chr(10), "<br>")}'
            f"</div>"
        )

    top_row = "".join(
        _render_single_card(
            key,
            result["responses"][key],
            result["rm_scores"][key],
            result["token_lengths"][key],
            featured=(key == "lc_ppo_ptx"),
        )
        for key in ("ppo_ptx", "lc_ppo_ptx")
    )
    bottom_row = "".join(
        _render_single_card(
            key,
            result["responses"][key],
            result["rm_scores"][key],
            result["token_lengths"][key],
            featured=False,
        )
        for key in ("base", "sft", "ppo_pure")
    )

    return (
        f'<section class="arena-stage">'
        f'  <div class="user-turn">'
        f'    <div class="user-bubble">{q_text}{ctx_html}</div>'
        f"  </div>"
        f'  <div class="group-heading">Trọng tâm so sánh cải tiến: PPO-ptx và LC-PPO-ptx</div>'
        f'  <div class="grid-two">{top_row}</div>'
        f'  <div class="group-heading">Các mốc đối chứng: Base, SFT và PPO Pure</div>'
        f'  <div class="grid-three">{bottom_row}</div>'
        f"</section>"
    )


def render_empty_stage() -> str:
    return (
        '<div class="empty-stage">'
        '  <div class="empty-title">Chọn một gợi ý ở trên hoặc nhập câu hỏi tiếng Anh để bắt đầu so sánh</div>'
        '  <div class="empty-sub">'
        '    Hệ thống sẽ hiển thị song song câu trả lời, điểm Reward Model và độ dài token của cả 5 giai đoạn huấn luyện '
        '    <code>Base → SFT → PPO Pure → PPO-ptx → LC-PPO-ptx</code>.'
        "  </div>"
        "</div>"
    )


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root, .dark, body, gradio-app {
    --body-background-fill: #13151A !important;
    --background-fill-primary: #13151A !important;
    --background-fill-secondary: #1C1F27 !important;
    --block-background-fill: #1C1F27 !important;
    --block-border-color: #2B303D !important;
    --block-label-background-fill: #1C1F27 !important;
    --block-label-text-color: #D1D5DB !important;
    --block-title-text-color: #F3F4F6 !important;
    --body-text-color: #F3F4F6 !important;
    --body-text-color-subdued: #9CA3AF !important;
    --input-background-fill: #242833 !important;
    --input-border-color: #343A4A !important;
    --input-placeholder-color: #9CA3AF !important;
    --border-color-primary: #2B303D !important;
    --border-color-accent: #3B82F6 !important;
    --button-secondary-background-fill: #242833 !important;
    --button-secondary-background-fill-hover: #2E3444 !important;
    --button-secondary-border-color: #343A4A !important;
    --button-secondary-text-color: #F3F4F6 !important;
    --button-primary-background-fill: #2563EB !important;
    --button-primary-background-fill-hover: #1D4ED8 !important;
    --button-primary-text-color: #FFFFFF !important;
    --panel-background-fill: #1C1F27 !important;
    --table-even-background-fill: #1C1F27 !important;
    --table-odd-background-fill: #171A21 !important;
    --table-border-color: #2B303D !important;
    --color-accent: #3B82F6 !important;
}

html, body {
    background: #13151A !important;
    color: #F3F4F6 !important;
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    background: #13151A !important;
    color: #F3F4F6 !important;
    padding: 14px 20px 40px !important;
}

/* Fix Gradio Tabs contrast */
.tabs, .tab-nav {
    border-color: #2B303D !important;
}
.tab-nav button {
    color: #9CA3AF !important;
    font-weight: 500 !important;
    font-size: 0.92rem !important;
    border-radius: 8px 8px 0 0 !important;
}
.tab-nav button.selected {
    color: #FFFFFF !important;
    border-bottom: 2px solid #3B82F6 !important;
    background: transparent !important;
}

/* Topbar */
.studio-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 6px 2px 14px;
    border-bottom: 1px solid #2B303D;
    margin-bottom: 14px;
}
.studio-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}
.brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: #2563EB;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 0.85rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.brand-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #F9FAFB;
    line-height: 1.25;
}
.brand-sub {
    font-size: 0.8rem;
    color: #9CA3AF;
}

/* Greeting */
.hero-greeting {
    text-align: center;
    margin: 16px auto 18px;
    max-width: 680px;
}
.hero-greeting h1 {
    font-size: 1.75rem;
    font-weight: 600;
    color: #F9FAFB;
    margin: 0 0 8px;
    letter-spacing: -0.02em;
}
.hero-greeting p {
    font-size: 0.92rem;
    color: #9CA3AF;
    margin: 0;
    line-height: 1.5;
}

/* Starter Chips */
.chip-row {
    display: flex !important;
    justify-content: center !important;
    gap: 10px !important;
    flex-wrap: wrap !important;
    margin: 0 auto 16px !important;
    max-width: 880px !important;
}
.chip-btn {
    border-radius: 999px !important;
    border: 1px solid #343A4A !important;
    background: #1C1F27 !important;
    color: #E5E7EB !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    padding: 8px 16px !important;
    min-height: 38px !important;
    white-space: nowrap !important;
    width: auto !important;
    min-width: max-content !important;
    box-shadow: none !important;
}
.chip-btn:hover {
    background: #242A38 !important;
    border-color: #3B82F6 !important;
    color: #FFFFFF !important;
}

/* Composer Shell (ChatGPT / Gemini dark pill) */
.composer-shell {
    background: #1C1F27 !important;
    border: 1px solid #343A4A !important;
    border-radius: 20px !important;
    padding: 14px 16px !important;
    margin: 0 auto 16px !important;
    max-width: 880px !important;
}
.composer-shell .form,
.composer-shell .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.composer-shell textarea {
    background: #242833 !important;
    color: #F9FAFB !important;
    border: 1px solid #343A4A !important;
    border-radius: 14px !important;
    padding: 12px 14px !important;
    font-size: 0.95rem !important;
    line-height: 1.55 !important;
}
.composer-shell textarea::placeholder {
    color: #9CA3AF !important;
}
.composer-actions {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 12px !important;
    margin-top: 8px !important;
}
.send-btn {
    border-radius: 999px !important;
    background: #2563EB !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 10px 24px !important;
    min-height: 42px !important;
    white-space: nowrap !important;
    width: auto !important;
    min-width: max-content !important;
    border: none !important;
    box-shadow: none !important;
}
.send-btn:hover {
    background: #1D4ED8 !important;
}

/* Status Pill */
.studio-status-wrap {
    max-width: 880px;
    margin: 0 auto 16px;
}
.studio-status-line {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    font-size: 0.84rem;
    color: #9CA3AF;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    background: #1C1F27;
    border: 1px solid #343A4A;
    color: #F3F4F6;
    font-weight: 600;
    font-size: 0.8rem;
}
.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}
.dot-live { background: #10B981; }
.dot-offline { background: #F59E0B; }
.status-detail { color: #9CA3AF; }
.matched-note {
    margin-top: 6px;
    font-size: 0.82rem;
    color: #9CA3AF;
}
.matched-note span {
    color: #E5E7EB;
    font-style: italic;
}

/* Conversation Stage */
.arena-stage {
    margin-top: 6px;
}
.user-turn {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 20px;
}
.user-bubble {
    background: #242B3D;
    border: 1px solid #36415C;
    color: #F9FAFB;
    border-radius: 20px 20px 6px 20px;
    padding: 13px 18px;
    max-width: 78%;
    font-size: 0.95rem;
    line-height: 1.55;
}
.user-context-box {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid #3B4968;
    font-size: 0.85rem;
    color: #D1D5DB;
}
.context-label {
    font-weight: 600;
    margin-bottom: 3px;
    color: #93C5FD;
}

.group-heading {
    font-size: 0.85rem;
    font-weight: 600;
    color: #9CA3AF;
    margin: 16px 0 10px 2px;
}
.grid-two {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 18px;
}
.grid-three {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
}
@media (max-width: 900px) {
    .grid-two, .grid-three { grid-template-columns: 1fr; }
    .user-bubble { max-width: 100%; }
}

.resp-card {
    background: #1C1F27;
    border: 1px solid #2D3342;
    border-radius: 16px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
}
.resp-card-hero {
    border: 1.5px solid #3B82F6;
    background: #1A2233;
}
.resp-head {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 10px;
    padding-bottom: 12px;
    border-bottom: 1px solid #2B303D;
}
.resp-identity {
    display: flex;
    align-items: center;
    gap: 10px;
}
.avatar-badge {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: #2B3140;
    color: #E5E7EB;
    font-size: 0.74rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.avatar-hero {
    background: #2563EB;
    color: #FFFFFF;
}
.resp-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #F9FAFB;
}
.resp-sub {
    font-size: 0.78rem;
    color: #9CA3AF;
}
.resp-metrics {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
}
.metric-pill {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
}
.pill-neutral {
    background: #2B3140;
    color: #E5E7EB;
}
.pill-ok {
    background: #064E3B;
    color: #6EE7B7;
}
.pill-warn {
    background: #451A03;
    color: #FCD34D;
}
.resp-body {
    font-size: 0.92rem;
    line-height: 1.65;
    color: #E5E7EB;
    white-space: pre-wrap;
    word-break: break-word;
}

.empty-stage {
    max-width: 720px;
    margin: 22px auto;
    padding: 28px 24px;
    text-align: center;
    background: #1C1F27;
    border: 1px dashed #343A4A;
    border-radius: 18px;
}
.empty-title {
    font-size: 1rem;
    font-weight: 600;
    color: #F3F4F6;
    margin-bottom: 6px;
}
.empty-sub {
    font-size: 0.88rem;
    color: #9CA3AF;
    line-height: 1.55;
}
.empty-sub code {
    color: #93C5FD;
    background: #242B3D;
    padding: 2px 6px;
    border-radius: 6px;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}
@media (max-width: 780px) {
    .kpi-grid { grid-template-columns: 1fr; }
}
.kpi-card {
    background: #1C1F27;
    border: 1px solid #2D3342;
    border-radius: 14px;
    padding: 16px 18px;
}
.kpi-label {
    font-size: 0.8rem;
    color: #9CA3AF;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: #F9FAFB;
    font-variant-numeric: tabular-nums;
}

/* Markdown table in Tab 2 */
.prose, .markdown-text {
    color: #E5E7EB !important;
}
.prose table, .markdown-text table {
    width: 100%;
    border-collapse: collapse;
    background: #1C1F27;
    border-radius: 12px;
    overflow: hidden;
}
.prose th, .markdown-text th {
    background: #242833 !important;
    color: #F9FAFB !important;
    border-color: #2D3342 !important;
}
.prose td, .markdown-text td {
    color: #E5E7EB !important;
    border-color: #2D3342 !important;
}
"""


def create_demo_app(
    endpoint_url: Optional[str] = None,
    csv_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
):
    """Khởi tạo ứng dụng Gradio Blocks theo phong cách ChatGPT / Gemini Studio."""
    import gradio as gr

    resolved_url = endpoint_url if endpoint_url is not None else os.getenv("MODAL_ENDPOINT_URL", "").strip()
    metrics = load_metrics_summary(metrics_path)
    init_mode = "live" if resolved_url else "offline_fallback"
    init_banner = (
        f"Đã kết nối endpoint Modal: {resolved_url}"
        if resolved_url
        else "Đang chạy Offline Fallback — bấm chọn một gợi ý hoặc nhập câu hỏi để xem thử."
    )

    def _run_compare(instruction: str, context: str, max_new_tokens: int, temperature: float):
        result = compare_models(
            instruction=instruction,
            context=context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            endpoint_url=resolved_url,
            csv_path=csv_path,
        )
        status_html = _render_status_pill(
            result["mode"], result["status_banner"], result.get("matched_prompt", "")
        )
        stage_html = render_comparison_stage(result, instruction, context)
        return status_html, stage_html

    def _select_and_run(idx: int, max_new_tokens: int, temperature: float):
        item = PRESET_PROMPTS[idx]
        status_html, stage_html = _run_compare(
            item["instruction"], item["context"], max_new_tokens, temperature
        )
        return item["instruction"], item["context"], status_html, stage_html

    blocks_kwargs: Dict[str, Any] = {"title": "InstructGPT RLHF Studio"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters and "css" not in inspect.signature(gr.Blocks.launch).parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            f"""
            <div class="studio-topbar">
              <div class="studio-brand">
                <span class="brand-mark">RL</span>
                <div>
                  <div class="brand-title">InstructGPT RLHF Studio</div>
                  <div class="brand-sub">Pythia-1.4B + LoRA · 5-Model Comparison Workbench</div>
                </div>
              </div>
              <span class="status-pill">
                <span class="status-dot {'dot-live' if resolved_url else 'dot-offline'}"></span>
                {'Live Modal T4' if resolved_url else 'Offline Fallback'}
              </span>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("So sánh trực tiếp"):
                gr.HTML(
                    """
                    <div class="hero-greeting">
                      <h1>So sánh 5 giai đoạn căn chỉnh RLHF</h1>
                      <p>Nhập yêu cầu tiếng Anh hoặc chọn nhanh một gợi ý bên dưới để đối chiếu Base, SFT, PPO Pure, PPO-ptx và LC-PPO-ptx.</p>
                    </div>
                    """
                )

                with gr.Row(elem_classes=["chip-row"]):
                    chip_0 = gr.Button(PRESET_PROMPTS[0]["chip"], elem_classes=["chip-btn"], scale=0)
                    chip_1 = gr.Button(PRESET_PROMPTS[1]["chip"], elem_classes=["chip-btn"], scale=0)
                    chip_2 = gr.Button(PRESET_PROMPTS[2]["chip"], elem_classes=["chip-btn"], scale=0)

                with gr.Column(elem_classes=["composer-shell"]):
                    instruction_tb = gr.Textbox(
                        label="",
                        show_label=False,
                        value="",
                        lines=2,
                        placeholder="Nhập câu hỏi hoặc chỉ dẫn tiếng Anh tại đây (ví dụ: Explain alignment tax in simple terms)...",
                    )
                    with gr.Row():
                        with gr.Accordion("Tùy chọn nâng cao (Context, Max Tokens, Temperature)", open=False):
                            context_tb = gr.Textbox(
                                label="Ngữ cảnh phụ (Context cho Closed-QA / Summarization)",
                                value="",
                                lines=3,
                                placeholder="Dán đoạn văn bản tham chiếu nếu là bài toán Closed-QA...",
                            )
                            with gr.Row():
                                max_tokens_sl = gr.Slider(
                                    minimum=32, maximum=256, value=128, step=16, label="Max New Tokens"
                                )
                                temp_sl = gr.Slider(
                                    minimum=0.0, maximum=1.0, value=0.6, step=0.1, label="Temperature (0.0 = Greedy, 0.6 = Khuyến nghị)"
                                )
                        run_btn = gr.Button("So sánh 5 mô hình", elem_classes=["send-btn"], scale=0)

                status_html = gr.HTML(value=_render_status_pill(init_mode, init_banner))
                stage_html = gr.HTML(value=render_empty_stage())

                run_btn.click(
                    fn=_run_compare,
                    inputs=[instruction_tb, context_tb, max_tokens_sl, temp_sl],
                    outputs=[status_html, stage_html],
                )
                instruction_tb.submit(
                    fn=_run_compare,
                    inputs=[instruction_tb, context_tb, max_tokens_sl, temp_sl],
                    outputs=[status_html, stage_html],
                )

                chip_0.click(
                    fn=lambda m, t: _select_and_run(0, m, t),
                    inputs=[max_tokens_sl, temp_sl],
                    outputs=[instruction_tb, context_tb, status_html, stage_html],
                )
                chip_1.click(
                    fn=lambda m, t: _select_and_run(1, m, t),
                    inputs=[max_tokens_sl, temp_sl],
                    outputs=[instruction_tb, context_tb, status_html, stage_html],
                )
                chip_2.click(
                    fn=lambda m, t: _select_and_run(2, m, t),
                    inputs=[max_tokens_sl, temp_sl],
                    outputs=[instruction_tb, context_tb, status_html, stage_html],
                )

            with gr.Tab("Tổng hợp chỉ số"):
                tax_pct = metrics.get("alignment_tax_analysis", {}).get("tax_recovery_pct", 98.42)
                gr.HTML(
                    f"""
                    <div class="kpi-grid">
                      <div class="kpi-card">
                        <div class="kpi-label">Phục hồi Alignment Tax (PPO-ptx)</div>
                        <div class="kpi-value">{tax_pct:.2f}%</div>
                      </div>
                      <div class="kpi-card">
                        <div class="kpi-label">Độ dài trung bình LC-PPO-ptx (50 step cuối)</div>
                        <div class="kpi-value">53.63 tokens</div>
                      </div>
                      <div class="kpi-card">
                        <div class="kpi-label">Độ chính xác Reward Model (OASST1 Test)</div>
                        <div class="kpi-value">67.41%</div>
                      </div>
                    </div>
                    """
                )
                gr.Markdown(build_summary_markdown(metrics))

    return demo


def main() -> None:
    app = create_demo_app()
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    launch_kwargs: Dict[str, Any] = {
        "server_name": "127.0.0.1",
        "server_port": port,
        "inbrowser": False,
    }
    if "css" in inspect.signature(app.launch).parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    app.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
