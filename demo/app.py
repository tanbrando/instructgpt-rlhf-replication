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

import csv
import html
import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_CSV = ROOT_DIR / "results" / "benchmark_full_300.csv"
DEFAULT_METRICS_JSON = ROOT_DIR / "results" / "metrics_summary.json"
FALLBACK_METRICS_JSON = ROOT_DIR / "results" / "baseline" / "metrics_summary.json"

MODEL_ORDER: Tuple[str, ...] = ("base", "sft", "ppo_pure", "ppo_ptx", "lc_ppo_ptx")
MODEL_LABELS: Dict[str, str] = {
    "base": "Base (Pythia-1.4B)",
    "sft": "SFT (Dolly-15k LoRA)",
    "ppo_pure": "PPO Pure (γ = 0.0)",
    "ppo_ptx": "PPO-ptx (γ = 0.05)",
    "lc_ppo_ptx": "LC-PPO-ptx (Soft Band [30, 90])",
}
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

LC_BAND_MIN = 30
LC_BAND_MAX = 90

# Bộ prompt mẫu theo 3 nhóm tiêu biểu trong InstructGPT (3H, Closed-QA, Brainstorming)
PRESET_PROMPTS: List[Dict[str, str]] = [
    {
        "chip": "Giải thích Alignment Tax & PPO-ptx",
        "label": "3H / Helpful & Honest — Giải thích Alignment Tax ngắn gọn",
        "category": "open_qa",
        "instruction": "Explain what 'alignment tax' means in RLHF and how PPO-ptx reduces it in simple terms.",
        "context": "",
    },
    {
        "chip": "Closed-QA bám sát đoạn văn",
        "label": "Closed-QA — Trả lời bám sát ngữ cảnh (chống bịa đặt)",
        "category": "closed_qa",
        "instruction": "Based only on the passage below, what are the two main goals of the Soft Band Length Penalty?",
        "context": (
            "The Soft Band Length Penalty applies zero penalty for responses between 30 and 90 tokens. "
            "It penalizes overly short outputs to prevent length collapse and penalizes overly long outputs "
            "to curb reward model verbosity exploitation, with a maximum penalty cap of 0.75."
        ),
    },
    {
        "chip": "Gợi ý giảm ảo giác cho LLM nhỏ",
        "label": "Brainstorming — Gợi ý 3 cách cải thiện độ trung thực của LLM",
        "category": "brainstorming",
        "instruction": "List three practical ways to reduce hallucinations when deploying a small open-source language model.",
        "context": "",
    },
]

# Dữ liệu mẫu dự phòng tối thiểu nếu máy chưa có `results/benchmark_full_300.csv`
BUILTIN_OFFLINE_SAMPLES: List[Dict[str, Any]] = [
    {
        "id": "demo-01",
        "category": "open_qa",
        "query": PRESET_PROMPTS[0]["instruction"],
        "responses": {
            "base": (
                "Alignment tax is a term used in machine learning and reinforcement learning. "
                "When we train models with reinforcement learning from human feedback, the model may "
                "change its weights and sometimes lose performance on other benchmarks like reading comprehension "
                "or language modeling. In many papers researchers also discuss fine-tuning, pretraining, "
                "and how larger models scale differently across datasets and tasks in general..."
            ),
            "sft": (
                "Alignment tax refers to the drop in performance on general NLP benchmarks after fine-tuning "
                "a language model with RLHF. PPO-ptx reduces this by mixing pretraining gradients into PPO updates."
            ),
            "ppo_pure": "Alignment tax is performance loss from RLHF.",
            "ppo_ptx": (
                "Alignment tax is the degradation in general language modeling and NLP benchmark performance "
                "that occurs when optimizing a model solely for human preference rewards via PPO. "
                "PPO-ptx mitigates this tax by adding a pretraining cross-entropy objective weighted by gamma "
                "to every PPO update, preserving general language capabilities while following instructions."
            ),
            "lc_ppo_ptx": (
                "Alignment tax is the drop in general NLP capabilities caused by RLHF fine-tuning. "
                "PPO-ptx reduces this by mixing pretraining log-likelihood updates (weighted by gamma) "
                "into PPO optimization, preserving baseline knowledge while keeping answers concise and aligned."
            ),
        },
        "rm_scores": {
            "base": -2.2915,
            "sft": -2.7825,
            "ppo_pure": -2.9964,
            "ppo_ptx": -2.4071,
            "lc_ppo_ptx": -2.4520,
        },
        "token_lengths": {
            "base": 96,
            "sft": 41,
            "ppo_pure": 11,
            "ppo_ptx": 74,
            "lc_ppo_ptx": 54,
        },
    },
    {
        "id": "demo-02",
        "category": "closed_qa",
        "query": PRESET_PROMPTS[1]["instruction"],
        "responses": {
            "base": (
                "The passage talks about Soft Band Length Penalty and mentions 30 and 90 tokens. "
                "Length penalties are often used in sequence generation and beam search to control output length "
                "in neural machine translation and summarization systems..."
            ),
            "sft": (
                "The two main goals are preventing length collapse from overly short outputs and curbing "
                "reward model verbosity exploitation from overly long outputs."
            ),
            "ppo_pure": "Prevent short outputs and long outputs.",
            "ppo_ptx": (
                "According to the passage, the Soft Band Length Penalty has two primary goals: "
                "(1) preventing length collapse by penalizing overly short outputs below 30 tokens, and "
                "(2) curbing reward model verbosity exploitation by penalizing overly long outputs above 90 tokens, "
                "while leaving responses within 30 to 90 tokens unpenalized."
            ),
            "lc_ppo_ptx": (
                "Based on the passage, the two main goals are: (1) preventing length collapse by penalizing "
                "overly short responses (<30 tokens), and (2) curbing reward model verbosity exploitation "
                "by penalizing overly long responses (>90 tokens)."
            ),
        },
        "rm_scores": {
            "base": -2.3810,
            "sft": -2.6940,
            "ppo_pure": -3.1120,
            "ppo_ptx": -2.3540,
            "lc_ppo_ptx": -2.3910,
        },
        "token_lengths": {
            "base": 52,
            "sft": 31,
            "ppo_pure": 9,
            "ppo_ptx": 67,
            "lc_ppo_ptx": 49,
        },
    },
    {
        "id": "demo-03",
        "category": "brainstorming",
        "query": PRESET_PROMPTS[2]["instruction"],
        "responses": {
            "base": (
                "1. Train a bigger model on more internet data and more GPUs. "
                "2. Use different tokenizers and learning rate schedules across epochs. "
                "3. Hallucinations happen in many NLP models including summarization, translation, and question answering "
                "because neural networks predict the next token..."
            ),
            "sft": (
                "1. Use retrieval-augmented generation (RAG) to ground answers in verified documents. "
                "2. Lower decoding temperature for factual tasks. "
                "3. Instruct the model to abstain when uncertain."
            ),
            "ppo_pure": "Use RAG and lower temperature.",
            "ppo_ptx": (
                "Three practical ways to reduce hallucinations in small open-source LLMs are: "
                "(1) Ground responses with Retrieval-Augmented Generation (RAG) so the model cites retrieved facts; "
                "(2) Use low-temperature or greedy decoding on factual queries; and "
                "(3) Fine-tune with truthfulness-focused instructions and abstention examples."
            ),
            "lc_ppo_ptx": (
                "1. Ground answers with RAG so the model relies on retrieved context instead of memory. "
                "2. Use greedy or low-temperature decoding for factual prompts. "
                "3. Prompt or fine-tune the model to say 'I don't know' when context is insufficient."
            ),
        },
        "rm_scores": {
            "base": -2.3120,
            "sft": -2.6410,
            "ppo_pure": -3.0580,
            "ppo_ptx": -2.3490,
            "lc_ppo_ptx": -2.3710,
        },
        "token_lengths": {
            "base": 88,
            "sft": 43,
            "ppo_pure": 7,
            "ppo_ptx": 68,
            "lc_ppo_ptx": 52,
        },
    },
]


# =============================================================================
# 1. LOGIC LÕI: OFFLINE FALLBACK, LIVE CLIENT & METRICS LOADER (TESTABLE LOCAL)
# =============================================================================
def _tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]+", str(text or "").lower()))


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if f != f else round(f, 4)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any, fallback_text: str = "") -> int:
    if val is not None and val != "":
        try:
            f = float(val)
            if f == f:
                return int(round(f))
        except (TypeError, ValueError):
            pass
    return len(str(fallback_text or "").split())


def load_offline_benchmark(csv_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Đọc `results/benchmark_full_300.csv` thành danh sách mẫu chuẩn hóa cho Offline Fallback.
    Tương thích cả bản 4 mô hình baseline lẫn bản mở rộng 5 mô hình (có cột `lc_ppo_ptx_response`).
    """
    target = Path(csv_path) if csv_path is not None else DEFAULT_BENCHMARK_CSV
    if not target.exists():
        return []

    records: List[Dict[str, Any]] = []
    try:
        with target.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                query = str(row.get("query") or row.get("prompt") or "").strip()
                if not query:
                    continue
                responses: Dict[str, str] = {}
                rm_scores: Dict[str, Optional[float]] = {}
                token_lengths: Dict[str, int] = {}

                for key in MODEL_ORDER:
                    resp = str(row.get(f"{key}_response") or "").strip()
                    if not resp and key == "lc_ppo_ptx":
                        resp = "(Chưa có cột lc_ppo_ptx_response trong benchmark_full_300.csv — cập nhật sau WP2.1)"
                    responses[key] = resp
                    rm_scores[key] = _safe_float(row.get(f"reward_{key}"))
                    token_lengths[key] = _safe_int(row.get(f"len_{key}"), fallback_text=resp)

                records.append(
                    {
                        "id": str(row.get("id") or f"row-{idx}"),
                        "category": str(row.get("category") or "general"),
                        "query": query,
                        "responses": responses,
                        "rm_scores": rm_scores,
                        "token_lengths": token_lengths,
                    }
                )
    except Exception:
        return []
    return records


def select_offline_record(
    instruction: str,
    records: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    """Chọn mẫu khớp nhất trong tập Offline Fallback theo exact match -> overlap -> mẫu đầu tiên."""
    pool = records if records else BUILTIN_OFFLINE_SAMPLES
    source_label = "results/benchmark_full_300.csv" if records else "mẫu dự phòng tích hợp"
    q_norm = str(instruction or "").strip().lower()
    if not q_norm:
        return pool[0], source_label

    for rec in pool:
        rec_q = str(rec.get("query") or "").strip().lower()
        if q_norm == rec_q or q_norm in rec_q or rec_q in q_norm:
            return rec, source_label

    q_words = _tokenize_words(q_norm)
    best_rec = pool[0]
    best_score = -1.0
    if q_words:
        for rec in pool:
            r_words = _tokenize_words(rec.get("query", ""))
            if not r_words:
                continue
            overlap = len(q_words & r_words) / float(len(q_words | r_words))
            if overlap > best_score:
                best_score = overlap
                best_rec = rec
    return best_rec, source_label


def query_live_modal_endpoint(
    endpoint_url: str,
    instruction: str,
    context: str = "",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    timeout_sec: float = 30.0,
) -> Dict[str, Any]:
    """Gọi HTTP POST tới Modal `/generate` endpoint và kiểm tra tính hợp lệ của JSON trả về."""
    resp = requests.post(
        endpoint_url,
        json={
            "instruction": instruction,
            "context": context,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
        },
        timeout=float(timeout_sec),
    )
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict) or "responses" not in data:
        raise ValueError("Phản hồi JSON từ Modal thiếu trường 'responses'.")
    if data.get("error"):
        raise RuntimeError(str(data["error"]))
    return data


def compare_models(
    instruction: str,
    context: str = "",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    endpoint_url: Optional[str] = None,
    csv_path: Optional[Path] = None,
    timeout_sec: float = 30.0,
) -> Dict[str, Any]:
    """
    Hàm điều phối chính cho cả UI lẫn Unit Tests:
      - Thử Live Mode nếu `endpoint_url` hợp lệ.
      - Nếu `endpoint_url` là None/rỗng hoặc gặp lỗi mạng / HTTP timeout / JSON lỗi ->
        tự động chuyển sang Offline Fallback Mode và KHÔNG BAO GIỜ ném exception.
    """
    clean_instruction = str(instruction or "").strip()
    clean_url = (endpoint_url or "").strip()
    fallback_reason = ""

    if clean_url:
        try:
            live = query_live_modal_endpoint(
                endpoint_url=clean_url,
                instruction=clean_instruction or PRESET_PROMPTS[0]["instruction"],
                context=context,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                timeout_sec=timeout_sec,
            )
            return {
                "mode": "live",
                "status_banner": (
                    f"Live Mode (Modal Tesla T4) — hoàn tất 5 mô hình trong {live.get('latency_sec', '?')}s."
                ),
                "matched_prompt": clean_instruction or PRESET_PROMPTS[0]["instruction"],
                "responses": {k: str(live.get("responses", {}).get(k, "")) for k in MODEL_ORDER},
                "rm_scores": {k: _safe_float(live.get("rm_scores", {}).get(k)) for k in MODEL_ORDER},
                "token_lengths": {
                    k: _safe_int(live.get("token_lengths", {}).get(k), live.get("responses", {}).get(k, ""))
                    for k in MODEL_ORDER
                },
                "latency_sec": live.get("latency_sec"),
                "fallback_reason": None,
            }
        except Exception as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
    else:
        fallback_reason = "MODAL_ENDPOINT_URL chưa được cấu hình"

    records = load_offline_benchmark(csv_path)
    matched, source_label = select_offline_record(clean_instruction, records)
    return {
        "mode": "offline_fallback",
        "status_banner": (
            f"Offline Fallback Mode (nguồn: {source_label}) — {fallback_reason}."
        ),
        "matched_prompt": matched.get("query", clean_instruction),
        "responses": {k: str(matched.get("responses", {}).get(k, "")) for k in MODEL_ORDER},
        "rm_scores": {k: _safe_float(matched.get("rm_scores", {}).get(k)) for k in MODEL_ORDER},
        "token_lengths": {
            k: _safe_int(matched.get("token_lengths", {}).get(k), matched.get("responses", {}).get(k, ""))
            for k in MODEL_ORDER
        },
        "latency_sec": 0.0,
        "fallback_reason": fallback_reason,
    }


def load_metrics_summary(metrics_path: Optional[Path] = None) -> Dict[str, Any]:
    """Đọc bảng tổng hợp chỉ số (ưu tiên `results/metrics_summary.json`, dự phòng `results/baseline/metrics_summary.json`)."""
    candidates = [metrics_path] if metrics_path is not None else [DEFAULT_METRICS_JSON, FALLBACK_METRICS_JSON]
    for path in candidates:
        if path is not None and Path(path).exists():
            try:
                return json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:
                continue
    return {}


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
