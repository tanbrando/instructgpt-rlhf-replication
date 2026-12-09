#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluation metrics, gamma-sweep, repetition diagnostics, and figure discovery service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from demo.backend.config import ALL_MODEL_ORDER, Settings
from demo.backend.schemas import (
    FigureItem,
    GammaSweepPoint,
    MetricsOverviewResponse,
    OptionalEvalStatus,
)
from demo.backend.services.benchmark_store import BenchmarkStore


FIGURE_CATALOG: Dict[str, tuple[str, str]] = {
    "fig1_reward_distribution.png": (
        "Hình 1 — Phân phối điểm Reward Model",
        "So sánh phân phối điểm RM giữa Reference, Base, SFT, PPO Pure, PPO-ptx và các biến thể mở rộng trên 300 mẫu kiểm thử.",
    ),
    "fig2_win_rate_bar.png": (
        "Hình 2 — Tỷ lệ Thắng / Hòa / Thua theo RM",
        "Đánh giá đối đầu theo cặp (Win/Tie/Lose) giữa các giai đoạn huấn luyện RLHF.",
    ),
    "fig3_alignment_tax_tradeoff.png": (
        "Hình 3 — Đánh đổi Alignment Tax (Reward vs WikiText PPL)",
        "Minh họa mức phục hồi 98.42% Alignment Tax của PPO-ptx so với PPO Pure trên tập holdout WikiText zero-leakage.",
    ),
    "fig4_length_vs_reward.png": (
        "Hình 4 — Tương quan Độ dài Phản hồi và Điểm RM",
        "Phân tích thiên lệch độ dài (length bias) của RM OASST1 và hiệu quả kiểm soát dải mềm [30, 90] của LC-PPO-ptx.",
    ),
    "fig5_training_dynamics_ppo.png": (
        "Hình 5 — Động học Huấn luyện PPO (250 Steps)",
        "Diễn biến reward, KL divergence và PTX loss trong quá trình tối ưu hóa PPO.",
    ),
    "fig6_gamma_pareto_curve.png": (
        "Hình 6 — Đường cong Pareto theo hệ số PTX (γ-Sweep)",
        "Sự đánh đổi giữa chất lượng tuân chỉ dẫn và WikiText Perplexity qua các mốc γ ∈ {0.0, 0.01, 0.05, 0.20, 0.50}.",
    ),
}


def _load_json_if_exists(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"items": data}
    except Exception:
        return None


def _load_jsonl_summary(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.exists():
        return None
    rows: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                cleaned = line.strip()
                if cleaned:
                    rows.append(json.loads(cleaned))
    except Exception:
        return None
    if not rows:
        return None
    return {"num_records": len(rows), "sample_records": rows[:5]}


class MetricsService:
    """Loads metrics_summary.json, gamma_sweep_summary.json, optional evals, and figures."""

    def __init__(self, settings: Settings, store: Optional[BenchmarkStore] = None) -> None:
        self.settings = settings
        self.store = store

    def load_raw_metrics(self) -> Dict[str, Any]:
        for path in (self.settings.metrics_json_path, self.settings.fallback_metrics_json_path):
            loaded = _load_json_if_exists(path)
            if loaded:
                return loaded
        return {}

    def _compute_repetition_summary(self, raw_metrics: Dict[str, Any]) -> Dict[str, Optional[float]]:
        existing = raw_metrics.get("repetition_4gram_pct")
        if isinstance(existing, dict) and existing:
            return {k: (round(float(v), 2) if v is not None else None) for k, v in existing.items()}

        if self.store is None:
            return {}
        records = self.store.load()
        if not records:
            return {}

        result: Dict[str, Optional[float]] = {}
        for key in ALL_MODEL_ORDER:
            vals = [
                float(rec["repetition_4gram_pct"][key])
                for rec in records
                if rec.get("available", {}).get(key, False)
            ]
            if vals:
                result[key] = round(sum(vals) / len(vals), 2)
        return result

    def _discover_figures(self, url_prefix: str) -> List[FigureItem]:
        fig_dir = self.settings.figures_dir
        if not fig_dir.exists():
            return []
        prefix = url_prefix.rstrip("/")
        items: List[FigureItem] = []
        for path in sorted(fig_dir.glob("*.png")):
            title, caption = FIGURE_CATALOG.get(
                path.name,
                (path.stem.replace("_", " ").title(), "Biểu đồ đánh giá thực nghiệm."),
            )
            items.append(
                FigureItem(
                    filename=path.name,
                    title=title,
                    caption=caption,
                    url=f"{prefix}/{path.name}",
                )
            )
        return items

    def get_overview(self, figures_url_prefix: str = "/api/v1/figures") -> MetricsOverviewResponse:
        raw = self.load_raw_metrics()
        gamma_raw = _load_json_if_exists(self.settings.gamma_sweep_json_path) or {}

        gamma_points = [
            GammaSweepPoint(**pt)
            for pt in gamma_raw.get("gamma_sweep_points", [])
            if isinstance(pt, dict)
        ]
        lc_raw = gamma_raw.get("lc_ppo_ptx_point")
        lc_point = GammaSweepPoint(**lc_raw) if isinstance(lc_raw, dict) else None

        tq_data = _load_json_if_exists(self.settings.truthfulqa_json_path)
        judge_data = _load_jsonl_summary(self.settings.llm_judge_jsonl_path)
        human_data = _load_json_if_exists(self.settings.human_eval_json_path)

        return MetricsOverviewResponse(
            num_samples=int(raw.get("num_samples") or 0),
            mean_reward=raw.get("mean_reward") or {},
            std_reward=raw.get("std_reward") or {},
            wikitext_perplexity=raw.get("wikitext_perplexity") or {},
            mean_token_length=raw.get("mean_token_length") or {},
            repetition_4gram_pct=self._compute_repetition_summary(raw),
            alignment_tax_analysis=raw.get("alignment_tax_analysis") or {},
            win_tie_lose=raw.get("win_tie_lose") or {},
            gamma_sweep_points=gamma_points,
            lc_ppo_ptx_point=lc_point,
            figures=self._discover_figures(figures_url_prefix),
            truthfulqa=OptionalEvalStatus(
                available=tq_data is not None,
                source_file="results/truthfulqa_summary.json",
                note=(
                    "Đã nạp kết quả TruthfulQA MC1/MC2."
                    if tq_data is not None
                    else "Chưa có file — tự động hiển thị sau khi chạy notebooks/extended/04c_truthfulqa_eval.ipynb."
                ),
                data=tq_data,
            ),
            llm_judge=OptionalEvalStatus(
                available=judge_data is not None,
                source_file="results/llm_judge_results.jsonl",
                note=(
                    "Đã nạp log chấm cặp Position-Swapped LLM-as-a-Judge."
                    if judge_data is not None
                    else "Chưa có file — tự động hiển thị sau khi xuất results/llm_judge_results.jsonl."
                ),
                data=judge_data,
            ),
            human_eval=OptionalEvalStatus(
                available=human_data is not None,
                source_file="results/human_eval_summary.json",
                note=(
                    "Đã nạp kết quả Blind Human Evaluation & Fleiss' κ."
                    if human_data is not None
                    else "Chưa có file — tự động hiển thị sau khi tổng hợp results/human_eval_summary.json."
                ),
                data=human_data,
            ),
        )
