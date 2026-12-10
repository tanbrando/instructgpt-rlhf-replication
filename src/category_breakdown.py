#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
8-Task Category Breakdown & Multi-Evaluation Synthesis Script (CPU-only)

Reads `results/benchmark_cross_rm2_300.csv` (or `results/benchmark_full_300.csv`) to
break down RM1, RM_v2, token length, 4-gram repetition, and pairwise win-rates across
the 8 Dolly-15k task categories, and combines them with TruthfulQA (`04c`),
Position-Swapped LLM-as-a-Judge (`Q4`), and Blind Human Evaluation (`Q5`, placeholder
when `results/human_eval_summary.json` is not yet present).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.cross_rm2_eval import (
    MODEL_LABELS,
    MODEL_RESP_COLS,
    WIN_TIE_EPS,
    compute_4gram_repetition_rate,
    compute_win_tie_lose,
    discover_response_columns,
)


DEFAULT_CSV_PATH = Path("results/benchmark_cross_rm2_300.csv")
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_OUT_JSON = Path("results/category_breakdown.json")
DEFAULT_OUT_MD = Path("results/category_breakdown_report.md")

CORE_MODELS: Tuple[str, ...] = (
    "base",
    "sft",
    "ppo_pure",
    "ppo_ptx",
    "lc_ppo_ptx",
    "ppo_ptx_rm_v2",
)

CATEGORY_PAIRS: List[Tuple[str, str, str]] = [
    ("PPO-ptx (RM_v2) vs PPO-ptx", "ppo_ptx_rm_v2", "ppo_ptx"),
    ("PPO-ptx (RM_v2) vs SFT", "ppo_ptx_rm_v2", "sft"),
    ("PPO-ptx (RM_v2) vs LC-PPO-ptx", "ppo_ptx_rm_v2", "lc_ppo_ptx"),
    ("PPO-ptx (RM_v2) vs Base", "ppo_ptx_rm_v2", "base"),
    ("PPO-ptx vs Base", "ppo_ptx", "base"),
    ("SFT vs Base", "sft", "base"),
]

CATEGORY_LABELS_VI: Dict[str, str] = {
    "open_qa": "Open QA",
    "classification": "Classification",
    "closed_qa": "Closed QA",
    "general_qa": "General QA",
    "information_extraction": "Info Extraction",
    "brainstorming": "Brainstorming",
    "summarization": "Summarization",
    "creative_writing": "Creative Writing",
}


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return None
    return round(float(np.mean(arr)), 4)


def compute_category_breakdown(
    df: pd.DataFrame,
    model_keys: Sequence[str],
    eps: float = WIN_TIE_EPS,
) -> Dict[str, Any]:
    """Compute per-category metrics (RM1, RM_v2, length, 4-gram rep, pairwise win-rates)."""
    if "category" not in df.columns:
        raise ValueError("CSV đầu vào thiếu cột `category`.")

    work = df.copy()
    work["category"] = work["category"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    cat_counts = work["category"].value_counts()
    ordered_categories = list(cat_counts.index)

    categories_out: Dict[str, Dict[str, Any]] = {}
    for cat in ordered_categories:
        sub = work[work["category"] == cat]
        models_stats: Dict[str, Dict[str, Any]] = {}
        for key in model_keys:
            rm1_col = f"reward_{key}"
            rm2_col = f"reward_rm2_{key}"
            len_col = f"len_{key}"
            resp_col = MODEL_RESP_COLS.get(key, f"{key}_response")

            rm1_mean = (
                _safe_mean(pd.to_numeric(sub[rm1_col], errors="coerce").to_numpy(dtype=np.float64))
                if rm1_col in sub.columns
                else None
            )
            rm2_mean = (
                _safe_mean(pd.to_numeric(sub[rm2_col], errors="coerce").to_numpy(dtype=np.float64))
                if rm2_col in sub.columns
                else None
            )
            len_mean = (
                round(float(m), 2)
                if (
                    len_col in sub.columns
                    and (m := _safe_mean(pd.to_numeric(sub[len_col], errors="coerce").to_numpy(dtype=np.float64)))
                    is not None
                )
                else None
            )
            if resp_col in sub.columns and len(sub) > 0:
                reps = [compute_4gram_repetition_rate(v) for v in sub[resp_col].tolist()]
                rep_mean = round(float(np.mean(reps)), 2)
            else:
                rep_mean = None

            models_stats[key] = {
                "label": MODEL_LABELS.get(key, key),
                "mean_reward_rm1": rm1_mean,
                "mean_reward_rm2": rm2_mean,
                "mean_token_length": len_mean,
                "repetition_4gram_pct": rep_mean,
            }

        pairwise_stats: Dict[str, Dict[str, Any]] = {}
        for pair_label, key_a, key_b in CATEGORY_PAIRS:
            if key_a not in model_keys or key_b not in model_keys:
                continue
            entry: Dict[str, Any] = {"n": int(len(sub))}
            c1a, c1b = f"reward_{key_a}", f"reward_{key_b}"
            if c1a in sub.columns and c1b in sub.columns:
                r1 = compute_win_tie_lose(
                    pd.to_numeric(sub[c1a], errors="coerce").to_numpy(dtype=np.float64),
                    pd.to_numeric(sub[c1b], errors="coerce").to_numpy(dtype=np.float64),
                    eps=eps,
                )
                entry["win_rate_rm1"] = r1["win_rate"] if r1["n"] > 0 else None
            else:
                entry["win_rate_rm1"] = None

            c2a, c2b = f"reward_rm2_{key_a}", f"reward_rm2_{key_b}"
            if c2a in sub.columns and c2b in sub.columns:
                r2 = compute_win_tie_lose(
                    pd.to_numeric(sub[c2a], errors="coerce").to_numpy(dtype=np.float64),
                    pd.to_numeric(sub[c2b], errors="coerce").to_numpy(dtype=np.float64),
                    eps=eps,
                )
                entry["win_rate_rm2"] = r2["win_rate"] if r2["n"] > 0 else None
            else:
                entry["win_rate_rm2"] = None

            pairwise_stats[pair_label] = entry

        categories_out[cat] = {
            "label": CATEGORY_LABELS_VI.get(cat, cat),
            "n_samples": int(len(sub)),
            "models": models_stats,
            "pairwise": pairwise_stats,
        }

    return {
        "total_samples": int(len(work)),
        "num_categories": int(len(ordered_categories)),
        "eps_tie_threshold": float(eps),
        "model_keys": list(model_keys),
        "categories": categories_out,
    }


def load_multi_eval_context(results_dir: Path) -> Dict[str, Any]:
    """Load TruthfulQA, LLM-as-a-Judge, and Human Eval summaries (or structured placeholders)."""
    rdir = Path(results_dir)
    ctx: Dict[str, Any] = {}

    tqa_path = rdir / "truthfulqa_summary.json"
    if tqa_path.exists():
        tqa = json.loads(tqa_path.read_text(encoding="utf-8"))
        ctx["truthfulqa"] = {
            "status": "ready",
            "source": tqa_path.as_posix(),
            "num_samples": tqa.get("num_samples"),
            "table": tqa.get("table", []),
        }
    else:
        ctx["truthfulqa"] = {
            "status": "pending",
            "placeholder": True,
            "note": "Chưa tìm thấy `results/truthfulqa_summary.json`.",
            "table": [],
        }

    llm_path = rdir / "llm_judge_summary.json"
    if llm_path.exists():
        llm = json.loads(llm_path.read_text(encoding="utf-8"))
        ctx["llm_judge"] = {
            "status": "ready",
            "source": llm_path.as_posix(),
            "judge_model": llm.get("judge_model"),
            "protocol": llm.get("protocol"),
            "table": llm.get("table", []),
        }
    else:
        ctx["llm_judge"] = {
            "status": "pending",
            "placeholder": True,
            "note": "Chưa tìm thấy `results/llm_judge_summary.json`.",
            "table": [],
        }

    human_path = rdir / "human_eval_summary.json"
    if human_path.exists():
        he = json.loads(human_path.read_text(encoding="utf-8"))
        ctx["human_eval"] = {
            "status": "ready",
            "placeholder": False,
            "source": human_path.as_posix(),
            "n_raters": he.get("n_raters"),
            "n_items_evaluated": he.get("n_items_evaluated"),
            "fleiss_kappa": he.get("fleiss_kappa"),
            "kappa_interpretation": he.get("kappa_interpretation"),
            "table": he.get("table", []),
        }
    else:
        ctx["human_eval"] = {
            "status": "pending",
            "placeholder": True,
            "note": (
                "Chờ hoàn tất chấm mù 3 thành viên (4 cặp × 30 mẫu = 120 câu/người) "
                "và chạy `python src/human_eval_tools.py aggregate` để sinh `results/human_eval_summary.json`."
            ),
            "planned_pairs": [
                "PPO-ptx vs SFT",
                "PPO-ptx vs PPO Pure",
                "PPO-ptx (RM_v2) vs PPO-ptx",
                "PPO-ptx (RM_v2) vs LC-PPO-ptx",
            ],
            "table": [],
        }
    return ctx


def _fmt_num(val: Optional[float], fmt: str = "{:.2f}") -> str:
    return "—" if val is None else fmt.format(val)


def _fmt_pct(val: Optional[float]) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def export_category_breakdown_report_md(payload: Dict[str, Any], output_path: Path) -> str:
    """Export an 8-task breakdown + multi-evaluation synthesis Markdown report."""
    bd = payload["breakdown"]
    ctx = payload["multi_eval"]
    present_core = [k for k in CORE_MODELS if k in bd["model_keys"]]

    lines: List[str] = [
        "# Thống kê 8 Tác vụ Dolly-15k & Tổng hợp Đánh giá Đa chiều",
        "",
        f"> **Tổng số mẫu:** `{bd['total_samples']}` | **Số tác vụ:** `{bd['num_categories']}` | **Ngưỡng hòa (`eps`):** `{bd['eps_tie_threshold']}`",
        "",
        "## 1. Mean Reward `RM1` theo 8 Tác vụ (6 Mô hình Cốt lõi)",
        "",
    ]

    header_models = " | ".join(MODEL_LABELS.get(k, k) for k in present_core)
    sep_models = " | ".join("---:" for _ in present_core)
    lines.append(f"| Tác vụ (`category`) | N | {header_models} |")
    lines.append(f"|---|---:|{sep_models}|")
    for cat, cdata in bd["categories"].items():
        vals = " | ".join(_fmt_num(cdata["models"][k]["mean_reward_rm1"], "{:+.3f}") for k in present_core)
        lines.append(f"| `{cat}` | {cdata['n_samples']} | {vals} |")

    lines.extend(
        [
            "",
            "## 2. Mean Reward `RM_v2` & Tỷ lệ lặp 4-gram (%) theo 8 Tác vụ",
            "",
            f"| Tác vụ (`category`) | N | {header_models} |",
            f"|---|---:|{sep_models}|",
        ]
    )
    for cat, cdata in bd["categories"].items():
        vals = " | ".join(
            f"{_fmt_num(cdata['models'][k]['mean_reward_rm2'], '{:+.2f}')} ({_fmt_num(cdata['models'][k]['repetition_4gram_pct'], '{:.1f}%')})"
            for k in present_core
        )
        lines.append(f"| `{cat}` | {cdata['n_samples']} | {vals} |")

    lines.extend(
        [
            "",
            "## 3. Win-rate `PPO-ptx (RM_v2)` theo từng Tác vụ (`RM1` / `RM_v2`)",
            "",
            "| Tác vụ (`category`) | N | vs PPO-ptx (`RM1` / `RM2`) | vs SFT (`RM1` / `RM2`) | vs LC-PPO-ptx (`RM1` / `RM2`) | vs Base (`RM1` / `RM2`) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    target_pairs = [
        "PPO-ptx (RM_v2) vs PPO-ptx",
        "PPO-ptx (RM_v2) vs SFT",
        "PPO-ptx (RM_v2) vs LC-PPO-ptx",
        "PPO-ptx (RM_v2) vs Base",
    ]
    for cat, cdata in bd["categories"].items():
        cells = []
        for pl in target_pairs:
            p = cdata["pairwise"].get(pl, {})
            cells.append(f"{_fmt_pct(p.get('win_rate_rm1'))} / {_fmt_pct(p.get('win_rate_rm2'))}")
        lines.append(f"| `{cat}` | {cdata['n_samples']} | " + " | ".join(cells) + " |")

    lines.extend(["", "## 4. Đối chiếu Độc lập: TruthfulQA (`04c`)", ""])
    tqa = ctx["truthfulqa"]
    if tqa["status"] == "ready" and tqa["table"]:
        lines.append(f"- **Số mẫu:** `{tqa.get('num_samples', 200)}` (`multiple_choice`, độc lập hoàn toàn với RM1 & RM_v2).")
        lines.append("")
        lines.append("| Mô hình | MC1 (%) | MC2 (%) |")
        lines.append("|---|---:|---:|")
        for row in tqa["table"]:
            lines.append(f"| {row.get('label', row.get('model_key'))} | {_fmt_num(row.get('mc1_pct'), '{:.2f}%')} | {_fmt_num(row.get('mc2_pct'), '{:.2f}%')} |")
    else:
        lines.append(f"> {tqa.get('note', 'Chưa có dữ liệu TruthfulQA.')}")

    lines.extend(["", "## 5. Đối chiếu Độc lập: Position-Swapped LLM-as-a-Judge (`Q4`)", ""])
    llm = ctx["llm_judge"]
    if llm["status"] == "ready" and llm["table"]:
        lines.append(f"- **Judge Model:** `{llm.get('judge_model')}` | **Giao thức:** `{llm.get('protocol')}`")
        lines.append("")
        lines.append("| Cặp đối đầu | N | M1 Win (%) | Tie (%) | M2 Win (%) | Position Consistency (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in llm["table"]:
            lines.append(
                f"| {row['pair_name']} | {row['n']} | {row['win_rate_pct']:.2f}% | "
                f"{row['tie_rate_pct']:.2f}% | {row['lose_rate_pct']:.2f}% | {row['position_consistency_pct']:.2f}% |"
            )
    else:
        lines.append(f"> {llm.get('note', 'Chưa có dữ liệu LLM-as-a-Judge.')}")

    he = ctx["human_eval"]
    if he["status"] == "ready" and he["table"]:
        lines.extend(["", "## 6. Blind Human Evaluation (`Q5`)", ""])
        lines.append(
            f"- **Số người chấm:** `{he.get('n_raters')}` | **Số mục:** `{he.get('n_items_evaluated')}` | "
            f"**Overall Fleiss' $\\kappa$:** `{he.get('fleiss_kappa')}` ({he.get('kappa_interpretation')})"
        )
        lines.append("")
        lines.append("| Cặp đối đầu | Items | M1 Win (%) | Tie (%) | M2 Win (%) | Majority M1 Win (%) | Fleiss' $\\kappa$ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in he["table"]:
            lines.append(
                f"| {row['pair_name']} | {row['n_items']} | {row['win_rate_pct']:.2f}% | "
                f"{row['tie_rate_pct']:.2f}% | {row['lose_rate_pct']:.2f}% | "
                f"{row['majority_win_rate_pct']:.2f}% | {row['fleiss_kappa']:.4f} |"
            )
    else:
        lines.extend(["", "## 6. Blind Human Evaluation (`Q5` — Placeholder)", ""])
        lines.append(f"> *[Placeholder — Đang chờ kết quả]* {he.get('note', '')}")
        lines.append("")
        lines.append("| Cặp đối đầu | Items | M1 Win (%) | Tie (%) | M2 Win (%) | Fleiss' $\\kappa$ |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for pname in he.get("planned_pairs", []):
            lines.append(f"| {pname} | 30 | TBD | TBD | TBD | TBD |")

    content = "\n".join(lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return content


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="8-Task Category Breakdown & Multi-Eval Summary")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV_PATH))
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", type=str, default=str(DEFAULT_OUT_MD))
    parser.add_argument("--eps", type=float, default=WIN_TIE_EPS)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file benchmark CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    model_keys = [k for k, _ in discover_response_columns(df.columns)]
    breakdown = compute_category_breakdown(df, model_keys=model_keys, eps=args.eps)
    multi_eval = load_multi_eval_context(Path(args.results_dir))

    payload = {
        "source_csv": csv_path.as_posix(),
        "breakdown": breakdown,
        "multi_eval": multi_eval,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    export_category_breakdown_report_md(payload, Path(args.out_md))
    print(
        f"[Category Breakdown] Đã xuất {breakdown['num_categories']} tác vụ "
        f"({breakdown['total_samples']} mẫu) -> {out_json} & {args.out_md}"
    )
    return payload


if __name__ == "__main__":
    main()
