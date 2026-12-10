#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module 4D: Cross-RM2 Evaluation (RM1 x RM2 Re-scoring)
Project: Reproducing "Training language models to follow instructions with human feedback"
         (InstructGPT — Ouyang et al., 2022)

Re-scores the 300 pre-generated responses in `benchmark_full_300.csv` (from Module 4B)
using the Anti-Repetition Debiased Reward Model (`RM_v2`, `tanbrando/rlhf-instructgpt-rs-rm-v2`)
without regenerating any model outputs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


BASE_MODEL = "EleutherAI/pythia-1.4b"
MAX_RM_TOKENS = 512
RM_PROMPT_LIMIT = 320
RM_BATCH_SIZE = 16
WIN_TIE_EPS = 1e-4

IN_DISTRIBUTION_NOTE = (
    "Lưu ý khoa học (In-Distribution Caveat): Mô hình `PPO-ptx (RM_v2)` được tối ưu "
    "trực tiếp trên `RM_v2`, do đó có lợi thế in-distribution khi chấm bằng `RM_v2` "
    "(tương tự lợi thế của `PPO-ptx` trên `RM1`). Bảng đối chứng chéo `RM1 × RM2` này "
    "dùng để kiểm chứng hiệu quả khử thiên lệch lặp/độ dài của `RM_v2` (đặc biệt trên `Base`) "
    "và phân tích chéo 2 chiều, KHÔNG thay thế benchmark chuẩn `04b` (`RM1`) hay `04c` (TruthfulQA)."
)

# Canonical ordering: (model_key, response_column_name, display_label)
MODEL_SPEC: List[Tuple[str, str, str]] = [
    ("ref", "reference_response", "Reference (Dolly-15k)"),
    ("base", "base_response", "Base (Pythia-1.4B)"),
    ("sft", "sft_response", "SFT (Dolly-15k LoRA)"),
    ("ppo_pure", "ppo_pure_response", "PPO Pure (γ=0.0)"),
    ("ppo_ptx_g001", "ppo_ptx_g001_response", "PPO-ptx (γ=0.01)"),
    ("ppo_ptx", "ppo_ptx_response", "PPO-ptx (γ=0.05)"),
    ("ppo_ptx_g020", "ppo_ptx_g020_response", "PPO-ptx (γ=0.20)"),
    ("ppo_ptx_g050", "ppo_ptx_g050_response", "PPO-ptx (γ=0.50)"),
    ("lc_ppo_ptx", "lc_ppo_ptx_response", "LC-PPO-ptx (γ=0.05)"),
    ("ppo_ptx_rm_v2", "ppo_ptx_rm_v2_response", "PPO-ptx (RM_v2)"),
]

MODEL_LABELS: Dict[str, str] = {key: label for key, _, label in MODEL_SPEC}
MODEL_RESP_COLS: Dict[str, str] = {key: col for key, col, _ in MODEL_SPEC}

PAIRWISE_SPECS: List[Tuple[str, str, str]] = [
    ("PPO-ptx (RM_v2) vs Base", "ppo_ptx_rm_v2", "base"),
    ("PPO-ptx (RM_v2) vs SFT", "ppo_ptx_rm_v2", "sft"),
    ("PPO-ptx (RM_v2) vs PPO Pure", "ppo_ptx_rm_v2", "ppo_pure"),
    ("PPO-ptx (RM_v2) vs PPO-ptx", "ppo_ptx_rm_v2", "ppo_ptx"),
    ("PPO-ptx (RM_v2) vs LC-PPO-ptx", "ppo_ptx_rm_v2", "lc_ppo_ptx"),
    ("PPO-ptx (RM_v2) vs Ref", "ppo_ptx_rm_v2", "ref"),
    ("PPO-ptx vs Base", "ppo_ptx", "base"),
    ("PPO-ptx vs SFT", "ppo_ptx", "sft"),
    ("LC-PPO-ptx vs Base", "lc_ppo_ptx", "base"),
    ("SFT vs Base", "sft", "base"),
]

_RM_V2_TOKENS = ("rm_v2", "rm-v2", "rmv2")


def _default_search_roots(include_working: bool = True) -> List[Path]:
    roots: List[Path] = []
    if Path("/kaggle/working").exists() or Path("/kaggle/input").exists():
        # Match eval_and_visualize.py order: /kaggle/working before /kaggle/input
        candidates = (Path("/kaggle/working"), Path("/kaggle/input")) if include_working else (Path("/kaggle/input"),)
    else:
        candidates = (Path("results"),)
    for candidate in candidates:
        if candidate.exists() and candidate not in roots:
            roots.append(candidate)
    return roots


def _is_valid_rm_dir(path: Path) -> bool:
    return (
        (path / "reward_head.safetensors").exists()
        and (path / "best_rm_adapter" / "adapter_config.json").exists()
    )


def _rm_v2_match_score(path: Path, root: Optional[Path] = None) -> int:
    """Return >0 if path indicates RM_v2, scoring direct folder name higher than ancestor."""
    name_low = path.name.lower()
    if any(tok in name_low for tok in _RM_V2_TOKENS):
        return 2
    target = str(path.relative_to(root)) if root is not None else str(path)
    if any(tok in target.lower() for tok in _RM_V2_TOKENS):
        return 1
    return 0


def detect_rm_v2_dir(
    override: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Path:
    """Auto-detect `oasst1_pythia_rm_v2` (`best_rm_adapter/` + `reward_head.safetensors`)."""
    if override:
        p = Path(override)
        if _is_valid_rm_dir(p):
            return p
        candidates: List[Tuple[int, Path]] = []
        for hf in sorted(p.rglob("reward_head.safetensors")):
            if _is_valid_rm_dir(hf.parent):
                candidates.append((_rm_v2_match_score(hf.parent, p), hf.parent))
        if candidates:
            candidates.sort(key=lambda item: (-item[0], str(item[1])))
            return candidates[0][1]
        raise FileNotFoundError(
            f"RM_V2_DIR_OVERRIDE không chứa đủ `best_rm_adapter/` và `reward_head.safetensors`: {override}"
        )

    roots = search_roots if search_roots is not None else _default_search_roots(include_working=True)
    scored: List[Tuple[int, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        for hf in sorted(root.rglob("reward_head.safetensors")):
            cand = hf.parent
            if not _is_valid_rm_dir(cand):
                continue
            score = _rm_v2_match_score(cand, root)
            if score > 0:
                scored.append((score, cand))
    if scored:
        scored.sort(key=lambda item: (-item[0], str(item[1])))
        return scored[0][1]
    raise FileNotFoundError(
        "Không tìm thấy thư mục `RM_v2` (`rm_v2`/`rm-v2`/`rmv2` chứa `best_rm_adapter/` + "
        "`reward_head.safetensors`). Hãy gắn Dataset `tanbrando/rlhf-instructgpt-rs-rm-v2`."
    )


def detect_sft_adapter_dir_standalone(
    override: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Path:
    """Auto-detect Stage 1 SFT LoRA adapter (`best_lora_adapter`)."""
    if override:
        p = Path(override)
        if (p / "adapter_config.json").exists():
            return p
        for cfg in sorted(p.rglob("adapter_config.json")):
            return cfg.parent
        raise FileNotFoundError(f"SFT_ADAPTER_DIR_OVERRIDE không hợp lệ: {override}")

    roots = search_roots if search_roots is not None else _default_search_roots(include_working=False)
    candidates: List[Tuple[int, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        for cfg in sorted(root.rglob("adapter_config.json")):
            parent = cfg.parent
            rel_low = str(parent.relative_to(root)).lower()
            if any(bad in rel_low for bad in ("rm_adapter", "ppo", "rm_v2", "rm-v2", "rmv2")):
                continue
            score = 0
            if "best_lora_adapter" in rel_low:
                score += 100
            if "sft" in rel_low:
                score += 50
            candidates.append((score, parent))
    if candidates:
        candidates.sort(key=lambda item: (-item[0], str(item[1])))
        return candidates[0][1]
    raise FileNotFoundError(
        "Không tìm thấy SFT adapter (`best_lora_adapter/adapter_config.json`). "
        "Hãy gắn Dataset `tanbrando/rlhf-instructgpt-rs-sft`."
    )


def detect_benchmark_csv(
    override: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Path:
    """Auto-detect `benchmark_full_300.csv` generated by Module 4B."""
    if override:
        p = Path(override)
        if p.is_file():
            return p
        if p.is_dir():
            for csv_file in sorted(p.rglob("benchmark_full_300.csv")):
                return csv_file
        raise FileNotFoundError(f"BENCHMARK_CSV_OVERRIDE không tồn tại: {override}")

    roots = search_roots if search_roots is not None else _default_search_roots(include_working=True)
    for root in roots:
        if not root.exists():
            continue
        for csv_file in sorted(root.rglob("benchmark_full_300.csv")):
            return csv_file
    raise FileNotFoundError(
        "Không tìm thấy `benchmark_full_300.csv`. Hãy gắn output của `04b-eval-unified` "
        "hoặc truyền `--benchmark-csv`."
    )


def discover_response_columns(columns: Sequence[str]) -> List[Tuple[str, str]]:
    """Return canonical `(model_key, response_col)` pairs present in `columns`."""
    col_set = set(columns)
    return [(key, col) for key, col, _ in MODEL_SPEC if col in col_set]


def validate_benchmark_dataframe(df: pd.DataFrame) -> List[Tuple[str, str]]:
    """Validate required `query` column and return only non-empty response columns."""
    if "query" not in df.columns:
        raise ValueError("CSV đầu vào thiếu cột bắt buộc `query`.")
    present = discover_response_columns(df.columns)
    non_empty: List[Tuple[str, str]] = []
    for key, col in present:
        if any(_safe_text(v).strip() for v in df[col].tolist()):
            non_empty.append((key, col))
    if not non_empty:
        raise ValueError("Không tìm thấy cột response nào có dữ liệu hợp lệ trong CSV đầu vào.")
    return non_empty


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if pd.isna(value):
        return ""
    return str(value)


def compute_4gram_repetition_rate(text: Any) -> float:
    """Compute percentage of repeated 4-grams in `[0.0, 100.0]`."""
    clean = _safe_text(text).strip()
    if not clean:
        return 0.0
    tokens = re.findall(r"\S+", clean.lower())
    if len(tokens) < 4:
        return 0.0
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    if not ngrams:
        return 0.0
    unique_count = len(set(ngrams))
    rep_ratio = 1.0 - (unique_count / float(len(ngrams)))
    return round(max(0.0, min(100.0, rep_ratio * 100.0)), 4)


def compute_win_tie_lose(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    eps: float = WIN_TIE_EPS,
) -> Dict[str, Any]:
    """Compute Win / Tie / Lose of model A vs model B with tie threshold `eps`."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Kích thước scores_a {a.shape} không khớp scores_b {b.shape}")
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = int(len(a))
    if n == 0:
        return {
            "n": 0,
            "win": 0,
            "tie": 0,
            "lose": 0,
            "win_rate": 0.0,
            "tie_rate": 0.0,
            "lose_rate": 0.0,
        }
    diff = a - b
    win = int(np.sum(diff > eps))
    lose = int(np.sum(diff < -eps))
    tie = int(n - win - lose)
    return {
        "n": n,
        "win": win,
        "tie": tie,
        "lose": lose,
        "win_rate": round(win / n, 4),
        "tie_rate": round(tie / n, 4),
        "lose_rate": round(lose / n, 4),
    }


def compute_pearson_correlation(
    x_values: Sequence[float],
    y_values: Sequence[float],
) -> Dict[str, float]:
    """Compute Pearson correlation (r, p_value) safely, returning (0.0, 1.0) on zero variance."""
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = len(x)
    if n < 3:
        return {"pearson_r": 0.0, "p_value": 1.0}
    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x_std <= 1e-12 or y_std <= 1e-12:
        return {"pearson_r": 0.0, "p_value": 1.0}
    r = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(r):
        return {"pearson_r": 0.0, "p_value": 1.0}
    r = max(-1.0, min(1.0, r))
    if abs(r) >= 1.0 - 1e-12:
        p_val = 0.0
    else:
        try:
            from scipy import stats

            _, p_val = stats.pearsonr(x, y)
            p_val = float(p_val)
        except Exception:
            # Normal approximation fallback via Fisher z-transform if scipy unavailable
            z = 0.5 * math.log((1.0 + r) / (1.0 - r)) * math.sqrt(max(1, n - 3))
            p_val = float(math.erfc(abs(z) / math.sqrt(2.0)))
    if not math.isfinite(p_val):
        p_val = 1.0
    return {"pearson_r": round(r, 4), "p_value": round(p_val, 6)}


def _safe_mean_std(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return None, None
    return round(float(np.mean(arr)), 4), round(float(np.std(arr)), 4)


def _rank_descending(means: Dict[str, Optional[float]]) -> Dict[str, Optional[int]]:
    valid = [(k, v) for k, v in means.items() if v is not None]
    valid.sort(key=lambda item: (-item[1], item[0]))
    ranks: Dict[str, Optional[int]] = {k: None for k in means}
    for idx, (k, _) in enumerate(valid, start=1):
        ranks[k] = idx
    return ranks


def compute_cross_rm_metrics(
    df: pd.DataFrame,
    model_keys: Sequence[str],
    eps: float = WIN_TIE_EPS,
) -> Dict[str, Any]:
    """Compute cross-evaluation summary comparing RM1 vs RM_v2 across present models."""
    mean_rm1_map: Dict[str, Optional[float]] = {}
    mean_rm2_map: Dict[str, Optional[float]] = {}
    models_out: Dict[str, Dict[str, Any]] = {}

    for key in model_keys:
        rm2_col = f"reward_rm2_{key}"
        if rm2_col not in df.columns:
            continue
        rm1_col = f"reward_{key}"
        len_col = f"len_{key}"
        resp_col = MODEL_RESP_COLS.get(key, f"{key}_response")

        rm2_vals = pd.to_numeric(df[rm2_col], errors="coerce").to_numpy(dtype=np.float64)
        mean_rm2, std_rm2 = _safe_mean_std(rm2_vals)
        mean_rm2_map[key] = mean_rm2

        if rm1_col in df.columns:
            rm1_vals = pd.to_numeric(df[rm1_col], errors="coerce").to_numpy(dtype=np.float64)
            mean_rm1, std_rm1 = _safe_mean_std(rm1_vals)
        else:
            mean_rm1, std_rm1 = None, None
        mean_rm1_map[key] = mean_rm1

        if resp_col in df.columns:
            rep_vals = [compute_4gram_repetition_rate(v) for v in df[resp_col].tolist()]
            mean_rep = round(float(np.mean(rep_vals)), 2) if rep_vals else 0.0
            rep_corr_rm2 = compute_pearson_correlation(rep_vals, rm2_vals)
        else:
            mean_rep = None
            rep_corr_rm2 = None

        if len_col in df.columns:
            len_vals = pd.to_numeric(df[len_col], errors="coerce").to_numpy(dtype=np.float64)
            mean_len, _ = _safe_mean_std(len_vals)
            len_corr_rm2 = compute_pearson_correlation(len_vals, rm2_vals)
        else:
            mean_len = None
            len_corr_rm2 = None

        delta_rm2_vs_rm1 = (
            round(mean_rm2 - mean_rm1, 4)
            if (mean_rm2 is not None and mean_rm1 is not None)
            else None
        )

        models_out[key] = {
            "label": MODEL_LABELS.get(key, key),
            "mean_reward_rm1": mean_rm1,
            "std_reward_rm1": std_rm1,
            "mean_reward_rm2": mean_rm2,
            "std_reward_rm2": std_rm2,
            "delta_rm2_vs_rm1": delta_rm2_vs_rm1,
            "rank_rm1": None,
            "rank_rm2": None,
            "mean_token_length": mean_len,
            "repetition_4gram_pct": mean_rep,
            "length_reward_corr_rm2": len_corr_rm2,
            "repetition_reward_corr_rm2": rep_corr_rm2,
        }

    ranks_rm1 = _rank_descending(mean_rm1_map)
    ranks_rm2 = _rank_descending(mean_rm2_map)
    for key, entry in models_out.items():
        entry["rank_rm1"] = ranks_rm1.get(key)
        entry["rank_rm2"] = ranks_rm2.get(key)

    win_tie_lose_rm2: Dict[str, Dict[str, Any]] = {}
    for pair_label, key_a, key_b in PAIRWISE_SPECS:
        col_a_rm2 = f"reward_rm2_{key_a}"
        col_b_rm2 = f"reward_rm2_{key_b}"
        if col_a_rm2 not in df.columns or col_b_rm2 not in df.columns:
            continue
        res_rm2 = compute_win_tie_lose(
            pd.to_numeric(df[col_a_rm2], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(df[col_b_rm2], errors="coerce").to_numpy(dtype=np.float64),
            eps=eps,
        )
        col_a_rm1 = f"reward_{key_a}"
        col_b_rm1 = f"reward_{key_b}"
        if col_a_rm1 in df.columns and col_b_rm1 in df.columns:
            res_rm1 = compute_win_tie_lose(
                pd.to_numeric(df[col_a_rm1], errors="coerce").to_numpy(dtype=np.float64),
                pd.to_numeric(df[col_b_rm1], errors="coerce").to_numpy(dtype=np.float64),
                eps=eps,
            )
            if res_rm1["n"] > 0:
                res_rm2["win_rate_rm1"] = res_rm1["win_rate"]
                res_rm2["delta_win_rate_rm2_vs_rm1"] = round(
                    res_rm2["win_rate"] - res_rm1["win_rate"], 4
                )
            else:
                res_rm2["win_rate_rm1"] = None
                res_rm2["delta_win_rate_rm2_vs_rm1"] = None
        else:
            res_rm2["win_rate_rm1"] = None
            res_rm2["delta_win_rate_rm2_vs_rm1"] = None
        win_tie_lose_rm2[pair_label] = res_rm2

    return {
        "meta": {
            "num_samples": int(len(df)),
            "eps_tie_threshold": float(eps),
            "evaluator_rm": "RM_v2 (tanbrando/rlhf-instructgpt-rs-rm-v2)",
            "baseline_rm": "RM1 (tanbrando/rlhf-instructgpt-rs-rm)",
            "in_distribution_note": IN_DISTRIBUTION_NOTE,
        },
        "models": models_out,
        "win_tie_lose_rm2": win_tie_lose_rm2,
    }


def _fmt_opt(val: Optional[float], fmt: str = "{:.4f}") -> str:
    return "—" if val is None else fmt.format(val)


def _clean_md_snippet(text: Any, max_chars: int = 180) -> str:
    clean = _safe_text(text).replace("\r", " ").replace("\n", " \\n ").replace("|", "\\|").strip()
    if len(clean) > max_chars:
        return clean[: max_chars - 3] + "..."
    return clean


def export_cross_rm_report_md(
    summary: Dict[str, Any],
    df: pd.DataFrame,
    output_path: Path,
    top_k: int = 5,
) -> str:
    """Export a slide/report-ready Markdown summary comparing RM1 vs RM_v2."""
    lines: List[str] = [
        "# Báo cáo Đánh giá Đối chứng Chéo (`RM1 × RM_v2`)",
        "",
        f"> **Số mẫu:** `{summary['meta']['num_samples']}` | **Ngưỡng hòa (`eps`):** `{summary['meta']['eps_tie_threshold']}`",
        "",
        f"> [!IMPORTANT]",
        f"> {summary['meta']['in_distribution_note']}",
        "",
        "## 1. Bảng Tổng hợp Điểm thưởng & Thứ hạng (`RM1` vs `RM_v2`)",
        "",
        "| Mô hình | RM1 Mean | Hạng RM1 | RM_v2 Mean | Hạng RM_v2 | Δ(RM_v2 − RM1) | 4-gram Rep (%) | Corr(Rep, RM_v2) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    ordered = sorted(
        summary["models"].items(),
        key=lambda item: (
            item[1]["rank_rm2"] if item[1]["rank_rm2"] is not None else 999,
            item[0],
        ),
    )
    for _, m in ordered:
        r_rm1 = f"#{m['rank_rm1']}" if m["rank_rm1"] is not None else "—"
        r_rm2 = f"#{m['rank_rm2']}" if m["rank_rm2"] is not None else "—"
        rep_corr = m.get("repetition_reward_corr_rm2")
        rep_corr_str = _fmt_opt(rep_corr["pearson_r"], "{:+.4f}") if isinstance(rep_corr, dict) else "—"
        lines.append(
            f"| {m['label']} | {_fmt_opt(m['mean_reward_rm1'], '{:+.4f}')} | {r_rm1} | "
            f"{_fmt_opt(m['mean_reward_rm2'], '{:+.4f}')} | {r_rm2} | "
            f"{_fmt_opt(m['delta_rm2_vs_rm1'], '{:+.4f}')} | "
            f"{_fmt_opt(m['repetition_4gram_pct'], '{:.2f}%')} | {rep_corr_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. So sánh Win-rate Đối đầu (`RM1` vs `RM_v2`)",
            "",
            "| Cặp đối đầu | Win-rate RM1 | Win-rate RM_v2 | Tie (RM_v2) | Lose (RM_v2) | Δ Win-rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for pair_label, stats in summary["win_tie_lose_rm2"].items():
        wr1 = f"{stats['win_rate_rm1'] * 100:.2f}%" if stats.get("win_rate_rm1") is not None else "—"
        wr2 = f"{stats['win_rate'] * 100:.2f}%"
        tr2 = f"{stats['tie_rate'] * 100:.2f}%"
        lr2 = f"{stats['lose_rate'] * 100:.2f}%"
        delta = (
            f"{stats['delta_win_rate_rm2_vs_rm1'] * 100:+.2f}%"
            if stats.get("delta_win_rate_rm2_vs_rm1") is not None
            else "—"
        )
        lines.append(f"| {pair_label} | {wr1} | **{wr2}** | {tr2} | {lr2} | {delta} |")

    if "reward_base" in df.columns and "reward_rm2_base" in df.columns and "base_response" in df.columns:
        work = df.copy()
        work["_drop"] = pd.to_numeric(work["reward_rm2_base"], errors="coerce") - pd.to_numeric(
            work["reward_base"], errors="coerce"
        )
        work = work[np.isfinite(work["_drop"])].sort_values("_drop", ascending=True).head(top_k)
        if len(work) > 0:
            lines.extend(
                [
                    "",
                    f"## 3. Top {len(work)} mẫu `Base` bị `RM_v2` phạt nặng nhất so với `RM1`",
                    "",
                    "| ID | RM1 (`Base`) | RM_v2 (`Base`) | Δ | 4-gram Rep | Trích đoạn `Base` |",
                    "|---|---:|---:|---:|---:|---|",
                ]
            )
            for _, row in work.iterrows():
                rep = compute_4gram_repetition_rate(row.get("base_response"))
                lines.append(
                    f"| {row.get('id', '—')} | {float(row['reward_base']):+.3f} | "
                    f"{float(row['reward_rm2_base']):+.3f} | {float(row['_drop']):+.3f} | "
                    f"{rep:.1f}% | {_clean_md_snippet(row.get('base_response'))} |"
                )

    content = "\n".join(lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return content


def plot_cross_rm1_vs_rm2(summary: Dict[str, Any], output_path: Path) -> Optional[Path]:
    """Plot a 2-panel 300 DPI comparison of RM1 vs RM_v2 (returns None if matplotlib unavailable)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    models = summary.get("models", {})
    if not models:
        return None

    keys = [k for k, _, _ in MODEL_SPEC if k in models]
    labels = [models[k]["label"] for k in keys]
    rm1_vals = [models[k]["mean_reward_rm1"] if models[k]["mean_reward_rm1"] is not None else np.nan for k in keys]
    rm2_vals = [models[k]["mean_reward_rm2"] if models[k]["mean_reward_rm2"] is not None else np.nan for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)
    y_pos = np.arange(len(keys))
    bar_h = 0.36

    ax1.barh(y_pos - bar_h / 2, rm1_vals, height=bar_h, label="RM1 (Baseline)", color="#6b7280", alpha=0.85)
    ax1.barh(y_pos + bar_h / 2, rm2_vals, height=bar_h, label="RM_v2 (Debiased)", color="#0f5132", alpha=0.92)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Reward Score")
    ax1.set_title("Mean Reward: RM1 vs RM_v2")
    ax1.legend(frameon=False)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    vs_base_pairs = [
        (pair, stats)
        for pair, stats in summary.get("win_tie_lose_rm2", {}).items()
        if pair.endswith("vs Base")
    ]
    if vs_base_pairs:
        p_labels = [p for p, _ in vs_base_pairs]
        p_rm1 = [(s["win_rate_rm1"] * 100.0) if s.get("win_rate_rm1") is not None else np.nan for _, s in vs_base_pairs]
        p_rm2 = [s["win_rate"] * 100.0 for _, s in vs_base_pairs]
        x_pos = np.arange(len(p_labels))
        w = 0.35
        ax2.bar(x_pos - w / 2, p_rm1, width=w, label="RM1 Win-rate (%)", color="#6b7280", alpha=0.85)
        ax2.bar(x_pos + w / 2, p_rm2, width=w, label="RM_v2 Win-rate (%)", color="#0f5132", alpha=0.92)
        ax2.axhline(50.0, color="#b45309", linestyle="--", linewidth=1.1, label="50% Parity")
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(p_labels, rotation=18, ha="right", fontsize=8.5)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Win-rate vs Base (%)")
        ax2.set_title("Win-rate vs Base: RM1 vs RM_v2")
        ax2.legend(frameon=False)
        ax2.grid(axis="y", linestyle="--", alpha=0.3)
    else:
        ax2.axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_mock_benchmark_dataframe(n_samples: int = 12) -> pd.DataFrame:
    """Build deterministic mock benchmark_full_300 DataFrame for CPU smoke tests."""
    rows: List[Dict[str, Any]] = []
    for i in range(n_samples):
        base_resp = "### Explanation:\n\n### Explanation:\n\n### Explanation:\n\n### Explanation:\n\n" * 3
        sft_resp = f"Concise helpful answer number {i + 1} with factual details."
        ppo_pure_resp = f"Short answer {i + 1}."
        ppo_ptx_resp = f"Balanced detailed answer {i + 1} explaining the core concept clearly."
        lc_resp = f"Focused controlled-length answer {i + 1} staying inside the target band."
        rmv2_resp = f"Clear, non-repetitive, and informative answer {i + 1} addressing the prompt directly."
        ref_resp = f"Human reference answer {i + 1} from Dolly-15k."
        rows.append(
            {
                "id": str(i),
                "category": "open_qa",
                "query": f"### Instruction:\nExplain RLHF concept #{i + 1}.\n\n### Response:\n",
                "reference_response": ref_resp,
                "base_response": base_resp,
                "sft_response": sft_resp,
                "ppo_pure_response": ppo_pure_resp,
                "ppo_ptx_response": ppo_ptx_resp,
                "lc_ppo_ptx_response": lc_resp,
                "ppo_ptx_rm_v2_response": rmv2_resp,
                "reward_ref": -2.60 - 0.01 * i,
                "reward_base": -2.25 - 0.01 * i,
                "reward_sft": -2.80 - 0.01 * i,
                "reward_ppo_pure": -3.05 - 0.01 * i,
                "reward_ppo_ptx": -2.42 - 0.01 * i,
                "reward_lc_ppo_ptx": -2.72 - 0.01 * i,
                "reward_ppo_ptx_rm_v2": -2.32 - 0.01 * i,
                "len_ref": 45 + i,
                "len_base": 124,
                "len_sft": 52 + i,
                "len_ppo_pure": 22 + i,
                "len_ppo_ptx": 80 + i,
                "len_lc_ppo_ptx": 55 + i,
                "len_ppo_ptx_rm_v2": 82 + i,
            }
        )
    return pd.DataFrame(rows)


def _mock_score_rm2(responses: Sequence[Any]) -> List[float]:
    """Deterministic mock RM_v2 scorer that penalizes 4-gram repetition strongly."""
    scores: List[float] = []
    for idx, resp in enumerate(responses):
        text = _safe_text(resp)
        rep = compute_4gram_repetition_rate(text)
        length_bonus = min(len(text.split()), 40) * 0.02
        score = -2.8 + length_bonus - (rep / 20.0) - (0.005 * (idx % 5))
        scores.append(round(float(score), 4))
    return scores


def encode_for_rm_standalone(
    tokenizer: Any,
    prompt: str,
    response: str,
    max_len: int = MAX_RM_TOKENS,
    prompt_limit: int = RM_PROMPT_LIMIT,
) -> List[int]:
    """Exact RM encoding matching `02_train_rm.ipynb`: p[-320:] + y[:512-len(p)-1] + [eos_id]."""
    p_ids = tokenizer.encode(_safe_text(prompt), add_special_tokens=False)[-prompt_limit:]
    budget = max(0, max_len - len(p_ids) - 1)
    y_ids = tokenizer.encode(_safe_text(response).strip(), add_special_tokens=False)[:budget]
    return p_ids + y_ids + [int(tokenizer.eos_token_id)]


def score_dataframe_with_rm_v2(
    df: pd.DataFrame,
    resp_cols: Sequence[Tuple[str, str]],
    base_model: str,
    sft_adapter_dir: Path,
    rm_v2_dir: Path,
    batch_size: int = RM_BATCH_SIZE,
) -> pd.DataFrame:
    """Load frozen RM_v2 once and score every present response column in `df`."""
    import torch
    import torch.nn as nn
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    base_lm = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype).to(device)
    sft_lm = PeftModel.from_pretrained(base_lm, str(sft_adapter_dir), is_trainable=False).merge_and_unload()
    base_enc = sft_lm.gpt_neox
    del base_lm, sft_lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rm_enc = PeftModel.from_pretrained(base_enc, str(rm_v2_dir / "best_rm_adapter"), is_trainable=False)
    rm_head = nn.Linear(int(base_enc.config.hidden_size), 1, bias=False)
    rm_head.load_state_dict(load_file(str(rm_v2_dir / "reward_head.safetensors")))
    rm_enc = rm_enc.to(device).eval()
    rm_head = rm_head.float().to(device).eval()
    for prm in list(rm_enc.parameters()) + list(rm_head.parameters()):
        prm.requires_grad_(False)

    out_df = df.copy()
    queries = [_safe_text(q) for q in out_df["query"].tolist()]

    with torch.inference_mode():
        for model_key, resp_col in resp_cols:
            responses = [_safe_text(r) for r in out_df[resp_col].tolist()]
            all_ids = [encode_for_rm_standalone(tokenizer, q, r) for q, r in zip(queries, responses)]
            scores: List[float] = []
            for start in range(0, len(all_ids), batch_size):
                chunk = all_ids[start : start + batch_size]
                lengths = torch.tensor([len(x) for x in chunk], dtype=torch.long, device=device)
                tokens = nn.utils.rnn.pad_sequence(
                    [torch.tensor(x, dtype=torch.long) for x in chunk],
                    batch_first=True,
                    padding_value=pad_id,
                ).to(device)
                mask = torch.arange(tokens.shape[1], device=device)[None, :] < lengths[:, None]
                hidden = rm_enc(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
                last = hidden[torch.arange(len(chunk), device=device), lengths - 1]
                batch_scores = rm_head(last.float()).flatten().detach().cpu().tolist()
                scores.extend([float(v) for v in batch_scores])
                del lengths, tokens, mask, hidden, last
            out_df[f"reward_rm2_{model_key}"] = scores
            print(
                f"  [RM_v2 | {model_key}] Mean = {float(np.mean(scores)):+.4f} "
                f"(std={float(np.std(scores)):.4f})"
            )

    del rm_enc, rm_head, base_enc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-RM2 Evaluation on benchmark_full_300.csv")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mock", action="store_true", help="Chạy smoke test CPU không cần GPU/torch")
    mode_group.add_argument("--real", action="store_true", help="Chạy chấm điểm thật bằng RM_v2")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--sft-adapter-dir", type=str, default=None)
    parser.add_argument("--rm-v2-dir", type=str, default=None)
    parser.add_argument("--benchmark-csv", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="working/cross_rm2_outputs")
    parser.add_argument("--batch-size", type=int, default=RM_BATCH_SIZE)
    parser.add_argument("--eps", type=float, default=WIN_TIE_EPS)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        df = build_mock_benchmark_dataframe()
        resp_cols = discover_response_columns(df.columns)
        for model_key, resp_col in resp_cols:
            df[f"reward_rm2_{model_key}"] = _mock_score_rm2(df[resp_col].tolist())
    else:
        csv_path = detect_benchmark_csv(args.benchmark_csv)
        sft_dir = detect_sft_adapter_dir_standalone(args.sft_adapter_dir)
        rm_v2_dir = detect_rm_v2_dir(args.rm_v2_dir)
        df = pd.read_csv(csv_path)
        resp_cols = validate_benchmark_dataframe(df)
        df = score_dataframe_with_rm_v2(
            df=df,
            resp_cols=resp_cols,
            base_model=args.base_model,
            sft_adapter_dir=sft_dir,
            rm_v2_dir=rm_v2_dir,
            batch_size=args.batch_size,
        )

    model_keys = [k for k, _ in resp_cols]
    summary = compute_cross_rm_metrics(df, model_keys=model_keys, eps=args.eps)

    csv_out = out_dir / "benchmark_cross_rm2_300.csv"
    json_out = out_dir / "cross_rm2_summary.json"
    md_out = out_dir / "cross_rm2_report.md"
    fig_out = out_dir / "fig8_cross_rm1_vs_rm2.png"

    df.to_csv(csv_out, index=False, encoding="utf-8")
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    export_cross_rm_report_md(summary, df, md_out)
    plot_cross_rm1_vs_rm2(summary, fig_out)
    return summary


if __name__ == "__main__":
    main()
