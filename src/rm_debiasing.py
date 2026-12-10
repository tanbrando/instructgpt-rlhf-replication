#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Anti-Repetition Debiased Reward Model (RM_v2) utilities & n-gram repetition diagnostics.

Pure Python module (zero GPU/pandas dependency) designed for:
  1. Synthesizing realistic repetition negatives (`sentence_loop` & `marker_loop`) matching
     the degeneration modes observed in Base (`### Explanation:`) and PPO-ptx (`sentence loop`).
  2. Train-only OASST1 group augmentation (`augment_rm_group_with_negatives`) without mutating
     caller data or leaking into validation/test splits.
  3. Neutral n-gram repetition rate diagnostics (`compute_repetition_rate`,
     `summarize_repetition_by_column`) for fair RM_v1 vs. LC-PPO-ptx vs. RM_v2 evaluation.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_DEFAULT_FALLBACK_SENTENCE = "This is the answer to the user request."
_MARKER_UNIT = "### Explanation:\n\n### Example:\n\n"


def synthesize_repetition_negative(
    text: str,
    mode: str = "sentence_loop",
    repeats: int = 4,
) -> str:
    """Create a realistic repetition degeneration negative from a clean response."""
    reps = max(2, int(repeats))
    if mode == "marker_loop":
        return (_MARKER_UNIT * reps).strip()

    cleaned = (text or "").strip()
    if not cleaned:
        unit = _DEFAULT_FALLBACK_SENTENCE
    else:
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
        unit = " ".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else cleaned)
        # Ensure very short single-word answers still produce enough tokens for repetition
        if len(unit.split()) < 4:
            unit = f"{unit} {unit}"
    return " ".join([unit] * reps)


def augment_rm_group_with_negatives(
    responses: Sequence[str],
    ranks: Sequence[int],
    max_k: int = 6,
    neg_prob: float = 0.25,
    rng: Optional[random.Random] = None,
    repeat_choices: Sequence[int] = (2, 3, 4),
) -> Tuple[List[str], List[int]]:
    """Optionally inject one synthetic repetition negative into a TRAIN RM ranking group.

    - Never mutates input sequences.
    - Enforces `len(out_responses) <= max_k` while preserving the best-ranked original response.
    - Assigns strictly worst rank `max(ranks) + 1` to the synthetic negative.
    - Samples repetition count randomly from `repeat_choices` (default: 2, 3, or 4).
    """
    out_r = list(responses)
    out_k = [int(r) for r in ranks]
    if not out_r or len(out_r) != len(out_k) or max_k < 2 or neg_prob <= 0.0:
        return out_r, out_k

    gen = rng if rng is not None else random.Random()
    if gen.random() >= neg_prob:
        return out_r, out_k

    best_idx = min(range(len(out_k)), key=lambda i: out_k[i])
    worst_rank = max(out_k) + 1
    mode = "sentence_loop" if gen.random() < 0.70 else "marker_loop"
    valid_repeats = [max(2, int(r)) for r in repeat_choices] or [2, 3, 4]
    repeats = gen.choice(valid_repeats)
    neg_text = synthesize_repetition_negative(out_r[best_idx], mode=mode, repeats=repeats)

    if len(out_r) < max_k:
        out_r.append(neg_text)
        out_k.append(worst_rank)
    else:
        # Replace the worst-ranked original candidate (never the best-ranked one)
        worst_idx = max(
            (i for i in range(len(out_k)) if i != best_idx),
            key=lambda i: out_k[i],
        )
        out_r[worst_idx] = neg_text
        out_k[worst_idx] = worst_rank

    return out_r, out_k


def compute_repetition_rate(text: Any, n: int = 4) -> float:
    """Return fraction of repeated n-grams in [0.0, 1.0]. Returns 0.0 for short/empty text."""
    if text is None or n <= 0:
        return 0.0
    tokens = str(text).lower().split()
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return float(1.0 - (len(set(ngrams)) / len(ngrams)))


def summarize_repetition_by_column(
    rows: Any,
    response_columns: Sequence[str],
    n: int = 4,
) -> Dict[str, float]:
    """Compute mean n-gram repetition percentage (0-100) for each present response column.

    Supports both pandas DataFrame (column indexing) and lists of dicts (csv.DictReader rows).
    """
    summary: Dict[str, float] = {}
    if hasattr(rows, "columns"):
        for col in response_columns:
            if col in rows.columns:
                vals = [compute_repetition_rate(v, n=n) for v in rows[col].tolist()]
                summary[col] = round(100.0 * (sum(vals) / len(vals)), 2) if vals else 0.0
        return summary

    row_list: List[Mapping[str, Any]] = list(rows)
    if not row_list:
        return summary
    available = set(row_list[0].keys())
    for col in response_columns:
        if col in available:
            vals = [compute_repetition_rate(r.get(col, ""), n=n) for r in row_list]
            summary[col] = round(100.0 * (sum(vals) / len(vals)), 2) if vals else 0.0
    return summary
