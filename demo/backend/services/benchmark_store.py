#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline benchmark CSV store, InstructGPT prompt unwrapper, and matching helpers."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from demo.backend.config import (
    ALL_MODEL_ORDER,
    BUILTIN_OFFLINE_SAMPLES,
    LC_BAND_MAX,
    LC_BAND_MIN,
    ROOT_DIR,
)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.rm_debiasing import compute_repetition_rate


_PROMPT_EXTRACT_RE = re.compile(
    r"###\s*Instruction:\s*(.*?)\s*###\s*Input:\s*(.*?)\s*###\s*Response:\s*$",
    re.DOTALL | re.IGNORECASE,
)


def unwrap_instructgpt_prompt(raw_query: str) -> Tuple[str, str]:
    """Strip InstructGPT prompt wrapper and return (instruction, context)."""
    text = str(raw_query or "").strip()
    if not text:
        return "", ""
    match = _PROMPT_EXTRACT_RE.search(text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return text, ""


def classify_band(token_length: int) -> Literal["in_band", "short", "long"]:
    """Classify response token length relative to Soft Band [30, 90]."""
    if token_length < LC_BAND_MIN:
        return "short"
    if token_length > LC_BAND_MAX:
        return "long"
    return "in_band"


def _tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]+", str(text or "").lower()))


def safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if f != f else round(f, 4)
    except (TypeError, ValueError):
        return None


def safe_int(val: Any, fallback_text: str = "") -> int:
    if val is not None and val != "":
        try:
            f = float(val)
            if f == f:
                return int(round(f))
        except (TypeError, ValueError):
            pass
    return len(str(fallback_text or "").split())


def compute_rep_pct(text: Any) -> float:
    return round(compute_repetition_rate(text, n=4) * 100.0, 2)


def _normalize_builtin_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    instruction, context = unwrap_instructgpt_prompt(sample.get("query", ""))
    responses: Dict[str, str] = {}
    rm_scores: Dict[str, Optional[float]] = {}
    token_lengths: Dict[str, int] = {}
    repetition_4gram_pct: Dict[str, float] = {}
    available: Dict[str, bool] = {}

    raw_resps = sample.get("responses", {})
    raw_scores = sample.get("rm_scores", {})
    raw_lens = sample.get("token_lengths", {})

    for key in ALL_MODEL_ORDER:
        resp = str(raw_resps.get(key) or "").strip()
        has_val = bool(resp)
        available[key] = has_val
        responses[key] = resp
        rm_scores[key] = safe_float(raw_scores.get(key)) if has_val else None
        token_lengths[key] = safe_int(raw_lens.get(key), fallback_text=resp) if has_val else 0
        repetition_4gram_pct[key] = compute_rep_pct(resp) if has_val else 0.0

    ref_text = str(sample.get("reference_response") or "").strip()
    ref_obj = (
        {
            "response": ref_text,
            "rm_score": safe_float(sample.get("reward_ref")),
            "token_length": safe_int(sample.get("len_ref"), fallback_text=ref_text),
            "repetition_4gram_pct": compute_rep_pct(ref_text),
        }
        if ref_text
        else None
    )

    return {
        "id": str(sample.get("id") or "demo-00"),
        "category": str(sample.get("category") or "general"),
        "query": str(sample.get("query") or ""),
        "instruction": instruction,
        "context": context,
        "responses": responses,
        "rm_scores": rm_scores,
        "token_lengths": token_lengths,
        "repetition_4gram_pct": repetition_4gram_pct,
        "available": available,
        "reference": ref_obj,
    }


class BenchmarkStore:
    """Loads, caches, searches, and selects offline benchmark records."""

    def __init__(
        self,
        csv_path: Optional[Path] = None,
        records: Optional[List[Dict[str, Any]]] = None,
        cross_rm2_csv_path: Optional[Path] = None,
    ) -> None:
        self.csv_path = Path(csv_path) if csv_path is not None else None
        if cross_rm2_csv_path is not None:
            self.cross_rm2_csv_path: Optional[Path] = Path(cross_rm2_csv_path)
        elif self.csv_path is not None:
            self.cross_rm2_csv_path = self.csv_path.parent / "benchmark_cross_rm2_300.csv"
        else:
            self.cross_rm2_csv_path = None
        self._in_memory_records: Optional[List[Dict[str, Any]]] = (
            list(records) if records is not None else None
        )
        self._cached_mtime: Optional[Tuple[float, Optional[float]]] = None
        self._cached_records: Optional[List[Dict[str, Any]]] = None
        self._builtin_records: List[Dict[str, Any]] = [
            _normalize_builtin_sample(s) for s in BUILTIN_OFFLINE_SAMPLES
        ]

    def load(self) -> List[Dict[str, Any]]:
        if self._in_memory_records is not None:
            return self._in_memory_records
        if self.csv_path is None or not self.csv_path.exists():
            return []
        try:
            csv_mtime = self.csv_path.stat().st_mtime
        except OSError:
            return []
        cross_mtime: Optional[float] = None
        if self.cross_rm2_csv_path is not None and self.cross_rm2_csv_path.exists():
            try:
                cross_mtime = self.cross_rm2_csv_path.stat().st_mtime
            except OSError:
                cross_mtime = None
        cache_key = (csv_mtime, cross_mtime)
        if self._cached_records is not None and self._cached_mtime == cache_key:
            return self._cached_records

        rm2_by_id: Dict[str, Dict[str, Optional[float]]] = {}
        if self.cross_rm2_csv_path is not None and self.cross_rm2_csv_path.exists():
            try:
                with self.cross_rm2_csv_path.open("r", encoding="utf-8-sig", newline="") as cf:
                    creader = csv.DictReader(cf)
                    for crow in creader:
                        cid = str(crow.get("id") or "").strip()
                        if not cid:
                            continue
                        scores_map: Dict[str, Optional[float]] = {
                            "ref": safe_float(crow.get("reward_rm2_ref"))
                        }
                        for key in ALL_MODEL_ORDER:
                            scores_map[key] = safe_float(crow.get(f"reward_rm2_{key}"))
                        rm2_by_id[cid] = scores_map
            except Exception:
                rm2_by_id = {}

        records: List[Dict[str, Any]] = []
        try:
            with self.csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = set(reader.fieldnames or [])
                for idx, row in enumerate(reader):
                    raw_query = str(row.get("query") or row.get("prompt") or "").strip()
                    if not raw_query:
                        continue
                    instruction, context = unwrap_instructgpt_prompt(raw_query)
                    row_id = str(row.get("id") or f"row-{idx}")
                    cross_row = rm2_by_id.get(row_id, {})

                    responses: Dict[str, str] = {}
                    rm_scores: Dict[str, Optional[float]] = {}
                    rm2_scores: Dict[str, Optional[float]] = {}
                    token_lengths: Dict[str, int] = {}
                    repetition_4gram_pct: Dict[str, float] = {}
                    available: Dict[str, bool] = {}

                    for key in ALL_MODEL_ORDER:
                        col_resp = f"{key}_response"
                        col_present = col_resp in fieldnames
                        resp = str(row.get(col_resp) or "").strip() if col_present else ""
                        is_avail = col_present and bool(resp)
                        available[key] = is_avail
                        responses[key] = resp
                        rm_scores[key] = safe_float(row.get(f"reward_{key}")) if col_present else None
                        rm2_val = safe_float(row.get(f"reward_rm2_{key}")) if f"reward_rm2_{key}" in fieldnames else cross_row.get(key)
                        rm2_scores[key] = rm2_val if is_avail else None
                        token_lengths[key] = (
                            safe_int(row.get(f"len_{key}"), fallback_text=resp) if is_avail else 0
                        )
                        repetition_4gram_pct[key] = compute_rep_pct(resp) if is_avail else 0.0

                    ref_text = str(row.get("reference_response") or "").strip()
                    ref_rm2 = (
                        safe_float(row.get("reward_rm2_ref"))
                        if "reward_rm2_ref" in fieldnames
                        else cross_row.get("ref")
                    )
                    ref_obj = (
                        {
                            "response": ref_text,
                            "rm_score": safe_float(row.get("reward_ref")),
                            "rm2_score": ref_rm2,
                            "token_length": safe_int(row.get("len_ref"), fallback_text=ref_text),
                            "repetition_4gram_pct": compute_rep_pct(ref_text),
                        }
                        if ref_text
                        else None
                    )

                    records.append(
                        {
                            "id": row_id,
                            "category": str(row.get("category") or "general"),
                            "query": raw_query,
                            "instruction": instruction,
                            "context": context,
                            "responses": responses,
                            "rm_scores": rm_scores,
                            "rm2_scores": rm2_scores,
                            "token_lengths": token_lengths,
                            "repetition_4gram_pct": repetition_4gram_pct,
                            "available": available,
                            "reference": ref_obj,
                        }
                    )
        except Exception:
            return []

        self._cached_mtime = cache_key
        self._cached_records = records
        return records

    def _pool(self) -> Tuple[List[Dict[str, Any]], str]:
        records = self.load()
        if records:
            return records, "results/benchmark_full_300.csv"
        return self._builtin_records, "mẫu dự phòng tích hợp"

    def select_best(self, instruction: str) -> Tuple[Dict[str, Any], str]:
        pool, source_label = self._pool()
        q_norm = str(instruction or "").strip().lower()
        if not q_norm:
            return pool[0], source_label

        for rec in pool:
            rec_inst = str(rec.get("instruction") or rec.get("query") or "").strip().lower()
            rec_q = str(rec.get("query") or "").strip().lower()
            if q_norm == rec_inst or q_norm in rec_inst or rec_inst in q_norm or q_norm in rec_q:
                return rec, source_label

        q_words = _tokenize_words(q_norm)
        best_rec = pool[0]
        best_score = -1.0
        if q_words:
            for rec in pool:
                r_words = _tokenize_words(rec.get("instruction") or rec.get("query", ""))
                if not r_words:
                    continue
                overlap = len(q_words & r_words) / float(len(q_words | r_words))
                if overlap > best_score:
                    best_score = overlap
                    best_rec = rec
        return best_rec, source_label

    def list_samples(
        self,
        category: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Tuple[int, List[str], List[Dict[str, Any]]]:
        pool, _ = self._pool()
        categories = sorted({str(rec.get("category") or "general") for rec in pool})

        cat_norm = (category or "").strip().lower()
        search_norm = (search or "").strip().lower()

        filtered: List[Dict[str, Any]] = []
        for rec in pool:
            if cat_norm and cat_norm != "all" and str(rec.get("category") or "").lower() != cat_norm:
                continue
            if search_norm:
                haystack = f"{rec.get('id', '')} {rec.get('instruction', '')} {rec.get('context', '')}".lower()
                if search_norm not in haystack:
                    continue
            filtered.append(rec)

        safe_offset = max(0, int(offset))
        safe_limit = max(1, min(int(limit), 100))
        return len(filtered), categories, filtered[safe_offset : safe_offset + safe_limit]

    def get_by_id(self, sample_id: str) -> Optional[Dict[str, Any]]:
        target = str(sample_id or "").strip()
        if not target:
            return None
        pool, _ = self._pool()
        for rec in pool:
            if str(rec.get("id")) == target:
                return rec
        return None
