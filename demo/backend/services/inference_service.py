#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Live Modal inference client and zero-crash offline fallback orchestrator."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import requests

from demo.backend.config import ALL_MODEL_ORDER, CORE_MODEL_ORDER, Settings
from demo.backend.schemas import CompareRequest, CompareResponse, ModelOutput, ReferenceOutput
from demo.backend.services.benchmark_store import (
    BenchmarkStore,
    classify_band,
    compute_rep_pct,
    safe_float,
    safe_int,
)


def query_live_modal_endpoint(
    endpoint_url: str,
    instruction: str,
    context: str = "",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    timeout_sec: float = 30.0,
    requests_module: Any = None,
) -> Dict[str, Any]:
    """Call Modal POST /generate endpoint and validate response structure."""
    http = requests_module if requests_module is not None else requests
    resp = http.post(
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


def _build_offline_response(
    matched: Dict[str, Any],
    source_label: str,
    fallback_reason: Optional[str],
    model_keys: Iterable[str],
) -> CompareResponse:
    outputs: Dict[str, ModelOutput] = {}
    for key in model_keys:
        is_avail = bool(matched.get("available", {}).get(key, False))
        resp_text = str(matched.get("responses", {}).get(key, "") or "")
        tok_len = int(matched.get("token_lengths", {}).get(key, 0) or 0) if is_avail else 0
        rm_score = matched.get("rm_scores", {}).get(key) if is_avail else None
        rm2_score = matched.get("rm2_scores", {}).get(key) if is_avail else None
        rep_pct = float(matched.get("repetition_4gram_pct", {}).get(key, 0.0) or 0.0) if is_avail else 0.0
        outputs[key] = ModelOutput(
            model_key=key,
            response=resp_text,
            rm_score=rm_score,
            rm2_score=rm2_score,
            token_length=tok_len,
            band_status=classify_band(tok_len),
            repetition_4gram_pct=rep_pct,
            available=is_avail,
        )

    ref_raw = matched.get("reference")
    ref_out = ReferenceOutput(**ref_raw) if isinstance(ref_raw, dict) and ref_raw.get("response") else None

    banner = f"Offline Fallback Mode (nguồn: {source_label})"
    if fallback_reason:
        banner = f"{banner} — {fallback_reason}."

    return CompareResponse(
        mode="offline_fallback",
        status_banner=banner,
        matched_prompt=str(matched.get("instruction") or matched.get("query") or ""),
        matched_context=str(matched.get("context") or ""),
        matched_sample_id=str(matched.get("id")) if matched.get("id") is not None else None,
        outputs=outputs,
        reference_output=ref_out,
        latency_sec=0.0,
        fallback_reason=fallback_reason,
    )


class InferenceService:
    """Coordinates Live Modal GPU inference with automatic Offline Fallback."""

    def __init__(self, settings: Settings, store: BenchmarkStore) -> None:
        self.settings = settings
        self.store = store

    def compare(
        self,
        request: CompareRequest,
        requests_module: Any = None,
    ) -> CompareResponse:
        model_keys = ALL_MODEL_ORDER if request.include_gamma_sweep else CORE_MODEL_ORDER
        clean_url = (self.settings.modal_endpoint_url or "").strip()
        fallback_reason: Optional[str] = None

        if clean_url and not request.force_offline:
            try:
                live = query_live_modal_endpoint(
                    endpoint_url=clean_url,
                    instruction=request.instruction,
                    context=request.context,
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature,
                    timeout_sec=self.settings.request_timeout_sec,
                    requests_module=requests_module,
                )
                live_responses = live.get("responses") or {}
                live_scores = live.get("rm_scores") or {}
                live_rm2_scores = live.get("rm2_scores") or {}
                live_lengths = live.get("token_lengths") or {}

                outputs: Dict[str, ModelOutput] = {}
                active_count = 0
                for key in model_keys:
                    raw_text = str(live_responses.get(key) or "").strip()
                    is_avail = key in live_responses and bool(raw_text)
                    if is_avail:
                        active_count += 1
                    tok_len = safe_int(live_lengths.get(key), fallback_text=raw_text) if is_avail else 0
                    outputs[key] = ModelOutput(
                        model_key=key,
                        response=raw_text,
                        rm_score=safe_float(live_scores.get(key)) if is_avail else None,
                        rm2_score=safe_float(live_rm2_scores.get(key)) if is_avail else None,
                        token_length=tok_len,
                        band_status=classify_band(tok_len),
                        repetition_4gram_pct=compute_rep_pct(raw_text) if is_avail else 0.0,
                        available=is_avail,
                    )

                latency = live.get("latency_sec")
                return CompareResponse(
                    mode="live",
                    status_banner=(
                        f"Live Mode (Modal Tesla T4) — hoàn tất {active_count} mô hình trong {latency if latency is not None else '?'}s."
                    ),
                    matched_prompt=request.instruction,
                    matched_context=request.context,
                    matched_sample_id=None,
                    outputs=outputs,
                    reference_output=None,
                    latency_sec=safe_float(latency) if latency is not None else None,
                    fallback_reason=None,
                )
            except Exception as exc:
                fallback_reason = f"{type(exc).__name__}: {exc}"
        elif request.force_offline:
            fallback_reason = "Đang bật chế độ Offline theo lựa chọn người dùng"
        else:
            fallback_reason = "MODAL_ENDPOINT_URL chưa được cấu hình"

        matched, source_label = self.store.select_best(request.instruction)
        return _build_offline_response(
            matched=matched,
            source_label=source_label,
            fallback_reason=fallback_reason,
            model_keys=model_keys,
        )

    def compare_sample_by_id(
        self,
        sample_id: str,
        include_gamma_sweep: bool = True,
    ) -> Optional[CompareResponse]:
        rec = self.store.get_by_id(sample_id)
        if rec is None:
            return None
        model_keys = ALL_MODEL_ORDER if include_gamma_sweep else CORE_MODEL_ORDER
        return _build_offline_response(
            matched=rec,
            source_label="results/benchmark_full_300.csv",
            fallback_reason=f"Đang xem mẫu Benchmark #{sample_id}",
            model_keys=model_keys,
        )
