#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI v1 REST routes for InstructGPT RLHF Demo."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from demo.backend.config import (
    LC_BAND_MAX,
    LC_BAND_MIN,
    MODEL_METADATA,
    PRESET_PROMPTS,
    REPETITION_WARN_PCT,
    Settings,
)
from demo.backend.schemas import (
    AppConfigResponse,
    BenchmarkListResponse,
    BenchmarkSampleSummary,
    CompareRequest,
    CompareResponse,
    HealthResponse,
    MetricsOverviewResponse,
    ModelMetadata,
    PresetPrompt,
    SoftBandConfig,
)
from demo.backend.services.benchmark_store import BenchmarkStore
from demo.backend.services.inference_service import InferenceService
from demo.backend.services.metrics_service import MetricsService


def _preview(text: str, max_chars: int = 160) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 1].rstrip()}…"


def create_api_router(
    settings: Settings,
    store: BenchmarkStore,
    inference_service: InferenceService,
    metrics_service: MetricsService,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["demo"])

    @router.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        modal_configured = bool((settings.modal_endpoint_url or "").strip())
        return HealthResponse(
            status="ok",
            mode="live" if modal_configured else "offline_fallback",
            modal_configured=modal_configured,
            benchmark_samples_loaded=len(store.load()),
            metrics_loaded=bool(metrics_service.load_raw_metrics()),
        )

    @router.get("/config", response_model=AppConfigResponse)
    def get_config() -> AppConfigResponse:
        return AppConfigResponse(
            models=[ModelMetadata(**m) for m in MODEL_METADATA],
            presets=[PresetPrompt(**p) for p in PRESET_PROMPTS],
            soft_band=SoftBandConfig(min=LC_BAND_MIN, max=LC_BAND_MAX),
            repetition_warn_pct=REPETITION_WARN_PCT,
            modal_configured=bool((settings.modal_endpoint_url or "").strip()),
        )

    @router.post("/compare", response_model=CompareResponse)
    def post_compare(payload: CompareRequest) -> CompareResponse:
        return inference_service.compare(payload)

    @router.get("/samples", response_model=BenchmarkListResponse)
    def get_samples(
        category: Optional[str] = Query(default=None),
        search: Optional[str] = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> BenchmarkListResponse:
        total, categories, rows = store.list_samples(
            category=category,
            search=search,
            limit=limit,
            offset=offset,
        )
        items = [
            BenchmarkSampleSummary(
                id=str(r["id"]),
                category=str(r["category"]),
                instruction=str(r["instruction"]),
                context_preview=_preview(str(r.get("context") or ""), 120),
                query_preview=_preview(str(r["instruction"]), 160),
            )
            for r in rows
        ]
        return BenchmarkListResponse(total=total, categories=categories, items=items)

    @router.get("/samples/{sample_id}", response_model=CompareResponse)
    def get_sample_detail(
        sample_id: str,
        include_gamma_sweep: bool = Query(default=True),
    ) -> CompareResponse:
        res = inference_service.compare_sample_by_id(
            sample_id=sample_id,
            include_gamma_sweep=include_gamma_sweep,
        )
        if res is None:
            raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")
        return res

    @router.get("/metrics", response_model=MetricsOverviewResponse)
    def get_metrics() -> MetricsOverviewResponse:
        return metrics_service.get_overview(figures_url_prefix="/api/v1/figures")

    @router.get("/figures/{filename:path}")
    def get_figure(filename: str) -> FileResponse:
        # Strict single-segment PNG check to prevent path traversal
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or Path(filename).name != filename
            or Path(filename).suffix.lower() != ".png"
        ):
            raise HTTPException(status_code=404, detail="Figure not found.")

        fig_root = settings.figures_dir.resolve()
        candidate = (fig_root / filename).resolve()
        if candidate.parent != fig_root or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Figure not found.")
        return FileResponse(path=str(candidate), media_type="image/png")

    return router
