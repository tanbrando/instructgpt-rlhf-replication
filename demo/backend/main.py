#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI application factory and Uvicorn entrypoint for InstructGPT RLHF Demo."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from demo.backend.api.routes import create_api_router
from demo.backend.config import Settings
from demo.backend.services.benchmark_store import BenchmarkStore
from demo.backend.services.inference_service import InferenceService
from demo.backend.services.metrics_service import MetricsService


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings if settings is not None else Settings.from_env()
    store = BenchmarkStore(
        csv_path=cfg.benchmark_csv_path,
        cross_rm2_csv_path=cfg.cross_rm2_csv_path,
    )
    inference_service = InferenceService(settings=cfg, store=store)
    metrics_service = MetricsService(settings=cfg, store=store)

    app = FastAPI(
        title="InstructGPT RLHF Studio API",
        version="1.0.0",
        description="REST API tách biệt BE/FE cho demo so sánh 6–9 mô hình RLHF và tổng hợp chỉ số.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(
        create_api_router(
            settings=cfg,
            store=store,
            inference_service=inference_service,
            metrics_service=metrics_service,
        )
    )

    dist_dir = Path(cfg.frontend_dist_dir)
    dist_root = dist_dir.resolve()
    index_html = dist_root / "index.html"
    if index_html.is_file():
        assets_dir = dist_root / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/") or "\x00" in full_path:
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            if full_path:
                static_candidate = (dist_root / full_path).resolve()
                if static_candidate.is_relative_to(dist_root) and static_candidate.is_file():
                    return FileResponse(str(static_candidate))
            return FileResponse(str(index_html))

    return app


app = create_app()


def main() -> None:
    import uvicorn

    cfg = Settings.from_env()
    uvicorn.run("demo.backend.main:app", host=cfg.host, port=cfg.port, reload=False)


if __name__ == "__main__":
    main()
