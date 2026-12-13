#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pydantic v2 DTO schemas for the InstructGPT RLHF Demo REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


BandStatus = Literal["in_band", "short", "long"]
ModelGroup = Literal["featured", "baseline", "gamma_sweep"]
ExecutionMode = Literal["live", "offline_fallback"]


class ModelMetadata(BaseModel):
    key: str
    label: str
    short_badge: str
    subtitle: str
    group: ModelGroup
    is_hero: bool = False


class PresetPrompt(BaseModel):
    id: str
    chip: str
    label: str
    category: str
    instruction: str
    context: str = ""


class SoftBandConfig(BaseModel):
    min: int
    max: int


class AppConfigResponse(BaseModel):
    models: List[ModelMetadata]
    presets: List[PresetPrompt]
    soft_band: SoftBandConfig
    repetition_warn_pct: float
    modal_configured: bool


class CompareRequest(BaseModel):
    instruction: str
    context: str = ""
    max_new_tokens: int = Field(default=128, ge=16, le=256)
    temperature: float = Field(default=0.6, ge=0.0, le=1.0)
    force_offline: bool = False
    include_gamma_sweep: bool = False

    @field_validator("instruction")
    @classmethod
    def validate_non_blank_instruction(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("Field 'instruction' must not be empty or whitespace.")
        return cleaned


class ModelOutput(BaseModel):
    model_key: str
    response: str
    rm_score: Optional[float] = None
    rm2_score: Optional[float] = None
    token_length: int = 0
    band_status: BandStatus = "short"
    repetition_4gram_pct: float = 0.0
    available: bool = True


class ReferenceOutput(BaseModel):
    response: str
    rm_score: Optional[float] = None
    rm2_score: Optional[float] = None
    token_length: int = 0
    repetition_4gram_pct: float = 0.0


class CompareResponse(BaseModel):
    mode: ExecutionMode
    status_banner: str
    matched_prompt: str
    matched_context: str = ""
    matched_sample_id: Optional[str] = None
    outputs: Dict[str, ModelOutput]
    reference_output: Optional[ReferenceOutput] = None
    latency_sec: Optional[float] = None
    fallback_reason: Optional[str] = None


class BenchmarkSampleSummary(BaseModel):
    id: str
    category: str
    instruction: str
    context_preview: str = ""
    query_preview: str


class BenchmarkListResponse(BaseModel):
    total: int
    categories: List[str]
    items: List[BenchmarkSampleSummary]


class FigureItem(BaseModel):
    filename: str
    title: str
    caption: str
    url: str


class GammaSweepPoint(BaseModel):
    gamma: float
    model_key: str
    label: str
    mean_reward: Optional[float] = None
    std_reward: Optional[float] = None
    wikitext_ppl: Optional[float] = None
    delta_ppl_vs_base: Optional[float] = None
    tax_recovery_pct_vs_ppo_pure: Optional[float] = None
    win_rate_vs_sft_pct: Optional[float] = None
    win_rate_vs_base_pct: Optional[float] = None
    mean_token_length: Optional[float] = None


class OptionalEvalStatus(BaseModel):
    available: bool
    source_file: str
    note: str
    data: Optional[Dict[str, Any]] = None


class RewardDistributionSummary(BaseModel):
    count: int
    min: float
    q1: float
    median: float
    q3: float
    max: float
    mean: float
    std: float
    kde_y: List[float] = Field(default_factory=list)
    kde_density: List[float] = Field(default_factory=list)


class MetricsOverviewResponse(BaseModel):
    num_samples: int = 0
    mean_reward: Dict[str, Optional[float]] = Field(default_factory=dict)
    std_reward: Dict[str, Optional[float]] = Field(default_factory=dict)
    wikitext_perplexity: Dict[str, Optional[float]] = Field(default_factory=dict)
    mean_token_length: Dict[str, Optional[float]] = Field(default_factory=dict)
    repetition_4gram_pct: Dict[str, Optional[float]] = Field(default_factory=dict)
    reward_distributions: Dict[str, RewardDistributionSummary] = Field(default_factory=dict)
    alignment_tax_analysis: Dict[str, Any] = Field(default_factory=dict)
    win_tie_lose: Dict[str, Any] = Field(default_factory=dict)
    gamma_sweep_points: List[GammaSweepPoint] = Field(default_factory=list)
    lc_ppo_ptx_point: Optional[GammaSweepPoint] = None
    ppo_ptx_rm_v2_point: Optional[GammaSweepPoint] = None
    figures: List[FigureItem] = Field(default_factory=list)
    truthfulqa: OptionalEvalStatus
    llm_judge: OptionalEvalStatus
    human_eval: OptionalEvalStatus
    cross_rm2: Optional[OptionalEvalStatus] = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    mode: ExecutionMode
    modal_configured: bool
    benchmark_samples_loaded: int
    metrics_loaded: bool
