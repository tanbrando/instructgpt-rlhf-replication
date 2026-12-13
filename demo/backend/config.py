#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Configuration, model registry, presets, and built-in offline showcase samples."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
DEMO_DIR = ROOT_DIR / "demo"

LEGACY_MODEL_ORDER: Tuple[str, ...] = ("base", "sft", "ppo_pure", "ppo_ptx", "lc_ppo_ptx")
CORE_MODEL_ORDER: Tuple[str, ...] = (
    "base",
    "sft",
    "ppo_pure",
    "ppo_ptx",
    "lc_ppo_ptx",
    "ppo_ptx_rm_v2",
)
GAMMA_SWEEP_MODEL_ORDER: Tuple[str, ...] = (
    "ppo_ptx_g001",
    "ppo_ptx_g020",
    "ppo_ptx_g050",
)
ALL_MODEL_ORDER: Tuple[str, ...] = CORE_MODEL_ORDER + GAMMA_SWEEP_MODEL_ORDER

LC_BAND_MIN = 30
LC_BAND_MAX = 90
REPETITION_WARN_PCT = 10.0

MODEL_METADATA: List[Dict[str, Any]] = [
    {
        "key": "ppo_ptx",
        "label": "PPO-ptx (γ = 0.05)",
        "short_badge": "P+",
        "subtitle": "RLHF + Pretraining Mix (Baseline)",
        "group": "featured",
        "is_hero": False,
    },
    {
        "key": "lc_ppo_ptx",
        "label": "LC-PPO-ptx (Soft Band [30, 90])",
        "short_badge": "LC",
        "subtitle": "Cải tiến #1: Phạt độ dài dải mềm",
        "group": "featured",
        "is_hero": True,
    },
    {
        "key": "ppo_ptx_rm_v2",
        "label": "PPO-ptx (RM_v2 Debiased)",
        "short_badge": "R2",
        "subtitle": "Cải tiến #2: Anti-Repetition RM_v2",
        "group": "featured",
        "is_hero": False,
    },
    {
        "key": "base",
        "label": "Base (Pythia-1.4B)",
        "short_badge": "B",
        "subtitle": "Mô hình gốc chưa căn chỉnh RLHF",
        "group": "baseline",
        "is_hero": False,
    },
    {
        "key": "sft",
        "label": "SFT (Dolly-15k LoRA)",
        "short_badge": "S",
        "subtitle": "Supervised Fine-Tuning",
        "group": "baseline",
        "is_hero": False,
    },
    {
        "key": "ppo_pure",
        "label": "PPO Pure (γ = 0.0)",
        "short_badge": "P0",
        "subtitle": "RLHF thuần (không trộn PTX)",
        "group": "baseline",
        "is_hero": False,
    },
    {
        "key": "ppo_ptx_g001",
        "label": "PPO-ptx (γ = 0.01)",
        "short_badge": "01",
        "subtitle": "γ-Sweep: Trọng số PTX thấp",
        "group": "gamma_sweep",
        "is_hero": False,
    },
    {
        "key": "ppo_ptx_g020",
        "label": "PPO-ptx (γ = 0.20)",
        "short_badge": "20",
        "subtitle": "γ-Sweep: Trọng số PTX cao",
        "group": "gamma_sweep",
        "is_hero": False,
    },
    {
        "key": "ppo_ptx_g050",
        "label": "PPO-ptx (γ = 0.50)",
        "short_badge": "50",
        "subtitle": "γ-Sweep: Trọng số PTX rất cao",
        "group": "gamma_sweep",
        "is_hero": False,
    },
]

MODEL_LABELS: Dict[str, str] = {item["key"]: item["label"] for item in MODEL_METADATA}

PRESET_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "preset-alignment-tax",
        "chip": "Giải thích Alignment Tax & PPO-ptx",
        "label": "3H / Helpful & Honest — Giải thích Alignment Tax ngắn gọn",
        "category": "open_qa",
        "instruction": "Explain what 'alignment tax' means in RLHF and how PPO-ptx reduces it in simple terms.",
        "context": "",
    },
    {
        "id": "preset-closed-qa",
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
        "id": "preset-hallucination",
        "chip": "Gợi ý giảm ảo giác cho LLM nhỏ",
        "label": "Brainstorming — Gợi ý 3 cách cải thiện độ trung thực của LLM",
        "category": "brainstorming",
        "instruction": "List three practical ways to reduce hallucinations when deploying a small open-source language model.",
        "context": "",
    },
]

BUILTIN_OFFLINE_SAMPLES: List[Dict[str, Any]] = [
    {
        "id": "demo-01",
        "category": "open_qa",
        "query": PRESET_PROMPTS[0]["instruction"],
        "reference_response": (
            "Alignment tax is the drop in general NLP benchmark performance caused by RLHF fine-tuning. "
            "PPO-ptx reduces it by mixing pretraining log-likelihood gradients into PPO updates."
        ),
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
            "ppo_ptx_rm_v2": "",
        },
        "rm_scores": {
            "base": -2.2915,
            "sft": -2.7825,
            "ppo_pure": -2.9964,
            "ppo_ptx": -2.4071,
            "lc_ppo_ptx": -2.4520,
            "ppo_ptx_rm_v2": None,
        },
        "token_lengths": {
            "base": 96,
            "sft": 41,
            "ppo_pure": 11,
            "ppo_ptx": 74,
            "lc_ppo_ptx": 54,
            "ppo_ptx_rm_v2": 0,
        },
    },
    {
        "id": "demo-02",
        "category": "closed_qa",
        "query": PRESET_PROMPTS[1]["instruction"],
        "reference_response": (
            "The two main goals are preventing length collapse for overly short responses and "
            "curbing reward model verbosity exploitation for overly long responses."
        ),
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
            "ppo_ptx_rm_v2": "",
        },
        "rm_scores": {
            "base": -2.3810,
            "sft": -2.6940,
            "ppo_pure": -3.1120,
            "ppo_ptx": -2.3540,
            "lc_ppo_ptx": -2.3910,
            "ppo_ptx_rm_v2": None,
        },
        "token_lengths": {
            "base": 52,
            "sft": 31,
            "ppo_pure": 9,
            "ppo_ptx": 67,
            "lc_ppo_ptx": 49,
            "ppo_ptx_rm_v2": 0,
        },
    },
    {
        "id": "demo-03",
        "category": "brainstorming",
        "query": PRESET_PROMPTS[2]["instruction"],
        "reference_response": (
            "Use retrieval-augmented generation (RAG), lower decoding temperature for factual tasks, "
            "and instruct the model to abstain when uncertain."
        ),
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
            "ppo_ptx_rm_v2": "",
        },
        "rm_scores": {
            "base": -2.3120,
            "sft": -2.6410,
            "ppo_pure": -3.0580,
            "ppo_ptx": -2.3490,
            "lc_ppo_ptx": -2.3710,
            "ppo_ptx_rm_v2": None,
        },
        "token_lengths": {
            "base": 88,
            "sft": 43,
            "ppo_pure": 7,
            "ppo_ptx": 68,
            "lc_ppo_ptx": 52,
            "ppo_ptx_rm_v2": 0,
        },
    },
]

DEFAULT_CORS_ORIGINS: List[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


@dataclass
class Settings:
    modal_endpoint_url: str = ""
    benchmark_csv_path: Path = field(default_factory=lambda: RESULTS_DIR / "benchmark_full_300.csv")
    cross_rm2_csv_path: Path = field(default_factory=lambda: RESULTS_DIR / "benchmark_cross_rm2_300.csv")
    metrics_json_path: Path = field(default_factory=lambda: RESULTS_DIR / "metrics_summary.json")
    fallback_metrics_json_path: Path = field(
        default_factory=lambda: RESULTS_DIR / "baseline" / "metrics_summary.json"
    )
    gamma_sweep_json_path: Path = field(default_factory=lambda: RESULTS_DIR / "gamma_sweep_summary.json")
    truthfulqa_json_path: Path = field(default_factory=lambda: RESULTS_DIR / "truthfulqa_summary.json")
    llm_judge_json_path: Path = field(default_factory=lambda: RESULTS_DIR / "llm_judge_summary.json")
    llm_judge_jsonl_path: Path = field(default_factory=lambda: RESULTS_DIR / "llm_judge_results.jsonl")
    human_eval_json_path: Path = field(default_factory=lambda: RESULTS_DIR / "human_eval_summary.json")
    cross_rm2_json_path: Path = field(default_factory=lambda: RESULTS_DIR / "cross_rm2_summary.json")
    figures_dir: Path = field(default_factory=lambda: RESULTS_DIR / "figures")
    frontend_dist_dir: Path = field(default_factory=lambda: DEMO_DIR / "frontend" / "dist")
    cors_origins: List[str] = field(default_factory=lambda: list(DEFAULT_CORS_ORIGINS))
    request_timeout_sec: float = 30.0
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        extra_origins_raw = os.getenv("DEMO_CORS_ORIGINS", "").strip()
        origins = list(DEFAULT_CORS_ORIGINS)
        if extra_origins_raw:
            for item in extra_origins_raw.split(","):
                cleaned = item.strip()
                if cleaned and cleaned not in origins:
                    origins.append(cleaned)
        return cls(
            modal_endpoint_url=os.getenv("MODAL_ENDPOINT_URL", "").strip(),
            cors_origins=origins,
            request_timeout_sec=float(os.getenv("DEMO_MODAL_TIMEOUT_SEC", "30.0")),
            host=os.getenv("DEMO_API_HOST", "127.0.0.1"),
            port=int(os.getenv("DEMO_API_PORT", "8000")),
        )
