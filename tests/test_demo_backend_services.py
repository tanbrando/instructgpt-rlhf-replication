#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for demo/backend/services (BenchmarkStore, InferenceService, MetricsService)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from demo.backend.config import ALL_MODEL_ORDER, CORE_MODEL_ORDER
from demo.backend.services.benchmark_store import (
    BenchmarkStore,
    classify_band,
    unwrap_instructgpt_prompt,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


class TestBenchmarkStore(unittest.TestCase):
    def test_unwrap_instructgpt_prompt_extracts_instruction_and_context(self) -> None:
        wrapped = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n"
            "### Instruction:\nWhat is RLHF?\n"
            "### Input:\nContext paragraph.\n"
            "### Response:\n"
        )
        instruction, context = unwrap_instructgpt_prompt(wrapped)
        self.assertEqual(instruction, "What is RLHF?")
        self.assertEqual(context, "Context paragraph.")

        plain_inst, plain_ctx = unwrap_instructgpt_prompt("Explain alignment tax")
        self.assertEqual(plain_inst, "Explain alignment tax")
        self.assertEqual(plain_ctx, "")

    def test_benchmark_store_handles_missing_csv_and_4_model_schema(self) -> None:
        # 1. Missing CSV -> built-in showcase fallback
        missing_store = BenchmarkStore(csv_path=Path(tempfile.gettempdir()) / "nonexistent_300_demo.csv")
        rec, source_label = missing_store.select_best("Explain alignment tax")
        self.assertEqual(source_label, "mẫu dự phòng tích hợp")
        for key in ("base", "sft", "ppo_pure", "ppo_ptx", "lc_ppo_ptx"):
            self.assertTrue(rec["available"][key])
            self.assertTrue(len(rec["responses"][key]) > 0)

        # 2. 4-model baseline CSV + NaN reward
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(
                Path(tmp) / "baseline.csv",
                [
                    "id", "category", "query",
                    "base_response", "sft_response", "ppo_pure_response", "ppo_ptx_response",
                    "reward_base", "reward_sft", "reward_ppo_pure", "reward_ppo_ptx",
                    "len_base", "len_sft", "len_ppo_pure", "len_ppo_ptx",
                ],
                [
                    {
                        "id": "b-1",
                        "category": "open_qa",
                        "query": "What is PPO-ptx?",
                        "base_response": "Base answer.",
                        "sft_response": "SFT answer.",
                        "ppo_pure_response": "PPO pure.",
                        "ppo_ptx_response": "PPO-ptx answer.",
                        "reward_base": "-2.2",
                        "reward_sft": "NaN",
                        "reward_ppo_pure": "-3.0",
                        "reward_ppo_ptx": "-2.4",
                        "len_base": "95",
                        "len_sft": "45",
                        "len_ppo_pure": "20",
                        "len_ppo_ptx": "70",
                    }
                ],
            )
            store = BenchmarkStore(csv_path=csv_path)
            matched, label = store.select_best("What is PPO-ptx?")
            self.assertEqual(label, "results/benchmark_full_300.csv")
            self.assertIsNone(matched["rm_scores"]["sft"])
            self.assertFalse(matched["available"]["lc_ppo_ptx"])
            self.assertFalse(matched["available"]["ppo_ptx_rm_v2"])
            self.assertIsNone(matched["rm_scores"]["lc_ppo_ptx"])

    def test_benchmark_store_parses_8_models_reference_and_repetition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fieldnames = [
                "id", "category", "query", "reference_response", "reward_ref", "len_ref",
                "base_response", "sft_response", "ppo_pure_response", "ppo_ptx_response",
                "reward_base", "reward_sft", "reward_ppo_pure", "reward_ppo_ptx",
                "len_base", "len_sft", "len_ppo_pure", "len_ppo_ptx",
                "ppo_ptx_g001_response", "reward_ppo_ptx_g001", "len_ppo_ptx_g001",
                "ppo_ptx_g020_response", "reward_ppo_ptx_g020", "len_ppo_ptx_g020",
                "ppo_ptx_g050_response", "reward_ppo_ptx_g050", "len_ppo_ptx_g050",
                "lc_ppo_ptx_response", "reward_lc_ppo_ptx", "len_lc_ppo_ptx",
            ]
            loop_text = "This is a repeated sentence. " * 5
            csv_path = _write_csv(
                Path(tmp) / "extended.csv",
                fieldnames,
                [
                    {
                        "id": "e-1",
                        "category": "closed_qa",
                        "query": "Summarize RLHF.",
                        "reference_response": "Human gold reference answer.",
                        "reward_ref": "-2.5",
                        "len_ref": "40",
                        "base_response": loop_text,
                        "sft_response": "Concise SFT answer.",
                        "ppo_pure_response": "Short.",
                        "ppo_ptx_response": "Aligned PPO-ptx answer.",
                        "reward_base": "-2.3",
                        "reward_sft": "-2.7",
                        "reward_ppo_pure": "-3.0",
                        "reward_ppo_ptx": "-2.4",
                        "len_base": "95",
                        "len_sft": "50",
                        "len_ppo_pure": "12",
                        "len_ppo_ptx": "78",
                        "ppo_ptx_g001_response": "Gamma 0.01 response.",
                        "reward_ppo_ptx_g001": "-2.7",
                        "len_ppo_ptx_g001": "51",
                        "ppo_ptx_g020_response": "Gamma 0.20 response.",
                        "reward_ppo_ptx_g020": "-2.42",
                        "len_ppo_ptx_g020": "75",
                        "ppo_ptx_g050_response": "Gamma 0.50 response.",
                        "reward_ppo_ptx_g050": "-2.41",
                        "len_ppo_ptx_g050": "78",
                        "lc_ppo_ptx_response": "Length controlled response.",
                        "reward_lc_ppo_ptx": "-2.65",
                        "len_lc_ppo_ptx": "57",
                    }
                ],
            )
            store = BenchmarkStore(csv_path=csv_path)
            rec = store.get_by_id("e-1")
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(set(rec["responses"].keys()), set(ALL_MODEL_ORDER))
            self.assertEqual(len(CORE_MODEL_ORDER), 6)
            self.assertTrue(rec["available"]["ppo_ptx_g001"])
            self.assertTrue(rec["available"]["ppo_ptx_g020"])
            self.assertTrue(rec["available"]["ppo_ptx_g050"])
            self.assertEqual(rec["reference"]["response"], "Human gold reference answer.")
            self.assertGreater(rec["repetition_4gram_pct"]["base"], 30.0)
            self.assertEqual(rec["repetition_4gram_pct"]["sft"], 0.0)

    def test_benchmark_store_list_and_get_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(
                Path(tmp) / "list.csv",
                ["id", "category", "query", "base_response"],
                [
                    {"id": "1", "category": "open_qa", "query": "Explain gravity", "base_response": "A"},
                    {"id": "2", "category": "closed_qa", "query": "Explain RLHF", "base_response": "B"},
                    {"id": "3", "category": "open_qa", "query": "Explain photosynthesis", "base_response": "C"},
                ],
            )
            store = BenchmarkStore(csv_path=csv_path)
            total, categories, items = store.list_samples(category="open_qa", search="photo", limit=10, offset=0)
            self.assertEqual(total, 1)
            self.assertEqual(categories, ["closed_qa", "open_qa"])
            self.assertEqual(items[0]["id"], "3")
            self.assertIsNone(store.get_by_id("unknown-id"))

    def test_classify_band_boundaries(self) -> None:
        self.assertEqual(classify_band(29), "short")
        self.assertEqual(classify_band(30), "in_band")
        self.assertEqual(classify_band(90), "in_band")
        self.assertEqual(classify_band(91), "long")


if __name__ == "__main__":
    unittest.main()
