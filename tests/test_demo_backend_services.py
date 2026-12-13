#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for demo/backend/services (BenchmarkStore, InferenceService, MetricsService)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from demo.backend.config import ALL_MODEL_ORDER, CORE_MODEL_ORDER, Settings
from demo.backend.schemas import CompareRequest
from demo.backend.services.benchmark_store import (
    BenchmarkStore,
    classify_band,
    unwrap_instructgpt_prompt,
)
from demo.backend.services.inference_service import InferenceService
from demo.backend.services.metrics_service import MetricsService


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


class TestInferenceAndMetricsServices(unittest.TestCase):
    def test_compare_live_mode_success_5_and_6_keys(self) -> None:
        settings = Settings(modal_endpoint_url="https://fake-modal.modal.run")
        store = BenchmarkStore(csv_path=Path(tempfile.gettempdir()) / "nonexistent_live.csv")
        svc = InferenceService(settings=settings, store=store)

        # (a) Current 5-key Modal response (before ppo_ptx_rm_v2 is added on Modal)
        resp5 = mock.Mock()
        resp5.raise_for_status.return_value = None
        resp5.json.return_value = {
            "mode": "live",
            "responses": {
                "base": "Base live output.",
                "sft": "SFT live output.",
                "ppo_pure": "Short.",
                "ppo_ptx": "PPO-ptx live output.",
                "lc_ppo_ptx": "LC-PPO-ptx balanced output.",
            },
            "rm_scores": {
                "base": -2.3,
                "sft": -2.7,
                "ppo_pure": -3.0,
                "ppo_ptx": -2.4,
                "lc_ppo_ptx": -2.5,
            },
            "token_lengths": {"base": 95, "sft": 48, "ppo_pure": 12, "ppo_ptx": 76, "lc_ppo_ptx": 54},
            "latency_sec": 3.5,
        }
        with mock.patch("demo.backend.services.inference_service.requests.post", return_value=resp5):
            res5 = svc.compare(CompareRequest(instruction="Explain RLHF"))
        self.assertEqual(res5.mode, "live")
        self.assertIsNone(res5.fallback_reason)
        self.assertEqual(res5.latency_sec, 3.5)
        self.assertTrue(res5.outputs["lc_ppo_ptx"].available)
        self.assertEqual(res5.outputs["lc_ppo_ptx"].band_status, "in_band")
        self.assertFalse(res5.outputs["ppo_ptx_rm_v2"].available)

        # (b) Future 6-key Modal response (after ppo_ptx_rm_v2 is added on Modal)
        resp6 = mock.Mock()
        resp6.raise_for_status.return_value = None
        payload6 = dict(resp5.json.return_value)
        payload6["responses"] = dict(payload6["responses"], ppo_ptx_rm_v2="RM_v2 clean non-repeating output.")
        payload6["rm_scores"] = dict(payload6["rm_scores"], ppo_ptx_rm_v2=-2.45)
        payload6["token_lengths"] = dict(payload6["token_lengths"], ppo_ptx_rm_v2=62)
        resp6.json.return_value = payload6
        with mock.patch("demo.backend.services.inference_service.requests.post", return_value=resp6):
            res6 = svc.compare(CompareRequest(instruction="Explain RLHF"))
        self.assertEqual(res6.mode, "live")
        self.assertTrue(res6.outputs["ppo_ptx_rm_v2"].available)
        self.assertEqual(res6.outputs["ppo_ptx_rm_v2"].band_status, "in_band")

    def test_compare_falls_back_on_modal_timeout_and_bad_json(self) -> None:
        settings = Settings(modal_endpoint_url="https://fake-modal.modal.run")
        store = BenchmarkStore(csv_path=Path(tempfile.gettempdir()) / "nonexistent_fb.csv")
        svc = InferenceService(settings=settings, store=store)

        with mock.patch(
            "demo.backend.services.inference_service.requests.post",
            side_effect=requests.Timeout("Modal timed out"),
        ):
            res_timeout = svc.compare(CompareRequest(instruction="Explain alignment tax"))
        self.assertEqual(res_timeout.mode, "offline_fallback")
        self.assertIn("Timeout", res_timeout.fallback_reason or "")
        self.assertEqual(set(res_timeout.outputs.keys()), set(CORE_MODEL_ORDER))

        bad_resp = mock.Mock()
        bad_resp.raise_for_status.return_value = None
        bad_resp.json.return_value = {"unexpected": True}
        with mock.patch("demo.backend.services.inference_service.requests.post", return_value=bad_resp):
            res_bad = svc.compare(CompareRequest(instruction="Explain alignment tax"))
        self.assertEqual(res_bad.mode, "offline_fallback")
        self.assertIn("responses", res_bad.fallback_reason or "")

    def test_compare_respects_force_offline_and_gamma_sweep_toggle(self) -> None:
        settings = Settings(modal_endpoint_url="https://fake-modal.modal.run")
        store = BenchmarkStore(csv_path=settings.benchmark_csv_path)
        svc = InferenceService(settings=settings, store=store)

        with mock.patch("demo.backend.services.inference_service.requests.post") as post_mock:
            res_core = svc.compare(
                CompareRequest(instruction="Explain alignment tax", force_offline=True, include_gamma_sweep=False)
            )
            res_all = svc.compare(
                CompareRequest(instruction="Explain alignment tax", force_offline=True, include_gamma_sweep=True)
            )
        post_mock.assert_not_called()
        self.assertEqual(res_core.mode, "offline_fallback")
        self.assertEqual(set(res_core.outputs.keys()), set(CORE_MODEL_ORDER))
        self.assertEqual(set(res_all.outputs.keys()), set(ALL_MODEL_ORDER))
        self.assertTrue(res_all.outputs["ppo_ptx_g001"].available)

    def test_metrics_service_loads_summary_computes_repetition_and_autodetects_optional(self) -> None:
        settings = Settings()
        store = BenchmarkStore(csv_path=settings.benchmark_csv_path)
        metrics_svc = MetricsService(settings=settings, store=store)
        overview = metrics_svc.get_overview()

        self.assertEqual(overview.alignment_tax_analysis["tax_recovery_pct"], 98.42)
        self.assertEqual(len(overview.gamma_sweep_points), 5)
        self.assertGreaterEqual(len(overview.figures), 6)
        self.assertTrue(all(f.url.startswith("/api/v1/figures/") for f in overview.figures))
        self.assertIn("ppo_ptx", overview.repetition_4gram_pct)
        self.assertIsNotNone(overview.repetition_4gram_pct["ppo_ptx"])
        self.assertEqual(overview.truthfulqa.available, settings.truthfulqa_json_path.exists())
        self.assertEqual(
            overview.llm_judge.available,
            settings.llm_judge_json_path.exists() or settings.llm_judge_jsonl_path.exists(),
        )
        self.assertEqual(overview.human_eval.available, settings.human_eval_json_path.exists())
        self.assertIsNotNone(overview.cross_rm2)
        self.assertEqual(overview.cross_rm2.available, settings.cross_rm2_json_path.exists())
        if overview.ppo_ptx_rm_v2_point is not None:
            self.assertEqual(overview.ppo_ptx_rm_v2_point.model_key, "ppo_ptx_rm_v2")

        # Auto-detect when optional truthfulqa_summary.json exists
        with tempfile.TemporaryDirectory() as tmp:
            tq_path = Path(tmp) / "truthfulqa_summary.json"
            tq_path.write_text(json.dumps({"models": {"ppo_ptx": {"mc1": 0.31, "mc2": 0.45}}}), encoding="utf-8")
            custom_settings = Settings(truthfulqa_json_path=tq_path)
            custom_overview = MetricsService(settings=custom_settings, store=store).get_overview()
            self.assertTrue(custom_overview.truthfulqa.available)
            self.assertEqual(custom_overview.truthfulqa.data["models"]["ppo_ptx"]["mc1"], 0.31)

        # Verify empirical 300-sample KDE reward distributions and Fig 5 Vietnamese catalog title
        self.assertIn("ppo_ptx", overview.reward_distributions)
        dist = overview.reward_distributions["ppo_ptx"]
        self.assertGreaterEqual(dist.count, 3)
        self.assertLessEqual(dist.min, dist.q1)
        self.assertLessEqual(dist.q1, dist.median)
        self.assertLessEqual(dist.median, dist.q3)
        self.assertLessEqual(dist.q3, dist.max)
        self.assertEqual(len(dist.kde_y), 28)
        self.assertTrue(all(0.0 <= d <= 1.0 for d in dist.kde_density))
        self.assertAlmostEqual(max(dist.kde_density), 1.0, places=3)

        fig5 = next((f for f in overview.figures if f.filename == "fig5_training_dynamics_ablation.png"), None)
        if fig5 is not None:
            self.assertIn("Hình 5", fig5.title)

    def test_benchmark_store_joins_rm2_scores_and_invalidates_cache_on_cross_csv_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            main_csv = Path(tmp) / "benchmark_full_300.csv"
            cross_csv = Path(tmp) / "benchmark_cross_rm2_300.csv"
            main_csv.write_text(
                "id,category,query,reference_response,reward_ref,len_ref,ppo_ptx_response,reward_ppo_ptx,len_ppo_ptx\n"
                's1,open_qa,"### Instruction:\nHi\n\n### Input:\n\n\n### Response:\n",Ref ans,-2.5,2,PPO ans,-2.4,2\n',
                encoding="utf-8",
            )
            store = BenchmarkStore(csv_path=main_csv, cross_rm2_csv_path=cross_csv)
            recs1 = store.load()
            self.assertEqual(len(recs1), 1)
            self.assertIsNone(recs1[0]["rm2_scores"]["ppo_ptx"])

            cross_csv.write_text(
                "id,reward_rm2_ref,reward_rm2_ppo_ptx\n"
                "s1,-1.95,-2.15\n",
                encoding="utf-8",
            )
            recs2 = store.load()
            self.assertEqual(recs2[0]["rm2_scores"]["ppo_ptx"], -2.15)
            self.assertEqual(recs2[0]["reference"]["rm2_score"], -1.95)

    def test_reward_distributions_handles_small_and_constant_samples(self) -> None:
        settings = Settings()

        class _StubStore:
            def __init__(self, recs):
                self._recs = recs

            def load(self):
                return self._recs

        # Fewer than 3 samples -> omitted; constant values (std == 0) -> safe normalized KDE
        stub_records = [
            {
                "reference": {"rm_score": -2.0},
                "available": {"base": True, "sft": True},
                "rm_scores": {"base": -2.5, "sft": -3.0},
            },
            {
                "reference": {"rm_score": -2.0},
                "available": {"base": True, "sft": True},
                "rm_scores": {"base": -2.5, "sft": -3.0},
            },
            {
                "reference": None,
                "available": {"base": True, "sft": False},
                "rm_scores": {"base": -2.5, "sft": None},
            },
        ]
        svc = MetricsService(settings=settings, store=_StubStore(stub_records))  # type: ignore[arg-type]
        dists = svc._compute_reward_distributions()
        self.assertNotIn("ref", dists)
        self.assertNotIn("sft", dists)
        self.assertIn("base", dists)
        self.assertEqual(dists["base"].std, 0.0)
        self.assertAlmostEqual(max(dists["base"].kde_density), 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
