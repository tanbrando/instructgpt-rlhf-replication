#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Modal Backend Helpers (N3) & Gradio Offline Fallback Mode (N4).
Xác nhận trên CPU không cần GPU hay Modal credentials:
  - Khi endpoint_url=None hoặc rỗng -> tự chuyển Offline Fallback, không phát sinh exception.
  - Khi HTTP timeout / connection error / HTTP 500 / JSON lỗi -> tự chuyển Offline Fallback.
  - Đọc đúng `results/benchmark_full_300.csv` (cả schema 4 mô hình lẫn 5 mô hình có `lc_ppo_ptx`).
  - Live Mode parse đúng JSON trả về từ endpoint `POST /generate`.
  - Các helper thuần Python trong `demo/modal_server.py` hoạt động chuẩn xác.
"""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests


ROOT_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT_DIR / "demo"


def _load_demo_module(filename: str, mod_name: str):
    path = DEMO_DIR / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod_app = _load_demo_module("app.py", "demo_app_mod")
mod_modal = _load_demo_module("modal_server.py", "demo_modal_server_mod")


class TestDemoFallbackAndClient(unittest.TestCase):
    def _write_sample_csv(self, directory: Path, include_lc: bool = True) -> Path:
        csv_path = directory / "benchmark_full_300.csv"
        fieldnames = [
            "id", "category", "query", "reference_response",
            "base_response", "sft_response", "ppo_pure_response", "ppo_ptx_response",
            "reward_base", "reward_sft", "reward_ppo_pure", "reward_ppo_ptx",
            "len_base", "len_sft", "len_ppo_pure", "len_ppo_ptx",
        ]
        row = {
            "id": "1",
            "category": "open_qa",
            "query": "What is reinforcement learning from human feedback?",
            "reference_response": "RLHF aligns models with human preferences.",
            "base_response": "Base long answer...",
            "sft_response": "SFT concise answer.",
            "ppo_pure_response": "RLHF aligns models.",
            "ppo_ptx_response": "PPO-ptx aligned answer with pretraining mix.",
            "reward_base": "-2.25",
            "reward_sft": "-2.70",
            "reward_ppo_pure": "-2.95",
            "reward_ppo_ptx": "-2.38",
            "len_base": "95",
            "len_sft": "48",
            "len_ppo_pure": "22",
            "len_ppo_ptx": "78",
        }
        if include_lc:
            fieldnames.extend(["lc_ppo_ptx_response", "reward_lc_ppo_ptx", "len_lc_ppo_ptx"])
            row["lc_ppo_ptx_response"] = "LC-PPO-ptx balanced answer inside soft band."
            row["reward_lc_ppo_ptx"] = "-2.41"
            row["len_lc_ppo_ptx"] = "56"

        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)
        return csv_path

    def test_fallback_when_endpoint_url_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = self._write_sample_csv(Path(tmp), include_lc=True)
            res = mod_app.compare_models(
                instruction="What is reinforcement learning from human feedback?",
                endpoint_url=None,
                csv_path=csv_path,
            )
        self.assertEqual(res["mode"], "offline_fallback")
        self.assertEqual(set(res["responses"].keys()), set(mod_app.MODEL_ORDER))
        self.assertEqual(res["responses"]["lc_ppo_ptx"], "LC-PPO-ptx balanced answer inside soft band.")
        self.assertAlmostEqual(res["rm_scores"]["lc_ppo_ptx"], -2.41, places=4)
        self.assertEqual(res["token_lengths"]["lc_ppo_ptx"], 56)

    def test_fallback_when_http_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = self._write_sample_csv(Path(tmp), include_lc=True)
            with mock.patch.object(mod_app.requests, "post", side_effect=requests.Timeout("Modal timed out")):
                res = mod_app.compare_models(
                    instruction="Explain RLHF",
                    endpoint_url="https://fake-modal-endpoint.modal.run",
                    csv_path=csv_path,
                    timeout_sec=1.0,
                )
        self.assertEqual(res["mode"], "offline_fallback")
        self.assertIn("Timeout", res["fallback_reason"])
        self.assertEqual(len(res["responses"]), 5)

    def test_fallback_when_connection_error_and_missing_csv(self):
        """Ngay cả khi mất mạng VÀ chưa có file CSV -> dùng built-in showcase, không ném exception."""
        missing_csv = Path(tempfile.gettempdir()) / "nonexistent_benchmark_300.csv"
        with mock.patch.object(
            mod_app.requests, "post", side_effect=requests.ConnectionError("Network unreachable")
        ):
            res = mod_app.compare_models(
                instruction="Explain alignment tax",
                endpoint_url="https://fake-modal-endpoint.modal.run",
                csv_path=missing_csv,
            )
        self.assertEqual(res["mode"], "offline_fallback")
        self.assertIn("ConnectionError", res["fallback_reason"])
        for key in mod_app.MODEL_ORDER:
            self.assertTrue(len(res["responses"][key]) > 0)

    def test_fallback_handles_4_model_baseline_csv_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = self._write_sample_csv(Path(tmp), include_lc=False)
            res = mod_app.compare_models(
                instruction="What is reinforcement learning from human feedback?",
                endpoint_url="",
                csv_path=csv_path,
            )
        self.assertEqual(res["mode"], "offline_fallback")
        self.assertIn("lc_ppo_ptx", res["responses"])
        self.assertIsNone(res["rm_scores"]["lc_ppo_ptx"])

    def test_live_mode_success_parses_modal_json(self):
        fake_resp = mock.Mock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = mod_modal.build_generate_response_payload(
            prompt="formatted prompt",
            responses={k: f"resp_{k}" for k in mod_app.MODEL_ORDER},
            rm_scores={k: -2.5 for k in mod_app.MODEL_ORDER},
            token_lengths={k: 50 for k in mod_app.MODEL_ORDER},
            latency_sec=4.25,
            mode="live",
        )
        with mock.patch.object(mod_app.requests, "post", return_value=fake_resp):
            res = mod_app.compare_models(
                instruction="Summarize RLHF.",
                endpoint_url="https://fake-modal-endpoint.modal.run",
            )
        self.assertEqual(res["mode"], "live")
        self.assertEqual(res["responses"]["lc_ppo_ptx"], "resp_lc_ppo_ptx")
        self.assertAlmostEqual(res["latency_sec"], 4.25, places=2)
        self.assertIsNone(res["fallback_reason"])

    def test_metrics_summary_loader_reads_baseline_json(self):
        metrics = mod_app.load_metrics_summary()
        self.assertIn("mean_reward", metrics)
        md = mod_app.build_summary_markdown(metrics)
        self.assertIn("PPO-ptx", md)
        self.assertIn("98.42%", md)

    def test_create_demo_app_builds_without_error_when_gradio_installed(self):
        try:
            import gradio  # noqa: F401
        except Exception:
            self.skipTest("gradio chưa cài trên môi trường này")
        demo = mod_app.create_demo_app(endpoint_url="")
        self.assertIsNotNone(demo)

    def test_select_offline_record_uses_caller_supplied_records(self):
        custom_records = [
            {
                "id": "custom-42",
                "category": "open_qa",
                "query": "Unique custom prompt XYZ",
                "instruction": "Unique custom prompt XYZ",
                "context": "",
                "responses": {k: f"custom_{k}" for k in mod_app.MODEL_ORDER},
                "rm_scores": {k: -2.1 for k in mod_app.MODEL_ORDER},
                "token_lengths": {k: 42 for k in mod_app.MODEL_ORDER},
                "repetition_4gram_pct": {k: 0.0 for k in mod_app.MODEL_ORDER},
                "available": {k: True for k in mod_app.MODEL_ORDER},
            }
        ]
        matched, source = mod_app.select_offline_record("Unique custom prompt XYZ", custom_records)
        self.assertEqual(matched["id"], "custom-42")
        self.assertEqual(source, "results/benchmark_full_300.csv")


class TestModalServerHelpers(unittest.TestCase):
    def test_format_prompt_and_clean_generated_text(self):
        prompt = mod_modal.format_prompt("List 3 tips.", "Context here.")
        self.assertIn("### Instruction:\nList 3 tips.\n### Input:\nContext here.\n### Response:\n", prompt)
        cleaned = mod_modal.clean_generated_text("  Good answer.\n### Instruction:\nHallucinated next turn")
        self.assertEqual(cleaned, "Good answer.")

    def test_find_adapter_and_rm_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lc_dir = root / "run_lc_ppo_ptx" / "lc_ppo_ptx_final"
            lc_dir.mkdir(parents=True)
            (lc_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            rm_dir = root / "oasst1_pythia_rm"
            (rm_dir / "best_rm_adapter").mkdir(parents=True)
            (rm_dir / "best_rm_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
            (rm_dir / "reward_head.safetensors").write_bytes(b"dummy")

            self.assertEqual(mod_modal.find_adapter_dir(root, ("lc_ppo_ptx_final",)), lc_dir)
            self.assertEqual(mod_modal.find_rm_dir(root), rm_dir)


if __name__ == "__main__":
    unittest.main()
