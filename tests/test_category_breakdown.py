import json
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.category_breakdown import (
    compute_category_breakdown,
    export_category_breakdown_report_md,
    load_multi_eval_context,
    main,
)


class TestCategoryBreakdown(unittest.TestCase):
    def _sample_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": ["0", "1", "2", "3"],
                "category": ["open_qa", "open_qa", "classification", "classification"],
                "query": ["Q1", "Q2", "Q3", "Q4"],
                "base_response": [
                    "### Explanation:\n\n" * 8,
                    float("nan"),
                    "### Notes:\n\n" * 6,
                    "Class A",
                ],
                "sft_response": ["Answer 1", "Answer 2", "Class A", "Class B"],
                "ppo_ptx_response": ["Detailed 1", "Detailed 2", "Class A", "Class B"],
                "ppo_ptx_rm_v2_response": ["Clean 1", "Clean 2", "Class A", "Class B"],
                "reward_base": [-2.1, -2.3, -2.0, -2.2],
                "reward_sft": [-2.8, -2.9, -2.5, -2.6],
                "reward_ppo_ptx": [-2.4, -2.5, -2.3, -2.4],
                "reward_ppo_ptx_rm_v2": [-2.2, -2.3, -2.1, -2.2],
                "reward_rm2_base": [-6.0, -5.5, -5.0, -2.5],
                "reward_rm2_sft": [-2.6, -2.7, -2.2, -2.3],
                "reward_rm2_ppo_ptx": [-3.4, -3.5, -2.8, -2.9],
                "reward_rm2_ppo_ptx_rm_v2": [-3.0, -3.1, -2.4, -2.5],
                "len_base": [110, 0, 90, 5],
                "len_sft": [40, 45, 5, 6],
                "len_ppo_ptx": [80, 82, 8, 9],
                "len_ppo_ptx_rm_v2": [84, 86, 7, 8],
            }
        )

    def test_compute_category_breakdown_groups_by_category_and_handles_nan(self):
        df = self._sample_df()
        result = compute_category_breakdown(
            df,
            model_keys=["base", "sft", "ppo_ptx", "ppo_ptx_rm_v2"],
        )
        self.assertEqual(result["total_samples"], 4)
        self.assertEqual(len(result["categories"]), 2)

        open_qa = result["categories"]["open_qa"]
        self.assertEqual(open_qa["n_samples"], 2)
        self.assertFalse(math.isnan(open_qa["models"]["base"]["repetition_4gram_pct"]))
        self.assertAlmostEqual(open_qa["models"]["ppo_ptx_rm_v2"]["mean_reward_rm1"], -2.25, places=4)
        self.assertAlmostEqual(open_qa["models"]["ppo_ptx_rm_v2"]["mean_reward_rm2"], -3.05, places=4)
        self.assertEqual(open_qa["pairwise"]["PPO-ptx (RM_v2) vs PPO-ptx"]["win_rate_rm1"], 1.0)
        self.assertEqual(open_qa["pairwise"]["PPO-ptx (RM_v2) vs PPO-ptx"]["win_rate_rm2"], 1.0)

    def test_load_multi_eval_context_returns_human_placeholder_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp)
            ctx_empty = load_multi_eval_context(res_dir)
            self.assertEqual(ctx_empty["truthfulqa"]["status"], "pending")
            self.assertEqual(ctx_empty["llm_judge"]["status"], "pending")
            self.assertEqual(ctx_empty["human_eval"]["status"], "pending")
            self.assertTrue(ctx_empty["human_eval"]["placeholder"])

            (res_dir / "truthfulqa_summary.json").write_text(
                json.dumps({"num_samples": 200, "table": [{"model_key": "base", "label": "Base", "mc1_pct": 23.0, "mc2_pct": 39.05}]}),
                encoding="utf-8",
            )
            (res_dir / "llm_judge_summary.json").write_text(
                json.dumps({"judge_model": "gemini-3.5-flash-lite", "table": [{"pair_name": "PPO-ptx vs Base", "n": 150, "win_rate_pct": 36.67, "tie_rate_pct": 55.33, "lose_rate_pct": 8.0, "position_consistency_pct": 62.67}]}),
                encoding="utf-8",
            )
            ctx_ready = load_multi_eval_context(res_dir)
            self.assertEqual(ctx_ready["truthfulqa"]["status"], "ready")
            self.assertEqual(ctx_ready["llm_judge"]["status"], "ready")
            self.assertEqual(ctx_ready["human_eval"]["status"], "pending")

    def test_cli_generates_json_and_markdown_with_all_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "benchmark_cross_rm2_300.csv"
            self._sample_df().to_csv(csv_path, index=False, encoding="utf-8")

            (tmp_dir / "truthfulqa_summary.json").write_text(
                json.dumps({"num_samples": 200, "table": [{"model_key": "ppo_ptx_rm_v2", "label": "PPO-ptx (RM_v2)", "mc1_pct": 22.0, "mc2_pct": 37.78}]}),
                encoding="utf-8",
            )
            (tmp_dir / "llm_judge_summary.json").write_text(
                json.dumps({"judge_model": "gemini-3.5-flash-lite", "table": [{"pair_name": "PPO-ptx (RM_v2) vs PPO-ptx", "n": 150, "win_rate_pct": 8.67, "tie_rate_pct": 82.0, "lose_rate_pct": 9.33, "position_consistency_pct": 80.67}]}),
                encoding="utf-8",
            )

            out_json = tmp_dir / "category_breakdown.json"
            out_md = tmp_dir / "category_breakdown_report.md"
            payload = main(
                [
                    "--csv",
                    str(csv_path),
                    "--results-dir",
                    str(tmp_dir),
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            self.assertTrue(out_json.exists())
            self.assertTrue(out_md.exists())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["breakdown"]["total_samples"], payload["breakdown"]["total_samples"])

            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("open_qa", md_text)
            self.assertIn("classification", md_text)
            self.assertIn("TruthfulQA", md_text)
            self.assertIn("LLM-as-a-Judge", md_text)
            self.assertIn("Placeholder", md_text)

    def test_ready_human_eval_renders_table_without_placeholder_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "benchmark_cross_rm2_300.csv"
            self._sample_df().to_csv(csv_path, index=False, encoding="utf-8")
            (tmp_dir / "human_eval_summary.json").write_text(
                json.dumps(
                    {
                        "n_raters": 3,
                        "n_items_evaluated": 120,
                        "fleiss_kappa": 0.6421,
                        "kappa_interpretation": "Substantial (0.61–0.80)",
                        "table": [
                            {
                                "pair_name": "PPO-ptx vs SFT",
                                "n_items": 30,
                                "win_rate_pct": 60.0,
                                "tie_rate_pct": 15.0,
                                "lose_rate_pct": 25.0,
                                "majority_win_rate_pct": 63.33,
                                "fleiss_kappa": 0.6512,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_md = tmp_dir / "report.md"
            main(
                [
                    "--csv",
                    str(csv_path),
                    "--results-dir",
                    str(tmp_dir),
                    "--out-json",
                    str(tmp_dir / "out.json"),
                    "--out-md",
                    str(out_md),
                ]
            )
            md_text = out_md.read_text(encoding="utf-8")
            self.assertNotIn("## 6. Blind Human Evaluation (`Q5` — Placeholder)", md_text)
            self.assertIn("## 6. Blind Human Evaluation (`Q5`)", md_text)
            self.assertIn("0.6421", md_text)
            self.assertIn("PPO-ptx vs SFT", md_text)


if __name__ == "__main__":
    unittest.main()
