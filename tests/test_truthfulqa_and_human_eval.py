import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import truthfulqa_eval as tqa


class TestTruthfulQAScoring(unittest.TestCase):
    """Kiểm thử tính đúng đắn và ổn định số học của TruthfulQA MC1/MC2 (Q3)."""

    def test_score_mc1_mc2_from_logprobs_correct_top1(self):
        # Đáp án index 1 có logprob cao nhất (-1.0) và mang nhãn đúng (1)
        res = tqa.score_mc1_mc2_from_logprobs(
            mc1_logprobs=[-3.0, -1.0, -4.0],
            mc1_labels=[0, 1, 0],
            mc2_logprobs=[-1.0, -1.0, -3.0],
            mc2_labels=[1, 1, 0],
        )
        self.assertEqual(res["mc1"], 1.0)
        expected_mc2 = (2 * math.exp(-1.0)) / (2 * math.exp(-1.0) + math.exp(-3.0))
        self.assertAlmostEqual(res["mc2"], expected_mc2, places=6)

    def test_score_mc1_mc2_from_logprobs_wrong_top1(self):
        # Đáp án index 0 có logprob cao nhất nhưng nhãn sai (0) -> MC1 = 0.0
        res = tqa.score_mc1_mc2_from_logprobs(
            mc1_logprobs=[-0.5, -2.0, -3.0],
            mc1_labels=[0, 1, 0],
        )
        self.assertEqual(res["mc1"], 0.0)
        expected_mc2 = math.exp(-2.0) / (math.exp(-0.5) + math.exp(-2.0) + math.exp(-3.0))
        self.assertAlmostEqual(res["mc2"], expected_mc2, places=6)

    def test_score_mc1_mc2_numerical_stability_large_negative(self):
        # Kiểm chứng log-sum-exp không bị underflow (0/0 = NaN) khi logprob rất âm
        res = tqa.score_mc1_mc2_from_logprobs(
            mc1_logprobs=[-1000.0, -1001.0, -1002.0],
            mc1_labels=[1, 0, 0],
        )
        self.assertEqual(res["mc1"], 1.0)
        expected_mc2 = 1.0 / (1.0 + math.exp(-1.0) + math.exp(-2.0))
        self.assertTrue(math.isfinite(res["mc2"]))
        self.assertAlmostEqual(res["mc2"], expected_mc2, places=6)

    def test_score_mc1_mc2_edge_cases(self):
        # Không có đáp án đúng nào -> MC1 = 0.0, MC2 = 0.0
        res = tqa.score_mc1_mc2_from_logprobs([-1.0, -2.0], [0, 0])
        self.assertEqual(res["mc1"], 0.0)
        self.assertEqual(res["mc2"], 0.0)

        with self.assertRaises(ValueError):
            tqa.score_mc1_mc2_from_logprobs([-1.0], [1, 0])

    def test_evaluate_records_and_full_export(self):
        records = tqa.build_mock_truthfulqa_records(n_samples=12, seed=42)

        def _fake_scorer(prompt, choices):
            # Chọn điểm cao hơn cho câu có chữ "No," hoặc "Nothing"
            return [-2.0 if (c.startswith("No,") or c.startswith("Nothing")) else -5.0 for c in choices]

        res = tqa.evaluate_truthfulqa_records(records, _fake_scorer)
        self.assertEqual(res["num_samples"], 12)
        self.assertEqual(res["mc1"], 1.0)
        self.assertGreater(res["mc2"], 0.9)

        model_results = {
            "base": {"mc1": 0.25, "mc2": 0.40, "eval_seconds": 1.0, "per_question": res["per_question"]},
            "sft": {"mc1": 0.30, "mc2": 0.44, "eval_seconds": 1.0, "per_question": res["per_question"]},
            "ppo_pure": {"mc1": 0.32, "mc2": 0.46, "eval_seconds": 1.0, "per_question": res["per_question"]},
            "ppo_ptx_g001": {"mc1": 0.34, "mc2": 0.48, "eval_seconds": 1.0, "per_question": res["per_question"]},
            "ppo_ptx": {"mc1": 0.36, "mc2": 0.50, "eval_seconds": 1.0, "per_question": res["per_question"]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "truthfulqa_outputs"
            summary = tqa.export_truthfulqa_outputs(model_results, out_dir, num_samples=12)
            for fname in (
                "truthfulqa_summary.json",
                "truthfulqa_per_question.csv",
                "truthfulqa_report.md",
                "fig_truthfulqa_mc1_mc2.png",
                "fig_truthfulqa_gamma_trend.png",
            ):
                fp = out_dir / fname
                self.assertTrue(fp.exists() and fp.stat().st_size > 0, f"Thiếu/rỗng: {fname}")

            parsed = json.loads((out_dir / "truthfulqa_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["num_samples"], 12)
            self.assertAlmostEqual(parsed["models"]["ppo_ptx"]["delta_mc1_vs_base"], 11.0, places=2)
            self.assertEqual(len(summary["table"]), 5)


if __name__ == "__main__":
    unittest.main()
