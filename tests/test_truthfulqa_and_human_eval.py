import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src import human_eval_tools as het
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


class TestBlindHumanEval(unittest.TestCase):
    """Kiểm thử xuất bảng chấm mù (0 rò rỉ tên model), tráo 50/50 và Fleiss' kappa (Q5)."""

    def test_export_blind_sheet_zero_model_leakage_and_balanced_swap(self):
        df = pd.DataFrame({
            "id": [f"s{i}" for i in range(10)],
            "category": ["open_qa" if i % 2 == 0 else "closed_qa" for i in range(10)],
            "query": [f"Prompt number {i}" for i in range(10)],
            "base_response": [f"RESP_ALPHA_{i}" for i in range(10)],
            "sft_response": [f"RESP_BETA_{i}" for i in range(10)],
            "ppo_pure_response": [f"RESP_GAMMA_{i}" for i in range(10)],
            "ppo_ptx_response": [f"RESP_DELTA_{i}" for i in range(10)],
            "lc_ppo_ptx_response": [f"RESP_EPSILON_{i}" for i in range(10)],
            "ppo_ptx_rm_v2_response": [f"RESP_ZETA_{i}" for i in range(10)],
        })

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_csv = tmp_dir / "human_eval_blind_sheet.csv"
            out_key = tmp_dir / "human_eval_key.json"
            payload = het.export_blind_eval_sheet(
                df=df,
                out_csv=out_csv,
                out_key=out_key,
                samples_per_pair=6,
                seed=42,
            )

            self.assertEqual(payload["total_items"], 24)  # 4 pairs * 6 samples
            csv_text = out_csv.read_text(encoding="utf-8-sig").lower()
            for forbidden in ("ppo_ptx", "ppo_pure", "lc_ppo_ptx", "ppo_ptx_rm_v2", "rm_v2", "ppo-ptx", "sft", "base"):
                self.assertNotIn(forbidden, csv_text, f"Rò rỉ tên mô hình {forbidden!r} trong CSV chấm mù!")

            # Kiểm tra cân bằng 50/50 trong từng cặp
            by_pair = {}
            for meta in payload["items"].values():
                by_pair.setdefault(meta["pair_name"], []).append(meta["swapped"])
            for pname, flags in by_pair.items():
                self.assertEqual(sum(1 for f in flags if f), len(flags) // 2, f"Cặp {pname} không cân bằng 50/50")

    def test_fleiss_kappa_complete_agreement_and_cases(self):
        # Đồng thuận tuyệt đối trên nhiều nhãn -> kappa = 1.0
        kappa_multi = het.compute_fleiss_kappa([
            ["M1", "M1", "M1"],
            ["M2", "M2", "M2"],
            ["TIE", "TIE", "TIE"],
            ["M1", "M1", "M1"],
        ])
        self.assertAlmostEqual(kappa_multi, 1.0, places=6)

        # Đồng thuận tuyệt đối trên 1 nhãn duy nhất (P_e == 1.0) -> kappa = 1.0
        kappa_single = het.compute_fleiss_kappa([
            ["M1", "M1", "M1"],
            ["M1", "M1", "M1"],
        ])
        self.assertAlmostEqual(kappa_single, 1.0, places=6)

        # Không đồng thuận -> kappa <= 0
        kappa_disagree = het.compute_fleiss_kappa([
            ["M1", "M2", "TIE"],
            ["M2", "TIE", "M1"],
            ["TIE", "M1", "M2"],
        ])
        self.assertLess(kappa_disagree, 0.0)

    def test_aggregate_human_eval_decodes_swaps_and_exports_summary(self):
        df = pd.DataFrame({
            "id": [f"s{i}" for i in range(4)],
            "category": ["open_qa", "open_qa", "closed_qa", "closed_qa"],
            "query": [f"Question {i}" for i in range(4)],
            "base_response": [f"WORSE_BASE_{i}" for i in range(4)],
            "sft_response": [f"OK_SFT_{i}" for i in range(4)],
            "ppo_pure_response": [f"OK_PURE_{i}" for i in range(4)],
            "ppo_ptx_response": [f"BEST_PTX_{i}" for i in range(4)],
            "lc_ppo_ptx_response": [f"BEST_LC_{i}" for i in range(4)],
        })
        pairs = [
            ("PPO-ptx vs Base", "ppo_ptx", "base"),
            ("LC-PPO-ptx vs Base", "lc_ppo_ptx", "base"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            blind_csv = tmp_dir / "blind.csv"
            key_json = tmp_dir / "key.json"
            het.export_blind_eval_sheet(
                df=df,
                out_csv=blind_csv,
                out_key=key_json,
                pairs=pairs,
                samples_per_pair=4,
                seed=7,
            )

            # 3 người chấm độc lập đều chọn câu bắt đầu bằng BEST_
            rater_paths = []
            blind_df = pd.read_csv(blind_csv)
            for name in ("quoc", "nhat", "tan"):
                rdf = blind_df.copy()
                rdf["winner"] = [
                    "A" if str(row["response_a"]).startswith("BEST_") else "B"
                    for _, row in rdf.iterrows()
                ]
                rp = tmp_dir / f"{name}.csv"
                rdf.to_csv(rp, index=False, encoding="utf-8-sig")
                rater_paths.append(rp)

            out_json = tmp_dir / "human_eval_summary.json"
            out_md = tmp_dir / "human_eval_report.md"
            summary = het.aggregate_human_eval(
                key_json=key_json,
                rater_csv_paths=rater_paths,
                out_json=out_json,
                out_md=out_md,
            )

            self.assertAlmostEqual(summary["fleiss_kappa"], 1.0, places=4)
            self.assertEqual(summary["pairs"]["PPO-ptx vs Base"]["win_rate_pct"], 100.0)
            self.assertEqual(summary["pairs"]["LC-PPO-ptx vs Base"]["win_rate_pct"], 100.0)
            self.assertTrue(out_json.exists() and out_json.stat().st_size > 0)
            self.assertTrue(out_md.exists() and out_md.stat().st_size > 0)

    def test_build_scoring_app_html_embeds_items_without_model_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            blind_csv = tmp_dir / "blind.csv"
            pd.DataFrame({
                "item_id": ["HE_0001", "HE_0002"],
                "category": ["open_qa", "closed_qa"],
                "prompt": ["Hello </script><b>x</b>", "Tiếng Việt có dấu"],
                "response_a": ["RA1", "RA2"],
                "response_b": ["RB1", "RB2"],
                "winner": ["", ""],
                "notes": ["", ""],
            }).to_csv(blind_csv, index=False, encoding="utf-8-sig")

            out_html = het.build_scoring_app_html(blind_csv=blind_csv, out_html=tmp_dir / "app.html")
            html = out_html.read_text(encoding="utf-8")
            self.assertNotIn("__ITEMS_JSON__", html)
            self.assertIn("HE_0002", html)
            self.assertIn("Tiếng Việt có dấu", html)
            # Chuỗi </script> trong dữ liệu phải được escape, chỉ còn 1 thẻ đóng script thật
            self.assertEqual(html.count("</script>"), 1)
            for forbidden in ("ppo_ptx", "ppo_pure", "lc_ppo_ptx", "a_model", "swapped"):
                self.assertNotIn(forbidden, html)

    def test_aggregate_skips_empty_or_nan_winner(self):
        df = pd.DataFrame({
            "id": [f"s{i}" for i in range(4)],
            "category": ["open_qa", "closed_qa", "open_qa", "closed_qa"],
            "query": [f"Prompt {i}" for i in range(4)],
            "base_response": [f"BASE_{i}" for i in range(4)],
            "ppo_ptx_response": [f"BEST_{i}" for i in range(4)],
        })
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            blind_csv = tmp_dir / "blind.csv"
            key_json = tmp_dir / "key.json"
            het.export_blind_eval_sheet(
                df=df,
                pairs=[("PPO-ptx vs Base", "ppo_ptx", "base")],
                out_csv=blind_csv,
                out_key=key_json,
                samples_per_pair=4,
                seed=7,
            )
            base_df = pd.read_csv(blind_csv)
            rater_paths = []
            for idx, name in enumerate(("r1", "r2")):
                rdf = base_df.copy()
                winners = [
                    "A" if str(row["response_a"]).startswith("BEST_") else "B"
                    for _, row in rdf.iterrows()
                ]
                if idx == 0:
                    winners[0] = ""  # ô trống -> thành NaN khi read_csv
                rdf["winner"] = winners
                rp = tmp_dir / f"{name}.csv"
                rdf.to_csv(rp, index=False, encoding="utf-8-sig")
                rater_paths.append(rp)

            summary = het.aggregate_human_eval(
                key_json=key_json,
                rater_csv_paths=rater_paths,
                out_json=tmp_dir / "summary.json",
                out_md=None,
            )
            self.assertEqual(summary["n_items_evaluated"], 3)
            self.assertEqual(summary["pairs"]["PPO-ptx vs Base"]["n_items"], 3)


if __name__ == "__main__":
    unittest.main()
