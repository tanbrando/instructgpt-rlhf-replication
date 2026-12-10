import ast
import json
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.cross_rm2_eval import (
    WIN_TIE_EPS,
    compute_4gram_repetition_rate,
    compute_cross_rm_metrics,
    detect_benchmark_csv,
    detect_rm_v2_dir,
    detect_sft_adapter_dir_standalone,
    discover_response_columns,
    export_cross_rm_report_md,
    main,
    plot_cross_rm1_vs_rm2,
    validate_benchmark_dataframe,
)


def _create_fake_rm_dir(root: Path, name: str) -> Path:
    rm_dir = root / name
    adapter = rm_dir / "best_rm_adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (rm_dir / "reward_head.safetensors").write_bytes(b"fake-safetensors")
    return rm_dir


class TestCrossRm2Eval(unittest.TestCase):
    def test_detect_rm_v2_dir_ignores_rm1_and_picks_rm_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_fake_rm_dir(root, "oasst1_pythia_rm")
            with self.assertRaises(FileNotFoundError):
                detect_rm_v2_dir(search_roots=[root])

            rm2 = _create_fake_rm_dir(root, "oasst1_pythia_rm_v2")
            detected = detect_rm_v2_dir(search_roots=[root])
            self.assertEqual(detected, rm2)

            detected_override = detect_rm_v2_dir(override=str(rm2))
            self.assertEqual(detected_override, rm2)

    def test_detect_benchmark_csv_finds_csv_in_search_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                detect_benchmark_csv(search_roots=[root])

            csv_path = root / "eval_out" / "benchmark_full_300.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_path.write_text("id,query,base_response\n0,q,a\n", encoding="utf-8")

            self.assertEqual(detect_benchmark_csv(search_roots=[root]), csv_path)
            self.assertEqual(detect_benchmark_csv(override=str(csv_path)), csv_path)

    def test_discover_response_columns_handles_partial_and_full_schemas(self):
        cols = [
            "id",
            "query",
            "reference_response",
            "base_response",
            "sft_response",
            "ppo_ptx_response",
            "ppo_ptx_rm_v2_response",
        ]
        found = discover_response_columns(cols)
        self.assertEqual(
            found,
            [
                ("ref", "reference_response"),
                ("base", "base_response"),
                ("sft", "sft_response"),
                ("ppo_ptx", "ppo_ptx_response"),
                ("ppo_ptx_rm_v2", "ppo_ptx_rm_v2_response"),
            ],
        )

    def test_compute_4gram_repetition_rate_handles_nan_short_and_loop(self):
        self.assertEqual(compute_4gram_repetition_rate(None), 0.0)
        self.assertEqual(compute_4gram_repetition_rate(float("nan")), 0.0)
        self.assertEqual(compute_4gram_repetition_rate("short text"), 0.0)
        loop_text = "### Explanation: repeat this phrase now. " * 8
        rate = compute_4gram_repetition_rate(loop_text)
        self.assertGreater(rate, 50.0)
        self.assertLessEqual(rate, 100.0)

    def test_compute_cross_rm_metrics_rm1_vs_rm2_and_missing_rm1_cols(self):
        df = pd.DataFrame(
            {
                "id": ["0", "1", "2"],
                "query": ["Q1", "Q2", "Q3"],
                "base_response": [
                    "### Explanation:\n\n" * 10,
                    "### Notes:\n\n" * 10,
                    float("nan"),
                ],
                "sft_response": ["Clean answer one.", "Clean answer two.", "Clean answer three."],
                "ppo_ptx_response": ["Detailed clean one.", "Detailed clean two.", "Detailed clean three."],
                "ppo_ptx_rm_v2_response": ["Best concise one.", "Best concise two.", "Best concise three."],
                "reward_base": [-2.1, -2.2, -2.3],
                "reward_sft": [-2.8, -2.9, -3.0],
                "reward_ppo_ptx": [-2.4, -2.5, -2.6],
                # Intentionally omit reward_ppo_ptx_rm_v2 and len_ppo_ptx_rm_v2 to verify graceful fallback
                "len_base": [120, 120, 120],  # Zero variance -> Pearson must return 0.0 / 1.0
                "len_sft": [10, 12, 14],
                "len_ppo_ptx": [20, 22, 24],
                "reward_rm2_base": [-6.0, -5.8, -5.9],
                "reward_rm2_sft": [-2.5, -2.4, -2.6],
                "reward_rm2_ppo_ptx": [-2.2, -2.1, -2.3],
                "reward_rm2_ppo_ptx_rm_v2": [-1.8, -1.9, -1.7],
            }
        )
        summary = compute_cross_rm_metrics(
            df,
            model_keys=["base", "sft", "ppo_ptx", "ppo_ptx_rm_v2"],
            eps=0.05,
        )
        self.assertIn("in_distribution_note", summary["meta"])
        self.assertEqual(summary["models"]["base"]["rank_rm1"], 1)
        self.assertEqual(summary["models"]["base"]["rank_rm2"], 4)
        self.assertEqual(summary["models"]["ppo_ptx_rm_v2"]["rank_rm2"], 1)
        self.assertIsNone(summary["models"]["ppo_ptx_rm_v2"]["mean_reward_rm1"])
        self.assertIsNone(summary["models"]["ppo_ptx_rm_v2"]["rank_rm1"])

        # Zero-variance len_base -> finite pearson_r == 0.0, p_value == 1.0
        corr_base = summary["models"]["base"]["length_reward_corr_rm2"]
        self.assertEqual(corr_base["pearson_r"], 0.0)
        self.assertEqual(corr_base["p_value"], 1.0)
        self.assertFalse(math.isnan(corr_base["pearson_r"]))

        # Pairwise under RM2: PPO-ptx vs Base should be 100% win
        pair = summary["win_tie_lose_rm2"]["PPO-ptx vs Base"]
        self.assertEqual(pair["win_rate"], 1.0)
        self.assertEqual(pair["win_rate_rm1"], 0.0)

    def test_cli_mock_mode_exports_csv_json_and_markdown_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cross_rm2_out"
            summary = main(["--mock", "--output-dir", str(out_dir)])
            csv_file = out_dir / "benchmark_cross_rm2_300.csv"
            json_file = out_dir / "cross_rm2_summary.json"
            md_file = out_dir / "cross_rm2_report.md"

            self.assertTrue(csv_file.exists())
            self.assertTrue(json_file.exists())
            self.assertTrue(md_file.exists())

            loaded = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["meta"]["num_samples"], summary["meta"]["num_samples"])
            self.assertIn("PPO-ptx (RM_v2) vs Base", loaded["win_tie_lose_rm2"])

            md_text = md_file.read_text(encoding="utf-8")
            self.assertIn("RM1", md_text)
            self.assertIn("RM_v2", md_text)
            self.assertIn("in-distribution", md_text.lower())

            # Optional plot helper must either produce PNG or return None gracefully without matplotlib
            fig_path = plot_cross_rm1_vs_rm2(loaded, out_dir / "fig8_cross_rm1_vs_rm2.png")
            if fig_path is not None:
                self.assertTrue(fig_path.exists())

    def test_notebook_04d_cross_rm2_eval_structure_and_syntax(self):
        repo_root = Path(__file__).resolve().parents[1]
        nb_path = repo_root / "notebooks" / "extended" / "04d_cross_rm2_eval.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(nb.get("nbformat", 0), 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        full_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
        full_all = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        for idx, cell in enumerate(code_cells):
            ast.parse("".join(cell.get("source", [])), filename=f"cell_{idx}")
        # Must also compile as a single concatenated script (catches mid-file __future__ imports)
        compile(full_code, "04d_cross_rm2_eval.py", "exec")
        self.assertNotIn("pip install", full_code)
        self.assertIn("torchao", full_code)
        self.assertIn("tanbrando/rlhf-instructgpt-rs-rm-v2", full_all)
        self.assertIn("tanbrando/rlhf-instructgpt-rs-sft", full_all)
        self.assertIn("benchmark_full_300.csv", full_code)
        self.assertIn("detect_rm_v2_dir", full_code)
        self.assertIn("validate_benchmark_dataframe", full_code)
        self.assertIn("fig8_cross_rm1_vs_rm2.png", full_code)
        self.assertNotIn("fig7_cross_rm1_vs_rm2.png", full_code)

    def test_win_tie_eps_matches_04b_baseline(self):
        self.assertAlmostEqual(WIN_TIE_EPS, 1e-4, places=8)

    def test_detect_sft_ignores_ancestor_path_and_excludes_rmv2_inside_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Ancestor folder intentionally contains 'rm-v2' and 'ppo'
            root = Path(tmp) / "ppo_rm-v2_workspace"
            sft_dir = root / "sft_out" / "best_lora_adapter"
            sft_dir.mkdir(parents=True, exist_ok=True)
            (sft_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            rmv2_dir = root / "rmv2_model" / "best_rm_adapter"
            rmv2_dir.mkdir(parents=True, exist_ok=True)
            (rmv2_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            detected = detect_sft_adapter_dir_standalone(search_roots=[root])
            self.assertEqual(detected, sft_dir)

    def test_detect_rm_v2_override_parent_prefers_rm_v2_over_rm1(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "bundle_rm_v2"
            _create_fake_rm_dir(parent, "oasst1_pythia_rm")
            rm2 = _create_fake_rm_dir(parent, "oasst1_pythia_rm_v2")
            self.assertEqual(detect_rm_v2_dir(override=str(parent)), rm2)
            self.assertEqual(detect_rm_v2_dir(search_roots=[Path(tmp)]), rm2)

    def test_all_nan_rm1_column_emits_none_and_validate_rejects_missing_query(self):
        df = pd.DataFrame(
            {
                "id": ["0", "1"],
                "query": ["Q1", "Q2"],
                "base_response": ["Answer A", "Answer B"],
                "ppo_ptx_response": ["Answer C", "Answer D"],
                "ppo_pure_response": [float("nan"), float("nan")],
                "reward_base": [-2.1, -2.2],
                "reward_ppo_ptx": [float("nan"), float("nan")],
                "reward_rm2_base": [-3.0, -3.1],
                "reward_rm2_ppo_ptx": [-2.0, -2.1],
            }
        )
        valid_cols = validate_benchmark_dataframe(df)
        self.assertEqual(
            valid_cols,
            [("base", "base_response"), ("ppo_ptx", "ppo_ptx_response")],
        )
        summary = compute_cross_rm_metrics(df, model_keys=["base", "ppo_ptx"])
        self.assertIsNone(summary["win_tie_lose_rm2"]["PPO-ptx vs Base"]["win_rate_rm1"])
        self.assertIsNone(summary["win_tie_lose_rm2"]["PPO-ptx vs Base"]["delta_win_rate_rm2_vs_rm1"])

        with self.assertRaises(ValueError):
            validate_benchmark_dataframe(pd.DataFrame({"base_response": ["hi"]}))


if __name__ == "__main__":
    unittest.main()
