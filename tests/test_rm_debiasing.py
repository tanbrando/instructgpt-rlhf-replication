#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for Anti-Repetition Debiased RM (RM_v2) utilities and repetition diagnostics."""

import importlib.util
import random
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"


def _load_module(filename: str, mod_name: str):
    path = SRC_DIR / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRMDebiasing(unittest.TestCase):
    def setUp(self):
        self.mod = _load_module("rm_debiasing.py", "rm_debiasing_mod")

    def test_synthesize_sentence_loop_and_empty_fallback(self):
        clean = "React is a JavaScript library for building user interfaces. It uses components."
        rep = self.mod.synthesize_repetition_negative(clean, mode="sentence_loop", repeats=4)
        self.assertGreater(len(rep), len(clean))
        self.assertGreater(self.mod.compute_repetition_rate(rep, n=4), 0.5)

        empty_rep = self.mod.synthesize_repetition_negative("", mode="sentence_loop", repeats=4)
        self.assertTrue(len(empty_rep.strip()) > 0)
        self.assertGreater(self.mod.compute_repetition_rate(empty_rep, n=4), 0.5)

        short_rep = self.mod.synthesize_repetition_negative("Paris.", mode="sentence_loop", repeats=5)
        self.assertIn("Paris.", short_rep)

    def test_synthesize_marker_loop_contains_explanation_marker(self):
        rep = self.mod.synthesize_repetition_negative("ignored", mode="marker_loop", repeats=4)
        self.assertIn("### Explanation:", rep)
        self.assertIn("### Example:", rep)
        self.assertGreater(self.mod.compute_repetition_rate(rep, n=4), 0.5)

    def test_augment_rm_group_does_not_mutate_and_respects_max_k(self):
        orig_resps = ["Best answer about France.", "Okay answer.", "Weak answer."]
        orig_ranks = [0, 1, 2]
        resps_copy = list(orig_resps)
        ranks_copy = list(orig_ranks)

        out_r, out_k = self.mod.augment_rm_group_with_negatives(
            orig_resps, orig_ranks, max_k=6, neg_prob=1.0, rng=random.Random(42)
        )
        # Original lists must not be mutated
        self.assertEqual(orig_resps, resps_copy)
        self.assertEqual(orig_ranks, ranks_copy)
        # Appended 1 synthetic negative with strictly worst rank
        self.assertEqual(len(out_r), 4)
        self.assertEqual(len(out_k), 4)
        self.assertEqual(out_k[-1], 3)
        self.assertIn("Best answer about France.", out_r)

        # When already at max_k=6, must stay <= 6 and preserve best response
        six_r = [f"Response number {i} with distinct content." for i in range(6)]
        six_k = [0, 1, 2, 3, 4, 5]
        out_r6, out_k6 = self.mod.augment_rm_group_with_negatives(
            six_r, six_k, max_k=6, neg_prob=1.0, rng=random.Random(7)
        )
        self.assertEqual(len(out_r6), 6)
        self.assertIn(six_r[0], out_r6)
        self.assertEqual(max(out_k6), 6)

    def test_augment_rm_group_zero_prob_returns_copy(self):
        orig_r = ["Good answer.", "Bad answer."]
        orig_k = [0, 1]
        out_r, out_k = self.mod.augment_rm_group_with_negatives(
            orig_r, orig_k, max_k=6, neg_prob=0.0, rng=random.Random(42)
        )
        self.assertEqual(out_r, orig_r)
        self.assertEqual(out_k, orig_k)
        self.assertIsNot(out_r, orig_r)

    def test_augment_rm_group_default_rng_is_not_stuck_at_zero(self):
        orig_r = ["Paris is the capital of France.", "Berlin is a city."]
        orig_k = [0, 1]
        injected = sum(
            1
            for _ in range(80)
            if len(self.mod.augment_rm_group_with_negatives(orig_r, orig_k, max_k=6, neg_prob=0.25)[0]) == 3
        )
        self.assertGreater(injected, 0)
        self.assertLess(injected, 80)

    def test_augment_rm_group_randomizes_repeats_across_2_3_4(self):
        unit = "Paris is the capital city of France."
        orig_r = [unit, "Berlin is another European city."]
        orig_k = [0, 1]
        rng = random.Random(123)
        seen_counts = set()
        for _ in range(80):
            out_r, _ = self.mod.augment_rm_group_with_negatives(
                orig_r, orig_k, max_k=6, neg_prob=1.0, rng=rng
            )
            neg = out_r[-1]
            if unit in neg:
                seen_counts.add(neg.count(unit))
        self.assertEqual(seen_counts, {2, 3, 4})

    def test_compute_repetition_rate_bounds_and_short_text(self):
        self.assertEqual(self.mod.compute_repetition_rate("", n=4), 0.0)
        self.assertEqual(self.mod.compute_repetition_rate("a b c", n=4), 0.0)
        unique_text = "one two three four five six seven eight nine ten"
        self.assertEqual(self.mod.compute_repetition_rate(unique_text, n=4), 0.0)
        loop_text = " ".join(["the flag was designed by the government"] * 4)
        rate = self.mod.compute_repetition_rate(loop_text, n=4)
        self.assertGreater(rate, 0.65)
        self.assertLessEqual(rate, 1.0)

    def test_summarize_repetition_by_column(self):
        rows = [
            {"base_response": " ".join(["### Explanation: ### Example:"] * 6), "lc_ppo_ptx_response": "Short clean unique answer here."},
            {"base_response": " ".join(["repeat this exact phrase now"] * 5), "lc_ppo_ptx_response": "Another distinct concise response text."},
        ]
        summary = self.mod.summarize_repetition_by_column(rows, ["base_response", "lc_ppo_ptx_response", "missing_col"], n=4)
        self.assertIn("base_response", summary)
        self.assertIn("lc_ppo_ptx_response", summary)
        self.assertNotIn("missing_col", summary)
        self.assertGreater(summary["base_response"], 50.0)
        self.assertEqual(summary["lc_ppo_ptx_response"], 0.0)

    def test_eval_compute_all_metrics_includes_repetition_4gram_pct(self):
        try:
            import pandas as pd
            mod_eval = _load_module("eval_and_visualize.py", "eval_and_visualize_mod_rmv2")
        except ImportError as exc:
            self.skipTest(f"dependency missing in current interpreter: {exc}")
        df = pd.DataFrame({
            "id": [1, 2],
            "category": ["open_qa", "classification"],
            "query": ["q1", "q2"],
            "reference_response": ["Clean unique reference text one.", "Clean unique reference text two."],
            "base_response": [" ".join(["### Explanation: ### Example:"] * 5), " ".join(["### Explanation: ### Example:"] * 5)],
            "sft_response": ["Short clean answer one here.", "Short clean answer two here."],
            "ppo_pure_response": ["Short one.", "Short two."],
            "ppo_ptx_response": [" ".join(["This sentence repeats itself again."] * 4), "Clean distinct response text here."],
            "reward_ref": [-2.5, -2.6],
            "reward_base": [-2.2, -2.3],
            "reward_sft": [-2.8, -2.7],
            "reward_ppo_pure": [-3.0, -3.1],
            "reward_ppo_ptx": [-2.4, -2.5],
            "len_ref": [10, 10],
            "len_base": [40, 40],
            "len_sft": [10, 10],
            "len_ppo_pure": [5, 5],
            "len_ppo_ptx": [30, 10],
        })
        ppls = {"base": 16.0, "sft": 16.1, "ppo_pure": 18.0, "ppo_ptx": 16.05}
        metrics = mod_eval.compute_all_metrics(df, ppls)
        self.assertIn("repetition_4gram_pct", metrics)
        rep = metrics["repetition_4gram_pct"]
        self.assertGreater(rep["base"], 50.0)
        self.assertEqual(rep["sft"], 0.0)
        self.assertGreater(rep["ppo_ptx"], rep["sft"])

    def test_detect_ppo_adapter_dir_separates_baseline_and_rm_v2(self):
        import tempfile
        try:
            mod_eval = _load_module("eval_and_visualize.py", "eval_and_visualize_detect_rmv2")
        except ImportError as exc:
            self.skipTest(f"dependency missing in current interpreter: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_ptx = root / "tanbrando" / "rlhf-instructgpt-rs-ppo-ptx" / "ppo_ptx_final"
            rmv2_ptx = root / "tanbrando" / "rlhf-instructgpt-rs-ppo-ptx-w-rmv2" / "run_ppo_ptx_rm_v2" / "ppo_ptx_final"
            base_ptx.mkdir(parents=True)
            rmv2_ptx.mkdir(parents=True)
            (base_ptx / "adapter_config.json").write_text("{}", encoding="utf-8")
            (rmv2_ptx / "adapter_config.json").write_text("{}", encoding="utf-8")

            found_base = mod_eval.detect_ppo_adapter_dir("ppo_ptx", search_roots=[root])
            found_rmv2 = mod_eval.detect_ppo_adapter_dir("ppo_ptx_rm_v2", search_roots=[root])
            self.assertEqual(found_base, base_ptx)
            self.assertEqual(found_rmv2, rmv2_ptx)


if __name__ == "__main__":
    unittest.main()
