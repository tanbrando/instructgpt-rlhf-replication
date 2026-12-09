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


if __name__ == "__main__":
    unittest.main()
