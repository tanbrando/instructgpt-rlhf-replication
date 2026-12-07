#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Soft Band Length Penalty (LC-PPO-ptx — Work Package N1).
Kiểm chứng toàn bộ công thức biên [30, 90], trần phạt 0.75, tương thích ngược
enabled=False, tên biến thể, và các cờ CLI trong src/train_ppo_ptx.py (chạy trên CPU).
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"


def _load_ppo_module():
    path = SRC_DIR / "train_ppo_ptx.py"
    spec = importlib.util.spec_from_file_location("train_ppo_ptx_lc_mod", str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod_ppo = _load_ppo_module()


class TestSoftBandLengthPenalty(unittest.TestCase):
    def test_boundary_values_default_protocol(self):
        """Kiểm chứng các điểm biên chuẩn: 0, 10, 30, 60, 90, 120, 512 token."""
        expected = {
            0: 0.45,     # 0.015 * (30 - 0) = 0.45
            10: 0.30,    # 0.015 * (30 - 10) = 0.30
            30: 0.0,     # cận dưới dải hợp lệ
            60: 0.0,     # giữa dải hợp lệ
            90: 0.0,     # cận trên dải hợp lệ
            120: 0.30,   # 0.010 * (120 - 90) = 0.30
            512: 0.75,   # 0.010 * (512 - 90) = 4.22 -> chặn trần P_max = 0.75
        }
        for length, target_penalty in expected.items():
            with self.subTest(length=length):
                actual = mod_ppo.compute_soft_band_length_penalty(length)
                self.assertAlmostEqual(actual, target_penalty, places=6)

    def test_short_penalty_cap_and_negative_length_guard(self):
        """Kiểm tra chặn trần phía ngắn khi short_coef lớn và bảo vệ độ dài âm."""
        self.assertAlmostEqual(
            mod_ppo.compute_soft_band_length_penalty(-5),
            0.45,
            places=6,
        )
        self.assertAlmostEqual(
            mod_ppo.compute_soft_band_length_penalty(0, short_coef=0.05, max_penalty=0.75),
            0.75,
            places=6,
        )

    def test_invalid_band_raises_value_error(self):
        with self.assertRaises(ValueError):
            mod_ppo.compute_soft_band_length_penalty(50, min_len=100, max_len=30)

    def test_apply_reward_backward_compatible_when_disabled(self):
        """Khi enabled=False, kết quả phải khớp 100% baseline (raw_reward - reward_bias)."""
        raw_reward = -2.4071
        bias = -2.7095
        expected = raw_reward - bias
        for length in (0, 10, 30, 60, 90, 120, 512):
            with self.subTest(length=length):
                actual = mod_ppo.apply_length_controlled_reward(
                    raw_reward=raw_reward,
                    length=length,
                    reward_bias=bias,
                    enabled=False,
                )
                self.assertAlmostEqual(actual, expected, places=6)

    def test_apply_reward_when_enabled(self):
        """Khi enabled=True: trong dải [30, 90] giữ nguyên reward; ngoài dải trừ đúng penalty."""
        raw_reward = -2.4071
        bias = -2.7095
        centered = raw_reward - bias

        # Trong dải hợp lệ -> không phạt
        self.assertAlmostEqual(
            mod_ppo.apply_length_controlled_reward(raw_reward, 60, reward_bias=bias, enabled=True),
            centered,
            places=6,
        )
        # Quá ngắn (10 token) -> trừ 0.30
        self.assertAlmostEqual(
            mod_ppo.apply_length_controlled_reward(raw_reward, 10, reward_bias=bias, enabled=True),
            centered - 0.30,
            places=6,
        )
        # Quá dài (512 token) -> trừ trần 0.75
        self.assertAlmostEqual(
            mod_ppo.apply_length_controlled_reward(raw_reward, 512, reward_bias=bias, enabled=True),
            centered - 0.75,
            places=6,
        )

    def test_resolve_variant_name_with_and_without_length_control(self):
        self.assertEqual(mod_ppo.resolve_variant_name(0.0), "ppo_pure")
        self.assertEqual(mod_ppo.resolve_variant_name(0.05), "ppo_ptx")
        self.assertEqual(mod_ppo.resolve_variant_name(0.0, length_control=True), "lc_ppo_pure")
        self.assertEqual(mod_ppo.resolve_variant_name(0.05, length_control=True), "lc_ppo_ptx")

    def test_cli_defaults_preserve_baseline(self):
        """Kiểm tra mặc định --length-control=False và tham số mặc định khớp extended-protocol.md."""
        with mock.patch.object(sys, "argv", ["train_ppo_ptx.py"]):
            args = mod_ppo.parse_args()
        self.assertFalse(args.length_control)
        self.assertEqual(args.lc_min_len, 30)
        self.assertEqual(args.lc_max_len, 90)
        self.assertAlmostEqual(args.lc_short_coef, 0.015, places=6)
        self.assertAlmostEqual(args.lc_long_coef, 0.010, places=6)
        self.assertAlmostEqual(args.lc_max_penalty, 0.75, places=6)

    def test_cli_flags_override_when_enabled(self):
        argv = [
            "train_ppo_ptx.py",
            "--ptx-coef", "0.05",
            "--length-control",
            "--lc-min-len", "25",
            "--lc-max-len", "95",
            "--lc-short-coef", "0.02",
            "--lc-long-coef", "0.012",
            "--lc-max-penalty", "0.8",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = mod_ppo.parse_args()
        self.assertTrue(args.length_control)
        self.assertAlmostEqual(args.ptx_coef, 0.05, places=6)
        self.assertEqual(args.lc_min_len, 25)
        self.assertEqual(args.lc_max_len, 95)
        self.assertAlmostEqual(args.lc_short_coef, 0.02, places=6)
        self.assertAlmostEqual(args.lc_long_coef, 0.012, places=6)
        self.assertAlmostEqual(args.lc_max_penalty, 0.8, places=6)


if __name__ == "__main__":
    unittest.main()
