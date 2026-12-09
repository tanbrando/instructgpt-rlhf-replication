#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local Automated Verification Suite for InstructGPT RLHF Baseline Pipeline (CPU — No GPU Required).
Kiểm thử toàn bộ logic thuần Python của:
  - src/train_ppo_ptx.py: Prompt template & cắt prompt head+tail (khớp 01_train_sft), encode_for_rm (khớp 02_train_rm),
    split_ptx_texts_zero_leakage, Kaggle Input auto-detectors (DATA_DIR, SFT, RM), checkpoint rotation,
    toán PPO tự cài đặt (GAE, reward theo token, clipped loss, adaptive KL, ghép batch rollout).
  - src/eval_and_visualize.py: Auto-detect (DATA_DIR, SFT, RM, PPO Pure vs PPO-ptx không nhầm lẫn),
    win_tie_lose (6 cặp gồm PPO-ptx vs PPO), alignment_tax_analysis, perplexity, case studies,
    và xuất đủ 8 file báo cáo (CSV, JSON, MD, 5 PNG 300 DPI).
"""

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"


def _load_module(filename: str, mod_name: str):
    path = SRC_DIR / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod_ppo = _load_module("train_ppo_ptx.py", "train_ppo_ptx_mod")
mod_eval = _load_module("eval_and_visualize.py", "eval_and_visualize_mod")


class _FakeTokenizer:
    def __init__(self, padding_side: str = "left"):
        self.padding_side = padding_side
        self.eos_token_id = 0
        self.pad_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False):
        return [10 + (i % 90) for i, _ in enumerate(text.split())]


class TestModule3PureKaggle(unittest.TestCase):
    def test_prompt_template_matches_01_sft(self):
        prompt = mod_ppo.format_instruction_prompt("Summarize this.", "Hello world.")
        self.assertIn("appropriately completes the request.\n### Instruction:\nSummarize this.\n### Input:\nHello world.\n### Response:\n", prompt)

    def test_resolve_variant_name(self):
        self.assertEqual(mod_ppo.resolve_variant_name(0.0), "ppo_pure")
        self.assertEqual(mod_ppo.resolve_variant_name(0.05), "ppo_ptx")

    def test_encode_for_rm_matches_02_rm(self):
        tok = _FakeTokenizer()
        long_prompt = " ".join(f"p{i}" for i in range(400)) + " ### Response:"
        long_resp = " ".join(f"r{i}" for i in range(300))
        ids = mod_ppo.encode_for_rm(tok, long_prompt, long_resp, max_len=512, prompt_limit=320)
        self.assertEqual(len(ids), 512)
        self.assertEqual(ids[-1], tok.eos_token_id)  # Luôn gắn EOS cuối chuỗi
        # 320 token đầu của ids phải là 320 token CUỐI của prompt
        raw_p = tok.encode(long_prompt)
        self.assertEqual(ids[:320], raw_p[-320:])

    def test_split_ptx_zero_leakage(self):
        passages = [f"passage_{i}" for i in range(2000)]
        train_p, eval_p = mod_ppo.split_ptx_texts_zero_leakage(passages, n_eval_holdout=200)
        self.assertEqual(len(train_p), 1800)
        self.assertEqual(len(eval_p), 200)
        self.assertTrue(set(train_p).isdisjoint(set(eval_p)))

    def test_temporary_padding_side_restores(self):
        tok = _FakeTokenizer("left")
        with mod_ppo.temporary_padding_side(tok, "right"):
            self.assertEqual(tok.padding_side, "right")
        self.assertEqual(tok.padding_side, "left")

    def test_encode_prompt_ids_keeps_response_tail_like_01(self):
        tok = _FakeTokenizer()
        long_prompt = " ".join(f"w{i}" for i in range(500))
        raw = tok.encode(long_prompt)
        for mod in (mod_ppo, mod_eval):
            ids = mod.encode_prompt_ids(tok, long_prompt, max_prompt=384, tail_keep=10)
            self.assertEqual(len(ids), 384)
            self.assertEqual(ids[:374], raw[:374])
            self.assertEqual(ids[-10:], raw[-10:])  # 10 token cuối ("### Response:\n") được giữ nguyên
            short = mod.encode_prompt_ids(tok, "a b c")
            self.assertEqual(short, tok.encode("a b c"))

    def test_truncate_response_at_eos_when_pad_equals_eos(self):
        # 01 đặt pad_token = eos_token (id 0): mọi token sau EOS đầu tiên là pad và phải bị cắt
        self.assertEqual(mod_ppo.truncate_response_at_eos([5, 6, 0, 0, 0], 0), [5, 6, 0])
        self.assertEqual(mod_ppo.truncate_response_at_eos([5, 6, 7], 0), [5, 6, 7])
        self.assertEqual(mod_ppo.truncate_response_at_eos([], 0), [0])

    def test_clean_response_text_matches_01_stop_markers(self):
        self.assertEqual(mod_eval.clean_response_text("Paris.\n### Instruction:\nNext"), "Paris.")
        self.assertEqual(mod_eval.clean_response_text("  Answer  "), "Answer")

    def test_adaptive_kl_controller(self):
        ctl = mod_ppo.AdaptiveKLController(0.05, target=6.0, horizon=10000)
        ctl.update(current_kl=12.0, n_steps=16)  # KL quá lớn -> tăng beta (sai số bị kẹp ở +0.2)
        self.assertAlmostEqual(ctl.value, 0.05 * (1 + 0.2 * 16 / 10000))
        ctl2 = mod_ppo.AdaptiveKLController(0.05, target=6.0, horizon=10000)
        ctl2.update(current_kl=0.0, n_steps=16)  # KL quá nhỏ -> giảm beta
        self.assertLess(ctl2.value, 0.05)


try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "cần torch")
class TestPPOMath(unittest.TestCase):
    def test_gae_matches_reference_loop_and_ignores_padding(self):
        import torch

        gamma, lam = 1.0, 0.95
        values = torch.tensor([[0.5, 0.2, -0.1, 9.0], [0.3, 0.1, 0.4, 0.2]])
        rewards = torch.tensor([[0.0, -0.01, 1.0, 7.0], [0.1, 0.0, 0.0, -0.5]])
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])  # hàng 0: token cuối là pad

        def ref_adv(v, r, n):
            adv, last = [0.0] * n, 0.0
            for t in reversed(range(n)):
                nv = v[t + 1] if t + 1 < n else 0.0
                last = r[t] + gamma * nv - v[t] + gamma * lam * last
                adv[t] = last
            return adv

        raw0 = ref_adv(values[0, :3].tolist(), rewards[0, :3].tolist(), 3)
        raw1 = ref_adv(values[1].tolist(), rewards[1].tolist(), 4)
        adv, ret = mod_ppo.compute_gae(values, rewards, mask, gamma=gamma, lam=lam)
        # returns = advantage (chưa whiten) + value, và vùng pad không rò vào token hợp lệ
        for t in range(3):
            self.assertAlmostEqual(ret[0, t].item(), raw0[t] + values[0, t].item(), places=5)
        for t in range(4):
            self.assertAlmostEqual(ret[1, t].item(), raw1[t] + values[1, t].item(), places=5)
        self.assertEqual(adv[0, 3].item(), 0.0)
        valid = adv[mask.bool()]
        self.assertAlmostEqual(valid.mean().item(), 0.0, places=5)

    def test_token_rewards_put_score_on_last_valid_token(self):
        import torch

        lp = torch.tensor([[-1.0, -2.0, -3.0], [-1.0, -1.0, -1.0]])
        ref = torch.tensor([[-1.5, -2.0, -3.0], [-1.0, -1.0, -1.0]])
        mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
        rewards, kl = mod_ppo.compute_token_rewards(torch.tensor([2.0, -1.0]), lp, ref, mask, kl_coef=0.1)
        self.assertAlmostEqual(rewards[0, 0].item(), -0.1 * 0.5, places=6)
        self.assertAlmostEqual(rewards[0, 1].item(), 2.0, places=6)
        self.assertEqual(rewards[0, 2].item(), 0.0)
        self.assertAlmostEqual(rewards[1, 2].item(), -1.0, places=6)

    def test_ppo_loss_zero_policy_grad_term_when_ratio_one(self):
        import torch

        lp = torch.tensor([[-1.0, -2.0]])
        adv = torch.tensor([[1.0, -1.0]])
        v = torch.tensor([[0.5, 0.5]])
        loss, st = mod_ppo.ppo_loss(lp, lp, v, v, adv, v, torch.ones_like(lp))
        self.assertAlmostEqual(st["pg_loss"], 0.0, places=6)
        self.assertAlmostEqual(st["vf_loss"], 0.0, places=6)
        self.assertEqual(st["clipfrac"], 0.0)

    def test_build_rollout_batch_positions_match_left_padding(self):
        batch = mod_ppo.build_rollout_batch([[7, 8], [9]], [[5, 0], [6, 4, 0]], pad_token_id=0, device="cpu")
        self.assertEqual(batch["query_len"], 2)
        self.assertEqual(batch["input_ids"].tolist(), [[7, 8, 5, 0, 0], [0, 9, 6, 4, 0]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1, 0], [0, 1, 1, 1, 1]])
        self.assertEqual(batch["position_ids"][1].tolist()[1:], [0, 1, 2, 3])
        self.assertEqual(batch["response_mask"].tolist(), [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])


class TestModule3CheckpointsAndDetectors(unittest.TestCase):
    def test_rotate_checkpoints_keeps_last_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for step in (50, 100, 150, 200):
                d = tmp_path / f"ppo_ptx_checkpoint_step_{step}"
                d.mkdir()
                (d / "dummy.txt").write_text("ok", encoding="utf-8")

            removed = mod_ppo.rotate_checkpoints(tmp_path, prefix="ppo_ptx_checkpoint_step_", keep_last=2)
            self.assertEqual(len(removed), 2)
            remaining = sorted(p.name for p in tmp_path.iterdir() if p.is_dir())
            self.assertEqual(remaining, ["ppo_ptx_checkpoint_step_150", "ppo_ptx_checkpoint_step_200"])

    def test_auto_detect_kaggle_datasets_01_and_02(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Dataset 00: prepared_instructgpt
            data_dir = root / "dataset-instructgpt" / "prepared_instructgpt"
            (data_dir / "ppo").mkdir(parents=True)
            (data_dir / "ptx_dataset").mkdir(parents=True)
            (data_dir / "tests").mkdir(parents=True)
            (data_dir / "ppo" / "train.parquet").write_bytes(b"mock")
            (data_dir / "ptx_dataset" / "train.parquet").write_bytes(b"mock")
            (data_dir / "tests" / "test.parquet").write_bytes(b"mock")

            # Dataset 01: sft-output/instructgpt_sft_experiment/checkpoints/best_lora_adapter
            sft_dir = root / "sft-output" / "instructgpt_sft_experiment" / "checkpoints" / "best_lora_adapter"
            sft_dir.mkdir(parents=True)
            (sft_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            # Dataset 02: rm-output/oasst1_pythia_rm/{best_rm_adapter, reward_head.safetensors}
            rm_dir = root / "rm-output" / "oasst1_pythia_rm"
            (rm_dir / "best_rm_adapter").mkdir(parents=True)
            (rm_dir / "best_rm_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
            (rm_dir / "reward_head.safetensors").write_bytes(b"mock")

            self.assertEqual(mod_ppo.detect_prepared_data_dir(search_roots=[root]), data_dir)
            self.assertEqual(mod_ppo.detect_sft_adapter_dir(search_roots=[root]), sft_dir)
            self.assertEqual(mod_ppo.detect_rm_dir(search_roots=[root]), rm_dir)


class TestModule4MetricsAndVisualization(unittest.TestCase):
    def _build_synthetic_df(self, n: int = 50, include_ppo_pure: bool = True) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        categories = ["Open QA", "Brainstorming", "Summarization", "Classification", "Safety / False Premise"]
        ids = [f"sample_{i:03d}" for i in range(n)]
        cats = [categories[i % len(categories)] for i in range(n)]
        queries = [mod_eval.format_instruction_prompt(f"Perform {cats[i]} task #{i}.", f"Context {i}.") for i in range(n)]
        refs = [f"Clear and concise human reference answer for sample {i}." for i in range(n)]
        bases = [f"Base output fragment {i} without strong alignment" for i in range(n)]
        sfts = [f"SFT baseline structured response for sample {i}." for i in range(n)]
        ppo_pures = [f"PPO pure aligned answer for sample {i}." for i in range(n)] if include_ppo_pure else None
        ppo_ptxs = [
            f"Unfinished high-reward response cut off mid-sentence {i}" if i % 7 == 0
            else f"PPO-ptx helpful, truthful, and complete response for {cats[i]} sample {i}."
            for i in range(n)
        ]

        len_ref = rng.integers(20, 65, size=n).tolist()
        len_base = rng.integers(15, 80, size=n).tolist()
        len_sft = rng.integers(25, 75, size=n).tolist()
        len_ppo_pure = rng.integers(30, 90, size=n).tolist() if include_ppo_pure else None
        len_ppo_ptx = rng.integers(28, 85, size=n).tolist()

        r_ref = rng.normal(-4.50, 0.45, size=n)
        r_base = rng.normal(-5.60, 0.55, size=n)
        r_sft = rng.normal(-4.65, 0.45, size=n) + 0.005 * np.array(len_sft)
        r_ppo_pure = (rng.normal(-4.05, 0.45, size=n) + 0.006 * np.array(len_ppo_pure)) if include_ppo_pure else None
        r_ppo_ptx = rng.normal(-3.95, 0.45, size=n) + 0.004 * np.array(len_ppo_ptx)
        r_ppo_ptx[0] = r_sft[0] + 9.0

        return mod_eval.build_benchmark_dataframe(
            ids=ids, categories=cats, queries=queries, reference_responses=refs,
            base_responses=bases, sft_responses=sfts, ppo_pure_responses=ppo_pures, ppo_ptx_responses=ppo_ptxs,
            rewards={"ref": r_ref.tolist(), "base": r_base.tolist(), "sft": r_sft.tolist(),
                     "ppo_pure": r_ppo_pure.tolist() if r_ppo_pure is not None else None, "ppo_ptx": r_ppo_ptx.tolist()},
            token_lengths={"ref": len_ref, "base": len_base, "sft": len_sft, "ppo_pure": len_ppo_pure, "ppo_ptx": len_ppo_ptx},
        )

    def test_win_tie_lose_and_perplexity(self):
        res = mod_eval.compute_win_tie_lose([1.0, 2.00005, 0.5, 3.0], [0.5, 2.00000, 1.0, 3.0], eps=1e-4)
        self.assertEqual((res["win"], res["tie"], res["lose"]), (1, 2, 1))
        self.assertAlmostEqual(mod_eval.compute_perplexity_from_nll(250.0, 100), math.exp(2.5), places=6)

    def test_detect_ppo_pure_vs_ppo_ptx_no_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pure_dir = root / "nb_pure" / "ppo_pure_final"
            ptx_dir = root / "nb_ptx" / "ppo_ptx_final"
            pure_dir.mkdir(parents=True)
            ptx_dir.mkdir(parents=True)
            (pure_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (ptx_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            self.assertEqual(mod_eval.detect_ppo_adapter_dir("ppo_pure", search_roots=[root]), pure_dir)
            self.assertEqual(mod_eval.detect_ppo_adapter_dir("ppo_ptx", search_roots=[root]), ptx_dir)

    def test_detect_ppo_prefers_final_over_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nb-pure-output"
            dirs = {name: root / name for name in ("ppo_pure_checkpoint_step_50", "ppo_pure_checkpoint_step_200", "ppo_pure_final")}
            for d in dirs.values():
                d.mkdir(parents=True)
                (d / "adapter_config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(mod_eval.detect_ppo_adapter_dir("ppo_pure", search_roots=[root]), dirs["ppo_pure_final"])
            import shutil
            shutil.rmtree(dirs["ppo_pure_final"])
            self.assertEqual(mod_eval.detect_ppo_adapter_dir("ppo_pure", search_roots=[root]), dirs["ppo_pure_checkpoint_step_200"])

    def test_detect_extended_gamma_and_lc_no_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["ppo_pure_final", "ppo_ptx_final", "ppo_ptx_g001", "ppo_ptx_g020", "ppo_ptx_g050", "lc_ppo_ptx_final"]
            dirs = {}
            for nm in names:
                d = root / nm
                d.mkdir(parents=True)
                (d / "adapter_config.json").write_text("{}", encoding="utf-8")
                dirs[nm] = d

            self.assertEqual(mod_eval.detect_ppo_adapter_dir("ppo_ptx", search_roots=[root]), dirs["ppo_ptx_final"])
            self.assertEqual(mod_eval.detect_ppo_adapter_dir("ppo_ptx_g001", search_roots=[root]), dirs["ppo_ptx_g001"])
            self.assertEqual(mod_eval.detect_ppo_adapter_dir("ppo_ptx_g020", search_roots=[root]), dirs["ppo_ptx_g020"])
            self.assertEqual(mod_eval.detect_ppo_adapter_dir("ppo_ptx_g050", search_roots=[root]), dirs["ppo_ptx_g050"])
            self.assertEqual(mod_eval.detect_ppo_adapter_dir("lc_ppo_ptx", search_roots=[root]), dirs["lc_ppo_ptx_final"])

    def test_extended_gamma_sweep_summary_and_pareto_export(self):
        df = self._build_synthetic_df(n=20, include_ppo_pure=True)
        rng = np.random.default_rng(7)
        extra_resps = {
            "ppo_ptx_g001": ["G001 resp." for _ in range(20)],
            "ppo_ptx_g020": ["G020 resp." for _ in range(20)],
            "ppo_ptx_g050": ["G050 resp." for _ in range(20)],
            "lc_ppo_ptx": ["LC resp." for _ in range(20)],
        }
        df_ext = mod_eval.build_benchmark_dataframe(
            ids=df["id"].tolist(), categories=df["category"].tolist(), queries=df["query"].tolist(),
            reference_responses=df["reference_response"].tolist(),
            base_responses=df["base_response"].tolist(), sft_responses=df["sft_response"].tolist(),
            ppo_pure_responses=df["ppo_pure_response"].tolist(), ppo_ptx_responses=df["ppo_ptx_response"].tolist(),
            rewards={
                "ref": df["reward_ref"].tolist(), "base": df["reward_base"].tolist(),
                "sft": df["reward_sft"].tolist(), "ppo_pure": df["reward_ppo_pure"].tolist(),
                "ppo_ptx": df["reward_ppo_ptx"].tolist(),
                "ppo_ptx_g001": (rng.normal(-2.8, 0.4, 20)).tolist(),
                "ppo_ptx_g020": (rng.normal(-3.1, 0.4, 20)).tolist(),
                "ppo_ptx_g050": (rng.normal(-3.3, 0.4, 20)).tolist(),
                "lc_ppo_ptx": (rng.normal(-2.6, 0.4, 20)).tolist(),
            },
            token_lengths={
                "ref": df["len_ref"].tolist(), "base": df["len_base"].tolist(),
                "sft": df["len_sft"].tolist(), "ppo_pure": df["len_ppo_pure"].tolist(),
                "ppo_ptx": df["len_ppo_ptx"].tolist(),
                "ppo_ptx_g001": [52] * 20, "ppo_ptx_g020": [48] * 20, "ppo_ptx_g050": [46] * 20, "lc_ppo_ptx": [55] * 20,
            },
            extra_responses=extra_resps,
        )
        perplexities = {
            "base": 11.4, "sft": 12.1, "ppo_pure": 16.8,
            "ppo_ptx_g001": 14.5, "ppo_ptx": 12.5, "ppo_ptx_g020": 11.9, "ppo_ptx_g050": 11.6,
            "lc_ppo_ptx": 12.2,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "eval_unified"
            metrics = mod_eval.run_analytics_and_export(df_ext, perplexities, out_dir)
            self.assertIn("ppo_ptx_g001", metrics["mean_reward"])
            self.assertIn("lc_ppo_ptx", metrics["wikitext_perplexity"])
            self.assertIn("LC-PPO-ptx vs PPO-ptx", metrics["win_tie_lose"])

            gs_file = out_dir / "gamma_sweep_summary.json"
            fig6_file = out_dir / "fig6_gamma_pareto_curve.png"
            self.assertTrue(gs_file.exists() and gs_file.stat().st_size > 0)
            self.assertTrue(fig6_file.exists() and fig6_file.stat().st_size > 0)
            gs_data = json.loads(gs_file.read_text(encoding="utf-8"))
            self.assertEqual([p["gamma"] for p in gs_data["gamma_sweep_points"]], [0.0, 0.01, 0.05, 0.2, 0.5])
            self.assertIsNotNone(gs_data["lc_ppo_ptx_point"])
            for pt in gs_data["gamma_sweep_points"] + [gs_data["lc_ppo_ptx_point"]]:
                self.assertIsNotNone(pt["win_rate_vs_sft_pct"], f"Missing win_rate_vs_sft_pct for {pt['model_key']}")
                self.assertIsNotNone(pt["win_rate_vs_base_pct"], f"Missing win_rate_vs_base_pct for {pt['model_key']}")
                self.assertGreaterEqual(pt["win_rate_vs_sft_pct"], 0.0)
                self.assertLessEqual(pt["win_rate_vs_sft_pct"], 100.0)

    def test_full_8_artifacts_export(self):
        df = self._build_synthetic_df(n=50, include_ppo_pure=True)
        perplexities = {"base": 11.40, "sft": 12.10, "ppo_pure": 16.85, "ppo_ptx": 12.45}
        pure_logs = [{"step": s, "reward_mean": -4.6 + 0.1 * s, "kl": 0.4 * s, "ptx_loss": 0.0} for s in range(1, 6)]
        ptx_logs = [{"step": s, "reward_mean": -4.5 + 0.11 * s, "kl": 0.25 * s, "ptx_loss": 0.2 - 0.01 * s} for s in range(1, 6)]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "evaluation_outputs"
            metrics = mod_eval.run_analytics_and_export(
                df, perplexities, out_dir, pure_log_rows=pure_logs, ptx_log_rows=ptx_logs
            )
            expected = [
                "benchmark_full_300.csv", "metrics_summary.json", "qualitative_case_studies.md",
                "fig1_reward_distribution.png", "fig2_win_rate_bar.png", "fig3_alignment_tax_tradeoff.png",
                "fig4_length_vs_reward.png", "fig5_training_dynamics_ablation.png",
            ]
            for fname in expected:
                fp = out_dir / fname
                self.assertTrue(fp.exists() and fp.stat().st_size > 0, f"Thiếu/rỗng: {fname}")

            self.assertIn("PPO-ptx vs PPO", metrics["win_tie_lose"])
            self.assertGreater(metrics["alignment_tax_analysis"]["tax_recovery_pct"], 80.0)
            selected = mod_eval.select_qualitative_case_studies(df, top_k=5)
            self.assertEqual(selected["category"].nunique(), 5)
            self.assertTrue(selected["finished"].all())

    def test_graceful_export_when_ppo_pure_skipped(self):
        df = self._build_synthetic_df(n=25, include_ppo_pure=False)
        perplexities = {"base": 11.4, "sft": 12.1, "ppo_pure": None, "ppo_ptx": 12.4}
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "evaluation_outputs_no_pure"
            metrics = mod_eval.run_analytics_and_export(df, perplexities, out_dir)
            self.assertIsNone(metrics["mean_reward"]["ppo_pure"])
            self.assertNotIn("PPO-ptx vs PPO", metrics["win_tie_lose"])
            self.assertTrue((out_dir / "fig3_alignment_tax_tradeoff.png").exists())


class TestEnvironmentDiagnosis(unittest.TestCase):
    """Phát hiện kernel hỏng kiểu lỗi Kaggle `module 'torch' has no attribute '_utils'`."""

    class _Mod:
        def __init__(self, version, with_utils=True):
            self.__version__ = version
            if with_utils:
                self._utils = object()

    def test_detects_torch_reimported_without_utils(self):
        for mod in (mod_ppo, mod_eval):
            msg = mod.diagnose_loaded_modules({"torch": self._Mod("2.11.0+cu130", with_utils=False)}, {"torch": "2.11.0+cu130"})
            self.assertIsNotNone(msg)
            self.assertIn("_utils", msg)

    def test_detects_version_changed_on_disk(self):
        msg = mod_ppo.diagnose_loaded_modules(
            {"torch": self._Mod("2.11.0+cu130"), "transformers": self._Mod("5.20.2")},
            {"torch": "2.11.0", "transformers": "4.55.4"},
        )
        self.assertIsNotNone(msg)
        self.assertIn("transformers", msg)

    def test_healthy_state_returns_none(self):
        self.assertIsNone(mod_ppo.diagnose_loaded_modules({}, {"torch": "2.11.0"}))
        self.assertIsNone(mod_ppo.diagnose_loaded_modules(
            {"torch": self._Mod("2.11.0+cu130"), "peft": self._Mod("0.21.2")},
            {"torch": "2.11.0+cu130", "peft": "0.21.2"},
        ))

    def test_setup_runs_once_per_kernel(self):
        mod_ppo._ENV_READY, saved = True, mod_ppo._ENV_INFO
        mod_ppo._ENV_INFO = {"cached": True}
        try:
            self.assertEqual(mod_ppo.setup_runtime_environment(require_gpu=True), {"cached": True})
        finally:
            mod_ppo._ENV_READY, mod_ppo._ENV_INFO = False, saved


if __name__ == "__main__":
    unittest.main()
