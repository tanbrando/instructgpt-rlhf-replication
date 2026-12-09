import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import llm_judge as lj


class TestLLMJudgeProtocol(unittest.TestCase):
    """Kiểm thử giao thức Position-Swapping, parse JSON, resume JSONL & backoff (Q4)."""

    def test_resolve_swapped_verdicts_all_cases(self):
        self.assertEqual(lj.resolve_swapped_verdicts("A", "B"), ("M1", True))
        self.assertEqual(lj.resolve_swapped_verdicts("B", "A"), ("M2", True))
        # Bất đồng vị trí (position bias) phải ép về TIE và consistent=False
        self.assertEqual(lj.resolve_swapped_verdicts("A", "A"), ("TIE", False))
        self.assertEqual(lj.resolve_swapped_verdicts("B", "B"), ("TIE", False))
        self.assertEqual(lj.resolve_swapped_verdicts("A", "TIE"), ("TIE", False))
        self.assertEqual(lj.resolve_swapped_verdicts("TIE", "B"), ("TIE", False))
        self.assertEqual(lj.resolve_swapped_verdicts("TIE", "TIE"), ("TIE", True))

    def test_parse_judge_verdict_handles_json_fences_and_errors(self):
        self.assertEqual(lj.parse_judge_verdict('{"winner": "A", "reason": "better"}'), ("A", "better", True))
        self.assertEqual(lj.parse_judge_verdict('```json\n{"winner": "b", "reason": "clear"}\n```'), ("B", "clear", True))
        w, _, ok = lj.parse_judge_verdict("not valid json")
        self.assertEqual(w, "TIE")
        self.assertFalse(ok)

    def test_run_llm_judge_swaps_positions_resumes_and_exports(self):
        df = pd.DataFrame({
            "id": [f"s{i}" for i in range(6)],
            "category": ["open_qa", "open_qa", "closed_qa", "closed_qa", "summarization", "summarization"],
            "query": [f"Question {i}" for i in range(6)],
            "base_response": ["BASE_BAD" for _ in range(6)],
            "sft_response": ["SFT_OK" for _ in range(6)],
            "ppo_pure_response": ["PURE_SHORT" for _ in range(6)],
            "ppo_ptx_response": ["PTX_GOOD" for _ in range(6)],
            "lc_ppo_ptx_response": ["LC_GOOD" for _ in range(6)],
        })

        calls = []
        def _fake_judge(prompt, ra, rb):
            calls.append((ra, rb))
            if ("LC_GOOD" in ra and "PTX_GOOD" in rb) or ("PTX_GOOD" in ra and "LC_GOOD" in rb):
                # Giả lập bất đồng vị trí luôn chọn A để kiểm chứng thành TIE
                return "A", "pos_bias", True
            # Luôn chấm PTX_GOOD và LC_GOOD thắng bất kể nằm ở vị trí A hay B
            if "PTX_GOOD" in ra and "PTX_GOOD" not in rb:
                return "A", "ptx_better", True
            if "PTX_GOOD" in rb and "PTX_GOOD" not in ra:
                return "B", "ptx_better", True
            return "A", "default", True

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_path = tmp_dir / "llm_judge_results.jsonl"
            # Pre-seed 1 bản ghi đã chấm sẵn để kiểm tra tính năng resume
            preseeded = {
                "pair_name": "PPO-ptx vs Base",
                "m1_key": "ppo_ptx",
                "m2_key": "base",
                "id": "s0",
                "category": "open_qa",
                "verdict_ab": "A",
                "verdict_ba": "B",
                "final_outcome": "M1",
                "position_consistent": True,
                "parse_ok": True,
                "reason_ab": "cached",
                "reason_ba": "cached",
            }
            jsonl_path.write_text(json.dumps(preseeded) + "\n", encoding="utf-8")

            summary = lj.run_llm_judge(
                df=df,
                judge_fn=_fake_judge,
                out_jsonl=jsonl_path,
                out_dir=tmp_dir,
                max_samples=6,
                seed=42,
            )

            # 5 pairs * 6 samples = 30 records; trừ 1 pre-seeded => đúng 29 cặp * 2 lượt = 58 API calls
            self.assertEqual(len(calls), 58)
            self.assertEqual(summary["pairs"]["PPO-ptx vs Base"]["win_rate_pct"], 100.0)
            self.assertEqual(summary["pairs"]["PPO-ptx vs SFT"]["win_rate_pct"], 100.0)
            self.assertEqual(summary["pairs"]["LC-PPO-ptx vs PPO-ptx"]["tie_rate_pct"], 100.0)
            self.assertEqual(summary["pairs"]["LC-PPO-ptx vs PPO-ptx"]["position_consistency_pct"], 0.0)

            for fpath in (
                jsonl_path,
                tmp_dir / "llm_judge_summary.json",
                tmp_dir / "llm_judge_report.md",
                tmp_dir / "figures" / "fig7_llm_judge_win_rates.png",
            ):
                self.assertTrue(fpath.exists() and fpath.stat().st_size > 0, f"Thiếu/rỗng: {fpath}")

    def test_parse_api_keys_and_rotation_on_429(self):
        parsed = lj.parse_api_keys(" k1, 'k2' ;\nk3\n your_gemini_api_key_here , k1 ")
        self.assertEqual(parsed, ["k1", "k2", "k3"])

        client = lj.GeminiJudgeClient(api_keys=["key1", "key2"], max_retries=2, base_delay=0.0)
        client._genai_clients = [None, None]
        called_keys = []

        def _fake_call(key_idx, user_prompt):
            called_keys.append(key_idx)
            if key_idx == 0:
                raise RuntimeError("HTTP 429: Quota exceeded per day limit: 20 free_tier_requests")
            return '{"winner": "A", "reason": "rotated"}'

        client._call_once_with_key = _fake_call  # type: ignore[method-assign]
        w, reason, ok = client("prompt", "resp_a", "resp_b")
        self.assertEqual((w, reason, ok), ("A", "rotated", True))
        self.assertEqual(called_keys, [0, 1])
        self.assertEqual(client._exhausted_indices, {0})

        # Lần gọi tiếp theo không chạm key 0 đã hết quota nữa, dùng thẳng key 1
        w2, _, ok2 = client("prompt", "resp_a", "resp_b")
        self.assertEqual((w2, ok2), ("A", True))
        self.assertEqual(called_keys[-1], 1)


if __name__ == "__main__":
    unittest.main()
