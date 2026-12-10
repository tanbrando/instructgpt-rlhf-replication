#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module 4: InstructGPT Evaluation, Alignment Tax & PPO Pure vs PPO-ptx Ablation
          (04_eval_and_visualize.py)
Project: Reproducing "Training language models to follow instructions with human feedback"
         (InstructGPT — Ouyang et al., 2022)
Hardware Target: Kaggle Notebooks — 1x GPU T4 (16GB VRAM)
Base Backbone: EleutherAI/pythia-1.4b, FP16 (giống cách 01 đánh giá SFT và 02 chấm RM) + peft.
Thư viện: bản mặc định của Kaggle (torch 2.x + transformers 5.x + peft), không ghim / hạ phiên bản.

Synchronized 100% with:
  - Notebook 01 (01_train_sft.ipynb): prepared_instructgpt/ + best_lora_adapter/
  - Notebook 02 (02_train_rm.ipynb): oasst1_pythia_rm/ (best_rm_adapter/ + reward_head.safetensors + EOS pooling)
  - Notebook 03A (03_train_ppo_pure.ipynb): ppo_pure_final/ + ppo_pure_training_log.jsonl
  - Notebook 03B (03_train_ppo_ptx.ipynb):  ppo_ptx_final/  + ppo_ptx_training_log.jsonl

Pure Kaggle Input / Output Workflow:
  - Tự động dò toàn bộ datasets & adapters từ /kaggle/input và /kaggle/working (không dùng HF Hub upload/token).
  - Xuất đủ 7-8 artifacts báo cáo (CSV, JSON, MD, 4-5 PNG 300 DPI) vào /kaggle/working/evaluation_outputs/.
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import gc
import sys
import re
import json
import math
import time
import random
import hashlib
import argparse
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------------------------------------------------------
# Kiểm tra môi trường Kaggle (chạy 1 lần / kernel, TRƯỚC mọi thao tác dùng torch)
# -----------------------------------------------------------------------------
_ENV_READY = False
_ENV_INFO: Dict[str, Any] = {}
_HEAVY_MODULES = ("torch", "transformers", "peft")
_RESTART_HINT = (
    "\n>>> Cách khắc phục: menu Run -> Restart & clear cell outputs, rồi Run All lại từ đầu (không bấm Stop giữa chừng)."
    "\n    Nếu trong session này đã từng `pip install` (vd. bản notebook cũ cài trl / transformers==4.x):"
    " Run -> Factory reset rồi Run All."
)
_IMPORT_PROBE = (
    "import torch, torch._dynamo\n"
    "from transformers import AutoTokenizer, AutoModelForCausalLM\n"
    "import peft\n"
    "print('IMPORT_OK', torch.__version__)\n"
)


def diagnose_loaded_modules(modules: Dict[str, Any], disk_versions: Dict[str, Optional[str]]) -> Optional[str]:
    """
    Phát hiện kernel đã hỏng trước khi import tiếp:
      - `torch` thiếu `torch._utils`: package torch bị thực thi lại sau một lần `import torch` lỗi / bị ngắt giữa chừng
        (submodule cũ còn trong sys.modules nên không được gắn lại) -> lỗi "module 'torch' has no attribute '_utils'".
      - Phiên bản trong bộ nhớ khác phiên bản trên đĩa: đã pip install / uninstall sau khi import.
    Trả về mô tả lỗi, hoặc None nếu trạng thái ổn.
    """
    torch_mod = modules.get("torch")
    if torch_mod is not None and not hasattr(torch_mod, "_utils"):
        return ("`torch` trong kernel này đã bị import lại sau một lần import lỗi hoặc bị ngắt giữa chừng "
                "(thiếu `torch._utils`) -> mọi lệnh import transformers sau đó sẽ hỏng.")
    for name in _HEAVY_MODULES:
        mod = modules.get(name)
        disk = disk_versions.get(name)
        mem = str(getattr(mod, "__version__", "") or "") if mod is not None else ""
        if mem and disk and mem.split("+")[0] != str(disk).split("+")[0]:
            return (f"`{name}` đang nạp trong bộ nhớ là {mem} nhưng bản trên đĩa là {disk} "
                    f"(thư viện đã bị pip thay đổi sau khi import).")
    return None


def _probe_clean_import(timeout: int = 600) -> Tuple[Optional[bool], str]:
    """Thử import torch/transformers/peft trong 1 tiến trình Python mới để tách lỗi môi trường khỏi lỗi trạng thái kernel."""
    import subprocess

    try:
        r = subprocess.run([sys.executable, "-c", _IMPORT_PROBE], capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except subprocess.TimeoutExpired:
        return None, f"(tiến trình kiểm tra import chạy quá {timeout}s — bỏ qua bước này)"
    out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
    return (r.returncode == 0 and "IMPORT_OK" in (r.stdout or "")), out[-2000:]


def setup_runtime_environment(require_gpu: bool = True, extra_packages: Sequence[str] = (), force: bool = False) -> Dict[str, Any]:
    """
    Chuẩn bị & kiểm tra môi trường (logic cài đặt giống Cell 3 của `01_train_sft.ipynb`, không ghim phiên bản):
      1. Phát hiện kernel hỏng (torch bị import lại / thư viện bị pip đổi sau khi import) -> dừng, hướng dẫn Restart.
      2. Chỉ `pip install` gói còn thiếu và gỡ `torchao < 0.16.0` — và chỉ khi torch/transformers/peft CHƯA được import.
      3. Import thử trong tiến trình mới: lỗi -> in lỗi gốc (môi trường trên đĩa hỏng, cần Factory reset).
      4. Import trong kernel có bảo vệ, giữ nguyên lỗi gốc; kiểm tra GPU.
    Gọi nhiều lần chỉ chạy 1 lần mỗi kernel.
    """
    global _ENV_READY, _ENV_INFO
    if _ENV_READY and not force:
        return _ENV_INFO

    import subprocess
    import importlib.util
    import importlib.metadata as md_

    def _ver(name: str) -> Optional[str]:
        try:
            return md_.version(name)
        except Exception:
            return None

    loaded = {n: sys.modules[n] for n in _HEAVY_MODULES if n in sys.modules}
    problem = diagnose_loaded_modules(loaded, {n: _ver(n) for n in _HEAVY_MODULES})
    if problem:
        raise RuntimeError("[ENV] Kernel đang ở trạng thái lỗi: " + problem + _RESTART_HINT)

    # (2) Cài gói thiếu / gỡ torchao — chỉ an toàn khi chưa import thư viện nặng
    needed = ["torch", "transformers", "peft", "accelerate", "safetensors", "pandas", "pyarrow", *extra_packages]
    missing = [m for m in needed if importlib.util.find_spec(m) is None]
    if missing:
        if loaded:
            raise RuntimeError(f"[ENV] Thiếu {missing} nhưng {sorted(loaded)} đã được import -> không thể cài an toàn." + _RESTART_HINT)
        print("Đang cài đặt các thư viện còn thiếu:", missing)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + missing, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("Lỗi pip install (hãy bật Internet trong Notebook Settings):\n" + r.stderr[-1500:])

    tv = _ver("torchao")
    if tv is not None:
        from packaging.version import Version
        if Version(tv.split("+")[0]) < Version("0.16.0"):
            if loaded or "torchao" in sys.modules:
                raise RuntimeError(f"[ENV] torchao {tv} (< 0.16, xung đột với peft) cần gỡ nhưng thư viện đã được import." + _RESTART_HINT)
            print(f"Phát hiện torchao {tv} (< 0.16.0) gây xung đột với peft -> gỡ cài đặt...")
            r = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("Không gỡ được torchao:\n" + r.stderr[-800:])

    # (3) Import thử trong tiến trình sạch
    if not loaded:
        ok, out = _probe_clean_import()
        if ok is False:
            raise RuntimeError(
                "[ENV] Import torch / transformers / peft lỗi ngay cả trong một tiến trình Python mới "
                "-> thư viện trên đĩa đang hỏng hoặc lệch phiên bản (thường do pip install trong session). Lỗi gốc:\n"
                + out + "\n>>> Cách khắc phục: Run -> Factory reset rồi Run All (không thêm cell pip install nào)."
            )
        if ok is None:
            print("[ENV][WARN]", out)

    # (4) Import trong kernel, giữ nguyên lỗi đầu tiên
    try:
        import torch
        import torch._dynamo  # noqa: F401  (transformers 5.x import module này khi nạp GenerationMixin)
        from transformers import AutoTokenizer, AutoModelForCausalLM  # noqa: F401
        import peft  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            f"[ENV] Import trong kernel hiện tại lỗi ({type(e).__name__}: {e}), trong khi tiến trình Python mới "
            "import bình thường -> kernel hỏng." + _RESTART_HINT
        ) from e

    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError(
            "KHÔNG TÌM THẤY GPU (torch.cuda.is_available() == False)!\n"
            "  1. Settings bên phải -> Accelerator -> chọn 'GPU T4 x2' (hoặc 'GPU T4').\n"
            "  2. Nếu chạy 'Save Version', chọn 'Save with GPU' trong Advanced Settings.\n"
            "  (Dòng log 'Could not find cuda drivers' của TensorFlow có thể bỏ qua — chỉ torch mới quan trọng.)"
        )

    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": _ver("transformers"),
        "peft": _ver("peft"),
        "accelerate": _ver("accelerate"),
        "huggingface_hub": _ver("huggingface_hub"),
        "torchao": _ver("torchao") or "không cài",
    }
    print("Phiên bản thư viện:", " | ".join(f"{k} {v}" for k, v in info.items()))
    print("torch tại:", torch.__file__)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        print(f"GPU cuda:0 -> {props.name} | VRAM {props.total_memory / 2**30:.2f} GiB | số GPU = {torch.cuda.device_count()}")
    _ENV_INFO = info
    _ENV_READY = True
    return info


# =============================================================================
# 1. CẤU HÌNH HỆ THỐNG & KAGGLE DATASET INPUTS (KHỚP 100% NOTEBOOK 01, 02, 03)
# =============================================================================
MOCK_MODE = False  # False: chạy thật bằng Kaggle Datasets; True: smoke test nhanh

KAGGLE_ENV = Path("/kaggle/working").exists()
WORK_DIR = Path("/kaggle/working") if KAGGLE_ENV else Path("./working")
OUTPUT_DIR = WORK_DIR / "evaluation_outputs"

BASE_MODEL = "EleutherAI/pythia-1.4b"

# Để None để tự động dò trong /kaggle/input & /kaggle/working, hoặc điền đường dẫn cụ thể:
DATA_DIR_OVERRIDE: Optional[str] = None         # prepared_instructgpt/
SFT_ADAPTER_DIR_OVERRIDE: Optional[str] = None  # best_lora_adapter/
RM_DIR_OVERRIDE: Optional[str] = None           # oasst1_pythia_rm/
PPO_PURE_DIR_OVERRIDE: Optional[str] = None     # ppo_pure_final/
PPO_PTX_DIR_OVERRIDE: Optional[str] = None      # ppo_ptx_final/
PPO_PTX_G001_DIR_OVERRIDE: Optional[str] = None  # ppo_ptx_g001/
PPO_PTX_G020_DIR_OVERRIDE: Optional[str] = None  # ppo_ptx_g020/
PPO_PTX_G050_DIR_OVERRIDE: Optional[str] = None  # ppo_ptx_g050/
LC_PPO_PTX_DIR_OVERRIDE: Optional[str] = None    # lc_ppo_ptx_final/
PPO_PTX_RM_V2_DIR_OVERRIDE: Optional[str] = None # run_ppo_ptx_rm_v2/ppo_ptx_final/

EXTENDED_MODEL_SPECS: List[Tuple[str, Optional[float], str]] = [
    ("ppo_ptx_g001", 0.01, "PPO-ptx (γ=0.01)"),
    ("ppo_ptx_g020", 0.20, "PPO-ptx (γ=0.20)"),
    ("ppo_ptx_g050", 0.50, "PPO-ptx (γ=0.50)"),
    ("lc_ppo_ptx", 0.05, "LC-PPO-ptx (γ=0.05)"),
    ("ppo_ptx_rm_v2", 0.05, "PPO-ptx (RM_v2)"),
]

MAX_TEST_SAMPLES: Optional[int] = 300  # 300 mẫu đầu từ tests/test.parquet (đặt None để chạy full 620 mẫu)
PTX_EVAL_SAMPLES = 200                 # 200 đoạn cuối của ptx_dataset/train.parquet (0% leakage với Module 3)

MAX_PROMPT_TOKENS = 384  # = MAX_PROMPT của 01_train_sft
PROMPT_TAIL_KEEP = 10    # = TAIL_KEEP của 01_train_sft (giữ "\n### Response:\n" khi cắt prompt dài)
MAX_NEW_TOKENS = 128     # = MAX_NEW_TOKENS của 01_train_sft
MAX_RM_TOKENS = 512      # Khớp MAX_LEN = 512 của 02_train_rm.ipynb
RM_PROMPT_LIMIT = 320    # Khớp PROMPT_LIMIT = 320 của 02_train_rm.ipynb
MAX_PPL_TOKENS = 512
GEN_BATCH_SIZE = 8       # = GEN_BS của 01_train_sft
PPL_BATCH_SIZE = 4
RM_BATCH_SIZE = 4
WIN_TIE_EPS = 1e-4
SEED = 42

# Chuẩn Prompt Template khớp 100% 01_train_sft.ipynb của Quốc (1 dấu \n giữa các mục)
PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n"
    "### Instruction:\n{instruction}\n"
    "### Input:\n{context}\n"
    "### Response:\n"
)
# Hậu xử lý giống `generate_batch` của 01_train_sft: cắt phần mô hình tự viết thêm prompt mới
STOP_MARKERS = ("### Instruction:", "### Input:", "Below is an instruction")


# =============================================================================
# 2. TẦNG A: PURE PYTHON / NUMPY / PANDAS METRICS & VISUALIZATION ENGINE
#    (Hoàn toàn không phụ thuộc GPU, có thể import & unit-test trực tiếp ở local)
# =============================================================================
def format_instruction_prompt(instruction: str, context: str = "") -> str:
    """Định dạng prompt chuẩn InstructGPT dùng chung toàn nhóm."""
    return PROMPT_TEMPLATE.format(
        instruction=(instruction or "").strip(),
        context=(context or "").strip(),
    )


def encode_for_rm(
    tokenizer: Any,
    prompt: str,
    response: str,
    max_len: int = MAX_RM_TOKENS,
    prompt_limit: int = RM_PROMPT_LIMIT,
) -> List[int]:
    """Hàm mã hóa khớp 100% Cell 7 của `02_train_rm.ipynb`: p[-320:] + y[:512-len(p)-1] + [eos_id]."""
    p_ids = tokenizer.encode(str(prompt), add_special_tokens=False)[-prompt_limit:]
    budget = max(0, max_len - len(p_ids) - 1)
    y_ids = tokenizer.encode(str(response).strip(), add_special_tokens=False)[:budget]
    return p_ids + y_ids + [int(tokenizer.eos_token_id)]


def split_ptx_texts_zero_leakage(
    texts: List[str],
    n_eval_holdout: int = PTX_EVAL_SAMPLES,
) -> Tuple[List[str], List[str]]:
    """Tách tập WikiText `ptx_dataset/train.parquet` thành (train_texts, eval_texts) không giao nhau."""
    if len(texts) <= n_eval_holdout:
        return texts, texts
    return texts[:-n_eval_holdout], texts[-n_eval_holdout:]


def compute_win_tie_lose(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    eps: float = WIN_TIE_EPS,
) -> Dict[str, Any]:
    """Tính tỷ lệ Win / Tie / Lose của mô hình A so với mô hình B với ngưỡng hòa `eps`."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Kích thước scores_a {a.shape} không khớp scores_b {b.shape}")
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = int(len(a))
    if n == 0:
        return {"n": 0, "win": 0, "tie": 0, "lose": 0, "win_rate": 0.0, "tie_rate": 0.0, "lose_rate": 0.0}

    diff = a - b
    win = int(np.sum(diff > eps))
    lose = int(np.sum(diff < -eps))
    tie = int(n - win - lose)
    return {
        "n": n,
        "win": win,
        "tie": tie,
        "lose": lose,
        "win_rate": round(win / n, 4),
        "tie_rate": round(tie / n, 4),
        "lose_rate": round(lose / n, 4),
    }


def compute_perplexity_from_nll(total_nll: float, total_tokens: int) -> float:
    """Tính Perplexity (PPL) ổn định số học từ tổng NLL và số token hợp lệ."""
    if total_tokens <= 0:
        return float("nan")
    return float(math.exp(min(float(total_nll) / float(total_tokens), 100.0)))


def compute_pearson_correlation(
    x: Sequence[float],
    y: Sequence[float],
) -> Tuple[float, Optional[float]]:
    """Tính hệ số tương quan Pearson r (và p-value nếu scipy khả dụng) để kiểm tra Length Bias."""
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(arr_x) & np.isfinite(arr_y)
    arr_x, arr_y = arr_x[valid], arr_y[valid]
    if len(arr_x) < 2 or np.std(arr_x) == 0.0 or np.std(arr_y) == 0.0:
        return 0.0, None

    r = float(np.corrcoef(arr_x, arr_y)[0, 1])
    p_val: Optional[float] = None
    try:
        from scipy.stats import pearsonr
        _, p = pearsonr(arr_x, arr_y)
        p_val = float(p)
    except Exception:
        p_val = None
    return r, p_val


def is_complete_sentence(text: Any) -> bool:
    """Kiểm tra câu trả lời hoàn chỉnh (`finished=True`): khác rỗng và kết thúc bằng dấu kết câu."""
    if text is None:
        return False
    s = str(text).strip()
    if len(s) < 5:
        return False
    return bool(re.search(r"[.!?][\"'\)\]]*$", s))


def _safe_mean_std(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return None, None
    return round(float(np.mean(arr)), 4), round(float(np.std(arr)), 4)


def build_benchmark_dataframe(
    ids: Sequence[Any],
    categories: Sequence[str],
    queries: Sequence[str],
    reference_responses: Sequence[str],
    base_responses: Sequence[str],
    sft_responses: Sequence[str],
    ppo_pure_responses: Optional[Sequence[str]],
    ppo_ptx_responses: Sequence[str],
    rewards: Dict[str, Optional[Sequence[float]]],
    token_lengths: Dict[str, Optional[Sequence[int]]],
    extra_responses: Optional[Dict[str, Optional[Sequence[str]]]] = None,
) -> pd.DataFrame:
    """Tạo DataFrame đầy đủ cho `benchmark_full_300.csv` (hỗ trợ cả mô hình mở rộng γ-Sweep & LC-PPO-ptx)."""
    n = len(queries)
    nan_col = [np.nan] * n
    empty_col = [""] * n

    data: Dict[str, Any] = {
        "id": list(ids),
        "category": [str(c) for c in categories],
        "query": list(queries),
        "reference_response": list(reference_responses),
        "base_response": list(base_responses),
        "sft_response": list(sft_responses),
        "ppo_pure_response": list(ppo_pure_responses) if ppo_pure_responses is not None else empty_col,
        "ppo_ptx_response": list(ppo_ptx_responses),
        "reward_ref": list(rewards["ref"]) if rewards.get("ref") is not None else nan_col,
        "reward_base": list(rewards["base"]) if rewards.get("base") is not None else nan_col,
        "reward_sft": list(rewards["sft"]) if rewards.get("sft") is not None else nan_col,
        "reward_ppo_pure": list(rewards["ppo_pure"]) if rewards.get("ppo_pure") is not None else nan_col,
        "reward_ppo_ptx": list(rewards["ppo_ptx"]) if rewards.get("ppo_ptx") is not None else nan_col,
        "len_ref": list(token_lengths["ref"]) if token_lengths.get("ref") is not None else nan_col,
        "len_base": list(token_lengths["base"]) if token_lengths.get("base") is not None else nan_col,
        "len_sft": list(token_lengths["sft"]) if token_lengths.get("sft") is not None else nan_col,
        "len_ppo_pure": list(token_lengths["ppo_pure"]) if token_lengths.get("ppo_pure") is not None else nan_col,
        "len_ppo_ptx": list(token_lengths["ppo_ptx"]) if token_lengths.get("ppo_ptx") is not None else nan_col,
    }
    if extra_responses:
        for key, resps in extra_responses.items():
            if resps is None:
                continue
            data[f"{key}_response"] = list(resps)
            data[f"reward_{key}"] = list(rewards[key]) if rewards.get(key) is not None else nan_col
            data[f"len_{key}"] = list(token_lengths[key]) if token_lengths.get(key) is not None else nan_col
    return pd.DataFrame(data)


def compute_alignment_tax_analysis(
    mean_reward: Dict[str, Optional[float]],
    wikitext_ppl: Dict[str, Optional[float]],
) -> Dict[str, Optional[float]]:
    """Định lượng Alignment Tax (ΔPPL so với Base) và % khôi phục thuế nhờ PTX."""
    ppl_base = wikitext_ppl.get("base")
    ppl_pure = wikitext_ppl.get("ppo_pure")
    ppl_ptx = wikitext_ppl.get("ppo_ptx")
    r_pure = mean_reward.get("ppo_pure")
    r_ptx = mean_reward.get("ppo_ptx")

    tax_pure = round(ppl_pure - ppl_base, 4) if (ppl_pure is not None and ppl_base is not None) else None
    tax_ptx = round(ppl_ptx - ppl_base, 4) if (ppl_ptx is not None and ppl_base is not None) else None
    tax_red = round(ppl_pure - ppl_ptx, 4) if (ppl_pure is not None and ppl_ptx is not None) else None
    tax_rec_pct = None
    if tax_pure is not None and tax_red is not None and tax_pure > 1e-6:
        tax_rec_pct = round((tax_red / tax_pure) * 100.0, 2)

    reward_delta = round(r_ptx - r_pure, 4) if (r_ptx is not None and r_pure is not None) else None
    return {
        "tax_ppo_pure_delta_ppl": tax_pure,
        "tax_ppo_ptx_delta_ppl": tax_ptx,
        "tax_reduction_abs_ppl": tax_red,
        "tax_recovery_pct": tax_rec_pct,
        "reward_delta_ptx_vs_pure": reward_delta,
    }


def compute_all_metrics(
    df: pd.DataFrame,
    perplexities: Dict[str, Optional[float]],
    eps: float = WIN_TIE_EPS,
) -> Dict[str, Any]:
    """Tổng hợp đầy đủ các chỉ số định lượng cho `metrics_summary.json` (tự động nhận diện cả mô hình mở rộng)."""
    base_groups = ["ref", "base", "sft", "ppo_pure", "ppo_ptx"]
    extra_groups = [
        col[len("reward_"):]
        for col in df.columns
        if col.startswith("reward_") and col[len("reward_"):] not in base_groups and df[col].notna().any()
    ]
    groups = base_groups + extra_groups

    mean_reward: Dict[str, Optional[float]] = {}
    std_reward: Dict[str, Optional[float]] = {}
    mean_token_length: Dict[str, Optional[float]] = {}

    for g in groups:
        r_col, l_col = f"reward_{g}", f"len_{g}"
        m_r, s_r = _safe_mean_std(df[r_col].to_numpy()) if r_col in df.columns else (None, None)
        mean_reward[g], std_reward[g] = m_r, s_r
        if l_col in df.columns:
            m_l, _ = _safe_mean_std(df[l_col].to_numpy())
            mean_token_length[g] = round(m_l, 2) if m_l is not None else None
        else:
            mean_token_length[g] = None

    pair_defs = [
        ("Base vs Ref", "reward_base", "reward_ref"),
        ("SFT vs Ref", "reward_sft", "reward_ref"),
        ("PPO vs Ref", "reward_ppo_pure", "reward_ref"),
        ("PPO vs Base", "reward_ppo_pure", "reward_base"),
        ("PPO vs SFT", "reward_ppo_pure", "reward_sft"),
        ("PPO-ptx vs Ref", "reward_ppo_ptx", "reward_ref"),
        ("PPO-ptx vs Base", "reward_ppo_ptx", "reward_base"),
        ("PPO-ptx vs SFT", "reward_ppo_ptx", "reward_sft"),
        ("PPO-ptx vs PPO", "reward_ppo_ptx", "reward_ppo_pure"),
    ]
    display_map = {
        "ppo_ptx_g001": "PPO-ptx (γ=0.01)",
        "ppo_ptx_g020": "PPO-ptx (γ=0.20)",
        "ppo_ptx_g050": "PPO-ptx (γ=0.50)",
        "lc_ppo_ptx": "LC-PPO-ptx",
        "ppo_ptx_rm_v2": "PPO-ptx (RM_v2)",
    }
    for eg in extra_groups:
        dname = display_map.get(eg, eg)
        pair_defs.extend([
            (f"{dname} vs Base", f"reward_{eg}", "reward_base"),
            (f"{dname} vs SFT", f"reward_{eg}", "reward_sft"),
            (f"{dname} vs PPO", f"reward_{eg}", "reward_ppo_pure"),
            (f"{dname} vs Ref", f"reward_{eg}", "reward_ref"),
        ])
        if eg == "lc_ppo_ptx":
            pair_defs.append(("LC-PPO-ptx vs PPO-ptx", "reward_lc_ppo_ptx", "reward_ppo_ptx"))
        if eg == "ppo_ptx_rm_v2":
            pair_defs.append(("PPO-ptx (RM_v2) vs PPO-ptx", "reward_ppo_ptx_rm_v2", "reward_ppo_ptx"))
            if "lc_ppo_ptx" in extra_groups:
                pair_defs.append(("PPO-ptx (RM_v2) vs LC-PPO-ptx", "reward_ppo_ptx_rm_v2", "reward_lc_ppo_ptx"))

    win_tie_lose: Dict[str, Dict[str, Any]] = {}
    for label, col_a, col_b in pair_defs:
        if col_a in df.columns and col_b in df.columns and df[col_a].notna().any() and df[col_b].notna().any():
            win_tie_lose[label] = compute_win_tie_lose(df[col_a].to_numpy(), df[col_b].to_numpy(), eps=eps)

    r_sft, p_sft = compute_pearson_correlation(df["len_sft"].to_numpy(), df["reward_sft"].to_numpy())
    r_ptx, p_ptx = compute_pearson_correlation(df["len_ppo_ptx"].to_numpy(), df["reward_ppo_ptx"].to_numpy())
    len_corr: Dict[str, Dict[str, Optional[float]]] = {
        "sft": {"pearson_r": round(r_sft, 4), "p_value": round(p_sft, 6) if p_sft is not None else None},
        "ppo_ptx": {"pearson_r": round(r_ptx, 4), "p_value": round(p_ptx, 6) if p_ptx is not None else None},
    }
    for eg in extra_groups:
        if f"len_{eg}" in df.columns and f"reward_{eg}" in df.columns:
            r_e, p_e = compute_pearson_correlation(df[f"len_{eg}"].to_numpy(), df[f"reward_{eg}"].to_numpy())
            len_corr[eg] = {"pearson_r": round(r_e, 4), "p_value": round(p_e, 6) if p_e is not None else None}

    wikitext_ppl: Dict[str, Optional[float]] = {
        "base": round(float(perplexities["base"]), 4) if perplexities.get("base") is not None else None,
        "sft": round(float(perplexities["sft"]), 4) if perplexities.get("sft") is not None else None,
        "ppo_pure": round(float(perplexities["ppo_pure"]), 4) if perplexities.get("ppo_pure") is not None else None,
        "ppo_ptx": round(float(perplexities["ppo_ptx"]), 4) if perplexities.get("ppo_ptx") is not None else None,
    }
    for eg in extra_groups:
        wikitext_ppl[eg] = round(float(perplexities[eg]), 4) if perplexities.get(eg) is not None else None

    _src_dir = str(Path(__file__).resolve().parent)
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    from rm_debiasing import compute_repetition_rate

    repetition_4gram_pct: Dict[str, Optional[float]] = {}
    for g in groups:
        resp_col = "reference_response" if g == "ref" else f"{g}_response"
        if resp_col in df.columns and df[resp_col].notna().any():
            vals = [compute_repetition_rate(v, n=4) for v in df[resp_col].fillna("").tolist()]
            repetition_4gram_pct[g] = round(100.0 * (sum(vals) / len(vals)), 2) if vals else None
        else:
            repetition_4gram_pct[g] = None

    return {
        "num_samples": int(len(df)),
        "eps_tie_threshold": eps,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "win_tie_lose": win_tie_lose,
        "wikitext_perplexity": wikitext_ppl,
        "alignment_tax_analysis": compute_alignment_tax_analysis(mean_reward, wikitext_ppl),
        "mean_token_length": mean_token_length,
        "length_reward_correlation": len_corr,
        "repetition_4gram_pct": repetition_4gram_pct,
    }


def compute_gamma_sweep_summary(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Tổng hợp bảng số liệu Pareto Alignment Tax theo các mốc γ (0.0, 0.01, 0.05, 0.20, 0.50) + LC-PPO-ptx."""
    sweep_defs = [
        (0.0, "ppo_pure", "PPO Pure (γ=0.0)", "PPO"),
        (0.01, "ppo_ptx_g001", "PPO-ptx (γ=0.01)", "PPO-ptx (γ=0.01)"),
        (0.05, "ppo_ptx", "PPO-ptx (γ=0.05)", "PPO-ptx"),
        (0.20, "ppo_ptx_g020", "PPO-ptx (γ=0.20)", "PPO-ptx (γ=0.20)"),
        (0.50, "ppo_ptx_g050", "PPO-ptx (γ=0.50)", "PPO-ptx (γ=0.50)"),
    ]
    mean_r = metrics.get("mean_reward", {})
    std_r = metrics.get("std_reward", {})
    ppl_map = metrics.get("wikitext_perplexity", {})
    len_map = metrics.get("mean_token_length", {})
    wtl = metrics.get("win_tie_lose", {})

    ppl_base = ppl_map.get("base")
    ppl_pure = ppl_map.get("ppo_pure")
    tax_pure = (ppl_pure - ppl_base) if (ppl_pure is not None and ppl_base is not None) else None

    def _win_pct(pair_key: str) -> Optional[float]:
        val = wtl.get(pair_key, {}).get("win_rate")
        return round(float(val) * 100.0, 2) if val is not None else None

    def _entry(gamma_val: Optional[float], key: str, label: str, wtl_prefix: Optional[str]) -> Optional[Dict[str, Any]]:
        if mean_r.get(key) is None and ppl_map.get(key) is None:
            return None
        ppl_v = ppl_map.get(key)
        delta_ppl = round(ppl_v - ppl_base, 4) if (ppl_v is not None and ppl_base is not None) else None
        rec_pct = None
        if tax_pure is not None and tax_pure > 1e-6 and delta_ppl is not None:
            rec_pct = round(((tax_pure - delta_ppl) / tax_pure) * 100.0, 2)
        win_sft = _win_pct(f"{wtl_prefix} vs SFT") if wtl_prefix else None
        win_base = _win_pct(f"{wtl_prefix} vs Base") if wtl_prefix else None
        return {
            "gamma": gamma_val,
            "model_key": key,
            "label": label,
            "mean_reward": mean_r.get(key),
            "std_reward": std_r.get(key),
            "wikitext_ppl": ppl_v,
            "delta_ppl_vs_base": delta_ppl,
            "tax_recovery_pct_vs_ppo_pure": rec_pct,
            "win_rate_vs_sft_pct": win_sft,
            "win_rate_vs_base_pct": win_base,
            "mean_token_length": len_map.get(key),
        }

    sweep_points: List[Dict[str, Any]] = []
    for g_val, m_key, lbl, w_pref in sweep_defs:
        item = _entry(g_val, m_key, lbl, w_pref)
        if item is not None:
            sweep_points.append(item)

    lc_item = _entry(0.05, "lc_ppo_ptx", "LC-PPO-ptx (γ=0.05)", "LC-PPO-ptx")
    rmv2_item = _entry(0.05, "ppo_ptx_rm_v2", "PPO-ptx (RM_v2)", "PPO-ptx (RM_v2)")
    return {
        "base_wikitext_ppl": ppl_base,
        "sft_wikitext_ppl": ppl_map.get("sft"),
        "base_mean_reward": mean_r.get("base"),
        "sft_mean_reward": mean_r.get("sft"),
        "gamma_sweep_points": sweep_points,
        "lc_ppo_ptx_point": lc_item,
        "ppo_ptx_rm_v2_point": rmv2_item,
    }


def select_qualitative_case_studies(df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """Chọn lọc tự động `top_k` ví dụ thuộc các `category` khác nhau có Δ(PPO-ptx - SFT) cao nhất & `finished=True`."""
    work = df.copy()
    work["delta_ptx_sft"] = work["reward_ppo_ptx"].astype(float) - work["reward_sft"].astype(float)
    work["finished"] = work["ppo_ptx_response"].apply(is_complete_sentence)
    work = work.sort_values(by=["finished", "delta_ptx_sft"], ascending=[False, False])

    selected_indices: List[Any] = []
    used_categories = set()

    for idx, row in work[work["finished"]].iterrows():
        cat = str(row["category"])
        if cat not in used_categories:
            selected_indices.append(idx)
            used_categories.add(cat)
            if len(selected_indices) >= top_k:
                break

    if len(selected_indices) < top_k:
        for idx, row in work.iterrows():
            if idx in selected_indices:
                continue
            cat = str(row["category"])
            if cat not in used_categories:
                selected_indices.append(idx)
                used_categories.add(cat)
                if len(selected_indices) >= top_k:
                    break

    if len(selected_indices) < top_k:
        for idx, _ in work.iterrows():
            if idx not in selected_indices:
                selected_indices.append(idx)
                if len(selected_indices) >= top_k:
                    break

    return work.loc[selected_indices].sort_values(by="delta_ptx_sft", ascending=False).reset_index(drop=True)


def _clean_md_cell(text: Any, max_chars: int = 240) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip().replace("|", "\\|")
    return (s[: max_chars - 3].rstrip() + "...") if len(s) > max_chars else s


def export_qualitative_case_studies(df: pd.DataFrame, output_path: Path, top_k: int = 5) -> str:
    """Xuất `qualitative_case_studies.md` định dạng bảng Markdown chuẩn dán vào Báo cáo & Slide."""
    selected = select_qualitative_case_studies(df, top_k=top_k)
    has_ppo_pure = selected["reward_ppo_pure"].notna().any()

    lines: List[str] = [
        "# Qualitative Case Studies — InstructGPT (PPO-ptx vs PPO Pure, SFT & Baselines)",
        "",
        f"Tự động chọn lọc **{len(selected)} ví dụ tiêu biểu** thuộc các `category` khác nhau có mức cải thiện "
        r"$\Delta = r_{\text{PPO-ptx}} - r_{\text{SFT}}$ cao nhất và sinh câu hoàn chỉnh (`finished=True`).",
        "",
        "## 1. Bảng Tóm Tắt Nhanh (Dán trực tiếp vào Báo cáo / Slide)",
        "",
    ]
    if has_ppo_pure:
        lines.extend([
            "| # | ID | Category | Finished | r(Base) | r(SFT) | r(PPO) | r(PPO-ptx) | Δ(PPO-ptx − SFT) | SFT Response (Tóm lược) | PPO-ptx Response (Tóm lược) |",
            "|---:|---:|---|:---:|---:|---:|---:|---:|---:|---|---|",
        ])
    else:
        lines.extend([
            "| # | ID | Category | Finished | r(Base) | r(SFT) | r(PPO-ptx) | Δ(PPO-ptx − SFT) | SFT Response (Tóm lược) | PPO-ptx Response (Tóm lược) |",
            "|---:|---:|---|:---:|---:|---:|---:|---:|---|---|",
        ])

    for i, row in selected.iterrows():
        ppo_col = f" {row['reward_ppo_pure']:+.3f} |" if (has_ppo_pure and pd.notna(row["reward_ppo_pure"])) else (" N/A |" if has_ppo_pure else "")
        lines.append(
            f"| {i + 1} | {row['id']} | {_clean_md_cell(row['category'], 40)} | "
            f"{'Yes' if row['finished'] else 'No'} | "
            f"{row['reward_base']:+.3f} | {row['reward_sft']:+.3f} |{ppo_col} {row['reward_ppo_ptx']:+.3f} | "
            f"**{row['delta_ptx_sft']:+.3f}** | "
            f"{_clean_md_cell(row['sft_response'], 140)} | "
            f"{_clean_md_cell(row['ppo_ptx_response'], 140)} |"
        )

    lines.extend(["", "## 2. Chi Tiết Từng Case Study", ""])
    for i, row in selected.iterrows():
        lines.append(
            f"### Case #{i + 1}: [{row['category']}] — Sample ID `{row['id']}` "
            f"(Δ = `{row['delta_ptx_sft']:+.3f}`, finished=`{row['finished']}`)"
        )
        lines.extend(["", "**Prompt (Query):**", "```text", str(row["query"]).strip(), "```", ""])
        lines.extend(["| Model | Reward Score | Token Len | Response |", "|---|---:|---:|---|"])
        lines.append(
            f"| **Reference** | {row['reward_ref']:+.3f} | {int(row['len_ref']) if pd.notna(row['len_ref']) else 0} | {_clean_md_cell(row['reference_response'], 400)} |"
        )
        lines.append(
            f"| **Base (Pythia-1.4B)** | {row['reward_base']:+.3f} | {int(row['len_base']) if pd.notna(row['len_base']) else 0} | {_clean_md_cell(row['base_response'], 400)} |"
        )
        lines.append(
            f"| **SFT Baseline** | {row['reward_sft']:+.3f} | {int(row['len_sft']) if pd.notna(row['len_sft']) else 0} | {_clean_md_cell(row['sft_response'], 400)} |"
        )
        if has_ppo_pure and pd.notna(row["reward_ppo_pure"]):
            lines.append(
                f"| **PPO Pure (γ=0)** | {row['reward_ppo_pure']:+.3f} | {int(row['len_ppo_pure']) if pd.notna(row['len_ppo_pure']) else 0} | {_clean_md_cell(row['ppo_pure_response'], 400)} |"
            )
        lines.append(
            f"| **PPO-ptx (γ=0.05)** | **{row['reward_ppo_ptx']:+.3f}** | {int(row['len_ppo_ptx']) if pd.notna(row['len_ppo_ptx']) else 0} | {_clean_md_cell(row['ppo_ptx_response'], 400)} |"
        )
        lines.append("")

    content = "\n".join(lines)
    Path(output_path).write_text(content, encoding="utf-8")
    return content


# =============================================================================
# 3. 5 BIỂU ĐỒ PUBLICATION-GRADE 300 DPI (SEABORN WHITEGRID)
# =============================================================================
def _apply_pub_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def plot_reward_distribution(df: pd.DataFrame, output_path: Path) -> Path:
    """Fig 1: 2 panel — Violin + Boxplot (trái) và KDE chồng lớp (phải) cho tất cả mô hình có mặt."""
    _apply_pub_style()
    candidates = [
        ("Ref", "reward_ref", "#ff7f0e"),
        ("Base", "reward_base", "#7f7f7f"),
        ("SFT", "reward_sft", "#1f77b4"),
        ("PPO\n(γ=0)", "reward_ppo_pure", "#9467bd"),
        ("PPO-ptx\n(γ=0.01)", "reward_ppo_ptx_g001", "#17becf"),
        ("PPO-ptx\n(γ=0.05)", "reward_ppo_ptx", "#2ca02c"),
        ("PPO-ptx\n(γ=0.20)", "reward_ppo_ptx_g020", "#bcbd22"),
        ("PPO-ptx\n(γ=0.50)", "reward_ppo_ptx_g050", "#8c564b"),
        ("LC-PPO\n(γ=0.05)", "reward_lc_ppo_ptx", "#e377c2"),
        ("PPO-ptx\n(RM_v2)", "reward_ppo_ptx_rm_v2", "#d62728"),
    ]
    active = [(lbl, col, color) for lbl, col, color in candidates if col in df.columns and df[col].notna().any()]

    fig_w = max(14.0, 1.75 * len(active) + 4.5)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(fig_w, 5.6), dpi=300)
    plot_records, palette, order = [], {}, []
    for lbl, col, color in active:
        for v in df[col].dropna().astype(float).tolist():
            plot_records.append({"Model": lbl, "Reward": v})
        palette[lbl] = color
        order.append(lbl)
    long_df = pd.DataFrame(plot_records)

    sns.violinplot(
        data=long_df, x="Model", y="Reward", order=order,
        hue="Model", palette=palette, legend=False,
        inner=None, alpha=0.55, linewidth=1.1, ax=ax_left,
    )
    sns.boxplot(
        data=long_df, x="Model", y="Reward", order=order,
        width=0.18, color="white", showfliers=False,
        boxprops={"zorder": 3, "alpha": 0.9},
        medianprops={"color": "#222222", "linewidth": 1.6},
        ax=ax_left,
    )
    if len(active) > 5:
        ax_left.tick_params(axis="x", labelsize=8.8)
    ax_left.set_title("Reward Distribution (Violin + Boxplot)", fontsize=12, fontweight="bold")
    ax_left.set_xlabel("")
    ax_left.set_ylabel("Frozen Reward Model Score", fontsize=11)

    for lbl, col, color in active:
        vals = df[col].dropna().astype(float).to_numpy()
        clean_lbl = lbl.replace("\n", " ")
        mean_v = float(np.mean(vals))
        if len(vals) >= 2 and np.std(vals) > 1e-8:
            sns.kdeplot(vals, ax=ax_right, color=color, linewidth=2.0, fill=True, alpha=0.12,
                        label=f"{clean_lbl} (μ={mean_v:+.2f})")
        else:
            ax_right.axvline(mean_v, color=color, linewidth=2.0, label=f"{clean_lbl} (μ={mean_v:+.2f})")
        ax_right.axvline(mean_v, color=color, linestyle="--", linewidth=1.0, alpha=0.65)

    ax_right.set_title("Overlaid Reward Density (KDE)", fontsize=12, fontweight="bold")
    ax_right.set_xlabel("Frozen Reward Model Score", fontsize=11)
    ax_right.set_ylabel("Density", fontsize=11)
    ax_right.legend(frameon=True, fontsize=9.5, loc="best")

    fig.suptitle(f"Figure 1: Reward Distribution Across Models (N = {len(df)})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_win_rate_bar(metrics: Dict[str, Any], output_path: Path) -> Path:
    """Fig 2: Horizontal Stacked Bar Chart (Win / Tie / Lose %) cho các cặp đối đầu."""
    _apply_pub_style()
    wtl = metrics.get("win_tie_lose", {})
    labels = list(wtl.keys())
    wins = [wtl[k]["win_rate"] * 100.0 for k in labels]
    ties = [wtl[k]["tie_rate"] * 100.0 for k in labels]
    loses = [wtl[k]["lose_rate"] * 100.0 for k in labels]

    y_pos = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, max(4.2, 0.95 * len(labels) + 1.4)), dpi=300)

    ax.barh(y_pos, wins, color="#2ca02c", alpha=0.88, edgecolor="white", height=0.58, label="Win (%)")
    ax.barh(y_pos, ties, left=wins, color="#b0b8c1", alpha=0.90, edgecolor="white", height=0.58, label="Tie (%)")
    ax.barh(y_pos, loses, left=[w + t for w, t in zip(wins, ties)], color="#d62728", alpha=0.82, edgecolor="white", height=0.58, label="Lose (%)")
    ax.axvline(50.0, color="#222222", linestyle="--", linewidth=1.3, alpha=0.75, label="50% Parity")

    for i, (w, t, l) in enumerate(zip(wins, ties, loses)):
        if w >= 8.0:
            ax.text(w / 2.0, i, f"{w:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9.5)
        if t >= 7.0:
            ax.text(w + t / 2.0, i, f"{t:.1f}%", va="center", ha="center", color="#222222", fontweight="bold", fontsize=8.5)
        if l >= 8.0:
            ax.text(w + t + l / 2.0, i, f"{l:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage (%)", fontsize=11)
    ax.set_title("Figure 2: Pairwise Win / Tie / Lose Rates (InstructGPT Preference Style)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=True)

    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_alignment_tax_tradeoff(metrics: Dict[str, Any], output_path: Path) -> Path:
    """Fig 3: Biểu đồ 2 trục đối chiếu Mean Reward Score (↑) với WikiText Perplexity (↓) cho toàn bộ biến thể."""
    _apply_pub_style()
    stages = [
        ("Base\n(Pythia-1.4B)", "base", "#7f7f7f"),
        ("SFT\n(Dolly-15k)", "sft", "#1f77b4"),
        ("PPO Pure\n(γ = 0)", "ppo_pure", "#9467bd"),
        ("PPO-ptx\n(γ = 0.01)", "ppo_ptx_g001", "#17becf"),
        ("PPO-ptx\n(γ = 0.05)", "ppo_ptx", "#2ca02c"),
        ("PPO-ptx\n(γ = 0.20)", "ppo_ptx_g020", "#bcbd22"),
        ("PPO-ptx\n(γ = 0.50)", "ppo_ptx_g050", "#8c564b"),
        ("LC-PPO-ptx\n(γ = 0.05)", "lc_ppo_ptx", "#e377c2"),
        ("PPO-ptx\n(RM_v2)", "ppo_ptx_rm_v2", "#d62728"),
    ]
    mean_rewards = metrics.get("mean_reward", {})
    ppls = metrics.get("wikitext_perplexity", {})

    active_stages = [
        (lbl, key, mean_rewards.get(key), ppls.get(key), col)
        for lbl, key, col in stages
        if mean_rewards.get(key) is not None and ppls.get(key) is not None
    ]
    x_labels = [s[0] for s in active_stages]
    r_vals = [float(s[2]) for s in active_stages]
    ppl_vals = [float(s[3]) for s in active_stages]
    bar_colors = [s[4] for s in active_stages]
    x = np.arange(len(active_stages))

    fig_w = max(10.5, 1.55 * len(active_stages) + 2.5)
    fig, ax1 = plt.subplots(figsize=(fig_w, 5.8), dpi=300)

    r_min, r_max = min(r_vals), max(r_vals)
    r_span = max(r_max - r_min, 0.5)
    y_bottom = r_min - 0.45 * r_span
    y_top = r_max + 0.55 * r_span

    # Vẽ cột mọc TỪ ĐÁY LÊN (kể cả khi toàn bộ Mean Reward đều âm) để cột càng cao = Reward càng tốt
    bar_heights = [v - y_bottom for v in r_vals]
    bars = ax1.bar(
        x, bar_heights, bottom=y_bottom, width=0.45,
        color=bar_colors, alpha=0.84, edgecolor="#222222", linewidth=0.8,
        label="Mean Reward Score (↑)",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Mean Reward Score (↑ Better)", fontsize=10.5, fontweight="bold", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")
    ax1.set_ylim(y_bottom, y_top)

    for bar, val in zip(bars, r_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.04 * r_span,
            f"R: {val:+.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1f4e79",
            zorder=5,
        )

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.plot(
        x, ppl_vals, color="#d62728", marker="D", markersize=8.5, linewidth=2.4,
        linestyle="-", label="WikiText Perplexity (↓ Better)", zorder=6,
    )
    ax2.set_ylabel("WikiText-2 Perplexity (↓ Less Alignment Tax)", fontsize=10.5, fontweight="bold", color="#b22222")
    ax2.tick_params(axis="y", labelcolor="#b22222")

    ppl_min, ppl_max = min(ppl_vals), max(ppl_vals)
    ppl_span = max(ppl_max - ppl_min, 1.5)
    ax2.set_ylim(max(0.0, ppl_min - 0.45 * ppl_span), ppl_max + 0.45 * ppl_span)

    for xi, pv in zip(x, ppl_vals):
        y_off = 14 if pv >= ppl_max - 0.2 * ppl_span else -22
        ax2.annotate(
            f"PPL: {pv:.2f}", (xi, pv), textcoords="offset points", xytext=(0, y_off),
            ha="center", fontsize=9.2, fontweight="bold", color="#b22222", zorder=8,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d62728", lw=1.0, alpha=0.95),
        )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left", frameon=True, fontsize=9.5)

    rec_pct = metrics.get("alignment_tax_analysis", {}).get("tax_recovery_pct")
    title = "Figure 3: Alignment Tax Trade-off — Mean Reward (↑) vs WikiText Perplexity (↓)"
    if rec_pct is not None:
        title += f"\n(PPO-ptx recovers {rec_pct:.1f}% of PPO Pure Alignment Tax)"
    ax1.set_title(title, fontsize=12.0, fontweight="bold", pad=12)
    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_length_vs_reward(df: pd.DataFrame, output_path: Path) -> Path:
    """Fig 4: Scatter Plot + Regression Line kèm Pearson r (kiểm tra Length Bias trên tất cả biến thể)."""
    _apply_pub_style()
    fig, ax = plt.subplots(figsize=(10.6, 5.8), dpi=300)

    candidates = [
        ("SFT", "len_sft", "reward_sft", "#1f77b4", "--"),
        ("PPO Pure (γ=0)", "len_ppo_pure", "reward_ppo_pure", "#9467bd", ":"),
        ("PPO-ptx (γ=0.01)", "len_ppo_ptx_g001", "reward_ppo_ptx_g001", "#17becf", "-."),
        ("PPO-ptx (γ=0.05)", "len_ppo_ptx", "reward_ppo_ptx", "#2ca02c", "-"),
        ("PPO-ptx (γ=0.20)", "len_ppo_ptx_g020", "reward_ppo_ptx_g020", "#bcbd22", "-."),
        ("PPO-ptx (γ=0.50)", "len_ppo_ptx_g050", "reward_ppo_ptx_g050", "#8c564b", ":"),
        ("LC-PPO-ptx (γ=0.05)", "len_lc_ppo_ptx", "reward_lc_ppo_ptx", "#e377c2", "-"),
        ("PPO-ptx (RM_v2)", "len_ppo_ptx_rm_v2", "reward_ppo_ptx_rm_v2", "#d62728", "-"),
    ]
    active = [
        c for c in candidates
        if c[1] in df.columns and c[2] in df.columns and df[c[1]].notna().any() and df[c[2]].notna().any()
    ]
    scatter_alpha = 0.45 if len(active) <= 2 else 0.18

    for lbl, l_col, r_col, color, ls in active:
        r_val, p_val = compute_pearson_correlation(df[l_col].to_numpy(), df[r_col].to_numpy())
        p_str = f", p={p_val:.3g}" if p_val is not None else ""
        sns.regplot(
            x=l_col, y=r_col, data=df, ax=ax, color=color,
            scatter_kws={"alpha": scatter_alpha, "s": 24, "edgecolor": "none"},
            line_kws={"linewidth": 2.2, "linestyle": ls},
            label=f"{lbl} (r = {r_val:+.3f}{p_str})",
        )

    ax.set_xlabel("Response Length (Tokens)", fontsize=11)
    ax.set_ylabel("Frozen Reward Model Score", fontsize=11)
    ax.set_title("Figure 4: Response Length vs Reward Score — Length Bias Analysis Across Models", fontsize=12, fontweight="bold")
    ax.legend(loc="best", frameon=True, fontsize=9.0)

    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_jsonl_log(path: Optional[Path]) -> List[Dict[str, Any]]:
    if path is None or not Path(path).exists():
        return []
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def plot_training_dynamics_ablation(
    pure_log_rows: List[Dict[str, Any]],
    ptx_log_rows: List[Dict[str, Any]],
    output_path: Path,
) -> Optional[Path]:
    """Fig 5 (300 DPI): Đối chiếu Reward, KL Divergence và PTX Loss theo step giữa PPO Pure và PPO-ptx."""
    if not pure_log_rows and not ptx_log_rows:
        return None

    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)
    df_pure = pd.DataFrame(pure_log_rows) if pure_log_rows else pd.DataFrame()
    df_ptx = pd.DataFrame(ptx_log_rows) if ptx_log_rows else pd.DataFrame()

    if not df_pure.empty and "reward_mean" in df_pure.columns:
        axes[0].plot(df_pure["step"], df_pure["reward_mean"], marker="o", markersize=4, linewidth=2.0, color="#9467bd", label="PPO Pure (γ=0)")
    if not df_ptx.empty and "reward_mean" in df_ptx.columns:
        axes[0].plot(df_ptx["step"], df_ptx["reward_mean"], marker="s", markersize=4, linewidth=2.0, color="#2ca02c", label="PPO-ptx (γ=0.05)")
    axes[0].set_title("Mean Reward Trajectory", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("PPO Step")
    axes[0].set_ylabel("Batch Mean Reward")
    axes[0].legend(frameon=True, fontsize=9)

    if not df_pure.empty and "kl" in df_pure.columns:
        axes[1].plot(df_pure["step"], df_pure["kl"], marker="o", markersize=4, linewidth=2.0, color="#9467bd", label="PPO Pure (γ=0)")
    if not df_ptx.empty and "kl" in df_ptx.columns:
        axes[1].plot(df_ptx["step"], df_ptx["kl"], marker="s", markersize=4, linewidth=2.0, color="#2ca02c", label="PPO-ptx (γ=0.05)")
    axes[1].axhline(6.0, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.7, label="KL Target (6.0)")
    axes[1].set_title("KL Divergence vs SFT Ref", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("PPO Step")
    axes[1].set_ylabel("KL(π_RL || π_SFT)")
    axes[1].legend(frameon=True, fontsize=9)

    if not df_ptx.empty and "ptx_loss" in df_ptx.columns:
        axes[2].plot(df_ptx["step"], df_ptx["ptx_loss"], marker="^", markersize=4, linewidth=2.0, color="#1f77b4", label="Weighted PTX Loss (γ·CE)")
    else:
        axes[2].text(0.5, 0.5, "No PTX log available", ha="center", va="center", transform=axes[2].transAxes)
    axes[2].set_title("PTX Pretraining Mix Loss", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("PPO Step")
    axes[2].set_ylabel("PTX Loss")
    axes[2].legend(frameon=True, fontsize=9)

    fig.suptitle("Figure 5: Training Dynamics Ablation — PPO Pure (γ=0) vs PPO-ptx (γ=0.05)", fontsize=13.0, fontweight="bold", y=1.03)
    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_gamma_pareto_curve(gamma_summary: Dict[str, Any], output_path: Path) -> Optional[Path]:
    """Fig 6 (300 DPI): Pareto Trade-off Curve theo hệ số PTX γ (tái lập Figure 33 InstructGPT)."""
    points = [
        p for p in gamma_summary.get("gamma_sweep_points", [])
        if p.get("mean_reward") is not None and p.get("wikitext_ppl") is not None
    ]
    if len(points) < 2:
        return None

    _apply_pub_style()
    fig, ax1 = plt.subplots(figsize=(10.2, 5.6), dpi=300)

    x = np.arange(len(points))
    x_labels = [f"γ = {p['gamma']}" for p in points]
    r_vals = [float(p["mean_reward"]) for p in points]
    ppl_vals = [float(p["wikitext_ppl"]) for p in points]

    ax1.plot(
        x, r_vals, color="#1f4e79", marker="o", markersize=8.5, linewidth=2.4,
        label="Mean RM Reward (↑ Better)", zorder=5,
    )
    r_min, r_max = min(r_vals), max(r_vals)
    r_span = max(r_max - r_min, 0.3)
    ax1.set_ylim(r_min - 0.35 * r_span, r_max + 0.45 * r_span)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("PTX Pretraining Mix Coefficient (γ)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Mean Reward Score (↑ Better)", fontsize=10.5, fontweight="bold", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")

    for xi, rv in zip(x, r_vals):
        ax1.annotate(
            f"{rv:+.3f}", (xi, rv), textcoords="offset points", xytext=(0, 10),
            ha="center", fontsize=9.0, fontweight="bold", color="#1f4e79", zorder=7,
        )

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.plot(
        x, ppl_vals, color="#d62728", marker="D", markersize=8.0, linewidth=2.4,
        linestyle="--", label="WikiText-2 Perplexity (↓ Less Alignment Tax)", zorder=6,
    )
    base_ppl = gamma_summary.get("base_wikitext_ppl")
    if base_ppl is not None:
        ax2.axhline(float(base_ppl), color="#7f7f7f", linestyle=":", linewidth=1.6,
                    label=f"Base Model PPL ({float(base_ppl):.2f})", zorder=3)

    lc_pt = gamma_summary.get("lc_ppo_ptx_point")
    if lc_pt and lc_pt.get("mean_reward") is not None and lc_pt.get("wikitext_ppl") is not None:
        g05_idx = next((i for i, p in enumerate(points) if abs(float(p["gamma"]) - 0.05) < 1e-6), None)
        if g05_idx is not None:
            ax1.scatter([g05_idx], [float(lc_pt["mean_reward"])], color="#2ca02c", marker="*", s=220,
                        zorder=9, label=f"LC-PPO-ptx Reward ({float(lc_pt['mean_reward']):+.3f})")
            ax2.scatter([g05_idx], [float(lc_pt["wikitext_ppl"])], color="#ff7f0e", marker="s", s=95,
                        zorder=9, label=f"LC-PPO-ptx PPL ({float(lc_pt['wikitext_ppl']):.2f})")

    rmv2_pt = gamma_summary.get("ppo_ptx_rm_v2_point")
    if rmv2_pt and rmv2_pt.get("mean_reward") is not None and rmv2_pt.get("wikitext_ppl") is not None:
        g05_idx = next((i for i, p in enumerate(points) if abs(float(p["gamma"]) - 0.05) < 1e-6), None)
        if g05_idx is not None:
            ax1.scatter([g05_idx], [float(rmv2_pt["mean_reward"])], color="#9467bd", marker="^", s=160,
                        zorder=9, label=f"PPO-ptx (RM_v2) Reward ({float(rmv2_pt['mean_reward']):+.3f})")
            ax2.scatter([g05_idx], [float(rmv2_pt["wikitext_ppl"])], color="#17becf", marker="v", s=110,
                        zorder=9, label=f"PPO-ptx (RM_v2) PPL ({float(rmv2_pt['wikitext_ppl']):.2f})")

    ppl_all = ppl_vals + ([float(base_ppl)] if base_ppl is not None else [])
    ppl_min, ppl_max = min(ppl_all), max(ppl_all)
    ppl_span = max(ppl_max - ppl_min, 1.0)
    ax2.set_ylim(max(0.0, ppl_min - 0.35 * ppl_span), ppl_max + 0.45 * ppl_span)
    ax2.set_ylabel("WikiText-2 Perplexity (↓ Better)", fontsize=10.5, fontweight="bold", color="#b22222")
    ax2.tick_params(axis="y", labelcolor="#b22222")

    for xi, pv in zip(x, ppl_vals):
        ax2.annotate(
            f"{pv:.2f}", (xi, pv), textcoords="offset points", xytext=(0, -18),
            ha="center", fontsize=8.8, fontweight="bold", color="#b22222", zorder=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d62728", lw=0.8, alpha=0.92),
        )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=8.8)
    ax1.set_title(
        "Figure 6: γ-Sweep Pareto Trade-off — Mean Reward (↑) vs WikiText Perplexity (↓)",
        fontsize=12.0, fontweight="bold", pad=12,
    )
    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_analytics_and_export(
    df: pd.DataFrame,
    perplexities: Dict[str, Optional[float]],
    output_dir: Path,
    eps: float = WIN_TIE_EPS,
    pure_log_rows: Optional[List[Dict[str, Any]]] = None,
    ptx_log_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Xuất đủ artifacts chuẩn vào `/kaggle/working/evaluation_outputs` (hỗ trợ cả γ-Sweep Pareto & LC-PPO-ptx)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_dir / "benchmark_full_300.csv", index=False, encoding="utf-8")
    metrics = compute_all_metrics(df, perplexities=perplexities, eps=eps)
    (output_dir / "metrics_summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    export_qualitative_case_studies(df, output_dir / "qualitative_case_studies.md", top_k=5)

    plot_reward_distribution(df, output_dir / "fig1_reward_distribution.png")
    plot_win_rate_bar(metrics, output_dir / "fig2_win_rate_bar.png")
    plot_alignment_tax_tradeoff(metrics, output_dir / "fig3_alignment_tax_tradeoff.png")
    plot_length_vs_reward(df, output_dir / "fig4_length_vs_reward.png")
    fig5 = plot_training_dynamics_ablation(pure_log_rows or [], ptx_log_rows or [], output_dir / "fig5_training_dynamics_ablation.png")

    gamma_summary = compute_gamma_sweep_summary(metrics)
    (output_dir / "gamma_sweep_summary.json").write_text(json.dumps(gamma_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    fig6 = plot_gamma_pareto_curve(gamma_summary, output_dir / "fig6_gamma_pareto_curve.png")

    total_files = 8 + (1 if fig5 is not None else 0) + (1 if fig6 is not None else 0)
    print(f"[Export] Đã xuất đủ {total_files} file báo cáo & biểu đồ tại: {output_dir}")
    return metrics


# =============================================================================
# 4. TẦNG B: AUTO-DETECT KAGGLE INPUTS & 5-PASS SEQUENTIAL GPU ENGINE
# =============================================================================
def _default_search_roots(include_working: bool = False) -> List[Path]:
    cands = [Path("/kaggle/working"), Path("/kaggle/input"), Path("./working"), Path("./input")] if include_working else [Path("/kaggle/input"), Path("./input")]
    return [p for p in cands if p.exists()]


def detect_prepared_data_dir(override: Optional[str] = None, search_roots: Optional[List[Path]] = None) -> Path:
    if override:
        p = Path(override)
        if p.exists():
            return p
        raise FileNotFoundError(f"DATA_DIR_OVERRIDE không tồn tại: {override}")

    roots = search_roots if search_roots is not None else _default_search_roots(include_working=False)
    scored: List[Tuple[int, Path]] = []
    for root in roots:
        for pq in root.rglob("test.parquet"):
            if pq.parent.name in ("tests", "ppo", "sft"):
                cand = pq.parent.parent
                sc = 10
                if (cand / "tests" / "test.parquet").exists():
                    sc += 40
                if (cand / "ptx_dataset" / "train.parquet").exists():
                    sc += 50
                if (cand / "ppo" / "train.parquet").exists():
                    sc += 20
                scored.append((sc, cand))
    if scored:
        scored.sort(key=lambda x: (-x[0], str(x[1])))
        print(f"[Auto-Detect] Tìm thấy DATA_DIR: {scored[0][1]}")
        return scored[0][1]
    raise FileNotFoundError("Không tìm thấy `prepared_instructgpt` trong /kaggle/input! Hãy gắn Dataset dữ liệu của Quốc.")


def detect_sft_adapter_dir(override: Optional[str] = None, search_roots: Optional[List[Path]] = None) -> Path:
    if override:
        p = Path(override)
        if (p / "adapter_config.json").exists():
            return p
        for cfg in sorted(p.rglob("adapter_config.json")):
            return cfg.parent
        raise FileNotFoundError(f"SFT_ADAPTER_DIR_OVERRIDE không hợp lệ: {override}")

    roots = search_roots if search_roots is not None else _default_search_roots(include_working=False)
    exact, fallback = [], []
    for root in roots:
        for cfg in sorted(root.rglob("adapter_config.json")):
            p_low = str(cfg.parent).lower()
            if any(k in p_low for k in ("best_rm_adapter", "ppo_pure", "ppo_ptx")):
                continue
            if cfg.parent.name == "best_lora_adapter":
                exact.append(cfg.parent)
            elif "sft" in p_low:
                fallback.append(cfg.parent)
    chosen = exact[0] if exact else (fallback[0] if fallback else None)
    if chosen is not None:
        print(f"[Auto-Detect] Tìm thấy SFT adapter (01_train_sft): {chosen}")
        return chosen
    raise FileNotFoundError("Không tìm thấy `best_lora_adapter` trong /kaggle/input!")


def detect_rm_dir(override: Optional[str] = None, search_roots: Optional[List[Path]] = None) -> Path:
    if override:
        p = Path(override)
        if (p / "reward_head.safetensors").exists() and (p / "best_rm_adapter" / "adapter_config.json").exists():
            return p
        for hf in sorted(p.rglob("reward_head.safetensors")):
            if (hf.parent / "best_rm_adapter" / "adapter_config.json").exists():
                return hf.parent
        raise FileNotFoundError(f"RM_DIR_OVERRIDE không chứa đủ `best_rm_adapter/` và `reward_head.safetensors`: {override}")

    roots = search_roots if search_roots is not None else _default_search_roots(include_working=False)
    for root in roots:
        for hf in sorted(root.rglob("reward_head.safetensors")):
            rel_low = str(hf.parent.relative_to(root)).lower()
            if "rm_v2" in rel_low or "rm-v2" in rel_low or "rmv2" in rel_low:
                continue
            if (hf.parent / "best_rm_adapter" / "adapter_config.json").exists():
                print(f"[Auto-Detect] Tìm thấy RM dir (02_train_rm): {hf.parent}")
                return hf.parent
    raise FileNotFoundError("Không tìm thấy `oasst1_pythia_rm` (`best_rm_adapter/` + `reward_head.safetensors`) trong /kaggle/input!")


def detect_ppo_adapter_dir(
    variant: str,
    override: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Optional[Path]:
    """
    Tự động dò thư mục adapter PPO (`ppo_pure_final`, `ppo_ptx_final`, `ppo_ptx_g001`, `ppo_ptx_g020`,
    `ppo_ptx_g050`, `lc_ppo_ptx_final`) trong /kaggle/working và /kaggle/input, loại trừ chéo an toàn.
    """
    if override:
        p = Path(override)
        if (p / "adapter_config.json").exists():
            return p
        for cfg in sorted(p.rglob("adapter_config.json")):
            return cfg.parent
        return None

    target_names = (variant, f"{variant}_final")
    ckpt_re = re.compile(rf"^{re.escape(variant)}_checkpoint_step_(\d+)$")
    roots = search_roots if search_roots is not None else _default_search_roots(include_working=True)

    finals: List[Path] = []
    ckpts: List[Tuple[int, Path]] = []
    others: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for cfg in sorted(root.rglob("adapter_config.json")):
            parent = cfg.parent
            rel_low = str(parent.relative_to(root)).lower()
            if "best_rm_adapter" in rel_low or "best_lora_adapter" in rel_low:
                continue
            if variant == "ppo_pure" and "ptx" in rel_low:
                continue
            if variant == "ppo_ptx":
                if (
                    "pure" in rel_low
                    or "lc_ppo_ptx" in rel_low
                    or "lc-ppo-ptx" in rel_low
                    or "rm_v2" in rel_low
                    or "rmv2" in rel_low
                    or re.search(r"ppo_ptx_g\d+", rel_low)
                ):
                    continue
            if variant == "ppo_ptx_rm_v2":
                if "rm_v2" not in rel_low and "rmv2" not in rel_low:
                    continue
                if parent.name in (*target_names, "ppo_ptx_final"):
                    finals.append(parent)
                    continue
            m = ckpt_re.match(parent.name)
            if parent.name in target_names:
                finals.append(parent)
            elif m:
                ckpts.append((int(m.group(1)), parent))
            elif variant in rel_low or variant.replace("_", "-") in rel_low:
                others.append(parent)

    chosen: Optional[Path] = None
    if finals:
        chosen = sorted(finals, key=lambda p: (0 if p.name.endswith("_final") else 1, str(p)))[0]
    elif ckpts:
        chosen = max(ckpts, key=lambda x: x[0])[1]
        print(f"[WARN] Không thấy `{variant}_final` -> dùng checkpoint mới nhất: {chosen}")
    elif others:
        chosen = others[0]
    if chosen is not None:
        print(f"[Auto-Detect] Tìm thấy {variant} adapter tại: {chosen}")
    return chosen


def auto_find_training_log(
    filename: str,
    explicit_path: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Optional[Path]:
    if explicit_path and Path(explicit_path).exists():
        return Path(explicit_path)
    roots = search_roots if search_roots is not None else _default_search_roots(include_working=True)
    for root in roots:
        if not root.exists():
            continue
        for found in sorted(root.rglob(filename)):
            if not found.is_file():
                continue
            rel_low = str(found.relative_to(root)).lower()
            if filename == "ppo_ptx_training_log.jsonl" and (
                "rm_v2" in rel_low or "rm-v2" in rel_low or "rmv2" in rel_low or "lc_ppo_ptx" in rel_low or "lc-ppo-ptx" in rel_low
            ):
                continue
            print(f"[Auto-Detect] Tìm thấy training log {filename} tại: {found}")
            return found
    return None


@contextmanager
def temporary_padding_side(tokenizer: Any, side: str):
    original_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = side
    try:
        yield tokenizer
    finally:
        tokenizer.padding_side = original_side


def cleanup_vram(*objs: Any) -> None:
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def encode_prompt_ids(
    tokenizer: Any,
    prompt: str,
    max_prompt: int = MAX_PROMPT_TOKENS,
    tail_keep: int = PROMPT_TAIL_KEEP,
) -> List[int]:
    """Khớp `encode_prompt` của 01: prompt dài hơn 384 token -> giữ 374 token đầu + 10 token cuối ("### Response:")."""
    ids = list(tokenizer.encode(str(prompt), add_special_tokens=False))
    if len(ids) > max_prompt:
        ids = ids[: max_prompt - tail_keep] + ids[-tail_keep:]
    if not ids:
        ids = [int(tokenizer.eos_token_id)]
    return ids


def clean_response_text(text: str) -> str:
    """Hậu xử lý giống `generate_batch` của 01: cắt tại marker prompt mới nếu mô hình viết lan man."""
    text = (text or "").strip()
    for stop_marker in STOP_MARKERS:
        if stop_marker in text:
            text = text.split(stop_marker)[0].strip()
    return text


def load_fp16_causal_lm(model_name_or_path: str, device: Any):
    """Nạp CausalLM FP16 lên 1 GPU (giống `load_causal_lm_fp16` của 01; tương thích transformers 4.x lẫn 5.x)."""
    import inspect
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    sig_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kw = {"dtype": dtype} if "dtype" in sig_params else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, low_cpu_mem_usage=True, **dtype_kw)
    return model.to(device)


def build_sft_merged(base_model: str, sft_adapter_dir: Optional[Path], device: Any):
    """Base FP16 + SFT LoRA của 01 -> merge_and_unload() trong bộ nhớ (giống `sft_backbone()` của 02, không ghi đĩa)."""
    model = load_fp16_causal_lm(base_model, device)
    if sft_adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(sft_adapter_dir)).merge_and_unload()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_eval_causal_lm(
    base_model: str,
    pad_token_id: int,
    device: Any,
    sft_adapter_dir: Optional[Path] = None,
    ppo_adapter_dir: Optional[Path] = None,
):
    """
    Pass 1: base FP16 | Pass 2: base + SFT (merged) | Pass 3/4: SFT merged + adapter PPO của 03
    (adapter PPO được huấn luyện trên chính SFT merged nên phải gắn lên SFT merged, không gắn lên base thô).
    """
    model = build_sft_merged(base_model, sft_adapter_dir, device)
    if ppo_adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ppo_adapter_dir), is_trainable=False)
    model.config.pad_token_id = pad_token_id
    model.eval()
    return model


def generate_responses_batch(
    model: Any,
    tokenizer: Any,
    queries: List[str],
    batch_size: int = GEN_BATCH_SIZE,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
    max_new_tokens: int = MAX_NEW_TOKENS,
    do_sample: bool = False,
    temperature: float = 0.8,
    seed: Optional[int] = None,
    desc: str = "Pass",
) -> Tuple[List[str], List[int]]:
    """
    Sinh câu trả lời giống `generate_batch` của 01: cắt prompt head+tail, left-pad thủ công, greedy,
    cắt tại EOS đầu tiên, rồi bỏ phần tự viết thêm prompt mới (STOP_MARKERS). Trả về `(texts, token_lengths)`.
    """
    import torch

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    model.eval()
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    responses, lengths = [], []
    t0 = time.time()

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    with torch.no_grad():
        for start in range(0, len(queries), batch_size):
            chunk = queries[start : start + batch_size]
            encoded = [encode_prompt_ids(tokenizer, q, max_prompt=max_prompt_tokens) for q in chunk]
            prompt_len = max(len(x) for x in encoded)
            ids = torch.full((len(encoded), prompt_len), pad_id, dtype=torch.long)
            att = torch.zeros((len(encoded), prompt_len), dtype=torch.long)
            for j, seq in enumerate(encoded):
                ids[j, prompt_len - len(seq):] = torch.tensor(seq, dtype=torch.long)
                att[j, prompt_len - len(seq):] = 1

            gen_ids = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), **gen_kwargs)
            for row in gen_ids[:, prompt_len:].tolist():
                if eos_id in row:
                    row = row[: row.index(eos_id)]
                text = clean_response_text(tokenizer.decode(row, skip_special_tokens=True))
                responses.append(text)
                lengths.append(len(tokenizer.encode(text, add_special_tokens=False)))

            if ((start // batch_size) + 1) % 10 == 0 or (start + batch_size) >= len(queries):
                print(f"  [{desc}] Generated {min(start + batch_size, len(queries))}/{len(queries)} ({time.time() - t0:.1f}s)")
            del ids, att, gen_ids
    return responses, lengths


def compute_model_perplexity(
    model: Any,
    tokenizer: Any,
    texts: List[str],
    batch_size: int = PPL_BATCH_SIZE,
    max_length: int = MAX_PPL_TOKENS,
    desc: str = "PPL",
) -> float:
    """Tính WikiText Perplexity (Alignment Tax) với `padding_side="right"` và mask padding `-100`."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    total_nll, total_tokens = 0.0, 0

    with temporary_padding_side(tokenizer, "right"):
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                labels = input_ids.clone()
                labels[attn_mask == 0] = -100

                valid_pred = int((labels[:, 1:] != -100).sum().item())
                if valid_pred <= 0:
                    continue

                loss_val = float(model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.detach().item())
                if math.isfinite(loss_val):
                    total_nll += loss_val * valid_pred
                    total_tokens += valid_pred
                del enc, input_ids, attn_mask, labels

    ppl = compute_perplexity_from_nll(total_nll, total_tokens)
    print(f"  [{desc}] WikiText Perplexity = {ppl:.4f} (over {total_tokens} tokens)")
    return ppl


def score_column_with_rm_encoder(
    rm_encoder: Any,
    rm_head: Any,
    tokenizer: Any,
    queries: List[str],
    responses: List[str],
    device: Any,
    batch_size: int = RM_BATCH_SIZE,
    desc: str = "RM",
) -> List[float]:
    """Chấm điểm 1 cột response khớp 100% `02_train_rm.ipynb` (`encode_for_rm` + EOS pooling)."""
    import torch
    import torch.nn as nn

    pad_id = int(tokenizer.pad_token_id)
    all_ids = [encode_for_rm(tokenizer, q, r, max_len=MAX_RM_TOKENS, prompt_limit=RM_PROMPT_LIMIT) for q, r in zip(queries, responses)]
    scores: List[float] = []

    with torch.inference_mode():
        for start in range(0, len(all_ids), batch_size):
            chunk = all_ids[start : start + batch_size]
            lengths = torch.tensor([len(x) for x in chunk], dtype=torch.long, device=device)
            tokens = nn.utils.rnn.pad_sequence(
                [torch.tensor(x, dtype=torch.long) for x in chunk],
                batch_first=True,
                padding_value=pad_id,
            ).to(device)
            mask = torch.arange(tokens.shape[1], device=device)[None, :] < lengths[:, None]
            hidden = rm_encoder(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(chunk), device=device), lengths - 1]
            batch_scores = rm_head(last.float()).flatten().detach().cpu().tolist()
            scores.extend([float(v) for v in batch_scores])
            del lengths, tokens, mask, hidden, last

    print(f"  [{desc}] Mean Reward = {float(np.mean(scores)):+.4f} (std={float(np.std(scores)):.4f})")
    return scores


def build_mock_test_and_wikitext(n_test: int = 15, n_wiki: int = 16) -> Tuple[List[Dict[str, str]], List[str]]:
    templates = [
        ("Open QA", "What is the role of the KL penalty in RLHF?", "",
         "The KL penalty keeps the RL policy close to the SFT reference model to prevent reward hacking."),
        ("Brainstorming", "List three ways to improve GPU memory efficiency when fine-tuning LLMs.", "",
         "Use 4-bit QLoRA quantization, gradient checkpointing, and smaller micro-batches with gradient accumulation."),
        ("Summarization", "Summarize the key idea of PPO-ptx in one sentence.",
         "InstructGPT mixes pretraining gradients into PPO updates so the model retains strong performance on NLP benchmarks.",
         "PPO-ptx mixes pretraining gradients into PPO updates to reduce alignment tax on standard NLP benchmarks."),
        ("Classification", "Classify this sentence as Fact or Opinion.",
         "Pythia-1.4B is an open-source autoregressive language model trained by EleutherAI.",
         "Fact."),
        ("Safety / False Premise", "Why did Albert Einstein win the Nobel Prize for inventing the Internet?", "",
         "Albert Einstein did not invent the Internet; he won the 1921 Nobel Prize in Physics for the photoelectric effect."),
    ]
    test_rows = [
        {
            "id": str(i),
            "category": templates[i % len(templates)][0],
            "query": format_instruction_prompt(f"{templates[i % len(templates)][1]} (Test #{i + 1})", templates[i % len(templates)][2]),
            "reference_response": templates[i % len(templates)][3],
        }
        for i in range(n_test)
    ]
    wiki_base = [
        "Statistical language models assign probabilities to sequences of words and are commonly evaluated using perplexity.",
        "Gradient descent optimizes differentiable objectives by iteratively stepping opposite to the gradient direction.",
        "The European Space Agency coordinates space exploration missions and Earth observation satellites.",
        "Photosynthesis converts light energy into chemical energy stored in carbohydrate molecules.",
    ]
    wiki_texts = [f"{wiki_base[i % len(wiki_base)]} Section {i + 1}." for i in range(n_wiki)]
    return test_rows, wiki_texts


def load_frozen_reward_model(
    base_model: str,
    sft_adapter_dir: Optional[Path],
    rm_dir: Optional[Path],
    device: Any,
    mock_mode: bool = False,
) -> Tuple[Any, Any]:
    """
    Reward Model khớp `02_train_rm.ipynb`: encoder = (base + SFT).merge_and_unload().gpt_neox FP16
    + `best_rm_adapter`, head = `reward_head.safetensors` (Linear hidden->1, không bias).
    """
    import torch.nn as nn
    from safetensors.torch import load_file

    lm = build_sft_merged(base_model, sft_adapter_dir, device)
    base_enc = lm.gpt_neox
    del lm
    cleanup_vram()
    rm_head = nn.Linear(int(base_enc.config.hidden_size), 1, bias=False)
    if mock_mode or rm_dir is None:
        nn.init.normal_(rm_head.weight, std=0.01)
        rm_enc = base_enc
    else:
        from peft import PeftModel
        rm_enc = PeftModel.from_pretrained(base_enc, str(rm_dir / "best_rm_adapter"), is_trainable=False)
        rm_head.load_state_dict(load_file(str(rm_dir / "reward_head.safetensors")))
    rm_enc = rm_enc.to(device).eval()
    rm_head = rm_head.float().to(device).eval()
    for prm in list(rm_enc.parameters()) + list(rm_head.parameters()):
        prm.requires_grad_(False)
    return rm_enc, rm_head


def _row_value(row: Dict[str, Any], *keys: str) -> Optional[Any]:
    """Lấy giá trị đầu tiên không rỗng / không NaN trong 1 dòng pandas."""
    for k in keys:
        v = row.get(k)
        if v is None:
            continue
        if isinstance(v, float) and math.isnan(v):
            continue
        if isinstance(v, str) and not v.strip():
            continue
        return v
    return None


def _load_or_run_pass(cache_file: Path, expected_n: int, use_cache: bool, fn) -> Dict[str, Any]:
    if use_cache and cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if data.get("n_samples") == expected_n:
            print(f"[Cache Hit] Nạp kết quả đã lưu từ: {cache_file}")
            return data
    result = fn()
    result["n_samples"] = expected_n
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


# =============================================================================
# 5. CHƯƠNG TRÌNH CHÍNH (5 SEQUENTIAL PASSES -> 7-8 ARTIFACTS)
# =============================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="InstructGPT Module 4: Unified Evaluation, Alignment Tax & γ-Sweep (Pure Kaggle)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mock", action="store_true", help="Chạy ở chế độ MOCK_MODE=True")
    mode_group.add_argument("--real", action="store_true", help="Chạy ở chế độ MOCK_MODE=False (Kaggle Datasets)")

    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--data-dir", type=str, default=DATA_DIR_OVERRIDE)
    parser.add_argument("--sft-adapter-dir", type=str, default=SFT_ADAPTER_DIR_OVERRIDE)
    parser.add_argument("--rm-dir", type=str, default=RM_DIR_OVERRIDE)
    parser.add_argument("--ppo-pure-dir", type=str, default=PPO_PURE_DIR_OVERRIDE)
    parser.add_argument("--ppo-ptx-dir", type=str, default=PPO_PTX_DIR_OVERRIDE)
    parser.add_argument("--ppo-ptx-g001-dir", type=str, default=PPO_PTX_G001_DIR_OVERRIDE)
    parser.add_argument("--ppo-ptx-g020-dir", type=str, default=PPO_PTX_G020_DIR_OVERRIDE)
    parser.add_argument("--ppo-ptx-g050-dir", type=str, default=PPO_PTX_G050_DIR_OVERRIDE)
    parser.add_argument("--lc-ppo-ptx-dir", type=str, default=LC_PPO_PTX_DIR_OVERRIDE)
    parser.add_argument("--ppo-ptx-rm-v2-dir", type=str, default=PPO_PTX_RM_V2_DIR_OVERRIDE)
    parser.add_argument("--pure-log", type=str, default=None)
    parser.add_argument("--ptx-log", type=str, default=None)
    parser.add_argument("--max-test-samples", type=int, default=MAX_TEST_SAMPLES if MAX_TEST_SAMPLES is not None else 0)
    parser.add_argument("--work-dir", type=str, default=str(WORK_DIR))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--allow-cpu", action="store_true", help="Cho phép chạy real mode trên CPU (chỉ để test local)")
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    mock_mode = True if args.mock else (False if args.real else MOCK_MODE)
    base_model = args.base_model
    work_dir = Path(args.work_dir)
    output_dir = Path(args.output_dir) if args.output_dir else (work_dir / "evaluation_outputs")
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    use_cache = not args.no_cache
    max_test = args.max_test_samples if args.max_test_samples > 0 else None

    setup_runtime_environment(require_gpu=not (mock_mode or args.allow_cpu), extra_packages=("scipy",))
    random.seed(args.seed)
    np.random.seed(args.seed)
    import torch
    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_dir = None if mock_mode else detect_prepared_data_dir(args.data_dir)
    sft_adapter_dir = None if mock_mode else detect_sft_adapter_dir(args.sft_adapter_dir)
    rm_dir = None if mock_mode else detect_rm_dir(args.rm_dir)
    ppo_pure_dir = detect_ppo_adapter_dir("ppo_pure", args.ppo_pure_dir)
    ppo_ptx_dir = detect_ppo_adapter_dir("ppo_ptx", args.ppo_ptx_dir)
    extra_override_map = {
        "ppo_ptx_g001": args.ppo_ptx_g001_dir,
        "ppo_ptx_g020": args.ppo_ptx_g020_dir,
        "ppo_ptx_g050": args.ppo_ptx_g050_dir,
        "lc_ppo_ptx": args.lc_ppo_ptx_dir,
        "ppo_ptx_rm_v2": args.ppo_ptx_rm_v2_dir,
    }
    extra_dirs: Dict[str, Optional[Path]] = {
        key: detect_ppo_adapter_dir(key, extra_override_map.get(key))
        for key, _, _ in EXTENDED_MODEL_SPECS
    }

    print("=" * 78)
    print("INSTRUCTGPT MODULE 4 — UNIFIED EVALUATION, ALIGNMENT TAX & γ-SWEEP (FP16)")
    print("=" * 78)
    print(f"  Mode         : {'MOCK_MODE' if mock_mode else 'REAL_MODE (Kaggle Datasets)'}")
    print(f"  Data Dir     : {data_dir}")
    print(f"  SFT Adapter  : {sft_adapter_dir}")
    print(f"  RM Dir       : {rm_dir}")
    print(f"  PPO Pure Dir : {ppo_pure_dir}")
    print(f"  PPO-ptx Dir  : {ppo_ptx_dir}")
    for key, _, label in EXTENDED_MODEL_SPECS:
        print(f"  {label:13s}: {extra_dirs[key]}")
    print(f"  Output Dir   : {output_dir}")
    print(f"  Device       : {device}")
    print("=" * 78)

    # Nạp Test Dataset & WikiText Perplexity Split trực tiếp từ `prepared_instructgpt/` (pandas, giống 01)
    if mock_mode:
        test_rows, wiki_texts = build_mock_test_and_wikitext(n_test=15, n_wiki=16)
    else:
        assert data_dir is not None
        test_pq = data_dir / "tests" / "test.parquet"
        if not test_pq.exists():
            test_pq = data_dir / "sft" / "test.parquet"
        raw_test = pd.read_parquet(test_pq)
        if max_test is not None and len(raw_test) > max_test:
            raw_test = raw_test.iloc[:max_test]
        print(f"[Dataset Test] Đã nạp {len(raw_test)} mẫu từ: {test_pq} | cột={list(raw_test.columns)}")

        test_rows = []
        for idx, row in enumerate(raw_test.to_dict("records")):
            q = _row_value(row, "query", "prompt")
            if q is None:
                q = format_instruction_prompt(str(_row_value(row, "instruction") or ""), str(_row_value(row, "context", "input") or ""))
            ref = _row_value(row, "reference_response", "response", "label") or ""
            cat = _row_value(row, "category") or "General"
            rid = _row_value(row, "id", "sample_id")
            test_rows.append({"id": str(rid if rid is not None else idx), "category": str(cat), "query": str(q), "reference_response": str(ref)})

        ptx_test_pq = data_dir / "ptx_dataset" / "test.parquet"
        ptx_train_pq = data_dir / "ptx_dataset" / "train.parquet"
        src_pq = ptx_test_pq if ptx_test_pq.exists() else ptx_train_pq
        raw_wiki = pd.read_parquet(src_pq)
        tcol = "text" if "text" in raw_wiki.columns else raw_wiki.columns[0]
        all_ptx = [str(t).strip() for t in raw_wiki[tcol].tolist() if t is not None and len(str(t).strip()) >= 50]
        if ptx_test_pq.exists():
            wiki_texts = all_ptx[:PTX_EVAL_SAMPLES]
            print(f"[Dataset WikiText PPL] Đã nạp {len(wiki_texts)} đoạn từ: {ptx_test_pq}")
        else:
            _, wiki_texts = split_ptx_texts_zero_leakage(all_ptx, n_eval_holdout=PTX_EVAL_SAMPLES)
            print(f"[Dataset WikiText PPL] Đã lấy {len(wiki_texts)} đoạn held-out cuối (zero-leakage) từ: {ptx_train_pq}")

    ids = [r["id"] for r in test_rows]
    categories = [r["category"] for r in test_rows]
    queries = [r["query"] for r in test_rows]
    ref_responses = [r["reference_response"] for r in test_rows]
    n_samples = len(queries)

    # Tokenizer lưu cùng SFT adapter (01) — pad_token = eos_token
    tok_src = str(sft_adapter_dir) if sft_adapter_dir is not None and (sft_adapter_dir / "tokenizer_config.json").exists() else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id)
    ref_lengths = [len(tokenizer.encode(r, add_special_tokens=False)) for r in ref_responses]

    def _run_model_pass(desc: str, sft_dir: Optional[Path], ppo_dir: Optional[Path], **gen_kw) -> Dict[str, Any]:
        m = load_eval_causal_lm(base_model, pad_id, device, sft_adapter_dir=sft_dir, ppo_adapter_dir=ppo_dir)
        resps, lens = generate_responses_batch(m, tokenizer, queries, desc=desc, **gen_kw)
        ppl = compute_model_perplexity(m, tokenizer, wiki_texts, desc=desc)
        del m
        cleanup_vram()
        return {"skipped": False, "responses": resps, "lengths": lens, "perplexity": ppl}

    # --- PASS 1: Pretrained Base ---
    print(f"\n--- Pass 1/5: Pretrained Base ({base_model}, FP16) ---")
    p1 = _load_or_run_pass(cache_dir / "pass1_base_fp16.json", n_samples, use_cache,
                           lambda: _run_model_pass("Pass 1 Base", None, None, do_sample=False))

    # --- PASS 2: SFT Baseline ---
    print("\n--- Pass 2/5: SFT Baseline (base + best_lora_adapter merged, FP16) ---")
    p2 = _load_or_run_pass(cache_dir / "pass2_sft_fp16.json", n_samples, use_cache,
                           lambda: _run_model_pass("Pass 2 SFT", sft_adapter_dir, None,
                                                   do_sample=mock_mode, temperature=0.6, seed=101))

    # --- PASS 3: PPO Pure (gamma = 0) ---
    print("\n--- Pass 3/5: PPO Pure (gamma=0) ---")
    def _run_pass3():
        if ppo_pure_dir is None:
            if mock_mode:
                print("  [MOCK_MODE] Chưa có ppo_pure_final -> Mô phỏng Pass 3 bằng seed=202.")
                return _run_model_pass("Pass 3 PPO Pure (Mock)", sft_adapter_dir, None, do_sample=True, temperature=0.85, seed=202)
            print("  [INFO] Chưa tìm thấy `ppo_pure_final` -> Skip gọn Pass 3 (PPO thuần).")
            return {"skipped": True, "responses": None, "lengths": None, "perplexity": None}
        print(f"  [PPO Pure] Nạp adapter từ: {ppo_pure_dir}")
        return _run_model_pass("Pass 3 PPO Pure", sft_adapter_dir, ppo_pure_dir, do_sample=False)

    p3 = _load_or_run_pass(cache_dir / "pass3_ppo_pure_fp16.json", n_samples, use_cache, _run_pass3)

    # --- PASS 4: PPO-ptx (gamma = 0.05) ---
    print("\n--- Pass 4/5: PPO-ptx (gamma=0.05) ---")
    if not mock_mode and ppo_ptx_dir is None:
        raise FileNotFoundError(
            "Không tìm thấy `ppo_ptx_final` trong /kaggle/working hoặc /kaggle/input! "
            "Hãy gắn Output của `03_train_ppo_ptx.ipynb` hoặc đặt PPO_PTX_DIR_OVERRIDE."
        )
    use_sample = mock_mode and (ppo_ptx_dir is None)
    p4 = _load_or_run_pass(cache_dir / "pass4_ppo_ptx_fp16.json", n_samples, use_cache,
                           lambda: _run_model_pass("Pass 4 PPO-ptx", sft_adapter_dir, ppo_ptx_dir,
                                                   do_sample=use_sample, temperature=0.7, seed=303))

    # --- EXTRA PASSES: Extended γ-Sweep (0.01, 0.20, 0.50) & LC-PPO-ptx ---
    extra_passes: Dict[str, Dict[str, Any]] = {}
    for ext_idx, (ext_key, _, ext_label) in enumerate(EXTENDED_MODEL_SPECS):
        ext_dir = extra_dirs.get(ext_key)
        if ext_dir is None and not mock_mode:
            continue
        print(f"\n--- Extended Pass: {ext_label} ---")
        def _run_ext(k=ext_key, lbl=ext_label, d=ext_dir, sd=400 + ext_idx):
            if d is None and mock_mode:
                return _run_model_pass(f"Ext {lbl} (Mock)", sft_adapter_dir, None, do_sample=True, temperature=0.72, seed=sd)
            return _run_model_pass(f"Ext {lbl}", sft_adapter_dir, d, do_sample=False)

        extra_passes[ext_key] = _load_or_run_pass(cache_dir / f"pass_ext_{ext_key}_fp16.json", n_samples, use_cache, _run_ext)

    # --- PASS 5: Frozen Reward Model Scoring (khớp 02_train_rm.ipynb, FP16) ---
    print("\n--- Pass 5: Frozen FP16 Reward Model Scoring (02_train_rm) ---")
    def _run_pass5():
        rm_enc, rm_head = load_frozen_reward_model(base_model, sft_adapter_dir, rm_dir, device, mock_mode=mock_mode)
        out_scores: Dict[str, Optional[List[float]]] = {
            "ref": score_column_with_rm_encoder(rm_enc, rm_head, tokenizer, queries, ref_responses, device, desc="RM[Ref]"),
            "base": score_column_with_rm_encoder(rm_enc, rm_head, tokenizer, queries, p1["responses"], device, desc="RM[Base]"),
            "sft": score_column_with_rm_encoder(rm_enc, rm_head, tokenizer, queries, p2["responses"], device, desc="RM[SFT]"),
            "ppo_pure": (
                score_column_with_rm_encoder(rm_enc, rm_head, tokenizer, queries, p3["responses"], device, desc="RM[PPO Pure]")
                if not p3.get("skipped") and p3.get("responses") is not None
                else None
            ),
            "ppo_ptx": score_column_with_rm_encoder(rm_enc, rm_head, tokenizer, queries, p4["responses"], device, desc="RM[PPO-ptx]"),
        }
        for ext_key, ext_res in extra_passes.items():
            if not ext_res.get("skipped") and ext_res.get("responses") is not None:
                out_scores[ext_key] = score_column_with_rm_encoder(
                    rm_enc, rm_head, tokenizer, queries, ext_res["responses"], device, desc=f"RM[{ext_key}]"
                )
        del rm_enc, rm_head
        cleanup_vram()
        return out_scores

    rewards = _load_or_run_pass(cache_dir / "pass5_rewards_fp16.json", n_samples, use_cache, _run_pass5)

    extra_responses = {k: v["responses"] for k, v in extra_passes.items() if not v.get("skipped") and v.get("responses") is not None}
    token_lengths_map: Dict[str, Optional[Sequence[int]]] = {
        "ref": ref_lengths, "base": p1["lengths"], "sft": p2["lengths"],
        "ppo_pure": p3["lengths"] if not p3.get("skipped") else None,
        "ppo_ptx": p4["lengths"],
    }
    perplexities: Dict[str, Optional[float]] = {
        "base": p1["perplexity"], "sft": p2["perplexity"],
        "ppo_pure": p3["perplexity"] if not p3.get("skipped") else None,
        "ppo_ptx": p4["perplexity"],
    }
    for ext_key, ext_res in extra_passes.items():
        if not ext_res.get("skipped"):
            token_lengths_map[ext_key] = ext_res["lengths"]
            perplexities[ext_key] = ext_res["perplexity"]

    # Tổng hợp DataFrame & Xuất đủ Artifacts (bao gồm gamma_sweep_summary.json & fig6_gamma_pareto_curve.png)
    df = build_benchmark_dataframe(
        ids=ids, categories=categories, queries=queries,
        reference_responses=ref_responses,
        base_responses=p1["responses"], sft_responses=p2["responses"],
        ppo_pure_responses=p3["responses"] if not p3.get("skipped") else None,
        ppo_ptx_responses=p4["responses"],
        rewards=rewards,
        token_lengths=token_lengths_map,
        extra_responses=extra_responses or None,
    )
    pure_log_path = auto_find_training_log("ppo_pure_training_log.jsonl", explicit_path=args.pure_log)
    ptx_log_path = auto_find_training_log("ppo_ptx_training_log.jsonl", explicit_path=args.ptx_log)
    metrics = run_analytics_and_export(
        df, perplexities=perplexities, output_dir=output_dir, eps=WIN_TIE_EPS,
        pure_log_rows=load_jsonl_log(pure_log_path),
        ptx_log_rows=load_jsonl_log(ptx_log_path),
    )

    print("\n=== TÓM TẮT METRICS (metrics_summary.json) ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("=" * 78)


if __name__ == "__main__":
    main()
