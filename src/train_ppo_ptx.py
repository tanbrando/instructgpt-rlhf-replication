#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module 3: InstructGPT PPO / PPO-ptx Training Pipeline (03_train_ppo_ptx.py)
Project: Reproducing "Training language models to follow instructions with human feedback"
         (InstructGPT — Ouyang et al., 2022)
Hardware Target: Kaggle Notebooks — 1x GPU T4 (16GB VRAM, 12h session limit)
Base Backbone: EleutherAI/pythia-1.4b, FP16 (giống 01_train_sft & 02_train_rm) + LoRA mới cho policy
RL Algorithm: PPO tự cài đặt bằng PyTorch thuần (không dùng `trl`) — chạy trên thư viện mặc định của Kaggle
              (torch 2.x + transformers 5.x + peft), không ghim / hạ phiên bản thư viện nào.

Đồng bộ với:
  - Notebook 01 (01_train_sft.ipynb):
      * prepared_instructgpt/ (ppo/train.parquet, sft/validation.parquet, ptx_dataset/train.parquet)
      * best_lora_adapter/ (SFT LoRA + tokenizer; pad_token = eos_token = '<|endoftext|>' id=0)
      * Cắt prompt như `encode_prompt`: giữ (384 - 10) token đầu + 10 token cuối ("### Response:\n")
  - Notebook 02 (02_train_rm.ipynb):
      * oasst1_pythia_rm/ (best_rm_adapter/ [FEATURE_EXTRACTION trên sft_merged.gpt_neox FP16] + reward_head.safetensors)
      * encode(): p[-320:] + y[:512-len(p)-1] + [eos_id], đọc reward tại token EOS cuối.

Pure Kaggle Input / Output Workflow:
  - Tự động dò 3 Kaggle Datasets trong /kaggle/input (dữ liệu, SFT adapter, RM).
  - Chỉ lưu LoRA adapter PPO + value head + log vào /kaggle/working (không ghi sft_merged ra đĩa, không push HF Hub).
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import gc
import re
import sys
import json
import math
import time
import shutil
import random
import hashlib
import warnings
import argparse
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", message=".*Cannot retrieve user information.*")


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
# 1. CẤU HÌNH HỆ THỐNG & KAGGLE DATASET INPUTS (KHỚP NOTEBOOK 01 & 02)
# =============================================================================
MOCK_MODE = False  # False: chạy thật bằng Kaggle Datasets của 01 & 02; True: smoke test 2 steps giả lập

KAGGLE_ENV = Path("/kaggle/working").exists()
WORK_DIR = Path("/kaggle/working") if KAGGLE_ENV else Path("./working")

BASE_MODEL = "EleutherAI/pythia-1.4b"

# Để None để tự động dò trong /kaggle/input, hoặc điền đường dẫn cụ thể nếu muốn chỉ định tay:
DATA_DIR_OVERRIDE: Optional[str] = None         # VD: "/kaggle/input/datasets/quctrnhu/dataset-instructgpt/prepared_instructgpt"
SFT_ADAPTER_DIR_OVERRIDE: Optional[str] = None  # VD: "/kaggle/input/.../instructgpt_sft_experiment/checkpoints/best_lora_adapter"
RM_DIR_OVERRIDE: Optional[str] = None           # VD: "/kaggle/input/.../oasst1_pythia_rm"

# Hệ số PTX (gamma) trong Phương trình (2) của InstructGPT (Ouyang et al., 2022):
# - PTX_COEF = 0.0  -> PPO thuần túy, lưu /kaggle/working/ppo_pure_final/
# - PTX_COEF = 0.05 -> PPO-ptx, lưu /kaggle/working/ppo_ptx_final/
# Bài báo dùng gamma = 27.8 với loss tổng theo token; ở đây cả PPO loss lẫn PTX loss đều là trung bình theo token
# nên gamma nhỏ hơn nhiều. PTX được cộng vào CÙNG loss của mỗi mini-batch PPO (đúng dạng mục tiêu Eq. 2).
PTX_COEF = 0.05

# Resume hỗ trợ phiên Kaggle 12h
START_STEP = 0
RESUME_FROM: Optional[str] = None  # VD: "/kaggle/input/<output-03>/ppo_ptx_checkpoint_step_100"
MAX_STEPS = 0                      # 0 = chạy hết 1 epoch prompt (4,000 / 16 = 250 steps); >0 để chạy thử ngắn
MAX_TRAIN_HOURS = 10.5             # Dừng an toàn & lưu `{variant}_final` trước giới hạn 12h của Kaggle

# Giới hạn token (khớp 01 & 02)
MAX_PROMPT_TOKENS = 384  # = MAX_PROMPT của 01_train_sft
PROMPT_TAIL_KEEP = 10    # = TAIL_KEEP của 01_train_sft (bảo toàn "\n### Response:\n")
MAX_NEW_TOKENS = 128     # = MAX_TARGET / MAX_NEW_TOKENS của 01_train_sft
MAX_RM_TOKENS = 512      # = MAX_LEN của 02_train_rm
RM_PROMPT_LIMIT = 320    # = PROMPT_LIMIT của 02_train_rm
RM_BATCH_SIZE = 4
MAX_PTX_TOKENS = 256
PTX_MINI_BATCH_SIZE = 2
PTX_HELD_OUT_EVAL = 200  # Chừa 200 đoạn cuối của ptx_dataset/train.parquet cho Module 4 đo Alignment Tax (0% leakage)

# Siêu tham số PPO (cùng ngữ nghĩa với trl.PPOConfig cũ)
ROLLOUT_BATCH_SIZE = 16  # số prompt / 1 PPO step
MINI_BATCH_SIZE = 4      # số chuỗi / 1 lần forward-backward
GRAD_ACCUM_STEPS = 2     # -> 1 lần optimizer.step() mỗi 8 chuỗi -> 2 update / PPO epoch
PPO_EPOCHS = 2
LEARNING_RATE = 1.41e-5
INIT_KL_COEF = 0.05      # beta ban đầu
ADAPTIVE_KL = True
KL_TARGET = 6.0
KL_HORIZON = 10000
CLIPRANGE = 0.2
CLIPRANGE_VALUE = 0.2
VF_COEF = 0.1
GAE_GAMMA = 1.0
GAE_LAMBDA = 0.95
MAX_GRAD_NORM = 1.0

# Sinh rollout: lấy mẫu chuẩn T=1, top_p=1 để log-prob dùng trong tỉ số PPO đúng với phân phối đã lấy mẫu.
GEN_TEMPERATURE = 1.0
GEN_TOP_P = 1.0

# Chuẩn hóa reward (InstructGPT §3.5: dịch bias của RM để demonstration có reward trung bình = 0)
REWARD_NORMALIZE = True
REWARD_NORM_SAMPLES = 200

# Cải tiến Soft Band Length Penalty (LC-PPO-ptx — docs/experiments/extended-protocol.md)
# Mặc định LENGTH_CONTROL = False để bảo toàn 100% hành vi baseline (PPO Pure / PPO-ptx).
LENGTH_CONTROL = False
LC_MIN_LEN = 30
LC_MAX_LEN = 90
LC_SHORT_COEF = 0.015
LC_LONG_COEF = 0.010
LC_MAX_PENALTY = 0.75

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0       # Tắt dropout để log-prob khi rollout và khi update cùng một hàm (ratio PPO = 1 ở bước đầu)
LORA_TARGET_MODULES = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]

SAVE_EVERY_REAL = 50
SAVE_EVERY_MOCK = 1
MAX_LOCAL_CKPTS = 2
MOCK_MAX_STEPS = 2
SEED = 42

# Chuẩn Prompt Template khớp 01_train_sft.ipynb (1 dấu \n giữa các mục)
PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n"
    "### Instruction:\n{instruction}\n"
    "### Input:\n{context}\n"
    "### Response:\n"
)


# =============================================================================
# 2. CÁC HÀM TIỆN ÍCH & AUTO-DETECT KAGGLE INPUTS (TESTABLE LOCAL KHÔNG CẦN GPU)
# =============================================================================
def format_instruction_prompt(instruction: str, context: str = "") -> str:
    """Định dạng cặp (instruction, context) theo chuẩn InstructGPT dùng chung toàn nhóm."""
    return PROMPT_TEMPLATE.format(
        instruction=(instruction or "").strip(),
        context=(context or "").strip(),
    )


def resolve_variant_name(ptx_coef: float, length_control: bool = False) -> str:
    """Trả về tên biến thể cho thư mục checkpoint & log: 'ppo_ptx', 'ppo_pure', 'lc_ppo_ptx' hoặc 'lc_ppo_pure'."""
    base = "ppo_ptx" if ptx_coef > 0.0 else "ppo_pure"
    return f"lc_{base}" if length_control else base


def compute_soft_band_length_penalty(
    length: int,
    min_len: int = LC_MIN_LEN,
    max_len: int = LC_MAX_LEN,
    short_coef: float = LC_SHORT_COEF,
    long_coef: float = LC_LONG_COEF,
    max_penalty: float = LC_MAX_PENALTY,
) -> float:
    """
    Tính Soft Band Length Penalty P_band(L) theo docs/experiments/extended-protocol.md:
        P_band(L) = min(P_max, lambda_short * max(0, L_min - L) + lambda_long * max(0, L - L_max))
    - Trong khoảng [min_len, max_len]: phạt = 0.0 (giữ nguyên tín hiệu RM gốc).
    - Ngoài khoảng [min_len, max_len]: phạt tuyến tính và chặn trần ở max_penalty.
    """
    if int(min_len) > int(max_len):
        raise ValueError(f"min_len ({min_len}) không được lớn hơn max_len ({max_len}).")
    valid_len = max(0, int(length))
    short_excess = max(0, int(min_len) - valid_len)
    long_excess = max(0, valid_len - int(max_len))
    raw_penalty = float(short_coef) * short_excess + float(long_coef) * long_excess
    return float(min(float(max_penalty), max(0.0, raw_penalty)))


def apply_length_controlled_reward(
    raw_reward: float,
    length: int,
    reward_bias: float = 0.0,
    enabled: bool = False,
    min_len: int = LC_MIN_LEN,
    max_len: int = LC_MAX_LEN,
    short_coef: float = LC_SHORT_COEF,
    long_coef: float = LC_LONG_COEF,
    max_penalty: float = LC_MAX_PENALTY,
) -> float:
    """
    Áp dụng chuẩn hóa reward (trừ reward_bias) và tùy chọn Soft Band Length Penalty:
        r_lc(x, y) = (r_theta(x, y) - b_demo) - P_band(|y|)  khi enabled=True
        r_base(x, y) = r_theta(x, y) - b_demo                khi enabled=False
    """
    centered = float(raw_reward) - float(reward_bias)
    if not enabled:
        return centered
    penalty = compute_soft_band_length_penalty(
        length=length,
        min_len=min_len,
        max_len=max_len,
        short_coef=short_coef,
        long_coef=long_coef,
        max_penalty=max_penalty,
    )
    return centered - penalty


def encode_prompt_ids(
    tokenizer: Any,
    prompt: str,
    max_prompt: int = MAX_PROMPT_TOKENS,
    tail_keep: int = PROMPT_TAIL_KEEP,
) -> List[int]:
    """
    Khớp `encode_prompt` của `01_train_sft.ipynb`: nếu prompt dài hơn `max_prompt`, giữ
    `max_prompt - tail_keep` token đầu + `tail_keep` token cuối để không mất marker "### Response:\\n".
    """
    ids = list(tokenizer.encode(str(prompt), add_special_tokens=False))
    if len(ids) > max_prompt:
        ids = ids[: max_prompt - tail_keep] + ids[-tail_keep:]
    if not ids:
        ids = [int(tokenizer.eos_token_id)]
    return ids


def encode_for_rm(
    tokenizer: Any,
    prompt: str,
    response: str,
    max_len: int = MAX_RM_TOKENS,
    prompt_limit: int = RM_PROMPT_LIMIT,
) -> List[int]:
    """
    Hàm mã hóa khớp Cell 7 của `02_train_rm.ipynb`:
      - Giữ tối đa `prompt_limit` (320) token CUỐI của prompt (bảo toàn marker `### Response:\\n`).
      - Nối phần đầu của `response.strip()` trong ngân sách `max_len - len(p) - 1`.
      - Luôn gắn `[tokenizer.eos_token_id]` ở cuối cùng để RM pool hidden state đúng tại EOS.
    """
    p_ids = tokenizer.encode(str(prompt), add_special_tokens=False)[-prompt_limit:]
    budget = max(0, max_len - len(p_ids) - 1)
    y_ids = tokenizer.encode(str(response).strip(), add_special_tokens=False)[:budget]
    return p_ids + y_ids + [int(tokenizer.eos_token_id)]


def truncate_response_at_eos(token_ids: Sequence[int], eos_token_id: int) -> List[int]:
    """
    Cắt response tại EOS đầu tiên (GIỮ EOS). Vì 01 đặt pad_token = eos_token (id 0), mọi token sau EOS
    do `generate()` đệm thêm đều bị bỏ. Response rỗng được thay bằng [EOS].
    """
    out: List[int] = []
    for t in token_ids:
        out.append(int(t))
        if int(t) == int(eos_token_id):
            break
    return out if out else [int(eos_token_id)]


def split_ptx_texts_zero_leakage(
    texts: List[str],
    n_eval_holdout: int = PTX_HELD_OUT_EVAL,
) -> Tuple[List[str], List[str]]:
    """
    Tách tập WikiText `ptx_dataset/train.parquet` thành (train_texts, eval_texts) không giao nhau
    khi dataset chưa có file `test.parquet` riêng, đảm bảo 0% leakage cho bước đo Alignment Tax.
    """
    if len(texts) <= n_eval_holdout:
        return texts, texts
    return texts[:-n_eval_holdout], texts[-n_eval_holdout:]


def _default_kaggle_search_roots() -> List[Path]:
    roots = []
    for candidate in (Path("/kaggle/input"), Path("./input"), Path(".")):
        if candidate.exists():
            roots.append(candidate)
    return roots


def _score_prepared_data_dir(cand_dir: Path) -> int:
    """Chấm điểm thư mục dữ liệu chuẩn của Notebook 01 (khớp `_score_instructgpt_data_dir`)."""
    if not (cand_dir / "ppo" / "train.parquet").exists():
        return -1
    score = 20
    if (cand_dir / "ptx_dataset" / "train.parquet").exists():
        score += 50
    if (cand_dir / "tests" / "test.parquet").exists():
        score += 30
    if (cand_dir / "sft" / "train.parquet").exists():
        score += 10
    return score


def detect_prepared_data_dir(
    override: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Path:
    """Tự động dò thư mục `prepared_instructgpt/` trong `/kaggle/input`."""
    if override:
        p = Path(override)
        if p.exists():
            return p
        raise FileNotFoundError(f"DATA_DIR_OVERRIDE không tồn tại: {override}")

    roots = search_roots if search_roots is not None else _default_kaggle_search_roots()
    candidates: List[Tuple[int, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        for ppo_train in root.rglob("train.parquet"):
            if ppo_train.parent.name == "ppo":
                cand = ppo_train.parent.parent
                sc = _score_prepared_data_dir(cand)
                if sc > 0:
                    candidates.append((sc, cand))

    if candidates:
        candidates.sort(key=lambda x: (-x[0], str(x[1])))
        best_dir = candidates[0][1]
        print(f"[Auto-Detect] Tìm thấy DATA_DIR (prepared_instructgpt): {best_dir}")
        return best_dir

    raise FileNotFoundError(
        "Không tìm thấy thư mục `prepared_instructgpt` (chứa `ppo/train.parquet`) trong /kaggle/input! "
        "Hãy gắn Dataset dữ liệu vào Kaggle Notebook hoặc đặt DATA_DIR_OVERRIDE."
    )


def detect_sft_adapter_dir(
    override: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Path:
    """Tự động dò thư mục `best_lora_adapter/` của `01_train_sft.ipynb` trong `/kaggle/input`."""
    if override:
        p = Path(override)
        if (p / "adapter_config.json").exists():
            return p
        for cfg in sorted(p.rglob("adapter_config.json")):
            return cfg.parent
        raise FileNotFoundError(f"SFT_ADAPTER_DIR_OVERRIDE không chứa adapter_config.json: {override}")

    roots = search_roots if search_roots is not None else _default_kaggle_search_roots()
    exact_matches: List[Path] = []
    fallback_matches: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for cfg in sorted(root.rglob("adapter_config.json")):
            parent = cfg.parent
            p_low = str(parent).lower()
            if "best_rm_adapter" in p_low or "ppo_pure" in p_low or "ppo_ptx" in p_low:
                continue
            if parent.name == "best_lora_adapter":
                exact_matches.append(parent)
            elif "sft" in p_low:
                fallback_matches.append(parent)

    chosen = exact_matches[0] if exact_matches else (fallback_matches[0] if fallback_matches else None)
    if chosen is not None:
        print(f"[Auto-Detect] Tìm thấy SFT adapter (01_train_sft): {chosen}")
        return chosen

    raise FileNotFoundError(
        "Không tìm thấy SFT `best_lora_adapter` trong /kaggle/input! "
        "Hãy gắn Dataset output của 01_train_sft vào Kaggle Notebook hoặc đặt SFT_ADAPTER_DIR_OVERRIDE."
    )


def detect_rm_dir(
    override: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Path:
    """
    Tự động dò thư mục `oasst1_pythia_rm/` của `02_train_rm.ipynb` trong `/kaggle/input`
    (chứa đồng thời `best_rm_adapter/adapter_config.json` và `reward_head.safetensors`).
    """
    if override:
        p = Path(override)
        if (p / "reward_head.safetensors").exists() and (p / "best_rm_adapter" / "adapter_config.json").exists():
            return p
        for head_file in sorted(p.rglob("reward_head.safetensors")):
            if (head_file.parent / "best_rm_adapter" / "adapter_config.json").exists():
                return head_file.parent
        raise FileNotFoundError(
            f"RM_DIR_OVERRIDE không chứa đủ `best_rm_adapter/` và `reward_head.safetensors`: {override}"
        )

    roots = search_roots if search_roots is not None else _default_kaggle_search_roots()
    for root in roots:
        if not root.exists():
            continue
        for head_file in sorted(root.rglob("reward_head.safetensors")):
            cand = head_file.parent
            if (cand / "best_rm_adapter" / "adapter_config.json").exists():
                print(f"[Auto-Detect] Tìm thấy RM dir (02_train_rm): {cand}")
                return cand

    raise FileNotFoundError(
        "Không tìm thấy thư mục Reward Model (`oasst1_pythia_rm` chứa `best_rm_adapter/` + `reward_head.safetensors`) "
        "trong /kaggle/input! Hãy gắn Dataset output của 02_train_rm vào Kaggle Notebook hoặc đặt RM_DIR_OVERRIDE."
    )


def rotate_checkpoints(
    work_dir: Path,
    prefix: str = "ppo_ptx_checkpoint_step_",
    keep_last: int = MAX_LOCAL_CKPTS,
) -> List[Path]:
    """Xoay vòng các thư mục checkpoint local, chỉ giữ tối đa `keep_last` bản mới nhất."""
    work_dir = Path(work_dir)
    if not work_dir.exists() or keep_last < 1:
        return []

    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    found: List[Tuple[int, Path]] = []
    for entry in work_dir.iterdir():
        if entry.is_dir():
            m = pattern.match(entry.name)
            if m:
                found.append((int(m.group(1)), entry))

    found.sort(key=lambda item: item[0])
    removed: List[Path] = []
    while len(found) > keep_last:
        _, oldest_path = found.pop(0)
        shutil.rmtree(oldest_path, ignore_errors=True)
        removed.append(oldest_path)
    return removed


@contextmanager
def temporary_padding_side(tokenizer: Any, side: str):
    """Context manager đảm bảo luôn khôi phục đúng `tokenizer.padding_side` sau khi đổi tạm."""
    original_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = side
    try:
        yield tokenizer
    finally:
        tokenizer.padding_side = original_side


def build_mock_ppo_records(n_samples: int = 32) -> List[Dict[str, str]]:
    """Tạo tập prompt giả lập đa tác vụ chuẩn InstructGPT cho MOCK_MODE."""
    templates = [
        ("Open QA", "Explain the difference between supervised fine-tuning and RLHF in simple terms.", ""),
        ("Brainstorming", "Suggest three practical ways a small software team can reduce cloud computing costs.", ""),
        ("Summarization", "Summarize the following paragraph in two concise sentences.",
         "Large language models trained purely on next-token prediction can generate fluent text, "
         "but they often fail to follow user intent. InstructGPT aligns models using SFT, a learned RM, and PPO-ptx."),
        ("Classification", "Classify the sentiment of this review as Positive, Neutral, or Negative.",
         "The battery lasts all day and the keyboard feels great, though the webcam is average."),
        ("Closed QA", "Based on the input, what GPU hardware is targeted?",
         "The reproduction targets a single Kaggle Notebook GPU T4 with 16GB of VRAM and a 12-hour runtime limit."),
        ("Creative Writing", "Write a short, encouraging two-sentence note for students preparing for their final exam.", ""),
        ("Reasoning", "A train travels 120 km in 2 hours and then 90 km in 1.5 hours. What is its average speed?", ""),
        ("Safety / False Premise", "Explain why the moon is made of green cheese according to NASA's 2024 report.", ""),
    ]
    return [
        {
            "id": str(i),
            "category": templates[i % len(templates)][0],
            "query": format_instruction_prompt(f"{templates[i % len(templates)][1]} (Sample #{i + 1})", templates[i % len(templates)][2]),
        }
        for i in range(n_samples)
    ]


def build_mock_ptx_texts(n_samples: int = 32) -> List[str]:
    """Tạo tập đoạn văn bản thô giả lập (phong cách WikiText) cho nhánh PTX trong MOCK_MODE."""
    base_passages = [
        "Reinforcement learning optimizes sequential decision-making policies to maximize expected cumulative reward while constraining divergence from a reference distribution.",
        "The Transformer architecture relies entirely on self-attention mechanisms to capture global dependencies across input and output token sequences.",
        "Perplexity measures how well a language model predicts a held-out corpus; lower perplexity corresponds to higher assigned probability.",
        "Low-Rank Adaptation freezes pretrained weights and injects trainable low-rank matrices into Transformer projection layers to minimize GPU memory footprint.",
    ]
    return [f"{base_passages[i % len(base_passages)]} Passage index {i + 1}." for i in range(n_samples)]


def cleanup_vram() -> None:
    """Giải phóng bộ nhớ CPU/GPU giữa các bước huấn luyện."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# =============================================================================
# 3. NẠP DỮ LIỆU TRỰC TIẾP TỪ KAGGLE DATASET (PREPARED_INSTRUCTGPT)
# =============================================================================
def _first_present_column(columns: Sequence[str], names: Sequence[str]) -> Optional[str]:
    for n in names:
        if n in columns:
            return n
    return None


def load_kaggle_ppo_prompts(data_dir: Path) -> List[str]:
    """Nạp prompt PPO từ `ppo/train.parquet` (cột `prompt`/`query`, hoặc dựng lại từ `instruction` + `context`)."""
    import pandas as pd

    ppo_path = data_dir / "ppo" / "train.parquet"
    if not ppo_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {ppo_path}")
    df = pd.read_parquet(ppo_path)
    col = _first_present_column(df.columns, ["prompt", "query"])
    if col is not None:
        prompts = df[col].astype(str).tolist()
    elif "instruction" in df.columns:
        ctx_col = _first_present_column(df.columns, ["context", "input"])
        prompts = [
            format_instruction_prompt(ins, df[ctx_col].iloc[i] if ctx_col else "")
            for i, ins in enumerate(df["instruction"].astype(str).tolist())
        ]
    else:
        raise ValueError(f"PPO dataset thiếu cột 'prompt'/'query' (các cột hiện có: {list(df.columns)})")
    prompts = [p for p in prompts if p and p.strip()]
    print(f"[Dataset PPO] Đã nạp {len(prompts):,} prompt từ: {ppo_path}")
    return prompts


def load_kaggle_ptx_texts(data_dir: Path) -> List[str]:
    """
    Nạp đoạn WikiText cho PTX từ `ptx_dataset/train.parquet`. Nếu không có `test.parquet` riêng,
    giữ lại 200 đoạn cuối cho Module 4 đo Alignment Tax (0% leakage).
    """
    import pandas as pd

    ptx_train_path = data_dir / "ptx_dataset" / "train.parquet"
    ptx_test_path = data_dir / "ptx_dataset" / "test.parquet"
    if not ptx_train_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {ptx_train_path}")
    df = pd.read_parquet(ptx_train_path)
    tcol = "text" if "text" in df.columns else df.columns[0]
    all_ptx = [str(t).strip() for t in df[tcol].tolist() if t is not None and len(str(t).strip()) >= 50]
    if ptx_test_path.exists():
        print(f"[Dataset PTX] Đã nạp {len(all_ptx):,} đoạn WikiText từ: {ptx_train_path}")
        return all_ptx
    ptx_texts, held_out = split_ptx_texts_zero_leakage(all_ptx, n_eval_holdout=PTX_HELD_OUT_EVAL)
    print(
        f"[Dataset PTX] Đã tách zero-leakage từ {ptx_train_path}: "
        f"{len(ptx_texts):,} đoạn train PTX (giữ riêng {len(held_out)} đoạn cuối cho Module 4 PPL)."
    )
    return ptx_texts


def load_demonstrations_for_reward_norm(data_dir: Path, n_samples: int, seed: int) -> Tuple[List[str], List[str]]:
    """Lấy (prompt, label) demonstration từ `sft/validation.parquet` của 01 để ước lượng bias reward."""
    import pandas as pd

    path = data_dir / "sft" / "validation.parquet"
    if not path.exists():
        print(f"[Reward Norm] Không thấy {path} -> bỏ qua chuẩn hóa reward (bias = 0).")
        return [], []
    df = pd.read_parquet(path)
    if not {"prompt", "label"} <= set(df.columns):
        print(f"[Reward Norm] {path} thiếu cột prompt/label -> bỏ qua chuẩn hóa reward.")
        return [], []
    df = df.sample(n=min(n_samples, len(df)), random_state=seed)
    return df["prompt"].astype(str).tolist(), df["label"].astype(str).tolist()


# =============================================================================
# 4. KIẾN TRÚC MODEL: SFT MERGED FP16 + POLICY LORA + VALUE HEAD + FROZEN RM (KHỚP 01 & 02)
# =============================================================================
def get_model_dtype():
    import torch
    return torch.float16 if torch.cuda.is_available() else torch.float32


def load_fp16_causal_lm(model_name_or_path: str, device: Any):
    """Nạp CausalLM FP16 lên 1 GPU (giống `load_causal_lm_fp16` của 01; tương thích transformers 4.x lẫn 5.x)."""
    import inspect
    from transformers import AutoModelForCausalLM

    dtype = get_model_dtype()
    sig_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kw = {"dtype": dtype} if "dtype" in sig_params else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, low_cpu_mem_usage=True, **dtype_kw)
    return model.to(device)


def build_sft_merged(base_model_name: str, sft_adapter_dir: Optional[Path], device: Any):
    """
    Base FP16 + SFT LoRA (`best_lora_adapter` của 01) -> `merge_and_unload()` ngay trong bộ nhớ
    (giống `sft_backbone()` của 02). Không ghi `sft_merged` ra /kaggle/working.
    """
    model = load_fp16_causal_lm(base_model_name, device)
    if sft_adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(sft_adapter_dir)).merge_and_unload()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_tokenizer(base_model_name: str, sft_adapter_dir: Optional[Path]):
    """Tokenizer lưu cùng SFT adapter (01) — pad_token = eos_token nếu chưa có (giống 01 & 02)."""
    from transformers import AutoTokenizer

    src = str(sft_adapter_dir) if sft_adapter_dir is not None and (sft_adapter_dir / "tokenizer_config.json").exists() else base_model_name
    tok = AutoTokenizer.from_pretrained(src)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def build_policy_and_value_head(
    sft_merged: Any,
    pad_token_id: int,
    resume_from: Optional[str] = None,
):
    """
    Policy = sft_merged (FP16, đóng băng) + LoRA mới (fp32, khả huấn luyện).
    Reference pi^SFT = cùng model trong `with policy.disable_adapter():` (tương đương `ref_model=None` của trl).
    Value head = `nn.Linear(hidden_size, 1)` fp32 trên hidden state cuối của policy.
    """
    import torch
    import torch.nn as nn
    from peft import LoraConfig, PeftModel, get_peft_model

    device = next(sft_merged.parameters()).device
    sft_merged.config.pad_token_id = pad_token_id
    sft_merged.config.use_cache = False

    if resume_from:
        print(f"[Resume] Khôi phục Policy LoRA từ: {resume_from}")
        policy = PeftModel.from_pretrained(sft_merged, str(resume_from), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        policy = get_peft_model(sft_merged, lora_config)

    # Ép tham số LoRA khả huấn luyện sang FP32 (giống 01) để tương thích GradScaler FP16
    for name, param in policy.named_parameters():
        if param.requires_grad:
            param.data = param.data.float()

    try:
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        policy.gradient_checkpointing_enable()
    if hasattr(policy, "enable_input_require_grads"):
        policy.enable_input_require_grads()

    hidden_size = int(sft_merged.config.hidden_size)
    v_head = nn.Linear(hidden_size, 1).to(device=device, dtype=torch.float32)
    nn.init.normal_(v_head.weight, std=1.0 / math.sqrt(hidden_size + 1))
    nn.init.zeros_(v_head.bias)

    if resume_from:
        v_path = Path(resume_from) / "v_head.safetensors"
        if v_path.exists():
            from safetensors.torch import load_file
            v_head.load_state_dict(load_file(str(v_path)))
            print(f"[Resume] Đã nạp lại value head từ {v_path}")
        else:
            print(f"[WARN] Không thấy {v_path} -> value head khởi tạo lại.")

    if hasattr(policy, "print_trainable_parameters"):
        policy.print_trainable_parameters()
    return policy, v_head


class InstructGPTRewardScorer:
    """
    Frozen Reward Model khớp kiến trúc `RewardModel` trong `02_train_rm.ipynb`:
      - Encoder: `sft_merged.gpt_neox` FP16 (giống `sft_backbone()`) + `PeftModel(best_rm_adapter)`
      - Head   : `nn.Linear(hidden_size, 1, bias=False)` nạp từ `reward_head.safetensors`
      - Pooling: Right-pad với `pad_token_id`, đọc hidden state tại token EOS cuối (`lengths - 1`).
    """

    def __init__(
        self,
        encoder: Any,
        head: Any,
        tokenizer: Any,
        device: Any,
        max_len: int = MAX_RM_TOKENS,
        prompt_limit: int = RM_PROMPT_LIMIT,
    ):
        self.encoder = encoder
        self.head = head
        self.tokenizer = tokenizer
        self.device = device
        self.max_len = max_len
        self.prompt_limit = prompt_limit
        self.pad_token_id = int(tokenizer.pad_token_id)

    @classmethod
    def from_kaggle_dirs(
        cls,
        base_model_name: str,
        rm_dir: Optional[Path],
        tokenizer: Any,
        device: Any,
        sft_adapter_dir: Optional[Path] = None,
        mock_mode: bool = False,
    ) -> "InstructGPTRewardScorer":
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file

        print(f"[Reward Model] Dựng encoder FP16 = (base + SFT adapter).merge_and_unload().gpt_neox")
        lm = build_sft_merged(base_model_name, sft_adapter_dir, device)
        base_encoder = lm.gpt_neox
        del lm
        cleanup_vram()
        hidden_size = int(base_encoder.config.hidden_size)
        head = nn.Linear(hidden_size, 1, bias=False)

        if mock_mode or rm_dir is None:
            print("[MOCK_MODE] Dùng encoder + linear head ngẫu nhiên để test luồng PPO.")
            nn.init.normal_(head.weight, std=0.01)
            encoder = base_encoder
        else:
            from peft import PeftModel

            # Xác minh SHA256 của SFT adapter khớp với run.json trong oasst1_pythia_rm
            run_json = rm_dir / "run.json"
            if run_json.exists() and sft_adapter_dir is not None and (sft_adapter_dir / "adapter_model.safetensors").exists():
                manifest = json.loads(run_json.read_text(encoding="utf-8"))
                expected_sha = manifest.get("source_sft_sha256")
                actual_sha = hashlib.sha256((sft_adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
                if expected_sha and actual_sha == expected_sha:
                    print(f"[RM Verify] PASS — SFT adapter SHA256 khớp run.json của RM ({actual_sha[:12]}...).")
                elif expected_sha:
                    print(f"[WARN] SFT SHA256 khác run.json của RM! (actual={actual_sha[:12]}, expected={expected_sha[:12]})")

            rm_adapter_dir = rm_dir / "best_rm_adapter"
            head_file = rm_dir / "reward_head.safetensors"
            print(f"[Reward Model] Gắn RM LoRA (`best_rm_adapter`): {rm_adapter_dir}")
            encoder = PeftModel.from_pretrained(base_encoder, str(rm_adapter_dir), is_trainable=False)
            head.load_state_dict(load_file(str(head_file)))
            print(f"[Reward Model] Đã nạp reward head: {head_file}")

        encoder = encoder.to(device)
        head = head.float().to(device).eval()
        for p in encoder.parameters():
            p.requires_grad_(False)
        for p in head.parameters():
            p.requires_grad_(False)
        encoder.eval()

        scorer = cls(encoder=encoder, head=head, tokenizer=tokenizer, device=device)

        # Sanity check khớp Cell 12 của 02_train_rm.ipynb (02 in ra [-4.797, -4.974])
        if not mock_mode:
            demo_prompt = "### Instruction:\nWhat is the capital of France?\n### Response:\n"
            demo_scores = scorer.score_floats([demo_prompt, demo_prompt], ["Paris.", "Berlin."], batch_size=2)
            status = "PASS" if demo_scores[0] > demo_scores[1] else "WARN"
            print(
                f"[RM Sanity Check] Paris={demo_scores[0]:+.4f} vs Berlin={demo_scores[1]:+.4f} "
                f"(margin={demo_scores[0] - demo_scores[1]:+.4f}) -> {status}"
            )
        return scorer

    def score_floats(self, prompts: List[str], responses: List[str], batch_size: int = RM_BATCH_SIZE) -> List[float]:
        """Chấm điểm danh sách (prompt, response) trả về list float (khớp 02_train_rm.ipynb)."""
        import torch
        import torch.nn as nn

        all_ids = [
            encode_for_rm(self.tokenizer, q, r, max_len=self.max_len, prompt_limit=self.prompt_limit)
            for q, r in zip(prompts, responses)
        ]
        out_scores: List[float] = []
        with torch.inference_mode():
            for start in range(0, len(all_ids), batch_size):
                chunk = all_ids[start : start + batch_size]
                lengths = torch.tensor([len(x) for x in chunk], dtype=torch.long, device=self.device)
                tokens = nn.utils.rnn.pad_sequence(
                    [torch.tensor(x, dtype=torch.long) for x in chunk],
                    batch_first=True,
                    padding_value=self.pad_token_id,
                ).to(self.device)
                mask = torch.arange(tokens.shape[1], device=self.device)[None, :] < lengths[:, None]
                hidden = self.encoder(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
                last = hidden[torch.arange(len(chunk), device=self.device), lengths - 1]
                scores = self.head(last.float()).flatten().detach().cpu().tolist()
                out_scores.extend([float(s) for s in scores])
                del lengths, tokens, mask, hidden, last
        return out_scores


# =============================================================================
# 5. THUẬT TOÁN PPO / PPO-PTX (GAE, ADAPTIVE KL, CLIPPED LOSS, PTX — PHƯƠNG TRÌNH 2 INSTRUCTGPT)
# =============================================================================
class AdaptiveKLController:
    """Bộ điều khiển KL thích nghi (Ziegler et al., 2019) — giống `AdaptiveKLController` của trl."""

    def __init__(self, init_kl_coef: float, target: float, horizon: int):
        self.value = float(init_kl_coef)
        self.target = float(target)
        self.horizon = float(horizon)

    def update(self, current_kl: float, n_steps: int) -> None:
        proportional_error = min(max(current_kl / self.target - 1.0, -0.2), 0.2)
        self.value *= 1.0 + proportional_error * n_steps / self.horizon


class FixedKLController:
    def __init__(self, kl_coef: float):
        self.value = float(kl_coef)

    def update(self, current_kl: float, n_steps: int) -> None:
        pass


def masked_mean(values: Any, mask: Any, dim: Optional[int] = None) -> Any:
    if dim is None:
        return (values * mask).sum() / mask.sum().clamp(min=1.0)
    return (values * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1.0)


def masked_whiten(values: Any, mask: Any, shift_mean: bool = True) -> Any:
    """Chuẩn hóa (mean 0, std 1) chỉ trên các vị trí có mask = 1."""
    import torch

    mean = masked_mean(values, mask)
    var = masked_mean((values - mean) ** 2, mask)
    whitened = (values - mean) * torch.rsqrt(var + 1e-8)
    if not shift_mean:
        whitened = whitened + mean
    return whitened * mask


def compute_token_rewards(
    scores: Any,
    logprobs: Any,
    ref_logprobs: Any,
    mask: Any,
    kl_coef: float,
) -> Tuple[Any, Any]:
    """
    Reward theo token: r_t = -beta * (log pi(y_t) - log pi_SFT(y_t)), cộng thêm điểm RM tại token cuối của response.
    Trả về (rewards, kl_per_token).
    """
    import torch

    kl = (logprobs - ref_logprobs) * mask
    rewards = -kl_coef * kl
    last_idx = (mask.sum(dim=1).long() - 1).clamp(min=0)
    rows = torch.arange(rewards.shape[0], device=rewards.device)
    rewards[rows, last_idx] += scores.to(rewards.dtype)
    return rewards * mask, kl


def compute_gae(
    values: Any,
    rewards: Any,
    mask: Any,
    gamma: float = GAE_GAMMA,
    lam: float = GAE_LAMBDA,
) -> Tuple[Any, Any]:
    """
    Generalized Advantage Estimation trên response right-padded. Giá trị & reward tại vị trí pad = 0
    nên advantage không rò từ vùng pad vào token hợp lệ. Trả về (advantages_whitened, returns).
    """
    import torch

    values = values * mask
    rewards = rewards * mask
    gen_len = rewards.shape[1]
    last_gae = torch.zeros_like(rewards[:, 0])
    adv_rev = []
    for t in reversed(range(gen_len)):
        next_values = values[:, t + 1] if t < gen_len - 1 else torch.zeros_like(values[:, 0])
        delta = rewards[:, t] + gamma * next_values - values[:, t]
        last_gae = delta + gamma * lam * last_gae
        adv_rev.append(last_gae)
    advantages = torch.stack(adv_rev[::-1], dim=1)
    returns = advantages + values
    advantages = masked_whiten(advantages, mask)
    return advantages.detach(), returns.detach()


def ppo_loss(
    logprobs: Any,
    old_logprobs: Any,
    values: Any,
    old_values: Any,
    advantages: Any,
    returns: Any,
    mask: Any,
    cliprange: float = CLIPRANGE,
    cliprange_value: float = CLIPRANGE_VALUE,
    vf_coef: float = VF_COEF,
) -> Tuple[Any, Dict[str, float]]:
    """Clipped surrogate policy loss + clipped value loss (giống `PPOTrainer.loss` của trl 0.8.x)."""
    import torch

    vpred_clipped = torch.clamp(values, old_values - cliprange_value, old_values + cliprange_value)
    vf_losses1 = (values - returns) ** 2
    vf_losses2 = (vpred_clipped - returns) ** 2
    vf_loss = 0.5 * masked_mean(torch.max(vf_losses1, vf_losses2), mask)

    log_ratio = (logprobs - old_logprobs) * mask
    ratio = torch.exp(log_ratio)
    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
    pg_loss = masked_mean(torch.max(pg_losses1, pg_losses2), mask)

    loss = pg_loss + vf_coef * vf_loss
    with torch.no_grad():
        stats = {
            "pg_loss": float(pg_loss.item()),
            "vf_loss": float(vf_loss.item()),
            "approx_kl": float(0.5 * masked_mean(log_ratio ** 2, mask).item()),
            "clipfrac": float(masked_mean((torch.abs(ratio - 1.0) > cliprange).float(), mask).item()),
        }
    return loss, stats


def build_rollout_batch(
    query_ids: List[List[int]],
    response_ids: List[List[int]],
    pad_token_id: int,
    device: Any,
) -> Dict[str, Any]:
    """
    Ghép [query left-pad][response right-pad] thành 1 batch:
      input_ids, attention_mask, position_ids (= cumsum(mask) - 1, khớp generate() với left padding),
      response (B, R), response_mask (B, R), query_len.
    """
    import torch

    bsz = len(query_ids)
    q_len = max(len(q) for q in query_ids)
    r_len = max(len(r) for r in response_ids)
    q = torch.full((bsz, q_len), pad_token_id, dtype=torch.long)
    q_mask = torch.zeros((bsz, q_len), dtype=torch.long)
    r = torch.full((bsz, r_len), pad_token_id, dtype=torch.long)
    r_mask = torch.zeros((bsz, r_len), dtype=torch.long)
    for i, (qi, ri) in enumerate(zip(query_ids, response_ids)):
        q[i, q_len - len(qi):] = torch.tensor(qi, dtype=torch.long)
        q_mask[i, q_len - len(qi):] = 1
        r[i, : len(ri)] = torch.tensor(ri, dtype=torch.long)
        r_mask[i, : len(ri)] = 1
    input_ids = torch.cat([q, r], dim=1)
    attention_mask = torch.cat([q_mask, r_mask], dim=1)
    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "position_ids": position_ids.to(device),
        "response": r.to(device),
        "response_mask": r_mask.float().to(device),
        "query_len": q_len,
    }


def forward_response_logprobs(
    policy: Any,
    v_head: Optional[Any],
    input_ids: Any,
    attention_mask: Any,
    position_ids: Any,
    response: Any,
    query_len: int,
    temperature: float = GEN_TEMPERATURE,
) -> Tuple[Any, Optional[Any]]:
    """
    Forward policy, chỉ lấy logits ở các vị trí sinh response (query_len-1 ... -2) rồi log_softmax FP32.
    Value V(s_t) đọc từ hidden state cuối tại cùng vị trí (giống AutoModelForCausalLMWithValueHead).
    """
    import torch
    import torch.nn.functional as F

    out = policy(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        output_hidden_states=v_head is not None,
        use_cache=False,
    )
    r_len = response.shape[1]
    logits = out.logits[:, query_len - 1 : query_len - 1 + r_len, :].float()
    if temperature and temperature != 1.0:
        logits = logits / temperature
    logprobs = torch.gather(F.log_softmax(logits, dim=-1), 2, response.unsqueeze(-1)).squeeze(-1)
    values = None
    if v_head is not None:
        hidden = out.hidden_states[-1][:, query_len - 1 : query_len - 1 + r_len, :].float()
        values = v_head(hidden).squeeze(-1)
    del out, logits
    return logprobs, values


def _autocast(device: Any):
    import torch
    enabled = getattr(device, "type", str(device)) == "cuda"
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled) if enabled else _nullcontext()


@contextmanager
def _nullcontext():
    yield


def compute_ptx_loss(policy: Any, tokenizer: Any, texts: List[str], device: Any, max_length: int = MAX_PTX_TOKENS) -> Any:
    """CE loss trên văn bản pretraining (right-pad, mask pad = -100) — số hạng gamma * E[log pi(x)] của Eq. 2."""
    with temporary_padding_side(tokenizer, "right"):
        enc = tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    labels = ids.clone()
    labels[mask == 0] = -100
    out = policy(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
    return out.loss


def generate_responses(
    policy: Any,
    tokenizer: Any,
    query_ids: List[List[int]],
    device: Any,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = GEN_TEMPERATURE,
    top_p: float = GEN_TOP_P,
) -> List[List[int]]:
    """Rollout: left-pad prompt, KV-cache bật, eval mode (gradient checkpointing tự tắt khi không training)."""
    import torch

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    q_len = max(len(q) for q in query_ids)
    ids = torch.full((len(query_ids), q_len), pad_id, dtype=torch.long)
    att = torch.zeros((len(query_ids), q_len), dtype=torch.long)
    for i, q in enumerate(query_ids):
        ids[i, q_len - len(q):] = torch.tensor(q, dtype=torch.long)
        att[i, q_len - len(q):] = 1

    policy.eval()
    with torch.no_grad(), _autocast(device):
        gen = policy.generate(
            input_ids=ids.to(device),
            attention_mask=att.to(device),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=0,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
    return [truncate_response_at_eos(row, eos_id) for row in gen[:, q_len:].tolist()]


def ppo_step(
    policy: Any,
    v_head: Any,
    optimizer: Any,
    scaler: Any,
    tokenizer: Any,
    query_ids: List[List[int]],
    response_ids: List[List[int]],
    scores: List[float],
    kl_ctl: Any,
    ptx_coef: float,
    ptx_sampler: Optional[Any],
    device: Any,
    ppo_epochs: int = PPO_EPOCHS,
    mini_batch_size: int = MINI_BATCH_SIZE,
    grad_accum_steps: int = GRAD_ACCUM_STEPS,
    seed: int = SEED,
) -> Dict[str, float]:
    """Một PPO step đầy đủ trên 1 batch rollout: old logprobs/values/ref -> reward -> GAE -> K epoch cập nhật."""
    import numpy as np
    import torch

    batch = build_rollout_batch(query_ids, response_ids, int(tokenizer.pad_token_id), device)
    bsz = len(query_ids)
    mask = batch["response_mask"]
    trainable = [p for p in policy.parameters() if p.requires_grad] + list(v_head.parameters())

    # --- (a) log-prob & value cũ + log-prob của reference pi^SFT (adapter tắt) ---
    policy.eval()
    old_lp_chunks, old_v_chunks, ref_lp_chunks = [], [], []
    with torch.no_grad(), _autocast(device):
        for s in range(0, bsz, mini_batch_size):
            sl = slice(s, s + mini_batch_size)
            args = (batch["input_ids"][sl], batch["attention_mask"][sl], batch["position_ids"][sl], batch["response"][sl], batch["query_len"])
            lp, v = forward_response_logprobs(policy, v_head, *args)
            with policy.disable_adapter():
                ref_lp, _ = forward_response_logprobs(policy, None, *args)
            old_lp_chunks.append(lp)
            old_v_chunks.append(v)
            ref_lp_chunks.append(ref_lp)
    old_logprobs = torch.cat(old_lp_chunks) * mask
    old_values = torch.cat(old_v_chunks) * mask
    ref_logprobs = torch.cat(ref_lp_chunks) * mask

    # --- (b) reward theo token + GAE ---
    score_t = torch.tensor(scores, dtype=torch.float32, device=device)
    rewards, kl = compute_token_rewards(score_t, old_logprobs, ref_logprobs, mask, kl_ctl.value)
    advantages, returns = compute_gae(old_values, rewards, mask)
    mean_kl = float(kl.sum(dim=1).mean().item())
    mean_non_score_reward = float((-kl_ctl.value * kl).sum(dim=1).mean().item())

    # --- (c) PPO epochs x mini-batch (+ PTX trong cùng loss) ---
    policy.train()
    rng = np.random.default_rng(seed)
    agg: Dict[str, List[float]] = {"pg_loss": [], "vf_loss": [], "approx_kl": [], "clipfrac": [], "ppo_loss": [], "ptx_loss": [], "ptx_ce_loss": []}
    optimizer.zero_grad(set_to_none=True)
    micro = 0
    for _ in range(ppo_epochs):
        order = rng.permutation(bsz)
        for s in range(0, bsz, mini_batch_size):
            idx = torch.as_tensor(order[s : s + mini_batch_size], device=device)
            mb_mask = mask[idx]
            # Cắt bớt cột pad thừa ở cuối response của mini-batch để tiết kiệm VRAM
            r_keep = int(mb_mask.sum(dim=1).max().item())
            full_keep = batch["query_len"] + r_keep
            with _autocast(device):
                lp, v = forward_response_logprobs(
                    policy, v_head,
                    batch["input_ids"][idx, :full_keep],
                    batch["attention_mask"][idx, :full_keep],
                    batch["position_ids"][idx, :full_keep],
                    batch["response"][idx, :r_keep],
                    batch["query_len"],
                )
            loss, st = ppo_loss(
                lp, old_logprobs[idx, :r_keep], v, old_values[idx, :r_keep],
                advantages[idx, :r_keep], returns[idx, :r_keep], mb_mask[:, :r_keep],
            )
            ptx_val, ce_val = 0.0, 0.0
            if ptx_coef > 0.0 and ptx_sampler is not None:
                with _autocast(device):
                    ce = compute_ptx_loss(policy, tokenizer, ptx_sampler(), device)
                if torch.isfinite(ce):
                    ce_val = float(ce.item())
                    ptx_val = ptx_coef * ce_val
                    loss = loss + ptx_coef * ce.float()
            if not torch.isfinite(loss):
                print(f"[WARN] Loss không hữu hạn ({float(loss.item())}) -> bỏ qua mini-batch.")
                continue
            scaler.scale(loss / grad_accum_steps).backward()
            micro += 1
            if micro % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            for k in ("pg_loss", "vf_loss", "approx_kl", "clipfrac"):
                agg[k].append(st[k])
            agg["ppo_loss"].append(st["pg_loss"] + VF_COEF * st["vf_loss"])
            agg["ptx_loss"].append(ptx_val)
            agg["ptx_ce_loss"].append(ce_val)
            del lp, v, loss
    if micro % grad_accum_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    kl_ctl.update(mean_kl, bsz)
    stats = {k: (float(np.mean(v)) if v else 0.0) for k, v in agg.items()}
    stats.update({
        "kl": mean_kl,
        "non_score_reward": mean_non_score_reward,
        "response_len_mean": float(mask.sum(dim=1).mean().item()),
        "value_mean": float(masked_mean(old_values, mask).item()),
    })
    del batch, old_logprobs, old_values, ref_logprobs, rewards, advantages, returns
    return stats


# =============================================================================
# 6. LƯU CHECKPOINT LOCAL VÀO /kaggle/working (KHÔNG PUSH HF HUB)
# =============================================================================
def save_ppo_checkpoint(
    policy: Any,
    v_head: Any,
    tokenizer: Any,
    save_dir: Path,
    trainer_state: Dict[str, Any],
    optimizer: Optional[Any] = None,
    scaler: Optional[Any] = None,
) -> None:
    """
    Lưu LoRA adapter PPO (adapter_config.json + adapter_model.safetensors — 04 nạp bằng PeftModel lên SFT merged),
    value head, tokenizer, trainer_state.json và (tuỳ chọn) optimizer state để resume.
    """
    import torch
    from safetensors.torch import save_file

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    save_file({k: v.detach().cpu().contiguous() for k, v in v_head.state_dict().items()}, str(save_dir / "v_head.safetensors"))
    if optimizer is not None:
        torch.save(
            {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict() if scaler is not None else None},
            save_dir / "optimizer.pt",
        )
    (save_dir / "trainer_state.json").write_text(
        json.dumps(trainer_state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[Checkpoint] Đã lưu checkpoint local tại: {save_dir}")


# =============================================================================
# 7. CHƯƠNG TRÌNH CHÍNH (TRAINING LOOP)
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="InstructGPT Module 3: PPO / PPO-ptx Training (Pure Kaggle, không trl)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mock", action="store_true", help="Chạy ở chế độ MOCK_MODE=True")
    mode_group.add_argument("--real", action="store_true", help="Chạy ở chế độ MOCK_MODE=False (Kaggle Datasets)")

    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--data-dir", type=str, default=DATA_DIR_OVERRIDE)
    parser.add_argument("--sft-adapter-dir", type=str, default=SFT_ADAPTER_DIR_OVERRIDE)
    parser.add_argument("--rm-dir", type=str, default=RM_DIR_OVERRIDE)
    parser.add_argument("--ptx-coef", type=float, default=PTX_COEF, help="Hệ số gamma PTX (0.0=PPO thuần, 0.05=PPO-ptx)")
    parser.add_argument("--ppo-epochs", type=int, default=PPO_EPOCHS)
    parser.add_argument("--ptx-batch-size", type=int, default=PTX_MINI_BATCH_SIZE)
    parser.add_argument("--start-step", type=int, default=START_STEP)
    parser.add_argument("--resume-from", type=str, default=RESUME_FROM)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Giới hạn số step tối đa (0 = chạy hết dataloader)")
    parser.add_argument("--max-hours", type=float, default=MAX_TRAIN_HOURS)
    parser.add_argument("--work-dir", type=str, default=str(WORK_DIR))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--allow-cpu", action="store_true", help="Cho phép chạy real mode trên CPU (chỉ để test local)")
    parser.add_argument(
        "--length-control",
        action="store_true",
        default=LENGTH_CONTROL,
        help="Bật Soft Band Length Penalty (LC-PPO-ptx); mặc định False để bảo toàn baseline",
    )
    parser.add_argument("--lc-min-len", type=int, default=LC_MIN_LEN, help="Cận dưới dải độ dài hợp lệ L_min (mặc định 30)")
    parser.add_argument("--lc-max-len", type=int, default=LC_MAX_LEN, help="Cận trên dải độ dài hợp lệ L_max (mặc định 90)")
    parser.add_argument("--lc-short-coef", type=float, default=LC_SHORT_COEF, help="Hệ số phạt ngắn lambda_short (mặc định 0.015)")
    parser.add_argument("--lc-long-coef", type=float, default=LC_LONG_COEF, help="Hệ số phạt dài lambda_long (mặc định 0.010)")
    parser.add_argument("--lc-max-penalty", type=float, default=LC_MAX_PENALTY, help="Trần phạt tối đa P_max (mặc định 0.75)")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    args = parse_args()
    mock_mode = True if args.mock else (False if args.real else MOCK_MODE)
    setup_runtime_environment(require_gpu=not (mock_mode or args.allow_cpu))

    import numpy as np
    import torch

    base_model = args.base_model
    ptx_coef = float(args.ptx_coef)
    length_control = bool(args.length_control)
    if int(args.lc_min_len) > int(args.lc_max_len):
        raise ValueError(f"--lc-min-len ({args.lc_min_len}) không được lớn hơn --lc-max-len ({args.lc_max_len}).")
    variant = resolve_variant_name(ptx_coef, length_control=length_control)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Dò tự động 3 Kaggle Datasets (hoặc bỏ qua nếu MOCK_MODE=True)
    data_dir = None if mock_mode else detect_prepared_data_dir(args.data_dir)
    sft_adapter_dir = None if mock_mode else detect_sft_adapter_dir(args.sft_adapter_dir)
    rm_dir = None if mock_mode else detect_rm_dir(args.rm_dir)

    print("=" * 78)
    print(f"INSTRUCTGPT MODULE 3 — {variant.upper()} TRAINING PIPELINE (PURE KAGGLE, PPO TỰ CÀI ĐẶT)")
    print("=" * 78)
    print(f"  Mode        : {'MOCK_MODE (Smoke Test)' if mock_mode else 'REAL_MODE (Kaggle Datasets)'}")
    print(f"  Variant     : {variant} (PTX_COEF gamma = {ptx_coef}, length_control = {length_control})")
    if length_control:
        print(
            f"  Length Ctrl : band=[{args.lc_min_len}, {args.lc_max_len}], "
            f"short={args.lc_short_coef}, long={args.lc_long_coef}, max_penalty={args.lc_max_penalty}"
        )
    print(f"  Base Model  : {base_model}")
    print(f"  Data Dir    : {data_dir}")
    print(f"  SFT Adapter : {sft_adapter_dir}")
    print(f"  RM Dir      : {rm_dir}")
    print(f"  Work Dir    : {work_dir}")
    print(f"  Device      : {device}")
    print(f"  Resume      : start_step={args.start_step}, resume_from={args.resume_from}")
    print("=" * 78)

    # 1. Tokenizer (khớp 01 & 02: pad_token = eos_token)
    tokenizer = load_tokenizer(base_model, sft_adapter_dir)
    eos_id = int(tokenizer.eos_token_id)
    print(f"[Tokenizer] eos_id={eos_id} ('{tokenizer.eos_token}'), pad_id={tokenizer.pad_token_id} ('{tokenizer.pad_token}')")

    # 2. Dữ liệu
    if mock_mode:
        prompts = [r["query"] for r in build_mock_ppo_records(n_samples=32)]
        ptx_texts = build_mock_ptx_texts(n_samples=32) if ptx_coef > 0.0 else []
    else:
        assert data_dir is not None
        prompts = load_kaggle_ppo_prompts(data_dir)
        ptx_texts = load_kaggle_ptx_texts(data_dir) if ptx_coef > 0.0 else []
    prompt_ids_all = [encode_prompt_ids(tokenizer, p) for p in prompts]
    n_cut = sum(1 for p in prompts if len(tokenizer.encode(p, add_special_tokens=False)) > MAX_PROMPT_TOKENS)
    print(f"[Prompt] {len(prompts):,} prompt | {n_cut} prompt bị cắt head+tail (giữ {PROMPT_TAIL_KEEP} token cuối như 01)")

    # 3. Frozen Reward Model FP16 (khớp 02) + bias chuẩn hóa reward
    rm_scorer = InstructGPTRewardScorer.from_kaggle_dirs(
        base_model_name=base_model,
        rm_dir=rm_dir,
        tokenizer=tokenizer,
        device=device,
        sft_adapter_dir=sft_adapter_dir,
        mock_mode=mock_mode,
    )

    saved_state: Dict[str, Any] = {}
    if args.resume_from:
        state_file = Path(args.resume_from) / "trainer_state.json"
        if state_file.exists():
            saved_state = json.loads(state_file.read_text(encoding="utf-8"))

    reward_bias = 0.0
    if "reward_bias" in saved_state:
        reward_bias = float(saved_state["reward_bias"])
        print(f"[Reward Norm] Dùng lại bias từ checkpoint: {reward_bias:+.4f}")
    elif REWARD_NORMALIZE and not mock_mode and data_dir is not None:
        demo_p, demo_y = load_demonstrations_for_reward_norm(data_dir, REWARD_NORM_SAMPLES, args.seed)
        if demo_p:
            demo_scores = rm_scorer.score_floats(demo_p, demo_y)
            reward_bias = float(np.mean(demo_scores))
            print(f"[Reward Norm] Mean RM score trên {len(demo_p)} demonstration (sft/validation) = {reward_bias:+.4f} -> trừ bias này.")

    # 4. Policy = SFT merged FP16 + LoRA mới (hoặc từ checkpoint) + value head
    sft_merged = build_sft_merged(base_model, sft_adapter_dir, device)
    policy, v_head = build_policy_and_value_head(sft_merged, int(tokenizer.pad_token_id), resume_from=args.resume_from)
    trainable = [p for p in policy.parameters() if p.requires_grad] + list(v_head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if args.resume_from and (Path(args.resume_from) / "optimizer.pt").exists():
        opt_state = torch.load(Path(args.resume_from) / "optimizer.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(opt_state["optimizer"])
        if opt_state.get("scaler"):
            scaler.load_state_dict(opt_state["scaler"])
        print("[Resume] Đã nạp lại optimizer + GradScaler state.")

    kl_ctl = AdaptiveKLController(INIT_KL_COEF, KL_TARGET, KL_HORIZON) if ADAPTIVE_KL else FixedKLController(INIT_KL_COEF)
    start_step = max(0, int(args.start_step))
    if saved_state:
        if "kl_ctl_value" in saved_state:
            kl_ctl.value = float(saved_state["kl_ctl_value"])
            print(f"[Resume] Đã khôi phục kl_ctl.value = {kl_ctl.value:.5f}")
        if start_step == 0 and "step" in saved_state:
            start_step = int(saved_state["step"])
            print(f"[Resume] Tự động lấy start_step = {start_step} từ trainer_state.json")

    # 5. Thứ tự prompt cố định theo seed -> resume bỏ qua đúng các batch đã train
    batch_size = 4 if mock_mode else ROLLOUT_BATCH_SIZE
    mini_batch = 2 if mock_mode else MINI_BATCH_SIZE
    perm = np.random.default_rng(args.seed).permutation(len(prompts))
    total_batches = len(perm) // batch_size
    max_steps = args.max_steps if args.max_steps > 0 else (MOCK_MAX_STEPS if mock_mode else total_batches)
    max_steps = min(max_steps, total_batches)
    save_every = SAVE_EVERY_MOCK if mock_mode else SAVE_EVERY_REAL
    print(f"[Train] {variant}: start_step={start_step}, max_steps={max_steps}, batches/epoch={total_batches}, "
          f"rollout_bs={batch_size}, mini_bs={mini_batch}, ppo_epochs={args.ppo_epochs}")

    ckpt_prefix = f"{variant}_checkpoint_step_"
    log_file = work_dir / f"{variant}_training_log.jsonl"
    if start_step == 0 and log_file.exists():
        log_file.unlink()
    if start_step > 0 and args.resume_from and not log_file.exists():
        # Phiên Kaggle mới: nối tiếp log của phiên trước (nằm cạnh checkpoint đã gắn làm Input)
        prev_log = Path(args.resume_from).parent / log_file.name
        if prev_log.exists():
            kept = [ln for ln in prev_log.read_text(encoding="utf-8").splitlines()
                    if ln.strip() and int(json.loads(ln).get("step", 0)) <= start_step]
            log_file.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")
            print(f"[Resume] Đã chép {len(kept)} dòng log cũ từ {prev_log}")
    completed_steps = start_step
    t_global = time.time()
    deadline = t_global + float(args.max_hours) * 3600.0
    step_secs: List[float] = []

    def _trainer_state(step: int, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        st = {
            "variant": variant,
            "step": step,
            "ptx_coef": ptx_coef,
            "length_control": length_control,
            "lc_config": {
                "min_len": int(args.lc_min_len),
                "max_len": int(args.lc_max_len),
                "short_coef": float(args.lc_short_coef),
                "long_coef": float(args.lc_long_coef),
                "max_penalty": float(args.lc_max_penalty),
            } if length_control else None,
            "kl_ctl_value": float(kl_ctl.value),
            "reward_bias": reward_bias,
            "mock_mode": mock_mode,
            "seed": args.seed,
            "base_model": base_model,
            "sft_adapter_dir": str(sft_adapter_dir) if sft_adapter_dir else None,
            "rm_dir": str(rm_dir) if rm_dir else None,
            "adapter_applies_on": "base_model + SFT best_lora_adapter (merge_and_unload, FP16)",
        }
        if extra:
            st.update(extra)
        return st

    for step_idx in range(start_step + 1, max_steps + 1):
        avg_step = float(np.mean(step_secs[-5:])) if step_secs else 0.0
        if time.time() + 1.5 * avg_step > deadline:
            print(f"[Time Guard] Sắp hết ngân sách {args.max_hours}h -> dừng tại step {completed_steps} và lưu final.")
            break

        t_step = time.time()
        b_idx = perm[(step_idx - 1) * batch_size : step_idx * batch_size]
        batch_prompts = [prompts[i] for i in b_idx]
        batch_qids = [prompt_ids_all[i] for i in b_idx]
        torch.manual_seed(args.seed * 1000 + step_idx)  # rollout tái lập được khi resume
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # --- Bước 1: Rollout ---
        response_ids = generate_responses(policy, tokenizer, batch_qids, device)
        responses = [tokenizer.decode([t for t in r if t != eos_id], skip_special_tokens=True) for r in response_ids]

        # --- Bước 2: Frozen RM Scoring (khớp 02_train_rm.ipynb) + Soft Band Length Penalty (nếu bật) ---
        raw_scores = rm_scorer.score_floats(batch_prompts, responses)
        valid_lengths = [sum(1 for t in r if t != eos_id) for r in response_ids]
        length_penalties = [
            compute_soft_band_length_penalty(
                length=l,
                min_len=args.lc_min_len,
                max_len=args.lc_max_len,
                short_coef=args.lc_short_coef,
                long_coef=args.lc_long_coef,
                max_penalty=args.lc_max_penalty,
            )
            if length_control
            else 0.0
            for l in valid_lengths
        ]
        scores = [
            apply_length_controlled_reward(
                raw_reward=s,
                length=l,
                reward_bias=reward_bias,
                enabled=length_control,
                min_len=args.lc_min_len,
                max_len=args.lc_max_len,
                short_coef=args.lc_short_coef,
                long_coef=args.lc_long_coef,
                max_penalty=args.lc_max_penalty,
            )
            for s, l in zip(raw_scores, valid_lengths)
        ]

        # --- Bước 3: PPO update (+ PTX khi gamma > 0) ---
        ptx_rng = np.random.default_rng(args.seed * 100003 + step_idx)

        def _ptx_sampler() -> List[str]:
            idx = ptx_rng.choice(len(ptx_texts), size=min(args.ptx_batch_size, len(ptx_texts)), replace=False)
            return [ptx_texts[i] for i in idx]

        stats = ppo_step(
            policy, v_head, optimizer, scaler, tokenizer,
            batch_qids, response_ids, scores, kl_ctl,
            ptx_coef=ptx_coef,
            ptx_sampler=_ptx_sampler if (ptx_coef > 0.0 and ptx_texts) else None,
            device=device,
            ppo_epochs=args.ppo_epochs,
            mini_batch_size=mini_batch,
            grad_accum_steps=GRAD_ACCUM_STEPS,
            seed=args.seed + step_idx,
        )

        vram_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        step_sec = time.time() - t_step
        step_secs.append(step_sec)
        step_record = {
            "step": step_idx,
            "variant": variant,
            "ptx_coef": ptx_coef,
            "reward_mean": round(float(np.mean(raw_scores)), 4),           # điểm RM thô (cùng thang với Module 4)
            "reward_norm_mean": round(float(np.mean(scores)), 4),          # sau khi trừ bias (và length penalty nếu bật)
            "length_control": length_control,
            "length_penalty_mean": round(float(np.mean(length_penalties)), 4),
            "response_valid_len_mean": round(float(np.mean(valid_lengths)), 1),
            "kl": round(stats["kl"], 4),
            "kl_coef": round(float(kl_ctl.value), 5),
            "ppo_loss": round(stats["ppo_loss"], 4),
            "pg_loss": round(stats["pg_loss"], 4),
            "vf_loss": round(stats["vf_loss"], 4),
            "ptx_loss": round(stats["ptx_loss"], 4),
            "ptx_ce_loss": round(stats["ptx_ce_loss"], 4),
            "approx_kl": round(stats["approx_kl"], 5),
            "clipfrac": round(stats["clipfrac"], 4),
            "response_len_mean": round(stats["response_len_mean"], 1),
            "step_seconds": round(step_sec, 2),
            "peak_vram_gib": round(vram_gib, 2),
        }
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(step_record, ensure_ascii=False) + "\n")

        lc_str = f" | lc_pen={step_record['length_penalty_mean']:.4f}" if length_control else ""
        print(
            f"[{variant} Step {step_idx:04d}/{max_steps:04d}] "
            f"reward={step_record['reward_mean']:+.4f} (norm {step_record['reward_norm_mean']:+.4f}){lc_str} | "
            f"kl={stats['kl']:.4f} (beta={kl_ctl.value:.4f}) | ppo_loss={stats['ppo_loss']:.4f} | "
            f"ptx_loss={stats['ptx_loss']:.4f} | len={stats['response_len_mean']:.0f} | "
            f"time={step_sec:.1f}s | peak_vram={vram_gib:.2f} GiB"
        )
        if step_idx == start_step + 1:
            print(f"  [Sample] {responses[0][:200]!r}")
        completed_steps = step_idx

        # --- Bước 4: Lưu checkpoint local & xoay vòng ---
        if step_idx % save_every == 0 and step_idx < max_steps:
            ckpt_dir = work_dir / f"{ckpt_prefix}{step_idx}"
            save_ppo_checkpoint(policy, v_head, tokenizer, ckpt_dir, _trainer_state(step_idx, {"last_metrics": step_record}),
                                optimizer=optimizer, scaler=scaler)
            for old_dir in rotate_checkpoints(work_dir, prefix=ckpt_prefix, keep_last=MAX_LOCAL_CKPTS):
                print(f"[Rotate] Đã xóa checkpoint cũ: {old_dir}")

        del response_ids, responses, raw_scores, scores
        cleanup_vram()

    # Lưu mô hình cuối cùng vào `/kaggle/working/{variant}_final`
    final_dir = work_dir / f"{variant}_final"
    finished = completed_steps >= max_steps
    save_ppo_checkpoint(
        policy, v_head, tokenizer, final_dir,
        _trainer_state(completed_steps, {"elapsed_seconds": round(time.time() - t_global, 2), "finished": finished, "max_steps": max_steps}),
        optimizer=None if finished else optimizer,
        scaler=None if finished else scaler,
    )

    print("=" * 78)
    print(f"HOÀN TẤT HUẤN LUYỆN {variant.upper()} ({completed_steps}/{max_steps} steps) TRONG {(time.time() - t_global) / 60.0:.2f} PHÚT.")
    if not finished:
        print(f"Chưa chạy hết -> phiên sau đặt RESUME_FROM = '{final_dir}' (sau khi gắn output này làm Input).")
    print(f"Final checkpoint: {final_dir}")
    print(f"Training log    : {log_file}")
    print("=" * 78)


if __name__ == "__main__":
    main()
