#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InstructGPT RLHF Replication — Serverless Inference Backend on Modal (Work Package N3).

Triển khai endpoint `POST /generate` chạy trên 1x GPU Tesla T4 (16 GB VRAM):
  - Lưu cache backbone `EleutherAI/pythia-1.4b` và 5 Kaggle adapter datasets trên Modal Volume (`/cache`).
  - Nạp sẵn trong `@modal.enter()`:
      1. `base_model` (`pythia-1.4b` FP16) -> sinh `base`
      2. `policy_model` (`sft_merged` FP16 + 3 LoRA adapters: `ppo_pure`, `ppo_ptx`, `lc_ppo_ptx`)
         chuyển đổi động bằng `disable_adapter()` (ra `sft`) và `set_adapter(...)` (<1 ms)
      3. `rm_model` (`sft_merged.gpt_neox` FP16 + `best_rm_adapter` + `reward_head.safetensors`)
         chấm điểm RM cho cả 5 phản hồi trong 1 batch (EOS pooling khớp 100% Stage 2 & 3).

Triển khai:
    pip install modal
    modal setup
    modal deploy demo/modal_server.py
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


BASE_MODEL = "EleutherAI/pythia-1.4b"
MODEL_ORDER = ("base", "sft", "ppo_pure", "ppo_ptx", "lc_ppo_ptx", "ppo_ptx_rm_v2")

# Khớp 100% với configs/artifacts_manifest.json (toàn bộ Kaggle Datasets Public)
KAGGLE_SLUGS: Dict[str, str] = {
    "sft": "tanbrando/rlhf-instructgpt-rs-sft",
    "rm": "tanbrando/rlhf-instructgpt-rs-rm",
    "ppo_pure": "tanbrando/rlhf-instructgpt-rs-ppo-pure",
    "ppo_ptx": "tanbrando/rlhf-instructgpt-rs-ppo-ptx",
    "lc_ppo_ptx": "rnvnnht/run-lc-ppo-ptx",
    "ppo_ptx_rm_v2": "tanbrando/rlhf-instructgpt-rs-ppo-ptx-w-rmv2",
}

MAX_PROMPT_TOKENS = 384
PROMPT_TAIL_KEEP = 10
DEFAULT_MAX_NEW_TOKENS = 128
MAX_RM_TOKENS = 512
RM_PROMPT_LIMIT = 320

PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n"
    "### Instruction:\n{instruction}\n"
    "### Input:\n{context}\n"
    "### Response:\n"
)

STOP_MARKERS = ("\n### Instruction:", "\n### Input:", "\n### Response:")


# =============================================================================
# 1. CÁC HÀM TIỆN ÍCH THUẦN PYTHON (TESTABLE LOCAL KHÔNG CẦN GPU / MODAL)
# =============================================================================
def format_prompt(instruction: str, context: str = "") -> str:
    """Định dạng prompt theo chuẩn InstructGPT dùng chung toàn nhóm."""
    return PROMPT_TEMPLATE.format(
        instruction=(instruction or "").strip(),
        context=(context or "").strip(),
    )


def clean_generated_text(text: str) -> str:
    """Cắt bỏ phần tràn sau các stop marker (khớp `clean_response_text` của Stage 4)."""
    out = str(text or "")
    for marker in STOP_MARKERS:
        idx = out.find(marker)
        if idx != -1:
            out = out[:idx]
    return out.strip()


def find_adapter_dir(root: Path, preferred_names: Sequence[str] = ()) -> Optional[Path]:
    """Dò thư mục chứa `adapter_config.json` (ưu tiên tên khớp `preferred_names`)."""
    if not root.exists():
        return None
    candidates = [p.parent for p in root.rglob("adapter_config.json")]
    if not candidates:
        return None
    for pref in preferred_names:
        for cand in sorted(candidates):
            if pref in cand.as_posix().lower():
                return cand
    return sorted(candidates)[0]


def find_rm_dir(root: Path) -> Optional[Path]:
    """Dò thư mục Reward Model chứa đồng thời `best_rm_adapter` và `reward_head.safetensors`."""
    if not root.exists():
        return None
    for head in sorted(root.rglob("reward_head.safetensors")):
        parent = head.parent
        if (parent / "best_rm_adapter" / "adapter_config.json").exists():
            return parent
    return None


def build_generate_response_payload(
    prompt: str,
    responses: Dict[str, str],
    rm_scores: Dict[str, Optional[float]],
    token_lengths: Dict[str, int],
    latency_sec: float,
    mode: str = "live",
) -> Dict[str, Any]:
    """Chuẩn hóa JSON trả về của endpoint `POST /generate`."""
    return {
        "mode": mode,
        "prompt": prompt,
        "models": list(MODEL_ORDER),
        "responses": {k: str(responses.get(k, "")) for k in MODEL_ORDER},
        "rm_scores": {
            k: (round(float(rm_scores[k]), 4) if rm_scores.get(k) is not None else None)
            for k in MODEL_ORDER
        },
        "token_lengths": {k: int(token_lengths.get(k, 0)) for k in MODEL_ORDER},
        "latency_sec": round(float(latency_sec), 2),
    }


# =============================================================================
# 2. MODAL SERVERLESS GPU APP (TESLA T4 + VOLUME CACHE + DYNAMIC LORA)
# =============================================================================
try:
    import modal
except ImportError:  # Cho phép import các helper thuần Python trên máy chưa cài modal
    modal = None


if modal is not None:
    app = modal.App("instructgpt-rlhf-demo")
    cache_volume = modal.Volume.from_name("instructgpt-rlhf-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.3.0",
            "transformers>=4.45.0",
            "peft>=0.13.0",
            "accelerate>=0.34.0",
            "safetensors>=0.4.3",
            "kagglehub>=0.3.0",
            "fastapi[standard]>=0.115.0",
            "pydantic>=2.7.0",
        )
        .env(
            {
                "HF_HOME": "/cache/hf",
                "KAGGLEHUB_CACHE": "/cache/kagglehub",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
    )

    @app.cls(
        gpu="T4",
        image=image,
        volumes={"/cache": cache_volume},
        scaledown_window=1800,
        timeout=600,
    )
    class InstructGPTDemoService:
        """Nạp 1 lần trên T4 và phục vụ đồng thời 6 mô hình + chấm RM."""

        def _ensure_kaggle_artifacts(self) -> Dict[str, Path]:
            import shutil
            import kagglehub

            adapters_root = Path("/cache/adapters")
            adapters_root.mkdir(parents=True, exist_ok=True)
            resolved: Dict[str, Path] = {}
            dirty = False

            for key, slug in KAGGLE_SLUGS.items():
                dest = adapters_root / key
                if not dest.exists() or not any(dest.iterdir()):
                    print(f"[Cache] Downloading Kaggle dataset '{slug}' -> {dest}")
                    src_dir = Path(kagglehub.dataset_download(slug))
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(src_dir, dest)
                    dirty = True

                if key == "rm":
                    found = find_rm_dir(dest)
                elif key == "sft":
                    found = find_adapter_dir(dest, preferred_names=("best_lora_adapter",))
                elif key == "ppo_pure":
                    found = find_adapter_dir(dest, preferred_names=("ppo_pure_final", "ppo_pure"))
                elif key == "ppo_ptx":
                    found = find_adapter_dir(dest, preferred_names=("ppo_ptx_final", "ppo_ptx"))
                elif key == "ppo_ptx_rm_v2":
                    found = find_adapter_dir(dest, preferred_names=("run_ppo_ptx_rm_v2/ppo_ptx_final", "ppo_ptx_final"))
                else:
                    found = find_adapter_dir(dest, preferred_names=("lc_ppo_ptx_final", "lc_ppo_ptx"))

                if found is None:
                    raise FileNotFoundError(f"Không tìm thấy adapter/RM hợp lệ cho '{key}' trong {dest}")
                resolved[key] = found
                print(f"[Artifact] {key:10s} -> {found}")

            if dirty:
                cache_volume.commit()
            return resolved

        @modal.enter()
        def load_models(self) -> None:
            import torch
            from torch import nn
            from peft import PeftModel
            from safetensors.torch import load_file
            from transformers import AutoModelForCausalLM, AutoTokenizer

            t0 = time.time()
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            paths = self._ensure_kaggle_artifacts()

            # 1. Tokenizer (pad_token = eos_token khớp Stage 1–3)
            self.tokenizer = AutoTokenizer.from_pretrained(str(paths["sft"]))
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"

            # 2. Base model (`pythia-1.4b` FP16)
            self.base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype).to(self.device)
            self.base_model.eval()

            # 3. SFT merged + 3 PPO LoRA adapters cho chuyển đổi động (hot-swap)
            sft_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
            sft_merged = PeftModel.from_pretrained(sft_base, str(paths["sft"])).merge_and_unload()
            sft_merged = sft_merged.to(self.device)
            sft_merged.eval()

            self.policy_model = PeftModel.from_pretrained(
                sft_merged, str(paths["ppo_pure"]), adapter_name="ppo_pure"
            )
            self.policy_model.load_adapter(str(paths["ppo_ptx"]), adapter_name="ppo_ptx")
            self.policy_model.load_adapter(str(paths["lc_ppo_ptx"]), adapter_name="lc_ppo_ptx")
            self.policy_model.load_adapter(str(paths["ppo_ptx_rm_v2"]), adapter_name="ppo_ptx_rm_v2")
            self.policy_model.eval()

            # 4. Frozen Reward Model (`sft_merged.gpt_neox` + `best_rm_adapter` + `reward_head.safetensors`)
            rm_lm = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
            rm_sft = PeftModel.from_pretrained(rm_lm, str(paths["sft"])).merge_and_unload()
            rm_encoder = PeftModel.from_pretrained(rm_sft.gpt_neox, str(paths["rm"] / "best_rm_adapter"))
            rm_encoder = rm_encoder.to(self.device).eval()

            head_sd = load_file(str(paths["rm"] / "reward_head.safetensors"))
            hidden_size = rm_encoder.config.hidden_size
            rm_head = nn.Linear(hidden_size, 1, bias="bias" in head_sd)
            rm_head.load_state_dict(head_sd)
            self.rm_encoder = rm_encoder
            self.rm_head = rm_head.to(self.device).float().eval()

            # Commit HF backbone cache lên Modal Volume để cold-start sau nhanh hơn
            cache_volume.commit()
            print(f"[Ready] Loaded 5 models + RM on {self.device} in {time.time() - t0:.1f}s")

        def _encode_prompt(self, prompt: str) -> List[int]:
            ids = list(self.tokenizer.encode(prompt, add_special_tokens=False))
            if len(ids) > MAX_PROMPT_TOKENS:
                ids = ids[: MAX_PROMPT_TOKENS - PROMPT_TAIL_KEEP] + ids[-PROMPT_TAIL_KEEP:]
            return ids if ids else [int(self.tokenizer.eos_token_id)]

        def _generate_one(
            self,
            model: Any,
            prompt_ids: List[int],
            max_new_tokens: int,
            temperature: float,
            top_p: float,
        ) -> tuple[str, int]:
            import torch

            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            attention_mask = torch.ones_like(input_ids)
            do_sample = temperature > 1e-4

            gen_kwargs: Dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": int(max(16, min(max_new_tokens, 256))),
                "pad_token_id": int(self.tokenizer.eos_token_id),
                "eos_token_id": int(self.tokenizer.eos_token_id),
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            with torch.inference_mode():
                out = model.generate(**gen_kwargs)

            new_tokens = out[0][len(prompt_ids) :].tolist()
            eos_id = int(self.tokenizer.eos_token_id)
            valid_tokens: List[int] = []
            for t in new_tokens:
                if int(t) == eos_id:
                    break
                valid_tokens.append(int(t))
            raw_text = self.tokenizer.decode(valid_tokens, skip_special_tokens=True)
            cleaned = clean_generated_text(raw_text)
            clean_token_len = len(self.tokenizer.encode(cleaned, add_special_tokens=False)) if cleaned else 0
            return cleaned, clean_token_len

        def _score_rm_batch(self, prompt: str, responses: List[str]) -> List[float]:
            import torch

            eos_id = int(self.tokenizer.eos_token_id)
            p_ids = self.tokenizer.encode(prompt, add_special_tokens=False)[-RM_PROMPT_LIMIT:]
            seqs: List[List[int]] = []
            for resp in responses:
                budget = max(0, MAX_RM_TOKENS - len(p_ids) - 1)
                y_ids = self.tokenizer.encode(resp.strip(), add_special_tokens=False)[:budget]
                seqs.append(p_ids + y_ids + [eos_id])

            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), eos_id, dtype=torch.long, device=self.device)
            attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
            eos_positions: List[int] = []
            for i, s in enumerate(seqs):
                input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                attention_mask[i, : len(s)] = 1
                eos_positions.append(len(s) - 1)

            with torch.inference_mode():
                hidden = self.rm_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).last_hidden_state
                idx = torch.arange(len(seqs), device=self.device)
                pos = torch.tensor(eos_positions, dtype=torch.long, device=self.device)
                pooled = hidden[idx, pos, :].float()
                scores = self.rm_head(pooled).squeeze(-1).tolist()
            return [float(s) for s in (scores if isinstance(scores, list) else [scores])]

        @modal.method()
        def run_comparison(
            self,
            instruction: str,
            context: str = "",
            max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
            temperature: float = 0.0,
            top_p: float = 0.9,
        ) -> Dict[str, Any]:
            t0 = time.time()
            prompt = format_prompt(instruction, context)
            prompt_ids = self._encode_prompt(prompt)

            responses: Dict[str, str] = {}
            token_lengths: Dict[str, int] = {}

            # 1. Base
            responses["base"], token_lengths["base"] = self._generate_one(
                self.base_model, prompt_ids, max_new_tokens, temperature, top_p
            )

            # 2. SFT (disable PPO adapters on sft_merged)
            with self.policy_model.disable_adapter():
                responses["sft"], token_lengths["sft"] = self._generate_one(
                    self.policy_model, prompt_ids, max_new_tokens, temperature, top_p
                )

            # 3-6. PPO Pure, PPO-ptx, LC-PPO-ptx, PPO-ptx (RM_v2) (hot-swap LoRA adapters)
            for adapter_name in ("ppo_pure", "ppo_ptx", "lc_ppo_ptx", "ppo_ptx_rm_v2"):
                self.policy_model.set_adapter(adapter_name)
                responses[adapter_name], token_lengths[adapter_name] = self._generate_one(
                    self.policy_model, prompt_ids, max_new_tokens, temperature, top_p
                )

            ordered_resps = [responses[k] for k in MODEL_ORDER]
            scored = self._score_rm_batch(prompt, ordered_resps)
            rm_scores = {k: scored[i] for i, k in enumerate(MODEL_ORDER)}

            return build_generate_response_payload(
                prompt=prompt,
                responses=responses,
                rm_scores=rm_scores,
                token_lengths=token_lengths,
                latency_sec=time.time() - t0,
                mode="live",
            )

    @app.function(image=image, timeout=600)
    @modal.fastapi_endpoint(method="POST")
    def generate(payload: Dict[str, Any]) -> Dict[str, Any]:
        """HTTP endpoint `POST /generate` cho Gradio UI (`demo/app.py`)."""
        instruction = str(payload.get("instruction") or "").strip()
        if not instruction:
            return {"error": "Field 'instruction' is required."}
        context = str(payload.get("context") or "")
        max_new_tokens = int(payload.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        temperature = float(payload.get("temperature", 0.0))
        top_p = float(payload.get("top_p", 0.9))

        service = InstructGPTDemoService()
        return service.run_comparison.remote(
            instruction=instruction,
            context=context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
