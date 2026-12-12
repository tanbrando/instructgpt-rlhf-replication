# Danh mục Tài nguyên Thực nghiệm (Kaggle Datasets, Notebooks & Results)

Tài liệu này là nguồn tham chiếu tập trung cho toàn bộ **Datasets**, **Model Checkpoints**, **Kaggle Notebooks** và **Artifacts Kết quả** của dự án. Do giới hạn dung lượng của GitHub (< 100 MB/file), toàn bộ dữ liệu `.parquet` và trọng số `.safetensors` được lưu trữ công khai trên **Kaggle Datasets** và khai báo cấu trúc máy đọc tại [configs/artifacts_manifest.json](../../configs/artifacts_manifest.json).

---

## 1. Kaggle Datasets — Dữ liệu & Checkpoints Giai đoạn 1 (Baseline)

| Tài nguyên | Kaggle Slug & Liên kết | Đường dẫn Mount trên Kaggle | Người phụ trách | Ghi chú kỹ thuật & Checksum |
|---|---|---|---|---|
| **Prepared Dataset** (`Dolly-15k`, `OASST1`, `WikiText PTX`, `Test sets`) | [`quctrnhu/dataset-instructgpt`](https://www.kaggle.com/datasets/quctrnhu/dataset-instructgpt) | `/kaggle/input/datasets/quctrnhu/dataset-instructgpt/prepared_instructgpt` | Trần Hữu Quốc | SFT `8,000 / 800 / 800`; PTX `1,800` train + `200` holdout zero-leakage; Test `300` mẫu (`tests/test.parquet`) |
| **Stage 1 — SFT LoRA Adapter** | [`tanbrando/rlhf-instructgpt-rs-sft`](https://www.kaggle.com/datasets/tanbrando/rlhf-instructgpt-rs-sft) *(mirror: [`rnvnnht/sft-output`](https://www.kaggle.com/datasets/rnvnnht/sft-output))* | `/kaggle/input/datasets/tanbrando/rlhf-instructgpt-rs-sft/instructgpt_sft_experiment/checkpoints/best_lora_adapter` | Trần Hữu Quốc *(lưu trữ: Tấn)* | Best checkpoint Epoch 1 (Step 1000, `eval_loss = 1.7578`), SHA256 prefix `5943534efd7a` |
| **Stage 2 — Reward Model (RM)** | [`tanbrando/rlhf-instructgpt-rs-rm`](https://www.kaggle.com/datasets/tanbrando/rlhf-instructgpt-rs-rm) | `/kaggle/input/datasets/tanbrando/rlhf-instructgpt-rs-rm/oasst1_pythia_rm` | Trần Văn Nhật *(lưu trữ: Tấn)* | `best_rm_adapter` + `reward_head.safetensors`; test `prompt_acc = 67.41%` |
| **Stage 3 — PPO Pure ($\gamma = 0.0$)** | [`tanbrando/rlhf-instructgpt-rs-ppo-pure`](https://www.kaggle.com/datasets/tanbrando/rlhf-instructgpt-rs-ppo-pure) | `/kaggle/input/datasets/tanbrando/rlhf-instructgpt-rs-ppo-pure/ppo_pure_final` | Nguyễn Minh Tấn | 250 PPO steps, Adaptive KL (`beta_final = 0.0529`), kèm `ppo_pure_training_log.jsonl` |
| **Stage 3 — PPO-ptx ($\gamma = 0.05$)** | [`tanbrando/rlhf-instructgpt-rs-ppo-ptx`](https://www.kaggle.com/datasets/tanbrando/rlhf-instructgpt-rs-ppo-ptx) | `/kaggle/input/datasets/tanbrando/rlhf-instructgpt-rs-ppo-ptx/ppo_ptx_final` | Nguyễn Minh Tấn | 250 PPO steps, `ptx_coef = 0.05`, kèm `ppo_ptx_training_log.jsonl` |

---

## 2. Kaggle Datasets — Checkpoints & Đánh giá Giai đoạn 2 (Mở rộng)

| Tài nguyên | Cấu hình chính | Người phụ trách | Kaggle Slug & Liên kết | Trạng thái |
|---|---|---|---|---|
| **PPO-ptx ($\gamma = 0.01$)** | `ptx_coef = 0.01`, 250 steps, `seed = 42` | Trần Hữu Quốc | [`quctrnhu/rlhf-instructgpt-gamma-sweep`](https://www.kaggle.com/datasets/quctrnhu/rlhf-instructgpt-gamma-sweep) | **Completed** |
| **PPO-ptx ($\gamma = 0.20$)** | `ptx_coef = 0.20`, 250 steps, `seed = 42` | Trần Hữu Quốc | [`quctrnhu/rlhf-instructgpt-gamma-sweep`](https://www.kaggle.com/datasets/quctrnhu/rlhf-instructgpt-gamma-sweep) | **Completed** |
| **PPO-ptx ($\gamma = 0.50$)** | `ptx_coef = 0.50`, 250 steps, `seed = 42` | Trần Hữu Quốc | [`quctrnhu/rlhf-instructgpt-gamma-sweep`](https://www.kaggle.com/datasets/quctrnhu/rlhf-instructgpt-gamma-sweep) | **Completed** |
| **Length-Controlled PPO-ptx (`LC-PPO-ptx`)** | `ptx_coef = 0.05`, Soft Band `[30, 90]`, $\lambda_{\text{short}}=0.015$, $\lambda_{\text{long}}=0.010$, 250 steps (mean valid len 50 step cuối = `53.63` token) | Trần Văn Nhật | [`rnvnnht/run-lc-ppo-ptx`](https://www.kaggle.com/datasets/rnvnnht/run-lc-ppo-ptx) | **Completed** |
| **Debiased Reward Model (`RM_v2`)** | OASST1 + `25%` synthetic repetition negatives (`train`-only) | Nguyễn Minh Tấn | [`tanbrando/rlhf-instructgpt-rs-rm-v2`](https://www.kaggle.com/datasets/tanbrando/rlhf-instructgpt-rs-rm-v2) | **Completed** |
| **PPO-ptx (`RM_v2`)** | `ptx_coef = 0.05`, 250 steps, dùng `RM_v2` làm hàm thưởng | Nguyễn Minh Tấn | [`tanbrando/rlhf-instructgpt-rs-ppo-ptx-w-rmv2`](https://www.kaggle.com/datasets/tanbrando/rlhf-instructgpt-rs-ppo-ptx-w-rmv2) | **Completed** |
| **Eval Unified w/ `RM_v2` (Cross-RM2 Outputs)** | 300 mẫu re-scored bằng `RM_v2` (`benchmark_cross_rm2_300.csv`, summary JSON/MD, biểu đồ 300 DPI) | Nguyễn Minh Tấn | [`tanbrando/rlhf-instructgpt-rs-eval-unified-w-rmv2`](https://www.kaggle.com/datasets/tanbrando/rlhf-instructgpt-rs-eval-unified-w-rmv2) | **Completed** |

---

## 3. Danh mục Notebooks (Local Repository ↔ Kaggle Notebooks)

| Giai đoạn | File trong Repository | Mục đích | Người phụ trách | Link Kaggle Notebook công khai |
|---|---|---|---|---|
| Stage 1 (SFT) | [01_train_sft_executed.ipynb](../../notebooks/baseline/01_train_sft_executed.ipynb) | Huấn luyện & đánh giá SFT trên Dolly-15k (800 mẫu test) | Trần Hữu Quốc | [Pythia-1.4B + LoRA — INSTRUCTGPT FULL SFT TRAINING](https://www.kaggle.com/code/quctrnhu/pythia-1-4b-lora-instructgpt-full-sft-training/notebook) |
| Stage 2 (RM) | [02_train_rm_executed.ipynb](../../notebooks/baseline/02_train_rm_executed.ipynb) | Huấn luyện Reward Model Listwise Ranking trên OASST1 | Trần Văn Nhật | [Reward Model](https://www.kaggle.com/code/rnvnnht/reward-model) |
| Stage 3 (PPO Pure) | [03_train_ppo_pure_executed.ipynb](../../notebooks/baseline/03_train_ppo_pure_executed.ipynb) | Huấn luyện & log kết quả chạy thật PPO thuần ($\gamma = 0$) trên Kaggle | Nguyễn Minh Tấn | [RLHF-InstructGPT (PPO-pure)](https://www.kaggle.com/code/tanbrando/rlhf-instructgpt-ppo-pure) |
| Stage 3 (PPO-ptx) | [03_train_ppo_ptx_executed.ipynb](../../notebooks/baseline/03_train_ppo_ptx_executed.ipynb) | Huấn luyện & log kết quả chạy thật PPO-ptx ($\gamma = 0.05$) trên Kaggle | Nguyễn Minh Tấn | [RLHF-InstructGPT (PPO-ptx)](https://www.kaggle.com/code/tanbrando/rlhf-instructgpt-ppo-ptx) |
| Stage 4 (Eval 5-Pass) | [04_eval_and_visualize_executed.ipynb](../../notebooks/baseline/04_eval_and_visualize_executed.ipynb) | Đánh giá 5-Pass, tính Alignment Tax & xuất 5 biểu đồ 300 DPI | Nguyễn Minh Tấn | [RLHF-InstructGPT (Eval)](https://www.kaggle.com/code/tanbrando/rlhf-instructgpt-eval) |
| Extended ($\gamma$-Sweep) | [03c_gamma_sweep.ipynb](../../notebooks/extended/03c_gamma_sweep.ipynb) | Quét hệ số $\gamma \in \{0.01, 0.20, 0.50\}$ tuần tự trong 1 notebook | Trần Hữu Quốc | [03c-gamma-sweep](https://www.kaggle.com/code/quctrnhu/03c-gamma-sweep) |
| Extended (`LC-PPO-ptx`) | [03b_train_lc_ppo_ptx.ipynb](../../notebooks/extended/03b_train_lc_ppo_ptx.ipynb) | Huấn luyện Length-Controlled PPO-ptx (Soft Band Penalty) | Trần Văn Nhật | [RLHF-InstructGPT (LC-PPO-ptx)](https://www.kaggle.com/code/rnvnnht/rlhf-instructgpt-lc-ppo-ptx) |
| Extended (Unified Eval) | [04b_eval_unified.ipynb](../../notebooks/extended/04b_eval_unified.ipynb) | Đánh giá hợp nhất toàn bộ biến thể ($\gamma$-Sweep + `LC-PPO-ptx`) & Pareto Curve | Trần Hữu Quốc | [04b-eval-unified](https://www.kaggle.com/code/quctrnhu/04b-eval-unified) |
| Extended (TruthfulQA) | [04c_truthfulqa_eval.ipynb](../../notebooks/extended/04c_truthfulqa_eval.ipynb) | Đánh giá TruthfulQA MC1/MC2 (200 mẫu) cho toàn bộ biến thể & xuất biểu đồ | Trần Hữu Quốc | [04c-truthfulqa-eval](https://www.kaggle.com/code/quctrnhu/04c-truthfulqa-eval) |
| Extended (`RM_v2`) | [02b_train_rm_v2_debiased.ipynb](../../notebooks/extended/02b_train_rm_v2_debiased.ipynb) | Huấn luyện Anti-Repetition Debiased RM (`RM_v2`, OASST1 + mẫu âm lặp câu chỉ trên `train`) | Nguyễn Minh Tấn | [RLHF-InstructGPT (RM-v2)](https://www.kaggle.com/code/tanbrando/rlhf-instructgpt-rm-v2) |
| Extended (`PPO-ptx RM_v2`) | [03d_train_ppo_ptx_rm_v2.ipynb](../../notebooks/extended/03d_train_ppo_ptx_rm_v2.ipynb) | Huấn luyện `PPO-ptx` ($\gamma = 0.05$) với `RM_v2` để đối chứng trực tiếp với `LC-PPO-ptx` | Nguyễn Minh Tấn | [RLHF-InstructGPT (PPO-ptx w/ RM_v2)](https://www.kaggle.com/code/tanbrando/rlhf-instructgpt-ppo-ptx-w-rmv2) |
| Extended (Cross-RM2) | [04d_cross_rm2_eval.ipynb](../../notebooks/extended/04d_cross_rm2_eval.ipynb) | Chấm đối chứng chéo (`RM1 × RM_v2`) trên 300 mẫu `benchmark_full_300.csv` bằng `RM_v2` | Nguyễn Minh Tấn | [RLHF-InstructGPT (Eval Unified w/ RM_v2)](https://www.kaggle.com/code/tanbrando/rlhf-instructgpt-eval-unified-w-rmv2) |

---

## 4. Danh mục Artifacts Kết quả (Results & Figures)

| File kết quả trong Repository | Nội dung | Trạng thái |
|---|---|---|
| [results/baseline/metrics_summary.json](../../results/baseline/metrics_summary.json) | Toàn bộ chỉ số đánh giá 5-Pass Giai đoạn 1 (Mean Reward, Win/Tie/Lose, WikiText PPL, Alignment Tax, Length Correlation) | **Sẵn sàng** |
| [results/metrics_summary.json](../../results/metrics_summary.json) | Bảng tổng hợp chỉ số hợp nhất cho toàn bộ 9 mô hình (Baseline + $\gamma$-Sweep + `LC-PPO-ptx` + `PPO-ptx (RM_v2)`) | **Sẵn sàng** |
| [results/gamma_sweep_summary.json](../../results/gamma_sweep_summary.json) | Bảng số liệu đường cong Pareto đánh đổi Win-rate/Reward vs WikiText PPL theo $\gamma$ | **Sẵn sàng** |
| [results/truthfulqa_summary.json](../../results/truthfulqa_summary.json) & [results/truthfulqa_report.md](../../results/truthfulqa_report.md) | Điểm TruthfulQA MC1/MC2 (200 mẫu) cho toàn bộ 9 mô hình | **Sẵn sàng** |
| [results/llm_judge_results.jsonl](../../results/llm_judge_results.jsonl) & [results/llm_judge_report.md](../../results/llm_judge_report.md) | Log chấm cặp Position-Swapped bằng `gemini-3.5-flash-lite` (7 cặp × 150 = 1.050 lượt) | **Sẵn sàng** |
| [results/human_eval_summary.json](../../results/human_eval_summary.json) & [results/human_eval_report.md](../../results/human_eval_report.md) | Kết quả Blind Human Evaluation (`4` cặp × `30` mẫu = `120` câu/người, `3` raters, `Fleiss' κ = 0.5924`) | **Sẵn sàng** |
| [results/cross_rm2_summary.json](../../results/cross_rm2_summary.json) & [results/cross_rm2_report.md](../../results/cross_rm2_report.md) | Bảng đối chứng chéo `RM1 × RM_v2` (thứ hạng, win-rate, tương quan lặp 4-gram) | **Sẵn sàng** |
| [results/category_breakdown.json](../../results/category_breakdown.json) & [results/category_breakdown_report.md](../../results/category_breakdown_report.md) | Thống kê theo 8 tác vụ Dolly-15k (`RM1`, `RM_v2`, lặp 4-gram, win-rate) kèm đối chiếu TruthfulQA, LLM-as-a-Judge & placeholder Human Eval | **Sẵn sàng** |
| [results/qualitative_case_studies.md](../../results/qualitative_case_studies.md) | Phân tích định tính 5 mẫu đối chứng tiêu biểu trích từ `benchmark_full_300.csv` | **Sẵn sàng** |
| [results/benchmark_cross_rm2_300.csv](../../results/benchmark_cross_rm2_300.csv) | Bảng benchmark đầy đủ 300 mẫu × 43 cột gồm cả điểm `RM1` và `RM_v2` cho toàn bộ 10 mốc/mô hình | **Sẵn sàng** |
| [results/benchmark_full_300.csv](../../results/benchmark_full_300.csv) | Bảng phản hồi chi tiết 300 mẫu × 33 cột cho toàn bộ 10 mốc/mô hình (gồm cả `PPO-ptx (RM_v2)`, dùng cho phân tích & Demo Offline Fallback) | **Sẵn sàng** |
| [results/figures/*.png](../../results/figures) | Tập biểu đồ chuẩn công bố 300 DPI (`fig1`–`fig8`, TruthfulQA) phục vụ báo cáo IMRaD và Slide | **Sẵn sàng** |
