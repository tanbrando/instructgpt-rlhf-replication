# Kết quả Thực nghiệm Giai đoạn 1 (Baseline RLHF Pipeline)

Tài liệu tổng hợp toàn bộ số liệu đã xác thực từ 4 giai đoạn huấn luyện và đánh giá trên nền tảng `EleutherAI/pythia-1.4b` + LoRA (Kaggle Tesla T4 16 GB VRAM), trích xuất trực tiếp từ các notebook thực thi tại [notebooks/baseline/](../../notebooks/baseline/) và [results/baseline/metrics_summary.json](../../results/baseline/metrics_summary.json).

---

## 1. Stage 1 — Supervised Fine-Tuning (SFT trên Dolly-15k)

- **Người thực hiện**: Trần Hữu Quốc ([01_train_sft_executed.ipynb](../../notebooks/baseline/01_train_sft_executed.ipynb))
- **Thiết lập**: `8,000` mẫu train / `800` mẫu validation / `800` mẫu test, LoRA (`fp32` adapter trên backbone `fp16`), Effective Batch Size = `8`, `adamw_bnb_8bit`, 2 epochs (`2,000` steps, `5,201s`, Peak VRAM `4.03 GiB`).
- **Best Checkpoint**: Step `1000` (Epoch 1.0, `eval_loss = 1.7578`) — ghi nhận hiện tượng **SFT Overfitting nhẹ** sau Epoch 1 khi validation token-mean loss tăng nhẹ từ `1.8518` → `1.8536`, tương đồng xu hướng quan sát trong *Ouyang et al. (2022)*.

| Độ đo (800 mẫu Test) | Base (`Pythia-1.4B`) | SFT (`Pythia-1.4B` + LoRA) | Chênh lệch | Thay đổi (%) |
|---|---:|---:|---:|---:|
| Test Loss (token-mean) | `2.0882` | **`1.8822`** | `-0.2060` | `-9.86%` |
| Test Perplexity | `8.0704` | **`6.5679`** | `-1.5025` | `-18.62%` |
| ROUGE-1 | `0.0931` | **`0.3534`** | `+0.2603` | `+279.59%` |
| ROUGE-2 | `0.0457` | **`0.1996`** | `+0.1539` | `+336.76%` |
| ROUGE-L | `0.0816` | **`0.3003`** | `+0.2187` | **`+268.01%`** |
| Empty Predictions | `6` | **`0`** | `-6` | `-100%` |

- Tỷ lệ thắng theo từng mẫu (ROUGE-L): **SFT thắng `81.6%`** (`653/800`), Hòa `57`, Base thắng `11.2%` (`90/800`).

---

## 2. Stage 2 — Reward Model (RM trên OASST1)

- **Người thực hiện**: Trần Văn Nhật ([02_train_rm_executed.ipynb](../../notebooks/baseline/02_train_rm_executed.ipynb))
- **Thiết lập**: Khởi tạo từ SFT LoRA adapter (`SHA256: 5943534efd7a...`), gắn RM LoRA + scalar reward head (`6,293,504` trainable parameters), huấn luyện 1 epoch (`869` steps) bằng Listwise/Pairwise Ranking Loss trên `OASST1`.
- **Kết quả**:
  - **Validation (`852` prompts @ step 869)**: `loss = 0.6109`, `prompt_accuracy = 67.31%`, `pair_accuracy = 67.99%`.
  - **Test (`415` prompts)**: `loss = 0.6169`, **`prompt_accuracy = 67.41%`**, **`pair_accuracy = 66.93%`**.
  - **Sanity Check**: Câu trả lời đúng (`Paris`: `-4.7971`) > Câu trả lời sai (`Berlin`: `-4.9735`), margin = `+0.1765` (PASS).
  - *Đối chiếu bài báo gốc*: Mức accuracy ~`67.4%` ở cỡ `1.4B` tiệm cận đáng kể so với RM `6B` trong InstructGPT gốc (~`70–73%`).

---

## 3. Stage 3 & 4 — PPO Pure vs PPO-ptx & Đo Alignment Tax

- **Người thực hiện**: Nguyễn Minh Tấn ([03_train_ppo_pure_executed.ipynb](../../notebooks/baseline/03_train_ppo_pure_executed.ipynb), [03_train_ppo_ptx_executed.ipynb](../../notebooks/baseline/03_train_ppo_ptx_executed.ipynb), [04_eval_and_visualize_executed.ipynb](../../notebooks/baseline/04_eval_and_visualize_executed.ipynb))
- **Thiết lập PPO**: `250` steps, Rollout Batch Size = `16`, Adaptive KL (`beta_init = 0.05`, `kl_target = 6.0`), Reward Centering trừ `reward_bias = -2.7095` (mean RM trên 200 demonstration validation), PTX pretraining mix tách **zero-leakage** (`1,800` đoạn train PTX, giữ riêng `200` đoạn cuối tính WikiText PPL trên `31,195` tokens).

### 3.1. Bảng Tổng hợp Hiệu năng & Alignment Tax (`300` mẫu Test + `200` đoạn WikiText Holdout)

| Mô hình | WikiText PPL ($\downarrow$) | $\Delta$ PPL so với Base | Mean RM Score ($\uparrow$) | Std RM | Mean Token Length |
|---|---:|---:|---:|---:|---:|
| **Reference (Ground Truth)** | — | — | `-2.6392` | `0.9744` | `77.43` |
| **Base (`Pythia-1.4B`)** | `15.9668` | `0.0000` | `-2.2915` | `0.6441` | `96.43` |
| **SFT Baseline** | `16.0121` | `+0.0453` | `-2.7825` | `0.8903` | `54.99` |
| **PPO Pure ($\gamma = 0.0$)** | `18.1006` | **`+2.1338`** | `-2.9964` | `0.8762` | `28.80` |
| **PPO-ptx ($\gamma = 0.05$)** | **`16.0006`** | **`+0.0338`** | `-2.4071` | `0.5707` | `81.70` |

### 3.2. Tỷ lệ Thắng theo RM (Pairwise Win/Tie/Lose, $\epsilon = 10^{-4}$)

| Cặp so sánh | Win | Tie | Lose | Win Rate |
|---|---:|---:|---:|---:|
| **PPO-ptx vs PPO Pure** | `219` | `10` | `71` | **`73.00%`** |
| **PPO-ptx vs SFT** | `187` | `21` | `92` | **`62.33%`** |
| **PPO-ptx vs Ref** | `177` | `0` | `123` | `59.00%` |
| **Base vs Ref** | `196` | `0` | `104` | `65.33%` *(xem mục 4)* |
| **SFT vs Ref** | `127` | `1` | `172` | `42.33%` |
| **PPO Pure vs Ref** | `105` | `1` | `194` | `35.00%` |

### 3.3. Phân tích Alignment Tax
- **PPO Pure ($\gamma = 0$)** gây suy giảm ngôn ngữ rõ rệt: WikiText PPL tăng `+2.1338` (`15.9668 → 18.1006`), đồng thời xảy ra hiện tượng **sụp độ dài (length collapse)** chỉ còn `28.80` token.
- **PPO-ptx ($\gamma = 0.05$)** kéo WikiText PPL về `16.0006` ($\Delta = +0.0338$), tương đương **phục hồi `98.42%` Alignment Tax**, đồng thời tăng Mean RM Reward thêm `+0.5893` so với PPO Pure.

---

## 4. Phát hiện Cốt lõi Dẫn tới Giai đoạn 2: Nghịch lý RM Length Bias

Số liệu Giai đoạn 1 làm lộ ra một **nghịch lý khoa học quan trọng**: mặc dù SFT tăng ROUGE-L `+268%` so với Base, khi dùng chính RM để chấm trên tập test 300 mẫu thì **`Base` (`-2.2915`, Win rate `65.33%` vs Ref) lại đạt điểm RM cao hơn cả `PPO-ptx` (`-2.4071`), `SFT` (`-2.7825`) và `PPO Pure` (`-2.9964`)**.

Nguyên nhân sơ bộ từ dữ liệu:
1. **Lệch miền dữ liệu (Domain Shift) giữa SFT và RM**: SFT học trên `Dolly-15k` (câu trả lời súc tích, trung bình `54.99` token), trong khi RM học trên `OASST1` (hội thoại mở, ưa chuộng câu trả lời dài). Kết quả là RM tồn tại **Length Bias** rõ rệt — hệ số tương quan Pearson giữa độ dài và điểm RM trên SFT đạt **$r = 0.5075$ ($p < 10^{-20}$)**.
2. **Hành vi sinh lan man của Base Model**: Do chưa học tín hiệu dừng (EOS) theo chỉ dẫn, `Base` sinh trung bình `96.43` token (thường lặp hoặc tiếp nối văn bản), vô tình khai thác đúng thiên lệch độ dài của RM.
3. **Giới hạn của tự đánh giá bằng proxy RM**: Trong *Ouyang et al. (2022)*, RM chỉ dùng cho huấn luyện RL còn thứ hạng cuối cùng được đánh giá độc lập bởi con người.

Phát hiện này là động lực trực tiếp cho **Giai đoạn 2** được mô tả tại [extended-protocol.md](./extended-protocol.md): (i) đối chiếu RM với **Gemini LLM-as-a-Judge** & **Blind Human Evaluation**, (ii) đo thêm **TruthfulQA** & đường cong **$\gamma$-Sweep**, và (iii) kiểm nghiệm cơ chế **Soft Band Length Penalty (`LC-PPO-ptx`)**.
