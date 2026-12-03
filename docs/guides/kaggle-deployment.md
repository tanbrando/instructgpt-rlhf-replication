# Hướng dẫn Triển khai Thực nghiệm trên Kaggle (Kaggle Deployment Guide)

Toàn bộ các bước huấn luyện GPU (**SFT**, **Reward Model**, **PPO Pure**, **PPO-ptx**, **$\gamma$-Sweep**, **`LC-PPO-ptx`**) và suy luận đánh giá 5-Pass/TruthfulQA được thiết kế để chạy mượt trên **Kaggle Notebook (GPU Tesla T4 — 16 GB VRAM)**.

---

## 1. Cấu hình Kaggle Notebook Chuẩn

Khi tạo hoặc nhân bản notebook trên Kaggle:
1. **Accelerator**: Chọn **GPU T4 x2** (hoặc **GPU T4 x1**; pipeline hiện tại chạy single-GPU ổn định ~4–7 GiB VRAM, tránh lỗi `DataParallel` với PEFT).
2. **Internet**: Bật **On** (để tải backbone `EleutherAI/pythia-1.4b` từ HuggingFace Hub và dataset `truthful_qa` khi cần).
3. **Add Input (Kaggle Datasets bắt buộc)**:
   - `quctrnhu/dataset-instructgpt` (dữ liệu đã tiền xử lý & tách zero-leakage)
   - `tanbrando/rlhf-instructgpt-rs-sft` (SFT LoRA adapter — SHA256 `5943534efd7a`)
   - `tanbrando/rlhf-instructgpt-rs-rm` (Reward Model LoRA + `reward_head.safetensors`)
   - Khi chạy đánh giá hợp nhất, gắn thêm các Kaggle Dataset chứa checkpoint PPO/PPO-ptx/$\gamma$-Sweep/`LC-PPO-ptx`.

---

## 2. Chạy Huấn luyện Biến thể Mở rộng

Trước khi chạy các script trong `src/`, clone repository vào `/kaggle/working`:

```bash
!git clone https://github.com/tanbrando/instructgpt-rlhf-replication.git /kaggle/working/repo
%cd /kaggle/working/repo
```

Các script trong `src/train_ppo_ptx.py` tự động dò toàn bộ đường dẫn trong `/kaggle/input/datasets/...` (không cần sửa cứng đường dẫn thủ công).

### 2.1. Chạy Quét Hệ số PTX ($\gamma$-Sweep)
> **Lưu ý quan trọng về `--work-dir`**: Ở bản baseline `src/train_ppo_ptx.py`, hàm `resolve_variant_name(ptx_coef)` ánh xạ mọi `ptx_coef > 0` thành tên biến thể `"ppo_ptx"`. Do đó, **bắt buộc truyền `--work-dir` riêng cho từng mốc $\gamma$** (tránh ghi đè `ppo_ptx_final/` và `ppo_ptx_training_log.jsonl`), rồi đổi tên thư mục thành `ppo_ptx_g001`, `ppo_ptx_g020`, `ppo_ptx_g050` trước khi xuất bản Kaggle Dataset (hoặc chạy trên 3 phiên notebook độc lập).

Chạy từng mốc $\gamma \in \{0.01, 0.2, 0.5\}$ (~75–85 phút/lần trên Tesla T4):

```bash
python src/train_ppo_ptx.py --ptx-coef 0.01 --max-steps 250 --work-dir /kaggle/working/run_g001
python src/train_ppo_ptx.py --ptx-coef 0.20 --max-steps 250 --work-dir /kaggle/working/run_g020
python src/train_ppo_ptx.py --ptx-coef 0.50 --max-steps 250 --work-dir /kaggle/working/run_g050
```

### 2.2. Chạy Length-Controlled PPO-ptx (`LC-PPO-ptx`)
> **Điều kiện tiên quyết**: Chỉ chạy lệnh bên dưới **sau khi hạng mục `N1` đã được merge** vào `src/train_ppo_ptx.py` (vì bản baseline dùng `parse_known_args()` sẽ âm thầm bỏ qua cờ `--length-control` nếu chưa được cài đặt).

```bash
python src/train_ppo_ptx.py \
  --ptx-coef 0.05 \
  --length-control \
  --lc-min-len 30 \
  --lc-max-len 90 \
  --lc-short-coef 0.015 \
  --lc-long-coef 0.010 \
  --lc-max-penalty 0.75 \
  --max-steps 250 \
  --work-dir /kaggle/working/run_lc_ppo_ptx
```

---

## 3. Kiểm tra Hợp lệ & Xuất bản Checkpoint sang Kaggle Dataset

Sau mỗi phiên chạy hoàn tất trên `/kaggle/working/`:
1. Kiểm tra `trainer_state.json` xác nhận `"finished": true` và `"step": 250`.
2. Kiểm tra thông báo `[RM Verify] PASS — SFT adapter SHA256 khớp run.json của RM` trong log.
3. Kiểm tra không có rò rỉ dữ liệu PTX: `[Dataset PTX] Đã tách zero-leakage ... 1,800 đoạn train PTX (giữ riêng 200 đoạn cuối cho Module 4 PPL)`.
4. Bấm **Save Version → Save & Run All** trên Kaggle, sau đó vào mục **Output → + New Dataset** để xuất thư mục checkpoint + file `*_training_log.jsonl` thành một **Kaggle Dataset ở chế độ Public**.
5. Cập nhật slug Public mới vào:
   - `configs/artifacts_manifest.json`
   - [docs/experiments/artifacts-registry.md](../experiments/artifacts-registry.md)

---

## 4. Lưu ý Xử lý Xung đột Thư viện trên Kaggle

- Trên image Kaggle mới, `torchao < 0.16.0` có thể xung đột với `peft`. Các notebook trong `notebooks/baseline/` đã tích hợp sẵn hàm `setup_runtime_environment()` tự phát hiện và xử lý trước khi import `torch` — **luôn giữ cell kiểm tra môi trường ở đầu notebook** trước mọi lệnh `import torch`.
- Không chạy `pip install` đè phiên bản `torch` sau khi `torch` đã được nạp vào tiến trình Python; nếu cần đổi phiên bản `transformers`/`peft`, cài đặt ở cell đầu tiên rồi mới import.
