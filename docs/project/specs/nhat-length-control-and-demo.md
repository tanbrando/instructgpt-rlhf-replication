# Bảng Đặc tả Công việc — Trần Văn Nhật

- **Vai trò Giai đoạn 1 (Đã hoàn thành)**: Triển khai & huấn luyện **Stage 2: Reward Model (RM)** theo Listwise/Pairwise Ranking Loss trên OASST1 (`02_train_rm_executed.ipynb`, `prompt_accuracy = 67.41%`, `pair_accuracy = 66.93%`).
- **Vai trò Giai đoạn 2**: Phụ trách **Cụm Cải tiến Kiểm soát Độ dài (`LC-PPO-ptx` với Soft Band Length Penalty)** và **Ứng dụng Demo Trực tuyến (Modal + Gradio / FastAPI + React)** (WP1.2, WP3.1).
- **Nhánh Git đề xuất**: `feat/lc-ppo-ptx`, `feat/modal-gradio-demo`, `feat/demo-arena-analytics`.

---

## 1. Bảng Đặc tả Hạng mục Công việc

| Mã | Hạng mục | Mô tả kỹ thuật chi tiết | File tạo / chỉnh sửa | Đầu vào (Inputs) | Đầu ra & Tiêu chí nghiệm thu (DoD) |
|---|---|---|---|---|---|
| **N1** | **Cài đặt Soft Band Length Penalty trong PPO-ptx** | Bổ sung 2 hàm thuần Python `compute_soft_band_length_penalty` và `apply_length_controlled_reward` cùng các cờ CLI (`--length-control`, `--lc-min-len`, `--lc-max-len`, `--lc-short-coef`, `--lc-long-coef`, `--lc-max-penalty`) vào `src/train_ppo_ptx.py`. Giữ mặc định `--length-control=False` để bảo toàn 100% hành vi baseline | `src/train_ppo_ptx.py`, `tests/test_length_control.py` | Công thức chuẩn tại [extended-protocol.md](../../experiments/extended-protocol.md) (`[30, 90]` token, $\lambda_{\text{short}}=0.015$, $\lambda_{\text{long}}=0.010$, trần phạt `0.75`) | Unit test kiểm chứng biên (`0`, `10`, `30`, `60`, `90`, `120`, `512` token) và tương thích ngược `enabled=False` pass 100%; `tests/test_pipeline_baseline.py` vẫn pass 24/24 |
| **N2** | **Huấn luyện `LC-PPO-ptx` trên Kaggle T4** | Tạo notebook `notebooks/extended/03b_train_lc_ppo_ptx.ipynb` gọi `src/train_ppo_ptx.py` với `--ptx-coef 0.05 --length-control`, chạy 250 steps trên Kaggle T4 (~85 phút); theo dõi `len`, `kl`, `reward`, `ptx_loss` để đảm bảo không sụp độ dài | `notebooks/extended/03b_train_lc_ppo_ptx.ipynb`, cập nhật `configs/artifacts_manifest.json`, `docs/experiments/artifacts-registry.md` | SFT & RM checkpoints baseline, `quctrnhu/dataset-instructgpt` | Checkpoint `lc_ppo_ptx_final` + `lc_ppo_ptx_training_log.jsonl` đăng **Public** trên Kaggle; xác nhận `finished: true` và độ dài trung bình nằm ổn định quanh `[45, 85]` token |
| **N3** | **Backend Suy luận Serverless trên Modal (`demo/modal_server.py`)** | Triển khai endpoint `POST /generate` chạy trên Modal T4 GPU (miễn phí trong hạn mức credit): nạp 1 backbone `EleutherAI/pythia-1.4b` FP16 và chuyển đổi động các PEFT LoRA adapter (`Base`, `SFT`, `PPO Pure`, `PPO-ptx`, `LC-PPO-ptx`, `PPO-ptx (RM_v2)` & các mốc $\gamma$-Sweep) + tính điểm RM & số token trả về JSON | `demo/modal_server.py` | Các LoRA adapters Public trên Kaggle/HF | Endpoint phản hồi JSON đủ mô hình + `rm_scores` + `token_lengths`; có phương án Offline Fallback khi không có GPU |
| **N4** | **Giao diện Web So sánh Trực quan (`demo/backend`, `demo/frontend`, `demo/app.py`)** | Xây dựng lớp tương thích Gradio (`demo/app.py`) và phối hợp phát triển **FastAPI REST API + React/Vite SPA** cho phép nhập prompt/chọn preset để so sánh song song phản hồi, số token, tỷ lệ lặp và điểm RM; tích hợp **Offline Fallback Mode** từ `results/benchmark_full_300.csv` | `demo/app.py`, `demo/backend/*`, `demo/frontend/*`, `tests/test_demo_*.py` | `MODAL_ENDPOINT_URL` (tùy chọn), `results/benchmark_full_300.csv`, `results/metrics_summary.json` | Chạy mượt cả Live và Offline; `test_demo_fallback.py`, `test_demo_backend_*.py` và `demo/frontend` Vitest pass 100% |
| **N5** | **Chấm mù Human Eval & Đóng góp Nội dung Báo cáo** | Tham gia chấm độc lập **120 mẫu** Blind Human Evaluation (`30` mẫu/cặp × `4` cặp); đóng góp nội dung về Soft Band Penalty (`LC-PPO-ptx`), **Qualitative Case Studies** và Slide phần Demo/`LC-PPO-ptx` | Phối hợp trên tài liệu IMRaD & Slide | Kết quả `lc_ppo_ptx` từ đánh giá hợp nhất | Văn bản rõ ràng, phân tích trung thực cả trường hợp thành công lẫn giới hạn của Soft Band Penalty |

---

## 2. Giao diện Phối hợp (Handoff Contracts)

- **Bàn giao sớm cho Quốc**: Slug Kaggle Dataset Public của `lc_ppo_ptx_final` ngay sau khi hoàn tất **N2** để Quốc chạy lượt đánh giá hợp nhất (TruthfulQA, WikiText PPL, Gemini Judge, Blind Human Eval).
- **Nhận từ Quốc**: File `results/benchmark_full_300.csv` (có đủ cột phản hồi của 5 mô hình) để gắn vào **Offline Fallback Mode** của `demo/app.py`.
- **Bàn giao cho Tấn**: Link Modal endpoint, hướng dẫn chạy `demo/app.py`, video quay dự phòng (1 phút) cho kịch bản trình diễn 5 phút, và bản nháp nội dung **N5**.
