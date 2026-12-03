# Phân chia Công việc Chung (Work Packages)

Tài liệu tổng hợp đóng góp đã hoàn thành ở **Giai đoạn 1 (Baseline RLHF Pipeline)** và phân chia khối lượng công việc theo **Gói công việc (Work Packages — WP)** ở **Giai đoạn 2 (Mở rộng Thực nghiệm, Cải tiến & Báo cáo Khoa học)**. Các gói công việc được tổ chức theo **mối phụ thuộc kỹ thuật (Prerequisites → Deliverables)** thay vì lịch cố định theo ngày để nhóm chủ động phối hợp song song.

---

## 1. Bảng Tổng hợp Công việc Đã Hoàn thành — Giai đoạn 1 (Baseline RLHF Pipeline)

| Thành viên | Hạng mục đã hoàn thành | Artifacts & Kết quả chính |
|---|---|---|
| **Trần Hữu Quốc** | Chuẩn bị & chuẩn hóa dữ liệu mở (`prepared_instructgpt`: Dolly-15k SFT, OASST1 RM, WikiText PTX zero-leakage, tập Test); triển khai và huấn luyện **Stage 1: Supervised Fine-Tuning (SFT)** (`Pythia-1.4B` + LoRA) | Dataset Kaggle `quctrnhu/dataset-instructgpt`, Notebook `01_train_sft_executed.ipynb`, Checkpoint `best_lora_adapter` (Step 1000, ROUGE-L tăng từ `0.0816` → `0.3003`, `+268.01%`) |
| **Trần Văn Nhật** | Triển khai và huấn luyện **Stage 2: Reward Model (RM)** với Listwise/Pairwise Ranking Loss trên OASST1, khởi tạo trực tiếp từ SFT adapter | Notebook `02_train_rm_executed.ipynb`, Checkpoint `oasst1_pythia_rm` (`prompt_accuracy = 67.41%`, `pair_accuracy = 66.93%` trên 415 prompt test) |
| **Nguyễn Minh Tấn** | Triển khai **Stage 3: PPO thuần ($\gamma=0$)**, **PPO-ptx ($\gamma=0.05$)** (GAE, Adaptive KL, PTX mix), xây dựng **Stage 4: Pipeline Đánh giá 5-Pass**, đo **Alignment Tax** và bộ kiểm thử tự động trên CPU | Scripts `src/train_ppo_ptx.py`, `src/eval_and_visualize.py`, bộ test `tests/test_pipeline_baseline.py` (24/24 pass), Checkpoints `ppo_pure_final` & `ppo_ptx_final` (phục hồi **98.42%** Alignment Tax trên WikiText PPL) |

---

## 2. Bảng Phân chia Khối lượng Công việc — Giai đoạn 2 (Work Packages)

| Mã WP | Gói công việc (Work Package) | Người phụ trách chính | Phối hợp | Điều kiện đầu vào (Prerequisites) | Sản phẩm bàn giao (Deliverables) |
|---|---|---|---|---|---|
| **WP0** | **Chuẩn hóa Repository & Hệ thống Tài liệu** | **Nguyễn Minh Tấn** | Quốc, Nhật (clone & xác nhận quyền) | Artifacts Giai đoạn 1 | Cấu trúc repo `src/`, `notebooks/baseline/`, `tests/`, `docs/`, `configs/artifacts_manifest.json`, `.gitignore`, `README.md` tinh gọn |
| **WP1.1** | **Thực nghiệm Alignment Tax ($\gamma$-Sweep)** | **Trần Hữu Quốc** | Tấn (review config) | WP0, `src/train_ppo_ptx.py` | 3 checkpoint Kaggle Public ($\gamma \in \{0.01, 0.2, 0.5\}$), log huấn luyện JSONL, cập nhật `artifacts_manifest.json` |
| **WP1.2** | **Cải tiến Kiểm soát Độ dài (`LC-PPO-ptx`)** | **Trần Văn Nhật** | Tấn (review PR & unit test) | WP0, `src/train_ppo_ptx.py` | Module **Soft Band Penalty** `[30, 90]` + unit tests (`tests/test_length_control.py`), notebook `03b_train_lc_ppo_ptx.ipynb`, checkpoint Kaggle Public `lc_ppo_ptx_final` |
| **WP2.1** | **Hệ thống Đánh giá Đa trục & Độc lập** | **Trần Hữu Quốc** | Nhật (cung cấp checkpoint `LC-PPO-ptx`) | WP1.1, WP1.2 | `src/truthfulqa_eval.py` (MC1/MC2), `src/llm_judge.py` (`gemini-2.5-flash` hoán vị A/B), cập nhật `src/eval_and_visualize.py` (biểu đồ Pareto $\gamma$), dữ liệu hợp nhất tại `results/` |
| **WP2.2** | **Đánh giá Mù bởi Con người (Blind Human Evaluation)** | **Cả 3 thành viên** *(Quốc điều phối script)* | Quốc, Nhật, Tấn (chấm độc lập) | `results/benchmark_full_300.csv` từ WP2.1 | `src/human_eval_tools.py`, bảng chấm mù 50 mẫu/cặp đã ẩn tên model, kết quả Win-rate & độ đồng thuận **Fleiss' $\kappa$** tại `results/human_eval_summary.json` |
| **WP3.1** | **Ứng dụng Demo Trực tuyến (Modal + Gradio)** | **Trần Văn Nhật** | Tấn (kiểm thử fallback & kịch bản demo) | WP1.2, `results/benchmark_full_300.csv` | `demo/modal_server.py` (serverless T4 + dynamic LoRA switching), `demo/app.py` (Live Mode + Offline Fallback Mode), unit test `tests/test_demo_fallback.py` |
| **WP3.2** | **Báo cáo Khoa học (IMRaD) & Slide Trình bày** | **Nguyễn Minh Tấn** *(Lead)* | Quốc (viết mục Results cho $\gamma$-Sweep, TruthfulQA, Judge), Nhật (viết mục Methods/Results cho `LC-PPO-ptx` & Case Studies) | WP2.1, WP2.2 | Bài báo định dạng **IMRaD** (12–15 trang chính, 5–10 công thức cốt lõi + Appendix ≤ 20 trang), bộ Slide trình bày (10 phút) |
| **WP4** | **Kiểm thử Toàn diện, Rà soát & Đóng gói** | **Nguyễn Minh Tấn** | Quốc, Nhật | Toàn bộ WP0–WP3.2 | Toàn bộ `unittest` pass 100%, toàn bộ Kaggle Datasets ở trạng thái **Public**, kiểm tra liên kết `README.md`/`docs/`, tổng duyệt thuyết trình & Demo (15 phút) |

---

## 3. Bảng Đặc tả Chi tiết Theo Từng Thành viên

Mỗi thành viên xem chi tiết hạng mục, giao diện code (file đầu vào/đầu ra), và tiêu chí nghiệm thu (*Definition of Done*) tại tài liệu đặc tả riêng:

1. **Trần Hữu Quốc** — [Đặc tả Cụm Thực nghiệm Alignment Tax & Đánh giá Độc lập](./specs/quoc-alignment-tax-and-eval.md)
2. **Trần Văn Nhật** — [Đặc tả Cụm Kiểm soát Độ dài (`LC-PPO-ptx`) & Demo Trực tuyến](./specs/nhat-length-control-and-demo.md)
3. **Nguyễn Minh Tấn** — [Đặc tả Cụm Quản trị Repo, Báo cáo IMRaD & Slide Trình bày](./specs/tan-paper-slides-and-repo.md)
