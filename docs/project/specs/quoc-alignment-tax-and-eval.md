# Bảng Đặc tả Công việc — Trần Hữu Quốc

- **Vai trò Giai đoạn 1 (Đã hoàn thành)**: Chuẩn bị & tiền xử lý dữ liệu mở (`quctrnhu/dataset-instructgpt`), triển khai & huấn luyện **Stage 1: Supervised Fine-Tuning (SFT)** (`Pythia-1.4B` + LoRA, ROUGE-L `+268.01%`).
- **Vai trò Giai đoạn 2**: Phụ trách **Cụm Thực nghiệm Alignment Tax ($\gamma$-Sweep) & Hệ thống Đánh giá Đa trục / Độc lập** (WP1.1, WP2.1, điều phối công cụ WP2.2).
- **Nhánh Git đề xuất**: `feat/gamma-sweep-and-eval` (tách nhánh nhỏ hơn theo từng PR nếu cần: `feat/truthfulqa-eval`, `feat/gemini-llm-judge`).

---

## 1. Bảng Đặc tả Hạng mục Công việc

| Mã | Hạng mục | Mô tả kỹ thuật chi tiết | File tạo / chỉnh sửa | Đầu vào (Inputs) | Đầu ra & Tiêu chí nghiệm thu (DoD) |
|---|---|---|---|---|---|
| **Q1** | **Quét hệ số PTX ($\gamma$-Sweep)** | Chạy lại pipeline PPO-ptx hiện có với 3 mốc $\gamma \in \{0.01, 0.2, 0.5\}$ trên Kaggle T4 (250 steps, cùng seed=42, cùng `reward_bias` và SFT/RM checkpoints như baseline $\gamma=0, 0.05$). **Truyền `--work-dir` riêng cho mỗi mốc** (hoặc bổ sung naming theo $\gamma$) để tránh ghi đè `ppo_ptx_final/` | `notebooks/extended/03c_gamma_sweep.ipynb`, cập nhật `configs/artifacts_manifest.json`, `docs/experiments/artifacts-registry.md` | `src/train_ppo_ptx.py`, Kaggle Datasets baseline (`sft`, `rm`, `dataset-instructgpt`) | 3 checkpoints (`ppo_ptx_g001`, `ppo_ptx_g020`, `ppo_ptx_g050`) đăng **Public** trên Kaggle + 3 file `*_training_log.jsonl` xác nhận `finished: true` |
| **Q2** | **Mở rộng Pipeline Đánh giá Hợp nhất & Biểu đồ Pareto $\gamma$** | Mở rộng `src/eval_and_visualize.py` hỗ trợ nạp thêm các checkpoint $\gamma$-Sweep và checkpoint `lc_ppo_ptx` (từ Nhật) mà không làm vỡ tương thích ngược; bổ sung hàm `plot_gamma_pareto_curve` (tái lập Figure 33 InstructGPT) | `src/eval_and_visualize.py`, `notebooks/extended/04b_eval_unified.ipynb`, `tests/test_pipeline_baseline.py` | Toàn bộ checkpoints baseline + Q1 + `lc_ppo_ptx` (từ Nhật) | `results/metrics_summary.json`, `results/gamma_sweep_summary.json`, `results/benchmark_full_300.csv`, biểu đồ 300 DPI tại `results/figures/`; toàn bộ unit test pass |
| **Q3** | **Đánh giá Benchmark TruthfulQA (MC1/MC2)** | Xây dựng module tính xác suất có điều kiện (**teacher-forced log-likelihood**) cho tập `truthful_qa` (`multiple_choice`, `max_samples=200`) trên tất cả các mô hình (Base, SFT, PPO Pure, PPO-ptx, LC-PPO-ptx) | `src/truthfulqa_eval.py`, `tests/test_truthfulqa_and_human_eval.py` | Checkpoints các mô hình, HuggingFace dataset `truthful_qa` | `results/truthfulqa_summary.json` chứa điểm MC1/MC2 của từng mô hình; unit test `score_mc1_mc2_from_logprobs` pass |
| **Q4** | **Hệ thống LLM-as-a-Judge (`gemini-3.5-flash-lite`)** | Xây dựng script chấm cặp tự động sử dụng Gemini API (`gemini-3.5-flash-lite`, `temperature=0.0`, JSON output) với cơ chế **hoán vị vị trí A/B (position-swapping)**: chỉ tính Win khi cả 2 chiều `(A, B)` và `(B, A)` đồng thuận, ngược lại tính Tie; hỗ trợ resume qua JSONL và backoff khi gặp lỗi 429 | `src/llm_judge.py`, `tests/test_llm_judge.py` | `results/benchmark_full_300.csv`, biến môi trường `GEMINI_API_KEY` | `results/llm_judge_results.jsonl` + bảng tổng hợp Win/Tie/Lose cho **7 cặp đối đầu** (`150` mẫu/cặp); unit test pass |
| **Q5** | **Công cụ & Tổng hợp Blind Human Evaluation** | Xuất bảng CSV chấm mù (`30` mẫu/cặp × `4` cặp = `120` mẫu/người, ẩn toàn bộ tên mô hình, tráo A/B 50/50, tách riêng file khóa `human_eval_key.json`) + form chấm (`results/human_eval_app.html`, `apps_script/human_eval/Code.gs`); sau khi 3 thành viên chấm xong, chạy script tính Win-rate và hệ số đồng thuận **Fleiss' $\kappa$** | `src/human_eval_tools.py`, `results/human_eval_app.html`, `apps_script/human_eval/Code.gs`, `tests/test_truthfulqa_and_human_eval.py` | `results/benchmark_full_300.csv` + 3 file chấm độc lập của Quốc, Nhật, Tấn | `results/human_eval_summary.json` (Fleiss' $\kappa = 0.5924$); unit test kiểm chứng **0 rò rỉ tên mô hình** trong CSV chấm mù và xử lý đúng trường hợp đồng thuận tuyệt đối ($\kappa = 1.0$) |
| **Q6** | **Đóng góp Nội dung Báo cáo (IMRaD)** | Viết bản nháp phần **Results** và tiểu mục **Discussion** cho: (i) đường cong đánh đổi Alignment Tax theo $\gamma$, (ii) kết quả TruthfulQA, (iii) đối chiếu RM-as-Judge vs Gemini Judge vs Blind Human Eval giải thích nghịch lý Length Bias | Phối hợp trên tài liệu IMRaD do Tấn điều phối | Toàn bộ file số liệu trong `results/` | Văn bản học thuật đầy đủ trích dẫn bảng/biểu đồ, khớp 100% với số liệu trong `results/` |

---

## 2. Giao diện Phối hợp (Handoff Contracts)

- **Nhận từ Nhật**: Đường dẫn Kaggle Dataset Public của checkpoint `lc_ppo_ptx_final` (đã cập nhật vào `configs/artifacts_manifest.json`) để đưa vào lượt chạy đánh giá hợp nhất **Q2**.
- **Bàn giao cho Nhật**: File `results/benchmark_full_300.csv` và `results/metrics_summary.json` chứa đủ cột trả lời của các mô hình để tích hợp làm chế độ **Offline Fallback** trong Gradio Demo.
- **Bàn giao cho Tấn**: Toàn bộ file JSON kết quả & biểu đồ 300 DPI trong `results/` cùng bản nháp phân tích **Q6** để hợp nhất vào bài báo IMRaD và Slide.
