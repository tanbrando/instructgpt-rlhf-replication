# Bảng Đặc tả Công việc — Nguyễn Minh Tấn

- **Vai trò Giai đoạn 1 (Đã hoàn thành)**: Triển khai **Stage 3: PPO thuần ($\gamma=0$)**, **PPO-ptx ($\gamma=0.05$)**, xây dựng **Stage 4: Pipeline Đánh giá 5-Pass & Alignment Tax** (phục hồi `98.42%` Alignment Tax trên WikiText PPL), và bộ kiểm thử tự động 24 test cases.
- **Vai trò Giai đoạn 2**: Phụ trách **Quản trị Repository, Khử thiên lệch Reward Model (`RM_v2` & `Cross-RM2`), Phân rã 8 Tác vụ, Phối hợp Xây dựng Demo FastAPI + React/Vite (`feat/demo-arena-analytics`), Chủ biên Báo cáo Khoa học (IMRaD — Springer LNCS), Thiết kế Slide & Kiểm thử Đóng gói** (WP0, WP1.3, phối hợp WP2.1/WP3.1, WP3.2, WP4).
- **Nhánh Git đã triển khai**: `main`, `develop`, `feat/debiased-rm-v2`, `feat/demo-arena-analytics`.

---

## 1. Bảng Đặc tả Hạng mục Công việc

| Mã | Hạng mục | Mô tả kỹ thuật chi tiết | File tạo / chỉnh sửa | Đầu vào (Inputs) | Đầu ra & Tiêu chí nghiệm thu (DoD) |
|---|---|---|---|---|---|
| **T1** | **Khởi tạo & Quản trị Repository Chuẩn Nghiên cứu** | Thiết lập cấu trúc thư mục (`src/`, `notebooks/`, `tests/`, `docs/`, `configs/`, `results/`, `scripts/`, `demo/`), `.gitignore`, `README.md`, kiểm soát PR & chất lượng commit history của 3 thành viên | Toàn bộ khung repo `instructgpt-rlhf-replication`, `docs/guides/*`, `README.md` | Toàn bộ mã nguồn & notebook Giai đoạn 1 | Repo sạch, không chứa file > 100 MB hay file bí mật `.env` |
| **T1b** | **Khử thiên lệch `RM_v2`, `PPO-ptx (RM_v2)`, `Cross-RM2` & 8-Task Breakdown** | Thiết kế cơ chế tạo mẫu âm lặp 4-gram tổng hợp (`src/rm_debiasing.py`), huấn luyện `RM_v2` & `PPO-ptx (RM_v2)` trên Kaggle T4, xây dựng đánh giá đối chứng chéo `RM1 × RM_v2` và script thống kê 8 tác vụ Dolly-15k | `src/rm_debiasing.py`, `src/cross_rm2_eval.py`, `scripts/analyze_category_breakdown.py`, `notebooks/extended/{02b,03d,04d}_*.ipynb`, `tests/test_rm_debiasing.py`, `tests/test_cross_rm2_eval.py`, `tests/test_category_breakdown.py` | OASST1, SFT/RM baseline, `results/benchmark_full_300.csv` | `results/benchmark_cross_rm2_300.csv`, `results/cross_rm2_summary.json`, `results/category_breakdown.{json,md}`; `RM_v2` hạ `Base` từ `#1` xuống `#10` |
| **T1c** | **Phối hợp Kiến trúc Demo FastAPI + React/Vite (`feat/demo-arena-analytics`)** | Xây dựng Backend REST API (`demo/backend/`) & Frontend React/Vite (`demo/frontend/`) với giao diện Sky-Editorial / Midnight Starlight dark mode, biểu đồ tương tác KDE Violin / Pareto / Pairwise filter, tích hợp 9 mô hình (gồm `PPO-ptx (RM_v2)`) | `demo/backend/*`, `demo/frontend/*`, `tests/test_demo_backend_*.py` | `demo/modal_server.py`, `results/benchmark_full_300.csv`, `results/metrics_summary.json` | Backend tests + `demo/frontend` Vitest (`20/20`) & `vite build` pass 100% |
| **T2** | **Chủ biên Báo cáo Khoa học theo Cấu trúc IMRaD (Springer LNCS)** | Dựng báo cáo chuẩn **Springer LNCS**; viết **Abstract, Introduction, Methods, Results, Discussion & Appendix**, tích hợp đầy đủ kết quả $\gamma$-Sweep, `LC-PPO-ptx`, `RM_v2`/`Cross-RM2`, TruthfulQA, `gemini-3.5-flash-lite` Judge & Blind Human Eval; viết script sinh biểu đồ SVG vector chuẩn in ấn | `IMRaD_Report/*.md`, `scripts/plot_*_report.py`, `results/figures/*_report.svg`, `16/HTTM_RLHF_InstructGPT_BaoCao.{docx,pdf}` | Số liệu & biểu đồ tại `results/` | Thân bài chính **15 trang** + **6 trang Appendix** (tổng 21 trang chuẩn LNCS), đối chiếu 100% khớp số liệu |
| **T3** | **Thiết kế Slide Trình bày** | Lên outline & hoàn thiện bộ Slide trình bày bám sát mạch **IMRaD** và đối chiếu bài báo gốc *Ouyang et al. (2022)* | `IMRaD_Report/SLIDE_OUTLINE.md`, `16/HTTM_RLHF_InstructGPT_Slide.pdf` | Báo cáo IMRaD hoàn chỉnh, dữ liệu tại `results/` | Hoàn thiện bộ Slide PDF nộp bài & phân bổ thuyết trình đều cho 3 thành viên |
| **T4** | **Chấm mù Human Eval & Tổng rà soát Chất lượng (QA)** | Tham gia chấm độc lập **120 mẫu** Blind Human Evaluation (`30` mẫu/cặp × `4` cặp); review toàn bộ PRs; kiểm tra tính nhất quán số liệu giữa `results/`, `docs/`, Báo cáo và Slide; đồng bộ `develop` → `main` | PR reviews, `docs/experiments/artifacts-registry.md`, `docs/experiments/extended-results.md`, `README.md` | Toàn bộ PR & kết quả từ Quốc, Nhật | Pass unit tests (`tests/` & `demo/frontend`), số liệu khớp 100%, đóng gói thư mục nộp bài `16/` |

---

## 2. Giao diện Phối hợp (Handoff Contracts)

- **Bàn giao cho Quốc & Nhật**: Khung repository hoàn chỉnh (`WP0`), hướng dẫn Git/Kaggle (`docs/guides/`), và giao thức toán học chuẩn (`docs/experiments/extended-protocol.md`) để cả hai triển khai song song ngay.
- **Nhận từ Quốc & Nhật**: Các Pull Request có kèm unit test pass, dữ liệu/biểu đồ chuẩn trong `results/`, link Kaggle Dataset Public, và bản nháp phân tích kết quả để hợp nhất vào bài báo IMRaD & Slide.
- **Phối hợp chung (WP4)**: Chạy tổng duyệt thuyết trình (10 phút Slide + 5 phút Demo & Q&A) với kịch bản chuyển đổi giữa chế độ Live Modal và Offline Fallback.
