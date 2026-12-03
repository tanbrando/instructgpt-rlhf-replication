# Bảng Đặc tả Công việc — Nguyễn Minh Tấn

- **Vai trò Giai đoạn 1 (Đã hoàn thành)**: Triển khai **Stage 3: PPO thuần ($\gamma=0$)**, **PPO-ptx ($\gamma=0.05$)**, xây dựng **Stage 4: Pipeline Đánh giá 5-Pass & Alignment Tax** (phục hồi `98.42%` Alignment Tax trên WikiText PPL), và bộ kiểm thử tự động 24 test cases.
- **Vai trò Giai đoạn 2**: Phụ trách **Quản trị Repository, Hệ thống Tài liệu Kỹ thuật, Chủ biên Báo cáo Khoa học (IMRaD), Thiết kế Slide Trình bày & Kiểm thử Đóng gói** (WP0, WP3.2, WP4).
- **Nhánh Git đề xuất**: `main` (review & merge PR từ các thành viên), `docs/imrad-and-slides`.

---

## 1. Bảng Đặc tả Hạng mục Công việc

| Mã | Hạng mục | Mô tả kỹ thuật chi tiết | File tạo / chỉnh sửa | Đầu vào (Inputs) | Đầu ra & Tiêu chí nghiệm thu (DoD) |
|---|---|---|---|---|---|
| **T1** | **Khởi tạo & Quản trị Repository Chuẩn Nghiên cứu** | Thiết lập cấu trúc thư mục (`src/`, `notebooks/baseline/`, `tests/`, `docs/`, `configs/`, `results/`, `demo/`), `.gitignore` chặn file nặng & thư mục scratch, `README.md` tinh gọn điều hướng sang `docs/`, kiểm soát PR & chất lượng commit history của 3 thành viên | Toàn bộ khung repo `instructgpt-rlhf-replication`, `docs/guides/*`, `README.md` | Toàn bộ mã nguồn & notebook Giai đoạn 1 | Repo sạch, 24/24 baseline unit test pass, không chứa file > 100 MB hay file bí mật `.env` |
| **T2** | **Chủ biên Báo cáo Khoa học theo Cấu trúc IMRaD** | Dựng tài liệu trên đúng Microsoft Word Template chuẩn; viết trước **Abstract, Introduction, Methods** (chọn lọc đúng **5–10 công thức cốt lõi**: SFT, Listwise RM, Reward Centering, PPO-ptx, Soft Band Penalty, Alignment Tax Recovery) và **Experimental Setup**; sau đó tổng hợp phần **Results** (từ Quốc, Nhật) và viết **Discussion** đối chiếu trực diện với *Ouyang et al. (2022)* | Tài liệu báo cáo IMRaD (`.docx` + `.pdf`) | Số liệu & biểu đồ 300 DPI tại `results/`, bản nháp phần Results từ Quốc & Nhật | Độ dài thân bài chính đúng **12–15 trang**, không viết theo kiểu tóm tắt lý thuyết bài báo gốc; **Appendix ≤ 20 trang** chứa chi tiết siêu tham số, đồ thị phụ, prompt LLM Judge và Case Studies |
| **T3** | **Thiết kế Slide Trình bày (10 phút)** | Thiết kế bộ Slide cô đọng (~12–14 slide), bám sát mạch **IMRaD**: Đặt vấn đề & 3 Research Questions → Kiến trúc tái lập & Cải tiến Soft Band → Kết quả Alignment Tax $\gamma$-Sweep, TruthfulQA & Nghịch lý Length Bias → Kết quả `LC-PPO-ptx` → Đối chiếu bài gốc & Kết luận | Bộ Slide trình bày (`.pptx` + `.pdf`) | Báo cáo IMRaD hoàn chỉnh, biểu đồ 300 DPI tại `results/figures/` | Phân bổ thời lượng đều cho 3 thành viên (~3.3 phút/người) + chuyển mượt sang phần Demo 5 phút |
| **T4** | **Chấm mù Human Eval & Tổng rà soát Chất lượng (QA)** | Tham gia chấm độc lập 50 mẫu Blind Human Evaluation; review toàn bộ Pull Requests của Quốc và Nhật; chạy kiểm thử toàn bộ `tests/`; kiểm tra toàn bộ link Kaggle Dataset ở chế độ **Public** và tính nhất quán số liệu giữa `results/`, Báo cáo và Slide | PR reviews, `docs/experiments/artifacts-registry.md`, `README.md` | Toàn bộ PR & kết quả từ Quốc, Nhật | `python -m unittest discover -s tests -v` pass 100%; 100% số liệu khớp giữa JSON, bài báo và slide; hoàn tất checklist bàn giao |

---

## 2. Giao diện Phối hợp (Handoff Contracts)

- **Bàn giao cho Quốc & Nhật**: Khung repository hoàn chỉnh (`WP0`), hướng dẫn Git/Kaggle (`docs/guides/`), và giao thức toán học chuẩn (`docs/experiments/extended-protocol.md`) để cả hai triển khai song song ngay.
- **Nhận từ Quốc & Nhật**: Các Pull Request có kèm unit test pass, dữ liệu/biểu đồ chuẩn trong `results/`, link Kaggle Dataset Public, và bản nháp phân tích kết quả để hợp nhất vào bài báo IMRaD & Slide.
- **Phối hợp chung (WP4)**: Chạy tổng duyệt thuyết trình (10 phút Slide + 5 phút Demo & Q&A) với kịch bản chuyển đổi giữa chế độ Live Modal và Offline Fallback.
