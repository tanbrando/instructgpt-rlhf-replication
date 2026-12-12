# Hướng dẫn Thiết lập Môi trường Local, Kiểm thử & Chạy Demo

Hướng dẫn dành cho phát triển mã nguồn, chạy bộ kiểm thử tự động (**không cần GPU**), chạy bộ chấm **Gemini LLM-as-a-Judge**, tổng hợp **Blind Human Evaluation**, và khởi chạy **Demo Gradio / Modal** trên máy cá nhân.

---

## 1. Cài đặt Môi trường Python (Local CPU)

Khuyến nghị sử dụng Python `3.10`–`3.13` trong môi trường ảo độc lập:

```bash
# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Hoặc trên Linux / macOS
# python3 -m venv .venv && source .venv/bin/activate

# Cài đặt thư viện phụ thuộc cục bộ
pip install -r requirements.txt

# Cài thêm PyTorch CPU wheel để chạy đầy đủ 4 bài test toán PPO (TestPPOMath -> đủ 24/24 tests)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 2. Cấu hình Biến môi trường (`.env`)

Sao chép file mẫu và điền khóa cá nhân (file `.env` đã bị chặn bởi `.gitignore`, tuyệt đối không commit):

```bash
# Windows PowerShell
Copy-Item .env.example .env

# Linux / macOS
# cp .env.example .env
```

Các biến chính trong `.env`:
- `GEMINI_API_KEY`: Bắt buộc khi chạy `src/llm_judge.py` (`gemini-3.5-flash-lite`).
- `MODAL_ENDPOINT_URL`: URL endpoint serverless của Modal cho chế độ **Live Mode** trên Demo Gradio. Nếu để trống, ứng dụng tự động kích hoạt **Offline Fallback Mode** đọc từ `results/benchmark_full_300.csv`.
- `HF_TOKEN` / `KAGGLE_USERNAME` / `KAGGLE_KEY`: Tùy chọn khi tải tự động dữ liệu hoặc checkpoint về máy.

---

## 3. Chạy Bộ Kiểm thử Tự động (Unit Tests)

Toàn bộ logic cốt lõi (định dạng prompt, cắt token giữ `### Response:\n`, `encode_for_rm`, tách zero-leakage PTX, toán GAE/PPO/Adaptive KL, Soft Band Length Penalty, parsing Gemini Judge, Fleiss' $\kappa$, Offline Fallback Demo) đều kiểm thử được hoàn toàn trên CPU:

```bash
# Chạy toàn bộ bộ kiểm thử trong tests/
python -m unittest discover -s tests -v

# Hoặc chạy riêng bộ kiểm thử baseline
python -m unittest tests/test_pipeline_baseline.py -v
```

Yêu cầu bắt buộc: Mọi Pull Request phải đạt **100% test pass** trước khi merge vào `main`.

---

## 4. Triển khai & Chạy Ứng dụng Demo (Sau khi hoàn tất WP3.1)

### 4.1. Triển khai Backend Suy luận trên Modal (T4 GPU miễn phí trong hạn mức credit)
```bash
modal token new
modal deploy demo/modal_server.py
```
Sao chép URL trả về gán vào `MODAL_ENDPOINT_URL` trong file `.env`.

### 4.2. Khởi chạy Giao diện Web Gradio Cục bộ
```bash
python demo/app.py
```
- Nếu `MODAL_ENDPOINT_URL` hoạt động: Gradio chạy **Live Mode**, sinh phản hồi thời gian thực cho prompt bất kỳ trên 5 mô hình (`Base`, `SFT`, `PPO Pure`, `PPO-ptx`, `LC-PPO-ptx`).
- Nếu không có mạng hoặc Modal timeout: Gradio tự chuyển sang **Offline Fallback Mode** hiển thị ngay kết quả từ `results/benchmark_full_300.csv` mà không báo lỗi giao diện.
