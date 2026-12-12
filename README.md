# InstructGPT RLHF Replication & Alignment Tax Study

- **Học phần**: Các hệ thống thông minh — **Lớp HP**: `22Nh10`
- **Tên đề tài (Bài báo)**: *Tái lập và Phân tích Alignment Tax trong Huấn luyện Mô hình Ngôn ngữ Tuân theo Chỉ dẫn (RLHF-InstructGPT) trên Mô hình Mã nguồn mở Cỡ nhỏ*

### Thành viên Nhóm Thực hiện

| Họ và tên | MSSV | GitHub ID | Vai trò chính |
|---|---|---|---|
| **Trần Hữu Quốc** | `102220164` | [@THQuoc99](https://github.com/THQuoc99) | Data Preparation, SFT, Alignment Tax ($\gamma$-Sweep) & Multi-Axis Evaluation |
| **Nguyễn Minh Tấn** | `102220208` | [@tanbrando](https://github.com/tanbrando) | PPO/PPO-ptx Pipeline, `RM_v2` Debiasing & `Cross-RM2`, Demo FE/BE, Repo & IMRaD Lead |
| **Trần Văn Nhật** | `102220202` | [@vipcb04](https://github.com/vipcb04) | Reward Modeling (`RM1`), `LC-PPO-ptx` & Modal/Demo Engineering |

---

Nghiên cứu tái lập và mở rộng quy trình **Reinforcement Learning from Human Feedback (RLHF)** theo công trình **InstructGPT** (*Ouyang et al., 2022*) trên nền tảng mô hình mã nguồn mở `EleutherAI/pythia-1.4b` kết hợp **Low-Rank Adaptation (LoRA)** trong điều kiện tài nguyên tính toán giới hạn (Kaggle Tesla T4).

Dự án bao phủ trọn vẹn 4 giai đoạn **SFT → Reward Model → PPO / PPO-ptx → Multi-Axis Evaluation**, tập trung phân tích định lượng **Alignment Tax ($\gamma$-Sweep)**, lý giải **nghịch lý Length & Repetition Bias của Reward Model khi lệch miền dữ liệu**, và so sánh 2 hướng cải tiến độc lập: **Soft Band Length Penalty (`LC-PPO-ptx`)** và **Anti-Repetition Debiased Reward Model (`RM_v2` → `PPO-ptx (RM_v2)` + `Cross-RM2 Evaluation`)**.

---

## Cấu trúc Repository

```text
instructgpt-rlhf-replication/
├── apps_script/            # Google Apps Script hỗ trợ thu thập Blind Human Evaluation
├── configs/                # Manifest đường dẫn Kaggle Datasets & Checkpoints
├── demo/                   # Backend FastAPI + Frontend React/Vite + Modal (T4) & Gradio fallback
├── docs/                   # Hệ thống tài liệu dự án, thực nghiệm và hướng dẫn triển khai
│   ├── project/            # Tổng quan, phân công Work Packages & đặc tả từng thành viên
│   ├── experiments/        # Danh mục tài nguyên Kaggle, kết quả baseline & giao thức mở rộng
│   └── guides/             # Hướng dẫn Git Workflow, Kaggle Deployment & Local Testing
├── notebooks/
│   ├── baseline/           # Toàn bộ notebook Giai đoạn 1 (SFT, RM, PPO Pure, PPO-ptx, Eval)
│   └── extended/           # Notebook thực nghiệm mở rộng (gamma-Sweep, LC-PPO-ptx, RM_v2, Cross-RM2, TruthfulQA)
├── results/                # Số liệu JSON/CSV nhẹ, báo cáo tổng hợp và biểu đồ SVG/PNG
├── scripts/                # Script tổng hợp 8 tác vụ & sinh biểu đồ vector (SVG) chuẩn báo cáo
├── src/                    # Mã nguồn Python lõi (PPO-ptx, RM_v2, Eval, TruthfulQA, LLM-Judge, Human Eval)
└── tests/                  # Bộ kiểm thử đơn vị (Python unittest + demo/frontend Vitest)
```

> **Lưu ý về dữ liệu & trọng số**: Toàn bộ tập dữ liệu `.parquet` và LoRA checkpoints `.safetensors` được lưu công khai trên **Kaggle Datasets** (xem danh sách link tại [docs/experiments/artifacts-registry.md](docs/experiments/artifacts-registry.md)).

---

## Khởi chạy Nhanh (Quickstart)

### 1. Môi trường Python & Bộ kiểm thử (`tests/`)

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # để chạy đầy đủ cả các test toán PPO
python -m unittest discover -s tests -v

# Cấu hình biến môi trường (Gemini API / Modal Endpoint)
Copy-Item .env.example .env   # Windows PowerShell (Linux/macOS: cp .env.example .env)
```

### 2. Chạy Demo Tương tác (FastAPI + React/Vite)

```powershell
# Terminal 1 — Backend FastAPI (tự động Offline Fallback trên results/benchmark_full_300.csv nếu chưa cấu hình Modal)
python -m uvicorn demo.backend.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend React + Vite (http://127.0.0.1:5173)
cd demo/frontend
npm install
npm run dev
```

Chạy kiểm thử Frontend (`Vitest` + TypeScript build): `cd demo/frontend && npm test -- --run && npm run build`. Chi tiết kiến trúc và triển khai Modal T4 xem tại [demo/README.md](demo/README.md); hướng dẫn chạy trên Kaggle T4 xem tại [docs/guides/kaggle-deployment.md](docs/guides/kaggle-deployment.md).

---

## Tóm tắt Kết quả Chính (`N = 300` Dolly-15k)

| Mô hình | WikiText PPL (↓) | Mean RM1 (↑) | Mean Length (tokens) | 4-gram Rep. (%) |
|---|---:|---:|---:|---:|
| **Base (`pythia-1.4b`)** | `15.9668` | `-2.2915` | `96.43` | `58.86%` |
| **SFT (Dolly-15k LoRA)** | `16.0121` | `-2.7825` | `54.99` | `14.55%` |
| **PPO Pure ($\gamma=0.0$)** | `18.1006` | `-2.9964` | `28.80` | `11.84%` |
| **PPO-ptx ($\gamma=0.05$)** | `16.0006` | `-2.4071` | `81.70` | `34.17%` |
| **LC-PPO-ptx ($\gamma=0.05$)** | `16.2357` | `-2.7036` | `57.50` | `21.29%` |
| **PPO-ptx (`RM_v2`)** | `15.9457` | `-2.3282` | `84.10` | `31.92%` |

- **Alignment Tax Recovery**: `PPO-ptx (γ=0.05)` khôi phục **98.42%** độ suy giảm Perplexity so với `PPO Pure` (`+2.1338` → `+0.0338` ΔPPL).
- **Đánh giá Độc lập**: TruthfulQA (`200` mẫu, `MC1` `21.50%–23.50%`), Position-Swapped LLM-as-a-Judge (`gemini-3.5-flash-lite`, `150` mẫu/cặp), và Blind Human Evaluation (`3` người chấm × `120` mẫu, Fleiss' $\kappa = 0.5924$).
- Xem báo cáo chi tiết tại [results/category_breakdown_report.md](results/category_breakdown_report.md) và [results/cross_rm2_report.md](results/cross_rm2_report.md).

---

## Danh mục Tài liệu (Documentation Index)

| Nhóm tài liệu | File | Mô tả ngắn |
|---|---|---|
| **Tổng quan & Quản trị** | [docs/project/overview.md](docs/project/overview.md) | Mục tiêu nghiên cứu, 3 câu hỏi nghiên cứu (RQ1–RQ3) và sơ đồ kiến trúc pipeline |
| | [docs/project/work-allocation.md](docs/project/work-allocation.md) | Tổng hợp phần đã hoàn thành (Giai đoạn 1) và phân chia Work Packages (Giai đoạn 2) |
| | [docs/project/specs/quoc-alignment-tax-and-eval.md](docs/project/specs/quoc-alignment-tax-and-eval.md) | Đặc tả công việc của **Trần Hữu Quốc** ($\gamma$-Sweep, TruthfulQA, LLM-Judge, Human Eval) |
| | [docs/project/specs/nhat-length-control-and-demo.md](docs/project/specs/nhat-length-control-and-demo.md) | Đặc tả công việc của **Trần Văn Nhật** (`LC-PPO-ptx` Soft Band Penalty & Modal/Demo) |
| | [docs/project/specs/tan-paper-slides-and-repo.md](docs/project/specs/tan-paper-slides-and-repo.md) | Đặc tả công việc của **Nguyễn Minh Tấn** (`RM_v2`/`Cross-RM2`, Demo FE/BE, Repo, IMRaD & Slide) |
| **Thực nghiệm & Kết quả** | [docs/experiments/artifacts-registry.md](docs/experiments/artifacts-registry.md) | Toàn bộ liên kết Kaggle Datasets, Kaggle Notebooks, Checkpoints và Results |
| | [docs/experiments/baseline-results.md](docs/experiments/baseline-results.md) | Tổng hợp kết quả Giai đoạn 1 (SFT, RM, PPO Pure vs PPO-ptx, Alignment Tax & Length Bias) |
| | [docs/experiments/extended-results.md](docs/experiments/extended-results.md) | Tổng hợp kết quả Giai đoạn 2 ($\gamma$-Sweep, `LC-PPO-ptx`, `Cross-RM2`, TruthfulQA, Judge & Human Eval) |
| | [docs/experiments/extended-protocol.md](docs/experiments/extended-protocol.md) | Công thức & giao thức thực nghiệm mở rộng ($\gamma$-Sweep, Soft Band, TruthfulQA, Judge, IAA) |
| **Hướng dẫn Kỹ thuật** | [docs/guides/git-workflow.md](docs/guides/git-workflow.md) | Quy ước nhánh Git, Conventional Commits, Pull Request và quản lý notebook |
| | [docs/guides/kaggle-deployment.md](docs/guides/kaggle-deployment.md) | Thiết lập Kaggle T4, chạy huấn luyện và xuất bản Public Dataset |
| | [docs/guides/local-setup-and-testing.md](docs/guides/local-setup-and-testing.md) | Cài đặt môi trường local, chạy `unittest`, cấu hình `.env` và khởi chạy Demo |

---

## Nhóm Thực hiện

- **Trần Hữu Quốc** — Data Preparation, SFT, Alignment Tax ($\gamma$-Sweep) & Multi-Axis Evaluation
- **Trần Văn Nhật** — Reward Modeling (`RM1`), Length-Controlled PPO-ptx (`LC-PPO-ptx`) & Modal/Demo Engineering
- **Nguyễn Minh Tấn** — PPO/PPO-ptx Pipeline, `RM_v2` Debiasing & `Cross-RM2`, Demo FE/BE, Repo Architecture & IMRaD Lead
