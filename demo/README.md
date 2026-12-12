# InstructGPT RLHF Studio — Kiến trúc Tách biệt FE (React) & BE (FastAPI)

Thư mục `demo/` được tổ chức tách biệt rõ giữa **Backend REST API**, **Frontend React SPA**, và **Serverless GPU Inference (Modal)**:

```text
demo/
├── backend/              # FastAPI REST API (/api/v1/*) + Offline Fallback + Metrics
│   ├── config.py         # Cấu hình môi trường, 9 mô hình, preset prompts, Soft Band [30, 90]
│   ├── schemas.py        # Pydantic v2 DTOs
│   ├── services/         # BenchmarkStore, InferenceService, MetricsService
│   ├── api/routes.py     # Endpoints: health, config, compare, samples, metrics, figures
│   └── main.py           # App factory + CORS + phục vụ SPA production
├── frontend/             # React 18 + TypeScript + Vite SPA
│   ├── src/types/api.ts  # Kiểu dữ liệu khớp 1-1 với FastAPI schemas
│   ├── src/api/client.ts # Typed fetch client gọi /api/v1/*
│   └── src/components/   # TopBar, PromptComposer, ModelCard, ComparisonStage, BenchmarkExplorer, MetricsDashboard
├── modal_server.py       # Serverless GPU Tesla T4 trên Modal (POST /generate)
└── app.py                # Lớp tương thích ngược Gradio (ủy quyền logic sang demo/backend)
```

---

## 1. Chạy tách biệt FE & BE khi phát triển (Development)

### Terminal 1 — Backend FastAPI (`http://127.0.0.1:8000`)

```powershell
cd instructgpt-rlhf-replication
.\.venv\Scripts\python.exe -m uvicorn demo.backend.main:app --reload --host 127.0.0.1 --port 8000
```

- Tài liệu Swagger tự động: `http://127.0.0.1:8000/docs`
- Nếu chưa thiết lập `MODAL_ENDPOINT_URL` trong `.env`, Backend tự động chạy **Offline Fallback** trên `results/benchmark_full_300.csv` (không lỗi).

### Terminal 2 — Frontend React + Vite (`http://127.0.0.1:5173`)

```powershell
cd instructgpt-rlhf-replication\demo\frontend
npm install
npm run dev
```

Vite tự động proxy toàn bộ request `/api/*` sang Backend tại `http://127.0.0.1:8000`.

---

## 2. Chạy Production 1 cổng (Build React + Phục vụ qua FastAPI)

```powershell
cd instructgpt-rlhf-replication\demo\frontend
npm run build

cd ..\..
.\.venv\Scripts\python.exe -m demo.backend.main
```

Khi `demo/frontend/dist/index.html` tồn tại, FastAPI tự động phục vụ giao diện React tại `http://127.0.0.1:8000` cùng toàn bộ `/api/v1/*`.

---

## 3. Kết nối Live GPU trên Modal

1. Triển khai `demo/modal_server.py` lên Modal (`modal deploy demo/modal_server.py`).
2. Sao chép URL endpoint `POST /generate` vào biến `MODAL_ENDPOINT_URL` trong file `.env`.
3. Khởi động lại Backend FastAPI — ứng dụng sẽ tự chuyển sang trạng thái **Live Modal T4** và tự động hạ cấp về Offline Fallback nếu gặp timeout/lỗi mạng.

---

## 4. Chạy bộ kiểm thử tự động

### Backend & tương thích ngược (`unittest`)
```powershell
cd instructgpt-rlhf-replication
.\.venv\Scripts\python.exe -m unittest tests/test_demo_backend_services.py tests/test_demo_backend_api.py tests/test_demo_fallback.py -v
```

### Frontend (`Vitest` + TypeScript build check)
```powershell
cd instructgpt-rlhf-replication\demo\frontend
npm test
npm run build
```
