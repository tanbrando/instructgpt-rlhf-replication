# Tổng quan Nghiên cứu — Tái lập RLHF InstructGPT & Phân tích Alignment Tax

## 1. Mục tiêu Nghiên cứu

Dự án tái lập và mở rộng pipeline **Reinforcement Learning from Human Feedback (RLHF)** dựa trên công trình **InstructGPT** (*Ouyang et al., 2022*) trên mô hình ngôn ngữ mã nguồn mở cỡ nhỏ (`EleutherAI/pythia-1.4b`) kết hợp kỹ thuật **Low-Rank Adaptation (LoRA)** trong điều kiện tài nguyên tính toán giới hạn (Kaggle Tesla T4 16 GB VRAM).

Thay vì dừng lại ở việc tái lập các giai đoạn huấn luyện cơ bản, nghiên cứu tập trung giải quyết **3 câu hỏi thực nghiệm cốt lõi (Research Questions)**:

1. **RQ1 — Đánh đổi Alignment Tax theo hệ số PTX ($\gamma$)**: Trong môi trường tài nguyên thấp với LoRA, việc trộn gradient tiền huấn luyện (**Pretraining Mix — PTX**) vào mục tiêu **Proximal Policy Optimization (PPO-ptx)** theo các mốc $\gamma \in \{0.0, 0.01, 0.05, 0.2, 0.5\}$ ảnh hưởng ra sao đến sự đánh đổi giữa chất lượng tuân theo chỉ dẫn (*instruction-following*) và suy giảm năng lực ngôn ngữ/suy luận gốc (*WikiText Perplexity*, *TruthfulQA*)?
2. **RQ2 — Nghịch lý Length Bias của Reward Model khi lệch miền dữ liệu**: Khi ghép **Supervised Fine-Tuning (SFT)** trên tập dữ liệu câu trả lời ngắn (*Dolly-15k*) với **Reward Model (RM)** huấn luyện trên hội thoại mở dài hơn (*OASST1*), việc dùng chính RM làm thước đo cuối cùng tạo ra hiện tượng `Base` đạt điểm RM cao hơn `SFT` và `PPO-ptx`. Khi đối chiếu với **đánh giá độc lập** (*Position-Swapped LLM-as-a-Judge* và *Blind Human Evaluation*), thứ hạng thực tế của các mô hình thay đổi như thế nào?
3. **RQ3 — So sánh cơ chế kiểm soát độ dài & lặp câu (`LC-PPO-ptx` vs. `PPO-ptx (RM_v2)`)**: Giữa việc can thiệp ở pha RL bằng hàm phạt độ dài dải mềm (**Soft Band Length Penalty** trên `[30, 90]` token — `LC-PPO-ptx`) và việc can thiệp tận gốc ở pha Reward Model bằng mẫu âm lặp câu tổng hợp (**Anti-Repetition Debiased RM** — `RM_v2`), cơ chế nào kiểm soát hiệu quả hơn hiện tượng sụp độ dài, lặp câu 4-gram và Alignment Tax?

---

## 2. Kiến trúc Tổng thể Pipeline

```mermaid
flowchart LR
    Base["Base Model<br/>Pythia-1.4B (FP16)"] --> SFT["Stage 1: SFT<br/>Dolly-15k + LoRA<br/>(Quốc)"]
    SFT --> RM1["Stage 2a: RM_v1<br/>OASST1 Listwise Ranking<br/>(Nhật)"]
    SFT --> RM2["Stage 2b: RM_v2 (Debiased)<br/>OASST1 + Repetition Negatives<br/>(Tấn)"]
    SFT --> PPO["Stage 3a: PPO Pure & PPO-ptx<br/>Baseline gamma=0, 0.05<br/>(Tấn)"]
    RM1 --> PPO
    SFT --> Sweep["Stage 3b: Alignment Tax Sweep<br/>gamma in {0.01, 0.20, 0.50}<br/>(Quốc)"]
    RM1 --> Sweep
    SFT --> LC["Stage 3c: LC-PPO-ptx<br/>Soft Band Penalty [30, 90]<br/>(Nhật)"]
    RM1 --> LC
    SFT --> PPORM2["Stage 3d: PPO-ptx (RM_v2)<br/>gamma=0.05<br/>(Tấn)"]
    RM2 --> PPORM2
    Base --> Eval["Stage 4: Unified Multi-Axis Eval<br/>RM + PPL + 4-gram Rep + TruthfulQA + Gemini-3.5-Flash-Lite + Human Eval<br/>(Quốc & Cả nhóm)"]
    SFT --> Eval
    PPO --> Eval
    Sweep --> Eval
    LC --> Eval
    PPORM2 --> Eval
    Eval --> Outputs["IMRaD Paper, Slides & Modal/Gradio Demo<br/>(Tấn & Nhật)"]
```

---

## 3. Lộ trình Hai Giai đoạn của Dự án

| Giai đoạn | Phạm vi chính | Trạng thái |
|---|---|---|
| **Giai đoạn 1 — Baseline RLHF Pipeline** | Chuẩn hóa dữ liệu mở (Dolly-15k, OASST1, WikiText zero-leakage), huấn luyện SFT, huấn luyện RM, huấn luyện PPO thuần ($\gamma=0$) và PPO-ptx ($\gamma=0.05$), đánh giá 5-Pass & đo Alignment Tax | **Hoàn thành** (chi tiết tại [baseline-results.md](../experiments/baseline-results.md)) |
| **Giai đoạn 2 — Mở rộng Thực nghiệm, Cải tiến & Công bố** | Quét hệ số $\gamma$-Sweep, triển khai `LC-PPO-ptx` (Soft Band Penalty) & `PPO-ptx (RM_v2)` (Anti-Repetition Debiased RM), bổ sung `4-gram Repetition %`, TruthfulQA + `gemini-3.5-flash-lite` Judge + Blind Human Evaluation, triển khai Demo trực tuyến (FastAPI + React/Vite + Modal T4), hoàn thiện báo cáo IMRaD & Slide | **Hoàn thành** (chi tiết tại [extended-results.md](../experiments/extended-results.md) & [work-allocation.md](./work-allocation.md)) |

---

## 4. Liên kết Tài liệu Liên quan

- Phân chia công việc chung & đặc tả từng thành viên: [work-allocation.md](./work-allocation.md)
- Kho tài nguyên Kaggle (Notebooks, Datasets, Checkpoints): [artifacts-registry.md](../experiments/artifacts-registry.md)
- Tổng hợp kết quả mở rộng (Giai đoạn 2): [extended-results.md](../experiments/extended-results.md)
- Giao thức & công thức thực nghiệm mở rộng: [extended-protocol.md](../experiments/extended-protocol.md)
