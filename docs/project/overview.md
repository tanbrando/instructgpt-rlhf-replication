# Tổng quan Nghiên cứu — Tái lập RLHF InstructGPT & Phân tích Alignment Tax

## 1. Mục tiêu Nghiên cứu

Dự án tái lập và mở rộng pipeline **Reinforcement Learning from Human Feedback (RLHF)** dựa trên công trình **InstructGPT** (*Ouyang et al., 2022*) trên mô hình ngôn ngữ mã nguồn mở cỡ nhỏ (`EleutherAI/pythia-1.4b`) kết hợp kỹ thuật **Low-Rank Adaptation (LoRA)** trong điều kiện tài nguyên tính toán giới hạn (Kaggle Tesla T4 16 GB VRAM).

Thay vì dừng lại ở việc tái lập các giai đoạn huấn luyện cơ bản, nghiên cứu tập trung giải quyết **3 câu hỏi thực nghiệm cốt lõi (Research Questions)**:

1. **RQ1 — Đánh đổi Alignment Tax theo hệ số PTX ($\gamma$)**: Trong môi trường tài nguyên thấp với LoRA, việc trộn gradient tiền huấn luyện (**Pretraining Mix — PTX**) vào mục tiêu **Proximal Policy Optimization (PPO-ptx)** theo các mốc $\gamma \in \{0.0, 0.01, 0.05, 0.2, 0.5\}$ ảnh hưởng ra sao đến sự đánh đổi giữa chất lượng tuân theo chỉ dẫn (*instruction-following*) và suy giảm năng lực ngôn ngữ/suy luận gốc (*WikiText Perplexity*, *TruthfulQA*)?
2. **RQ2 — Nghịch lý Length Bias của Reward Model khi lệch miền dữ liệu**: Khi ghép **Supervised Fine-Tuning (SFT)** trên tập dữ liệu câu trả lời ngắn (*Dolly-15k*) với **Reward Model (RM)** huấn luyện trên hội thoại mở dài hơn (*OASST1*), việc dùng chính RM làm thước đo cuối cùng tạo ra hiện tượng `Base` đạt điểm RM cao hơn `SFT` và `PPO-ptx`. Khi đối chiếu với **đánh giá độc lập** (*Position-Swapped LLM-as-a-Judge* và *Blind Human Evaluation*), thứ hạng thực tế của các mô hình thay đổi như thế nào?
3. **RQ3 — Khả năng khắc phục bằng Soft Band Length Penalty (`LC-PPO-ptx`)**: Việc bổ sung hàm phạt độ dài theo dải mềm (**Soft Band Length Penalty** trên khoảng $[30, 90]$ token) vào phần thưởng PPO-ptx có giúp ngăn hiện tượng sụp độ dài (*length collapse* như ở PPO thuần ~28.8 token) đồng thời kiềm chế xu hướng kéo dài quá mức (*verbosity exploitation*) mà không làm tái phát Alignment Tax hay không?

---

## 2. Kiến trúc Tổng thể Pipeline

```mermaid
flowchart LR
    Base["Base Model<br/>Pythia-1.4B (FP16)"] --> SFT["Stage 1: SFT<br/>Dolly-15k + LoRA<br/>(Quốc)"]
    SFT --> RM["Stage 2: Reward Model<br/>OASST1 Listwise Ranking<br/>(Nhật)"]
    SFT --> PPO["Stage 3a: PPO Pure & PPO-ptx<br/>Baseline gamma=0, 0.05<br/>(Tấn)"]
    RM --> PPO
    PPO --> Sweep["Stage 3b: Alignment Tax Sweep<br/>gamma in {0.01, 0.2, 0.5}<br/>(Quốc)"]
    PPO --> LC["Stage 3c: Length-Controlled PPO-ptx<br/>Soft Band Penalty [30, 90]<br/>(Nhật)"]
    Sweep --> Eval["Stage 4: Unified Multi-Axis Eval<br/>RM + PPL + TruthfulQA + Gemini Judge + Human Eval<br/>(Quốc & Cả nhóm)"]
    LC --> Eval
    Eval --> Outputs["IMRaD Paper, Slides & Modal/Gradio Demo<br/>(Tấn & Nhật)"]
```

---

## 3. Lộ trình Hai Giai đoạn của Dự án

| Giai đoạn | Phạm vi chính | Trạng thái |
|---|---|---|
| **Giai đoạn 1 — Baseline RLHF Pipeline** | Chuẩn hóa dữ liệu mở (Dolly-15k, OASST1, WikiText zero-leakage), huấn luyện SFT, huấn luyện RM, huấn luyện PPO thuần ($\gamma=0$) và PPO-ptx ($\gamma=0.05$), đánh giá 5-Pass & đo Alignment Tax | **Hoàn thành** (chi tiết tại [baseline-results.md](../experiments/baseline-results.md)) |
| **Giai đoạn 2 — Mở rộng Thực nghiệm, Cải tiến & Công bố** | Quét hệ số $\gamma$-Sweep, triển khai `LC-PPO-ptx` (Soft Band Penalty), bổ sung TruthfulQA + Gemini LLM-as-a-Judge + Blind Human Evaluation, triển khai Demo trực tuyến (Modal + Gradio), hoàn thiện báo cáo IMRaD & Slide | **Đang triển khai** (chi tiết tại [work-allocation.md](./work-allocation.md)) |

---

## 4. Liên kết Tài liệu Liên quan

- Phân chia công việc chung & đặc tả từng thành viên: [work-allocation.md](./work-allocation.md)
- Kho tài nguyên Kaggle (Notebooks, Datasets, Checkpoints): [artifacts-registry.md](../experiments/artifacts-registry.md)
- Giao thức & công thức thực nghiệm mở rộng: [extended-protocol.md](../experiments/extended-protocol.md)
