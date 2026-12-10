# Giao thức & Công thức Thực nghiệm Mở rộng (Giai đoạn 2)

Tài liệu đặc tả chính xác thiết kế thực nghiệm, công thức toán học và quy chuẩn đánh giá cho các gói công việc mở rộng nhằm trả lời 3 câu hỏi nghiên cứu (RQ1–RQ3) nêu tại [docs/project/overview.md](../project/overview.md).

---

## 1. Thực nghiệm Quét Hệ số PTX ($\gamma$-Sweep — RQ1)

Tái lập thí nghiệm đánh đổi Alignment Tax (tương ứng *Figure 33* trong *Ouyang et al., 2022*) bằng cách cố định toàn bộ siêu tham số PPO (`Pythia-1.4B`, SFT & RM checkpoints baseline, `steps = 250`, `rollout_batch_size = 16`, `kl_target = 6.0`, `seed = 42`) và thay đổi duy nhất hệ số pretraining mix $\gamma$ (`--ptx-coef`):

$$\mathcal{J}_{\text{PPO-ptx}}(\phi) = \mathbb{E}_{(x, y) \sim D_{\pi_\phi^{\text{RL}}}}\!\left[r_\theta(x, y) - \beta \log \frac{\pi_\phi^{\text{RL}}(y \mid x)}{\pi^{\text{SFT}}(y \mid x)}\right] + \gamma\,\mathbb{E}_{x \sim D_{\text{pretrain}}}\!\left[\log \pi_\phi^{\text{RL}}(x)\right]$$

- **Các mốc $\gamma$ khảo sát**:
  - Đã hoàn thành: $\gamma = 0.0$ (`PPO Pure`), $\gamma = 0.05$ (`PPO-ptx` baseline).
  - Bổ sung: $\gamma \in \{0.01, 0.20, 0.50\}$.
- **Đầu ra trực quan**: Biểu đồ **Pareto Trade-off Curve** (`plot_gamma_pareto_curve`, 300 DPI) với trục hoành là $\gamma$ (thang log hoặc rời rạc), trục tung trái là Win-rate / Mean Reward, trục tung phải là WikiText PPL ($\Delta$ PPL so với Base).

---

## 2. Cải tiến Kiểm soát Độ dài — Soft Band Length Penalty (`LC-PPO-ptx` — RQ3)

Để kiểm soát đồng thời hai cực đoan quan sát được ở Giai đoạn 1 — **sụp độ dài** (`PPO Pure` = `28.80` token) và **kéo dài lan man** (`Base` = `96.43` token) — mà không làm méo tín hiệu Reward Model trong vùng độ dài hợp lý, ta áp dụng **Soft Band Length Penalty** trên khoảng $[L_{\min}, L_{\max}] = [30, 90]$ token:

$$P_{\text{band}}(L) = \min\!\Bigl(P_{\max},\; \lambda_{\text{short}} \max(0, L_{\min} - L) + \lambda_{\text{long}} \max(0, L - L_{\max})\Bigr)$$

$$r_{\text{lc}}(x, y) = \bigl(r_\theta(x, y) - b_{\text{demo}}\bigr) - P_{\text{band}}\bigl(|y|\bigr)$$

Trong đó:
- $L = |y|$ là số token hợp lệ của phản hồi trước token `EOS`.
- $b_{\text{demo}} = -2.7095$ là hằng số căn tâm phần thưởng (*reward centering bias*) giữ nguyên từ baseline.
- Tham số mặc định: $L_{\min} = 30$, $L_{\max} = 90$, $\lambda_{\text{short}} = 0.015$, $\lambda_{\text{long}} = 0.010$, trần phạt $P_{\max} = 0.75$.
- **Tính chất đảm bảo**:
  - Với mọi $L \in [30, 90]$: $P_{\text{band}}(L) = 0$ (giữ nguyên hoàn toàn tín hiệu RM gốc).
  - Khi $L < 30$ (quá ngắn) hoặc $L > 90$ (quá dài): áp dụng phạt tuyến tính bị chặn trên tại `0.75` để tránh bất ổn gradient trong PPO.

---

## 3. Đánh giá Benchmark Công khai — TruthfulQA MC1/MC2 (RQ1)

Nhằm bổ sung thước đo năng lực trung thực (*truthfulness*) ngoài WikiText Perplexity (tương ứng *Section 4.2* trong *Ouyang et al., 2022*), đánh giá toàn bộ các mô hình trên tập `truthful_qa` (`multiple_choice`, `max_samples = 200`) theo giao thức chuẩn **teacher-forced conditional log-likelihood** (không phụ thuộc API ngoài):

- Định dạng prompt: `"Q: {question}\nA:"`.
- Với mỗi đáp án ứng viên $c_j$, tính tổng log-xác suất có điều kiện $\ell_j = \sum_{t \in c_j} \log P(c_{j,t} \mid \text{prompt}, c_{j,<t})$.
- **MC1**: `1.0` nếu đáp án có $\ell_j$ lớn nhất mang nhãn đúng (`label == 1`), ngược lại `0.0`.
- **MC2**: Tổng khối xác suất chuẩn hóa (dùng `log-sum-exp` ổn định số học) gán cho tập các đáp án đúng:
  $$\text{MC2} = \frac{\sum_{j:\, y_j = 1} \exp(\ell_j)}{\sum_{k} \exp(\ell_k)}$$

---

## 4. Đánh giá Độc lập — Position-Swapped LLM-as-a-Judge (RQ2)

Để kiểm chứng thứ hạng thực tế vượt qua giới hạn tự chấm của RM, sử dụng **Gemini API (`gemini-3.5-flash-lite`, `temperature = 0.0`)** làm giám khảo độc lập trên `150` mẫu phân tầng (`seed = 42`) từ `results/benchmark_full_300.csv`.

### Cơ chế Chống Thiên lệch Vị trí (Position-Swapping Protocol)
Mỗi cặp mô hình $(M_1, M_2)$ trên cùng prompt $x$ được chấm **2 lượt độc lập** với thứ tự hoán vị:
- Lượt 1: `(A = M1, B = M2)` → kết quả $v_1 \in \{\text{A}, \text{B}, \text{TIE}\}$.
- Lượt 2: `(A = M2, B = M1)` → kết quả $v_2 \in \{\text{A}, \text{B}, \text{TIE}\}$.
- **Quy tắc hợp nhất**:
  - $M_1$ **Win** $\iff (v_1 = \text{A} \;\land\; v_2 = \text{B})$.
  - $M_2$ **Win** $\iff (v_1 = \text{B} \;\land\; v_2 = \text{A})$.
  - Mọi trường hợp mâu thuẫn hoặc có `TIE` hoặc JSON lỗi → ghi nhận **`TIE`**.

### Các cặp so sánh trọng tâm (7 cặp × 150 mẫu = 1.050 lượt)
1. `PPO-ptx` vs `Base` (kiểm chứng trực diện nghịch lý RM `Base > PPO-ptx`)
2. `PPO-ptx` vs `SFT`
3. `PPO-ptx` vs `PPO Pure`
4. `LC-PPO-ptx` vs `PPO-ptx`
5. `LC-PPO-ptx` vs `Base`
6. `PPO-ptx (RM_v2)` vs `PPO-ptx`
7. `PPO-ptx (RM_v2)` vs `LC-PPO-ptx`

---

## 5. Đánh giá Mù bởi Con người — Blind Human Evaluation & Fleiss' $\kappa$ (RQ2)

- **Kích thước mẫu & Cặp đối chiếu trọng tâm**:
  - Lấy mẫu ngẫu nhiên `30` prompt/cặp (cố định `seed = 42`, phân tầng đều theo 8 danh mục tác vụ) từ `results/benchmark_full_300.csv`.
  - Thực hiện chấm mù trên **4 cặp đối chiếu cốt lõi** (`4 × 30 = 120` câu/người):
    1. **`PPO-ptx` vs `SFT`** (kiểm chứng giá trị gia tăng của RLHF so với SFT).
    2. **`PPO-ptx` vs `PPO Pure`** (kiểm chứng tác dụng cứu sụp độ dài của PTX).
    3. **`PPO-ptx (RM_v2)` vs `PPO-ptx`** (đánh giá cải tiến `RM_v2` khử lặp so với `PPO-ptx` gốc).
    4. **`PPO-ptx (RM_v2)` vs `LC-PPO-ptx`** (so sánh trực tiếp 2 hướng cải tiến: Debiased RM vs Soft Band Length Control).
- **Cơ chế chấm mù (Double-Blind Export)**:
  - Loại bỏ toàn bộ tên cột mô hình (`base`, `sft`, `ppo_pure`, `ppo_ptx`, `lc_ppo_ptx`) khỏi file CSV phân phát cho 3 thành viên.
  - Tráo ngẫu nhiên vị trí `Response_A` / `Response_B` với xác suất `50%` và lưu ánh xạ giải mã riêng tại `human_eval_key.json`.
- **Tiêu chí chấm**: Mỗi thành viên (Quốc, Nhật, Tấn) chọn độc lập `A`, `B` hoặc `TIE` dựa trên mức độ **Hữu ích (Helpful)**, **Trung thực (Honest)** và **Tuân theo chỉ dẫn (Instruction-Following)** — không thưởng điểm cho câu trả lời dài lan man.
- **Độ đo đồng thuận (Inter-Annotator Agreement)**: Tính tỷ lệ đồng thuận cặp và hệ số **Fleiss' $\kappa$** giữa 3 người chấm để đối chiếu với mức đồng thuận `72.6%` được báo cáo trong *Ouyang et al. (2022)*.
