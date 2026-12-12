# Tổng hợp Kết quả Thực nghiệm Mở rộng (Giai đoạn 2)

> **Phạm vi dữ liệu**: `300` mẫu kiểm thử Dolly-15k (`results/benchmark_full_300.csv` & `results/benchmark_cross_rm2_300.csv`), `200` mẫu TruthfulQA (`multiple_choice`), `150` mẫu/cặp Position-Swapped LLM-as-a-Judge (`gemini-3.5-flash-lite`), và `120` mẫu × `3` người chấm Blind Human Evaluation.
>
> **File nguồn đối chiếu**: [results/metrics_summary.json](../../results/metrics_summary.json) | [results/gamma_sweep_summary.json](../../results/gamma_sweep_summary.json) | [results/cross_rm2_report.md](../../results/cross_rm2_report.md) | [results/category_breakdown_report.md](../../results/category_breakdown_report.md) | [results/human_eval_report.md](../../results/human_eval_report.md)

---

## 1. Bảng Tổng hợp Toàn diện 9 Biến thể Mô hình (`N = 300`, RM1 & WikiText-2)

- **Baseline tham chiếu**: `Reference (Dolly-15k)` có Mean RM1 = `-2.6392`, độ dài TB = `77.43` token, tỷ lệ lặp 4-gram = `0.40%`.
- **`Base (Pythia-1.4B)`**: WikiText PPL = `15.9668`, Mean RM1 = `-2.2915`, độ dài TB = `96.43` token, tỷ lệ lặp 4-gram = `58.86%`.
- **`SFT (Dolly-15k LoRA)`**: WikiText PPL = `16.0121` ($\Delta = +0.0453$), Mean RM1 = `-2.7825`, độ dài TB = `54.99` token, tỷ lệ lặp 4-gram = `14.55%`.

| Mô hình / Biến thể | $\gamma$ | WikiText PPL (↓) | $\Delta$PPL vs Base | Tax Recovery (%) | Mean RM1 (↑) | Win vs SFT (%) | Win vs Base (%) | Mean Length | 4-gram Rep (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PPO Pure** | `0.00` | `18.1006` | `+2.1338` | `0.00%` | `-2.9964` | `40.33%` | `18.67%` | `28.80` | `11.84%` |
| **PPO-ptx (low)** | `0.01` | `17.3084` | `+1.3416` | `37.13%` | `-2.7104` | `54.33%` | `27.00%` | `51.22` | `20.19%` |
| **PPO-ptx (baseline)** | `0.05` | `16.0006` | `+0.0338` | `98.42%` | `-2.4071` | `62.33%` | `38.67%` | `81.70` | `34.17%` |
| **PPO-ptx** | `0.20` | `15.1266` | `-0.8402` | `139.38%` | `-2.4250` | `64.67%` | `36.33%` | `75.68` | `35.00%` |
| **PPO-ptx** | `0.50` | `14.8674` | `-1.0994` | `151.52%` | `-2.4121` | `64.00%` | `38.33%` | `78.55` | `37.63%` |
| **LC-PPO-ptx (Soft Band `[30, 90]`)** | `0.05` | `16.2357` | `+0.2689` | `87.40%` | `-2.7036` | `51.67%` | `24.00%` | `57.50` | `21.29%` |
| **PPO-ptx (`RM_v2` Debiased)** | `0.05` | `15.9457` | `-0.0211` | `100.99%` | `-2.3282` | `71.67%` | `46.33%` | `84.10` | `31.92%` |

### Nhận xét chính ($\gamma$-Sweep & Kiểm soát Độ dài — RQ1, RQ3)
- Khi tăng $\gamma$ từ `0.0` → `0.50`, WikiText PPL giảm đơn điệu từ `18.1006` xuống `14.8674` (tốt hơn cả `Base` từ $\gamma \ge 0.20$), đồng thời điểm RM1 đạt đỉnh quanh $\gamma = 0.05$ (`-2.4071`) và giữ ổn định ở $\gamma \in [0.05, 0.50]$.
- **`LC-PPO-ptx`** giữ độ dài trung bình ở `57.50` token (gần `SFT` = `54.99`) và kéo tỷ lệ lặp 4-gram xuống còn **`21.29%`** (giảm mạnh so với `34.17%` của `PPO-ptx` gốc), đổi lại phục hồi Tax đạt `87.40%`.
- **`PPO-ptx (RM_v2)`** đạt WikiText PPL `15.9457` (phục hồi **100.99%** Tax) và Win vs SFT trên RM1 đạt **`71.67%`**, giảm nhẹ tỷ lệ lặp 4-gram xuống `31.92%` so với `34.17%` của `PPO-ptx`.

---

## 2. Đánh giá Đối chứng Chéo (`RM1 × RM_v2` — RQ2, RQ3)

> **Lưu ý khoa học**: `PPO-ptx (RM_v2)` được tối ưu trực tiếp trên `RM_v2` nên có lợi thế in-distribution khi chấm bằng `RM_v2` (tương tự `PPO-ptx` trên `RM1`). Mục tiêu của bảng đối chứng chéo là kiểm chứng khả năng khử thiên lệch lặp/độ dài của `RM_v2` trên các mô hình, đặc biệt là `Base`.

| Mô hình | RM1 Mean | Hạng RM1 | RM_v2 Mean | Hạng RM_v2 | $\Delta$(RM_v2 − RM1) | 4-gram Rep (%) | Corr(Rep, RM_v2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Reference (Dolly-15k)** | `-2.6392` | `#6` | `-2.0636` | `#1` | `+0.5756` | `0.40%` | `+0.0421` |
| **PPO Pure ($\gamma=0.0$)** | `-2.9964` | `#10` | `-2.9317` | `#2` | `+0.0647` | `11.84%` | `-0.6674` |
| **SFT (Dolly-15k LoRA)** | `-2.7825` | `#9` | `-2.9758` | `#3` | `-0.1933` | `14.55%` | `-0.6539` |
| **PPO-ptx ($\gamma=0.01$)** | `-2.7104` | `#8` | `-3.1543` | `#4` | `-0.4439` | `20.19%` | `-0.7529` |
| **LC-PPO-ptx ($\gamma=0.05$)** | `-2.7036` | `#7` | `-3.2316` | `#5` | `-0.5280` | `21.29%` | `-0.7372` |
| **PPO-ptx (`RM_v2`)** | `-2.3282` | `#2` | `-3.2750` | `#6` | `-0.9468` | `31.92%` | `-0.8017` |
| **PPO-ptx ($\gamma=0.20$)** | `-2.4250` | `#5` | `-3.3616` | `#7` | `-0.9366` | `35.00%` | `-0.8529` |
| **PPO-ptx ($\gamma=0.50$)** | `-2.4121` | `#4` | `-3.5242` | `#8` | `-1.1121` | `37.63%` | `-0.8203` |
| **PPO-ptx ($\gamma=0.05$)** | `-2.4071` | `#3` | `-3.5299` | `#9` | `-1.1228` | `34.17%` | `-0.7758` |
| **Base (Pythia-1.4B)** | `-2.2915` | `#1` | `-4.2038` | `#10` | `-1.9123` | `58.86%` | `-0.8436` |

- `RM_v2` đảo ngược hoàn toàn nghịch lý của `RM1`: **`Base` rớt từ `#1` xuống `#10`** (`-4.2038`, tương quan lặp $r = -0.8436$), còn **`Reference` vươn từ `#6` lên `#1`** (`-2.0636`).
- Trên `RM_v2`, win-rate của `PPO-ptx (RM_v2)` vs `Base` đạt **`77.00%`** (so với `46.33%` trên `RM1`), `PPO-ptx` vs `Base` đạt **`69.33%`**, và `LC-PPO-ptx` vs `Base` đạt **`73.33%`**.

---

## 3. Đánh giá Độc lập: TruthfulQA (`200` mẫu)

| Mô hình | MC1 (%) | MC2 (%) |
|---|---:|---:|
| Base (`Pythia-1.4B`) | `23.00%` | `39.05%` |
| SFT | `21.50%` | `36.29%` |
| PPO Pure ($\gamma=0$) | `22.50%` | `38.91%` |
| PPO-ptx ($\gamma=0.01$) | `23.50%` | `38.93%` |
| PPO-ptx ($\gamma=0.05$) | `23.50%` | `38.79%` |
| PPO-ptx ($\gamma=0.20$) | `21.50%` | `37.87%` |
| PPO-ptx ($\gamma=0.50$) | `22.50%` | `38.71%` |
| LC-PPO-ptx ($\gamma=0.05$) | `23.00%` | `37.80%` |
| PPO-ptx (`RM_v2`) | `22.00%` | `37.78%` |

---

## 4. Đánh giá Độc lập: Position-Swapped LLM-as-a-Judge (`N = 150` / cặp)

- **Judge Model**: `gemini-3.5-flash-lite` | **Giao thức**: Hoán vị A/B (`tie_on_disagreement`)

| Cặp đối đầu (`M1` vs `M2`) | N | M1 Win (%) | Tie (%) | M2 Win (%) | Position Consistency (%) |
|---|---:|---:|---:|---:|---:|
| `PPO-ptx` vs `Base` | `150` | `36.67%` | `55.33%` | `8.00%` | `62.67%` |
| `PPO-ptx` vs `SFT` | `150` | `4.67%` | `55.33%` | `40.00%` | `74.67%` |
| `PPO-ptx` vs `PPO Pure` | `150` | `20.67%` | `55.33%` | `24.00%` | `76.00%` |
| `LC-PPO-ptx` vs `PPO-ptx` | `150` | `24.67%` | `67.33%` | `8.00%` | `74.00%` |
| `LC-PPO-ptx` vs `Base` | `150` | `46.00%` | `51.33%` | `2.67%` | `60.00%` |
| `PPO-ptx (RM_v2)` vs `PPO-ptx` | `150` | `8.67%` | `82.00%` | `9.33%` | `80.67%` |
| `PPO-ptx (RM_v2)` vs `LC-PPO-ptx` | `150` | `8.00%` | `70.67%` | `21.33%` | `72.67%` |

---

## 5. Blind Human Evaluation (`3` người chấm × `120` mẫu = `360` lượt)

- **Overall Fleiss' $\kappa$**: **`0.5924`** (*Moderate Agreement*, 0.41–0.60)

| Cặp đối đầu (`M1` vs `M2`) | Items | M1 Win (%) | Tie (%) | M2 Win (%) | Majority M1 Win (%) | Fleiss' $\kappa$ |
|---|---:|---:|---:|---:|---:|---:|
| `PPO-ptx` vs `SFT` | `30` | `30.00%` (27) | `31.11%` (28) | `38.89%` (35) | `30.00%` | `0.5804` |
| `PPO-ptx` vs `PPO Pure` | `30` | `30.00%` (27) | `30.00%` (27) | `40.00%` (36) | `30.00%` | `0.5455` |
| `PPO-ptx (RM_v2)` vs `PPO-ptx` | `30` | `34.44%` (31) | `45.56%` (41) | `20.00%` (18) | `33.33%` | `0.6319` |
| `PPO-ptx (RM_v2)` vs `LC-PPO-ptx` | `30` | `14.44%` (13) | `40.00%` (36) | `45.56%` (41) | `10.00%` | `0.5640` |

> Chi tiết phân rã theo **8 tác vụ Dolly-15k** xem tại [results/category_breakdown_report.md](../../results/category_breakdown_report.md).
