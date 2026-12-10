# Thống kê 8 Tác vụ Dolly-15k & Tổng hợp Đánh giá Đa chiều

> **Tổng số mẫu:** `300` | **Số tác vụ:** `8` | **Ngưỡng hòa (`eps`):** `0.0001`

## 1. Mean Reward `RM1` theo 8 Tác vụ (6 Mô hình Cốt lõi)

| Tác vụ (`category`) | N | Base (Pythia-1.4B) | SFT (Dolly-15k LoRA) | PPO Pure (γ=0.0) | PPO-ptx (γ=0.05) | LC-PPO-ptx (γ=0.05) | PPO-ptx (RM_v2) |
|---|---:|---: | ---: | ---: | ---: | ---: | ---:|
| `open_qa` | 77 | -2.576 | -3.403 | -3.649 | -2.421 | -3.045 | -2.385 |
| `classification` | 43 | -2.195 | -3.178 | -3.243 | -2.992 | -2.994 | -2.823 |
| `closed_qa` | 39 | -1.911 | -2.145 | -2.156 | -2.171 | -2.180 | -2.103 |
| `general_qa` | 36 | -2.635 | -3.157 | -3.559 | -2.506 | -2.976 | -2.424 |
| `information_extraction` | 32 | -1.888 | -1.915 | -2.063 | -2.004 | -2.042 | -1.892 |
| `brainstorming` | 30 | -2.457 | -2.937 | -3.238 | -2.524 | -3.089 | -2.448 |
| `summarization` | 29 | -1.788 | -1.805 | -2.021 | -2.036 | -2.038 | -1.986 |
| `creative_writing` | 14 | -2.809 | -2.650 | -3.177 | -2.375 | -2.755 | -2.322 |

## 2. Mean Reward `RM_v2` & Tỷ lệ lặp 4-gram (%) theo 8 Tác vụ

| Tác vụ (`category`) | N | Base (Pythia-1.4B) | SFT (Dolly-15k LoRA) | PPO Pure (γ=0.0) | PPO-ptx (γ=0.05) | LC-PPO-ptx (γ=0.05) | PPO-ptx (RM_v2) |
|---|---:|---: | ---: | ---: | ---: | ---: | ---:|
| `open_qa` | 77 | -5.35 (78.7%) | -3.51 (18.1%) | -3.41 (10.9%) | -4.36 (59.6%) | -3.85 (32.6%) | -4.04 (52.7%) |
| `classification` | 43 | -5.04 (88.1%) | -3.18 (8.8%) | -3.22 (10.7%) | -3.31 (15.5%) | -3.25 (16.9%) | -3.38 (23.7%) |
| `closed_qa` | 39 | -2.54 (21.0%) | -2.10 (2.8%) | -1.70 (0.0%) | -2.18 (2.3%) | -2.02 (0.0%) | -1.83 (0.0%) |
| `general_qa` | 36 | -5.13 (78.7%) | -3.26 (19.1%) | -3.68 (18.9%) | -4.57 (62.6%) | -4.10 (41.8%) | -4.59 (59.6%) |
| `information_extraction` | 32 | -2.07 (12.3%) | -1.77 (0.8%) | -1.60 (0.0%) | -1.75 (1.4%) | -2.01 (0.9%) | -1.72 (2.0%) |
| `brainstorming` | 30 | -5.10 (82.0%) | -3.60 (28.4%) | -4.13 (36.9%) | -4.44 (52.5%) | -3.94 (32.1%) | -3.81 (45.7%) |
| `summarization` | 29 | -2.14 (17.0%) | -2.19 (7.5%) | -1.70 (0.0%) | -2.43 (0.4%) | -2.30 (0.0%) | -2.01 (0.1%) |
| `creative_writing` | 14 | -4.83 (58.1%) | -4.15 (50.5%) | -3.94 (33.4%) | -5.08 (72.6%) | -4.09 (46.7%) | -4.42 (65.4%) |

## 3. Win-rate `PPO-ptx (RM_v2)` theo từng Tác vụ (`RM1` / `RM_v2`)

| Tác vụ (`category`) | N | vs PPO-ptx (`RM1` / `RM2`) | vs SFT (`RM1` / `RM2`) | vs LC-PPO-ptx (`RM1` / `RM2`) | vs Base (`RM1` / `RM2`) |
|---|---:|---:|---:|---:|---:|
| `open_qa` | 77 | 49.4% / 55.8% | 90.9% / 27.3% | 89.6% / 40.3% | 61.0% / 84.4% |
| `classification` | 43 | 55.8% / 58.1% | 76.7% / 60.5% | 53.5% / 44.2% | 16.3% / 86.1% |
| `closed_qa` | 39 | 61.5% / 74.4% | 61.5% / 74.4% | 56.4% / 69.2% | 38.5% / 66.7% |
| `general_qa` | 36 | 58.3% / 50.0% | 88.9% / 16.7% | 80.6% / 38.9% | 58.3% / 72.2% |
| `information_extraction` | 32 | 50.0% / 43.8% | 37.5% / 50.0% | 65.6% / 68.8% | 53.1% / 65.6% |
| `brainstorming` | 30 | 70.0% / 66.7% | 80.0% / 43.3% | 90.0% / 60.0% | 46.7% / 86.7% |
| `summarization` | 29 | 48.3% / 62.1% | 37.9% / 58.6% | 41.4% / 51.7% | 27.6% / 69.0% |
| `creative_writing` | 14 | 64.3% / 71.4% | 64.3% / 42.9% | 78.6% / 42.9% | 71.4% / 71.4% |

## 4. Đối chiếu Độc lập: TruthfulQA (`04c`)

- **Số mẫu:** `200` (`multiple_choice`, độc lập hoàn toàn với RM1 & RM_v2).

| Mô hình | MC1 (%) | MC2 (%) |
|---|---:|---:|
| Base (Pythia-1.4B) | 23.00% | 39.05% |
| SFT | 21.50% | 36.29% |
| PPO Pure (γ=0) | 22.50% | 38.91% |
| PPO-ptx (γ=0.01) | 23.50% | 38.93% |
| PPO-ptx (γ=0.05) | 23.50% | 38.79% |
| PPO-ptx (γ=0.20) | 21.50% | 37.87% |
| PPO-ptx (γ=0.50) | 22.50% | 38.71% |
| LC-PPO-ptx (γ=0.05) | 23.00% | 37.80% |
| PPO-ptx (RM_v2) | 22.00% | 37.78% |

## 5. Đối chiếu Độc lập: Position-Swapped LLM-as-a-Judge (`Q4`)

- **Judge Model:** `gemini-3.5-flash-lite` | **Giao thức:** `position_swapped_ab_ba_tie_on_disagreement`

| Cặp đối đầu | N | M1 Win (%) | Tie (%) | M2 Win (%) | Position Consistency (%) |
|---|---:|---:|---:|---:|---:|
| PPO-ptx vs Base | 150 | 36.67% | 55.33% | 8.00% | 62.67% |
| PPO-ptx vs SFT | 150 | 4.67% | 55.33% | 40.00% | 74.67% |
| PPO-ptx vs PPO Pure | 150 | 20.67% | 55.33% | 24.00% | 76.00% |
| LC-PPO-ptx vs PPO-ptx | 150 | 24.67% | 67.33% | 8.00% | 74.00% |
| LC-PPO-ptx vs Base | 150 | 46.00% | 51.33% | 2.67% | 60.00% |
| PPO-ptx (RM_v2) vs PPO-ptx | 150 | 8.67% | 82.00% | 9.33% | 80.67% |
| PPO-ptx (RM_v2) vs LC-PPO-ptx | 150 | 8.00% | 70.67% | 21.33% | 72.67% |

## 6. Blind Human Evaluation (`Q5` — Placeholder)

> *[Placeholder — Đang chờ kết quả]* Placeholder: Chờ hoàn tất chấm mù 3 thành viên (4 cặp × 30 mẫu = 120 câu/người) và chạy `python src/human_eval_tools.py aggregate` để sinh `results/human_eval_summary.json`.

| Cặp đối đầu | Items | M1 Win (%) | Tie (%) | M2 Win (%) | Fleiss' $\kappa$ |
|---|---:|---:|---:|---:|---:|
| PPO-ptx vs SFT | 30 | TBD | TBD | TBD | TBD |
| PPO-ptx vs PPO Pure | 30 | TBD | TBD | TBD | TBD |
| PPO-ptx (RM_v2) vs PPO-ptx | 30 | TBD | TBD | TBD | TBD |
| PPO-ptx (RM_v2) vs LC-PPO-ptx | 30 | TBD | TBD | TBD | TBD |
