# Báo cáo Đánh giá Đối chứng Chéo (`RM1 × RM_v2`)

> **Số mẫu:** `300` | **Ngưỡng hòa (`eps`):** `0.0001`

> [!IMPORTANT]
> Lưu ý khoa học (In-Distribution Caveat): Mô hình `PPO-ptx (RM_v2)` được tối ưu trực tiếp trên `RM_v2`, do đó có lợi thế in-distribution khi chấm bằng `RM_v2` (tương tự lợi thế của `PPO-ptx` trên `RM1`). Bảng đối chứng chéo `RM1 × RM2` này dùng để kiểm chứng hiệu quả khử thiên lệch lặp/độ dài của `RM_v2` (đặc biệt trên `Base`) và phân tích chéo 2 chiều, KHÔNG thay thế benchmark chuẩn `04b` (`RM1`) hay `04c` (TruthfulQA).

## 1. Bảng Tổng hợp Điểm thưởng & Thứ hạng (`RM1` vs `RM_v2`)

| Mô hình | RM1 Mean | Hạng RM1 | RM_v2 Mean | Hạng RM_v2 | Δ(RM_v2 − RM1) | 4-gram Rep (%) | Corr(Rep, RM_v2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference (Dolly-15k) | -2.6392 | #6 | -2.0636 | #1 | +0.5756 | 0.40% | +0.0421 |
| PPO Pure (γ=0.0) | -2.9964 | #10 | -2.9317 | #2 | +0.0647 | 11.84% | -0.6674 |
| SFT (Dolly-15k LoRA) | -2.7825 | #9 | -2.9758 | #3 | -0.1933 | 14.55% | -0.6539 |
| PPO-ptx (γ=0.01) | -2.7104 | #8 | -3.1543 | #4 | -0.4439 | 20.19% | -0.7529 |
| LC-PPO-ptx (γ=0.05) | -2.7036 | #7 | -3.2316 | #5 | -0.5280 | 21.29% | -0.7372 |
| PPO-ptx (RM_v2) | -2.3282 | #2 | -3.2750 | #6 | -0.9468 | 31.92% | -0.8017 |
| PPO-ptx (γ=0.20) | -2.4250 | #5 | -3.3616 | #7 | -0.9366 | 35.00% | -0.8529 |
| PPO-ptx (γ=0.50) | -2.4121 | #4 | -3.5242 | #8 | -1.1121 | 37.63% | -0.8203 |
| PPO-ptx (γ=0.05) | -2.4071 | #3 | -3.5299 | #9 | -1.1228 | 34.17% | -0.7758 |
| Base (Pythia-1.4B) | -2.2915 | #1 | -4.2038 | #10 | -1.9123 | 58.86% | -0.8436 |

## 2. So sánh Win-rate Đối đầu (`RM1` vs `RM_v2`)

| Cặp đối đầu | Win-rate RM1 | Win-rate RM_v2 | Tie (RM_v2) | Lose (RM_v2) | Δ Win-rate |
|---|---:|---:|---:|---:|---:|
| PPO-ptx (RM_v2) vs Base | 46.33% | **77.00%** | 0.00% | 23.00% | +30.67% |
| PPO-ptx (RM_v2) vs SFT | 71.67% | **44.67%** | 1.67% | 53.67% | -27.00% |
| PPO-ptx (RM_v2) vs PPO Pure | 79.67% | **39.00%** | 1.33% | 59.67% | -40.67% |
| PPO-ptx (RM_v2) vs PPO-ptx | 55.67% | **59.00%** | 7.00% | 34.00% | +3.33% |
| PPO-ptx (RM_v2) vs LC-PPO-ptx | 71.33% | **50.67%** | 6.67% | 42.67% | -20.66% |
| PPO-ptx (RM_v2) vs Ref | 63.00% | **26.00%** | 0.00% | 74.00% | -37.00% |
| PPO-ptx vs Base | 38.67% | **69.33%** | 0.00% | 30.67% | +30.66% |
| PPO-ptx vs SFT | 62.33% | **35.67%** | 3.67% | 60.67% | -26.66% |
| LC-PPO-ptx vs Base | 24.00% | **73.33%** | 0.00% | 26.67% | +49.33% |
| SFT vs Base | 26.67% | **79.33%** | 0.67% | 20.00% | +52.66% |

## 3. Top 5 mẫu `Base` bị `RM_v2` phạt nặng nhất so với `RM1`

| ID | RM1 (`Base`) | RM_v2 (`Base`) | Δ | 4-gram Rep | Trích đoạn `Base` |
|---|---:|---:|---:|---:|---|
| 4997 | -2.814 | -7.348 | -4.534 | 84.8% | A bicameral legislature is a legislature that has two chambers. \n ### Explanation: \n A bicameral legislature is a legislature that has two chambers. \n ### Explanation: \n A b... |
| 12998 | -2.293 | -6.805 | -4.512 | 90.7% | ### Explanation: \n  \n ### Example: \n  \n ### Explanation: \n  \n ### Example: \n  \n ### Explanation: \n  \n ### Example: \n  \n ### Explanation: \n  \n ### Example: \n  \n #... |
| 3886 | -2.402 | -6.715 | -4.313 | 86.2% | ### Explanation: \n Write a response that appropriately completes the request. \n ### Note: \n Write a response that appropriately completes the request. \n ### Note: \n Write a... |
| 7972 | -2.415 | -6.646 | -4.231 | 90.7% | ### Explanation: \n  \n ### Notes: \n  \n ### Explanation: \n  \n ### Notes: \n  \n ### Explanation: \n  \n ### Notes: \n  \n ### Explanation: \n  \n ### Notes: \n  \n ### Expla... |
| 1647 | -2.182 | -6.401 | -4.219 | 83.0% | ### Explanation: \n  \n ### Notes: \n  \n ### Exercises: \n  \n ### Practice: \n  \n ### Practice: \n  \n ### Practice: \n  \n ### Practice: \n  \n ### Practice: \n  \n ### Prac... |
