# Position-Swapped LLM-as-a-Judge Report (`gemini-3.5-flash-lite`)

| Pair (M1 vs M2) | N | M1 Win (%) | Tie (%) | M2 Win (%) | Position Consistency (%) |
|---|---:|---:|---:|---:|---:|
| PPO-ptx vs Base | 150 | 36.67% (55) | 55.33% (83) | 8.00% (12) | 62.67% |
| PPO-ptx vs SFT | 150 | 4.67% (7) | 55.33% (83) | 40.00% (60) | 74.67% |
| PPO-ptx vs PPO Pure | 150 | 20.67% (31) | 55.33% (83) | 24.00% (36) | 76.00% |
| LC-PPO-ptx vs PPO-ptx | 150 | 24.67% (37) | 67.33% (101) | 8.00% (12) | 74.00% |
| LC-PPO-ptx vs Base | 150 | 46.00% (69) | 51.33% (77) | 2.67% (4) | 60.00% |
| PPO-ptx (RM_v2) vs PPO-ptx | 150 | 8.67% (13) | 82.00% (123) | 9.33% (14) | 80.67% |
| PPO-ptx (RM_v2) vs LC-PPO-ptx | 150 | 8.00% (12) | 70.67% (106) | 21.33% (32) | 72.67% |
