# Position-Swapped LLM-as-a-Judge Report (`gemini-2.5-flash`)

| Pair (M1 vs M2) | N | M1 Win (%) | Tie (%) | M2 Win (%) | Position Consistency (%) |
|---|---:|---:|---:|---:|---:|
| PPO-ptx vs Base | 150 | 36.67% (55) | 55.33% (83) | 8.00% (12) | 62.67% |
| PPO-ptx vs SFT | 150 | 4.67% (7) | 55.33% (83) | 40.00% (60) | 74.67% |
| PPO-ptx vs PPO Pure | 150 | 20.67% (31) | 55.33% (83) | 24.00% (36) | 76.00% |
| LC-PPO-ptx vs PPO-ptx | 150 | 24.67% (37) | 67.33% (101) | 8.00% (12) | 74.00% |
| LC-PPO-ptx vs Base | 150 | 46.00% (69) | 51.33% (77) | 2.67% (4) | 60.00% |
| PPO-ptx (RM_v2) vs PPO-ptx | 150 | 10.67% (16) | 77.33% (116) | 12.00% (18) | 77.33% |
| PPO-ptx (RM_v2) vs LC-PPO-ptx | 150 | 7.33% (11) | 68.00% (102) | 24.67% (37) | 74.67% |
