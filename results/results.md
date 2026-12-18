Evaluation suite: 100 random maps + 50 trap maps = 150 episodes per policy, held-out map seeds (identical for every method, disjoint from training seeds); deterministic policies (random baseline: uniform actions, RNG seed 0). Mean ± sample std (ddof=1) over training seeds (column `seeds`; APF and random do not depend on training and have a single entry). "APF only (default gains)" uses the gains the RL+APF variants were trained with; "APF only (tuned gains)" uses gains selected by `scripts/tune_apf.py` on separate tuning maps (seeds >= 3,000,000), see `results/apf_tuning.json`. Path length and time are over successful episodes only. Raw per-episode outcomes: `results/logs/eval_episodes.csv`.

### All maps

| Method | seeds | Success % | Collision % | Timeout % | Path length [m] | Time [s] | SPL |
|---|---|---|---|---|---|---|---|
| Random policy | 1 | 1.3 | 98.7 | 0.0 | 7.34 | 13.70 | 0.01 |
| APF only (default gains) | 1 | 48.7 | 0.0 | 51.3 | 8.07 | 10.44 | 0.44 |
| APF only (tuned gains) | 1 | 57.3 | 0.0 | 42.7 | 7.88 | 11.34 | 0.54 |
| RL (PPO) | 3 | 82.9 ± 4.3 | 11.3 ± 3.1 | 5.8 ± 6.0 | 9.13 ± 0.14 | 9.75 ± 0.21 | 0.68 ± 0.03 |
| RL+SIL | 3 | 83.1 ± 6.7 | 7.1 ± 2.3 | 9.8 ± 6.8 | 9.07 ± 0.24 | 11.36 ± 1.34 | 0.69 ± 0.05 |
| RL+APF | 3 | 94.4 ± 0.8 | 2.0 ± 1.3 | 3.6 ± 0.8 | 9.90 ± 0.22 | 10.51 ± 0.38 | 0.74 ± 0.01 |
| RL+SIL+APF | 3 | 96.0 ± 0.7 | 0.9 ± 1.0 | 3.1 ± 1.5 | 10.38 ± 0.70 | 12.40 ± 0.93 | 0.75 ± 0.02 |
| RL+APF (residual) | 3 | 90.4 ± 2.7 | 1.3 ± 0.7 | 8.2 ± 2.3 | 10.69 ± 0.71 | 12.48 ± 0.69 | 0.69 ± 0.02 |
| RL+SIL+APF (residual) | 3 | 53.1 ± 7.7 | 0.7 ± 0.7 | 46.2 ± 8.4 | 8.26 ± 0.39 | 10.14 ± 0.74 | 0.48 ± 0.06 |

### Random maps

| Method | seeds | Success % | Collision % | Timeout % | Path length [m] | Time [s] | SPL |
|---|---|---|---|---|---|---|---|
| Random policy | 1 | 2.0 | 98.0 | 0.0 | 7.34 | 13.70 | 0.02 |
| APF only (default gains) | 1 | 73.0 | 0.0 | 27.0 | 8.07 | 10.44 | 0.67 |
| APF only (tuned gains) | 1 | 86.0 | 0.0 | 14.0 | 7.88 | 11.34 | 0.80 |
| RL (PPO) | 3 | 82.3 ± 3.5 | 12.3 ± 1.5 | 5.3 ± 3.2 | 8.64 ± 0.04 | 9.28 ± 0.18 | 0.72 ± 0.03 |
| RL+SIL | 3 | 87.3 ± 2.3 | 7.7 ± 3.1 | 5.0 ± 2.0 | 8.38 ± 0.04 | 10.04 ± 0.55 | 0.79 ± 0.02 |
| RL+APF | 3 | 93.0 ± 1.7 | 3.0 ± 2.0 | 4.0 ± 1.0 | 9.24 ± 0.40 | 9.88 ± 0.56 | 0.78 ± 0.01 |
| RL+SIL+APF | 3 | 96.3 ± 0.6 | 1.0 ± 1.0 | 2.7 ± 0.6 | 8.48 ± 0.34 | 9.67 ± 0.40 | 0.87 ± 0.01 |
| RL+APF (residual) | 3 | 91.0 ± 1.7 | 1.7 ± 0.6 | 7.3 ± 1.2 | 8.92 ± 0.37 | 10.28 ± 1.26 | 0.79 ± 0.04 |
| RL+SIL+APF (residual) | 3 | 77.7 ± 9.0 | 1.0 ± 1.0 | 21.3 ± 10.0 | 8.08 ± 0.13 | 9.76 ± 0.22 | 0.71 ± 0.08 |

### Trap (U-shape local-minimum) maps

| Method | seeds | Success % | Collision % | Timeout % | Path length [m] | Time [s] | SPL |
|---|---|---|---|---|---|---|---|
| Random policy | 1 | 0.0 | 100.0 | 0.0 | - | - | 0.00 |
| APF only (default gains) | 1 | 0.0 | 0.0 | 100.0 | - | - | 0.00 |
| APF only (tuned gains) | 1 | 0.0 | 0.0 | 100.0 | - | - | 0.00 |
| RL (PPO) | 3 | 84.0 ± 6.0 | 9.3 ± 7.0 | 6.7 ± 11.5 | 10.08 ± 0.33 | 10.68 ± 0.58 | 0.60 ± 0.03 |
| RL+SIL | 3 | 74.7 ± 18.1 | 6.0 ± 2.0 | 19.3 ± 16.7 | 10.82 ± 1.04 | 14.88 ± 4.06 | 0.51 ± 0.16 |
| RL+APF | 3 | 97.3 ± 1.2 | 0.0 ± 0.0 | 2.7 ± 1.2 | 11.17 ± 0.23 | 11.72 ± 0.33 | 0.66 ± 0.01 |
| RL+SIL+APF | 3 | 95.3 ± 2.3 | 0.7 ± 1.2 | 4.0 ± 3.5 | 14.22 ± 1.54 | 17.90 ± 2.08 | 0.50 ± 0.05 |
| RL+APF (residual) | 3 | 89.3 ± 5.0 | 0.7 ± 1.2 | 10.0 ± 5.3 | 14.23 ± 2.82 | 16.87 ± 3.54 | 0.48 ± 0.07 |
| RL+SIL+APF (residual) | 3 | 4.0 ± 5.3 | 0.0 ± 0.0 | 96.0 ± 5.3 | 15.18 ± 2.98 | 24.38 ± 6.19 | 0.02 ± 0.02 |

