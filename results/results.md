Evaluation suite: 100 random maps + 50 trap maps = 150 episodes per policy, held-out map seeds (identical for every method, disjoint from training seeds); deterministic policies (random baseline: uniform actions, RNG seed 0). Mean ± std over training seeds (column `seeds`; APF and random do not depend on training and have a single entry). Path length and time are over successful episodes only. Raw per-episode outcomes: `results/logs/eval_episodes.csv`.

### All maps

| Method | seeds | Success % | Collision % | Timeout % | Path length [m] | Time [s] | SPL |
|---|---|---|---|---|---|---|---|
| Random policy | 1 | 1.3 | 98.7 | 0.0 | 7.34 | 13.70 | 0.01 |
| APF only | 1 | 48.7 | 0.0 | 51.3 | 8.07 | 10.44 | 0.44 |
| RL (PPO) | 3 | 82.9 ± 3.5 | 11.3 ± 2.5 | 5.8 ± 4.9 | 9.13 ± 0.11 | 9.75 ± 0.17 | 0.68 ± 0.03 |
| RL+SIL | 3 | 83.1 ± 5.5 | 7.1 ± 1.9 | 9.8 ± 5.6 | 9.07 ± 0.19 | 11.36 ± 1.09 | 0.69 ± 0.04 |
| RL+APF | 3 | 94.4 ± 0.6 | 2.0 ± 1.1 | 3.6 ± 0.6 | 9.90 ± 0.18 | 10.51 ± 0.31 | 0.74 ± 0.00 |
| RL+SIL+APF | 3 | 96.0 ± 0.5 | 0.9 ± 0.8 | 3.1 ± 1.3 | 10.38 ± 0.57 | 12.40 ± 0.76 | 0.75 ± 0.02 |
| RL+APF (residual) | 3 | 90.4 ± 2.2 | 1.3 ± 0.5 | 8.2 ± 1.9 | 10.69 ± 0.58 | 12.48 ± 0.57 | 0.69 ± 0.01 |
| RL+SIL+APF (residual) | 3 | 53.1 ± 6.3 | 0.7 ± 0.5 | 46.2 ± 6.8 | 8.26 ± 0.32 | 10.14 ± 0.60 | 0.48 ± 0.05 |

### Random maps

| Method | seeds | Success % | Collision % | Timeout % | Path length [m] | Time [s] | SPL |
|---|---|---|---|---|---|---|---|
| Random policy | 1 | 2.0 | 98.0 | 0.0 | 7.34 | 13.70 | 0.02 |
| APF only | 1 | 73.0 | 0.0 | 27.0 | 8.07 | 10.44 | 0.67 |
| RL (PPO) | 3 | 82.3 ± 2.9 | 12.3 ± 1.2 | 5.3 ± 2.6 | 8.64 ± 0.03 | 9.28 ± 0.15 | 0.72 ± 0.03 |
| RL+SIL | 3 | 87.3 ± 1.9 | 7.7 ± 2.5 | 5.0 ± 1.6 | 8.38 ± 0.03 | 10.04 ± 0.45 | 0.79 ± 0.01 |
| RL+APF | 3 | 93.0 ± 1.4 | 3.0 ± 1.6 | 4.0 ± 0.8 | 9.24 ± 0.33 | 9.88 ± 0.46 | 0.78 ± 0.01 |
| RL+SIL+APF | 3 | 96.3 ± 0.5 | 1.0 ± 0.8 | 2.7 ± 0.5 | 8.48 ± 0.27 | 9.67 ± 0.33 | 0.87 ± 0.01 |
| RL+APF (residual) | 3 | 91.0 ± 1.4 | 1.7 ± 0.5 | 7.3 ± 0.9 | 8.92 ± 0.30 | 10.28 ± 1.03 | 0.79 ± 0.03 |
| RL+SIL+APF (residual) | 3 | 77.7 ± 7.4 | 1.0 ± 0.8 | 21.3 ± 8.2 | 8.08 ± 0.11 | 9.76 ± 0.18 | 0.71 ± 0.06 |

### Trap (U-shape local-minimum) maps

| Method | seeds | Success % | Collision % | Timeout % | Path length [m] | Time [s] | SPL |
|---|---|---|---|---|---|---|---|
| Random policy | 1 | 0.0 | 100.0 | 0.0 | - | - | 0.00 |
| APF only | 1 | 0.0 | 0.0 | 100.0 | - | - | 0.00 |
| RL (PPO) | 3 | 84.0 ± 4.9 | 9.3 ± 5.7 | 6.7 ± 9.4 | 10.08 ± 0.27 | 10.68 ± 0.47 | 0.60 ± 0.03 |
| RL+SIL | 3 | 74.7 ± 14.8 | 6.0 ± 1.6 | 19.3 ± 13.6 | 10.82 ± 0.85 | 14.88 ± 3.32 | 0.51 ± 0.13 |
| RL+APF | 3 | 97.3 ± 0.9 | 0.0 ± 0.0 | 2.7 ± 0.9 | 11.17 ± 0.19 | 11.72 ± 0.27 | 0.66 ± 0.01 |
| RL+SIL+APF | 3 | 95.3 ± 1.9 | 0.7 ± 0.9 | 4.0 ± 2.8 | 14.22 ± 1.26 | 17.90 ± 1.70 | 0.50 ± 0.04 |
| RL+APF (residual) | 3 | 89.3 ± 4.1 | 0.7 ± 0.9 | 10.0 ± 4.3 | 14.23 ± 2.30 | 16.87 ± 2.89 | 0.48 ± 0.06 |
| RL+SIL+APF (residual) | 3 | 4.0 ± 4.3 | 0.0 ± 0.0 | 96.0 ± 4.3 | 15.18 ± 2.10 | 24.38 ± 4.38 | 0.02 ± 0.02 |

