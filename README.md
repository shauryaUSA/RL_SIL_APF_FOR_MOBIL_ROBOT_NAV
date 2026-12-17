# RL + SIL + APF for Mobile Robot Navigation

Reinforcement learning (PPO), **Self-Imitation Learning** (SIL) and **Artificial Potential Fields** (APF) for goal-reaching navigation of a differential-drive robot among obstacles, with a full ablation (RL, RL+SIL, RL+APF, RL+SIL+APF, pure APF, random policy) on a fixed held-out map suite.

![trajectories](results/trajectories.png)

*Held-out maps (rows) × methods (columns), training seed 0; the APF column uses the default gains. Green: success, purple: timeout. On the U-shaped "trap" maps the APF controller stalls in its local minimum; the learned policies go around the cup.*

## Motivation

* **APF** (Khatib, 1986) is cheap, smooth and keeps clearance, but it is greedy: on concave obstacles the attractive and repulsive forces cancel and the robot gets stuck in a **local minimum**.
* **Model-free RL** can learn non-greedy detours from lidar alone, but it needs many samples and it collides a lot while it learns.
* **SIL** (Oh et al., 2018) replays the agent's own good episodes and imitates them where they did better than the critic expected, which helps with sparse/deceptive rewards and gives a principled way to use off-policy data such as APF rollouts, because the $(R-V)_+$ filter discards the bad ones automatically.

This repo puts the three together, keeps each part switchable from YAML, and measures what each one contributes.

## Method

### Environment (`rlsilapf/envs/nav_env.py`)

Unicycle (differential-drive) robot of radius $r=0.25$ m in a $10\times10$ m arena, $\Delta t = 0.2$ s:

$$x_{t+1} = x_t + v_t\cos\theta_t\,\Delta t,\quad y_{t+1} = y_t + v_t\sin\theta_t\,\Delta t,\quad \theta_{t+1} = \theta_t + \omega_t\,\Delta t$$

Action $a\in[-1,1]^2$ maps to $v = \tfrac{a_0+1}{2}v_{max}$ (forward only, $v_{max}=1$ m/s) and $\omega = a_1\omega_{max}$ ($\omega_{max}=2$ rad/s).

Observation (29-D): 24 lidar ranges over 360° (max 4 m, normalised), goal distance / arena diagonal, $\cos$ and $\sin$ of the heading error to the goal, previous $v/v_{max}$ and $\omega/\omega_{max}$.

Maps (seeded, every map checked for reachability by grid flood-fill with the robot's footprint):
* **random**: 4–8 random circles / axis-aligned rectangles, start–goal distance ≥ 6 m;
* **trap**: a U-shaped cup whose opening faces the start and whose closed back hides the goal (random position, size and 90° rotation, plus 0–2 distractors). Driving straight at the goal leads into the cup: the textbook APF local minimum.

Training uses `mixed` maps (30 % trap). Episodes end on collision (−10), on reaching the goal within 0.4 m (+10), or are truncated after 250 steps (50 s). Dense reward:

$$r_t = c_p\,(d_{t-1}-d_t) - c_{step} \;\big[+\, c_{apf}\,(\gamma\Phi(s_{t+1}) - \Phi(s_t))\big]$$

with $c_p=1$, $c_{step}=0.01$, and the optional APF term described below.

### Artificial Potential Field (`rlsilapf/apf.py`)

With $d=\lVert p-g\rVert$ and clearance $\rho_i$ (signed distance to obstacle $i$ minus robot radius, walls included):

$$U_{att}(p)=\begin{cases}\tfrac12 k_{att} d^2 & d\le d^*\\ d^* k_{att} d - \tfrac12 k_{att} {d^*}^2 & d>d^*\end{cases}\qquad
U_{rep}(p)=\sum_{i:\rho_i\le\rho_0}\tfrac12\eta\Big(\frac1{\rho_i}-\frac1{\rho_0}\Big)^2$$

$$F = -\nabla(U_{att}+U_{rep}),\qquad -\nabla U_{rep} = \sum_i \eta\Big(\frac1{\rho_i}-\frac1{\rho_0}\Big)\frac{1}{\rho_i^2}\nabla\rho_i$$

($k_{att}=1$, $d^*=2$ m, $\eta=0.5$, $\rho_0=1$ m). The force is turned into unicycle commands with a heading P-controller: $e=\angle F-\theta$, $\omega = \mathrm{clip}(k_\omega e)$, $v = v_{max}\min(\lVert F\rVert/F_{sat},1)\max(\cos e,0)$. The APF uses the true obstacle geometry (classic, privileged setting); the RL policy only sees lidar.

### PPO (`rlsilapf/agents/ppo.py`)

Clipped-surrogate PPO, Gaussian policy with state-independent log-std, separate 2×128 tanh MLPs for actor and critic, GAE($\lambda=0.95$), $\gamma=0.99$, 16 parallel envs × 128 steps per update, 10 epochs, minibatch 512, linear LR decay, KL early stop, value bootstrapping through time-limit truncation.

### Self-Imitation Learning (`rlsilapf/agents/sil.py`)

Following Oh et al. (2018), every finished episode is stored with Monte-Carlo returns $R_t=\sum_k\gamma^k r_{t+k}$ in a 100k-transition FIFO buffer. After each PPO update we take 4 SIL minibatches (256) sampled with priority $\propto (R-V(s))_+^{0.6}$ and minimise

$$\mathcal L^{sil} = \mathbb E\Big[-\log\pi_\theta(a\mid s)\,(R-V_\theta(s))_+\Big] + \beta^{sil}\,\mathbb E\Big[\tfrac12 (R-V_\theta(s))_+^2\Big],\qquad \beta^{sil}=0.01$$

so the agent only imitates its own past actions where they did *better* than the critic expected. Priorities are refreshed with the new $(R-V)_+$ after each update.

### APF integration (all toggleable in YAML)

| flag | effect |
|---|---|
| `env.apf_shaping` | potential-based shaping (Ng et al., 1999) with $\Phi(s)=-\min(U_{rep}(s), 5)$, i.e. the repulsive field becomes a dense "keep clearance" signal (the attractive part is already the progress reward) |
| `apf_obs` | the APF action $a_{apf}(s)$ is appended to the observation (an *advisor* the policy may follow or ignore) |
| `residual_apf` | residual policy: $a = \mathrm{clip}(a_{apf}(s) + a_\theta, -1, 1)$ (implies the APF action in the observation) |
| `sil.apf_demo_episodes` | the SIL buffer is seeded with N episodes of the APF controller; SIL's $(R-V)_+$ filter imitates APF where it worked and ignores its local-minimum failures. Demo env steps count against the training budget. |

Ablations (`configs/`):

| config | SIL | APF shaping | APF in obs | residual | APF demos |
|---|---|---|---|---|---|
| `ppo` (RL) | | | | | |
| `ppo_sil` (RL+SIL) | ✓ | | | | |
| `ppo_apf` (RL+APF) | | ✓ | ✓ | | |
| `ppo_sil_apf` (RL+SIL+APF) | ✓ | ✓ | ✓ | | 200 |
| `ppo_apf_residual` | | ✓ | (✓) | ✓ | |
| `ppo_sil_apf_residual` | ✓ | ✓ | (✓) | ✓ | |

## Repository layout

```
rlsilapf/
  geometry.py        World (circles + axis-aligned rects + walls): signed distances, lidar ray casting, flood-fill reachability
  apf.py             APF potentials, forces, force -> (v, w) controller
  envs/nav_env.py    NavEnv (Gymnasium, registered as RobotNav-v0), map generators, APFPriorWrapper, make_env
  agents/ppo.py      ActorCritic, PPO update, GAE, SIL update
  agents/sil.py      SILBuffer (prioritised by (R-V)+), discounted returns, SIL loss
  config.py          dataclass config + YAML (with `base:` inheritance) + key=value overrides
  train.py           training loop (16 envs, truncation bootstrapping, APF demos -> SIL buffer)
  evaluate.py        held-out evaluation suite, metrics (success/collision/timeout/path/time/SPL)
  viz.py             matplotlib drawing (maps, trajectories, lidar, APF field)
configs/             base.yaml + one file per ablation
scripts/             train.py, run_ablation.py, evaluate.py, compare.py, visualize.py
tests/               pytest suite (env dynamics, collisions, lidar, APF forces, SIL buffer/loss, configs, seeds)
results/             tables, figures and raw logs from the runs reported below
```

## How to run

Python ≥ 3.10 (tested with 3.12, CPU-only torch 2.16).

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt                    # or: pip install -e .[dev]

pytest -q                                          # 47 tests

# one run (default 600k steps)
python scripts/train.py --config configs/ppo_sil_apf.yaml --seed 0
python scripts/train.py --config configs/ppo.yaml --set total_steps=200000 ppo.lr=1e-4   # overrides

# all 6 RL variants x 3 seeds, in parallel processes (logs in runs/logs/)
python scripts/run_ablation.py --seeds 0 1 2 --jobs 12

# evaluate one policy / the APF baseline on the held-out suite
python scripts/evaluate.py --run runs/ppo_sil_apf_s0
python scripts/evaluate.py --apf

# APF gain sweep on separate tuning maps (seeds >= 3,000,000) -> results/apf_tuning.json
python scripts/tune_apf.py --out results

# evaluate everything + random/APF baselines, write results/results.md, results.json, plots, logs
python scripts/compare.py --runs runs --out results

# mutation check of the test suite (see results/logs/mutation_check.txt)
python scripts/mutation_check.py --workdir /tmp/mutants --old-rev 43cff50

# trajectory grid, APF local-minimum figure, rollout GIF
python scripts/visualize.py --runs runs --out results --gif ppo_sil_apf --gif-map trap:4
```

Using the environment directly:

```python
import gymnasium as gym, rlsilapf                    # importing registers RobotNav-v0
env = gym.make("RobotNav-v0", render_mode="rgb_array")
obs, info = env.reset(seed=0, options={"map_mode": "trap"})
obs, r, terminated, truncated, info = env.step(env.unwrapped.apf_action())
```

## Results

**Protocol.** Each RL variant was trained for 600k environment steps (for RL+SIL+APF this includes the ≈27–31k steps used to collect the 200 APF demonstrations) with training seeds 0, 1, 2 on `mixed` maps. Every policy, plus the APF controller (default and tuned gains) and a uniform-random policy, was then evaluated **deterministically** (policy mean) on the **same 150 held-out maps**: 100 random + 50 trap maps whose reset seeds lie in [1 000 000, 2 000 000). Training resets use seeds `seed*10000 + k` (k < 10000), which are below that range; both facts are asserted in code (`rlsilapf/evaluate.py`, `rlsilapf/train.py`) and tested (`tests/test_config.py::test_training_and_eval_seeds_are_disjoint`). Numbers are mean ± **sample** standard deviation (ddof=1) over the 3 training seeds. APF and random do not depend on training, so they have one entry. Path length and time are averaged over successful episodes only. SPL = success weighted by (straight-line distance / path length) (Anderson et al., 2018).

**APF gains.** The APF baseline was first run with hand-set default gains ($\eta=0.5$, $\rho_0=1$ m, $k_\omega=2.5$); these are also the gains used **inside all RL+APF variants** (shaping, observation feature, residual, demonstrations), which were not retrained. To give the APF baseline a fair chance, `scripts/tune_apf.py` grid-searched $\eta\in\{0.005,\dots,0.5\}$, $\rho_0\in\{0.25,0.5,0.75,1.0\}$, $k_\omega\in\{2.5,5\}$ (56 combinations) on **150 separate tuning maps** (100 random + 50 trap, seeds ≥ 3 000 000, asserted disjoint from the evaluation and training seeds) and picked the highest tuning-map success rate: $\eta=0.05$, $\rho_0=0.25$ m, $k_\omega=5$ (62.0 % tuning success vs 48.0 % for the defaults; `results/apf_tuning.json`, `results/logs/apf_tuning_stdout.txt`). Many settings are within one or two episodes of each other, and $\rho_0=0.25$ is at the edge of the grid. Both APF rows are reported below.

Source of every number below: `results/results.md` / `results/results.json`, generated by `scripts/compare.py` (stdout in `results/logs/compare_stdout.txt`). The per-episode outcomes are in `results/logs/eval_episodes.csv`, and the training curves and stdout for each run are in `results/logs/train/<run>/`.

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

![comparison](results/comparison.png)

![learning curves](results/learning_curves.png)

*Training curves: success rate over the last 200 training episodes (stochastic policy, mixed maps), mean ± sample std over 3 seeds; from `results/logs/train/*/progress.csv`. RL+SIL+APF starts later on the x-axis because its APF demonstration steps are counted.*

<p>
<img src="results/apf_local_minimum.png" width="320" alt="APF local minimum">
<img src="results/rollout_ppo_sil_apf_trap.gif" width="320" alt="RL+SIL+APF rollout on a trap map">
</p>

*Left: APF force field on a held-out trap map and the APF trajectory, stuck at the bottom of the cup. Right: RL+SIL+APF (seed 0) on held-out trap map #4.*

### What the numbers say

* **Sanity baselines.** The random policy collides in 98.7 % of episodes (1.3 % success); every RL variant is far above it. APF never collides but **times out on 100 % of the trap maps** with either gain setting (local minimum, see `results/apf_local_minimum.png`).
* **APF tuning matters on random maps.** Tuned gains raise APF from 73.0 % to 86.0 % on random maps (57.3 % vs 48.7 % overall). On random maps the **tuned APF beats plain PPO** (86.0 % vs 82.3 ± 3.5 %) and is on par with RL+SIL (87.3 ± 2.3 %), with zero collisions. The advantage of PPO and RL+SIL over APF comes from the trap maps.
* **RL vs APF.** Plain PPO reaches 82.9 ± 4.3 % overall and 84.0 ± 6.0 % on trap maps, i.e. it learns the detour APF cannot find, but collides in 11.3 ± 3.1 % of episodes.
* **Adding APF to RL** (shaping + APF action as an observation feature) gives the largest single gain: 94.4 ± 0.8 % success, 2.0 % collisions, 97.3 % on trap maps, and it also beats tuned APF on random maps (93.0 ± 1.7 % vs 86.0 %). The trajectories (`results/trajectories.png`) are consistent with the policy following the APF suggestion in open space and overriding it near the cup (our reading of the figure, not a measured quantity). These variants were trained with the *default* APF gains; whether tuned gains would help them was not tested.
* **SIL alone** (RL+SIL vs RL): mixed. Better on random maps (87.3 vs 82.3 % success) with fewer collisions there (7.7 vs 12.3 %), but worse and much more variable on trap maps (74.7 ± 18.1 vs 84.0 ± 6.0 %); overall the two are equal (83.1 vs 82.9 %). With 3 seeds this is not a significant difference either way.
* **RL+SIL+APF** (SIL buffer seeded with APF episodes) has the best overall success (96.0 ± 0.7 %) and the best SPL on random maps (0.87), but compared with RL+APF the gain is small (+1.6 points overall, 3 seeds) and on trap maps it is slightly worse (95.3 vs 97.3 %) with longer paths (14.2 vs 11.2 m).
* **Residual-policy integration is worse.** With $a = a_{apf} + a_\theta$, RL+APF (residual) reaches 90.4 % but learns the trap maps much later (purple curve). Combined with SIL it fails (53.1 % overall, 4 % on trap maps). Our untested hypothesis: SIL reinforces the residual ≈ 0 behaviour (pure APF) that succeeds on random maps, which keeps the agent in the local minimum. Letting the policy *observe* the APF action worked much better than *adding* it to the output.

**Other runs.** Before the reported ablation, two 200k-step pilot runs (`ppo_apf` and `ppo_sil_apf`, seed 0, output in the git-ignored `runs_pilot/`) were used only to check that training works. Before those, an aborted pilot of the four original configs (PPO, PPO+SIL, and the residual form of RL+APF and RL+SIL+APF), stopped by hand at ≈200k steps and then deleted, showed the residual variants stuck on trap maps. That is why the non-residual `apf_obs` variant was added. No pilot was used for evaluation or for choosing evaluation seeds.

### Test-suite mutation check

`scripts/mutation_check.py` applies 10 hand-written bugs (one at a time, in a temporary copy) and runs the test suite: the current tests kill **10/10**, the tests of commit `43cff50` killed 2/10 (`results/logs/mutation_check.txt`). The mutants cover SIL discounting, SIL priority refresh, deterministic evaluation, counting APF-demo steps, timeout/collision/goal outcome rules (a step that both collides and reaches the goal counts as a **collision**), the 6 m start–goal distance and the reachability checks of both map generators.

## Limitations

* **Small scale.** 3 seeds × 600k steps per variant, one environment family. Differences of 1–2 points (e.g. RL+SIL+APF vs RL+APF) are within seed noise. The std over 3 seeds is a rough estimate.
* **APF gains.** The RL+APF variants use the untuned default APF gains; the tuned gains were found afterwards and only used for the APF-only baseline.
* **Privileged APF.** The APF uses exact obstacle geometry, while the RL policy only sees lidar. The "APF" variants therefore get extra information through the APF feature and shaping. An APF built from lidar points would be a fairer comparison.
* **Simplified world.** Point-mass unicycle kinematics without dynamics, noise-free lidar, static obstacles, axis-aligned rectangles, and discrete-time collision checking (0.2 m steps vs 0.25 m robot radius).
* **Trap maps are one kind of local minimum** (a U-cup with the goal behind it). Other kinds (narrow passages, goals next to obstacles) were not tested separately.
* **Shaping without terminal zeroing.** The potential-based shaping term does not set $\Phi(s_T)=0$ on termination, so policy invariance holds only approximately.
* **SIL details.** The buffer is FIFO (100k transitions), sampling is prioritised without importance weights, and there is no SIL entropy term. The SIL value-loss weight is 0.01, as in the paper. No hyper-parameter search was done for any method. All runs use the defaults in `configs/base.yaml`.
* **Wall-clock time.** No isolated single-run timing was logged, so none is claimed. The reported runs took 40–75 min each (`time_s` in `results/logs/train/*/train_summary.json`) while 12 ran in parallel on one 14-thread CPU machine, which also appeared to pause at least once.

## TODO

* License: not chosen yet (left to the repository owner).
* Lidar-based (non-privileged) APF; moving obstacles; sensor noise.
* More seeds, and a hyper-parameter sweep for SIL (updates per iteration, β, buffer policy).

## References

* O. Khatib. *Real-time obstacle avoidance for manipulators and mobile robots.* IJRR, 1986.
* J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
* J. Oh, Y. Guo, S. Singh, H. Lee. *Self-Imitation Learning.* ICML, 2018.
* A. Y. Ng, D. Harada, S. Russell. *Policy invariance under reward transformations: theory and application to reward shaping.* ICML, 1999.
* J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR, 2016.
* T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling. *Residual Policy Learning.* arXiv:1812.06298, 2018.
* P. Anderson et al. *On Evaluation of Embodied Navigation Agents.* arXiv:1807.06757, 2018.
* Y. Koren, J. Borenstein. *Potential field methods and their inherent limitations for mobile robot navigation.* ICRA, 1991.
