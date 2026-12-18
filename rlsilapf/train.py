"""Training loop: PPO (+ optional SIL) on the navigation env (+ optional APF residual/shaping)."""

from __future__ import annotations

import csv
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from .agents.ppo import PPOAgent, compute_gae
from .config import Config, config_to_dict
from .envs.nav_env import make_env
from .evaluate import TRAIN_SEED_LIMIT


def train_reset_seed(cfg_seed: int, k: int) -> int:
    """Seed for the k-th explicitly seeded training reset; asserted disjoint from eval seeds."""
    s = cfg_seed * 10_000 + k
    assert 0 <= k < 10_000 and 0 <= s < TRAIN_SEED_LIMIT, "training seed collides with held-out eval range"
    return s


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect_apf_demos(cfg: Config, n_episodes: int, seed: int) -> tuple[list, int, float]:
    """Roll out the APF controller and return episodes expressed in the *policy's* action space.

    Without a residual the policy action equals the APF action; with a residual the
    equivalent policy action is zero. Returns ``(episodes, env_steps, success_rate)``.
    """
    env = make_env(cfg)
    episodes, steps, succ = [], 0, 0
    for k in range(n_episodes):
        obs, _ = env.reset(seed=train_reset_seed(seed, 5_000 + k))
        o_l, a_l, r_l = [], [], []
        while True:
            a_apf = env.unwrapped.apf_action()
            a_pol = np.zeros_like(a_apf) if cfg.residual_apf else a_apf
            o2, r, term, trunc, info = env.step(a_pol)
            o_l.append(obs)
            a_l.append(a_pol)
            r_l.append(r)
            obs = o2
            steps += 1
            if term or trunc:
                break
        succ += info["is_success"]
        episodes.append((np.array(o_l), np.array(a_l), r_l))
    return episodes, steps, succ / max(n_episodes, 1)


def train(cfg: Config, run_dir: str | Path | None = None, verbose: bool = True) -> Path:
    torch.set_num_threads(1)
    set_seed(cfg.seed)
    run_dir = Path(run_dir or Path(cfg.out_dir) / f"{cfg.name}_s{cfg.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)

    pc = cfg.ppo
    N, T = pc.n_envs, pc.n_steps
    envs = [make_env(cfg) for _ in range(N)]
    obs = np.stack([e.reset(seed=train_reset_seed(cfg.seed, i))[0] for i, e in enumerate(envs)])
    obs_dim, act_dim = obs.shape[1], envs[0].action_space.shape[0]
    agent = PPOAgent(obs_dim, act_dim, pc, cfg.sil, seed=cfg.seed)

    # per-env episode bookkeeping (for logging and the SIL buffer)
    ep_obs = [[] for _ in range(N)]
    ep_act = [[] for _ in range(N)]
    ep_rew = [[] for _ in range(N)]
    recent = deque(maxlen=200)
    global_step, n_episodes, demo_steps = 0, 0, 0
    if agent.sil_buffer is not None and cfg.sil.apf_demo_episodes > 0:
        demos, demo_steps, demo_succ = collect_apf_demos(cfg, cfg.sil.apf_demo_episodes, cfg.seed)
        for o, a, r in demos:
            agent.sil_buffer.add_episode(o, a, r)
        global_step += demo_steps  # demonstration steps count against the interaction budget
        if verbose:
            print(f"[{cfg.name} s{cfg.seed}] seeded SIL buffer with {len(demos)} APF episodes "
                  f"({demo_steps} steps, APF success {demo_succ:.2f})", flush=True)
    n_iters = max(1, (cfg.total_steps - global_step) // (N * T))
    t0 = time.time()
    log_f = open(run_dir / "progress.csv", "w", newline="")
    writer = None

    for it in range(1, n_iters + 1):
        b_obs = np.zeros((T, N, obs_dim), np.float32)
        b_act = np.zeros((T, N, act_dim), np.float32)
        b_logp = np.zeros((T, N), np.float32)
        b_val = np.zeros((T, N), np.float64)
        b_rew = np.zeros((T, N), np.float64)
        b_done = np.zeros((T, N), np.float64)
        for t in range(T):
            a, logp, v = agent.net.act(obs)
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, a, logp, v
            for i, env in enumerate(envs):
                o2, r, term, trunc, info = env.step(a[i])
                if agent.sil_buffer is not None:
                    ep_obs[i].append(obs[i].copy())
                    ep_act[i].append(a[i])
                    ep_rew[i].append(r)
                r_train = r
                if trunc and not term:  # bootstrap through time-limit truncation
                    with torch.no_grad():
                        r_train += pc.gamma * agent.net.value(torch.as_tensor(o2[None])).item()
                if term or trunc:
                    b_done[t, i] = 1.0
                    n_episodes += 1
                    recent.append((info["is_success"], info["is_collision"], info["is_timeout"],
                                   info["map_type"] == "trap"))
                    if agent.sil_buffer is not None:
                        agent.sil_buffer.add_episode(np.array(ep_obs[i]), np.array(ep_act[i]), ep_rew[i])
                        ep_obs[i], ep_act[i], ep_rew[i] = [], [], []
                    o2, _ = env.reset()
                b_rew[t, i] = r_train
                obs[i] = o2
            global_step += N
        with torch.no_grad():
            last_v = agent.net.value(torch.as_tensor(obs)).numpy()
        adv, ret = compute_gae(b_rew, b_val, b_done, last_v, pc.gamma, pc.gae_lambda)
        flat = lambda x: x.reshape(T * N, *x.shape[2:])  # noqa: E731
        stats = agent.update({"obs": flat(b_obs), "act": flat(b_act), "logp": flat(b_logp),
                              "adv": flat(adv), "ret": flat(ret)}, lr_frac=1.0 - (it - 1) / n_iters)
        stats.update(agent.sil_update())

        rec = np.array(recent, dtype=np.float64) if recent else np.zeros((1, 4))
        trap = rec[:, 3] > 0
        row = {
            "iteration": it, "global_step": global_step, "episodes": n_episodes,
            "time_s": round(time.time() - t0, 1),
            "success_rate": rec[:, 0].mean(), "collision_rate": rec[:, 1].mean(), "timeout_rate": rec[:, 2].mean(),
            "success_random": rec[~trap, 0].mean() if (~trap).any() else np.nan,
            "success_trap": rec[trap, 0].mean() if trap.any() else np.nan,
            "action_std": agent.net.log_std.exp().mean().item(),
            "sil_buffer": len(agent.sil_buffer) if agent.sil_buffer is not None else 0,
            **stats,
        }
        if writer is None:
            keys = list(row.keys()) + [k for k in ("sil_pg_loss", "sil_v_loss", "sil_frac_pos", "sil_adv")
                                       if k not in row]
            writer = csv.DictWriter(log_f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
        writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        log_f.flush()
        if verbose and (it % cfg.log_interval == 0 or it == n_iters):
            print(f"[{cfg.name} s{cfg.seed}] it {it}/{n_iters} step {global_step} "
                  f"succ {row['success_rate']:.2f} (rand {row['success_random']:.2f} trap {row['success_trap']:.2f}) "
                  f"coll {row['collision_rate']:.2f} to {row['timeout_rate']:.2f} "
                  f"std {row['action_std']:.2f} t {row['time_s']:.0f}s", flush=True)

    log_f.close()
    torch.save(agent.net.state_dict(), run_dir / "model.pt")
    with open(run_dir / "train_summary.json", "w") as f:
        json.dump({"global_step": global_step, "demo_steps": demo_steps, "episodes": n_episodes, "time_s": time.time() - t0,
                   "obs_dim": obs_dim, "act_dim": act_dim}, f, indent=2)
    return run_dir
