"""Evaluation of learned policies and the pure APF baseline on a fixed, seeded map suite."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
import yaml

from .agents.ppo import ActorCritic
from .config import Config, config_from_dict
from .envs.nav_env import NavEnv, make_env

Policy = Callable[[np.ndarray, object], np.ndarray]

EVAL_SEED_OFFSET = 1_000_000  # evaluation map seeds live in [1e6, 2e6)
TRAIN_SEED_LIMIT = EVAL_SEED_OFFSET  # every reset seed used during training must be below this


def is_eval_seed(s: int) -> bool:
    return EVAL_SEED_OFFSET <= s < 2 * EVAL_SEED_OFFSET


def eval_suite(n_random: int = 100, n_trap: int = 50, seed: int = 0) -> list[tuple[int, str]]:
    """Fixed held-out evaluation maps (same for every method). Disjoint from training seeds."""
    assert n_random <= 500 and n_trap <= 500
    base = EVAL_SEED_OFFSET + 1000 * seed
    suite = [(base + i, "random") for i in range(n_random)] + [(base + 500 + i, "trap") for i in range(n_trap)]
    assert all(is_eval_seed(s) for s, _ in suite), "evaluation seeds must lie in the held-out range"
    return suite


TUNE_SEED_OFFSET = 3_000_000  # maps for tuning baselines (e.g. APF gains); never used for evaluation


def tuning_suite(n_random: int = 100, n_trap: int = 50) -> list[tuple[int, str]]:
    """Maps for baseline tuning: disjoint from both the evaluation suite and training seeds."""
    assert n_random <= 500 and n_trap <= 500
    suite = [(TUNE_SEED_OFFSET + i, "random") for i in range(n_random)] + \
            [(TUNE_SEED_OFFSET + 500 + i, "trap") for i in range(n_trap)]
    assert not any(is_eval_seed(s) or s < TRAIN_SEED_LIMIT for s, _ in suite), "tuning maps overlap eval/train"
    return suite


def load_run(run_dir: str | Path) -> tuple[Config, ActorCritic]:
    run_dir = Path(run_dir)
    with open(run_dir / "config.yaml") as f:
        cfg = config_from_dict(yaml.safe_load(f))
    env = make_env(cfg)
    net = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0], cfg.ppo.hidden)
    net.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    net.eval()
    return cfg, net


def rl_policy(net: ActorCritic, deterministic: bool = True) -> Policy:
    return lambda obs, env: net.act(obs, deterministic=deterministic)[0]


def random_policy(seed: int = 0) -> Policy:
    """Uniform random actions in [-1, 1]^2 (sanity baseline)."""
    rng = np.random.default_rng(seed)
    return lambda obs, env: rng.uniform(-1.0, 1.0, size=2)


def apf_policy(obs, env) -> np.ndarray:
    return env.unwrapped.apf_action()


def run_episode(env, policy: Policy, seed: int, map_mode: str) -> dict:
    obs, _ = env.reset(seed=seed, options={"map_mode": map_mode})
    base: NavEnv = env.unwrapped
    total = 0.0
    while True:
        obs, r, term, trunc, info = env.step(policy(obs, env))
        total += r
        if term or trunc:
            break
    straight = float(np.linalg.norm(base.goal - base.start))
    return {
        "seed": seed, "map_type": map_mode, "success": info["is_success"], "collision": info["is_collision"],
        "timeout": info["is_timeout"], "path_length": info["path_length"], "steps": info["steps"],
        "time_s": info["steps"] * base.cfg.dt, "return": total, "straight_dist": straight,
        "trajectory": np.array(base.trajectory),
    }


def summarize(episodes: list[dict]) -> dict:
    if not episodes:
        return {}
    succ = [e for e in episodes if e["success"]]
    out = {
        "n": len(episodes),
        "success_rate": float(np.mean([e["success"] for e in episodes])),
        "collision_rate": float(np.mean([e["collision"] for e in episodes])),
        "timeout_rate": float(np.mean([e["timeout"] for e in episodes])),
        "path_length": float(np.mean([e["path_length"] for e in succ])) if succ else float("nan"),
        "time_s": float(np.mean([e["time_s"] for e in succ])) if succ else float("nan"),
        # SPL (Anderson et al. 2018): success weighted by straight-line / max(path, straight)
        "spl": float(np.mean([e["success"] * e["straight_dist"] / max(e["path_length"], e["straight_dist"])
                              for e in episodes])),
    }
    return out


def evaluate(cfg: Config, policy: Policy, suite: list[tuple[int, str]], wrap: bool = True) -> dict:
    """Run ``policy`` on every map of ``suite``. Returns per-map-type and overall summaries + episodes."""
    env = make_env(cfg) if wrap else NavEnv(cfg.env, cfg.apf)
    eps = [run_episode(env, policy, s, m) for s, m in suite]
    env.close()
    res = {"all": summarize(eps)}
    for mt in sorted({m for _, m in suite}):
        res[mt] = summarize([e for e in eps if e["map_type"] == mt])
    res["episodes"] = eps
    return res
