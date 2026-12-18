"""Typed configuration with YAML loading and ``key=value`` CLI overrides.

A YAML file may contain a ``base:`` key naming another YAML file (relative to itself)
whose values are loaded first, so ablation configs only list what they change.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class APFConfig:
    k_att: float = 1.0  # attractive gain
    d_star: float = 2.0  # quadratic -> conic switch distance for attraction [m]
    eta: float = 0.5  # repulsive gain
    rho0: float = 1.0  # repulsive influence distance (clearance) [m]
    k_omega: float = 2.5  # heading P-gain used to turn the force into (v, w)
    f_sat: float = 1.0  # force magnitude giving full forward speed
    u_rep_cap: float = 5.0  # cap on U_rep used for reward shaping


@dataclass
class EnvConfig:
    arena_size: float = 10.0
    robot_radius: float = 0.25
    dt: float = 0.2
    v_max: float = 1.0
    w_max: float = 2.0
    n_rays: int = 24
    lidar_range: float = 4.0
    max_steps: int = 250
    goal_radius: float = 0.4
    n_obstacles_min: int = 4
    n_obstacles_max: int = 8
    min_start_goal_dist: float = 6.0
    map_mode: str = "mixed"  # random | trap | mixed
    trap_prob: float = 0.3  # probability of a trap map when map_mode == mixed
    # reward
    progress_coef: float = 1.0
    step_penalty: float = 0.01
    collision_penalty: float = 10.0
    success_reward: float = 10.0
    apf_shaping: bool = False  # potential-based shaping with -U_rep
    apf_shaping_coef: float = 1.0
    shaping_gamma: float = 0.99


@dataclass
class PPOConfig:
    n_envs: int = 16
    n_steps: int = 128
    epochs: int = 10
    minibatch_size: int = 512
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    init_log_std: float = -0.5
    target_kl: float = 0.03


@dataclass
class SILConfig:
    enabled: bool = False
    capacity: int = 100_000  # transitions
    batch_size: int = 256
    n_updates: int = 4  # SIL minibatch updates per PPO iteration
    value_coef: float = 0.01  # beta^{sil} in Oh et al. (2018)
    alpha: float = 0.6  # prioritisation exponent
    lr: float = 3e-4
    min_size: int = 2_000  # do not start SIL before buffer has this many transitions
    apf_demo_episodes: int = 0  # seed the SIL buffer with this many APF-controller episodes


@dataclass
class Config:
    name: str = "ppo"
    seed: int = 0
    total_steps: int = 600_000
    apf_obs: bool = False  # append the APF action to the observation
    residual_apf: bool = False  # policy outputs a residual on top of the APF action (implies apf_obs)
    residual_scale: float = 1.0
    env: EnvConfig = field(default_factory=EnvConfig)
    apf: APFConfig = field(default_factory=APFConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sil: SILConfig = field(default_factory=SILConfig)
    out_dir: str = "runs"
    log_interval: int = 5  # PPO iterations


def _update_dataclass(obj: Any, values: dict) -> Any:
    for k, v in values.items():
        if not hasattr(obj, k):
            raise KeyError(f"Unknown config key '{k}' for {type(obj).__name__}")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            _update_dataclass(cur, v)
        else:
            setattr(obj, k, type(cur)(v) if cur is not None and not isinstance(v, type(cur)) else v)
    return obj


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    base = data.pop("base", None)
    if base is None:
        return data
    merged = _load_yaml((path.parent / base).resolve())
    return _deep_merge(merged, data)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _parse_scalar(s: str) -> Any:
    return yaml.safe_load(s)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path is not None:
        _update_dataclass(cfg, _load_yaml(Path(path)))
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        nested: dict = {}
        cur = nested
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = _parse_scalar(val)
        _update_dataclass(cfg, nested)
    return cfg


def config_from_dict(d: dict) -> Config:
    return _update_dataclass(Config(), d)


def config_to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)
