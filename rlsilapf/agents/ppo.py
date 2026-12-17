"""PPO (Schulman et al., 2017) with a Gaussian MLP policy, plus an optional SIL phase."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from ..config import PPOConfig, SILConfig
from .sil import SILBuffer, sil_loss


def _mlp(i, h, o, out_gain):
    layers = [nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o)]
    for l in layers:
        if isinstance(l, nn.Linear):
            nn.init.orthogonal_(l.weight, np.sqrt(2))
            nn.init.zeros_(l.bias)
    nn.init.orthogonal_(layers[-1].weight, out_gain)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128, init_log_std: float = -0.5):
        super().__init__()
        self.pi = _mlp(obs_dim, hidden, act_dim, 0.01)
        self.v = _mlp(obs_dim, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, obs: torch.Tensor) -> Normal:
        return Normal(self.pi(obs), self.log_std.exp().expand(obs.shape[0], -1))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        o = torch.as_tensor(obs, dtype=torch.float32)
        single = o.ndim == 1
        if single:
            o = o[None]
        d = self.dist(o)
        a = d.mean if deterministic else d.sample()
        logp = d.log_prob(a).sum(-1)
        v = self.value(o)
        out = a.numpy(), logp.numpy(), v.numpy()
        return tuple(x[0] for x in out) if single else out


class PPOAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig, sil_cfg: SILConfig | None = None,
                 seed: int = 0):
        self.cfg = cfg
        self.sil_cfg = sil_cfg or SILConfig()
        self.net = ActorCritic(obs_dim, act_dim, cfg.hidden, cfg.init_log_std)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.sil_buffer = None
        if self.sil_cfg.enabled:
            self.sil_buffer = SILBuffer(self.sil_cfg.capacity, obs_dim, act_dim, cfg.gamma, self.sil_cfg.alpha,
                                        rng=np.random.default_rng(seed + 12345))
            self.sil_opt = torch.optim.Adam(self.net.parameters(), lr=self.sil_cfg.lr, eps=1e-5)

    # ------------------------------------------------------------------ PPO update
    def update(self, buf: dict, lr_frac: float = 1.0) -> dict:
        c = self.cfg
        for g in self.opt.param_groups:
            g["lr"] = c.lr * lr_frac
        obs = torch.as_tensor(buf["obs"], dtype=torch.float32)
        act = torch.as_tensor(buf["act"], dtype=torch.float32)
        old_logp = torch.as_tensor(buf["logp"], dtype=torch.float32)
        adv = torch.as_tensor(buf["adv"], dtype=torch.float32)
        ret = torch.as_tensor(buf["ret"], dtype=torch.float32)
        n = obs.shape[0]
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}
        k = 0
        for _ in range(c.epochs):
            perm = torch.randperm(n)
            stop = False
            for s in range(0, n, c.minibatch_size):
                mb = perm[s:s + c.minibatch_size]
                d = self.net.dist(obs[mb])
                logp = d.log_prob(act[mb]).sum(-1)
                ratio = (logp - old_logp[mb]).exp()
                a = adv[mb]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                v_loss = 0.5 * (self.net.value(obs[mb]) - ret[mb]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + c.vf_coef * v_loss - c.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - old_logp[mb])).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > c.clip).float().mean().item()
                stats["pg_loss"] += pg.item()
                stats["v_loss"] += v_loss.item()
                stats["entropy"] += ent.item()
                stats["approx_kl"] += kl
                k += 1
                if c.target_kl and kl > 1.5 * c.target_kl:
                    stop = True
                    break
            if stop:
                break
        return {key: val / max(k, 1) for key, val in stats.items()}

    # ------------------------------------------------------------------ SIL update
    def sil_update(self) -> dict:
        sc = self.sil_cfg
        if self.sil_buffer is None or len(self.sil_buffer) < sc.min_size:
            return {}
        tot = {"sil_pg_loss": 0.0, "sil_v_loss": 0.0, "sil_frac_pos": 0.0, "sil_adv": 0.0}
        for _ in range(sc.n_updates):
            idx, o, a, r = self.sil_buffer.sample(sc.batch_size)
            o = torch.as_tensor(o)
            a = torch.as_tensor(a)
            r = torch.as_tensor(r)
            logp = self.net.dist(o).log_prob(a).sum(-1)
            v = self.net.value(o)
            loss, pol, val, clipped = sil_loss(logp, v, r, sc.value_coef)
            self.sil_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
            self.sil_opt.step()
            self.sil_buffer.update_priorities(idx, clipped.numpy())
            tot["sil_pg_loss"] += pol.item()
            tot["sil_v_loss"] += val.item()
            tot["sil_frac_pos"] += (clipped > 0).float().mean().item()
            tot["sil_adv"] += clipped.mean().item()
        return {k: v / sc.n_updates for k, v in tot.items()}


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """GAE over arrays shaped ``(T, N)``; ``dones[t]`` marks that step t ended an episode."""
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1], dtype=np.float64)
    for t in range(T - 1, -1, -1):
        next_v = last_value if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values
