"""Self-Imitation Learning (Oh, Guo, Singh, Lee; ICML 2018).

Completed episodes are stored with their Monte-Carlo discounted returns
``R_t = sum_k gamma^k r_{t+k}``. The policy imitates its own past actions only where
they turned out better than expected:

    L_sil = E_{s,a,R ~ D} [ -log pi(a|s) (R - V(s))_+  +  beta/2 ||(R - V(s))_+||^2 ]

Transitions are sampled with priority proportional to ``(R - V(s))_+^alpha``.
"""

from __future__ import annotations

import numpy as np
import torch

_PRIO_EPS = 1e-6


def discounted_returns(rewards, gamma: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float64)
    run = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        run = rewards[t] + gamma * run
        out[t] = run
    return out


class SILBuffer:
    """Circular buffer of ``(obs, action, return)`` with (R - V)_+ prioritised sampling."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, gamma: float, alpha: float = 0.6,
                 rng: np.random.Generator | None = None):
        self.capacity, self.gamma, self.alpha = capacity, gamma, alpha
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.ret = np.zeros(capacity, dtype=np.float32)
        self.prio = np.zeros(capacity, dtype=np.float64)
        self.ptr = 0
        self.size = 0
        self.max_prio = 1.0
        self.rng = rng or np.random.default_rng()

    def __len__(self) -> int:
        return self.size

    def add_episode(self, obs, actions, rewards) -> None:
        rets = discounted_returns(rewards, self.gamma)
        n = len(rets)
        if n == 0:
            return
        if n > self.capacity:  # keep the tail
            obs, actions, rets = obs[-self.capacity:], actions[-self.capacity:], rets[-self.capacity:]
            n = self.capacity
        idx = (self.ptr + np.arange(n)) % self.capacity
        self.obs[idx] = np.asarray(obs, dtype=np.float32)
        self.act[idx] = np.asarray(actions, dtype=np.float32)
        self.ret[idx] = rets
        self.prio[idx] = self.max_prio  # new data is sampled at least once with high priority
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int):
        p = self.prio[: self.size] ** self.alpha
        total = p.sum()
        p = p / total if total > 0 else np.full(self.size, 1.0 / self.size)
        idx = self.rng.choice(self.size, size=batch_size, p=p)
        return idx, self.obs[idx], self.act[idx], self.ret[idx]

    def update_priorities(self, idx, clipped_adv) -> None:
        pr = np.asarray(clipped_adv, dtype=np.float64) + _PRIO_EPS
        self.prio[idx] = pr
        self.max_prio = max(self.max_prio, float(pr.max()))


def sil_loss(log_prob: torch.Tensor, value: torch.Tensor, returns: torch.Tensor, value_coef: float):
    """Return ``(loss, policy_loss, value_loss, clipped_adv)``.

    ``clipped_adv = (R - V)_+``; samples with ``R <= V`` contribute zero loss/gradient.
    """
    clipped = torch.clamp(returns - value, min=0.0)
    pol = -(log_prob * clipped.detach()).mean()
    val = 0.5 * (clipped**2).mean()
    return pol + value_coef * val, pol, val, clipped.detach()
