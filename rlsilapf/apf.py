"""Artificial Potential Field (Khatib, 1986) planner/controller.

Potentials (``p`` robot position, ``g`` goal, ``rho_i`` clearance to obstacle ``i``)::

    U_att(p) = 1/2 k d^2                         if d <= d*
             = d* k d - 1/2 k d*^2               otherwise        (d = |p - g|)
    U_rep(p) = sum_i 1/2 eta (1/rho_i - 1/rho0)^2  for rho_i <= rho0, else 0

and the force is ``F = -grad(U_att + U_rep)``. The force is turned into unicycle
commands with a heading P-controller. The controller uses the known obstacle
geometry (privileged information), which is the classic APF setting.
"""

from __future__ import annotations

import numpy as np

from .config import APFConfig
from .geometry import World, wrap_angle

_EPS = 1e-3


class APF:
    def __init__(self, cfg: APFConfig | None = None):
        self.cfg = cfg or APFConfig()

    # ----------------------------------------------------------------- attraction
    def attractive_potential(self, p: np.ndarray, goal: np.ndarray) -> float:
        c = self.cfg
        d = float(np.linalg.norm(np.asarray(p) - goal))
        if d <= c.d_star:
            return 0.5 * c.k_att * d**2
        return c.d_star * c.k_att * d - 0.5 * c.k_att * c.d_star**2

    def attractive_force(self, p: np.ndarray, goal: np.ndarray) -> np.ndarray:
        c = self.cfg
        diff = np.asarray(p, dtype=np.float64) - goal
        d = np.linalg.norm(diff)
        if d <= c.d_star:
            return -c.k_att * diff
        return -c.d_star * c.k_att * diff / d

    # ----------------------------------------------------------------- repulsion
    def _clearances(self, p, world: World, robot_radius: float):
        d, n = world.distances_and_normals(p)
        rho = np.maximum(d - robot_radius, _EPS)
        return rho, n

    def repulsive_potential(self, p: np.ndarray, world: World, robot_radius: float = 0.0) -> float:
        c = self.cfg
        rho, _ = self._clearances(p, world, robot_radius)
        m = rho <= c.rho0
        return float(np.sum(0.5 * c.eta * (1.0 / rho[m] - 1.0 / c.rho0) ** 2))

    def repulsive_force(self, p: np.ndarray, world: World, robot_radius: float = 0.0) -> np.ndarray:
        c = self.cfg
        rho, n = self._clearances(p, world, robot_radius)
        m = rho <= c.rho0
        mag = c.eta * (1.0 / rho[m] - 1.0 / c.rho0) / rho[m] ** 2
        return (mag[:, None] * n[m]).sum(axis=0) if m.any() else np.zeros(2)

    # ----------------------------------------------------------------- total
    def potential(self, p, goal, world, robot_radius=0.0) -> float:
        return self.attractive_potential(p, goal) + self.repulsive_potential(p, world, robot_radius)

    def force(self, p, goal, world, robot_radius=0.0) -> np.ndarray:
        return self.attractive_force(p, goal) + self.repulsive_force(p, world, robot_radius)

    def action(self, pose: np.ndarray, goal: np.ndarray, world: World, robot_radius: float,
               v_max: float, w_max: float) -> np.ndarray:
        """Normalised action in ``[-1, 1]^2`` (see ``NavEnv`` action mapping)."""
        c = self.cfg
        f = self.force(pose[:2], goal, world, robot_radius)
        fn = float(np.linalg.norm(f))
        if fn < 1e-9:
            return np.array([-1.0, 0.0])
        err = wrap_angle(np.arctan2(f[1], f[0]) - pose[2])
        w = np.clip(c.k_omega * err, -w_max, w_max)
        v = v_max * min(fn / c.f_sat, 1.0) * max(np.cos(err), 0.0)
        return np.array([2.0 * v / v_max - 1.0, w / w_max])
