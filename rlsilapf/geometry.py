"""2D geometry utilities: obstacle world, signed distances, ray casting, reachability.

Obstacles are stored as numpy arrays so that distance queries and lidar ray casting
are fully vectorised:

* circles: ``(N, 3)`` array of ``(cx, cy, r)``
* rects:   ``(M, 4)`` array of axis-aligned boxes ``(cx, cy, half_w, half_h)``

The arena is the square ``[0, size] x [0, size]``; its four walls are treated as
obstacles as well.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class World:
    size: float = 10.0
    circles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    rects: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))

    def __post_init__(self) -> None:
        self.circles = np.asarray(self.circles, dtype=np.float64).reshape(-1, 3)
        self.rects = np.asarray(self.rects, dtype=np.float64).reshape(-1, 4)

    # ------------------------------------------------------------------ distances
    def distances_and_normals(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance from point ``p`` to every obstacle (circles, rects, 4 walls).

        Returns ``(d, n)`` where ``d`` has shape ``(K,)`` and ``n`` has shape ``(K, 2)``
        holding the unit gradient of the distance field (pointing away from the
        obstacle). Negative distance means ``p`` is inside the obstacle.
        """
        p = np.asarray(p, dtype=np.float64)
        key = (float(p[0]), float(p[1]))
        cache = self.__dict__.get("_dn_cache")
        if cache is not None and cache[0] == key:
            return cache[1]
        ds, ns = [], []
        if len(self.circles):
            diff = p - self.circles[:, :2]
            norm = np.linalg.norm(diff, axis=1)
            ds.append(norm - self.circles[:, 2])
            safe = np.where(norm > 1e-9, norm, 1.0)[:, None]
            n = np.where(norm[:, None] > 1e-9, diff / safe, np.array([1.0, 0.0]))
            ns.append(n)
        if len(self.rects):
            c, h = self.rects[:, :2], self.rects[:, 2:4]
            rel = p - c
            q = np.abs(rel) - h
            outside_vec = np.maximum(q, 0.0)
            outside = np.linalg.norm(outside_vec, axis=1)
            inside = np.minimum(q.max(axis=1), 0.0)
            ds.append(outside + inside)
            sgn = np.where(rel >= 0, 1.0, -1.0)
            # outside: gradient is the normalised clamped offset
            n_out = sgn * outside_vec / np.where(outside > 1e-12, outside, 1.0)[:, None]
            # inside (or on boundary): gradient along the axis of largest q
            ax = np.argmax(q, axis=1)
            n_in = np.zeros_like(rel)
            n_in[np.arange(len(rel)), ax] = sgn[np.arange(len(rel)), ax]
            ns.append(np.where((outside > 1e-12)[:, None], n_out, n_in))
        s = self.size
        ds.append(np.array([p[0], s - p[0], p[1], s - p[1]]))
        ns.append(np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]))
        out = (np.concatenate(ds), np.concatenate(ns, axis=0))
        self._dn_cache = (key, out)  # env queries the same point several times per step
        return out

    def min_distance(self, p: np.ndarray) -> float:
        return float(self.distances_and_normals(p)[0].min())

    def sdf_points(self, pts: np.ndarray) -> np.ndarray:
        """Minimum signed distance for a batch of points ``(K, 2) -> (K,)``."""
        pts = np.asarray(pts, dtype=np.float64)
        s = self.size
        d = np.minimum.reduce([pts[:, 0], s - pts[:, 0], pts[:, 1], s - pts[:, 1]])
        if len(self.circles):
            dc = np.linalg.norm(pts[:, None, :] - self.circles[None, :, :2], axis=2) - self.circles[None, :, 2]
            d = np.minimum(d, dc.min(axis=1))
        if len(self.rects):
            q = np.abs(pts[:, None, :] - self.rects[None, :, :2]) - self.rects[None, :, 2:4]
            dr = np.linalg.norm(np.maximum(q, 0.0), axis=2) + np.minimum(q.max(axis=2), 0.0)
            d = np.minimum(d, dr.min(axis=1))
        return d

    # ------------------------------------------------------------------ ray casting
    def raycast(self, origin: np.ndarray, angles: np.ndarray, max_range: float) -> np.ndarray:
        """Distance along each ray (world-frame ``angles``) to the first hit, capped at ``max_range``."""
        o = np.asarray(origin, dtype=np.float64)
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (R, 2)
        best = np.full(len(angles), np.inf)

        if len(self.circles):
            oc = o - self.circles[:, :2]  # (N, 2)
            b = d @ oc.T  # (R, N)
            cterm = (oc**2).sum(axis=1) - self.circles[:, 2] ** 2  # (N,)
            disc = b**2 - cterm
            with np.errstate(invalid="ignore"):
                sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
            t1 = -b - sq
            t = np.where(t1 >= 0, t1, np.inf)
            t = np.where(cterm[None, :] < 0, 0.0, t)  # origin inside circle
            t = np.where(np.isnan(t), np.inf, t)
            best = np.minimum(best, t.min(axis=1))

        if len(self.rects):
            lo = self.rects[:, :2] - self.rects[:, 2:4]  # (M, 2)
            hi = self.rects[:, :2] + self.rects[:, 2:4]
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / d  # (R, 2)
                ta = (lo[None] - o) * inv[:, None, :]  # (R, M, 2)
                tb = (hi[None] - o) * inv[:, None, :]
            # handle rays parallel to an axis: nan arises from 0 * inf
            tmin = np.fmin(ta, tb)
            tmax = np.fmax(ta, tb)
            par = d[:, None, :] == 0.0
            inside_slab = (o >= lo[None]) & (o <= hi[None])
            tmin = np.where(par, np.where(inside_slab, -np.inf, np.inf), tmin)
            tmax = np.where(par, np.where(inside_slab, np.inf, -np.inf), tmax)
            t_near = tmin.max(axis=2)
            t_far = tmax.min(axis=2)
            hit = (t_near <= t_far) & (t_far >= 0)
            t = np.where(hit, np.maximum(t_near, 0.0), np.inf)
            best = np.minimum(best, t.min(axis=1))

        s = self.size
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(d[:, 0] > 0, (s - o[0]) / d[:, 0], np.where(d[:, 0] < 0, -o[0] / d[:, 0], np.inf))
            ty = np.where(d[:, 1] > 0, (s - o[1]) / d[:, 1], np.where(d[:, 1] < 0, -o[1] / d[:, 1], np.inf))
        best = np.minimum(best, np.minimum(tx, ty))
        return np.clip(best, 0.0, max_range)

    # ------------------------------------------------------------------ planning helpers
    def reachable(self, start: np.ndarray, goal: np.ndarray, clearance: float, res: float = 0.1) -> bool:
        """Grid flood-fill check that ``goal`` is reachable from ``start`` for a disc of radius ``clearance``."""
        n = int(np.ceil(self.size / res))
        xs = (np.arange(n) + 0.5) * res
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        free = (self.sdf_points(np.stack([gx.ravel(), gy.ravel()], 1)) > clearance).reshape(n, n)

        def cell(p):
            return tuple(np.clip((np.asarray(p) / res).astype(int), 0, n - 1))

        si, gi = cell(start), cell(goal)
        if not free[si] or not free[gi]:
            return False
        reach = np.zeros_like(free)
        reach[si] = True
        while True:
            grown = reach.copy()
            grown[1:, :] |= reach[:-1, :]
            grown[:-1, :] |= reach[1:, :]
            grown[:, 1:] |= reach[:, :-1]
            grown[:, :-1] |= reach[:, 1:]
            grown &= free
            if grown[gi]:
                return True
            if (grown == reach).all():
                return False
            reach = grown


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
