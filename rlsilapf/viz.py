"""Matplotlib drawing helpers shared by the env renderer and the scripts."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, Rectangle

from .geometry import World


def draw_world(ax, world: World, start=None, goal=None, goal_radius: float = 0.4):
    s = world.size
    ax.add_patch(Rectangle((0, 0), s, s, fill=False, lw=2, ec="k"))
    for cx, cy, r in world.circles:
        ax.add_patch(Circle((cx, cy), r, fc="0.45", ec="k"))
    for cx, cy, hw, hh in world.rects:
        ax.add_patch(Rectangle((cx - hw, cy - hh), 2 * hw, 2 * hh, fc="0.45", ec="k"))
    if start is not None:
        ax.plot(*start, "bs", ms=8, zorder=5)
    if goal is not None:
        ax.add_patch(Circle(tuple(goal), goal_radius, fc="none", ec="g", ls="--"))
        ax.plot(*goal, "g*", ms=14, zorder=5)
    ax.set_xlim(-0.2, s + 0.2)
    ax.set_ylim(-0.2, s + 0.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_episode(ax, world, start, goal, traj, robot_radius=0.25, lidar=None, color="tab:blue",
                 label=None, goal_radius=0.4):
    draw_world(ax, world, start, goal, goal_radius)
    traj = np.asarray(traj)
    if len(traj):
        ax.plot(traj[:, 0], traj[:, 1], "-", color=color, lw=2, label=label)
        x, y, th = traj[-1]
        ax.add_patch(Circle((x, y), robot_radius, fc=color, ec="k", alpha=0.8, zorder=6))
        ax.plot([x, x + robot_radius * 1.6 * np.cos(th)], [y, y + robot_radius * 1.6 * np.sin(th)], "k-", lw=2,
                zorder=7)
    if lidar is not None:
        pose, rel_angles, ranges = lidar
        ang = pose[2] + rel_angles
        ends = pose[:2] + ranges[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
        for e in ends:
            ax.plot([pose[0], e[0]], [pose[1], e[1]], "r-", lw=0.5, alpha=0.5)


def apf_field(ax, world: World, goal, apf, robot_radius=0.25, n=25):
    """Quiver plot of the normalised APF force field."""
    xs = np.linspace(0.3, world.size - 0.3, n)
    X, Y = np.meshgrid(xs, xs)
    U = np.zeros_like(X)
    V = np.zeros_like(Y)
    for i in range(n):
        for j in range(n):
            p = np.array([X[i, j], Y[i, j]])
            if world.min_distance(p) < robot_radius:
                continue
            f = apf.force(p, goal, world, robot_radius)
            f = f / (np.linalg.norm(f) + 1e-9)
            U[i, j], V[i, j] = f
    ax.quiver(X, Y, U, V, color="tab:orange", alpha=0.6, scale=35, width=0.003)
