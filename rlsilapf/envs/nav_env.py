"""2D mobile-robot navigation environment (Gymnasium API).

Robot: unicycle / differential drive, state ``(x, y, theta)``.

    x'     = x + v cos(theta) dt
    y'     = y + v sin(theta) dt
    theta' = theta + w dt

Action ``a in [-1, 1]^2``: ``v = (a0 + 1)/2 * v_max`` (forward only), ``w = a1 * w_max``.

Observation (all roughly in ``[-1, 1]``):
    ``n_rays`` lidar ranges / lidar_range (360 deg, robot frame, ray 0 = straight ahead
    is at index n_rays//2), goal distance / arena diagonal, cos and sin of the heading
    error to the goal, previous v / v_max, previous w / w_max.

Reward::

    r = c_p (d_{t-1} - d_t) - c_step
        [+ c_apf (gamma * Phi(s_{t+1}) - Phi(s_t)),  Phi = -min(U_rep, cap)]   (APF shaping)
        - R_col on collision, + R_goal on success

Termination on collision or goal (collision takes precedence when both happen in
the same step); truncation after ``max_steps``.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..apf import APF
from ..config import APFConfig, EnvConfig
from ..geometry import World, wrap_angle


class NavEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(self, cfg: EnvConfig | None = None, apf_cfg: APFConfig | None = None,
                 render_mode: str | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.apf = APF(apf_cfg)
        self.render_mode = render_mode
        n = self.cfg.n_rays
        # ray i at relative angle -pi + 2 pi i / n  => ray n//2 points straight ahead
        self.ray_angles = -np.pi + 2 * np.pi * np.arange(n) / n
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(n + 5,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.world = World(self.cfg.arena_size)
        self.pose = np.zeros(3)
        self.goal = np.zeros(2)
        self.trajectory: list[np.ndarray] = []
        self.map_type = "random"
        self._fig = None

    # ================================================================== map generation
    def _random_obstacles(self, n: int, rng: np.random.Generator) -> tuple[list, list]:
        s = self.cfg.arena_size
        circles, rects = [], []
        for _ in range(n):
            c = rng.uniform(1.0, s - 1.0, size=2)
            if rng.random() < 0.5:
                circles.append([c[0], c[1], rng.uniform(0.3, 0.8)])
            else:
                rects.append([c[0], c[1], rng.uniform(0.2, 0.9), rng.uniform(0.2, 0.9)])
        return circles, rects

    def _sample_free(self, world: World, rng, clearance: float) -> np.ndarray:
        s = self.cfg.arena_size
        for _ in range(200):
            p = rng.uniform(0.5, s - 0.5, size=2)
            if world.min_distance(p) > clearance:
                return p
        raise RuntimeError("could not sample free position")

    def _generate_random(self, rng):
        c = self.cfg
        clearance = c.robot_radius + 0.3
        for _ in range(100):
            n = int(rng.integers(c.n_obstacles_min, c.n_obstacles_max + 1))
            circles, rects = self._random_obstacles(n, rng)
            world = World(c.arena_size, circles, rects)
            try:
                start = self._sample_free(world, rng, clearance)
                for _ in range(50):
                    goal = self._sample_free(world, rng, clearance)
                    if np.linalg.norm(goal - start) >= c.min_start_goal_dist:
                        break
                else:
                    continue
            except RuntimeError:
                continue
            if world.reachable(start, goal, c.robot_radius + 0.05):
                return world, start, goal
        raise RuntimeError("failed to generate a solvable random map")

    def _generate_trap(self, rng):
        """U-shaped cup whose opening faces the start and whose back wall hides the goal.

        Following the straight line to the goal leads the robot into the cup, a
        classic APF local minimum.
        """
        c = self.cfg
        s = c.arena_size
        m = s / 2
        for _ in range(100):
            gy = m + rng.uniform(-1.0, 1.0)
            start = np.array([1.2 + rng.uniform(0, 0.8), gy + rng.uniform(-1.5, 1.5)])
            goal = np.array([8.6 + rng.uniform(-0.3, 0.3), gy + rng.uniform(-0.3, 0.3)])
            back_x = goal[0] - 1.1 - rng.uniform(0, 0.4)
            half_w = 1.2 + rng.uniform(0, 0.5)  # cup half-width
            depth = 1.8 + rng.uniform(0, 0.8)
            t = 0.15
            rects = [
                [back_x, gy, t, half_w + t],
                [back_x - depth / 2, gy + half_w, depth / 2, t],
                [back_x - depth / 2, gy - half_w, depth / 2, t],
            ]
            circles = []
            # a few small distractor obstacles away from the cup
            for _ in range(int(rng.integers(0, 3))):
                p = rng.uniform(1.0, s - 1.0, size=2)
                circles.append([p[0], p[1], rng.uniform(0.25, 0.5)])
            # random rotation by k * 90 degrees about the arena centre
            k = int(rng.integers(0, 4))
            start, goal = _rot90(start, k, m), _rot90(goal, k, m)
            rects = [_rot90_rect(r, k, m) for r in rects]
            circles = [list(_rot90(np.array(ci[:2]), k, m)) + [ci[2]] for ci in circles]
            world = World(s, circles, rects)
            clearance = c.robot_radius + 0.3
            if world.min_distance(start) <= clearance or world.min_distance(goal) <= clearance:
                continue
            if np.linalg.norm(goal - start) < c.min_start_goal_dist:
                continue
            if world.reachable(start, goal, c.robot_radius + 0.05):
                return world, start, goal
        raise RuntimeError("failed to generate a trap map")

    # ================================================================== gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        if "world" in options:
            self.world = options["world"]
            start, goal = np.asarray(options["start"], float), np.asarray(options["goal"], float)
            self.map_type = options.get("map_type", "custom")
        else:
            mode = options.get("map_mode", self.cfg.map_mode)
            if mode == "mixed":
                mode = "trap" if rng.random() < self.cfg.trap_prob else "random"
            self.map_type = mode
            self.world, start, goal = self._generate_trap(rng) if mode == "trap" else self._generate_random(rng)
        heading = np.arctan2(goal[1] - start[1], goal[0] - start[0]) + rng.uniform(-np.pi / 2, np.pi / 2)
        self.pose = np.array([start[0], start[1], wrap_angle(heading)])
        self.start = start.copy()
        self.goal = goal.copy()
        self.steps = 0
        self.path_length = 0.0
        self.last_vw = np.zeros(2)
        self.prev_dist = self._goal_dist()
        self.prev_phi = self._shaping_potential()
        self.trajectory = [self.pose.copy()]
        return self._obs(), self._info()

    def step(self, action):
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        v = 0.5 * (a[0] + 1.0) * c.v_max
        w = a[1] * c.w_max
        x, y, th = self.pose
        nx, ny = x + v * np.cos(th) * c.dt, y + v * np.sin(th) * c.dt
        self.pose = np.array([nx, ny, wrap_angle(th + w * c.dt)])
        self.path_length += v * c.dt
        self.last_vw = np.array([v / c.v_max, w / c.w_max])
        self.steps += 1
        self.trajectory.append(self.pose.copy())

        d = self._goal_dist()
        collided = self.world.min_distance(self.pose[:2]) < c.robot_radius
        reached = d < c.goal_radius

        reward = c.progress_coef * (self.prev_dist - d) - c.step_penalty
        phi = self._shaping_potential()
        if c.apf_shaping:
            reward += c.apf_shaping_coef * (c.shaping_gamma * phi - self.prev_phi)
        self.prev_dist, self.prev_phi = d, phi

        # Outcome precedence: if the robot collides and enters the goal region in the
        # same step, the step counts as a COLLISION (penalty, no success reward,
        # is_success=False). A goal reached by driving through an obstacle is not a success.
        terminated = False
        if collided:
            reward -= c.collision_penalty
            terminated = True
        elif reached:
            reward += c.success_reward
            terminated = True
        truncated = (not terminated) and self.steps >= c.max_steps
        info = self._info()
        info.update(is_success=bool(reached and not collided), is_collision=bool(collided),
                    is_timeout=bool(truncated))
        return self._obs(), float(reward), terminated, truncated, info

    # ================================================================== helpers
    def _goal_dist(self) -> float:
        return float(np.linalg.norm(self.goal - self.pose[:2]))

    def _shaping_potential(self) -> float:
        u = self.apf.repulsive_potential(self.pose[:2], self.world, self.cfg.robot_radius)
        return -min(u, self.apf.cfg.u_rep_cap)

    def lidar(self) -> np.ndarray:
        return self.world.raycast(self.pose[:2], self.pose[2] + self.ray_angles, self.cfg.lidar_range)

    def _obs(self) -> np.ndarray:
        c = self.cfg
        ranges = self.lidar() / c.lidar_range
        dg = self.goal - self.pose[:2]
        err = wrap_angle(np.arctan2(dg[1], dg[0]) - self.pose[2])
        diag = c.arena_size * np.sqrt(2)
        extra = [min(np.linalg.norm(dg) / diag, 1.0), np.cos(err), np.sin(err), *self.last_vw]
        return np.concatenate([ranges, extra]).astype(np.float32)

    def _info(self) -> dict:
        return {"path_length": self.path_length, "steps": self.steps, "map_type": self.map_type}

    def apf_action(self) -> np.ndarray:
        c = self.cfg
        return self.apf.action(self.pose, self.goal, self.world, c.robot_radius, c.v_max, c.w_max)

    # ================================================================== rendering
    def render(self):
        from ..viz import draw_episode

        import matplotlib.pyplot as plt

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(5, 5))
        self._ax.clear()
        draw_episode(self._ax, self.world, self.start, self.goal, np.array(self.trajectory),
                     robot_radius=self.cfg.robot_radius, lidar=(self.pose, self.ray_angles, self.lidar()))
        self._fig.canvas.draw()
        if self.render_mode == "human":
            plt.pause(1.0 / self.metadata["render_fps"])
            return None
        buf = np.asarray(self._fig.canvas.buffer_rgba())
        return buf[..., :3].copy()

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
            self._fig = None


def _rot90(p: np.ndarray, k: int, m: float) -> np.ndarray:
    q = np.asarray(p, dtype=np.float64) - m
    for _ in range(k):
        q = np.array([-q[1], q[0]])
    return q + m


def _rot90_rect(r, k, m):
    cx, cy = _rot90(np.array(r[:2]), k, m)
    hw, hh = (r[2], r[3]) if k % 2 == 0 else (r[3], r[2])
    return [cx, cy, hw, hh]


class APFPriorWrapper(gym.Wrapper):
    """Expose the APF action ``a_apf(s)`` to the policy.

    * ``residual=False`` (*APF-informed* policy): ``a_apf(s)`` is appended to the
      observation; the policy's action is executed directly.
    * ``residual=True`` (*residual* policy): additionally
      ``a_env = clip(a_apf(s) + scale * a_rl, -1, 1)``, so a zero output reproduces APF.
    """

    def __init__(self, env: NavEnv, residual: bool = False, scale: float = 1.0):
        super().__init__(env)
        self.residual = residual
        self.scale = scale
        lo = np.concatenate([env.observation_space.low, [-1.0, -1.0]]).astype(np.float32)
        hi = np.concatenate([env.observation_space.high, [1.0, 1.0]]).astype(np.float32)
        self.observation_space = spaces.Box(lo, hi, dtype=np.float32)
        self._prior = np.zeros(2)

    @property
    def prior(self) -> np.ndarray:
        return self._prior

    def _aug(self, obs):
        self._prior = self.env.unwrapped.apf_action()
        return np.concatenate([obs, self._prior]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._aug(obs), info

    def step(self, action):
        a = np.asarray(action, dtype=np.float64)
        if self.residual:
            a = np.clip(self._prior + self.scale * a, -1.0, 1.0)
        obs, r, term, trunc, info = self.env.step(a)
        return self._aug(obs), r, term, trunc, info


def APFResidualWrapper(env: NavEnv, scale: float = 1.0) -> APFPriorWrapper:  # noqa: N802
    return APFPriorWrapper(env, residual=True, scale=scale)


def make_env(cfg, render_mode=None) -> gym.Env:
    """Build the (possibly wrapped) environment from a full :class:`Config`."""
    env = NavEnv(cfg.env, cfg.apf, render_mode=render_mode)
    if cfg.residual_apf or cfg.apf_obs:
        env = APFPriorWrapper(env, residual=cfg.residual_apf, scale=cfg.residual_scale)
    return env
