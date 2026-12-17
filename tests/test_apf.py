import numpy as np
import pytest

from rlsilapf.apf import APF
from rlsilapf.config import APFConfig, EnvConfig
from rlsilapf.envs.nav_env import NavEnv
from rlsilapf.geometry import World

GOAL = np.array([8.0, 5.0])


def num_grad(f, p, h=1e-5):
    g = np.zeros(2)
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        g[i] = (f(p + e) - f(p - e)) / (2 * h)
    return g


def test_attractive_force_points_to_goal_and_is_bounded():
    apf = APF()
    for p in [np.array([1.0, 1.0]), np.array([7.5, 5.2])]:
        f = apf.attractive_force(p, GOAL)
        assert np.dot(f, GOAL - p) > 0
    far = apf.attractive_force(np.array([-100.0, 5.0]), GOAL)
    assert np.linalg.norm(far) == pytest.approx(apf.cfg.k_att * apf.cfg.d_star)  # conic region
    assert np.allclose(apf.attractive_force(GOAL, GOAL), 0.0)


@pytest.mark.parametrize("p", [[1.0, 2.0], [7.0, 4.5], [3.0, 8.0]])
def test_force_is_negative_gradient_of_potential(p):
    apf = APF()
    world = World(10.0, circles=[[4.0, 4.0, 0.6]], rects=[[6.0, 7.0, 0.5, 0.4]])
    p = np.array(p, dtype=float)
    g = num_grad(lambda q: apf.potential(q, GOAL, world, 0.25), p)
    np.testing.assert_allclose(apf.force(p, GOAL, world, 0.25), -g, rtol=1e-4, atol=1e-5)


def test_repulsive_force_points_away_and_vanishes_outside_influence():
    apf = APF(APFConfig(rho0=1.0))
    world = World(10.0, circles=[[5.0, 5.0, 0.5]])
    near = np.array([5.0 + 0.5 + 0.25 + 0.3, 5.0])  # 0.3 m clearance
    f = apf.repulsive_force(near, world, 0.25)
    assert f[0] > 0 and abs(f[1]) < 1e-9
    far = np.array([5.0 + 0.5 + 0.25 + 1.5, 5.0])
    np.testing.assert_allclose(apf.repulsive_force(far, world, 0.25), 0.0)
    assert apf.repulsive_potential(far, world, 0.25) == 0.0


def test_repulsion_grows_as_clearance_shrinks():
    apf = APF()
    world = World(10.0, circles=[[5.0, 5.0, 0.5]])
    mags = [np.linalg.norm(apf.repulsive_force(np.array([5.0 + 0.75 + c, 5.0]), world, 0.25))
            for c in (0.8, 0.4, 0.1)]
    assert mags[0] < mags[1] < mags[2]


def test_apf_controller_reaches_goal_in_free_space():
    env = NavEnv(EnvConfig())
    env.reset(seed=0, options={"world": World(10.0), "start": [2.0, 2.0], "goal": [8.0, 7.0]})
    for _ in range(env.cfg.max_steps):
        *_, term, trunc, info = env.step(env.apf_action())
        if term or trunc:
            break
    assert info["is_success"]


def test_apf_gets_trapped_in_u_shaped_local_minimum():
    """Known APF failure mode: goal behind a U-shaped obstacle facing the robot."""
    env = NavEnv(EnvConfig(map_mode="trap"))
    outcomes = []
    for s in range(5):
        env.reset(seed=s)
        while True:
            *_, term, trunc, info = env.step(env.apf_action())
            if term or trunc:
                break
        outcomes.append(info["is_success"])
    assert sum(outcomes) == 0


def test_total_force_free_space_points_to_goal():
    apf = APF()
    world = World(10.0)  # only far walls
    p = np.array([5.0, 5.0])
    goal = np.array([7.0, 6.0])
    f = apf.force(p, goal, world, 0.25)
    cos = np.dot(f, goal - p) / (np.linalg.norm(f) * np.linalg.norm(goal - p))
    assert cos > 0.999


def test_total_force_near_obstacle_points_away_from_it():
    apf = APF()
    # obstacle right next to the robot, goal far away on the other side of the robot
    world = World(10.0, circles=[[5.0, 5.0, 0.5]])
    p = np.array([5.0 + 0.5 + 0.25 + 0.1, 5.0])  # 0.1 m clearance on the +x side
    goal = np.array([5.0, 9.0])
    f = apf.force(p, goal, world, 0.25)
    assert f[0] > 0  # pushed away (+x) from the obstacle centre
    assert np.dot(apf.repulsive_force(p, world, 0.25), p - np.array([5.0, 5.0])) > 0
