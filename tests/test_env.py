import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rlsilapf.config import Config, EnvConfig
from rlsilapf.envs.nav_env import APFPriorWrapper, NavEnv, make_env
from rlsilapf.geometry import World


def empty_env(**kw):
    env = NavEnv(EnvConfig(**kw))
    world = World(10.0)
    env.reset(seed=0, options={"world": world, "start": [2.0, 5.0], "goal": [8.0, 5.0]})
    env.pose = np.array([2.0, 5.0, 0.0])
    return env


def test_gymnasium_api_compliance():
    check_env(NavEnv(), skip_render_check=True)


def test_observation_in_bounds_and_shape():
    env = NavEnv()
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)
    for _ in range(20):
        obs, *_ = env.step(env.action_space.sample())
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)


def test_unicycle_kinematics_straight_and_turn():
    env = empty_env()
    c = env.cfg
    env.step(np.array([1.0, 0.0]))  # full speed straight
    np.testing.assert_allclose(env.pose, [2.0 + c.v_max * c.dt, 5.0, 0.0], atol=1e-9)
    env.step(np.array([-1.0, 1.0]))  # stop, turn left at w_max
    np.testing.assert_allclose(env.pose[:2], [2.0 + c.v_max * c.dt, 5.0], atol=1e-9)
    assert env.pose[2] == pytest.approx(c.w_max * c.dt)


def test_action_mapping_half_speed():
    env = empty_env()
    env.step(np.array([0.0, 0.0]))
    assert env.pose[0] == pytest.approx(2.0 + 0.5 * env.cfg.v_max * env.cfg.dt)
    assert env.path_length == pytest.approx(0.5 * env.cfg.v_max * env.cfg.dt)


def test_actions_are_clipped():
    env = empty_env()
    env.step(np.array([5.0, 0.0]))
    assert env.pose[0] == pytest.approx(2.0 + env.cfg.v_max * env.cfg.dt)


def test_seeding_is_deterministic():
    a, b = NavEnv(), NavEnv()
    oa, _ = a.reset(seed=123)
    ob, _ = b.reset(seed=123)
    np.testing.assert_array_equal(oa, ob)
    np.testing.assert_array_equal(a.world.circles, b.world.circles)
    np.testing.assert_array_equal(a.world.rects, b.world.rects)
    act = np.array([0.3, -0.2])
    for _ in range(10):
        ra = a.step(act)
        rb = b.step(act)
        np.testing.assert_array_equal(ra[0], rb[0])
        assert ra[1] == rb[1]


def test_collision_terminates_with_penalty():
    env = NavEnv()
    world = World(10.0, circles=[[3.0, 5.0, 0.5]])
    env.reset(seed=0, options={"world": world, "start": [2.0, 5.0], "goal": [8.0, 5.0]})
    env.pose = np.array([2.0, 5.0, 0.0])
    env.prev_dist = env._goal_dist()
    term = False
    for _ in range(10):
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0]))
        if term:
            break
    assert term and info["is_collision"] and not info["is_success"]
    assert r < -env.cfg.collision_penalty + 1.0


def test_wall_collision():
    env = empty_env()
    env.pose = np.array([0.4, 5.0, np.pi])
    _, _, term, _, info = env.step(np.array([1.0, 0.0]))
    assert term and info["is_collision"]


def test_success_and_reward():
    env = empty_env()
    env.goal = np.array([2.3, 5.0])
    env.prev_dist = env._goal_dist()
    _, r, term, _, info = env.step(np.array([1.0, 0.0]))
    assert term and info["is_success"]
    assert r == pytest.approx(env.cfg.progress_coef * 0.2 - env.cfg.step_penalty + env.cfg.success_reward)


def test_timeout_truncates():
    env = empty_env(max_steps=5)
    for i in range(5):
        _, _, term, trunc, info = env.step(np.array([-1.0, 1.0]))  # spin in place
    assert trunc and not term and info["is_timeout"]
    assert not info["is_success"] and not info["is_collision"]


def test_lidar_ranges_known_geometry():
    env = empty_env()
    env.world = World(10.0, circles=[[4.0, 5.0, 0.5]])
    ranges = env.lidar()
    ahead = ranges[env.cfg.n_rays // 2]  # ray straight ahead
    assert ahead == pytest.approx(1.5, abs=1e-6)
    behind = ranges[0]  # pointing -x towards the wall at x=0, 2 m away
    assert behind == pytest.approx(2.0, abs=1e-6)


def test_raycast_rect_and_range_cap():
    w = World(10.0, rects=[[5.0, 5.0, 0.5, 0.5]])
    r = w.raycast(np.array([2.0, 5.0]), np.array([0.0, np.pi / 2]), max_range=4.0)
    assert r[0] == pytest.approx(2.5)
    assert r[1] == pytest.approx(4.0)  # wall at 5 m capped by max range


def test_signed_distance_rect_inside_and_outside():
    w = World(10.0, rects=[[5.0, 5.0, 1.0, 0.5]])
    d, n = w.distances_and_normals(np.array([7.0, 5.0]))
    assert d[0] == pytest.approx(1.0)
    np.testing.assert_allclose(n[0], [1.0, 0.0])
    d, _ = w.distances_and_normals(np.array([5.0, 5.2]))
    assert d[0] == pytest.approx(-0.3)


@pytest.mark.parametrize("mode", ["random", "trap"])
def test_generated_maps_are_valid(mode):
    env = NavEnv(EnvConfig(map_mode=mode))
    for s in range(10):
        env.reset(seed=s)
        r = env.cfg.robot_radius
        assert env.world.min_distance(env.start) > r
        assert env.world.min_distance(env.goal) > r
        assert np.linalg.norm(env.goal - env.start) >= env.cfg.min_start_goal_dist
        assert env.world.reachable(env.start, env.goal, r)


def test_residual_wrapper_adds_prior():
    cfg = Config(residual_apf=True)
    env = make_env(cfg)
    assert isinstance(env, APFPriorWrapper) and env.residual
    obs, _ = env.reset(seed=0)
    assert obs.shape[0] == cfg.env.n_rays + 7
    prior = env.unwrapped.apf_action()
    np.testing.assert_allclose(obs[-2:], prior, atol=1e-6)
    # a zero residual reproduces the APF controller exactly
    ref = NavEnv(cfg.env, cfg.apf)
    ref.reset(seed=0)
    for _ in range(5):
        o1, *_ = env.step(np.zeros(2))
        o2, *_ = ref.step(ref.apf_action())
        np.testing.assert_allclose(o1[:-2], o2, atol=1e-6)


def test_apf_shaping_changes_reward_near_obstacles():
    world = World(10.0, circles=[[3.5, 5.0, 0.5]])
    rs = []
    for shaping in (False, True):
        env = NavEnv(EnvConfig(apf_shaping=shaping))
        env.reset(seed=0, options={"world": world, "start": [2.0, 5.0], "goal": [8.0, 6.0]})
        env.pose = np.array([2.0, 5.0, 0.0])
        env.prev_dist, env.prev_phi = env._goal_dist(), env._shaping_potential()
        rs.append(env.step(np.array([1.0, 0.0]))[1])
    assert rs[1] < rs[0]  # moving towards the obstacle is penalised by the shaping term


def test_apf_obs_wrapper_executes_policy_action_directly():
    cfg = Config(apf_obs=True)
    env = make_env(cfg)
    assert isinstance(env, APFPriorWrapper) and not env.residual
    obs, _ = env.reset(seed=0)
    np.testing.assert_allclose(obs[-2:], env.unwrapped.apf_action(), atol=1e-6)
    ref = NavEnv(cfg.env, cfg.apf)
    ref.reset(seed=0)
    a = np.array([0.3, -0.4])
    o1, r1, *_ = env.step(a)
    o2, r2, *_ = ref.step(a)
    np.testing.assert_allclose(o1[:-2], o2, atol=1e-6)
    assert r1 == r2


def test_goal_reached_from_distance_triggers_only_inside_goal_radius():
    env = empty_env()
    env.goal = np.array([2.0 + 0.2 + env.cfg.goal_radius + 0.05, 5.0])  # just outside after one step
    env.prev_dist = env._goal_dist()
    _, _, term, _, info = env.step(np.array([1.0, 0.0]))
    assert not term and not info["is_success"]
    _, _, term, _, info = env.step(np.array([1.0, 0.0]))
    assert term and info["is_success"] and not info["is_collision"]


def test_collision_and_goal_in_same_step_counts_as_collision():
    """Explicit precedence rule: collision wins over goal-reaching within one step."""
    env = NavEnv()
    world = World(10.0, circles=[[2.6, 5.0, 0.2]])  # obstacle right next to the goal
    env.reset(seed=0, options={"world": world, "start": [2.0, 5.0], "goal": [2.3, 5.0]})
    env.pose = np.array([2.0, 5.0, 0.0])
    env.prev_dist = env._goal_dist()
    env.prev_phi = env._shaping_potential()
    assert env.world.min_distance(env.pose[:2]) > env.cfg.robot_radius  # not colliding before the step
    _, r, term, trunc, info = env.step(np.array([1.0, 0.0]))  # ends 0.1 m from goal, 0.2 m from obstacle
    assert env._goal_dist() < env.cfg.goal_radius
    assert term and not trunc
    assert info["is_collision"] and not info["is_success"]
    c = env.cfg
    assert r == pytest.approx(c.progress_coef * 0.2 - c.step_penalty - c.collision_penalty)


def test_trap_generation_calls_reachability_check(monkeypatch):
    calls = []
    orig = World.reachable

    def spy(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(World, "reachable", spy)
    NavEnv(EnvConfig(map_mode="trap")).reset(seed=0)
    assert calls, "trap map generator must check reachability"
    # and its verdict is honoured: an always-unreachable world cannot be generated
    monkeypatch.setattr(World, "reachable", lambda self, *a, **k: False)
    with pytest.raises(RuntimeError):
        NavEnv(EnvConfig(map_mode="trap")).reset(seed=0)
    with pytest.raises(RuntimeError):
        NavEnv(EnvConfig(map_mode="random")).reset(seed=0)
