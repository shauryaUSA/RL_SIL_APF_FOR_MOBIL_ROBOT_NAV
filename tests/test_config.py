from pathlib import Path

from rlsilapf.config import load_config

CFG = Path(__file__).resolve().parents[1] / "configs"


def test_ablation_configs_toggle_components():
    # (sil, apf_obs, residual, shaping, apf demos)
    expect = {"ppo": (False, False, False, False, 0), "ppo_sil": (True, False, False, False, 0),
              "ppo_apf": (False, True, False, True, 0), "ppo_sil_apf": (True, True, False, True, 200),
              "ppo_apf_residual": (False, False, True, True, 0),
              "ppo_sil_apf_residual": (True, False, True, True, 0)}
    for name, flags in expect.items():
        cfg = load_config(CFG / f"{name}.yaml")
        assert cfg.name == name
        assert (cfg.sil.enabled, cfg.apf_obs, cfg.residual_apf, cfg.env.apf_shaping,
                cfg.sil.apf_demo_episodes) == flags


def test_cli_overrides():
    cfg = load_config(CFG / "ppo.yaml", ["total_steps=1000", "ppo.lr=1e-4", "sil.enabled=true"])
    assert cfg.total_steps == 1000 and cfg.ppo.lr == 1e-4 and cfg.sil.enabled


def test_training_and_eval_seeds_are_disjoint():
    import pytest

    from rlsilapf.evaluate import eval_suite, is_eval_seed
    from rlsilapf.train import train_reset_seed

    suite_seeds = {s for s, _ in eval_suite(500, 500)}
    assert len(suite_seeds) == 1000
    train_seeds = {train_reset_seed(cs, k) for cs in range(10) for k in list(range(64)) + list(range(5000, 5500))}
    assert not (suite_seeds & train_seeds)
    assert not any(is_eval_seed(s) for s in train_seeds)
    with pytest.raises(AssertionError):
        train_reset_seed(100, 0)  # would land in the eval range


def test_eval_policy_is_deterministic_by_default():
    import numpy as np
    import torch

    from rlsilapf.agents.ppo import ActorCritic
    from rlsilapf.evaluate import rl_policy

    torch.manual_seed(0)
    net = ActorCritic(5, 2, hidden=16, init_log_std=0.5)  # large std: sampling would be obvious
    pol = rl_policy(net)
    obs = np.linspace(-1, 1, 5).astype(np.float32)
    a1, a2 = pol(obs, None), pol(obs, None)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_allclose(a1, net.pi(torch.as_tensor(obs[None])).detach().numpy()[0], atol=1e-6)


def test_global_step_counts_apf_demo_steps(tmp_path):
    import json

    from rlsilapf.train import train

    cfg = load_config(CFG / "ppo_sil_apf.yaml", [
        "total_steps=3000", "ppo.n_envs=2", "ppo.n_steps=64", "ppo.epochs=1", "ppo.minibatch_size=64",
        "sil.apf_demo_episodes=3", "sil.min_size=10", "env.max_steps=60"])
    train(cfg, tmp_path / "run", verbose=False)
    summ = json.loads((tmp_path / "run" / "train_summary.json").read_text())
    assert summ["demo_steps"] > 0
    n_iters = max(1, (3000 - summ["demo_steps"]) // (2 * 64))
    assert summ["global_step"] == summ["demo_steps"] + n_iters * 2 * 64
