import numpy as np
import pytest
import torch

from rlsilapf.agents.ppo import compute_gae
from rlsilapf.agents.sil import SILBuffer, discounted_returns, sil_loss


def test_discounted_returns():
    np.testing.assert_allclose(discounted_returns([1.0, 0.0, 2.0], 0.5), [1.5, 1.0, 2.0])
    assert len(discounted_returns([], 0.9)) == 0


def make_buf(cap=10):
    return SILBuffer(cap, obs_dim=3, act_dim=2, gamma=1.0, alpha=1.0, rng=np.random.default_rng(0))


def test_add_episode_stores_returns():
    buf = make_buf()
    buf.add_episode(np.ones((3, 3)), np.zeros((3, 2)), [1.0, 1.0, 1.0])
    assert len(buf) == 3
    np.testing.assert_allclose(buf.ret[:3], [3.0, 2.0, 1.0])


def test_add_episode_uses_discount():
    buf = SILBuffer(10, obs_dim=3, act_dim=2, gamma=0.9, rng=np.random.default_rng(0))
    buf.add_episode(np.ones((3, 3)), np.zeros((3, 2)), [1.0, 0.0, 2.0])
    np.testing.assert_allclose(buf.ret[:3], [1.0 + 0.81 * 2.0, 0.9 * 2.0, 2.0], rtol=1e-6)


def test_buffer_wraps_around_fifo():
    buf = make_buf(cap=5)
    buf.add_episode(np.zeros((4, 3)), np.zeros((4, 2)), [0.0] * 4)
    buf.add_episode(np.ones((3, 3)), np.ones((3, 2)), [1.0] * 3)
    assert len(buf) == 5
    assert buf.ptr == 2
    # oldest two transitions overwritten by the second episode's tail
    np.testing.assert_allclose(buf.ret[[4, 0, 1]], [3.0, 2.0, 1.0])
    big = make_buf(cap=5)
    big.add_episode(np.zeros((8, 3)), np.zeros((8, 2)), [1.0] * 8)
    assert len(big) == 5
    np.testing.assert_allclose(sorted(big.ret), [1, 2, 3, 4, 5])


def test_prioritised_sampling_prefers_high_advantage():
    buf = make_buf()
    buf.add_episode(np.zeros((10, 3)), np.zeros((10, 2)), [0.0] * 10)
    pr = np.zeros(10)
    pr[7] = 5.0
    buf.update_priorities(np.arange(10), pr)
    idx, *_ = buf.sample(200)
    assert (idx == 7).mean() > 0.95


def test_sil_loss_only_learns_where_return_exceeds_value():
    logp = torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
    value = torch.tensor([0.0, 5.0, 1.0], requires_grad=True)
    ret = torch.tensor([2.0, 1.0, 1.0])
    loss, pol, val, clipped = sil_loss(logp, value, ret, value_coef=0.5)
    np.testing.assert_allclose(clipped.numpy(), [2.0, 0.0, 0.0])
    loss.backward()
    # only sample 0 (R > V) has non-zero gradients
    np.testing.assert_allclose(logp.grad.numpy(), [-2.0 / 3, 0.0, 0.0], atol=1e-6)
    assert value.grad[1] == 0 and value.grad[2] == 0
    assert value.grad[0] < 0  # pushes V up towards R
    assert pol.item() == pytest.approx(2.0 / 3)
    assert val.item() == pytest.approx(0.5 * 4 / 3)


def test_sil_loss_zero_when_all_returns_below_value():
    loss, *_ = sil_loss(torch.zeros(4), torch.ones(4) * 3, torch.zeros(4), 0.01)
    assert loss.item() == 0.0


def test_gae_matches_monte_carlo_when_lambda_one():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(6, 1))
    v = rng.normal(size=(6, 1))
    dones = np.zeros((6, 1))
    dones[2] = 1.0
    adv, ret = compute_gae(r, v, dones, np.array([0.0]), gamma=0.9, lam=1.0)
    mc = np.concatenate([discounted_returns(r[:3, 0], 0.9), discounted_returns(r[3:, 0], 0.9)])
    np.testing.assert_allclose(ret[:, 0], mc, atol=1e-9)


def test_sil_loss_positive_when_return_exceeds_value():
    logp = torch.tensor([-1.0, -0.3])
    loss, pol, val, clipped = sil_loss(logp, torch.zeros(2), torch.tensor([2.0, 1.0]), value_coef=0.01)
    assert loss.item() > 0 and pol.item() > 0 and val.item() > 0
    assert torch.all(clipped > 0)


def test_sil_loss_zero_when_return_equals_value():
    loss, pol, val, clipped = sil_loss(torch.tensor([-1.0]), torch.tensor([2.0]), torch.tensor([2.0]), 0.01)
    assert loss.item() == 0.0 and clipped.item() == 0.0


def test_agent_sil_update_changes_policy_towards_good_actions():
    """End-to-end: SIL on a buffer of high-return transitions moves the policy mean toward the stored action."""
    from rlsilapf.agents.ppo import PPOAgent
    from rlsilapf.config import PPOConfig, SILConfig

    torch.manual_seed(0)
    agent = PPOAgent(3, 2, PPOConfig(), SILConfig(enabled=True, min_size=1, batch_size=64, n_updates=50, lr=1e-2))
    obs = np.zeros((64, 3), np.float32)
    act = np.tile(np.array([[0.8, -0.6]], np.float32), (64, 1))
    agent.sil_buffer.add_episode(obs, act, [1.0] * 64)
    before = agent.net.pi(torch.zeros(1, 3)).detach().numpy()[0]
    prio_before = agent.sil_buffer.prio[:64].copy()
    stats = agent.sil_update()
    after = agent.net.pi(torch.zeros(1, 3)).detach().numpy()[0]
    # priorities of sampled transitions were refreshed with (R - V)+ (initial value is max_prio = 1.0)
    assert not np.allclose(agent.sil_buffer.prio[:64], prio_before)
    assert stats["sil_frac_pos"] > 0
    assert np.linalg.norm(after - act[0]) < np.linalg.norm(before - act[0]) - 0.3
