"""Unit tests for Bipartite HetGAT zero-shot cardinality invariance and env identity."""

import math

import pytest

from bastion_gat.config import make_scenario_a_config
from bastion_gat.env import BastionEnv

torch = pytest.importorskip("torch")


def test_hetgat_zero_shot_invariance() -> None:
    from bastion_gat.models.hetgat import BastionGATPolicy, count_trainable_parameters

    policy = BastionGATPolicy(d_h=64, num_heads=4, num_layers=1)
    params = count_trainable_parameters(policy)
    assert 50_000 < params < 200_000

    for m, k in [(3, 60), (6, 60), (4, 90)]:
        u_f = torch.randn(m, 8)
        d_f = torch.randn(k + 1, 6)
        e_a = torch.randn(m, k + 1, 3)
        trust = torch.ones(m)
        mask = torch.ones(k + 1)
        primary, look, speed, *_ = policy.act(u_f, d_f, e_a, trust, mask, ego_idx=0, deterministic=True)
        assert 0 <= primary <= k
        assert look is None or (0 <= look <= k and look != primary)
        assert 10.0 <= speed <= 25.0


def test_env_aoi_identity_holds() -> None:
    cfg = make_scenario_a_config(num_devices=15, seed=7)
    cfg.horizon_s = 600.0
    env = BastionEnv(cfg)
    env.reset(seed=7)

    for _ in range(12):
        ready = env.advance_clock()
        if not ready:
            break
        for m in ready:
            if env.uavs[m].active:
                target = env.bs_index if len(env.uavs[m].buffer) >= 3 else (m * 2) % cfg.num_devices
                env.step_uav(m, target, None, 18.0)

    metrics = env.get_metrics()
    assert math.isclose(metrics["J_AoI"] + metrics["G_AoI"], metrics["C"], rel_tol=1e-6)
