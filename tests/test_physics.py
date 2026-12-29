"""Unit tests for channel, outage, propulsion power, and AoI identities."""

import math

import numpy as np

from bastion_gat.config import ChannelConfig, PropulsionConfig
from bastion_gat.physics import (
    achievable_throughput_bps,
    fit_linear_throughput,
    max_endurance_speed,
    max_range_speed,
    outage_probability,
    propulsion_power,
    theoretical_aoi_bound,
)


def test_outage_reliability_radius() -> None:
    ch = ChannelConfig()
    p_out = outage_probability(ch.r_max_safe_m, is_bs_link=False, channel=ch)
    assert p_out < ch.outage_limit
    assert abs(p_out - 0.0333) < 0.005


def test_linear_throughput_fit() -> None:
    ch = ChannelConfig()
    g0, g1, r2 = fit_linear_throughput(ch)
    assert r2 > 0.99
    assert g0 < 0.0
    r0 = achievable_throughput_bps(0.0, False, ch) / 1e6
    rs = achievable_throughput_bps(ch.r_max_safe_m, False, ch) / 1e6
    assert abs(r0 - 9.24) < 0.15
    assert abs(rs - 7.48) < 0.15


def test_propulsion_extrema() -> None:
    pr = PropulsionConfig()
    v_me, p_me = max_endurance_speed(pr)
    v_mr, _ = max_range_speed(pr)
    assert abs(v_me - 10.2) < 0.3
    assert abs(p_me - 126.0) < 2.0
    assert abs(v_mr - 18.3) < 0.3
    assert propulsion_power(0.0, pr) == pr.p_b + pr.p_i


def test_aoi_upper_bound() -> None:
    weights = np.array([5.5] * 30)
    init_aois = np.array([50.0] * 30)
    c_val = theoretical_aoi_bound(weights, init_aois, 3000.0)
    assert math.isclose(c_val / 1e7, 76.725, rel_tol=1e-3)
