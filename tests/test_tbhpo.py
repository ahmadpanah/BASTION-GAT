"""Unit tests for closed-form TB-HPO and 1-step HPO."""

import math

from bastion_gat.config import ChannelConfig
from bastion_gat.tbhpo import one_step_hpo, tb_hpo_closed_form


def test_tbhpo_respects_reliability_disk() -> None:
    ch = ChannelConfig()
    target = (1000.0, 1000.0)
    res = tb_hpo_closed_form((200.0, 900.0), target, (1800.0, 1700.0), speed_m_s=20.0, channel=ch)
    dist = math.hypot(res.hover_pos[0] - target[0], res.hover_pos[1] - target[1])
    assert dist <= ch.r_max_safe_m + 1e-6


def test_tbhpo_improves_two_leg_objective_over_one_step() -> None:
    target = (1000.0, 1000.0)
    prev_p = (200.0, 1000.0)
    next_p = (1000.0, 1800.0)
    res_tb = tb_hpo_closed_form(prev_p, target, next_p, speed_m_s=20.0, kappa_look=0.6)
    res_1s = one_step_hpo(prev_p, target, speed_m_s=20.0)
    # TB-HPO evaluates equal or better on the 2-leg lookahead objective
    assert res_tb.objective_s <= res_1s.objective_s + 1e-6
    assert res_tb.radius_m > 0.0
