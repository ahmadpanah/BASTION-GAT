"""Closed-form two-step lookahead Triangle-Bisector HPO (TB-HPO), 1-step HPO,
and numerical SLSQP convex verifier.

Implements Equations (29)-(31) from Section 4.5.3 of the BASTION-GAT paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from bastion_gat.config import ChannelConfig
from bastion_gat.physics import linear_throughput_bps


@dataclass(frozen=True)
class TBHPOResult:
    hover_pos: Tuple[float, float]
    radius_m: float
    unit_dir: Tuple[float, float]
    objective_s: float
    bisector_norm: float


def tb_hpo_objective(
    hover_pos: Tuple[float, float] | np.ndarray,
    prev_pos: Tuple[float, float] | np.ndarray,
    target_pos: Tuple[float, float] | np.ndarray,
    next_pos: Tuple[float, float] | np.ndarray | None,
    speed_m_s: float,
    payload_bits: float = 10.0e6,
    kappa_look: float = 0.6,
    channel: ChannelConfig = ChannelConfig(),
) -> float:
    """Evaluate two-leg TB-HPO objective J_TB(p) (Eq. 29)."""
    px, py = float(hover_pos[0]), float(hover_pos[1])
    d_in = math.hypot(px - float(prev_pos[0]), py - float(prev_pos[1]))
    ell = math.hypot(px - float(target_pos[0]), py - float(target_pos[1]))
    rate = linear_throughput_bps(ell, channel)
    t_in = d_in / max(speed_m_s, 1.0e-6)
    t_hov = payload_bits / max(rate, 1.0)
    t_out = 0.0
    if next_pos is not None and kappa_look > 0.0:
        d_out = math.hypot(float(next_pos[0]) - px, float(next_pos[1]) - py)
        t_out = kappa_look * d_out / max(speed_m_s, 1.0e-6)
    return t_in + t_hov + t_out


def tb_hpo_closed_form(
    prev_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    next_pos: Tuple[float, float] | None,
    speed_m_s: float,
    payload_bits: float = 10.0e6,
    kappa_look: float = 0.6,
    channel: ChannelConfig = ChannelConfig(),
) -> TBHPOResult:
    """O(1) closed-form two-step lookahead TB-HPO (Eq. 30-31)."""
    tx, ty = float(target_pos[0]), float(target_pos[1])
    dx_in = float(prev_pos[0]) - tx
    dy_in = float(prev_pos[1]) - ty
    d_in = math.hypot(dx_in, dy_in)

    if d_in < 1.0e-6:
        # Already hovering directly above target
        return TBHPOResult(
            hover_pos=(tx, ty),
            radius_m=0.0,
            unit_dir=(1.0, 0.0),
            objective_s=tb_hpo_objective(
                (tx, ty), prev_pos, target_pos, next_pos, speed_m_s, payload_bits, kappa_look, channel
            ),
            bisector_norm=0.0,
        )

    u_in_x, u_in_y = dx_in / d_in, dy_in / d_in

    if next_pos is None or kappa_look <= 0.0:
        w_x, w_y = u_in_x, u_in_y
        w_norm = 1.0
        u_star_x, u_star_y = u_in_x, u_in_y
    else:
        dx_out = float(next_pos[0]) - tx
        dy_out = float(next_pos[1]) - ty
        d_out = math.hypot(dx_out, dy_out)
        if d_out < 1.0e-3:
            w_x, w_y = u_in_x, u_in_y
            w_norm = 1.0
            u_star_x, u_star_y = u_in_x, u_in_y
        else:
            u_out_x, u_out_y = dx_out / d_out, dy_out / d_out
            w_x = u_in_x + kappa_look * u_out_x
            w_y = u_in_y + kappa_look * u_out_y
            w_norm = math.hypot(w_x, w_y)
            if w_norm < 1.0e-4:
                u_star_x, u_star_y = u_in_x, u_in_y
            else:
                u_star_x, u_star_y = w_x / w_norm, w_y / w_norm

    # Eq. (31): stationary radius along u*
    g0 = channel.g0_bps_per_m  # negative
    g1 = channel.g1_bps
    denom_w = max(w_norm, 1.0e-4)
    radicand = max((-speed_m_s * payload_bits * g0) / denom_w, 0.0)
    raw_ell = (-g1 + math.sqrt(radicand)) / g0
    ell_star = min(max(raw_ell, 0.0), channel.r_max_safe_m)

    px = tx + ell_star * u_star_x
    py = ty + ell_star * u_star_y
    obj = tb_hpo_objective(
        (px, py), prev_pos, target_pos, next_pos, speed_m_s, payload_bits, kappa_look, channel
    )
    return TBHPOResult(
        hover_pos=(px, py),
        radius_m=ell_star,
        unit_dir=(u_star_x, u_star_y),
        objective_s=obj,
        bisector_norm=w_norm,
    )


def one_step_hpo(
    prev_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    speed_m_s: float,
    payload_bits: float = 10.0e6,
    channel: ChannelConfig = ChannelConfig(),
) -> TBHPOResult:
    """1-step line-segment baseline HPO (AMTP / AsynCoMARL), equivalent to kappa_look = 0."""
    return tb_hpo_closed_form(
        prev_pos=prev_pos,
        target_pos=target_pos,
        next_pos=None,
        speed_m_s=speed_m_s,
        payload_bits=payload_bits,
        kappa_look=0.0,
        channel=channel,
    )


def tb_hpo_slsqp(
    prev_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    next_pos: Tuple[float, float],
    speed_m_s: float,
    payload_bits: float = 10.0e6,
    kappa_look: float = 0.6,
    channel: ChannelConfig = ChannelConfig(),
) -> TBHPOResult:
    """Exact numerical SLSQP solver over reliability disk ||p - q_O|| <= r_max_safe."""
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError("scipy is required for tb_hpo_slsqp verification") from exc

    init = tb_hpo_closed_form(prev_pos, target_pos, next_pos, speed_m_s, payload_bits, kappa_look, channel)
    tx, ty = float(target_pos[0]), float(target_pos[1])
    r_max = channel.r_max_safe_m

    def fun(p: np.ndarray) -> float:
        return tb_hpo_objective(p, prev_pos, target_pos, next_pos, speed_m_s, payload_bits, kappa_look, channel)

    cons = {"type": "ineq", "fun": lambda p: r_max * r_max - ((p[0] - tx) ** 2 + (p[1] - ty) ** 2)}
    res = minimize(fun, np.array(init.hover_pos, dtype=np.float64), method="SLSQP", constraints=[cons], options={"ftol": 1e-12, "maxiter": 500})
    px, py = float(res.x[0]), float(res.x[1])
    rad = math.hypot(px - tx, py - ty)
    if rad > r_max:
        px = tx + (px - tx) * (r_max / rad)
        py = ty + (py - ty) * (r_max / rad)
        rad = r_max
    ux, uy = ((px - tx) / rad, (py - ty) / rad) if rad > 1e-9 else (1.0, 0.0)
    return TBHPOResult(
        hover_pos=(px, py),
        radius_m=rad,
        unit_dir=(ux, uy),
        objective_s=fun(np.array([px, py])),
        bisector_norm=init.bisector_norm,
    )
