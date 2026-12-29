"""Air-to-ground channel, Rayleigh outage, rotary-wing propulsion, and AoI identities.

Implements Equations (1)-(8) from Section 3 of the BASTION-GAT paper.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from bastion_gat.config import ChannelConfig, PropulsionConfig


def los_probability(
    horiz_dist_m: float,
    channel: ChannelConfig = ChannelConfig(),
) -> float:
    """Probabilistic LoS probability P_n^{LoS} for given horizontal distance."""
    d_3d = math.hypot(horiz_dist_m, channel.altitude_m)
    elev_deg = math.degrees(math.asin(channel.altitude_m / max(d_3d, 1.0e-9)))
    return 1.0 / (1.0 + channel.los_a * math.exp(-channel.los_b * (elev_deg - channel.los_a)))


def expected_snr_linear(
    horiz_dist_m: float,
    is_bs_link: bool = False,
    channel: ChannelConfig = ChannelConfig(),
) -> float:
    """Expected physical received SNR bar{xi}_n (Eq. 2)."""
    d_3d = math.hypot(horiz_dist_m, channel.altitude_m)
    p_los = los_probability(horiz_dist_m, channel)
    p_tx = channel.p_uav_watts if is_bs_link else channel.p_dev_watts
    large_scale = channel.mu0_linear * (d_3d ** (-channel.path_loss_exp))
    eff_gain = large_scale * (p_los + channel.nlos_factor * (1.0 - p_los))
    return (p_tx * eff_gain) / channel.noise_watts


def outage_probability(
    horiz_dist_m: float,
    is_bs_link: bool = False,
    channel: ChannelConfig = ChannelConfig(),
) -> float:
    """Rayleigh fading outage probability Pr(xi_n < xi_th) (Eq. 3)."""
    d_3d = math.hypot(horiz_dist_m, channel.altitude_m)
    p_los = los_probability(horiz_dist_m, channel)
    p_tx = channel.p_uav_watts if is_bs_link else channel.p_dev_watts
    snr_los = (p_tx * channel.mu0_linear * (d_3d ** (-channel.path_loss_exp))) / channel.noise_watts
    snr_th = channel.snr_th_linear
    p_out_los = 1.0 - math.exp(-snr_th / max(snr_los, 1.0e-15))
    p_out_nlos = 1.0 - math.exp(-snr_th / max(channel.nlos_factor * snr_los, 1.0e-15))
    return p_los * p_out_los + (1.0 - p_los) * p_out_nlos


def achievable_throughput_bps(
    horiz_dist_m: float,
    is_bs_link: bool = False,
    channel: ChannelConfig = ChannelConfig(),
) -> float:
    """Shannon throughput with modulation gap Gamma: B * log2(1 + bar{xi} / Gamma)."""
    snr = expected_snr_linear(horiz_dist_m, is_bs_link=is_bs_link, channel=channel)
    return channel.bandwidth_hz * math.log2(1.0 + snr / channel.mod_gap_linear)


def linear_throughput_bps(
    horiz_dist_m: float,
    channel: ChannelConfig = ChannelConfig(),
) -> float:
    """OLS linear throughput approximation R(l) = g0 * l + g1 (R^2 = 0.994)."""
    clipped = min(max(horiz_dist_m, 0.0), channel.r_max_safe_m)
    return max(channel.g0_bps_per_m * clipped + channel.g1_bps, 1.0)


def fit_linear_throughput(
    channel: ChannelConfig = ChannelConfig(),
    num_samples: int = 200,
) -> Tuple[float, float, float]:
    """Compute OLS coefficients (g0, g1, R^2) over [0, r_max_safe]."""
    radii = np.linspace(0.0, channel.r_max_safe_m, num_samples)
    rates = np.array([achievable_throughput_bps(float(r), False, channel) for r in radii])
    g0, g1 = np.polyfit(radii, rates, 1)
    preds = g0 * radii + g1
    ss_res = float(np.sum((rates - preds) ** 2))
    ss_tot = float(np.sum((rates - np.mean(rates)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1.0e-15)
    return float(g0), float(g1), r2


def propulsion_power(
    speed_m_s: float,
    cfg: PropulsionConfig = PropulsionConfig(),
) -> float:
    """Rotary-wing propulsion power P(v) in Watts (Eq. 5, Zeng et al. 2019)."""
    v = max(float(speed_m_s), 0.0)
    term_blade = cfg.p_b * (1.0 + 3.0 * (v * v) / (cfg.v_tip * cfg.v_tip))
    term_parasite = 0.5 * cfg.d_0 * cfg.air_density * cfg.solidity * cfg.disc_area * (v ** 3)
    v_ratio_sq = (v * v) / (2.0 * cfg.nu_0 * cfg.nu_0)
    inner = math.sqrt(1.0 + v_ratio_sq * v_ratio_sq) - v_ratio_sq
    term_induced = cfg.p_i * math.sqrt(max(inner, 0.0))
    return term_blade + term_parasite + term_induced


def hover_power(cfg: PropulsionConfig = PropulsionConfig()) -> float:
    """Constant hovering power P(0) = P_b + P_i (W)."""
    return cfg.p_b + cfg.p_i


def max_endurance_speed(cfg: PropulsionConfig = PropulsionConfig()) -> Tuple[float, float]:
    """Return (v_me, P(v_me)) minimizing propulsion power P(v) (~10.2 m/s, ~126.0 W)."""
    vs = np.linspace(0.0, 35.0, 3501)
    ps = np.array([propulsion_power(float(v), cfg) for v in vs])
    idx = int(np.argmin(ps))
    return float(vs[idx]), float(ps[idx])


def max_range_speed(cfg: PropulsionConfig = PropulsionConfig()) -> Tuple[float, float]:
    """Return (v_mr, P(v_mr)/v_mr) minimizing energy per metre (~18.3 m/s)."""
    vs = np.linspace(1.0, 35.0, 3401)
    epm = np.array([propulsion_power(float(v), cfg) / float(v) for v in vs])
    idx = int(np.argmin(epm))
    return float(vs[idx]), float(epm[idx])


def theoretical_aoi_bound(
    weights: np.ndarray,
    init_aois: np.ndarray,
    horizon_s: float,
) -> float:
    """Compute theoretical no-delivery upper-bound cumulative weighted AoI C (Eq. 7-8)."""
    w = np.asarray(weights, dtype=np.float64)
    a0 = np.asarray(init_aois, dtype=np.float64)
    return float(np.sum(w * (a0 * horizon_s + 0.5 * horizon_s * horizon_s)))


def task_flight_and_hover_time(
    start_pos: Tuple[float, float],
    hover_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    speed_m_s: float,
    payload_bits: float,
    is_bs_link: bool = False,
    channel: ChannelConfig = ChannelConfig(),
) -> Tuple[float, float]:
    """Return (tau_fly, tau_hov) in seconds for a macro-action."""
    dist_fly = math.hypot(hover_pos[0] - start_pos[0], hover_pos[1] - start_pos[1])
    tau_fly = dist_fly / max(speed_m_s, 1.0e-6)
    horiz_offset = math.hypot(hover_pos[0] - target_pos[0], hover_pos[1] - target_pos[1])
    if is_bs_link:
        rate = achievable_throughput_bps(horiz_offset, is_bs_link=True, channel=channel)
    else:
        rate = linear_throughput_bps(horiz_offset, channel=channel)
    tau_hov = payload_bits / max(rate, 1.0)
    return tau_fly, tau_hov
