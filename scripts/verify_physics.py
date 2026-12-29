#!/usr/bin/env python3
"""Verify channel outage, linear throughput fit, propulsion extrema, and stealth isolation."""

from __future__ import annotations

from bastion_gat.config import ChannelConfig, PropulsionConfig, SecurityConfig
from bastion_gat.crypto_piea import compute_stealth_isolation_tours, trust_after_n_tours
from bastion_gat.physics import (
    achievable_throughput_bps,
    expected_snr_linear,
    fit_linear_throughput,
    los_probability,
    max_endurance_speed,
    max_range_speed,
    outage_probability,
)
import math


def main() -> None:
    ch = ChannelConfig()
    pr = PropulsionConfig()
    sec = SecurityConfig()

    print("=== Channel & Reliability Verification (Section 3.2) ===")
    p_los = los_probability(ch.r_max_safe_m, ch)
    snr_db = 10.0 * math.log10(expected_snr_linear(ch.r_max_safe_m, False, ch))
    p_out = outage_probability(ch.r_max_safe_m, False, ch)
    r0 = achievable_throughput_bps(0.0, False, ch) / 1e6
    r_safe = achievable_throughput_bps(ch.r_max_safe_m, False, ch) / 1e6
    g0, g1, r2 = fit_linear_throughput(ch)
    print(f"  r_max_safe = {ch.r_max_safe_m} m | P_LoS = {p_los:.4f} | SNR = {snr_db:.2f} dB | P_out = {p_out:.4f}")
    print(f"  R(0) = {r0:.2f} Mbps | R(r_max_safe) = {r_safe:.2f} Mbps")
    print(f"  OLS Fit: g0 = {g0:.3e} bps/m, g1 = {g1:.3e} bps, R^2 = {r2:.4f}")

    print("\n=== Rotary-Wing Propulsion Extrema (Section 3.3 & Fig. 3b) ===")
    v_me, p_me = max_endurance_speed(pr)
    v_mr, epm_mr = max_range_speed(pr)
    print(f"  Max-endurance speed v_me = {v_me:.2f} m/s (P = {p_me:.2f} W)")
    print(f"  Max-range speed     v_mr = {v_mr:.2f} m/s (P/v = {epm_mr:.2f} J/m)")

    print("\n=== PIEA Multi-Tour Stealth Isolation Bounds (Eq. 21) ===")
    for eps in [0.08, 0.10, 0.15, 0.22, 0.78]:
        n_iso = compute_stealth_isolation_tours(eps, sec)
        c1 = trust_after_n_tours(eps, 1, sec)
        print(f"  eps={eps:.2f} -> chi(1)={c1:.4f}, n_iso={n_iso}")


if __name__ == "__main__":
    main()
