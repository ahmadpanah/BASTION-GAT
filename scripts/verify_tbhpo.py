#!/usr/bin/env python3
"""Verify closed-form TB-HPO (Eq. 31) against exact numerical SLSQP over 500 geometries.

Reproduces the Section 4.5.3 claim: mean relative gap ~0.12% (median ~0.024%).
"""

from __future__ import annotations

import math

import numpy as np

from bastion_gat.tbhpo import tb_hpo_closed_form, tb_hpo_slsqp


def main(num_trials: int = 500, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    gaps_pct = []
    for _ in range(num_trials):
        target = (0.0, 0.0)
        d_in = float(rng.uniform(300.0, 1200.0))
        d_out = float(rng.uniform(300.0, 1200.0))
        ang_in = float(rng.uniform(0.0, 2.0 * math.pi))
        ang_out = float(rng.uniform(0.0, 2.0 * math.pi))
        prev_pos = (d_in * math.cos(ang_in), d_in * math.sin(ang_in))
        next_pos = (d_out * math.cos(ang_out), d_out * math.sin(ang_out))

        closed = tb_hpo_closed_form(prev_pos, target, next_pos, speed_m_s=20.0, payload_bits=10.0e6, kappa_look=0.6)
        exact = tb_hpo_slsqp(prev_pos, target, next_pos, speed_m_s=20.0, payload_bits=10.0e6, kappa_look=0.6)
        rel_gap = abs(closed.objective_s - exact.objective_s) / max(exact.objective_s, 1.0e-9) * 100.0
        gaps_pct.append(rel_gap)

    arr = np.asarray(gaps_pct)
    print(f"TB-HPO vs SLSQP across {num_trials} randomized geometries:")
    print(f"  Mean relative gap : {arr.mean():.4f}%")
    print(f"  Median gap        : {np.median(arr):.4f}%")
    print(f"  95th percentile   : {np.percentile(arr, 95):.4f}%")
    print(f"  Max gap           : {arr.max():.4f}%")


if __name__ == "__main__":
    main()
