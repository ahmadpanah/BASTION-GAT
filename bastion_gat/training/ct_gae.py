"""Continuous-time exponentially discounted Generalized Advantage Estimation (CT-GAE).

Implements Equations (11)-(12) from Section 4.2.2 of the BASTION-GAT paper:
    delta_{m,l}^{TD} = r_{m,l} + gamma_0^{tau_{m,l}} * V(o_{m,l+1}) - V(o_{m,l})
    A_hat_{m,l}^{CT-GAE} = sum_{j>=0} (gamma_0 * lambda_0)^{sum_{u=l}^{l+j-1} tau_{m,u}} delta_{m,l+j}^{TD}
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def compute_ct_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    holding_times_s: Sequence[float],
    gamma_0: float = 0.9995,
    lambda_0: float = 0.998,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (advantages, returns) using physical-time exponential discounting."""
    n = len(rewards)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    adv = np.zeros(n, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    rews = np.asarray(rewards, dtype=np.float64)
    taus = np.asarray(holding_times_s, dtype=np.float64)

    gae = 0.0
    for t in reversed(range(n)):
        next_v = vals[t + 1] if (t + 1) < n else 0.0
        discount = gamma_0 ** max(taus[t], 0.0)
        trace = (gamma_0 * lambda_0) ** max(taus[t], 0.0)
        td_error = rews[t] + discount * next_v - vals[t]
        gae = td_error + trace * gae
        adv[t] = gae

    returns = adv + vals
    return adv.astype(np.float32), returns.astype(np.float32)


def compute_step_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standard discrete step-index GAE baseline for ablation comparison."""
    n = len(rewards)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    adv = np.zeros(n, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    rews = np.asarray(rewards, dtype=np.float64)

    gae = 0.0
    for t in reversed(range(n)):
        next_v = vals[t + 1] if (t + 1) < n else 0.0
        td_error = rews[t] + gamma * next_v - vals[t]
        gae = td_error + gamma * lam * gae
        adv[t] = gae

    returns = adv + vals
    return adv.astype(np.float32), returns.astype(np.float32)
