"""Baseline policies and heuristics compared in Section 5 of the paper:
  - AMTPFlatPolicy: Fixed-size flattened MLP actor-critic (cannot scale zero-shot).
  - WAOFHeuristic: BS-driven greedy Weighted-AoI-First scheduler at v_max.
  - SPGPlanner: Static K-means spatial partitioning + per-cluster GA tour routing.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from bastion_gat.env import BipartiteObservation


class AMTPFlatPolicy(nn.Module):
    """Fixed-dimension MLP actor-critic matching AMTP (Qin et al., 2024)."""

    def __init__(
        self,
        num_uavs: int,
        num_devices: int,
        hidden_dim: int = 128,
        v_min: float = 10.0,
        v_max: float = 25.0,
    ) -> None:
        super().__init__()
        self.num_uavs = num_uavs
        self.num_devices = num_devices
        self.v_min = v_min
        self.v_max = v_max
        in_dim = num_uavs * 8 + (num_devices + 1) * 6

        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor_disc = nn.Linear(hidden_dim, num_devices + 1)
        self.actor_speed = nn.Linear(hidden_dim, 1)
        self.speed_log_std = nn.Parameter(torch.zeros(1))
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs: BipartiteObservation) -> Tuple[int, Optional[int], float]:
        if obs.uav_features.shape[0] != self.num_uavs or obs.dev_features.shape[0] != self.num_devices + 1:
            raise ValueError(
                f"Dimension Error: AMTPFlatPolicy trained for M={self.num_uavs}, "
                f"K={self.num_devices}; received M={obs.uav_features.shape[0]}, "
                f"K={obs.dev_features.shape[0] - 1}."
            )
        flat = np.concatenate([obs.uav_features.reshape(-1), obs.dev_features.reshape(-1)])
        x = torch.tensor(flat, dtype=torch.float32)
        h = self.backbone(x)
        mask = torch.tensor(obs.action_mask, dtype=torch.float32)
        logits = self.actor_disc(h).masked_fill(mask <= 0.0, -1.0e9)
        target = int(Categorical(logits=logits).sample().item())
        raw_speed = torch.tanh(self.actor_speed(h))
        speed = float(Normal(raw_speed, torch.exp(self.speed_log_std)).sample().clamp(-1.0, 1.0).item())
        speed_ms = self.v_min + 0.5 * (speed + 1.0) * (self.v_max - self.v_min)
        return target, None, speed_ms


class WAOFHeuristic:
    """Weighted AoI First (WAOF) greedy scheduler flying at v_max (Huang et al., 2021)."""

    def __init__(self, v_max: float = 25.0, buffer_return_thresh: int = 8) -> None:
        self.v_max = v_max
        self.buffer_return_thresh = buffer_return_thresh

    def act(self, obs: BipartiteObservation, buffer_len: int = 0) -> Tuple[int, Optional[int], float]:
        k_cnt = obs.dev_features.shape[0] - 1
        if buffer_len >= self.buffer_return_thresh and obs.action_mask[k_cnt] > 0.0:
            return k_cnt, None, self.v_max

        best_idx = k_cnt
        best_score = -1.0
        for k in range(k_cnt):
            if obs.action_mask[k] <= 0.0:
                continue
            dx = float(obs.dev_features[k, 0])
            dy = float(obs.dev_features[k, 1])
            dist = math.hypot(dx, dy) + 1.0e-3
            weight = float(obs.dev_features[k, 2]) * 10.0
            aoi = float(obs.dev_features[k, 3])
            score = (weight * aoi) / dist
            if score > best_score:
                best_score = score
                best_idx = k
        return best_idx, None, self.v_max


class SPGPlanner:
    """Static K-means spatial partitioning + per-cluster nearest-neighbor / GA tour."""

    def __init__(
        self,
        device_positions: np.ndarray,
        num_uavs: int,
        seed: int = 42,
        speed_m_s: float = 18.3,
    ) -> None:
        self.speed_m_s = speed_m_s
        self.num_uavs = num_uavs
        self.clusters = self._kmeans(device_positions, num_uavs, seed)
        self.cursors: List[int] = [0] * num_uavs

    @staticmethod
    def _kmeans(pts: np.ndarray, k: int, seed: int, iters: int = 25) -> List[List[int]]:
        rng = np.random.default_rng(seed)
        init_idx = rng.choice(len(pts), size=min(k, len(pts)), replace=False)
        centers = pts[init_idx].copy()
        labels = np.zeros(len(pts), dtype=np.int32)
        for _ in range(iters):
            dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
            labels = np.argmin(dists, axis=1)
            for c in range(k):
                members = pts[labels == c]
                if len(members) > 0:
                    centers[c] = members.mean(axis=0)
        return [np.where(labels == c)[0].tolist() for c in range(k)]

    def next_target(self, uav_id: int, bs_index: int, buffer_len: int, max_buf: int = 10) -> Tuple[int, Optional[int], float]:
        cluster = self.clusters[uav_id]
        if not cluster or buffer_len >= max_buf:
            return bs_index, None, self.speed_m_s
        idx = cluster[self.cursors[uav_id] % len(cluster)]
        self.cursors[uav_id] += 1
        next_idx = cluster[self.cursors[uav_id] % len(cluster)]
        return int(idx), int(next_idx), self.speed_m_s
