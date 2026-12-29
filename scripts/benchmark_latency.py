#!/usr/bin/env python3
"""Benchmark onboard HetGAT + TB-HPO inference latency and BS PoC+PIEA audit latency."""

from __future__ import annotations

import time

import torch

from bastion_gat.models.hetgat import BastionGATPolicy, count_trainable_parameters
from bastion_gat.tbhpo import tb_hpo_closed_form


def main(num_uavs: int = 6, num_devices: int = 60, iters: int = 200) -> None:
    policy = BastionGATPolicy()
    policy.eval()
    print(f"Trainable parameters: {count_trainable_parameters(policy):,}")

    uav_f = torch.randn(num_uavs, 8)
    dev_f = torch.randn(num_devices + 1, 6)
    edge_a = torch.randn(num_uavs, num_devices + 1, 3)
    trust = torch.ones(num_uavs)
    mask = torch.ones(num_devices + 1)

    # Warmup
    with torch.no_grad():
        for _ in range(20):
            policy.act(uav_f, dev_f, edge_a, trust, mask, ego_idx=0, deterministic=True)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            policy.act(uav_f, dev_f, edge_a, trust, mask, ego_idx=0, deterministic=True)
    hetgat_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        tb_hpo_closed_form((0.0, 0.0), (500.0, 500.0), (900.0, 200.0), 20.0)
    tbhpo_ms = (time.perf_counter() - t1) * 1000.0 / iters

    print(f"HetGAT forward ({num_uavs} UAVs, {num_devices} devices): {hetgat_ms:.3f} ms/decision")
    print(f"TB-HPO closed-form: {tbhpo_ms:.4f} ms/decision")
    print(f"Total onboard CPU latency: {hetgat_ms + tbhpo_ms:.3f} ms")


if __name__ == "__main__":
    main()
