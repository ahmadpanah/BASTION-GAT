#!/usr/bin/env python3
"""Evaluate BASTION-GAT checkpoints on held-out disjoint topologies (zero-shot or native)."""

from __future__ import annotations

import argparse

from bastion_gat.config import make_scenario_a_config, make_scenario_b_config
from bastion_gat.evaluation import evaluate_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate BASTION-GAT")
    p.add_argument("--scenario", choices=["a", "b"], default="b")
    p.add_argument("--num-uavs", type=int, default=6)
    p.add_argument("--num-devices", type=int, default=60)
    p.add_argument("--horizon", type=float, default=2400.0)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed-offset", type=int, default=10_000)
    p.add_argument("--num-adversaries", type=int, default=0)
    args = p.parse_args()

    if args.scenario == "a":
        cfg = make_scenario_a_config(num_devices=args.num_devices)
    else:
        cfg = make_scenario_b_config(
            num_uavs=args.num_uavs,
            num_devices=args.num_devices,
            horizon_s=args.horizon,
        )
    cfg.num_adversaries = args.num_adversaries

    summary = evaluate_checkpoint(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        num_episodes=args.episodes,
        seed_offset=args.seed_offset,
    )
    print(f"=== Evaluation Summary: {cfg.name} ({args.episodes} episodes) ===")
    for key, stats in summary.items():
        scale = 1e7 if key in ("J_AoI", "G_AoI") else 1.0
        unit = " x10^7 s^2" if scale > 1 else ""
        print(f"  {key:18s}: {stats.mean/scale:8.2f} +/- {stats.std/scale:5.2f}{unit}")


if __name__ == "__main__":
    main()
