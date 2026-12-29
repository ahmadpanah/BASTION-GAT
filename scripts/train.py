#!/usr/bin/env python3
"""Train BASTION-GAT via Algorithm 1 (event-driven asynchronous PPO)."""

from __future__ import annotations

import argparse
from pathlib import Path

from bastion_gat.config import make_scenario_a_config, make_scenario_b_config
from bastion_gat.models.hetgat import count_trainable_parameters
from bastion_gat.training.ppo_trainer import BastionPPOTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BASTION-GAT")
    p.add_argument("--scenario", choices=["a", "b"], default="b")
    p.add_argument("--num-uavs", type=int, default=None)
    p.add_argument("--num-devices", type=int, default=None)
    p.add_argument("--horizon", type=float, default=3000.0)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str, default="checkpoints/bastion_gat.pt")
    p.add_argument("--no-ct-gae", action="store_true")
    p.add_argument("--no-tbhpo", action="store_true")
    p.add_argument("--no-ebgossip", action="store_true")
    p.add_argument("--no-buffer-lock", action="store_true")
    p.add_argument("--no-piea", action="store_true")
    p.add_argument("--num-adversaries", type=int, default=0)
    p.add_argument("--attack-mode", default="combined")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.scenario == "a":
        cfg = make_scenario_a_config(num_devices=args.num_devices or 30, seed=args.seed)
    else:
        cfg = make_scenario_b_config(
            num_uavs=args.num_uavs or 3,
            num_devices=args.num_devices or 60,
            horizon_s=args.horizon,
            seed=args.seed,
        )

    cfg.num_episodes = args.episodes
    cfg.use_ct_gae = not args.no_ct_gae
    cfg.use_tbhpo = not args.no_tbhpo
    cfg.use_ebgossip = not args.no_ebgossip
    cfg.use_buffer_lock = not args.no_buffer_lock
    cfg.use_piea = not args.no_piea
    cfg.num_adversaries = args.num_adversaries
    cfg.attack_mode = args.attack_mode

    trainer = BastionPPOTrainer(cfg, device=args.device)
    print(f"[BASTION-GAT] Config: {cfg.name}")
    print(f"[BASTION-GAT] Trainable parameters: {count_trainable_parameters(trainer.policy):,}")

    for ep in range(1, cfg.num_episodes + 1):
        trajs, metrics = trainer.collect_episode(seed=cfg.seed + ep)
        losses = trainer.update(trajs)
        if ep == 1 or ep % max(1, cfg.num_episodes // 10) == 0:
            print(
                f"ep={ep:5d} | G_AoI={metrics['G_AoI']/1e7:6.2f}e7 "
                f"| J_AoI={metrics['J_AoI']/1e7:6.2f}e7 "
                f"| RCR={metrics['RCR_pct']:4.1f}% "
                f"| delta={metrics['mean_staleness_s']:5.1f}s "
                f"| pi={losses['policy_loss']:+.4f} v={losses['value_loss']:.4f}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(str(out_path))
    print(f"[BASTION-GAT] Saved checkpoint to {out_path}")


if __name__ == "__main__":
    main()
