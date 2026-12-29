"""Event-driven PPO training loop matching Algorithm 1 of the BASTION-GAT paper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from bastion_gat.config import ExperimentConfig
from bastion_gat.env import BastionEnv, BipartiteObservation
from bastion_gat.models.hetgat import BastionGATPolicy
from bastion_gat.training.ct_gae import compute_ct_gae, compute_step_gae


@dataclass
class Transition:
    obs: BipartiteObservation
    primary: int
    lookahead: Optional[int]
    speed: float
    logp_d: float
    logp_c: float
    v_d: float
    v_c: float
    reward: float
    tau: float


class BastionPPOTrainer:
    """Offline centralized-training trainer for the shared BASTION-GAT policy."""

    def __init__(self, cfg: ExperimentConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.policy = BastionGATPolicy(
            d_uav_in=8,
            d_dev_in=6,
            d_edge_in=3,
            d_h=cfg.ppo.hidden_dim,
            num_heads=cfg.ppo.num_heads,
            num_layers=cfg.ppo.num_gat_layers,
            v_min=cfg.propulsion.v_min,
            v_max=cfg.propulsion.v_max,
            eps_s=cfg.ppo.eps_stabilizer,
        ).to(self.device)

        actor_params = (
            list(self.policy.uav_enc.parameters())
            + list(self.policy.dev_enc.parameters())
            + list(self.policy.layers.parameters())
            + list(self.policy.w_q.parameters())
            + list(self.policy.w_k.parameters())
            + list(self.policy.speed_actor.parameters())
            + list(self.policy.speed_mean.parameters())
            + [self.policy.speed_log_std]
        )
        critic_params = list(self.policy.critic_disc.parameters()) + list(self.policy.critic_cont.parameters())

        self.opt_actor = torch.optim.Adam(actor_params, lr=cfg.ppo.lr_actor)
        self.opt_critic = torch.optim.Adam(critic_params, lr=cfg.ppo.lr_critic)
        self.env = BastionEnv(cfg)

    def _obs_to_tensors(self, obs: BipartiteObservation):
        return (
            torch.tensor(obs.uav_features, dtype=torch.float32, device=self.device),
            torch.tensor(obs.dev_features, dtype=torch.float32, device=self.device),
            torch.tensor(obs.edge_attr, dtype=torch.float32, device=self.device),
            torch.tensor(obs.trust_vec, dtype=torch.float32, device=self.device),
            torch.tensor(obs.action_mask, dtype=torch.float32, device=self.device),
        )

    def collect_episode(self, seed: Optional[int] = None, deterministic: bool = False) -> Tuple_Like:
        self.env.reset(seed=seed)
        trajectories: List[List[Transition]] = [[] for _ in range(self.cfg.num_uavs)]

        while not self.env.is_done():
            ready_uavs = self.env.advance_clock()
            if not ready_uavs:
                break
            for m in ready_uavs:
                if not self.env.uavs[m].active:
                    continue
                obs = self.env.get_observation(m)
                u_t, d_t, e_t, tr_t, mask_t = self._obs_to_tensors(obs)
                with torch.no_grad():
                    primary, lookahead, speed, logp_d, logp_c, v_d, v_c = self.policy.act(
                        u_t, d_t, e_t, tr_t, mask_t, ego_idx=m, deterministic=deterministic
                    )
                outcome = self.env.step_uav(m, primary, lookahead, speed)
                trajectories[m].append(
                    Transition(
                        obs=obs,
                        primary=primary,
                        lookahead=lookahead,
                        speed=speed,
                        logp_d=logp_d,
                        logp_c=logp_c,
                        v_d=v_d,
                        v_c=v_c,
                        reward=outcome.reward,
                        tau=outcome.tau_total,
                    )
                )
        return trajectories, self.env.get_metrics()

    def update(self, trajectories: List[List[Transition]]) -> Dict[str, float]:
        cfg = self.cfg.ppo
        all_samples = []

        for traj in trajectories:
            if not traj:
                continue
            rews = [tr.reward for tr in traj]
            taus = [tr.tau for tr in traj]
            vd_vals = [tr.v_d for tr in traj]
            vc_vals = [tr.v_c for tr in traj]

            if self.cfg.use_ct_gae:
                adv_d, ret_d = compute_ct_gae(rews, vd_vals, taus, cfg.gamma_0, cfg.lambda_0)
                adv_c, ret_c = compute_ct_gae(rews, vc_vals, taus, cfg.gamma_0, cfg.lambda_0)
            else:
                adv_d, ret_d = compute_step_gae(rews, vd_vals, cfg.gamma_base, cfg.lambda_base)
                adv_c, ret_c = compute_step_gae(rews, vc_vals, cfg.gamma_base, cfg.lambda_base)

            for i, tr in enumerate(traj):
                all_samples.append((tr, float(adv_d[i]), float(ret_d[i]), float(adv_c[i]), float(ret_c[i])))

        if not all_samples:
            return {"policy_loss": 0.0, "value_loss": 0.0}

        # Normalize advantages across episode batch
        adv_d_arr = np.array([s[1] for s in all_samples], dtype=np.float32)
        adv_c_arr = np.array([s[3] for s in all_samples], dtype=np.float32)
        adv_d_std = max(float(adv_d_arr.std()), 1.0e-6)
        adv_c_std = max(float(adv_c_arr.std()), 1.0e-6)
        adv_d_mean = float(adv_d_arr.mean())
        adv_c_mean = float(adv_c_arr.mean())

        total_pi = 0.0
        total_v = 0.0
        steps = 0

        for _ in range(cfg.ppo_epochs):
            perm = np.random.permutation(len(all_samples))
            for start in range(0, len(perm), cfg.batch_size):
                batch_idx = perm[start : start + cfg.batch_size]
                pi_loss_acc = torch.tensor(0.0, device=self.device)
                v_loss_acc = torch.tensor(0.0, device=self.device)

                for idx in batch_idx:
                    tr, ad, rd, ac, rc = all_samples[int(idx)]
                    ad_n = (ad - adv_d_mean) / adv_d_std
                    ac_n = (ac - adv_c_mean) / adv_c_std

                    u_t, d_t, e_t, tr_t, mask_t = self._obs_to_tensors(tr.obs)
                    logp_d, logp_c, ent_d, ent_c, v_d, v_c = self.policy.evaluate_actions(
                        u_t, d_t, e_t, tr_t, mask_t,
                        ego_idx=tr.obs.uav_id,
                        primary=tr.primary,
                        lookahead=tr.lookahead,
                        speed=tr.speed,
                    )

                    ratio_d = torch.exp(logp_d - tr.logp_d)
                    surr1_d = ratio_d * ad_n
                    surr2_d = torch.clamp(ratio_d, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * ad_n
                    loss_d = -torch.min(surr1_d, surr2_d)

                    ratio_c = torch.exp(logp_c - tr.logp_c)
                    surr1_c = ratio_c * ac_n
                    surr2_c = torch.clamp(ratio_c, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * ac_n
                    loss_c = -torch.min(surr1_c, surr2_c)

                    pi_loss_acc = pi_loss_acc + loss_d + loss_c - cfg.entropy_coef * (ent_d + ent_c)
                    v_loss_acc = v_loss_acc + 0.5 * ((v_d - rd) ** 2 + (v_c - rc) ** 2)

                b_len = float(len(batch_idx))
                pi_loss = pi_loss_acc / b_len
                v_loss = cfg.value_loss_coef * (v_loss_acc / b_len)

                self.opt_actor.zero_grad()
                self.opt_critic.zero_grad()
                (pi_loss + v_loss).backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.opt_actor.step()
                self.opt_critic.step()

                total_pi += float(pi_loss.item())
                total_v += float(v_loss.item())
                steps += 1

        return {
            "policy_loss": total_pi / max(steps, 1),
            "value_loss": total_v / max(steps, 1),
        }

    def save(self, path: str) -> None:
        torch.save({"model": self.policy.state_dict(), "config": self.cfg}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["model"])


Tuple_Like = tuple[List[List[Transition]], Dict[str, float]]
