"""Permutation-invariant Trust-Scaled Bipartite HetGAT Actor-Critic.

Implements Equations (22)-(28) from Section 4.5 of the BASTION-GAT paper:
  - Hidden dimension d_h = 64, H_head = 4 heads (16 dims per head)
  - Trust-scaled forward attention UAV -> Device (Eq. 25)
  - Reverse attention Device -> UAV (Eq. 27)
  - Parameter-count-invariant pointer head z_k for zero-shot M, K scaling
  - Two-step lookahead target selector (Eq. 28)
  - Lower continuous Gaussian flight-speed policy
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


def count_trainable_parameters(module: nn.Module) -> int:
    """Exact trainable parameter count via PyTorch numel()."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class BipartiteHetGATLayer(nn.Module):
    """Bidirectional trust-scaled multi-head bipartite graph attention layer."""

    def __init__(
        self,
        d_h: int = 64,
        num_heads: int = 4,
        d_edge: int = 3,
        eps_s: float = 1.0e-6,
    ) -> None:
        super().__init__()
        assert d_h % num_heads == 0, "d_h must be divisible by num_heads"
        self.d_h = d_h
        self.num_heads = num_heads
        self.d_head = d_h // num_heads
        self.eps_s = eps_s

        # Forward pass: UAV -> Device (Eqs. 24-26)
        self.w_u_fwd = nn.Linear(d_h, d_h, bias=False)
        self.w_d_fwd = nn.Linear(d_h, d_h, bias=False)
        self.w_e_fwd = nn.Linear(d_edge, d_h, bias=False)
        self.w_v_fwd = nn.Linear(d_h, d_h, bias=False)
        self.a_fwd = nn.Parameter(torch.empty(num_heads, 3 * self.d_head))

        # Reverse pass: Device -> UAV (Eq. 27)
        self.w_d_rev = nn.Linear(d_h, d_h, bias=False)
        self.w_u_rev = nn.Linear(d_h, d_h, bias=False)
        self.w_e_rev = nn.Linear(d_edge, d_h, bias=False)
        self.w_w_rev = nn.Linear(d_h, d_h, bias=False)
        self.a_rev = nn.Parameter(torch.empty(num_heads, 3 * self.d_head))

        self.norm_u = nn.LayerNorm(d_h)
        self.norm_d = nn.LayerNorm(d_h)
        self.leaky = nn.LeakyReLU(0.2)

        nn.init.xavier_uniform_(self.a_fwd)
        nn.init.xavier_uniform_(self.a_rev)

    def forward(
        self,
        h_uav: torch.Tensor,     # [M, d_h]
        h_dev: torch.Tensor,     # [K+1, d_h]
        edge_attr: torch.Tensor, # [M, K+1, 3]
        trust_vec: torch.Tensor, # [M]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_cnt = h_uav.size(0)
        n_dev = h_dev.size(0)
        h = self.num_heads
        dh = self.d_head

        # ---- Forward: UAV -> Device (trust-scaled attention, Eq. 25) ----
        hu_f = self.w_u_fwd(h_uav).view(m_cnt, h, dh)          # [M, H, dh]
        hd_f = self.w_d_fwd(h_dev).view(n_dev, h, dh)          # [K+1, H, dh]
        he_f = self.w_e_fwd(edge_attr).view(m_cnt, n_dev, h, dh)
        hv_f = self.w_v_fwd(h_uav).view(m_cnt, h, dh)

        # Pairwise concat [M, K+1, H, 3*dh]
        hu_exp = hu_f.unsqueeze(1).expand(m_cnt, n_dev, h, dh)
        hd_exp = hd_f.unsqueeze(0).expand(m_cnt, n_dev, h, dh)
        cat_fwd = torch.cat([hu_exp, hd_exp, he_f], dim=-1)
        s_fwd = self.leaky((cat_fwd * self.a_fwd.view(1, 1, h, -1)).sum(dim=-1))  # [M, K+1, H]

        # Trust-scaled softmax over UAVs (Eq. 25) with log-sum-exp stability
        s_max = s_fwd.max(dim=0, keepdim=True).values
        exp_s = torch.exp(s_fwd - s_max)
        weighted = trust_vec.view(m_cnt, 1, 1) * exp_s
        denom = self.eps_s + weighted.sum(dim=0, keepdim=True)
        phi = weighted / denom  # [M, K+1, H]

        # Aggregate into device nodes
        agg_d = torch.einsum("mkh,mhd->khd", phi, hv_f).reshape(n_dev, self.d_h)
        out_dev = self.norm_d(h_dev + agg_d)

        # ---- Reverse: Device -> UAV (Eq. 27) ----
        hd_r = self.w_d_rev(h_dev).view(n_dev, h, dh)
        hu_r = self.w_u_rev(h_uav).view(m_cnt, h, dh)
        he_r = self.w_e_rev(edge_attr).view(m_cnt, n_dev, h, dh)
        hw_r = self.w_w_rev(h_dev).view(n_dev, h, dh)

        hd_rexp = hd_r.unsqueeze(0).expand(m_cnt, n_dev, h, dh)
        hu_rexp = hu_r.unsqueeze(1).expand(m_cnt, n_dev, h, dh)
        cat_rev = torch.cat([hd_rexp, hu_rexp, he_r], dim=-1)
        s_rev = self.leaky((cat_rev * self.a_rev.view(1, 1, h, -1)).sum(dim=-1))  # [M, K+1, H]
        psi = F.softmax(s_rev, dim=1)  # normalized over K+1 targets

        agg_u = torch.einsum("mkh,khd->mhd", psi, hw_r).reshape(m_cnt, self.d_h)
        out_uav = self.norm_u(h_uav + agg_u)

        return out_uav, out_dev, phi


class BastionGATPolicy(nn.Module):
    """Full BASTION-GAT hierarchical actor-critic network.

    Independent of swarm size M and device count K for zero-shot scaling.
    """

    def __init__(
        self,
        d_uav_in: int = 8,
        d_dev_in: int = 6,
        d_edge_in: int = 3,
        d_h: int = 64,
        num_heads: int = 4,
        num_layers: int = 1,
        v_min: float = 10.0,
        v_max: float = 25.0,
        eps_s: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.v_min = v_min
        self.v_max = v_max

        # Input projections
        self.uav_enc = nn.Sequential(
            nn.Linear(d_uav_in, d_h),
            nn.LayerNorm(d_h),
            nn.GELU(),
        )
        self.dev_enc = nn.Sequential(
            nn.Linear(d_dev_in, d_h),
            nn.LayerNorm(d_h),
            nn.GELU(),
        )

        # Bipartite HetGAT stack
        self.layers = nn.ModuleList([
            BipartiteHetGATLayer(d_h=d_h, num_heads=num_heads, d_edge=d_edge_in, eps_s=eps_s)
            for _ in range(num_layers)
        ])

        # Pointer head z_k = (W_q h_m^uav)^T (W_k h_k^dev) / sqrt(d_h)
        self.w_q = nn.Linear(d_h, d_h, bias=False)
        self.w_k = nn.Linear(d_h, d_h, bias=False)

        # Lower continuous speed actor (Eq. 28: [h_m^uav || h_O || h_O_hat])
        self.speed_actor = nn.Sequential(
            nn.Linear(3 * d_h, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.speed_mean = nn.Linear(64, 1)
        self.speed_log_std = nn.Parameter(torch.zeros(1))

        # Centralized-training-style value critics V_phi_d and V_phi_c
        self.critic_disc = nn.Sequential(
            nn.Linear(2 * d_h, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.critic_cont = nn.Sequential(
            nn.Linear(3 * d_h, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def encode(
        self,
        uav_feats: torch.Tensor,
        dev_feats: torch.Tensor,
        edge_attr: torch.Tensor,
        trust_vec: torch.Tensor,
        ego_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_u = self.uav_enc(uav_feats)
        h_d = self.dev_enc(dev_feats)
        last_phi = torch.empty(0, device=uav_feats.device)
        for layer in self.layers:
            h_u, h_d, last_phi = layer(h_u, h_d, edge_attr, trust_vec)
        return h_u[ego_idx], h_d, last_phi

    def pointer_logits(self, h_ego: torch.Tensor, h_dev: torch.Tensor) -> torch.Tensor:
        q = self.w_q(h_ego)  # [d_h]
        k = self.w_k(h_dev)  # [K+1, d_h]
        return torch.matmul(k, q) / math.sqrt(self.d_h)

    def act(
        self,
        uav_feats: torch.Tensor,
        dev_feats: torch.Tensor,
        edge_attr: torch.Tensor,
        trust_vec: torch.Tensor,
        action_mask: torch.Tensor,
        ego_idx: int,
        deterministic: bool = False,
    ) -> Tuple[int, Optional[int], float, float, float, float, float]:
        """Select (primary_target, lookahead_target, speed, logp_d, logp_c, v_d, v_c)."""
        h_ego, h_dev, _ = self.encode(uav_feats, dev_feats, edge_attr, trust_vec, ego_idx)
        logits = self.pointer_logits(h_ego, h_dev)

        masked_logits = logits.masked_fill(action_mask <= 0.0, -1.0e9)
        dist_d = Categorical(logits=masked_logits)
        if deterministic:
            primary = int(torch.argmax(masked_logits).item())
        else:
            primary = int(dist_d.sample().item())
        logp_d = float(dist_d.log_prob(torch.tensor(primary, device=logits.device)).item())

        # Two-step lookahead target O_hat_{m,n+1}
        look_logits = masked_logits.clone()
        look_logits[primary] = -1.0e9
        if float(action_mask.sum().item()) > 1.0:
            lookahead: Optional[int] = int(torch.argmax(look_logits).item())
        else:
            lookahead = None

        h_o = h_dev[primary]
        h_o_next = h_dev[lookahead] if lookahead is not None else torch.zeros_like(h_o)
        s_cont = torch.cat([h_ego, h_o, h_o_next], dim=-1)

        feat_c = self.speed_actor(s_cont)
        raw_mean = torch.tanh(self.speed_mean(feat_c)).squeeze(-1)  # in [-1, 1]
        std = torch.exp(self.speed_log_std.clamp(-2.0, 1.0)).squeeze(-1)
        dist_c = Normal(raw_mean, std)
        if deterministic:
            raw_act = raw_mean
        else:
            raw_act = dist_c.sample().clamp(-1.0, 1.0)
        logp_c = float(dist_c.log_prob(raw_act).item())
        speed = self.v_min + 0.5 * (float(raw_act.item()) + 1.0) * (self.v_max - self.v_min)

        # Value estimates
        pooled_dev = h_dev.mean(dim=0)
        v_d = float(self.critic_disc(torch.cat([h_ego, pooled_dev], dim=-1)).item())
        v_c = float(self.critic_cont(s_cont).item())

        return primary, lookahead, speed, logp_d, logp_c, v_d, v_c

    def evaluate_actions(
        self,
        uav_feats: torch.Tensor,
        dev_feats: torch.Tensor,
        edge_attr: torch.Tensor,
        trust_vec: torch.Tensor,
        action_mask: torch.Tensor,
        ego_idx: int,
        primary: int,
        lookahead: Optional[int],
        speed: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable evaluation for PPO updates."""
        h_ego, h_dev, _ = self.encode(uav_feats, dev_feats, edge_attr, trust_vec, ego_idx)
        logits = self.pointer_logits(h_ego, h_dev).masked_fill(action_mask <= 0.0, -1.0e9)
        dist_d = Categorical(logits=logits)
        a_d = torch.tensor(primary, device=logits.device)
        logp_d = dist_d.log_prob(a_d)
        ent_d = dist_d.entropy()

        h_o = h_dev[primary]
        h_o_next = h_dev[lookahead] if lookahead is not None else torch.zeros_like(h_o)
        s_cont = torch.cat([h_ego, h_o, h_o_next], dim=-1)

        feat_c = self.speed_actor(s_cont)
        raw_mean = torch.tanh(self.speed_mean(feat_c)).squeeze(-1)
        std = torch.exp(self.speed_log_std.clamp(-2.0, 1.0)).squeeze(-1)
        dist_c = Normal(raw_mean, std)
        raw_act = 2.0 * (speed - self.v_min) / max(self.v_max - self.v_min, 1.0e-6) - 1.0
        a_c = torch.tensor(raw_act, dtype=torch.float32, device=logits.device).clamp(-1.0, 1.0)
        logp_c = dist_c.log_prob(a_c)
        ent_c = dist_c.entropy()

        pooled_dev = h_dev.mean(dim=0)
        v_d = self.critic_disc(torch.cat([h_ego, pooled_dev], dim=-1)).squeeze(-1)
        v_c = self.critic_cont(s_cont).squeeze(-1)
        return logp_d, logp_c, ent_d, ent_c, v_d, v_c
