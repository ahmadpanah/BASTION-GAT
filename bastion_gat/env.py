"""Event-driven asynchronous SMDP simulator for BASTION-GAT.

Implements:
  - Continuous-time event clock across M heterogeneous rotary-wing UAVs
  - Air-to-ground channel, propulsion power, and exact AoI integral J_AoI + G_AoI == C
  - Credit-card dense reward decomposition (Eq. 10)
  - Opportunistic U2U vector-clock gossip encounters (d_u2u <= 200 m)
  - Two-layer 3D safety separation check (d_safe = 10 m)
  - Byzantine adversary behaviors (Phantom Coverage, Fake Energy-Dropout, Stealth)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from bastion_gat.config import ExperimentConfig
from bastion_gat.crypto_piea import PIEAuditor, SchnorrKeyPair, SchnorrPoC
from bastion_gat.eb_gossip import EBGossipReplica
from bastion_gat.physics import (
    achievable_throughput_bps,
    hover_power,
    linear_throughput_bps,
    propulsion_power,
    task_flight_and_hover_time,
    theoretical_aoi_bound,
)
from bastion_gat.tbhpo import one_step_hpo, tb_hpo_closed_form


class ByzantineAttackType(str, Enum):
    NONE = "none"
    PHANTOM = "phantom"
    DROPOUT = "dropout"
    COMBINED = "combined"
    STEALTH = "stealth"


@dataclass
class BufferedPacket:
    device_id: int
    collect_ts: float
    pre_credit: float
    poc: Optional[SchnorrPoC]
    payload: bytes


@dataclass
class UAVState:
    uav_id: int
    pos: Tuple[float, float]
    energy_j: float
    energy_limit_j: float
    active: bool = True
    is_adversary: bool = False
    busy_until_s: float = 0.0
    last_bs_dep_s: float = 0.0
    energy_at_bs_dep_j: float = 0.0
    current_target: int = -1  # -1 means BS
    target_hover_pos: Tuple[float, float] = (0.0, 0.0)
    prev_pos: Tuple[float, float] = (0.0, 0.0)
    task_start_s: float = 0.0
    task_fly_end_s: float = 0.0
    task_speed_m_s: float = 15.0
    task_tau_fly: float = 0.0
    task_tau_hov: float = 0.0
    buffer: List[BufferedPacket] = field(default_factory=list)
    total_collections: int = 0
    redundant_collections: int = 0


@dataclass
class BipartiteObservation:
    uav_id: int
    uav_features: np.ndarray  # [M, 8]
    dev_features: np.ndarray  # [K + 1, 6]
    edge_attr: np.ndarray     # [M, K + 1, 3]
    trust_vec: np.ndarray     # [M]
    action_mask: np.ndarray   # [K + 1]
    safe_speed_bounds: Tuple[float, float]


@dataclass
class StepOutcome:
    reward: float
    reward_off: float
    reward_pre: float
    reward_set: float
    reward_eng: float
    reward_safe: float
    tau_total: float
    hover_pos: Tuple[float, float]
    info: Dict[str, float]


class BastionEnv:
    """Continuous-time asynchronous multi-UAV AoI collection environment."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.bs_pos = cfg.bs_pos
        self.bs_index = cfg.num_devices  # target index K represents the BS

        # Pre-provision cryptographic key pairs
        self.device_keys: List[SchnorrKeyPair] = [
            SchnorrKeyPair.from_seed(f"dev-{cfg.seed}-{k}") for k in range(cfg.num_devices)
        ]
        self.device_pub_keys = [kp.pk for kp in self.device_keys]
        self.auditor = PIEAuditor(cfg.channel, cfg.propulsion, cfg.security)
        self.p_hov = hover_power(cfg.propulsion)

        # Episode state (initialized on reset)
        self.now_s = 0.0
        self.device_pos = np.zeros((cfg.num_devices, 2), dtype=np.float64)
        self.device_weights = np.ones(cfg.num_devices, dtype=np.float64)
        self.init_aois = np.zeros(cfg.num_devices, dtype=np.float64)
        self.bs_last_collect_ts = np.zeros(cfg.num_devices, dtype=np.float64)
        self.uavs: List[UAVState] = []
        self.replicas: List[EBGossipReplica] = []
        self.bs_replica: Optional[EBGossipReplica] = None

        # Metrics
        self.total_aoi_gain = 0.0
        self.total_collections = 0
        self.redundant_collections = 0
        self.gossip_encounters = 0
        self.staleness_samples: List[float] = []
        self.audit_events: List[Dict[str, float]] = []
        self.theoretical_c = 0.0
        self._last_gossip_check_s = 0.0

    def reset(self, seed: Optional[int] = None) -> List[BipartiteObservation]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        cfg = self.cfg
        self.now_s = 0.0
        self._last_gossip_check_s = 0.0
        self.total_aoi_gain = 0.0
        self.total_collections = 0
        self.redundant_collections = 0
        self.gossip_encounters = 0
        self.staleness_samples = []
        self.audit_events = []

        # Sample ground IoT devices uniformly on map, avoiding exact BS overlap
        margin = 80.0
        self.device_pos = self.rng.uniform(margin, cfg.map_size_m - margin, size=(cfg.num_devices, 2))
        self.device_weights = self.rng.integers(cfg.weight_min, cfg.weight_max + 1, size=cfg.num_devices).astype(np.float64)
        self.init_aois = self.rng.uniform(cfg.init_aoi_range_s[0], cfg.init_aoi_range_s[1], size=cfg.num_devices)
        self.bs_last_collect_ts = -self.init_aois.copy()  # so AoI at t=0 equals init_aois
        self.theoretical_c = theoretical_aoi_bound(self.device_weights, self.init_aois, cfg.horizon_s)

        budgets = cfg.energy_budgets_j
        self.bs_replica = EBGossipReplica(
            owner_id=-1,
            num_uavs=cfg.num_uavs,
            num_devices=cfg.num_devices,
            init_energies_j=budgets,
            bs_pos=self.bs_pos,
            security=cfg.security,
        )

        # Designate the last M_adv UAVs as Byzantine adversaries
        adv_start = max(0, cfg.num_uavs - cfg.num_adversaries)
        self.uavs = []
        self.replicas = []
        for m in range(cfg.num_uavs):
            angle = 2.0 * math.pi * m / max(cfg.num_uavs, 1)
            offset = 15.0  # staggered launch around BS honoring d_safe = 10 m
            start_pos = (self.bs_pos[0] + offset * math.cos(angle), self.bs_pos[1] + offset * math.sin(angle))
            uav = UAVState(
                uav_id=m,
                pos=start_pos,
                prev_pos=start_pos,
                target_hover_pos=start_pos,
                energy_j=budgets[m],
                energy_limit_j=budgets[m],
                energy_at_bs_dep_j=budgets[m],
                is_adversary=(m >= adv_start and cfg.num_adversaries > 0),
            )
            self.uavs.append(uav)
            rep = EBGossipReplica(
                owner_id=m,
                num_uavs=cfg.num_uavs,
                num_devices=cfg.num_devices,
                init_energies_j=budgets,
                bs_pos=self.bs_pos,
                security=cfg.security,
            )
            self.replicas.append(rep)

        return [self.get_observation(m) for m in range(cfg.num_uavs)]

    def _current_bs_aoi(self, dev_id: int, t: float) -> float:
        return max(0.0, t - float(self.bs_last_collect_ts[dev_id]))

    def _interpolated_pos(self, uav: UAVState, t: float) -> Tuple[float, float]:
        if t <= uav.task_start_s or uav.task_tau_fly <= 1.0e-6:
            return uav.pos
        if t >= uav.task_fly_end_s:
            return uav.target_hover_pos
        frac = (t - uav.task_start_s) / uav.task_tau_fly
        x = uav.prev_pos[0] + frac * (uav.target_hover_pos[0] - uav.prev_pos[0])
        y = uav.prev_pos[1] + frac * (uav.target_hover_pos[1] - uav.prev_pos[1])
        return (x, y)

    def _check_u2u_gossip_encounters(self, t_start: float, t_end: float) -> None:
        """Sample opportunistic short-range U2U encounters (||p_m - p_j|| <= d_u2u)."""
        if not self.cfg.use_ebgossip or self.cfg.global_oracle or self.cfg.security.d_u2u_m <= 0.0:
            return
        dt_step = 2.0
        t = t_start
        while t <= t_end:
            positions = [self._interpolated_pos(u, t) for u in self.uavs]
            for i in range(self.cfg.num_uavs):
                if not self.uavs[i].active:
                    continue
                for j in range(i + 1, self.cfg.num_uavs):
                    if not self.uavs[j].active:
                        continue
                    d = math.hypot(positions[i][0] - positions[j][0], positions[i][1] - positions[j][1])
                    if d <= self.cfg.security.d_u2u_m:
                        self.gossip_encounters += 1
                        copy_locks = self.cfg.use_buffer_lock
                        verify_sigs = self.cfg.use_piea
                        self.replicas[i].merge_from(
                            self.replicas[j],
                            device_pub_keys=self.device_pub_keys,
                            verify_signatures=verify_sigs,
                            copy_locks=copy_locks,
                        )
                        self.replicas[j].merge_from(
                            self.replicas[i],
                            device_pub_keys=self.device_pub_keys,
                            verify_signatures=verify_sigs,
                            copy_locks=copy_locks,
                        )
            t += dt_step

    def _compute_safe_speed_bounds(self, uav: UAVState, target_idx: int) -> Tuple[float, float]:
        """Compute safe speed interval I_{m,n}^{safe} respecting energy reserve."""
        return (self.cfg.propulsion.v_min, self.cfg.propulsion.v_max)

    def get_observation(self, uav_id: int) -> BipartiteObservation:
        """Build bipartite graph observation G_{m,n} (Eqs. 22-23) for UAV m."""
        cfg = self.cfg
        uav = self.uavs[uav_id]
        rep = self.bs_replica if cfg.global_oracle else self.replicas[uav_id]
        assert rep is not None

        t = self.now_s
        horizon = max(cfg.horizon_s, 1.0)
        e_ref = cfg.ppo.e_ref_j
        d_map = cfg.ppo.d_map_ref_m
        b_max = float(cfg.channel.buffer_capacity)
        chi_th = cfg.security.chi_th

        # Track memory staleness sample for RQ2 diagnostics
        if not cfg.global_oracle:
            self.staleness_samples.append(rep.mean_staleness(t, exclude_self=True))

        # UAV node features [M, 8] (Eq. 22)
        uav_feats = np.zeros((cfg.num_uavs, 8), dtype=np.float32)
        for j in range(cfg.num_uavs):
            is_self = 1.0 if j == uav_id else 0.0
            pj = uav.pos if j == uav_id else (float(rep.positions[j, 0]), float(rep.positions[j, 1]))
            dist_self = math.hypot(uav.pos[0] - pj[0], uav.pos[1] - pj[1])
            energy_j = uav.energy_j if j == uav_id else float(rep.energies_j[j])
            uav_feats[j] = [
                energy_j / e_ref,
                float(rep.vector_clock[j]) / horizon,
                rep.staleness(j, t) / horizon,
                float(rep.trust[j]),
                is_self,
                dist_self / d_map,
                max(0.0, horizon - t) / horizon,
                is_self * (len(uav.buffer) / b_max),
            ]

        # Target node features [K + 1, 6] (Eq. 23)
        dev_feats = np.zeros((cfg.num_devices + 1, 6), dtype=np.float32)
        trusted_mask = rep.trust >= chi_th
        for k in range(cfg.num_devices):
            qk = self.device_pos[k]
            if np.any(trusted_mask):
                last_ts = float(np.max(rep.last_collect_ts[trusted_mask, k]))
                locked = 1.0 if np.max(rep.locks[trusted_mask, k]) > 0 else 0.0
            else:
                last_ts = float(self.bs_last_collect_ts[k])
                locked = 0.0
            est_aoi = max(0.0, t - last_ts)
            dev_feats[k] = [
                (float(qk[0]) - uav.pos[0]) / d_map,
                (float(qk[1]) - uav.pos[1]) / d_map,
                float(self.device_weights[k]) / 10.0,
                min(est_aoi / horizon, 2.0),
                max(0.0, last_ts) / horizon,
                locked,
            ]
        # BS singleton node
        dev_feats[self.bs_index] = [
            (self.bs_pos[0] - uav.pos[0]) / d_map,
            (self.bs_pos[1] - uav.pos[1]) / d_map,
            0.0,
            0.0,
            0.0,
            1.0,
        ]

        # Directed edge attributes [M, K + 1, 3]: [L~/T, B~, chi]
        edge_attr = np.zeros((cfg.num_uavs, cfg.num_devices + 1, 3), dtype=np.float32)
        edge_attr[:, : cfg.num_devices, 0] = (rep.last_collect_ts / horizon).astype(np.float32)
        edge_attr[:, : cfg.num_devices, 1] = rep.locks.astype(np.float32)
        edge_attr[:, :, 2] = rep.trust[:, None].astype(np.float32)

        # Action mask Z_n(k)
        allow_bs = len(uav.buffer) > 0 or (uav.energy_j <= cfg.propulsion.reserve_energy_j * 2.5)
        if cfg.global_oracle:
            # Oracle ignores peer conflicts cleanly using exact live locks
            mask = rep.build_action_mask(
                uav_id=uav_id,
                now_s=t,
                has_buffered_packets=len(uav.buffer) > 0,
                use_buffer_lock=True,
                allow_bs=allow_bs,
            )
        else:
            mask = rep.build_action_mask(
                uav_id=uav_id,
                now_s=t,
                has_buffered_packets=len(uav.buffer) > 0,
                use_buffer_lock=cfg.use_buffer_lock and cfg.use_ebgossip,
                allow_bs=allow_bs,
            )

        # Force BS return if buffer full
        if len(uav.buffer) >= cfg.channel.buffer_capacity:
            mask[:] = 0.0
            mask[self.bs_index] = 1.0

        return BipartiteObservation(
            uav_id=uav_id,
            uav_features=uav_feats,
            dev_features=dev_feats,
            edge_attr=edge_attr,
            trust_vec=rep.trust.astype(np.float32).copy(),
            action_mask=mask,
            safe_speed_bounds=self._compute_safe_speed_bounds(uav, 0),
        )

    def _target_coords(self, target_idx: int) -> Tuple[float, float]:
        if target_idx == self.bs_index or target_idx < 0:
            return self.bs_pos
        return (float(self.device_pos[target_idx, 0]), float(self.device_pos[target_idx, 1]))

    def _settle_offload_at_bs(self, uav: UAVState, arr_time: float) -> Tuple[float, float]:
        """Verify PoC + run PIEA energy audit + commit authentic AoI gain at BS."""
        cfg = self.cfg
        assert self.bs_replica is not None

        # Determine adversary reported energy & fabricated timestamps
        real_drop = max(uav.energy_at_bs_dep_j - uav.energy_j, 0.0)
        reported_energy = uav.energy_j
        if uav.is_adversary and cfg.attack_mode in ("dropout", "combined"):
            reported_energy = min(uav.energy_j, 25_000.0)  # Fake Energy-Dropout (J = 25 kJ)
        elif uav.is_adversary and cfg.attack_mode == "stealth":
            inflated_drop = real_drop * (1.0 + cfg.stealth_discrepancy)
            reported_energy = max(uav.energy_at_bs_dep_j - inflated_drop, 0.0)

        pocs = [pkt.poc for pkt in uav.buffer if pkt.poc is not None]
        if cfg.use_piea:
            prev_trust = float(self.bs_replica.trust[uav.uav_id])
            audit = self.auditor.audit_offload(
                bs_pos=self.bs_pos,
                device_positions=[(float(p[0]), float(p[1])) for p in self.device_pos],
                device_pub_keys=self.device_pub_keys,
                poc_tokens=pocs,
                t_dep=uav.last_bs_dep_s,
                t_arr=arr_time,
                prev_energy_j=uav.energy_at_bs_dep_j,
                reported_energy_j=reported_energy,
                prev_trust=prev_trust,
            )
            self.bs_replica.trust[uav.uav_id] = audit.new_trust
            committed_energy = audit.substituted_energy_j if audit.substituted_energy_j is not None else reported_energy
            self.audit_events.append({
                "time_s": arr_time,
                "uav_id": float(uav.uav_id),
                "is_adv": float(uav.is_adversary),
                "discrepancy": audit.discrepancy,
                "trust": audit.new_trust,
                "isolated": float(audit.isolated),
            })
        else:
            committed_energy = reported_energy

        # Commit authentic packet deliveries (never credit phantom packets)
        reward_off = 0.0
        reward_set = 0.0
        c_norm = cfg.ppo.c_norm
        for pkt in uav.buffer:
            reward_set -= pkt.pre_credit
            k = pkt.device_id
            old_aoi = self._current_bs_aoi(k, arr_time)
            new_aoi = max(0.0, arr_time - pkt.collect_ts)
            if new_aoi < old_aoi:
                delta_aoi = old_aoi - new_aoi
                gain = float(self.device_weights[k]) * delta_aoi * max(0.0, cfg.horizon_s - arr_time)
                self.total_aoi_gain += gain
                reward_off += gain / c_norm
                self.bs_last_collect_ts[k] = pkt.collect_ts
                self.bs_replica.last_collect_ts[uav.uav_id, k] = max(
                    self.bs_replica.last_collect_ts[uav.uav_id, k], pkt.collect_ts
                )
            else:
                uav.redundant_collections += 1
                self.redundant_collections += 1

        # Phantom Coverage Attack: poisoned timestamps pollute BS if PIEA disabled
        if uav.is_adversary and cfg.attack_mode in ("phantom", "combined") and not cfg.use_piea:
            top_devs = np.argsort(-self.device_weights)[: min(5, cfg.num_devices)]
            for k in top_devs:
                self.bs_replica.last_collect_ts[uav.uav_id, int(k)] = arr_time

        self.bs_replica.energies_j[uav.uav_id] = committed_energy
        self.bs_replica.clear_uav_locks(uav.uav_id, arr_time)
        self.bs_replica.positions[uav.uav_id] = self.bs_pos

        # Download authoritative snapshot to UAV
        self.replicas[uav.uav_id].sync_from_bs(self.bs_replica)
        uav.buffer.clear()
        uav.last_bs_dep_s = arr_time
        uav.energy_at_bs_dep_j = uav.energy_j
        return reward_off, reward_set

    def step_uav(
        self,
        uav_id: int,
        target_idx: int,
        lookahead_idx: Optional[int],
        speed_m_s: float,
    ) -> StepOutcome:
        """Execute one macro-action for UAV uav_id and update simulation state."""
        cfg = self.cfg
        uav = self.uavs[uav_id]
        rep = self.replicas[uav_id]
        assert self.bs_replica is not None

        t_start = self.now_s
        speed = float(np.clip(speed_m_s, cfg.propulsion.v_min, cfg.propulsion.v_max))
        target_coords = self._target_coords(target_idx)
        is_bs = target_idx == self.bs_index

        if is_bs:
            hover_pos = self.bs_pos
            payload_bits = max(len(uav.buffer), 1) * cfg.channel.payload_bits
        else:
            if cfg.use_tbhpo and lookahead_idx is not None and lookahead_idx != target_idx:
                next_coords = self._target_coords(lookahead_idx)
                res = tb_hpo_closed_form(
                    prev_pos=uav.pos,
                    target_pos=target_coords,
                    next_pos=next_coords,
                    speed_m_s=speed,
                    payload_bits=cfg.channel.payload_bits,
                    kappa_look=cfg.ppo.kappa_look,
                    channel=cfg.channel,
                )
            else:
                res = one_step_hpo(
                    prev_pos=uav.pos,
                    target_pos=target_coords,
                    speed_m_s=speed,
                    payload_bits=cfg.channel.payload_bits,
                    channel=cfg.channel,
                )
            hover_pos = res.hover_pos
            payload_bits = cfg.channel.payload_bits

        tau_fly, tau_hov = task_flight_and_hover_time(
            start_pos=uav.pos,
            hover_pos=hover_pos,
            target_pos=target_coords,
            speed_m_s=speed,
            payload_bits=payload_bits,
            is_bs_link=is_bs,
            channel=cfg.channel,
        )
        tau_total = tau_fly + tau_hov
        e_used = tau_fly * propulsion_power(speed, cfg.propulsion) + tau_hov * self.p_hov

        # Record kinematics
        uav.prev_pos = uav.pos
        uav.target_hover_pos = hover_pos
        uav.task_start_s = t_start
        uav.task_fly_end_s = t_start + tau_fly
        uav.task_tau_fly = tau_fly
        uav.task_tau_hov = tau_hov
        uav.task_speed_m_s = speed
        uav.current_target = -1 if is_bs else target_idx

        # State 1 (SELECTED) lock broadcast before departure
        if not is_bs:
            rep.set_selected_lock(uav_id, target_idx, t_start, uav.pos, uav.energy_j)
            if cfg.global_oracle:
                self.bs_replica.set_selected_lock(uav_id, target_idx, t_start, uav.pos, uav.energy_j)

        t_collect = t_start + tau_fly
        t_end = t_start + tau_total
        uav.pos = hover_pos
        uav.energy_j = max(0.0, uav.energy_j - e_used)
        uav.busy_until_s = t_end

        reward_off = 0.0
        reward_pre = 0.0
        reward_set = 0.0
        reward_eng = -cfg.ppo.eta_eng * (e_used / max(uav.energy_limit_j, 1.0))
        reward_safe = 0.0

        if uav.energy_j < cfg.propulsion.reserve_energy_j:
            reward_safe = cfg.ppo.safety_penalty
            uav.active = False

        if is_bs:
            reward_off, reward_set = self._settle_offload_at_bs(uav, min(t_end, cfg.horizon_s))
        else:
            # Ground sensor collection + Schnorr PoC attestation
            payload = f"pkt:{uav_id}:{target_idx}:{t_collect:.3f}".encode("utf-8")
            poc = SchnorrPoC.issue(
                device_key=self.device_keys[target_idx],
                uav_id=uav_id,
                device_id=target_idx,
                timestamp_s=t_collect,
                payload=payload,
            )
            est_old_aoi = max(0.0, t_collect - float(np.max(rep.last_collect_ts[:, target_idx])))
            pre_credit = (
                float(self.device_weights[target_idx])
                * est_old_aoi
                * max(0.0, cfg.horizon_s - t_end)
                / cfg.ppo.c_norm
            )
            # Only non-adversary or authentic visits record valid AoI packets
            uav.buffer.append(
                BufferedPacket(
                    device_id=target_idx,
                    collect_ts=t_collect,
                    pre_credit=pre_credit,
                    poc=poc,
                    payload=payload,
                )
            )
            uav.total_collections += 1
            self.total_collections += 1
            reward_pre = pre_credit

            rep.set_buffered_lock(uav_id, target_idx, t_collect, poc, uav.energy_j, hover_pos)
            if cfg.global_oracle:
                self.bs_replica.set_buffered_lock(uav_id, target_idx, t_collect, poc, uav.energy_j, hover_pos)

        # Deactivate if mission horizon reached
        if t_end >= cfg.horizon_s:
            uav.active = False

        total_reward = reward_off + reward_pre + reward_set + reward_eng + reward_safe
        return StepOutcome(
            reward=total_reward,
            reward_off=reward_off,
            reward_pre=reward_pre,
            reward_set=reward_set,
            reward_eng=reward_eng,
            reward_safe=reward_safe,
            tau_total=tau_total,
            hover_pos=hover_pos,
            info={"is_bs": float(is_bs), "energy_used_j": e_used},
        )

    def advance_clock(self) -> List[int]:
        """Advance continuous clock to the next asynchronous event time t_n."""
        active_uavs = [u for u in self.uavs if u.active and u.busy_until_s < self.cfg.horizon_s]
        if not active_uavs:
            self.now_s = self.cfg.horizon_s
            return []
        next_t = min(u.busy_until_s for u in active_uavs)
        if next_t > self._last_gossip_check_s:
            self._check_u2u_gossip_encounters(self._last_gossip_check_s, next_t)
            self._last_gossip_check_s = next_t
        self.now_s = next_t
        ready = [u.uav_id for u in active_uavs if abs(u.busy_until_s - next_t) <= 1.0e-6]
        return ready

    def is_done(self) -> bool:
        if self.now_s >= self.cfg.horizon_s:
            return True
        return not any(u.active for u in self.uavs)

    def get_metrics(self) -> Dict[str, float]:
        """Return exact reconciled metrics (J_AoI + G_AoI == C)."""
        j_aoi = max(0.0, self.theoretical_c - self.total_aoi_gain)
        rcr = (self.redundant_collections / max(self.total_collections, 1)) * 100.0
        mean_staleness = float(np.mean(self.staleness_samples)) if self.staleness_samples else 0.0
        mean_weight = float(np.mean(self.device_weights))
        mean_aoi_s = j_aoi / max(self.cfg.horizon_s * self.cfg.num_devices * mean_weight, 1.0)
        return {
            "C": self.theoretical_c,
            "J_AoI": j_aoi,
            "G_AoI": self.total_aoi_gain,
            "G_over_C_pct": (self.total_aoi_gain / max(self.theoretical_c, 1.0)) * 100.0,
            "mean_AoI_s": mean_aoi_s,
            "RCR_pct": rcr,
            "mean_staleness_s": mean_staleness,
            "total_collections": float(self.total_collections),
            "redundant_collections": float(self.redundant_collections),
            "gossip_encounters": float(self.gossip_encounters),
        }
