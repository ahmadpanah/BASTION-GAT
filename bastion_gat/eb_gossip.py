"""Epidemic-Blackboard Hybrid Gossip (EB-Gossip) with 3-state buffer locking
and graceful age-ordered unmasking fallback.

Implements Equations (13)-(14) from Section 4.3 of the BASTION-GAT paper.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bastion_gat.config import SecurityConfig
from bastion_gat.crypto_piea import SchnorrPoC


class LockState(IntEnum):
    UNLOCKED = 0
    SELECTED = 1  # Unproven lock (max 1 per UAV swarm-wide, expires after T_lock_max)
    BUFFERED = 2  # PoC-attested lock carrying device signature sigma_k


class EBGossipReplica:
    """Fleet coordination memory replica I~^m maintained by UAV m (or master I^{BS})."""

    def __init__(
        self,
        owner_id: int,
        num_uavs: int,
        num_devices: int,
        init_energies_j: Sequence[float],
        bs_pos: Tuple[float, float],
        security: SecurityConfig = SecurityConfig(),
    ) -> None:
        self.owner_id = owner_id
        self.num_uavs = num_uavs
        self.num_devices = num_devices
        self.security = security

        # Matrix components from Eq. (13)
        self.last_collect_ts = np.zeros((num_uavs, num_devices), dtype=np.float64)  # L~^m
        self.energies_j = np.array(init_energies_j, dtype=np.float64)  # J~^m
        self.vector_clock = np.zeros(num_uavs, dtype=np.float64)  # Upsilon~^m
        self.locks = np.zeros((num_uavs, num_devices), dtype=np.int8)  # B~^m in {0, 1, 2}
        self.positions = np.tile(np.array(bs_pos, dtype=np.float64), (num_uavs, 1))  # P~^m
        self.trust = np.ones(num_uavs, dtype=np.float64)  # chi^m in [0, 1]

        # PoC proofs attached to State 2 (BUFFERED) locks: (uav_id, dev_id) -> SchnorrPoC
        self.lock_proofs: Dict[Tuple[int, int], SchnorrPoC] = {}
        # Timestamp when each lock was acquired (for T_lock_max expiry)
        self.lock_timestamps = np.zeros((num_uavs, num_devices), dtype=np.float64)

    def staleness(self, peer_id: int, now_s: float) -> float:
        """Memory staleness age delta_{j,n}^m = t_n - Upsilon~_j^m."""
        return max(0.0, now_s - float(self.vector_clock[peer_id]))

    def mean_staleness(self, now_s: float, exclude_self: bool = True) -> float:
        ages = [
            self.staleness(j, now_s)
            for j in range(self.num_uavs)
            if not (exclude_self and j == self.owner_id)
        ]
        return float(np.mean(ages)) if ages else 0.0

    def set_selected_lock(
        self,
        uav_id: int,
        device_id: int,
        now_s: float,
        pos: Tuple[float, float],
        energy_j: float,
    ) -> None:
        """Transition target to State 1 (SELECTED), enforcing single-unproven-lock rule."""
        if self.security.max_unproven_locks_per_uav == 1:
            # Clear any previous State 1 unproven locks by this UAV
            prev_selected = np.where(self.locks[uav_id] == int(LockState.SELECTED))[0]
            for prev_k in prev_selected:
                self.locks[uav_id, prev_k] = int(LockState.UNLOCKED)
                self.lock_timestamps[uav_id, prev_k] = 0.0
        self.locks[uav_id, device_id] = int(LockState.SELECTED)
        self.lock_timestamps[uav_id, device_id] = now_s
        self.positions[uav_id] = pos
        self.energies_j[uav_id] = energy_j
        self.vector_clock[uav_id] = now_s

    def set_buffered_lock(
        self,
        uav_id: int,
        device_id: int,
        collect_ts: float,
        poc: Optional[SchnorrPoC],
        energy_j: float,
        pos: Tuple[float, float],
    ) -> None:
        """Transition target to State 2 (BUFFERED) with optional PoC attestation."""
        self.locks[uav_id, device_id] = int(LockState.BUFFERED)
        self.lock_timestamps[uav_id, device_id] = collect_ts
        self.last_collect_ts[uav_id, device_id] = max(self.last_collect_ts[uav_id, device_id], collect_ts)
        if poc is not None:
            self.lock_proofs[(uav_id, device_id)] = poc
        self.positions[uav_id] = pos
        self.energies_j[uav_id] = energy_j
        self.vector_clock[uav_id] = collect_ts

    def clear_uav_locks(self, uav_id: int, now_s: float) -> None:
        """Clear all locks belonging to uav_id upon BS offload or trust isolation."""
        self.locks[uav_id, :] = int(LockState.UNLOCKED)
        self.lock_timestamps[uav_id, :] = 0.0
        to_remove = [key for key in self.lock_proofs if key[0] == uav_id]
        for key in to_remove:
            del self.lock_proofs[key]
        self.vector_clock[uav_id] = now_s

    def merge_from(
        self,
        other: "EBGossipReplica",
        device_pub_keys: Optional[Sequence[Tuple[int, int]]] = None,
        verify_signatures: bool = True,
        copy_locks: bool = True,
    ) -> int:
        """Opportunistic vector-clock encounter merge (Eq. 14). Returns rows updated."""
        rows_updated = 0
        for u in range(self.num_uavs):
            if other.vector_clock[u] <= self.vector_clock[u]:
                continue
            # Never allow peer gossip to raise a previously isolated peer's trust
            # beyond the minimum known trust unless synced from the trusted BS
            merged_trust = min(float(self.trust[u]), float(other.trust[u])) if other.owner_id != -1 else float(other.trust[u])

            self.last_collect_ts[u] = other.last_collect_ts[u].copy()
            self.energies_j[u] = other.energies_j[u]
            self.vector_clock[u] = other.vector_clock[u]
            self.positions[u] = other.positions[u].copy()
            self.trust[u] = merged_trust

            if copy_locks:
                new_locks = np.zeros(self.num_devices, dtype=np.int8)
                new_lock_ts = np.zeros(self.num_devices, dtype=np.float64)
                unproven_count = 0
                for k in range(self.num_devices):
                    state = int(other.locks[u, k])
                    if state == int(LockState.SELECTED):
                        if unproven_count < self.security.max_unproven_locks_per_uav:
                            new_locks[k] = int(LockState.SELECTED)
                            new_lock_ts[k] = other.lock_timestamps[u, k]
                            unproven_count += 1
                    elif state == int(LockState.BUFFERED):
                        poc = other.lock_proofs.get((u, k))
                        if not verify_signatures or device_pub_keys is None:
                            new_locks[k] = int(LockState.BUFFERED)
                            new_lock_ts[k] = other.lock_timestamps[u, k]
                            if poc is not None:
                                self.lock_proofs[(u, k)] = poc
                        elif poc is not None and 0 <= k < len(device_pub_keys) and poc.verify(device_pub_keys[k]):
                            new_locks[k] = int(LockState.BUFFERED)
                            new_lock_ts[k] = other.lock_timestamps[u, k]
                            self.lock_proofs[(u, k)] = poc
                self.locks[u] = new_locks
                self.lock_timestamps[u] = new_lock_ts
            rows_updated += 1
        return rows_updated

    def sync_from_bs(self, bs_replica: "EBGossipReplica") -> None:
        """Authoritative snapshot download from the trusted BS (owner_id == -1)."""
        self.last_collect_ts = bs_replica.last_collect_ts.copy()
        self.energies_j = bs_replica.energies_j.copy()
        self.vector_clock = bs_replica.vector_clock.copy()
        self.locks = bs_replica.locks.copy()
        self.lock_timestamps = bs_replica.lock_timestamps.copy()
        self.positions = bs_replica.positions.copy()
        self.trust = bs_replica.trust.copy()
        self.lock_proofs = dict(bs_replica.lock_proofs)

    def build_action_mask(
        self,
        uav_id: int,
        now_s: float,
        has_buffered_packets: bool,
        use_buffer_lock: bool = True,
        allow_bs: bool = True,
    ) -> np.ndarray:
        """Compute upper-layer binary action mask Z_n(k) of length K + 1 (last index = BS).

        Suppresses device k if any trusted peer j != uav_id holds an active, unexpired
        lock (State 1 or State 2). If all devices are masked:
          - If buffer is non-empty, force return to BS.
          - Else, sequentially unmask the stalest locked device(s).
        """
        mask = np.ones(self.num_devices + 1, dtype=np.float32)
        if not allow_bs:
            mask[self.num_devices] = 0.0

        if not use_buffer_lock:
            return mask

        lock_age = np.full(self.num_devices, -1.0, dtype=np.float64)
        for k in range(self.num_devices):
            for j in range(self.num_uavs):
                if j == uav_id:
                    continue
                if self.trust[j] < self.security.chi_th:
                    continue
                if self.locks[j, k] <= 0:
                    continue
                age = now_s - float(self.lock_timestamps[j, k])
                if age <= self.security.t_lock_max_s:
                    mask[k] = 0.0
                    lock_age[k] = max(lock_age[k], age)

        # Graceful fallback when all ground devices are masked
        if float(np.sum(mask[: self.num_devices])) == 0.0:
            if has_buffered_packets and allow_bs:
                mask[: self.num_devices] = 0.0
                mask[self.num_devices] = 1.0
            else:
                # Unmask the stalest locked device (deterministic age-ordered fallback)
                stalest_k = int(np.argmax(lock_age))
                mask[stalest_k] = 1.0
        return mask

    def estimated_beacon_bytes(self) -> int:
        """Compute exact EB-Gossip beacon size matching Section 4.6 (2,034 B at M=6, K=60)."""
        ts_bytes = self.num_uavs * self.num_devices * 4  # float32 timestamps
        lock_bytes = (self.num_uavs * self.num_devices + 3) // 4  # 2 bits per lock state
        meta_bytes = self.num_uavs * 20  # vector clock + energy + pos + trust
        sig_bytes = 6 * 64  # up to 6 active Schnorr PoC signatures (64 B each)
        return ts_bytes + lock_bytes + meta_bytes + sig_bytes
