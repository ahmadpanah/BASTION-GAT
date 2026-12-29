"""Unit tests for EB-Gossip beacon sizing, locking, and graceful fallback."""

import numpy as np

from bastion_gat.crypto_piea import SchnorrKeyPair, SchnorrPoC
from bastion_gat.eb_gossip import EBGossipReplica, LockState


def test_beacon_size_matches_paper() -> None:
    rep = EBGossipReplica(
        owner_id=0,
        num_uavs=6,
        num_devices=60,
        init_energies_j=[500_000.0] * 6,
        bs_pos=(1500.0, 1500.0),
    )
    assert rep.estimated_beacon_bytes() == 2034


def test_single_unproven_lock_and_graceful_fallback() -> None:
    rep = EBGossipReplica(
        owner_id=0,
        num_uavs=2,
        num_devices=3,
        init_energies_j=[500_000.0, 500_000.0],
        bs_pos=(1000.0, 1000.0),
    )
    # Two consecutive SELECTED locks by UAV 1 -> only latest remains active
    rep.set_selected_lock(1, 0, now_s=10.0, pos=(1000.0, 1000.0), energy_j=490_000.0)
    rep.set_selected_lock(1, 1, now_s=20.0, pos=(1100.0, 1000.0), energy_j=480_000.0)
    assert rep.locks[1, 0] == int(LockState.UNLOCKED)
    assert rep.locks[1, 1] == int(LockState.SELECTED)

    # Lock all 3 targets as BUFFERED by UAV 1 with distinct timestamps
    kp = [SchnorrKeyPair.from_seed(f"d-{k}") for k in range(3)]
    for k, ts in enumerate([10.0, 50.0, 90.0]):
        poc = SchnorrPoC.issue(kp[k], 1, k, ts, b"ok")
        rep.set_buffered_lock(1, k, ts, poc, 450_000.0, (1000.0, 1000.0))

    # Graceful fallback with empty buffer unmasks stalest target (k=0, ts=10.0)
    mask = rep.build_action_mask(uav_id=0, now_s=100.0, has_buffered_packets=False, allow_bs=False)
    assert mask[0] == 1.0
    assert float(np.sum(mask[:3])) == 1.0
