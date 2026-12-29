"""Unit tests for Schnorr PoC signatures and PIEA Byzantine auditing."""

import math

from bastion_gat.config import SecurityConfig
from bastion_gat.crypto_piea import (
    PIEAuditor,
    SchnorrKeyPair,
    SchnorrPoC,
    compute_stealth_isolation_tours,
    trust_after_n_tours,
)


def test_schnorr_poc_roundtrip_and_tamper_rejection() -> None:
    dev_kp = SchnorrKeyPair.from_seed("sensor-7")
    poc = SchnorrPoC.issue(dev_kp, uav_id=1, device_id=7, timestamp_s=123.45, payload=b"temp=42.1")
    assert poc.verify(dev_kp.pk)
    assert len(poc.signature.to_bytes()) == 64

    # Tampered timestamp must fail verification
    tampered = SchnorrPoC(
        uav_id=poc.uav_id,
        device_id=poc.device_id,
        timestamp_s=124.0,
        payload_hash=poc.payload_hash,
        signature=poc.signature,
    )
    assert not tampered.verify(dev_kp.pk)


def test_stealth_isolation_bounds_match_paper() -> None:
    sec = SecurityConfig()
    # Single-tour isolation at eps = 0.78 -> chi(1) = exp(-3.5) ~ 0.0302
    c_dropout = trust_after_n_tours(0.78, 1, sec)
    assert math.isclose(c_dropout, math.exp(-3.5), rel_tol=1e-6)
    assert compute_stealth_isolation_tours(0.78, sec) == 1.0

    # Two-tour isolation at eps = 0.15
    assert compute_stealth_isolation_tours(0.15, sec) == 2.0
    assert trust_after_n_tours(0.15, 1, sec) > 0.5
    assert trust_after_n_tours(0.15, 2, sec) < 0.5

    # Seven-tour isolation at eps = 0.10
    assert compute_stealth_isolation_tours(0.10, sec) == 7.0
    assert trust_after_n_tours(0.10, 7, sec) < 0.5


def test_piea_isolates_fake_energy_dropout() -> None:
    dev_kp = SchnorrKeyPair.from_seed("sensor-0")
    auditor = PIEAuditor()
    poc = SchnorrPoC.issue(dev_kp, uav_id=0, device_id=0, timestamp_s=60.0, payload=b"data")
    res = auditor.audit_offload(
        bs_pos=(1500.0, 1500.0),
        device_positions=[(1800.0, 1800.0)],
        device_pub_keys=[dev_kp.pk],
        poc_tokens=[poc],
        t_dep=0.0,
        t_arr=120.0,
        prev_energy_j=500_000.0,
        reported_energy_j=25_000.0,  # Fake Energy-Dropout attack
        prev_trust=1.0,
    )
    assert res.isolated
    assert res.new_trust < 0.5
    assert res.substituted_energy_j is not None
