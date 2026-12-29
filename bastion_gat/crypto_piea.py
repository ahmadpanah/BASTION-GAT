"""Two-tier Byzantine auditing:
  Tier 1: Device-signed Schnorr Proof-of-Collection (PoC) tokens.
  Tier 2: Physics-Informed Energy Auditor (PIEA) with multi-tour isolation bounds.

Uses standard secp256k1 Schnorr signatures (BIP-340-style challenge hashing) in pure
Python so there are zero fragile C-extension requirements. For production / Jetson
benchmarking, an optional Ed25519/libsecp256k1 backend can be swapped in behind the
same interface.

Implements Equations (15)-(21) from Section 4.4 of the BASTION-GAT paper.
"""

from __future__ import annotations

import hashlib
import math
import secrets
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from bastion_gat.config import ChannelConfig, PropulsionConfig, SecurityConfig
from bastion_gat.physics import (
    achievable_throughput_bps,
    hover_power,
    linear_throughput_bps,
    max_endurance_speed,
    propulsion_power,
)

# secp256k1 domain parameters
_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
_G = (_GX, _GY)
_INF: Optional[Tuple[int, int]] = None


def _point_add(
    p1: Optional[Tuple[int, int]],
    p2: Optional[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2 and y1 != y2:
        return None
    if x1 == x2:
        m = (3 * x1 * x1 * pow(2 * y1, -1, _P)) % _P
    else:
        m = ((y2 - y1) * pow(x2 - x1, -1, _P)) % _P
    x3 = (m * m - x1 - x2) % _P
    y3 = (m * (x1 - x3) - y1) % _P
    return (x3, y3)


def _point_mul(k: int, point: Optional[Tuple[int, int]] = _G) -> Optional[Tuple[int, int]]:
    k = k % _N
    if k == 0 or point is None:
        return None
    result: Optional[Tuple[int, int]] = None
    addend: Optional[Tuple[int, int]] = point
    while k:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def _hash_challenge(rx: int, pub_x: int, msg: bytes) -> int:
    h = hashlib.sha256()
    h.update(b"BASTION-GAT-SCHNORR-V1")
    h.update(rx.to_bytes(32, "big"))
    h.update(pub_x.to_bytes(32, "big"))
    h.update(msg)
    return int.from_bytes(h.digest(), "big") % _N


@dataclass(frozen=True)
class SchnorrSignature:
    r_x: int
    r_y: int
    s: int

    def to_bytes(self) -> bytes:
        """Compact 64-byte encoding (32-byte R.x + 32-byte s)."""
        return self.r_x.to_bytes(32, "big") + self.s.to_bytes(32, "big")


class SchnorrKeyPair:
    """Elliptic-curve Schnorr key pair provisioned to IoT devices, UAVs, and BS."""

    def __init__(self, secret_key: Optional[int] = None) -> None:
        if secret_key is None:
            secret_key = secrets.randbelow(_N - 1) + 1
        self.sk = int(secret_key) % _N
        if self.sk == 0:
            self.sk = 1
        pub = _point_mul(self.sk, _G)
        assert pub is not None
        self.pk: Tuple[int, int] = pub

    @classmethod
    def from_seed(cls, seed_label: str) -> "SchnorrKeyPair":
        digest = hashlib.sha256(seed_label.encode("utf-8")).digest()
        sk = (int.from_bytes(digest, "big") % (_N - 1)) + 1
        return cls(secret_key=sk)

    def sign(self, msg: bytes, nonce: Optional[int] = None) -> SchnorrSignature:
        if nonce is None:
            # Deterministic RFC 6979-style nonce derived from sk + msg
            k_hash = hashlib.sha256(self.sk.to_bytes(32, "big") + msg).digest()
            k = (int.from_bytes(k_hash, "big") % (_N - 1)) + 1
        else:
            k = int(nonce) % _N
        r_pt = _point_mul(k, _G)
        assert r_pt is not None
        e = _hash_challenge(r_pt[0], self.pk[0], msg)
        s = (k + e * self.sk) % _N
        return SchnorrSignature(r_x=r_pt[0], r_y=r_pt[1], s=s)

    @staticmethod
    def verify(pub_key: Tuple[int, int], msg: bytes, sig: SchnorrSignature) -> bool:
        if not (1 <= sig.s < _N):
            return False
        if not (0 <= sig.r_x < _P and 0 <= sig.r_y < _P):
            return False
        r_pt = (sig.r_x, sig.r_y)
        e = _hash_challenge(sig.r_x, pub_key[0], msg)
        lhs = _point_mul(sig.s, _G)
        rhs = _point_add(r_pt, _point_mul(e, pub_key))
        return lhs is not None and rhs is not None and lhs == rhs


@dataclass(frozen=True)
class SchnorrPoC:
    """Proof-of-Collection token issued by ground device k to UAV m (Section 4.4.1)."""

    uav_id: int
    device_id: int
    timestamp_s: float
    payload_hash: bytes
    signature: SchnorrSignature

    @staticmethod
    def canonical_message(
        uav_id: int,
        device_id: int,
        timestamp_s: float,
        payload_hash: bytes,
    ) -> bytes:
        ts_ms = int(round(timestamp_s * 1000.0))
        return f"{uav_id}|{device_id}|{ts_ms}|".encode("utf-8") + payload_hash

    @classmethod
    def issue(
        cls,
        device_key: SchnorrKeyPair,
        uav_id: int,
        device_id: int,
        timestamp_s: float,
        payload: bytes,
    ) -> "SchnorrPoC":
        p_hash = hashlib.sha256(payload).digest()
        msg = cls.canonical_message(uav_id, device_id, timestamp_s, p_hash)
        sig = device_key.sign(msg)
        return cls(
            uav_id=uav_id,
            device_id=device_id,
            timestamp_s=timestamp_s,
            payload_hash=p_hash,
            signature=sig,
        )

    def verify(self, device_pub_key: Tuple[int, int]) -> bool:
        msg = self.canonical_message(self.uav_id, self.device_id, self.timestamp_s, self.payload_hash)
        return SchnorrKeyPair.verify(device_pub_key, msg, self.signature)


@dataclass(frozen=True)
class AuditResult:
    expected_energy_j: float
    min_energy_j: float
    reported_energy_drop_j: float
    discrepancy: float
    prev_trust: float
    new_trust: float
    kinematic_valid: bool
    poc_valid: bool
    isolated: bool
    substituted_energy_j: Optional[float]


def trust_after_n_tours(
    discrepancy: float,
    num_tours: int,
    security: SecurityConfig = SecurityConfig(),
) -> float:
    """Eq. (20): chi_m(n) = exp(-n * eta_trust * max(0, eps_eng - eps_tol))."""
    excess = max(0.0, discrepancy - security.eps_tol)
    return math.exp(-num_tours * security.eta_trust * excess)


def compute_stealth_isolation_tours(
    discrepancy: float,
    security: SecurityConfig = SecurityConfig(),
) -> float:
    """Eq. (21): Exact consecutive tours required for strict isolation chi_m(n) < chi_th."""
    excess = discrepancy - security.eps_tol
    if excess <= 0.0:
        return float("inf")
    denom = security.eta_trust * excess
    target = -math.log(security.chi_th)  # ln(2) when chi_th = 0.5
    return float(math.floor(target / denom) + 1)


class PIEAuditor:
    """Tier 2 Physics-Informed Energy Auditor running at the trusted ground BS."""

    def __init__(
        self,
        channel: ChannelConfig = ChannelConfig(),
        propulsion: PropulsionConfig = PropulsionConfig(),
        security: SecurityConfig = SecurityConfig(),
    ) -> None:
        self.channel = channel
        self.propulsion = propulsion
        self.security = security
        self._v_me, self._p_me = max_endurance_speed(propulsion)
        self._p_hov = hover_power(propulsion)
        self._r_safe_bps = linear_throughput_bps(channel.r_max_safe_m, channel)
        self._r_bs_bps = achievable_throughput_bps(0.0, is_bs_link=True, channel=channel)

    def estimate_tour_energy(
        self,
        bs_pos: Tuple[float, float],
        device_positions: Sequence[Tuple[float, float]],
        verified_visits: Sequence[Tuple[int, float]],
        t_dep: float,
        t_arr: float,
        num_offloaded_packets: int,
    ) -> Tuple[float, float, bool]:
        """Compute (E_hat_tour, E_min_tour, kinematic_valid) via Eqs. (16)-(18)."""
        duration = max(t_arr - t_dep, 0.0)
        e_min = duration * self._p_me
        if len(verified_visits) == 0:
            return e_min, e_min, False

        tau_hov_dev = self.channel.payload_bits / max(self._r_safe_bps, 1.0)
        tau_hov_bs = (num_offloaded_packets * self.channel.payload_bits) / max(self._r_bs_bps, 1.0)

        waypoints: List[Tuple[float, float]] = [bs_pos]
        timestamps: List[float] = [t_dep]
        for dev_id, ts in verified_visits:
            waypoints.append(device_positions[dev_id])
            timestamps.append(ts)
        waypoints.append(bs_pos)
        timestamps.append(t_arr)

        num_legs = len(verified_visits) + 1
        e_fly_total = 0.0
        kinematic_valid = True

        for i in range(1, num_legs + 1):
            if i == 1:
                tau_fly = timestamps[1] - timestamps[0]
            else:
                tau_fly = (timestamps[i] - timestamps[i - 1]) - tau_hov_dev
            if tau_fly <= 1.0e-6:
                kinematic_valid = False
                break
            dx = waypoints[i][0] - waypoints[i - 1][0]
            dy = waypoints[i][1] - waypoints[i - 1][1]
            dist = math.hypot(dx, dy)
            v_hat = dist / tau_fly
            if v_hat > self.propulsion.v_max + self.security.delta_v_m_s:
                kinematic_valid = False
                break
            e_fly_total += tau_fly * propulsion_power(v_hat, self.propulsion)

        if not kinematic_valid:
            return e_min, e_min, False

        e_hov_total = (len(verified_visits) * tau_hov_dev + tau_hov_bs) * self._p_hov
        e_hat = e_fly_total + e_hov_total
        return e_hat, e_min, True

    def audit_offload(
        self,
        bs_pos: Tuple[float, float],
        device_positions: Sequence[Tuple[float, float]],
        device_pub_keys: Sequence[Tuple[int, int]],
        poc_tokens: Sequence[SchnorrPoC],
        t_dep: float,
        t_arr: float,
        prev_energy_j: float,
        reported_energy_j: float,
        prev_trust: float,
    ) -> AuditResult:
        """Execute Tier 1 PoC verification + Tier 2 PIEA energy audit and trust update."""
        poc_valid = True
        verified_visits: List[Tuple[int, float]] = []
        for token in poc_tokens:
            if 0 <= token.device_id < len(device_pub_keys) and token.verify(device_pub_keys[token.device_id]):
                verified_visits.append((token.device_id, token.timestamp_s))
            else:
                poc_valid = False

        verified_visits.sort(key=lambda item: item[1])
        e_hat, e_min, kinematic_valid = self.estimate_tour_energy(
            bs_pos=bs_pos,
            device_positions=device_positions,
            verified_visits=verified_visits,
            t_dep=t_dep,
            t_arr=t_arr,
            num_offloaded_packets=len(verified_visits),
        )

        # If PoC failed or kinematics violated, default expected energy to E_min
        effective_expected = e_hat if (poc_valid and kinematic_valid) else e_min
        reported_drop = max(prev_energy_j - reported_energy_j, 0.0)
        denom = max(effective_expected, e_min, 1.0)
        discrepancy = abs(reported_drop - effective_expected) / denom

        # Eq. (19): exponential trust decay beyond tolerance deadband
        excess = max(0.0, discrepancy - self.security.eps_tol)
        new_trust = prev_trust * math.exp(-self.security.eta_trust * excess)
        isolated = new_trust < self.security.chi_th

        substituted_energy: Optional[float] = None
        if isolated or not poc_valid or not kinematic_valid:
            substituted_energy = max(prev_energy_j - effective_expected, 0.0)

        return AuditResult(
            expected_energy_j=effective_expected,
            min_energy_j=e_min,
            reported_energy_drop_j=reported_drop,
            discrepancy=discrepancy,
            prev_trust=prev_trust,
            new_trust=new_trust,
            kinematic_valid=kinematic_valid,
            poc_valid=poc_valid,
            isolated=isolated,
            substituted_energy_j=substituted_energy,
        )
