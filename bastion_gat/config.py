"""Configuration dataclasses matching Table 3 of the BASTION-GAT paper."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class ChannelConfig:
    """Air-to-ground probabilistic LoS/NLoS channel and Rayleigh fading parameters."""

    altitude_m: float = 100.0
    los_a: float = 10.0
    los_b: float = 0.6
    path_loss_exp: float = 2.2
    nlos_factor: float = 0.2
    mu0_db: float = -50.0
    noise_dbm: float = -110.0
    p_dev_dbm: float = 20.0
    p_uav_dbm: float = 25.0
    bandwidth_hz: float = 1.0e6
    mod_gap_db: float = 8.2
    snr_th_db: float = 16.0
    outage_limit: float = 0.05
    r_max_safe_m: float = 142.5
    # OLS linear throughput fit R(l) = g0 * l + g1 (R^2 = 0.994)
    g0_bps_per_m: float = -1.25e4
    g1_bps: float = 9.35e6
    payload_bits: float = 10.0e6  # 10 Mbits per device packet
    buffer_capacity: int = 15

    @property
    def mu0_linear(self) -> float:
        return 10.0 ** (self.mu0_db / 10.0)

    @property
    def noise_watts(self) -> float:
        return 10.0 ** ((self.noise_dbm - 30.0) / 10.0)

    @property
    def p_dev_watts(self) -> float:
        return 10.0 ** ((self.p_dev_dbm - 30.0) / 10.0)

    @property
    def p_uav_watts(self) -> float:
        return 10.0 ** ((self.p_uav_dbm - 30.0) / 10.0)

    @property
    def mod_gap_linear(self) -> float:
        return 10.0 ** (self.mod_gap_db / 10.0)

    @property
    def snr_th_linear(self) -> float:
        return 10.0 ** (self.snr_th_db / 10.0)


@dataclass(frozen=True)
class PropulsionConfig:
    """Rotary-wing propulsion energy model parameters (Zeng et al., 2019)."""

    p_b: float = 79.86  # Blade profile power (W)
    p_i: float = 88.63  # Induced hovering power (W)
    v_tip: float = 120.0  # Rotor tip speed (m/s)
    nu_0: float = 4.03  # Mean rotor induced velocity in hover (m/s)
    d_0: float = 0.6  # Fuselage drag ratio
    solidity: float = 0.05  # Rotor solidity s
    disc_area: float = 0.503  # Rotor disc area A_disc (m^2)
    air_density: float = 1.225  # rho (kg/m^3)
    v_min: float = 10.0  # Min flight speed (m/s)
    v_max: float = 25.0  # Max flight speed (m/s)
    reserve_energy_j: float = 20.0e3  # E_th = 20 kJ
    d_safe_m: float = 10.0  # Inter-UAV 3D separation (m)


@dataclass(frozen=True)
class SecurityConfig:
    """EB-Gossip, Schnorr PoC, and PIEA Byzantine auditing hyperparameters."""

    d_u2u_m: float = 200.0  # Opportunistic U2U gossip encounter radius
    t_lock_max_s: float = 180.0  # Lock expiration window
    chi_th: float = 0.5  # Trust score isolation threshold
    eta_trust: float = 5.0  # Exponential trust decay rate
    eps_tol: float = 0.08  # 8% PIEA discrepancy deadband
    delta_v_m_s: float = 2.0  # Kinematic velocity margin (m/s)
    max_unproven_locks_per_uav: int = 1  # Single-unproven-lock rule


@dataclass(frozen=True)
class PPOConfig:
    """HetGAT architecture, CT-GAE, and hierarchical PPO hyperparameters."""

    hidden_dim: int = 64
    num_heads: int = 4
    num_gat_layers: int = 1
    eps_stabilizer: float = 1.0e-6
    e_ref_j: float = 600.0e3
    d_map_ref_m: float = 3000.0 * math.sqrt(2.0)
    kappa_look: float = 0.6
    eta_eng: float = 0.01
    c_norm: float = 1.0e7
    safety_penalty: float = -5.0
    # Continuous-time discount & GAE trace decay (per second)
    gamma_0: float = 0.9995
    lambda_0: float = 0.998
    # Baseline step-index GAE factors
    gamma_base: float = 0.99
    lambda_base: float = 0.95
    # Optimization hyperparameters
    lr_actor: float = 1.0e-4
    lr_critic: float = 1.0e-3
    clip_eps: float = 0.2
    ppo_epochs: int = 5
    batch_size: int = 64
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5


@dataclass
class ExperimentConfig:
    """Full scenario + ablation configuration for training and evaluation."""

    name: str = "scenario_b"
    map_size_m: float = 3000.0
    num_uavs: int = 3
    num_devices: int = 60
    horizon_s: float = 3000.0
    energy_budgets_kj: List[float] = field(default_factory=lambda: [600.0, 400.0, 200.0])
    num_episodes: int = 75_000
    eval_episodes_per_seed: int = 100
    num_seeds: int = 10
    seed: int = 42
    # Initial AoI sampling range: U(0, 100) s
    init_aoi_range_s: Tuple[float, float] = (0.0, 100.0)
    weight_min: int = 1
    weight_max: int = 10
    # Ablation & protocol switches
    use_ct_gae: bool = True
    use_hetgat: bool = True
    use_tbhpo: bool = True
    use_ebgossip: bool = True
    use_buffer_lock: bool = True
    use_piea: bool = True
    global_oracle: bool = False
    # Byzantine adversary settings
    num_adversaries: int = 0
    attack_mode: str = "combined"  # "none" | "phantom" | "dropout" | "combined" | "stealth"
    stealth_discrepancy: float = 0.15
    # Sub-configs
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    propulsion: PropulsionConfig = field(default_factory=PropulsionConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    @property
    def bs_pos(self) -> Tuple[float, float]:
        half = self.map_size_m / 2.0
        return (half, half)

    @property
    def energy_budgets_j(self) -> List[float]:
        if len(self.energy_budgets_kj) == self.num_uavs:
            return [e * 1000.0 for e in self.energy_budgets_kj]
        base = self.energy_budgets_kj[0] * 1000.0
        return [base] * self.num_uavs


def make_scenario_a_config(
    num_devices: int = 30,
    uav2_energy_kj: float = 200.0,
    seed: int = 42,
) -> ExperimentConfig:
    """Scenario A: 2x2 km^2, M=2, K in {30,40,50}, T=3000 s."""
    return ExperimentConfig(
        name=f"scenario_a_K{num_devices}_E500_{int(uav2_energy_kj)}",
        map_size_m=2000.0,
        num_uavs=2,
        num_devices=num_devices,
        horizon_s=3000.0,
        energy_budgets_kj=[500.0, uav2_energy_kj],
        num_episodes=50_000,
        seed=seed,
    )


def make_scenario_b_config(
    num_uavs: int = 3,
    num_devices: int = 60,
    horizon_s: float = 3000.0,
    energy_budgets_kj: List[float] | None = None,
    seed: int = 42,
) -> ExperimentConfig:
    """Scenario B: 3x3 km^2, M in {3..6}, K in {60,90}, T in {2400,3000,3600} s."""
    if energy_budgets_kj is None:
        if num_uavs == 3:
            energy_budgets_kj = [600.0, 400.0, 200.0]
        else:
            energy_budgets_kj = [500.0] * num_uavs
    return ExperimentConfig(
        name=f"scenario_b_M{num_uavs}_K{num_devices}_T{int(horizon_s)}",
        map_size_m=3000.0,
        num_uavs=num_uavs,
        num_devices=num_devices,
        horizon_s=horizon_s,
        energy_budgets_kj=energy_budgets_kj,
        num_episodes=75_000,
        seed=seed,
    )
