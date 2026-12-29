"""BASTION-GAT: Byzantine-Audited Swarm Trajectory planning via Indirect
Opportunistic Networks and Graph Attention Topologies.

Reference:
    Seyed Hossein Ahmadpanah and AhmadReza Montazerolghaem,
    "Trust-Scaled Bipartite Graph Attention and Hybrid Gossip for Scalable
    Swarm Trajectory Planning in Contested Aerial Networks,"
    Expert Systems with Applications.
"""

from bastion_gat.config import (
    ChannelConfig,
    ExperimentConfig,
    PPOConfig,
    PropulsionConfig,
    SecurityConfig,
    make_scenario_a_config,
    make_scenario_b_config,
)
from bastion_gat.crypto_piea import (
    PIEAuditor,
    SchnorrKeyPair,
    SchnorrPoC,
    compute_stealth_isolation_tours,
    trust_after_n_tours,
)
from bastion_gat.eb_gossip import EBGossipReplica, LockState
from bastion_gat.env import BastionEnv, ByzantineAttackType
from bastion_gat.physics import (
    linear_throughput_bps,
    max_endurance_speed,
    max_range_speed,
    outage_probability,
    propulsion_power,
    theoretical_aoi_bound,
)
from bastion_gat.tbhpo import (
    one_step_hpo,
    tb_hpo_closed_form,
    tb_hpo_objective,
    tb_hpo_slsqp,
)

__version__ = "1.0.0"

__all__ = [
    "BastionEnv",
    "ByzantineAttackType",
    "ChannelConfig",
    "EBGossipReplica",
    "ExperimentConfig",
    "LockState",
    "PIEAuditor",
    "PPOConfig",
    "PropulsionConfig",
    "SchnorrKeyPair",
    "SchnorrPoC",
    "SecurityConfig",
    "compute_stealth_isolation_tours",
    "linear_throughput_bps",
    "make_scenario_a_config",
    "make_scenario_b_config",
    "max_endurance_speed",
    "max_range_speed",
    "one_step_hpo",
    "outage_probability",
    "propulsion_power",
    "tb_hpo_closed_form",
    "tb_hpo_objective",
    "tb_hpo_slsqp",
    "theoretical_aoi_bound",
    "trust_after_n_tours",
]
