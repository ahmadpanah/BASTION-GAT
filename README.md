# BASTION-GAT

**Byzantine-Audited Swarm Trajectory planning via Indirect Opportunistic Networks and Graph Attention Topologies**

Official PyTorch reference implementation and interactive simulation workbench for:

> Seyed Hossein Ahmadpanah and AhmadReza Montazerolghaem, *"Trust-Scaled Bipartite Graph Attention and Hybrid Gossip for Scalable Swarm Trajectory Planning in Contested Aerial Networks"*, *Expert Systems with Applications*.

[![CI](https://github.com/ahmadpanah/BASTION-GAT/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmadpanah/BASTION-GAT/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C.svg)](https://pytorch.org/)

---

## Highlights

- **Epidemic-Blackboard Hybrid Gossip (EB-Gossip)** — Dual-mode vector-clock synchronization (`d_u2u = 200 m`) with 3-state active buffer locks (`UNLOCKED / SELECTED / BUFFERED`) and graceful age-ordered unmasking fallback. Cuts redundant collections from **14.2% to 1.8%**.
- **Permutation-Invariant Bipartite HetGAT** — Trust-scaled bidirectional attention (`d_h = 64`, `H = 4` heads) and pointer head `z_k` whose parameter count is independent of fleet size `M` and sensor count `K`. Transfers zero-shot from `M=3` to `M=6` within **2.1%** of native training.
- **Closed-Form Lookahead TB-HPO** — O(1) two-step Triangle-Bisector Hovering Position Optimization inside the 5% Rayleigh-outage reliability disk (`r_max_safe = 142.5 m`). Achieves **0.12%** mean relative objective gap vs. exact SLSQP convex optimization.
- **Continuous-Time SMDP & CT-GAE** — Physical-time exponential discounting (`gamma_0 = 0.9995 s^-1`, `lambda_0 = 0.998 s^-1`) paired with telescoping credit-card reward decomposition.
- **Two-Tier Byzantine Auditing (Schnorr PoC + PIEA)** — Device-signed secp256k1 Schnorr Proof-of-Collection tokens paired with a Physics-Informed Energy Auditor against rotary-wing propulsion physics. Limits 1-of-4 non-adaptive attack AoI gain loss to **3.8%** (`19.0%` at 2-of-4).

---

## Repository Structure

```text
BASTION-GAT/
├── bastion_gat/
│   ├── config.py              # Table 3 parameters & Scenario A/B factories
│   ├── physics.py             # LoS/NLoS A2G channel, Rayleigh outage, P(v), AoI bound C
│   ├── tbhpo.py               # O(1) TB-HPO, 1-step HPO, numerical SLSQP verifier
│   ├── crypto_piea.py         # Schnorr PoC tokens & PIEA auditor + stealth isolation bound
│   ├── eb_gossip.py           # Vector-clock replica, 3-state locks, action mask fallback
│   ├── env.py                 # Event-driven asynchronous SMDP simulator
│   ├── evaluation.py          # Multi-seed evaluator & paired Wilcoxon signed-rank test
│   ├── models/
│   │   ├── hetgat.py          # Trust-scaled Bipartite HetGAT actor-critic
│   │   └── baselines.py       # AMTP flat MLP, WAOF greedy, SPGA K-means planner
│   └── training/
│       ├── ct_gae.py          # Continuous-time & step-index GAE
│       └── ppo_trainer.py     # Algorithm 1 event-driven PPO training loop
├── configs/                   # YAML experiment presets (Scenario A/B, zero-shot, Byzantine)
├── scripts/
│   ├── train.py               # CLI training entrypoint (with ablation flags)
│   ├── evaluate.py            # Native / zero-shot / adversarial evaluation CLI
│   ├── verify_physics.py      # Reproduces outage, OLS throughput fit, v_me/v_mr, n_iso
│   ├── verify_tbhpo.py        # Verifies closed-form TB-HPO against SLSQP (500 geometries)
│   └── benchmark_latency.py   # Measures HetGAT + TB-HPO per-decision latency
├── tests/                     # Pytest suite covering every module and paper invariant
├── .github/workflows/ci.yml   # Automated lint, physics verification, and pytest CI
├── CITATION.cff               # GitHub citation metadata
├── LICENSE                    # MIT License
├── Makefile                   # One-command workflows
├── pyproject.toml             # PEP 621 package metadata
└── requirements.txt
```

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/ahmadpanah/BASTION-GAT.git
cd BASTION-GAT
pip install -e ".[dev]"
```

### 2. Verify Paper Physics, TB-HPO, and Unit Tests
```bash
python scripts/verify_physics.py
python scripts/verify_tbhpo.py
pytest -v
```

### 3. Train & Evaluate
```bash
# Train BASTION-GAT on Scenario B (M=3, K=60, T=3000s)
python scripts/train.py --scenario b --num-uavs 3 --num-devices 60 --horizon 3000 --episodes 50

# Zero-shot transfer evaluation from M=3 to M=6 UAVs
python scripts/evaluate.py --scenario b --num-uavs 6 --num-devices 60 --horizon 2400 \
  --checkpoint checkpoints/bastion_gat.pt --episodes 100

# Ablation example: disable EB-Gossip and Buffer Lock
python scripts/train.py --scenario b --no-ebgossip --no-buffer-lock --episodes 50

# Byzantine attack test (1 of 4 UAVs executing combined Phantom + Dropout)
python scripts/train.py --scenario b --num-uavs 4 --num-adversaries 1 --attack-mode combined
```

### 4. Benchmark Latency
```bash
python scripts/benchmark_latency.py
```

---

## Key Quantitative Results (10 Random Seeds, 1,000 Test Episodes)

| Experiment | Metric | AMTP | BASTION-GAT |
|---|---|---:|---:|
| Scenario A (`K=30`, 500–200 kJ) | `J_AoI` (×10⁷ s², ↓) | 3.62 ± 0.09 | **3.21 ± 0.07** |
| Scenario B (`T=2400–3600 s`) | Mean AoI Gain vs AMTP (↑) | — | **+11.5%** |
| Zero-Shot (`M=3 → 6, K=60`) | `G_AoI` (×10⁷ s², ↑) | N/A (Dim Err) | **14.12 ± 0.29** (2.1% gap to native) |
| EB-Gossip (`d_u2u = 200 m`) | Redundant Collection Rate (↓) | 14.2% | **1.8%** |
| Byzantine (`1/4` compromised) | AoI Gain Loss (↓) | — | **3.8%** (`19.0%` at `2/4`) |
| Embedded Onboard Latency | Jetson Orin NX (25 W) | — | **1.45 ms** (`1.42` HetGAT + `0.03` TB-HPO) |

---


