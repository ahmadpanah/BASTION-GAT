"""Multi-seed evaluation, paired Wilcoxon signed-rank testing, and latency tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from bastion_gat.config import ExperimentConfig
from bastion_gat.training.ppo_trainer import BastionPPOTrainer


@dataclass
class SummaryStats:
    mean: float
    std: float
    median: float
    n: int


def summarize(values: Sequence[float]) -> SummaryStats:
    arr = np.asarray(values, dtype=np.float64)
    return SummaryStats(
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        median=float(np.median(arr)),
        n=len(arr),
    )


def wilcoxon_paired_test(sample_a: Sequence[float], sample_b: Sequence[float]) -> Dict[str, float]:
    """Paired two-sided Wilcoxon signed-rank test (Section 5.1)."""
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:
        raise ImportError("scipy is required for Wilcoxon signed-rank testing") from exc
    stat, p_val = wilcoxon(sample_a, sample_b, alternative="two-sided")
    return {"statistic": float(stat), "p_value": float(p_val)}


def evaluate_checkpoint(
    cfg: ExperimentConfig,
    checkpoint_path: str | None = None,
    num_episodes: int = 100,
    seed_offset: int = 10_000,
    device: str = "cpu",
) -> Dict[str, SummaryStats]:
    """Evaluate a BASTION-GAT policy across held-out disjoint topologies."""
    trainer = BastionPPOTrainer(cfg, device=device)
    if checkpoint_path is not None:
        trainer.load(checkpoint_path)

    metrics_log: Dict[str, List[float]] = {
        "J_AoI": [],
        "G_AoI": [],
        "G_over_C_pct": [],
        "mean_AoI_s": [],
        "RCR_pct": [],
        "mean_staleness_s": [],
    }
    for ep in range(num_episodes):
        _, m = trainer.collect_episode(seed=seed_offset + ep, deterministic=True)
        for k in metrics_log:
            metrics_log[k].append(m[k])

    return {k: summarize(v) for k, v in metrics_log.items()}
