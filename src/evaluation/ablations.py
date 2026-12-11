"""The two frozen ablations (System Specification Section 8, exactly three ablations total -- #1 is simply
MAO vs. Baseline A, already covered by retrieval.py + statistics.py's paired comparison on their
score matrices; #2 and #3 are below). Both are ordinary TrainingHyperparameters variants --
src/learning/training_engine.py's train() already supports them directly, so this module doesn't
reimplement training, only names the two frozen configurations precisely and provides the
comparison/analysis step once both runs exist.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from src.evaluation.statistics import paired_bootstrap_ci
from src.learning.hyperparameters import TrainingHyperparameters

# Matches the large-tau magnitude Phase 2's own N=M=1 consistency tests validated
# (tests/test_n_eq_m_eq_1_consistency.py) -- not an arbitrarily different notion of "very large."
FORCED_BALANCED_TAU_MAGNITUDE = 1.0e6


def forced_balanced_hyperparameters(base: TrainingHyperparameters) -> TrainingHyperparameters:
    """System Specification Section 8 ablation 2: same as `base` except tau_1, tau_2 set very large,
    approximating the hard-marginal/balanced limit -- tests whether Axiom A5 (mass flexibility)
    is doing real work."""
    return dataclasses.replace(
        base, tau1=FORCED_BALANCED_TAU_MAGNITUDE, tau2=FORCED_BALANCED_TAU_MAGNITUDE
    )


def fixed_epsilon_hyperparameters(base: TrainingHyperparameters, fixed_epsilon: float) -> TrainingHyperparameters:
    """System Specification Section 8 ablation 3: same as `base` except epsilon is held at a single fixed
    value for the whole run (epsilon_start == epsilon_floor), rather than the frozen v1
    cosine-decay schedule -- tests whether the Section 5 scheduling decision matters."""
    return dataclasses.replace(base, epsilon_start=fixed_epsilon, epsilon_floor=fixed_epsilon)


def compare_ablation_runs(
    per_query_hits_a: np.ndarray,
    per_query_hits_b: np.ndarray,
    ablation_name: str,
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Paired bootstrap CI (src/evaluation/statistics.py) on the difference between two ablation
    variants' per-query retrieval hits, labeled for saving to results/tables/."""
    result = paired_bootstrap_ci(
        per_query_hits_a, per_query_hits_b, n_resamples=n_resamples, confidence=confidence, seed=seed
    )
    result["ablation"] = ablation_name
    return result
