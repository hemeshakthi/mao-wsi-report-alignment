"""Statistical testing (System Specification Section 8, verbatim requirements):
  - paired bootstrap resampling for retrieval-metric comparisons, reporting confidence intervals
    on the DIFFERENCE between systems, not just each system's own score.
  - Spearman rank correlation for both H1 and H2.
  - MANDATORY, EXPLICIT CAVEAT: the correspondence-recovery evaluation set is small (order of
    20-50 cases) by necessity; any statistical test run on it has genuinely limited power, and a
    non-significant result there must be reported as UNDERPOWERED, not as evidence the underlying
    hypothesis is false. This must appear in any generated report output, not be silently omitted
    -- every function below that touches correspondence-recovery data attaches it unconditionally.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

UNDERPOWERED_CAVEAT = (
    "System Specification Section 8, MANDATORY CAVEAT: the correspondence-recovery evaluation set is small "
    "(order of 20-50 cases) by necessity. Any statistical test run on it has genuinely limited "
    "power. A non-significant result here MUST be reported as UNDERPOWERED, not as evidence the "
    "underlying hypothesis is false."
)


def paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """CI on mean(values_a) - mean(values_b), resampling PAIRS (same indices for both arrays each
    resample) with replacement -- e.g. per-query retrieval hits/misses for two systems on the
    identical queries. Reports the difference's CI, not each system's own CI separately."""
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)
    if values_a.shape != values_b.shape:
        raise ValueError(f"values_a and values_b must have the same shape, got {values_a.shape} and {values_b.shape}")
    if values_a.ndim != 1:
        raise ValueError(f"values_a/values_b must be 1D (one value per paired observation), got ndim={values_a.ndim}")
    n = values_a.shape[0]
    if n == 0:
        raise ValueError("values_a/values_b must be non-empty")
    if not (0 < confidence < 1):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    diffs = values_a[idx].mean(axis=1) - values_b[idx].mean(axis=1)

    alpha = 1 - confidence
    ci_lower, ci_upper = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    observed_diff = float(values_a.mean() - values_b.mean())

    return {
        "observed_difference": observed_diff,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "confidence": confidence,
        "n_resamples": n_resamples,
        "n_pairs": int(n),
        "significant": not (ci_lower <= 0 <= ci_upper),
    }


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}")
    if x.ndim != 1:
        raise ValueError(f"x/y must be 1D, got ndim={x.ndim}")
    if x.shape[0] < 2:
        raise ValueError(f"need at least 2 observations for a correlation, got {x.shape[0]}")

    rho, p_value = spearmanr(x, y)
    return {"rho": float(rho), "p_value": float(p_value), "n": int(x.shape[0])}


def evaluate_h1_mao_advantage_vs_heterogeneity(
    per_case_mao_advantage: np.ndarray, per_case_heterogeneity: np.ndarray
) -> dict:
    """H1 (System Specification Section 8): does MAO's advantage over baseline correlate with per-case
    correspondence heterogeneity? per_case_heterogeneity is this project's own coupling-entropy
    diagnostic (src/core/sinkhorn.py's coupling_entropy, already validated in Phase 2) evaluated
    per case -- System Specification names this hypothesis but doesn't define the exact heterogeneity metric,
    so this choice is flagged explicitly, not silently assumed.
    """
    result = spearman_correlation(per_case_heterogeneity, per_case_mao_advantage)
    result["hypothesis"] = "H1: MAO's advantage over baseline correlates with per-case correspondence heterogeneity"
    result["underpowered_caveat"] = UNDERPOWERED_CAVEAT
    result["power_note"] = (
        f"n={result['n']} cases. System Specification Section 8's mandatory caveat is attached here "
        "regardless of the actual n used, since H1 is presented alongside the correspondence-"
        "recovery discussion in Section 8; if n is substantially larger than ~20-50 here (e.g. "
        "because this was computed over the full retrieval evaluation set rather than just the "
        "expert-annotated cases), this test genuinely has more power than H2's -- but the caveat "
        "stays attached per Section 8's instruction that it must appear in any generated report "
        "output, not be silently omitted."
    )
    return result


def evaluate_h2_accuracy_vs_epsilon(epsilon_values: np.ndarray, accuracy_values: np.ndarray) -> dict:
    """H2 (System Specification Section 8): does correspondence-recovery accuracy correlate with decreasing
    epsilon across the ablation grid? Expected direction (System Specification Section 3.9): NEGATIVE
    correlation (accuracy increases as epsilon decreases -- sharper coupling)."""
    result = spearman_correlation(epsilon_values, accuracy_values)
    result["hypothesis"] = "H2: correspondence-recovery accuracy correlates with decreasing epsilon across the ablation grid"
    result["expected_direction"] = "negative (System Specification Section 3.9: smaller epsilon -> sharper correspondence)"
    result["underpowered_caveat"] = UNDERPOWERED_CAVEAT
    result["power_note"] = (
        f"n={result['n']} epsilon settings in the ablation grid, each itself evaluated on the "
        "small (order 20-50 case) correspondence-recovery set -- System Specification Section 8's caveat "
        "applies directly and unambiguously here."
    )
    return result
