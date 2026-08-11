import numpy as np

from src.evaluation.ablations import (
    FORCED_BALANCED_TAU_MAGNITUDE,
    compare_ablation_runs,
    fixed_epsilon_hyperparameters,
    forced_balanced_hyperparameters,
)
from src.learning.hyperparameters import TrainingHyperparameters


def _base_hp(**overrides):
    kwargs = dict(
        learning_rate=5e-4, epsilon_start=1.0, epsilon_floor=0.1, tau1=0.5, tau2=0.7,
        gamma=0.5, total_steps=100,
    )
    kwargs.update(overrides)
    return TrainingHyperparameters(**kwargs)


class TestForcedBalancedHyperparameters:
    def test_sets_both_taus_to_large_magnitude(self):
        base = _base_hp()
        forced = forced_balanced_hyperparameters(base)
        assert forced.tau1 == FORCED_BALANCED_TAU_MAGNITUDE
        assert forced.tau2 == FORCED_BALANCED_TAU_MAGNITUDE

    def test_leaves_everything_else_unchanged(self):
        base = _base_hp()
        forced = forced_balanced_hyperparameters(base)
        assert forced.learning_rate == base.learning_rate
        assert forced.epsilon_start == base.epsilon_start
        assert forced.epsilon_floor == base.epsilon_floor
        assert forced.gamma == base.gamma
        assert forced.total_steps == base.total_steps

    def test_matches_phase2_large_tau_convention(self):
        # Phase 2's own N=M=1 consistency tests used 1e6 as "large tau" -- this ablation must use
        # the same magnitude, not an arbitrarily different one.
        assert FORCED_BALANCED_TAU_MAGNITUDE == 1.0e6


class TestFixedEpsilonHyperparameters:
    def test_start_equals_floor(self):
        base = _base_hp()
        fixed = fixed_epsilon_hyperparameters(base, fixed_epsilon=0.3)
        assert fixed.epsilon_start == 0.3
        assert fixed.epsilon_floor == 0.3

    def test_leaves_tau_unchanged(self):
        base = _base_hp()
        fixed = fixed_epsilon_hyperparameters(base, fixed_epsilon=0.3)
        assert fixed.tau1 == base.tau1
        assert fixed.tau2 == base.tau2

    def test_result_still_passes_validation(self):
        # dataclasses.replace re-runs __post_init__ -- confirms the result is a valid instance
        base = _base_hp()
        fixed = fixed_epsilon_hyperparameters(base, fixed_epsilon=0.3)
        assert isinstance(fixed, TrainingHyperparameters)


class TestCompareAblationRuns:
    def test_labels_result_with_ablation_name(self):
        a = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
        b = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
        result = compare_ablation_runs(a, b, ablation_name="unbalanced_vs_forced_balanced", n_resamples=500, seed=0)
        assert result["ablation"] == "unbalanced_vs_forced_balanced"
        assert "observed_difference" in result
        assert "ci_lower" in result and "ci_upper" in result
