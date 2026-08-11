import numpy as np
import pytest

from src.evaluation.statistics import (
    UNDERPOWERED_CAVEAT,
    paired_bootstrap_ci,
    spearman_correlation,
    evaluate_h1_mao_advantage_vs_heterogeneity,
    evaluate_h2_accuracy_vs_epsilon,
)


class TestPairedBootstrapCi:
    def test_identical_arrays_give_zero_difference_and_not_significant(self):
        values = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        result = paired_bootstrap_ci(values, values, n_resamples=2000, seed=0)
        assert result["observed_difference"] == pytest.approx(0.0)
        assert result["ci_lower"] <= 0.0 <= result["ci_upper"]
        assert result["significant"] is False

    def test_clearly_different_arrays_are_significant(self):
        rng = np.random.default_rng(0)
        a = np.ones(200)  # always 1
        b = np.zeros(200)  # always 0
        result = paired_bootstrap_ci(a, b, n_resamples=2000, seed=0)
        assert result["observed_difference"] == pytest.approx(1.0)
        assert result["ci_lower"] > 0
        assert result["significant"] is True

    def test_reports_ci_on_difference_not_individual_scores(self):
        a = np.array([1.0, 1.0, 0.0, 1.0])
        b = np.array([0.0, 0.0, 0.0, 1.0])
        result = paired_bootstrap_ci(a, b, n_resamples=1000, seed=1)
        assert set(result.keys()) >= {"observed_difference", "ci_lower", "ci_upper", "significant", "n_pairs"}
        assert result["n_pairs"] == 4

    def test_mismatched_shapes_raise(self):
        with pytest.raises(ValueError, match="shape"):
            paired_bootstrap_ci(np.zeros(3), np.zeros(4))

    def test_empty_arrays_raise(self):
        with pytest.raises(ValueError, match="non-empty"):
            paired_bootstrap_ci(np.array([]), np.array([]))

    def test_deterministic_given_seed(self):
        a = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
        b = np.array([0.0, 1.0, 1.0, 0.0, 0.0])
        r1 = paired_bootstrap_ci(a, b, n_resamples=500, seed=7)
        r2 = paired_bootstrap_ci(a, b, n_resamples=500, seed=7)
        assert r1 == r2


class TestSpearmanCorrelation:
    def test_perfect_positive_correlation(self):
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([10, 20, 30, 40, 50])
        result = spearman_correlation(x, y)
        assert result["rho"] == pytest.approx(1.0)

    def test_perfect_negative_correlation(self):
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([50, 40, 30, 20, 10])
        result = spearman_correlation(x, y)
        assert result["rho"] == pytest.approx(-1.0)

    def test_too_few_observations_raises(self):
        with pytest.raises(ValueError, match="at least 2"):
            spearman_correlation(np.array([1.0]), np.array([2.0]))


class TestH1H2AlwaysAttachCaveat:
    def test_h1_includes_mandatory_caveat(self):
        advantage = np.array([0.1, 0.2, 0.05, 0.3])
        heterogeneity = np.array([1.0, 2.0, 0.5, 3.0])
        result = evaluate_h1_mao_advantage_vs_heterogeneity(advantage, heterogeneity)
        assert result["underpowered_caveat"] == UNDERPOWERED_CAVEAT
        assert "H1" in result["hypothesis"]

    def test_h2_includes_mandatory_caveat(self):
        epsilons = np.array([1.0, 0.5, 0.1])
        accuracies = np.array([0.3, 0.5, 0.7])
        result = evaluate_h2_accuracy_vs_epsilon(epsilons, accuracies)
        assert result["underpowered_caveat"] == UNDERPOWERED_CAVEAT
        assert "H2" in result["hypothesis"]
        assert "negative" in result["expected_direction"]

    def test_h2_direction_matches_section_3_9_expectation(self):
        # accuracy should rise as epsilon falls -- a clean synthetic case should show rho near -1
        epsilons = np.array([2.0, 1.0, 0.5, 0.1, 0.01])
        accuracies = np.array([0.2, 0.35, 0.5, 0.7, 0.9])
        result = evaluate_h2_accuracy_vs_epsilon(epsilons, accuracies)
        assert result["rho"] == pytest.approx(-1.0)
