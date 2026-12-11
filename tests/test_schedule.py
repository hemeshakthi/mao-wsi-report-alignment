import pytest
import torch

from src.learning.schedule import EpsilonTauSchedule, diagnose_epsilon_tau_candidates


class TestEpsilonTauSchedule:
    def test_epsilon_at_step_zero_is_start(self):
        sched = EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=100, tau1=1.0, tau2=1.0)
        assert sched.epsilon_at(0) == pytest.approx(1.0)

    def test_epsilon_at_final_step_is_floor(self):
        sched = EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=100, tau1=1.0, tau2=1.0)
        assert sched.epsilon_at(100) == pytest.approx(0.1)

    def test_epsilon_at_midpoint_is_between(self):
        sched = EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=100, tau1=1.0, tau2=1.0)
        mid = sched.epsilon_at(50)
        assert 0.1 < mid < 1.0

    def test_epsilon_is_monotonically_non_increasing(self):
        sched = EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=100, tau1=1.0, tau2=1.0)
        values = [sched.epsilon_at(s) for s in range(0, 101, 5)]
        assert all(a >= b - 1e-9 for a, b in zip(values, values[1:]))

    def test_epsilon_clamped_beyond_total_steps(self):
        sched = EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=100, tau1=1.0, tau2=1.0)
        assert sched.epsilon_at(500) == pytest.approx(0.1)

    def test_epsilon_clamped_below_zero(self):
        sched = EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=100, tau1=1.0, tau2=1.0)
        assert sched.epsilon_at(-10) == pytest.approx(1.0)

    def test_tau_is_fixed_across_steps(self):
        sched = EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=100, tau1=2.0, tau2=3.0)
        assert sched.tau_at(0) == (2.0, 3.0)
        assert sched.tau_at(50) == (2.0, 3.0)
        assert sched.tau_at(100) == (2.0, 3.0)

    def test_floor_greater_than_start_raises(self):
        with pytest.raises(ValueError, match="epsilon_floor"):
            EpsilonTauSchedule(epsilon_start=0.1, epsilon_floor=1.0, total_steps=100, tau1=1.0, tau2=1.0)

    def test_non_positive_total_steps_raises(self):
        with pytest.raises(ValueError, match="total_steps"):
            EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=0, tau1=1.0, tau2=1.0)

    def test_non_positive_tau_raises(self):
        with pytest.raises(ValueError, match="tau"):
            EpsilonTauSchedule(epsilon_start=1.0, epsilon_floor=0.1, total_steps=100, tau1=0.0, tau2=1.0)


class TestDiagnoseEpsilonTauCandidates:
    def _toy_pairs(self):
        torch.manual_seed(0)
        return [(torch.randn(5, 8), torch.randn(3, 8)) for _ in range(3)]

    def test_returns_one_row_per_candidate(self):
        candidates = [(1.0, 1.0, 1.0), (0.1, 1.0, 1.0), (0.01, 1.0, 1.0)]
        df = diagnose_epsilon_tau_candidates(self._toy_pairs(), candidates, max_iter=500, tol=1e-8)
        assert len(df) == 3
        assert set(df["epsilon"]) == {1.0, 0.1, 0.01}

    def test_expected_columns_present(self):
        df = diagnose_epsilon_tau_candidates(self._toy_pairs(), [(1.0, 1.0, 1.0)], max_iter=500, tol=1e-8)
        expected = {
            "epsilon", "tau1", "tau2", "coupling_entropy_mean", "coupling_sparsity_mean",
            "marginal_violation_mu_mean", "marginal_violation_nu_mean", "sinkhorn_converged_fraction",
        }
        assert expected <= set(df.columns)

    def test_smaller_epsilon_gives_sparser_coupling(self):
        # System Specification Section 3.9: small epsilon -> sharper/sparser coupling. This is the exact
        # trend the diagnostic tool exists to let a human observe when picking epsilon_floor.
        pairs = self._toy_pairs()
        df = diagnose_epsilon_tau_candidates(
            pairs, [(1.0, 1.0, 1.0), (0.01, 1.0, 1.0)], max_iter=2000, tol=1e-10
        )
        high_eps_sparsity = df[df["epsilon"] == 1.0]["coupling_sparsity_mean"].iloc[0]
        low_eps_sparsity = df[df["epsilon"] == 0.01]["coupling_sparsity_mean"].iloc[0]
        assert low_eps_sparsity >= high_eps_sparsity

    def test_empty_pairs_raises(self):
        with pytest.raises(ValueError, match="pairs"):
            diagnose_epsilon_tau_candidates([], [(1.0, 1.0, 1.0)])

    def test_empty_candidates_raises(self):
        with pytest.raises(ValueError, match="candidates"):
            diagnose_epsilon_tau_candidates(self._toy_pairs(), [])
