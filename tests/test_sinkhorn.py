import numpy as np
import pytest
import torch

from src.core.cost import cosine_cost_matrix
from src.core.sinkhorn import (
    coupling_entropy,
    coupling_sparsity,
    generalized_kl,
    marginal_violation,
    sinkhorn_log_domain,
)

try:
    import ot as pot

    HAS_POT = True
except ImportError:
    HAS_POT = False


def _random_problem(N, M, d, seed):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(N, d, generator=g, dtype=torch.float64)
    s = torch.randn(M, d, generator=g, dtype=torch.float64)
    C = cosine_cost_matrix(z, s)
    mu = torch.full((N,), 1.0 / N, dtype=torch.float64)
    nu = torch.full((M,), 1.0 / M, dtype=torch.float64)
    return C, mu, nu


class TestSinkhornLogDomainBasics:
    def test_rejects_cost_matrix_that_requires_grad(self):
        C = torch.randn(3, 3, requires_grad=True)
        with pytest.raises(ValueError, match="not require grad"):
            sinkhorn_log_domain(C, torch.ones(3) / 3, torch.ones(3) / 3, 0.1, 1.0, 1.0)

    def test_rejects_non_positive_epsilon(self):
        with pytest.raises(ValueError, match="epsilon"):
            sinkhorn_log_domain(torch.randn(3, 3), torch.ones(3) / 3, torch.ones(3) / 3, 0.0, 1.0, 1.0)

    def test_rejects_non_positive_tau(self):
        with pytest.raises(ValueError, match="tau"):
            sinkhorn_log_domain(torch.randn(3, 3), torch.ones(3) / 3, torch.ones(3) / 3, 0.1, 0.0, 1.0)

    def test_result_pi_has_no_grad(self):
        C, mu, nu = _random_problem(5, 3, 4, seed=0)
        result = sinkhorn_log_domain(C, mu, nu, epsilon=0.1, tau1=1.0, tau2=1.0)
        assert result.pi.requires_grad is False

    def test_pi_is_nonnegative_and_finite(self):
        C, mu, nu = _random_problem(6, 4, 5, seed=1)
        result = sinkhorn_log_domain(C, mu, nu, epsilon=0.05, tau1=0.5, tau2=0.5)
        assert torch.all(result.pi >= 0)
        assert torch.all(torch.isfinite(result.pi))

    def test_converges_within_max_iter(self):
        C, mu, nu = _random_problem(5, 3, 4, seed=2)
        result = sinkhorn_log_domain(C, mu, nu, epsilon=0.2, tau1=1.0, tau2=1.0, max_iter=2000, tol=1e-10)
        assert result.converged is True
        assert result.n_iter < 2000

    def test_large_tau_approaches_balanced_marginals(self):
        # As tau1, tau2 -> infinity, pi's marginals should approach mu, nu exactly (balanced OT).
        C, mu, nu = _random_problem(5, 3, 4, seed=3)
        result = sinkhorn_log_domain(C, mu, nu, epsilon=0.1, tau1=1e6, tau2=1e6, max_iter=5000, tol=1e-12)
        assert torch.allclose(result.pi.sum(dim=1), mu, atol=1e-3)
        assert torch.allclose(result.pi.sum(dim=0), nu, atol=1e-3)

    def test_small_tau_allows_looser_marginals(self):
        # With small tau (mass flexibility dominant, System Specification Axiom A5), marginals should be
        # allowed to deviate more from mu, nu than in the large-tau case above.
        C, mu, nu = _random_problem(5, 3, 4, seed=3)
        result = sinkhorn_log_domain(C, mu, nu, epsilon=0.1, tau1=0.01, tau2=0.01, max_iter=5000, tol=1e-12)
        violation = torch.max(torch.abs(result.pi.sum(dim=1) - mu)).item()
        assert violation > 1e-3  # meaningfully non-balanced, unlike the large-tau case


class TestDiagnostics:
    def test_generalized_kl_zero_when_equal(self):
        p = torch.tensor([0.2, 0.3, 0.5])
        assert torch.isclose(generalized_kl(p, p), torch.tensor(0.0), atol=1e-8)

    def test_generalized_kl_nonnegative(self):
        torch.manual_seed(0)
        p = torch.rand(5) + 0.1
        q = torch.rand(5) + 0.1
        assert generalized_kl(p, q).item() >= -1e-8

    def test_coupling_entropy_nonnegative_for_valid_pi(self):
        C, mu, nu = _random_problem(5, 3, 4, seed=4)
        result = sinkhorn_log_domain(C, mu, nu, epsilon=0.2, tau1=1.0, tau2=1.0)
        assert coupling_entropy(result.pi).item() >= -1e-6

    def test_coupling_sparsity_in_unit_interval(self):
        C, mu, nu = _random_problem(5, 3, 4, seed=5)
        result = sinkhorn_log_domain(C, mu, nu, epsilon=0.01, tau1=1.0, tau2=1.0, max_iter=3000)
        sparsity = coupling_sparsity(result.pi).item()
        assert 0.0 <= sparsity <= 1.0

    def test_marginal_violation_shrinks_as_tau_grows(self):
        C, mu, nu = _random_problem(5, 3, 4, seed=6)
        small_tau = sinkhorn_log_domain(C, mu, nu, epsilon=0.1, tau1=0.1, tau2=0.1, max_iter=3000)
        large_tau = sinkhorn_log_domain(C, mu, nu, epsilon=0.1, tau1=100.0, tau2=100.0, max_iter=3000)
        kl1_small, kl2_small = marginal_violation(small_tau.pi, mu, nu)
        kl1_large, kl2_large = marginal_violation(large_tau.pi, mu, nu)
        assert (kl1_large + kl2_large) < (kl1_small + kl2_small)


@pytest.mark.skipif(not HAS_POT, reason="POT not installed")
class TestAgainstPOTReferenceImplementation:
    """Independent cross-check: POT's ot.sinkhorn_unbalanced (reg_type='entropy') solves exactly
    the same objective System Specification Section 3.5 defines (reg=epsilon, reg_m1=tau1, reg_m2=tau2),
    confirmed against its own docstring. Agreement here means this project's from-scratch
    log-domain solver isn't just internally self-consistent -- it matches an independently
    implemented, widely-used reference for the identical mathematical problem.
    """

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_matches_pot_sinkhorn_unbalanced(self, seed):
        N, M, d = 6, 4, 5
        C, mu, nu = _random_problem(N, M, d, seed=seed)
        epsilon, tau1, tau2 = 0.15, 0.8, 1.3

        ours = sinkhorn_log_domain(C, mu, nu, epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=5000, tol=1e-13)

        pot_pi = pot.sinkhorn_unbalanced(
            mu.numpy(), nu.numpy(), C.numpy(), reg=epsilon, reg_m=(tau1, tau2),
            method="sinkhorn", reg_type="entropy", numItermax=5000, stopThr=1e-13,
        )

        np.testing.assert_allclose(ours.pi.numpy(), pot_pi, atol=1e-4, rtol=1e-3)
