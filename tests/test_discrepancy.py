import torch

from src.core.discrepancy import entropic_unbalanced_ot, mao_discrepancy_value
from src.core.sinkhorn import sinkhorn_log_domain
from src.core.cost import cosine_cost_matrix


class TestEntropicUnbalancedOt:
    def test_returns_scalar_d_and_matching_shaped_pi(self):
        torch.manual_seed(0)
        z = torch.randn(5, 4)
        s = torch.randn(3, 4)
        result = entropic_unbalanced_ot(z, s, epsilon=0.2, tau1=1.0, tau2=1.0)
        assert result.D.ndim == 0
        assert result.pi.shape == (5, 3)

    def test_d_is_finite(self):
        torch.manual_seed(1)
        z = torch.randn(6, 5)
        s = torch.randn(4, 5)
        result = entropic_unbalanced_ot(z, s, epsilon=0.1, tau1=0.5, tau2=0.5)
        assert torch.isfinite(result.D)

    def test_gradient_flows_to_both_z_and_s(self):
        torch.manual_seed(2)
        z = torch.randn(5, 4, requires_grad=True)
        s = torch.randn(3, 4, requires_grad=True)
        result = entropic_unbalanced_ot(z, s, epsilon=0.2, tau1=1.0, tau2=1.0)
        result.D.backward()
        assert z.grad is not None and not torch.isnan(z.grad).any()
        assert s.grad is not None and not torch.isnan(s.grad).any()

    def test_identical_measures_give_low_discrepancy(self):
        # z == s (same points, same order) should give a much smaller D than unrelated random
        # measures, since the optimal coupling can concentrate mass on near-zero-cost pairs.
        torch.manual_seed(3)
        z = torch.randn(5, 4)
        same = entropic_unbalanced_ot(z, z, epsilon=0.05, tau1=1.0, tau2=1.0)

        s_unrelated = torch.randn(5, 4) * 5 + 10  # shifted/scaled, unrelated embeddings
        different = entropic_unbalanced_ot(z, s_unrelated, epsilon=0.05, tau1=1.0, tau2=1.0)

        assert same.D.item() < different.D.item()

    def test_custom_mu_nu_are_respected(self):
        torch.manual_seed(4)
        z = torch.randn(4, 3)
        s = torch.randn(2, 3)
        mu = torch.tensor([0.4, 0.3, 0.2, 0.1])
        nu = torch.tensor([0.7, 0.3])
        result = entropic_unbalanced_ot(z, s, epsilon=0.2, tau1=1.0, tau2=1.0, mu=mu, nu=nu)
        # with large-ish tau the marginals should track the supplied mu, nu, not the uniform default
        result_tight = entropic_unbalanced_ot(z, s, epsilon=0.2, tau1=50.0, tau2=50.0, mu=mu, nu=nu)
        assert torch.allclose(result_tight.pi.sum(dim=1), mu, atol=1e-2)


class TestMaoDiscrepancyValue:
    def test_matches_manual_formula_components(self):
        torch.manual_seed(5)
        z = torch.randn(5, 4)
        s = torch.randn(3, 4)
        C = cosine_cost_matrix(z, s)
        mu = torch.full((5,), 1 / 5)
        nu = torch.full((3,), 1 / 3)
        epsilon, tau1, tau2 = 0.15, 0.7, 0.9

        sr = sinkhorn_log_domain(C.detach(), mu, nu, epsilon, tau1, tau2, max_iter=3000, tol=1e-12)
        D = mao_discrepancy_value(sr.pi, C.detach(), mu, nu, epsilon, tau1, tau2)

        pi = sr.pi
        expected = (
            (pi * C.detach()).sum()
            + epsilon * (pi * (torch.log(pi) - 1)).sum()
            + tau1 * torch.sum(pi.sum(1) * torch.log(pi.sum(1) / mu) - pi.sum(1) + mu)
            + tau2 * torch.sum(pi.sum(0) * torch.log(pi.sum(0) / nu) - pi.sum(0) + nu)
        )
        assert torch.isclose(D, expected, atol=1e-8)
