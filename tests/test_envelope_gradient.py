import pytest
import torch

from src.core.envelope_gradient import envelope_gradient_surrogate


class TestEnvelopeGradientSurrogate:
    def test_rejects_pi_that_requires_grad(self):
        pi = torch.rand(3, 3, requires_grad=True)
        C = torch.rand(3, 3)
        with pytest.raises(ValueError, match="detached"):
            envelope_gradient_surrogate(pi, C)

    def test_rejects_shape_mismatch(self):
        pi = torch.rand(3, 4)
        C = torch.rand(3, 5)
        with pytest.raises(ValueError, match="shape"):
            envelope_gradient_surrogate(pi, C)

    def test_value_matches_elementwise_sum(self):
        pi = torch.rand(4, 3)
        C = torch.rand(4, 3)
        surrogate = envelope_gradient_surrogate(pi, C)
        assert torch.isclose(surrogate, (pi * C).sum())

    def test_gradient_equals_pi_star_weighted_dC_dtheta(self):
        # C = f(theta); surrogate = sum(pi * C); d(surrogate)/d(theta) should equal
        # sum_ij pi_ij * dC_ij/d(theta) -- exactly System Specification Section 3.7's formula, checked here
        # against the trivial case where C IS theta (dC/dtheta is the identity), so the expected
        # gradient is just pi_star itself.
        pi = torch.rand(4, 3)
        theta = torch.rand(4, 3, requires_grad=True)
        C = theta  # dC_ij/dtheta_ij = 1

        surrogate = envelope_gradient_surrogate(pi, C)
        surrogate.backward()

        assert torch.allclose(theta.grad, pi)

    def test_gradient_does_not_flow_through_pi(self):
        # Even if pi *could* have required grad (it can't reach this function per the guard
        # above, but let's confirm the underlying multiply-and-sum has no hidden dependency),
        # only C's graph should receive gradient.
        C = torch.rand(3, 3, requires_grad=True)
        pi = torch.rand(3, 3)  # detached (no requires_grad)
        surrogate = envelope_gradient_surrogate(pi, C)
        surrogate.backward()
        assert torch.allclose(C.grad, pi)
