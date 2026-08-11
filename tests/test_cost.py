import math

import pytest
import torch

from src.core.cost import cosine_cost_matrix


class TestCosineCostMatrix:
    def test_identical_vectors_have_zero_cost(self):
        z = torch.tensor([[1.0, 0.0, 0.0]])
        s = torch.tensor([[1.0, 0.0, 0.0]])
        C = cosine_cost_matrix(z, s)
        assert torch.allclose(C, torch.zeros(1, 1), atol=1e-6)

    def test_orthogonal_vectors_have_unit_cost(self):
        z = torch.tensor([[1.0, 0.0]])
        s = torch.tensor([[0.0, 1.0]])
        C = cosine_cost_matrix(z, s)
        assert torch.allclose(C, torch.ones(1, 1), atol=1e-6)

    def test_opposite_vectors_have_cost_two(self):
        z = torch.tensor([[1.0, 0.0]])
        s = torch.tensor([[-1.0, 0.0]])
        C = cosine_cost_matrix(z, s)
        assert torch.allclose(C, 2.0 * torch.ones(1, 1), atol=1e-6)

    def test_scale_invariance(self):
        z = torch.tensor([[3.0, 4.0]])
        s = torch.tensor([[1.0, 1.0]])
        C_unit = cosine_cost_matrix(z, s)
        C_scaled = cosine_cost_matrix(z * 100.0, s * 0.01)
        assert torch.allclose(C_unit, C_scaled, atol=1e-6)

    def test_shape(self):
        z = torch.randn(5, 8)
        s = torch.randn(3, 8)
        C = cosine_cost_matrix(z, s)
        assert C.shape == (5, 3)

    def test_values_bounded_in_zero_two(self):
        torch.manual_seed(0)
        z = torch.randn(20, 6)
        s = torch.randn(15, 6)
        C = cosine_cost_matrix(z, s)
        assert torch.all(C >= -1e-6)
        assert torch.all(C <= 2.0 + 1e-6)

    def test_matches_manual_formula(self):
        torch.manual_seed(1)
        z = torch.randn(4, 5)
        s = torch.randn(3, 5)
        C = cosine_cost_matrix(z, s)
        for i in range(4):
            for j in range(3):
                cos_ij = torch.dot(z[i], s[j]) / (z[i].norm() * s[j].norm())
                assert math.isclose(C[i, j].item(), (1 - cos_ij).item(), abs_tol=1e-5)

    def test_mismatched_embedding_dim_raises(self):
        with pytest.raises(ValueError):
            cosine_cost_matrix(torch.randn(3, 4), torch.randn(2, 5))

    def test_is_differentiable(self):
        z = torch.randn(3, 4, requires_grad=True)
        s = torch.randn(2, 4, requires_grad=True)
        C = cosine_cost_matrix(z, s)
        C.sum().backward()
        assert z.grad is not None and s.grad is not None
        assert not torch.isnan(z.grad).any()
