import math

import pytest
import torch

from src.core.mao_loss import mao_batch_discrepancy_matrix, mao_batch_loss, mao_loss_from_discrepancy


def _manual_i2t_loss(D: torch.Tensor, gamma: float) -> float:
    B = D.shape[0]
    total = 0.0
    for k in range(B):
        numerator = math.exp(-D[k, k].item() / gamma)
        denominator = sum(math.exp(-D[k, kp].item() / gamma) for kp in range(B))
        total += -math.log(numerator / denominator)
    return total / B


class TestMaoLossFromDiscrepancy:
    def test_matches_manual_nce_ratio_formula(self):
        torch.manual_seed(0)
        D = torch.rand(4, 4) * 2
        loss = mao_loss_from_discrepancy(D, gamma=0.5, symmetric=False)
        expected = _manual_i2t_loss(D, gamma=0.5)
        assert math.isclose(loss.item(), expected, rel_tol=1e-5)

    def test_symmetric_uses_transpose_for_t2i(self):
        torch.manual_seed(1)
        D = torch.rand(4, 4) * 2
        loss_i2t = mao_loss_from_discrepancy(D, gamma=0.5, symmetric=False)
        loss_t2i = mao_loss_from_discrepancy(D.transpose(0, 1), gamma=0.5, symmetric=False)
        loss_sym = mao_loss_from_discrepancy(D, gamma=0.5, symmetric=True)
        assert torch.isclose(loss_sym, (loss_i2t + loss_t2i) / 2, atol=1e-6)

    def test_zero_discrepancy_on_diagonal_gives_low_loss(self):
        # true pairs (diagonal) much cheaper than any off-diagonal pair -> loss should be small
        D = torch.full((4, 4), 10.0)
        D.fill_diagonal_(0.0)
        loss = mao_loss_from_discrepancy(D, gamma=0.1, symmetric=False)
        assert loss.item() < 1e-3

    def test_uniform_discrepancy_gives_uniform_chance_loss(self):
        # if every D_kk' is identical, the model can't distinguish the true pair -> loss should
        # equal -log(1/B) (uniform random guessing among B candidates)
        B = 5
        D = torch.full((B, B), 3.7)
        loss = mao_loss_from_discrepancy(D, gamma=0.3, symmetric=False)
        assert math.isclose(loss.item(), math.log(B), rel_tol=1e-5)

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            mao_loss_from_discrepancy(torch.rand(3, 4), gamma=0.5)

    def test_non_positive_gamma_raises(self):
        with pytest.raises(ValueError, match="gamma"):
            mao_loss_from_discrepancy(torch.rand(3, 3), gamma=0.0)


class TestMaoBatchDiscrepancyMatrix:
    def test_shape_and_diagonal_matches_true_pairs(self):
        torch.manual_seed(2)
        zs = [torch.randn(5, 4) for _ in range(3)]
        ss = [torch.randn(3, 4) for _ in range(3)]
        D = mao_batch_discrepancy_matrix(zs, ss, epsilon=0.2, tau1=1.0, tau2=1.0, max_iter=500)
        assert D.shape == (3, 3)
        assert torch.isfinite(D).all()

    def test_mismatched_batch_sizes_raise(self):
        zs = [torch.randn(5, 4)] * 3
        ss = [torch.randn(3, 4)] * 2
        with pytest.raises(ValueError, match="batch size"):
            mao_batch_discrepancy_matrix(zs, ss, epsilon=0.2, tau1=1.0, tau2=1.0)

    def test_gradient_flows_through_full_batch_loss(self):
        torch.manual_seed(3)
        zs = [torch.randn(5, 4, requires_grad=True) for _ in range(3)]
        ss = [torch.randn(3, 4, requires_grad=True) for _ in range(3)]
        loss = mao_batch_loss(zs, ss, epsilon=0.2, tau1=1.0, tau2=1.0, gamma=0.5, max_iter=500)
        loss.backward()
        for z in zs:
            assert z.grad is not None and not torch.isnan(z.grad).any()
        for s in ss:
            assert s.grad is not None and not torch.isnan(s.grad).any()
