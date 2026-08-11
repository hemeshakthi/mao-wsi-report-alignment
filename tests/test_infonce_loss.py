import math

import pytest
import torch

from src.baselines.infonce_loss import infonce_loss


def _manual_infonce(z, s, temperature):
    B = z.shape[0]
    z_norm = z / z.norm(dim=-1, keepdim=True)
    s_norm = s / s.norm(dim=-1, keepdim=True)
    total = 0.0
    for k in range(B):
        numerator = math.exp((z_norm[k] @ s_norm[k]).item() / temperature)
        denom = sum(math.exp((z_norm[k] @ s_norm[kp]).item() / temperature) for kp in range(B))
        total += -math.log(numerator / denom)
    return total / B


class TestInfonceLoss:
    def test_matches_manual_computation(self):
        torch.manual_seed(0)
        z = torch.randn(5, 8)
        s = torch.randn(5, 8)
        loss = infonce_loss(z, s, temperature=0.5, symmetric=False)
        expected = _manual_infonce(z, s, temperature=0.5)
        assert math.isclose(loss.item(), expected, rel_tol=1e-5)

    def test_symmetric_averages_both_directions(self):
        torch.manual_seed(1)
        z = torch.randn(4, 6)
        s = torch.randn(4, 6)
        loss_i2t = infonce_loss(z, s, temperature=0.3, symmetric=False)
        loss_t2i = infonce_loss(s, z, temperature=0.3, symmetric=False)
        loss_sym = infonce_loss(z, s, temperature=0.3, symmetric=True)
        assert torch.isclose(loss_sym, (loss_i2t + loss_t2i) / 2, atol=1e-6)

    def test_identical_pairs_give_near_zero_loss_at_low_temperature(self):
        z = torch.eye(4) * 10  # maximally distinguishable, exactly matching s
        s = torch.eye(4) * 10
        loss = infonce_loss(z, s, temperature=0.1, symmetric=False)
        assert loss.item() < 1e-3

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape"):
            infonce_loss(torch.randn(3, 4), torch.randn(3, 5), temperature=0.5)

    def test_non_positive_temperature_raises(self):
        with pytest.raises(ValueError, match="temperature"):
            infonce_loss(torch.randn(3, 4), torch.randn(3, 4), temperature=0.0)

    def test_is_differentiable(self):
        z = torch.randn(4, 6, requires_grad=True)
        s = torch.randn(4, 6, requires_grad=True)
        loss = infonce_loss(z, s, temperature=0.4)
        loss.backward()
        assert z.grad is not None and s.grad is not None
