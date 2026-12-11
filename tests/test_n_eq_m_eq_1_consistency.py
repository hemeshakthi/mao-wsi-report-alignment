"""N=M=1 consistency check (System Specification Section 3.6, Section 7 Stage G1).

System Specification is explicit and CORRECTED here: for N=M=1, with Lambda := epsilon + tau1 + tau2,

    D_{epsilon,tau}(delta_z, delta_s) = (tau1 + tau2) - Lambda * exp(-C(z,s) / Lambda)   [EXACT, any tau > 0]

and this equals InfoNCE's linear critic (C - epsilon, up to a constant that cancels in the NCE
ratio) ONLY in the Lambda -> infinity limit (tau1, tau2 dominating, the balanced/hard-marginal
regime) -- NOT at finite, unbalanced tau, which is this project's actual frozen v1 regime.

So this file checks three separate claims, deliberately kept separate so a failure pinpoints
which one broke:

  1. The closed-form formula above is EXACT (not an approximation) for N=M=1 at ANY finite,
     unbalanced tau -- the strongest, most direct check that the general Sinkhorn solver is
     correctly reducing to the known scalar solution in this special case.
  2. As tau1=tau2 -> infinity, D provably approaches C - epsilon (Taylor expansion, System Specification Section 3.6) -- checked here empirically by confirming the gap shrinks as tau grows.
  3. At a finite, unbalanced, v1-representative tau (comparable in magnitude to epsilon -- v1's
     actual numeric tau values are not frozen yet, see configs/training.yaml, so this uses a
     representative stand-in), D is NOT close to C - epsilon. Testing for equality here would be
     testing the WRONG claim (System Specification is explicit about this) and would either fail outright or
     pass for the wrong reason; this test instead asserts the two are meaningfully different, to
     guard against silently regressing to the wrong claim in the future.

Stage G1 (Section 7) additionally requires this to be checked at the level of a forced-degenerate
*batch* (each pair pooled to N=M=1, as System Specification 's Baseline A -- attention-pooled InfoNCE -- would
be), confirming the whole batch loss recovers standard InfoNCE only in the large-tau limit.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from src.core.cost import cosine_cost_matrix
from src.core.discrepancy import entropic_unbalanced_ot
from src.core.mao_loss import mao_batch_loss

torch.manual_seed(20260812)


def _closed_form_d(C: float, epsilon: float, tau1: float, tau2: float) -> float:
    lam = epsilon + tau1 + tau2
    return (tau1 + tau2) - lam * math.exp(-C / lam)


def _closed_form_p_star(C: float, epsilon: float, tau1: float, tau2: float) -> float:
    lam = epsilon + tau1 + tau2
    return math.exp(-C / lam)


class TestClosedFormExactAtAnyFiniteTau:
    def test_matches_closed_form_at_moderate_unbalanced_tau(self):
        z = torch.randn(1, 6, dtype=torch.float64)
        s = torch.randn(1, 6, dtype=torch.float64)
        C = cosine_cost_matrix(z, s).item()
        epsilon, tau1, tau2 = 0.3, 0.5, 0.8

        result = entropic_unbalanced_ot(z, s, epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=5000, tol=1e-14)

        expected_D = _closed_form_d(C, epsilon, tau1, tau2)
        expected_p = _closed_form_p_star(C, epsilon, tau1, tau2)

        assert math.isclose(result.D.item(), expected_D, rel_tol=1e-6, abs_tol=1e-8)
        assert math.isclose(result.pi[0, 0].item(), expected_p, rel_tol=1e-6, abs_tol=1e-8)

    def test_matches_closed_form_across_several_random_costs_and_taus(self):
        configs = [(0.1, 0.2, 0.3), (0.5, 1.5, 0.4), (0.05, 3.0, 3.0), (0.8, 0.05, 0.05)]
        for epsilon, tau1, tau2 in configs:
            z = torch.randn(1, 5, dtype=torch.float64)
            s = torch.randn(1, 5, dtype=torch.float64)
            C = cosine_cost_matrix(z, s).item()

            result = entropic_unbalanced_ot(
                z, s, epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=5000, tol=1e-14
            )
            expected_D = _closed_form_d(C, epsilon, tau1, tau2)
            assert math.isclose(result.D.item(), expected_D, rel_tol=1e-6, abs_tol=1e-8), (
                f"mismatch at epsilon={epsilon}, tau1={tau1}, tau2={tau2}"
            )


class TestLargeTauLimitRecoversInfoNCE:
    def test_gap_to_infonce_critic_shrinks_as_tau_grows(self):
        z = torch.randn(1, 6, dtype=torch.float64)
        s = torch.randn(1, 6, dtype=torch.float64)
        C = cosine_cost_matrix(z, s).item()
        epsilon = 0.3

        gaps = []
        for tau in (1.0, 10.0, 100.0, 1000.0, 1.0e5):
            result = entropic_unbalanced_ot(
                z, s, epsilon=epsilon, tau1=tau, tau2=tau, max_iter=5000, tol=1e-14
            )
            infonce_value = C - epsilon
            gap = abs(result.D.item() - infonce_value)
            gaps.append(gap)

        print(f"\n[N=M=1, large-tau limit] gaps to (C - epsilon) as tau grows: {gaps}\n")

        # monotonically (non-strictly) shrinking, and effectively negligible at the largest tau
        for earlier, later in zip(gaps, gaps[1:]):
            assert later <= earlier + 1e-9
        assert gaps[-1] < 1e-3


class TestFiniteUnbalancedTauIsGenuinelyDifferentFromInfoNCE:
    def test_v1_representative_finite_tau_does_not_match_infonce(self):
        # Representative of v1's actual regime: finite, unbalanced tau on the same order of
        # magnitude as epsilon (configs/training.yaml leaves the exact frozen numbers unset per
        # System Specification Section 5, so this is a stand-in for "small, unbalanced", not the literal
        # frozen values).
        z = torch.randn(1, 6, dtype=torch.float64)
        s = torch.randn(1, 6, dtype=torch.float64)
        C = cosine_cost_matrix(z, s).item()
        epsilon, tau1, tau2 = 0.3, 1.0, 1.0

        result = entropic_unbalanced_ot(z, s, epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=5000, tol=1e-14)
        infonce_value = C - epsilon
        gap = abs(result.D.item() - infonce_value)

        print(f"\n[N=M=1, finite unbalanced tau] D={result.D.item():.6f}, C-epsilon={infonce_value:.6f}, gap={gap:.6f}\n")

        # asserting these ARE close would be testing the wrong claim per System Specification Section 3.6
        assert gap > 0.02, (
            "D at finite, unbalanced tau should NOT closely match InfoNCE's linear critic "
            "(C - epsilon) -- System Specification Section 3.6 is explicit that exact equivalence requires "
            "the additional large-tau limit. A small gap here would mean this test is silently "
            "validating the wrong claim."
        )


class TestForcedDegenerateBatchStageG1:
    """System Specification Section 7, G1: run a forced-degenerate (N=M=1 per pair) batch and confirm the
    *loss* matches the InfoNCE reduction in the large-tau limit, not at frozen v1 tau values."""

    def test_batch_loss_matches_infonce_cross_entropy_in_large_tau_limit(self):
        B, d = 6, 8
        gamma = 0.5
        epsilon = 0.3
        large_tau = 1.0e6

        zs = [torch.randn(1, d, dtype=torch.float64) for _ in range(B)]
        ss = [torch.randn(1, d, dtype=torch.float64) for _ in range(B)]

        mao_loss = mao_batch_loss(
            zs, ss, epsilon=epsilon, tau1=large_tau, tau2=large_tau, gamma=gamma,
            max_iter=5000, tol=1e-14,
        )

        # reference: standard InfoNCE loss on the same pooled embeddings and cosine-distance cost
        C_matrix = torch.stack([cosine_cost_matrix(zs[k], ss[kp]).squeeze() for k in range(B) for kp in range(B)])
        C_matrix = C_matrix.reshape(B, B)
        targets = torch.arange(B)
        logits = -C_matrix / gamma
        infonce_loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.transpose(0, 1), targets)) / 2

        gap = abs(mao_loss.item() - infonce_loss.item())
        print(f"\n[Stage G1, batch] MAO loss (large tau) = {mao_loss.item():.6f}, InfoNCE loss = {infonce_loss.item():.6f}, gap = {gap:.3e}\n")

        assert gap < 1e-3

    def test_batch_loss_does_not_match_infonce_at_finite_unbalanced_tau(self):
        B, d = 6, 8
        gamma = 0.5
        epsilon = 0.3
        finite_tau = 1.0

        zs = [torch.randn(1, d, dtype=torch.float64) for _ in range(B)]
        ss = [torch.randn(1, d, dtype=torch.float64) for _ in range(B)]

        mao_loss = mao_batch_loss(
            zs, ss, epsilon=epsilon, tau1=finite_tau, tau2=finite_tau, gamma=gamma,
            max_iter=5000, tol=1e-14,
        )

        C_matrix = torch.stack([cosine_cost_matrix(zs[k], ss[kp]).squeeze() for k in range(B) for kp in range(B)])
        C_matrix = C_matrix.reshape(B, B)
        targets = torch.arange(B)
        logits = -C_matrix / gamma
        infonce_loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.transpose(0, 1), targets)) / 2

        gap = abs(mao_loss.item() - infonce_loss.item())
        print(f"\n[Stage G1, batch, finite tau] MAO loss = {mao_loss.item():.6f}, InfoNCE loss = {infonce_loss.item():.6f}, gap = {gap:.3e}\n")

        assert gap > 1e-2
