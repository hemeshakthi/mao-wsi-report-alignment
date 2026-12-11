"""MANDATORY gradient-verification test (System Specification Section 11, item 5).

Compares the analytical envelope-theorem gradient (System Specification Section 3.7:
grad_theta D = sum_ij pi*_ij grad_theta C_ij(theta), computed via ordinary autograd on the
detach-and-reweight surrogate in src/core/envelope_gradient.py) against a finite-difference
numerical gradient of the TRUE optimal-value function D(theta) = min_pi[...] on small toy
tensors (N=5, M=3).

This is the specific claim the envelope theorem makes: that d/dtheta of the min-value function
equals the partial derivative of the objective at the optimum, holding pi* fixed -- i.e. that
pi*'s own (implicit) dependence on theta contributes nothing to first order. The finite-difference
side does NOT assume this -- it perturbs theta, reruns the full Sinkhorn solve to convergence at
the perturbed point, and recomputes the full D value, so it captures the *true* total derivative
of D(theta) including any effect of pi* moving. If the analytical and numerical gradients agree,
that is direct empirical evidence the envelope-theorem shortcut is valid here, not just a
self-consistency check of the code with itself.

float64 is used here specifically for finite-difference precision (a float32 step of the size
central differences need would be swamped by rounding error). This does not conflict with
System Specification Section 5's "fp32 mandatory for the Sinkhorn solver" production policy -- fp64 is
strictly more precise than fp32, so it satisfies that floor with margin; the policy exists to
forbid fp16/bf16 in the solver, not to cap precision from above.

System Specification Section 11 item 5 requires this to pass BEFORE any later phase proceeds, and requires
reporting the maximum relative error explicitly (not just asserting silently).
"""

from __future__ import annotations

import torch

from src.core.discrepancy import entropic_unbalanced_ot

torch.manual_seed(20260812)

_SOLVER_KWARGS = dict(max_iter=5000, tol=1e-13)


def _full_D_value(z: torch.Tensor, s: torch.Tensor, epsilon: float, tau1: float, tau2: float) -> float:
    """Full forward pass (fresh cost matrix + fresh Sinkhorn solve to tight convergence + full
    D formula), detached from any outer autograd graph -- the finite-difference baseline."""
    with torch.no_grad():
        result = entropic_unbalanced_ot(
            z.detach(), s.detach(), epsilon=epsilon, tau1=tau1, tau2=tau2, **_SOLVER_KWARGS
        )
    return result.D.item()


def _analytical_gradient(z: torch.Tensor, s: torch.Tensor, epsilon: float, tau1: float, tau2: float):
    z = z.clone().requires_grad_(True)
    s = s.clone().requires_grad_(True)
    result = entropic_unbalanced_ot(z, s, epsilon=epsilon, tau1=tau1, tau2=tau2, **_SOLVER_KWARGS)
    result.D.backward()
    return z.grad.clone(), s.grad.clone()


def _numerical_gradient(z: torch.Tensor, s: torch.Tensor, epsilon: float, tau1: float, tau2: float, h: float):
    grad_z = torch.zeros_like(z)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            z_plus, z_minus = z.clone(), z.clone()
            z_plus[i, j] += h
            z_minus[i, j] -= h
            d_plus = _full_D_value(z_plus, s, epsilon, tau1, tau2)
            d_minus = _full_D_value(z_minus, s, epsilon, tau1, tau2)
            grad_z[i, j] = (d_plus - d_minus) / (2 * h)

    grad_s = torch.zeros_like(s)
    for i in range(s.shape[0]):
        for j in range(s.shape[1]):
            s_plus, s_minus = s.clone(), s.clone()
            s_plus[i, j] += h
            s_minus[i, j] -= h
            d_plus = _full_D_value(z, s_plus, epsilon, tau1, tau2)
            d_minus = _full_D_value(z, s_minus, epsilon, tau1, tau2)
            grad_s[i, j] = (d_plus - d_minus) / (2 * h)

    return grad_z, grad_s


def _max_relative_error(analytical: torch.Tensor, numerical: torch.Tensor, floor: float = 1e-6) -> float:
    diff = (analytical - numerical).abs()
    denom = numerical.abs().clamp_min(floor)
    return (diff / denom).max().item()


def _max_absolute_error(analytical: torch.Tensor, numerical: torch.Tensor) -> float:
    return (analytical - numerical).abs().max().item()


class TestGradientVerification:
    def test_envelope_gradient_matches_finite_difference_on_toy_tensors(self):
        N, M, d = 5, 3, 4
        epsilon, tau1, tau2 = 0.3, 0.7, 1.1  # moderate, well-conditioned: not near epsilon's floor
        h = 1e-4

        z = torch.randn(N, d, dtype=torch.float64)
        s = torch.randn(M, d, dtype=torch.float64)

        analytical_z, analytical_s = _analytical_gradient(z, s, epsilon, tau1, tau2)
        numerical_z, numerical_s = _numerical_gradient(z, s, epsilon, tau1, tau2, h)

        max_rel_err_z = _max_relative_error(analytical_z, numerical_z)
        max_rel_err_s = _max_relative_error(analytical_s, numerical_s)
        max_abs_err_z = _max_absolute_error(analytical_z, numerical_z)
        max_abs_err_s = _max_absolute_error(analytical_s, numerical_s)
        max_rel_err = max(max_rel_err_z, max_rel_err_s)
        max_abs_err = max(max_abs_err_z, max_abs_err_s)

        print(
            "\n[gradient-verification] N=5, M=3, d=4, epsilon=0.3, tau1=0.7, tau2=1.1, h=1e-4\n"
            f"  max relative error (z): {max_rel_err_z:.3e}\n"
            f"  max relative error (s): {max_rel_err_s:.3e}\n"
            f"  max relative error (overall): {max_rel_err:.3e}\n"
            f"  max absolute error (overall): {max_abs_err:.3e}\n"
        )

        assert max_rel_err < 1e-3, (
            f"envelope-theorem gradient diverges from finite-difference gradient: "
            f"max relative error {max_rel_err:.3e} (z: {max_rel_err_z:.3e}, s: {max_rel_err_s:.3e}), "
            f"max absolute error {max_abs_err:.3e} -- System Specification Section 11 item 5: an error here "
            f"would silently corrupt every downstream result, so this must not be patched around."
        )

    def test_matches_across_multiple_random_seeds_and_hyperparameters(self):
        """A second, independent set of toy problems and (epsilon, tau1, tau2) combinations, so
        a single lucky seed can't mask a real bug."""
        N, M, d = 5, 3, 4
        h = 1e-4
        configs = [
            (torch.Generator().manual_seed(1), 0.5, 1.0, 1.0),
            (torch.Generator().manual_seed(2), 0.2, 0.3, 2.0),
            (torch.Generator().manual_seed(3), 0.4, 2.5, 0.4),
        ]

        worst_rel_err = 0.0
        for gen, epsilon, tau1, tau2 in configs:
            z = torch.randn(N, d, dtype=torch.float64, generator=gen)
            s = torch.randn(M, d, dtype=torch.float64, generator=gen)

            analytical_z, analytical_s = _analytical_gradient(z, s, epsilon, tau1, tau2)
            numerical_z, numerical_s = _numerical_gradient(z, s, epsilon, tau1, tau2, h)

            rel_err = max(
                _max_relative_error(analytical_z, numerical_z),
                _max_relative_error(analytical_s, numerical_s),
            )
            worst_rel_err = max(worst_rel_err, rel_err)
            assert rel_err < 1e-3, (
                f"gradient mismatch at epsilon={epsilon}, tau1={tau1}, tau2={tau2}: "
                f"max relative error {rel_err:.3e}"
            )

        print(f"\n[gradient-verification, multi-config] worst max relative error: {worst_rel_err:.3e}\n")
