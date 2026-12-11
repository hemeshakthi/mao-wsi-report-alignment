"""Log-domain generalized Sinkhorn solver for entropic UNBALANCED optimal transport
(System Specification Section 3.5, 3.7; Section 11 item 4).

Solves, for a fixed cost matrix C and fixed measures mu, nu:

    D_{epsilon,tau}(mu,nu) = min_{pi >= 0} [
        sum_ij pi_ij C_ij
        + epsilon * sum_ij pi_ij (log pi_ij - 1)
        + tau_1 * KL(pi 1 || mu)
        + tau_2 * KL(pi^T 1 || nu)
    ]

DERIVATION (so the update rule below is checkable against System Specification 's formula, not just
asserted): setting d/dpi_ij of the Lagrangian to zero gives, at the optimum,

    pi_ij = exp(-C_ij/epsilon) * (mu_i / a_i)^{tau_1/epsilon} * (nu_j / b_j)^{tau_2/epsilon}

where a_i = sum_j pi_ij, b_j = sum_i pi_ij are pi's marginals and KL(p||q) is the generalized
(extended) KL / I-divergence sum[p log(p/q) - p + q], which is well-defined for unequal total
mass -- exactly what System Specification 's Axiom A5 (mass flexibility) requires. Writing this as a scaling
form pi = diag(u) K diag(v) with K_ij = exp(-C_ij/epsilon) and substituting a_i = u_i (Kv)_i gives
the fixed point:

    u_i = (mu_i / (Kv)_i)^{tau_1/(tau_1+epsilon)},   v_j = (nu_j / (K^T u)_j)^{tau_2/(tau_2+epsilon)}

As tau_1, tau_2 -> infinity these exponents -> 1, which is exactly the *balanced* Sinkhorn/IPFP
update (hard marginal matching) -- the same balanced/large-tau limit System Specification Section 3.6
identifies as where MAO's N=M=1 case recovers InfoNCE. That the general-N,M update degenerates to
standard Sinkhorn in the same limit that the N=M=1 special case degenerates to InfoNCE is a
consistency check on this derivation, not a coincidence.

This module works entirely in log-potentials f = epsilon*log(u), g = epsilon*log(v)
(pi_ij = exp((f_i + g_j - C_ij)/epsilon)) via torch.logsumexp, per System Specification 's explicit
requirement that naive probability-space Sinkhorn is numerically unstable at small epsilon.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class SinkhornResult:
    pi: Tensor  # (N, M), detached (no grad_fn) -- see envelope_gradient.py for why
    f: Tensor  # (N,) converged log-potential for mu's side
    g: Tensor  # (M,) converged log-potential for nu's side
    n_iter: int
    converged: bool


def sinkhorn_log_domain(
    C: Tensor,
    mu: Tensor,
    nu: Tensor,
    epsilon: float,
    tau1: float,
    tau2: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> SinkhornResult:
    """Solve the entropic unbalanced OT problem above via log-domain generalized Sinkhorn.

    C must NOT require grad (callers computing the differentiable MAO discrepancy should detach
    C before calling this, per System Specification Section 3.7: do not unroll/backprop through the
    iterations themselves). This is enforced rather than silently detaching, since silently
    detaching here would hide a caller bug that -- per System Specification Section 11 item 5 -- could
    silently corrupt every downstream result.
    """
    if C.requires_grad:
        raise ValueError(
            "C must not require grad inside the Sinkhorn solver -- System Specification Section 3.7 "
            "requires the envelope theorem (differentiate only through C_ij(theta), weighted by "
            "the *detached* converged pi*), not backprop through the solver's iterations. "
            "Detach C before calling sinkhorn_log_domain."
        )
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0 (System Specification Section 3.5), got {epsilon}")
    if tau1 <= 0 or tau2 <= 0:
        raise ValueError(f"tau1, tau2 must be > 0 (System Specification Section 3.5), got {tau1}, {tau2}")
    if C.ndim != 2:
        raise ValueError(f"C must be 2D (N, M), got shape {C.shape}")

    N, M = C.shape
    mu = mu.to(dtype=C.dtype, device=C.device)
    nu = nu.to(dtype=C.dtype, device=C.device)
    if mu.shape != (N,):
        raise ValueError(f"mu must have shape ({N},), got {tuple(mu.shape)}")
    if nu.shape != (M,):
        raise ValueError(f"nu must have shape ({M},), got {tuple(nu.shape)}")

    log_mu = torch.log(mu)
    log_nu = torch.log(nu)

    lambda1 = tau1 / (tau1 + epsilon)
    lambda2 = tau2 / (tau2 + epsilon)

    f = torch.zeros(N, dtype=C.dtype, device=C.device)
    g = torch.zeros(M, dtype=C.dtype, device=C.device)

    converged = False
    n_iter = 0
    with torch.no_grad():
        for it in range(max_iter):
            n_iter = it + 1
            f_prev, g_prev = f, g

            # S_i = epsilon * logsumexp_j[(g_j - C_ij)/epsilon]; f_i = lambda1*(epsilon*log(mu_i) - S_i)
            S = epsilon * torch.logsumexp((g.unsqueeze(0) - C) / epsilon, dim=1)
            f = lambda1 * (epsilon * log_mu - S)

            # T_j = epsilon * logsumexp_i[(f_i - C_ij)/epsilon]; g_j = lambda2*(epsilon*log(nu_j) - T_j)
            T = epsilon * torch.logsumexp((f.unsqueeze(1) - C) / epsilon, dim=0)
            g = lambda2 * (epsilon * log_nu - T)

            delta = max(
                torch.max(torch.abs(f - f_prev)).item(),
                torch.max(torch.abs(g - g_prev)).item(),
            )
            if delta < tol:
                converged = True
                break

        pi = torch.exp((f.unsqueeze(1) + g.unsqueeze(0) - C) / epsilon)

    return SinkhornResult(pi=pi, f=f, g=g, n_iter=n_iter, converged=converged)


def generalized_kl(p: Tensor, q: Tensor) -> Tensor:
    """Extended/generalized KL (I-divergence): sum[p*log(p/q) - p + q], well-defined for any
    nonnegative p, q regardless of total mass -- required since pi's marginals need not sum to
    the same mass as mu/nu under System Specification 's unbalanced formulation (Axiom A5)."""
    return torch.sum(p * torch.log(p / q) - p + q)


def coupling_entropy(pi: Tensor) -> Tensor:
    """Shannon entropy of the coupling, -sum(pi*log(pi)) (System Specification Section 7, G2)."""
    return -torch.sum(pi * torch.log(pi))


def coupling_sparsity(pi: Tensor, threshold: float = 1e-6) -> Tensor:
    """Fraction of entries at or below `threshold` -- a cheap proxy for the sparse-coupling
    structure predicted at small epsilon (System Specification Section 3.9), for G2 monitoring."""
    return (pi <= threshold).float().mean()


def marginal_violation(pi: Tensor, mu: Tensor, nu: Tensor) -> tuple[Tensor, Tensor]:
    """(KL(pi.sum(1) || mu), KL(pi.sum(0) || nu)) -- System Specification Section 7, G3."""
    a = pi.sum(dim=1)
    b = pi.sum(dim=0)
    return generalized_kl(a, mu), generalized_kl(b, nu)
