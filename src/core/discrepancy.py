"""D_{epsilon,tau}(mu, nu), assembled end to end (System Specification Section 3.5, 3.7).

mao_discrepancy_value computes the FULL objective value (transport + entropy + both marginal-KL
terms) from an already-converged, DETACHED pi* and a (possibly still-differentiable) cost matrix
C. Only the transport term sum_ij pi*_ij C_ij depends on C; the entropy and KL terms are built
purely from the detached pi* and the fixed measures mu, nu (System Specification Section 3.7: "the marginal
KL-penalty terms do not depend on theta directly -- only C_ij(theta) does"). So calling
.backward() on the returned scalar automatically differentiates only through C, weighted by
pi* -- exactly the envelope-theorem gradient -- while the *value* itself is still the true,
complete D (needed downstream by L_MAO's softmax ratio, which compares real discrepancy values
across a batch, not just the C-dependent part of them).

entropic_unbalanced_ot is the top-level entrypoint: cost matrix -> Sinkhorn solve (no grad) ->
full D value (differentiable via the envelope theorem).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from src.core.cost import cosine_cost_matrix
from src.core.envelope_gradient import envelope_gradient_surrogate
from src.core.sinkhorn import SinkhornResult, generalized_kl, sinkhorn_log_domain


def mao_discrepancy_value(
    pi: Tensor, C: Tensor, mu: Tensor, nu: Tensor, epsilon: float, tau1: float, tau2: float
) -> Tensor:
    """The full D_{epsilon,tau}(mu, nu) scalar (System Specification Section 3.5), given a converged,
    detached coupling pi and a cost matrix C (which may still require grad)."""
    transport_term = envelope_gradient_surrogate(pi, C)
    entropy_term = epsilon * torch.sum(pi * (torch.log(pi) - 1))
    a = pi.sum(dim=1)
    b = pi.sum(dim=0)
    kl_mu = generalized_kl(a, mu)
    kl_nu = generalized_kl(b, nu)
    return transport_term + entropy_term + tau1 * kl_mu + tau2 * kl_nu


@dataclass
class MAOResult:
    D: Tensor  # scalar; differentiable wrt z, s via the envelope theorem
    pi: Tensor  # (N, M), detached
    sinkhorn: SinkhornResult


def entropic_unbalanced_ot(
    z: Tensor,
    s: Tensor,
    epsilon: float,
    tau1: float,
    tau2: float,
    mu: Optional[Tensor] = None,
    nu: Optional[Tensor] = None,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> MAOResult:
    """D_{epsilon,tau}(mu_W, nu_T) for patch embeddings z (N, d) and phrase embeddings s (M, d).

    mu, nu default to the uniform empirical measures of System Specification Section 3.1
    (mu_i = 1/N, nu_j = 1/M) -- the only case v1 actually uses -- but can be overridden for
    testing or future variants.
    """
    N, d_z = z.shape
    M, d_s = s.shape
    if d_z != d_s:
        raise ValueError(f"z and s must share an embedding dim, got {d_z} and {d_s}")

    if mu is None:
        mu = torch.full((N,), 1.0 / N, dtype=z.dtype, device=z.device)
    if nu is None:
        nu = torch.full((M,), 1.0 / M, dtype=s.dtype, device=s.device)

    C = cosine_cost_matrix(z, s)

    sinkhorn_result = sinkhorn_log_domain(
        C.detach(), mu, nu, epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=max_iter, tol=tol
    )

    D = mao_discrepancy_value(sinkhorn_result.pi, C, mu, nu, epsilon, tau1, tau2)

    return MAOResult(D=D, pi=sinkhorn_result.pi, sinkhorn=sinkhorn_result)
