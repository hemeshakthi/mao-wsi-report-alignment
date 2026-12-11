"""Envelope-theorem gradient (System Specification Section 3.7, Section 11 item 5).

System Specification derives, for pi*(theta) at the optimum of a strictly-convex-in-pi (epsilon>0) problem:

    d/d(theta) D(theta) = (partial L / partial theta) evaluated at pi = pi*(theta), pi held FIXED
    grad_theta D_{epsilon,tau}(mu_theta, nu_theta) = sum_ij pi*_ij * grad_theta C_ij(theta)

i.e. the term from pi*'s own dependence on theta vanishes at the optimum, so backprop must run
only through C_ij(theta), weighted by the *constant* pi*.

IMPLEMENTATION NOTE: this is implemented with plain autograd, not a custom torch.autograd
.Function, and that is deliberate, not an oversight -- System Specification Section 3.7 item (3) literally
asks for "backpropagating only through C_ij(theta) via standard autodiff through the encoders,
weighted by pi*". If pi_star has no grad_fn (guaranteed by sinkhorn_log_domain running inside
torch.no_grad(), and checked again here), then for surrogate = sum_ij pi_star_ij * C_ij, ordinary
reverse-mode autograd gives exactly d(surrogate)/d(theta) = sum_ij pi_star_ij * dC_ij/d(theta) --
the pi_star factor contributes no gradient path since it is a plain (non-graph) tensor. Standard
autograd *is* the envelope theorem here; no custom backward pass is needed or should be added.
"""

from __future__ import annotations

import torch
from torch import Tensor


def envelope_gradient_surrogate(pi_star: Tensor, C: Tensor) -> Tensor:
    """sum_ij pi_star_ij * C_ij, whose gradient w.r.t. whatever C depends on is exactly
    System Specification Section 3.7's grad_theta D = sum_ij pi*_ij grad_theta C_ij(theta).

    pi_star must already be detached (requires_grad is False); this function will not silently
    detach it for you. Silently detaching here would hide exactly the class of bug System Specification Section 11 item 5 warns about (an implementation error that corrupts every downstream result
    without raising) -- if pi_star still carries a graph, that means the Sinkhorn iterations
    themselves would get backpropagated through, contradicting Section 3.7's explicit
    requirement, so this is treated as a caller error, not something to paper over.
    """
    if pi_star.requires_grad:
        raise ValueError(
            "pi_star must be detached (requires_grad=False) for the envelope theorem to apply. "
            "Got a pi_star that still carries a gradient graph -- this would backpropagate "
            "through the Sinkhorn iterations themselves, which System Specification Section 3.7 explicitly "
            "prohibits (mathematically unnecessary, and far more memory-expensive)."
        )
    if pi_star.shape != C.shape:
        raise ValueError(f"pi_star and C must have the same shape, got {pi_star.shape} and {C.shape}")

    return torch.sum(pi_star * C)
