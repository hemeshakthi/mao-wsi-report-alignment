"""MAO loss assembly: the NCE-style ratio of System Specification Section 3.5, symmetrized.

    L_MAO(theta) = -(1/B) * sum_k log[
        exp(-D(mu_W^(k), nu_T^(k)) / gamma)
        / sum_k' exp(-D(mu_W^(k), nu_T^(k')) / gamma)
    ]   (symmetrized in both image-to-text and text-to-image directions)

Given the batch discrepancy matrix D (B, B) with D[k, k'] = D_{epsilon,tau}(mu_W^(k), nu_T^(k')),
row k of -D/gamma is exactly the logits for classifying which of the B texts pairs with image k,
with the true pair on the diagonal (target index k). That is precisely
torch.nn.functional.cross_entropy(-D/gamma, arange(B)) -- so this loss is implemented on top of
PyTorch's numerically-stable (log-sum-exp-based) cross entropy rather than a hand-rolled softmax
ratio, without changing the quantity being computed. Text-to-image is the same construction on
D's transpose (each column becomes a row: which of the B images pairs with text k').
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from src.core.discrepancy import entropic_unbalanced_ot


def mao_loss_from_discrepancy(D: Tensor, gamma: float, symmetric: bool = True) -> Tensor:
    """The L_MAO scalar given an already-computed (B, B) discrepancy matrix."""
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"D must be square (B, B), got shape {tuple(D.shape)}")
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")

    B = D.shape[0]
    targets = torch.arange(B, device=D.device)
    logits_i2t = -D / gamma

    loss_i2t = F.cross_entropy(logits_i2t, targets)
    if not symmetric:
        return loss_i2t

    loss_t2i = F.cross_entropy(logits_i2t.transpose(0, 1), targets)
    return (loss_i2t + loss_t2i) / 2


def mao_batch_discrepancy_matrix(
    zs: Sequence[Tensor],
    ss: Sequence[Tensor],
    epsilon: float,
    tau1: float,
    tau2: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> Tensor:
    """The (B, B) matrix D[k, k'] = D_{epsilon,tau}(mu_W^(k), nu_T^(k')) for every image-text
    pair in the batch (System Specification Section 3.8: a batch of B pairs needs on the order of B^2
    Sinkhorn solves). Each entry remains differentiable w.r.t. zs[k] and ss[k'] via the envelope
    theorem; built with torch.stack rather than in-place indexing so that per-entry autograd
    graphs survive assembly into the matrix.
    """
    B = len(zs)
    if len(ss) != B:
        raise ValueError(f"zs and ss must have the same batch size, got {len(zs)} and {len(ss)}")

    rows = []
    for k in range(B):
        row = [
            entropic_unbalanced_ot(
                zs[k], ss[kp], epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=max_iter, tol=tol
            ).D
            for kp in range(B)
        ]
        rows.append(torch.stack(row))
    return torch.stack(rows)


def mao_batch_loss(
    zs: Sequence[Tensor],
    ss: Sequence[Tensor],
    epsilon: float,
    tau1: float,
    tau2: float,
    gamma: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
    symmetric: bool = True,
) -> Tensor:
    """End-to-end L_MAO for a batch of B (WSI, report) pairs of patch/phrase embeddings."""
    D = mao_batch_discrepancy_matrix(zs, ss, epsilon, tau1, tau2, max_iter=max_iter, tol=tol)
    return mao_loss_from_discrepancy(D, gamma, symmetric=symmetric)
