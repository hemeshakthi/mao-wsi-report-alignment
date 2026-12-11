"""Fused Gromov-Wasserstein (FGW) Optimal Transport for Computational Pathology (NeurIPS / IEEE TMI).

Jointly aligns:
1. Feature Discrepancy: Morphological appearance via Deep Neural Cost Network C_phi(z_i, s_j)
2. Spatial Graph Topology: 2D glass slide coordinates D^tissue_{ii'} and diagnostic hierarchy D^report_{jj'}

Formulation:
min_Pi  (1 - alpha) * <C, Pi> + alpha * sum_{i,i',j,j'} |D^tissue_{ii'} - D^report_{jj'}|^2 * Pi_ij * Pi_i'j'
        + epsilon * H(Pi) + tau1 * KL(Pi 1, mu) + tau2 * KL(Pi^T 1, nu)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import torch
from torch import Tensor

from src.core.sinkhorn import generalized_kl


@dataclass
class FGWResult:
    pi: Tensor              # Optimal transport plan (N, M)
    cost_feature: Tensor    # <C, Pi>
    cost_gw: Tensor         # Quadratic topological structural cost
    total_cost: Tensor      # Full FGW objective value
    n_outer_iter: int


def compute_spatial_distance_matrix(coordinates: Tensor, normalize: bool = True) -> Tensor:
    """Computes pairwise 2D Euclidean spatial distance matrix D^tissue in R^{N x N}
    from whole slide microscope patch coordinates (x_i, y_i).
    """
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"Expected coordinates shape (N, 2), got {coordinates.shape}")
        
    coords = coordinates.float()
    diff = coords.unsqueeze(1) - coords.unsqueeze(0)  # (N, N, 2)
    dist = torch.norm(diff, dim=-1)                   # (N, N)
    
    if normalize and dist.max() > 0:
        dist = dist / dist.max()
        
    return dist


def compute_clinical_tree_distance_matrix(n_phrases: int) -> Tensor:
    """Computes semantic tree hierarchy distance D^report in R^{M x M} across clinical clauses.
    
    Phrases ordered by diagnostic hierarchy: Organ -> Histological Subtype -> Grade -> Margins.
    """
    indices = torch.arange(n_phrases, dtype=torch.float32)
    dist = torch.abs(indices.unsqueeze(1) - indices.unsqueeze(0))
    if n_phrases > 1:
        dist = dist / (n_phrases - 1.0)
    return dist


def fused_gromov_wasserstein_unbalanced(
    C: Tensor,
    D_tissue: Tensor,
    D_report: Tensor,
    alpha: float = 0.3,
    epsilon: float = 0.05,
    tau1: float = 1.0,
    tau2: float = 1.0,
    max_outer_iter: int = 15,
    sinkhorn_iter: int = 50,
    tol: float = 1e-6,
) -> FGWResult:
    """Solves Entropic Unbalanced Fused Gromov-Wasserstein transport.
    
    Args:
        C: Feature ground cost matrix (N, M) from NeuralMetricCostNetwork or cosine
        D_tissue: Spatial tissue distance matrix (N, N)
        D_report: Clinical hierarchy distance matrix (M, M)
        alpha: Trade-off parameter in [0, 1]. alpha=0 is pure feature OT; alpha=1 is pure GW.
        epsilon: Entropy regularization
        tau1, tau2: Unbalanced marginal KL penalties for stroma rejection
    """
    N, M = C.shape
    device = C.device

    mu = torch.full((N,), 1.0 / N, device=device)
    nu = torch.full((M,), 1.0 / M, device=device)
    log_mu = torch.log(mu)
    log_nu = torch.log(nu)
    lambda1 = tau1 / (tau1 + epsilon)
    lambda2 = tau2 / (tau2 + epsilon)

    # Initialize Pi with uniform or standard Sinkhorn
    Pi = torch.outer(mu, nu)

    # Precompute squared structural distances
    D_tissue_sq = D_tissue ** 2
    D_report_sq = D_report ** 2

    for outer in range(max_outer_iter):
        Pi_prev = Pi.clone()

        # 1. Compute Gromov-Wasserstein gradient tensor:
        # G_ij = (D_tissue_sq Pi 1)_i + (Pi D_report_sq^T 1)_j - 2 (D_tissue Pi D_report^T)_ij
        p_row = Pi.sum(dim=1)  # (N,)
        p_col = Pi.sum(dim=0)  # (M,)

        term1 = (D_tissue_sq @ p_row).unsqueeze(1)                   # (N, 1)
        term2 = (D_report_sq @ p_col).unsqueeze(0)                   # (1, M)
        term3 = 2.0 * (D_tissue @ Pi @ D_report.t())                 # (N, M)

        G = term1 + term2 - term3  # (N, M)

        # 2. Combined effective cost matrix
        C_eff = (1.0 - alpha) * C + alpha * G

        # 3. Log-domain Unbalanced Sinkhorn step on C_eff
        f = torch.zeros(N, device=device)
        g = torch.zeros(M, device=device)

        for _ in range(sinkhorn_iter):
            f_prev = f.clone()
            g_prev = g.clone()

            # Row update
            S = epsilon * torch.logsumexp((g.unsqueeze(0) - C_eff) / epsilon, dim=1)
            f = lambda1 * (epsilon * log_mu - S)

            # Col update
            T = epsilon * torch.logsumexp((f.unsqueeze(1) - C_eff) / epsilon, dim=0)
            g = lambda2 * (epsilon * log_nu - T)

            if max(torch.max(torch.abs(f - f_prev)).item(), torch.max(torch.abs(g - g_prev)).item()) < tol:
                break

        # Updated coupling
        Pi = torch.exp((f.unsqueeze(1) + g.unsqueeze(0) - C_eff) / epsilon)

        # Convergence check
        if torch.max(torch.abs(Pi - Pi_prev)).item() < tol:
            break

    # Final objective values
    cost_feature = torch.sum(C * Pi)
    cost_gw = torch.sum(G * Pi)
    
    a = Pi.sum(dim=1)
    b = Pi.sum(dim=0)
    entropy = epsilon * torch.sum(Pi * (torch.log(Pi.clamp_min(1e-12)) - 1.0))
    kl_terms = tau1 * generalized_kl(a, mu) + tau2 * generalized_kl(b, nu)
    total_cost = (1.0 - alpha) * cost_feature + alpha * cost_gw + entropy + kl_terms

    return FGWResult(
        pi=Pi,
        cost_feature=cost_feature,
        cost_gw=cost_gw,
        total_cost=total_cost,
        n_outer_iter=outer + 1
    )
