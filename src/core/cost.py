"""Ground cost formulations for Optimal Transport in Computational Pathology.

Supports:
1. NeuralMetricCostNetwork: Deep non-linear neural cost network C_phi(z_i, s_j) parameterized by
   multi-layer interactions [z_i || s_j || |z_i - s_j| || z_i * s_j] with Softplus activation.
2. MahalanobisMetricCost: Low-rank learned Riemannian Mahalanobis metric tensor M = L^T L + lambda*I.
3. HyperbolicPoincareCost: Non-Euclidean Riemannian geodesic metric on the Poincare ball for hierarchical tumor staging.
4. CosineCostMatrix: Legacy non-parametric baseline C_ij = 1 - cos(z_i, s_j).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class NeuralMetricCostNetwork(nn.Module):
    """Deep Ground Metric Learning Network C_phi(z_i, s_j) (Cuturi & Avis, JMLR; Paty & Cuturi, ICML).
    
    Replaces non-parametric cosine similarity with a parameterized deep neural network
    that learns non-linear semantic distance between pathology patches and clinical phrases.
    """
    def __init__(self, embed_dim: int = 512, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        input_dim = 4 * embed_dim  # [z, s, |z - s|, z * s]
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Softplus(),  # Ensures strictly non-negative ground cost: C_ij >= 0
        )
        # Initialize final layer weights small so initial cost starts near smooth distances
        nn.init.normal_(self.net[7].weight, std=0.01)
        nn.init.constant_(self.net[7].bias, 0.5)

    def forward(self, z: Tensor, s: Tensor) -> Tensor:
        """Computes pairwise cost matrix C in R^{N x M}.
        
        Args:
            z: Visual patch embeddings (N, d)
            s: Text phrase embeddings (M, d)
            
        Returns:
            C: Cost matrix (N, M) where C_ij >= 0
        """
        N, d = z.shape
        M, d_s = s.shape
        if d != self.embed_dim or d_s != self.embed_dim:
            raise ValueError(f"Expected embedding dim {self.embed_dim}, got z:{d}, s:{d_s}")

        # Expand for pairwise combinations
        z_exp = z.unsqueeze(1).expand(N, M, d)      # (N, M, d)
        s_exp = s.unsqueeze(0).expand(N, M, d)      # (N, M, d)
        
        diff = torch.abs(z_exp - s_exp)             # (N, M, d)
        prod = z_exp * s_exp                        # (N, M, d)
        
        # Interaction feature vector: 4 * d
        interaction = torch.cat([z_exp, s_exp, diff, prod], dim=-1)  # (N, M, 4d)
        cost = self.net(interaction).squeeze(-1)                      # (N, M)
        return cost


class MahalanobisMetricCost(nn.Module):
    """Learned Low-Rank Mahalanobis Metric Tensor d_M(z, s) = (z - s)^T M (z - s).
    
    Parameterized as M = L L^T + lambda*I where L in R^{d x rank}.
    Guarantees Symmetric Positive Definiteness (SPD) and triangle inequality.
    """
    def __init__(self, embed_dim: int = 512, rank: int = 64, reg: float = 0.01):
        super().__init__()
        self.embed_dim = embed_dim
        self.rank = rank
        self.reg = reg
        self.L = nn.Parameter(torch.randn(embed_dim, rank) * 0.02)

    def forward(self, z: Tensor, s: Tensor) -> Tensor:
        """Computes low-rank Mahalanobis distance matrix (N, M)."""
        # (z - s) projected by L: z @ L - s @ L
        z_proj = z @ self.L  # (N, rank)
        s_proj = s @ self.L  # (M, rank)
        
        # Pairwise squared Euclidean distance in projected space
        z_sq = (z_proj ** 2).sum(dim=1, keepdim=True)  # (N, 1)
        s_sq = (s_proj ** 2).sum(dim=1, keepdim=True).t()  # (1, M)
        proj_dist = z_sq + s_sq - 2.0 * (z_proj @ s_proj.t())  # (N, M)
        
        # Regularization term: lambda * ||z - s||^2
        z_base_sq = (z ** 2).sum(dim=1, keepdim=True)
        s_base_sq = (s ** 2).sum(dim=1, keepdim=True).t()
        base_dist = z_base_sq + s_base_sq - 2.0 * (z @ s.t())
        
        cost = torch.clamp_min(proj_dist + self.reg * base_dist, 0.0)
        return torch.sqrt(cost + 1e-8)


def hyperbolic_poincare_cost_matrix(z: Tensor, s: Tensor, c: float = 1.0, eps: float = 1e-5) -> Tensor:
    """Computes exact Riemannian geodesic distance on the Poincare ball D^d.
    
    d_D(z_i, s_j) = (1 / sqrt(c)) * arcosh(1 + 2c * ||z_i - s_j||^2 / ((1 - c*||z_i||^2) * (1 - c*||s_j||^2)))
    
    Models hierarchical cancer progression (organ -> subtype -> grade -> metastasis).
    """
    if z.ndim != 2 or s.ndim != 2:
        raise ValueError("Expected 2D tensors")

    # Project embeddings strictly inside the Poincare ball ||u|| < 1/sqrt(c)
    max_norm = (1.0 / (c ** 0.5)) - eps
    z_norm = z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    s_norm = s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    
    z_clipped = torch.where(z_norm > max_norm, z * (max_norm / z_norm), z)
    s_clipped = torch.where(s_norm > max_norm, s * (max_norm / s_norm), s)
    
    # Pairwise squared Euclidean distance
    z_sq = (z_clipped ** 2).sum(dim=-1, keepdim=True)     # (N, 1)
    s_sq = (s_clipped ** 2).sum(dim=-1, keepdim=True).t()   # (1, M)
    euclid_sq = torch.clamp_min(z_sq + s_sq - 2.0 * (z_clipped @ s_clipped.t()), 0.0)  # (N, M)
    
    # Conformal factor
    denom = (1.0 - c * z_sq).clamp_min(eps) * (1.0 - c * s_sq).clamp_min(eps)  # (N, M)
    
    # Poincare argument: 1 + 2 * c * ||z - s||^2 / ((1 - c||z||^2) * (1 - c||s||^2))
    arg = 1.0 + 2.0 * c * (euclid_sq / denom)
    arg = torch.clamp_min(arg, 1.0 + eps)
    
    # arcosh(x) = ln(x + sqrt(x^2 - 1))
    geodesic = (1.0 / (c ** 0.5)) * torch.acosh(arg)
    return geodesic


def cosine_cost_matrix(z: Tensor, s: Tensor, eps: float = 1e-8) -> Tensor:
    """C_ij = 1 - cos(z_i, s_j) for z: (N, d), s: (M, d) -> C: (N, M).
    
    Legacy baseline ground cost.
    """
    if z.ndim != 2 or s.ndim != 2:
        raise ValueError(f"expected 2D tensors (N, d) and (M, d), got shapes {z.shape} and {s.shape}")
    if z.shape[1] != s.shape[1]:
        raise ValueError(f"embedding dims must match: z has {z.shape[1]}, s has {s.shape[1]}")

    z_norm = z / z.norm(dim=-1, keepdim=True).clamp_min(eps)
    s_norm = s / s.norm(dim=-1, keepdim=True).clamp_min(eps)
    cosine_similarity = z_norm @ s_norm.transpose(0, 1)
    return 1.0 - cosine_similarity
