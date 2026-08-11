"""Ground cost (CLAUDE.md Section 3.5): C_ij = c(z_i, s_j) = 1 - cos(z_i, s_j)."""

from __future__ import annotations

from torch import Tensor


def cosine_cost_matrix(z: Tensor, s: Tensor, eps: float = 1e-8) -> Tensor:
    """C_ij = 1 - cos(z_i, s_j) for z: (N, d), s: (M, d) -> C: (N, M).

    Differentiable in z and s (ordinary autograd), which is what the envelope-theorem gradient
    (CLAUDE.md Section 3.7) backpropagates through: grad_theta D = sum_ij pi*_ij grad_theta
    C_ij(theta), where C_ij(theta) = c(z_i(theta), s_j(theta)).

    Norms are clamped away from zero purely for numerical safety (cosine similarity is
    undefined for a zero vector regardless); this does not alter the value for any non-degenerate
    embedding.
    """
    if z.ndim != 2 or s.ndim != 2:
        raise ValueError(f"expected 2D tensors (N, d) and (M, d), got shapes {z.shape} and {s.shape}")
    if z.shape[1] != s.shape[1]:
        raise ValueError(f"embedding dims must match: z has {z.shape[1]}, s has {s.shape[1]}")

    z_norm = z / z.norm(dim=-1, keepdim=True).clamp_min(eps)
    s_norm = s / s.norm(dim=-1, keepdim=True).clamp_min(eps)
    cosine_similarity = z_norm @ s_norm.transpose(0, 1)
    return 1.0 - cosine_similarity
