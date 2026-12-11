"""Standard InfoNCE loss (System Specification Section 8, Baseline A/B's training objective) on pooled,
single-vector-per-side embeddings -- the point-level contrastive estimation System Specification Section 3.2
explains MAO exists specifically to avoid needing (by pooling first). Symmetrized image-to-text /
text-to-image, matching the same cross-entropy-on-cosine-logits construction as
src/core/mao_loss.py's mao_loss_from_discrepancy, so the two objectives are compared as fairly as
possible -- everything identical except MAO's discrepancy score vs. plain cosine similarity here.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def infonce_loss(z: Tensor, s: Tensor, temperature: float, symmetric: bool = True) -> Tensor:
    """z, s: (B, d) pooled embeddings, one true pair per row index (z[k] pairs with s[k])."""
    if z.shape != s.shape:
        raise ValueError(f"z and s must have the same shape, got {tuple(z.shape)} and {tuple(s.shape)}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    B = z.shape[0]
    z_norm = F.normalize(z, dim=-1)
    s_norm = F.normalize(s, dim=-1)
    logits = (z_norm @ s_norm.transpose(0, 1)) / temperature

    targets = torch.arange(B, device=z.device)
    loss_i2t = F.cross_entropy(logits, targets)
    if not symmetric:
        return loss_i2t

    loss_t2i = F.cross_entropy(logits.transpose(0, 1), targets)
    return (loss_i2t + loss_t2i) / 2
