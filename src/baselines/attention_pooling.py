"""Gated MIL-attention pooling (Ilse et al. 2018, ABMIL-style): the pooling mechanism
CLAM/CONCH/PLIP/MI-Zero actually use (System Specification Section 8), not generic dot-product attention and
explicitly not mean pooling. No value projection -- pooled vectors are weighted averages of the
raw input instances themselves (h_i), keeping the pooled output in the same embedding space as
the individual patch/phrase embeddings being pooled, matching the classic ABMIL formulation.

num_queries=1 is the standard single-vector case (Baseline A). num_queries=K>1 runs K
independent attention distributions over the same set of instances, producing K pooled vectors
-- generalizing ABMIL to MGPath's "small handful of pre-pooled prompt vectors" (System Specification Section 2), used by Baseline B.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


class AttentionPooling(nn.Module):
    def __init__(self, input_dim: int, num_queries: int = 1, hidden_dim: Optional[int] = None):
        super().__init__()
        if num_queries < 1:
            raise ValueError(f"num_queries must be >= 1, got {num_queries}")
        hidden_dim = hidden_dim or input_dim
        self.V = nn.Linear(input_dim, hidden_dim)
        self.U = nn.Linear(input_dim, hidden_dim)
        self.w = nn.Linear(hidden_dim, num_queries, bias=False)
        self.num_queries = num_queries

    def attention_weights(self, x: Tensor) -> Tensor:
        """x: (N, input_dim) -> (num_queries, N) softmax attention weights, exposed separately
        from forward's pooled output for interpretability use (System Specification Section 8: Phase 9's
        dashboard renders these as Baseline A's pooled-attention heatmap)."""
        if x.ndim != 2:
            raise ValueError(f"expected x of shape (N, input_dim), got {tuple(x.shape)}")
        gated = torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))  # (N, hidden_dim)
        scores = self.w(gated).transpose(0, 1)  # (num_queries, N)
        return torch.softmax(scores, dim=-1)  # softmax over instances, per query

    def forward(self, x: Tensor) -> Tensor:
        """x: (N, input_dim) -> (num_queries, input_dim)."""
        weights = self.attention_weights(x)  # (num_queries, N)
        return weights @ x  # (num_queries, input_dim)
