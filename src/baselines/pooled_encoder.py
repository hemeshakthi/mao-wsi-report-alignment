"""AttentionPooledEncoder: shared by Baseline A and Baseline B (System Specification Section 8) -- both are
"identical Virchow2+BioClinicalBERT+projection heads+training setup," differing only in how many
visual attention queries are used (1 for A, K>1 for B) and what happens with the result (A trains
directly on its single pooled vector; B further aggregates its K prompts for training but keeps
the raw K prompts available for Baseline B's downstream OT scoring, per System Specification Section 2).

Text is pooled with a single query for both baselines -- System Specification Section 2 describes MGPath's
multi-prompt treatment as specifically a VISUAL-side mechanism (pooling many patches into a
handful of prompts); its text side (one description per class) has no analogous "many instances
to pool" structure to generalize, so only the visual side gets num_queries > 1.
"""

from __future__ import annotations

from typing import Tuple

import torch.nn as nn
from torch import Tensor

from src.baselines.attention_pooling import AttentionPooling


class AttentionPooledEncoder(nn.Module):
    def __init__(self, embedding_dim: int, num_visual_queries: int = 1, num_text_queries: int = 1):
        super().__init__()
        self.num_visual_queries = num_visual_queries
        self.vision_pool = AttentionPooling(embedding_dim, num_queries=num_visual_queries)
        self.text_pool = AttentionPooling(embedding_dim, num_queries=num_text_queries)
        self.visual_aggregator = (
            AttentionPooling(embedding_dim, num_queries=1) if num_visual_queries > 1 else None
        )

    def encode_visual_prompts(self, projected_patches: Tensor) -> Tensor:
        """(N, d) projected patch embeddings -> (num_visual_queries, d) pooled prompt vectors."""
        return self.vision_pool(projected_patches)

    def visual_attention_weights(self, projected_patches: Tensor) -> Tensor:
        """(N, d) -> (N,) per-patch attention weight. Only defined for single-query pooling
        (Baseline A); Baseline B's K>1 prompts have no single per-patch weight to expose this way."""
        if self.num_visual_queries != 1:
            raise ValueError(
                f"visual_attention_weights is only defined for num_visual_queries=1 (Baseline A), "
                f"got {self.num_visual_queries}"
            )
        return self.vision_pool.attention_weights(projected_patches).squeeze(0)

    def encode_text(self, projected_phrases: Tensor) -> Tensor:
        """(M, d) projected phrase embeddings -> (d,) single pooled vector."""
        pooled = self.text_pool(projected_phrases)  # (num_text_queries, d)
        return pooled.mean(dim=0) if pooled.shape[0] > 1 else pooled.squeeze(0)

    def encode_for_training(self, projected_patches: Tensor, projected_phrases: Tensor) -> Tuple[Tensor, Tensor]:
        """Always returns exactly one pooled vector per side -- the actual InfoNCE training
        target (System Specification Section 8: MGPath's own foundational alignment step uses standard
        InfoNCE, not OT; OT is downstream-only, see baseline_b.py's mgpath_downstream_ot_score)."""
        prompts = self.encode_visual_prompts(projected_patches)  # (num_visual_queries, d)
        if self.visual_aggregator is not None:
            z = self.visual_aggregator(prompts).squeeze(0)
        else:
            z = prompts.squeeze(0)
        s = self.encode_text(projected_phrases)
        return z, s
