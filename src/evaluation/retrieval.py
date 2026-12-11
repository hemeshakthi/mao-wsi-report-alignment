"""Retrieval evaluation: Recall@1/5/10, both directions (System Specification Section 8's PRIMARY metric,
matching the PathAlign evaluation convention). Operates on a precomputed (N, N) score matrix
(src/evaluation/scoring.py builds one per system type) with the true match for query i at
gallery index i -- image-to-text is the matrix as given, text-to-image is its transpose.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
from torch import Tensor

DEFAULT_K_VALUES = (1, 5, 10)


def rank_positions(scores: Tensor, larger_is_better: bool) -> Tensor:
    """0-indexed rank of the true match (diagonal) for each query, from a (N, N) score matrix."""
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError(
            f"expected a square (N, N) score matrix with true matches on the diagonal, "
            f"got shape {tuple(scores.shape)}"
        )
    N = scores.shape[0]
    order = torch.argsort(scores, dim=1, descending=larger_is_better)  # best-to-worst gallery indices per query
    true_indices = torch.arange(N, device=scores.device).unsqueeze(1)
    return (order == true_indices).float().argmax(dim=1)


def recall_at_k(scores: Tensor, k_values: Sequence[int] = DEFAULT_K_VALUES, larger_is_better: bool = True) -> Dict[int, float]:
    N = scores.shape[0]
    if any(k > N for k in k_values):
        raise ValueError(f"k values {k_values} exceed gallery size {N}")
    ranks = rank_positions(scores, larger_is_better)
    return {k: float((ranks < k).float().mean().item()) for k in k_values}


def per_query_hits(scores: Tensor, k: int, larger_is_better: bool = True) -> np.ndarray:
    """Boolean array, one entry per query: was the true match within the top k? Used by
    src/evaluation/statistics.py's paired bootstrap, which needs per-query (not just aggregate)
    values to resample correctly."""
    ranks = rank_positions(scores, larger_is_better)
    return (ranks < k).cpu().numpy()


def evaluate_retrieval(
    scores: Tensor, k_values: Sequence[int] = DEFAULT_K_VALUES, larger_is_better: bool = True
) -> dict:
    """System Specification Section 8: Recall@1/5/10, both image-to-text and text-to-image directions."""
    return {
        "image_to_text": recall_at_k(scores, k_values, larger_is_better),
        "text_to_image": recall_at_k(scores.transpose(0, 1), k_values, larger_is_better),
        "n": int(scores.shape[0]),
        "k_values": list(k_values),
    }
