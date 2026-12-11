"""Score-matrix builders: one per system type, each producing a (N, N) matrix over an evaluation
batch (true match for query i is gallery item i), for src/evaluation/retrieval.py to rank.
Reuses each system's own real training-time machinery rather than reimplementing anything --
MAO's is Phase 2's own batch discrepancy matrix, Baseline A/B are Phase 5's own encoder + scorer.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from torch import Tensor

from src.baselines.baseline_b import mgpath_downstream_ot_score
from src.baselines.pooled_encoder import AttentionPooledEncoder
from src.core.mao_loss import mao_batch_discrepancy_matrix
from src.learning.projection_heads import LinearProjectionHead

# Whether a lower or higher score means "more similar" -- retrieval.py needs this to rank correctly.
MAO_LARGER_IS_BETTER = False       # OT discrepancy: lower = closer
POOLED_COSINE_LARGER_IS_BETTER = True   # cosine similarity: higher = closer
MGPATH_OT_LARGER_IS_BETTER = False      # OT discrepancy: lower = closer


def build_mao_score_matrix(
    patch_embeddings_list: List[Tensor],
    phrase_embeddings_list: List[Tensor],
    vision_head: LinearProjectionHead,
    text_head: LinearProjectionHead,
    epsilon: float,
    tau1: float,
    tau2: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> Tensor:
    """MAO's D_{epsilon,tau} discrepancy matrix (System Specification Section 3.5) over an evaluation batch.
    Lower is better -- see MAO_LARGER_IS_BETTER."""
    zs = [vision_head(pe) for pe in patch_embeddings_list]
    ss = [text_head(pe) for pe in phrase_embeddings_list]
    return mao_batch_discrepancy_matrix(zs, ss, epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=max_iter, tol=tol)


def build_pooled_cosine_score_matrix(
    patch_embeddings_list: List[Tensor],
    phrase_embeddings_list: List[Tensor],
    vision_head: LinearProjectionHead,
    text_head: LinearProjectionHead,
    encoder: AttentionPooledEncoder,
) -> Tensor:
    """Cosine similarity between the two systems' single pooled training-time vectors --
    Baseline A's natural retrieval score (and usable for Baseline B too, for a same-family
    comparison against A). Higher is better -- see POOLED_COSINE_LARGER_IS_BETTER."""
    zs, ss = [], []
    for patch_emb, phrase_emb in zip(patch_embeddings_list, phrase_embeddings_list):
        projected_patches = vision_head(patch_emb)
        projected_phrases = text_head(phrase_emb)
        z, s = encoder.encode_for_training(projected_patches, projected_phrases)
        zs.append(z)
        ss.append(s)
    Z = F.normalize(torch.stack(zs), dim=-1)
    S = F.normalize(torch.stack(ss), dim=-1)
    return Z @ S.transpose(0, 1)


def build_mgpath_score_matrix(
    patch_embeddings_list: List[Tensor],
    phrase_embeddings_list: List[Tensor],
    vision_head: LinearProjectionHead,
    text_head: LinearProjectionHead,
    encoder: AttentionPooledEncoder,
    epsilon: float,
    tau1: float,
    tau2: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> Tensor:
    """Baseline B's actual point (System Specification Section 2): downstream OT between the K RAW visual
    prompts (encoder.encode_visual_prompts, not the aggregated training vector) and unpooled
    phrase embeddings. Lower is better -- see MGPATH_OT_LARGER_IS_BETTER."""
    B = len(patch_embeddings_list)
    if len(phrase_embeddings_list) != B:
        raise ValueError("patch_embeddings_list and phrase_embeddings_list must have the same length")

    prompts_per_query = [encoder.encode_visual_prompts(vision_head(pe)) for pe in patch_embeddings_list]
    phrases_per_gallery = [text_head(phe) for phe in phrase_embeddings_list]

    rows = []
    for i in range(B):
        row = [
            mgpath_downstream_ot_score(
                prompts_per_query[i], phrases_per_gallery[j],
                epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=max_iter, tol=tol,
            )
            for j in range(B)
        ]
        rows.append(torch.stack(row))
    return torch.stack(rows)
