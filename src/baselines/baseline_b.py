"""Baseline B -- reimplemented MGPath (System Specification Section 2, Section 8).

System Specification Section 2's novelty audit of MGPath identifies four specific structural facts this
reimplementation must replicate to be a fair test of the novelty claim, not a strawman:
  (a) OT is applied only DOWNSTREAM, on a small handful of PRE-POOLED prompt vectors, never on
      raw patches -- see mgpath_downstream_ot_score() below. Not used during training at all.
  (b) MGPath's own FOUNDATIONAL alignment step (i.e. what actually gets trained) still uses
      standard InfoNCE, not OT -- so training here is the SAME infonce_loss as Baseline A, and
      training-time code has no reference to the Sinkhorn solver at all.
  (c) MGPath uses synthetic class-description prompts, not real diagnostic report text. This
      reimplementation trains on this project's own real pilot data (same manifest/cache/splits
      as MAO and Baseline A) instead, since the goal is a fair, apples-to-apples comparison on
      identical data, not a literal reproduction of MGPath's own training corpus.
  (d) MGPath doesn't need scalable OT solvers because it never operates past prompt scale. This
      reimplementation reuses this project's own validated log-domain Sinkhorn solver (src/core/)
      regardless, since Section 2's critique is about WHERE MGPath applies OT, not which specific
      solver it happens to use -- there's no reason to build a worse solver for this baseline.

DESIGN CHOICE NOT SPECIFIED BY System Specification : MGPath's "small handful" of visual prompts is only
described qualitatively (Section 2). DEFAULT_NUM_PROMPTS=8 is a reasonable stand-in, not an
empirically tuned or System Specification -frozen number (unlike epsilon/tau/gamma, Section 2 does not demand
empirical tuning here) -- overridable via the num_prompts argument below.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from torch import Tensor

from src.baselines.hyperparameters import BaselineHyperparameters
from src.baselines.pooled_encoder import AttentionPooledEncoder
from src.baselines.training import TrainingResult, train_pooled_infonce_baseline
from src.core.discrepancy import entropic_unbalanced_ot
from src.learning.projection_heads import LinearProjectionHead, build_projection_heads
from src.utils.config import load_config

DEFAULT_NUM_PROMPTS = 8  # System Specification Section 2: "a small handful" -- not further specified there


def build_baseline_b_model(
    architecture_config: Optional[dict] = None,
    num_prompts: int = DEFAULT_NUM_PROMPTS,
) -> Tuple[LinearProjectionHead, LinearProjectionHead, AttentionPooledEncoder]:
    if architecture_config is None:
        architecture_config = load_config("architecture")
    vision_head, text_head = build_projection_heads(architecture_config)
    embedding_dim = architecture_config["projection_heads"]["output_dim"]
    encoder = AttentionPooledEncoder(embedding_dim, num_visual_queries=num_prompts, num_text_queries=1)
    return vision_head, text_head, encoder


def train_baseline_b(
    manifest_path: Path,
    cache_dir: Path,
    run_dir: Path,
    hyperparameters: BaselineHyperparameters,
    architecture_config: Optional[dict] = None,
    num_prompts: int = DEFAULT_NUM_PROMPTS,
    **kwargs,
) -> TrainingResult:
    """Trains with plain InfoNCE on the aggregated single vector (point (b) above) -- OT never
    appears in this function. See mgpath_downstream_ot_score() for the separate, downstream-only
    OT step Phase 6's evaluation code is expected to call."""
    vision_head, text_head, encoder = build_baseline_b_model(architecture_config, num_prompts)
    return train_pooled_infonce_baseline(
        manifest_path, cache_dir, run_dir, encoder, vision_head, text_head, hyperparameters,
        baseline_name="baseline_b_mgpath_reimplementation", **kwargs,
    )


def mgpath_downstream_ot_score(
    prompts: Tensor,
    phrases: Tensor,
    epsilon: float,
    tau1: float,
    tau2: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> Tensor:
    """The downstream-only OT step (System Specification Section 2, point (a)): an entropic unbalanced OT
    discrepancy between K pooled visual PROMPTS (encoder.encode_visual_prompts(...), NOT the
    single training-time vector) and M real phrase embeddings. Reuses this project's own
    validated Sinkhorn solver (src/core/discrepancy.py) -- never called during training, only by
    evaluation code (Phase 6) as an alternative retrieval score to plain cosine similarity.
    """
    result = entropic_unbalanced_ot(
        prompts, phrases, epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=max_iter, tol=tol
    )
    return result.D
