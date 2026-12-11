"""Baseline A -- Attention-pooled InfoNCE (System Specification Section 8).

Identical frozen Virchow2 + BioClinicalBERT + linear projection heads + identical Phase 4
training setup as MAO, differing ONLY in using MIL-attention pooling (not mean pooling) into one
embedding per side, then standard InfoNCE instead of MAO. Isolates the learning OBJECTIVE (MAO vs.
InfoNCE) as the sole tested variable -- everything else about this baseline is built to match
Phase 4 as closely as possible on purpose.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from src.baselines.hyperparameters import BaselineHyperparameters
from src.baselines.pooled_encoder import AttentionPooledEncoder
from src.baselines.training import TrainingResult, train_pooled_infonce_baseline
from src.learning.projection_heads import LinearProjectionHead, build_projection_heads
from src.utils.config import load_config


def build_baseline_a_model(
    architecture_config: Optional[dict] = None,
) -> Tuple[LinearProjectionHead, LinearProjectionHead, AttentionPooledEncoder]:
    if architecture_config is None:
        architecture_config = load_config("architecture")
    vision_head, text_head = build_projection_heads(architecture_config)
    embedding_dim = architecture_config["projection_heads"]["output_dim"]
    encoder = AttentionPooledEncoder(embedding_dim, num_visual_queries=1, num_text_queries=1)
    return vision_head, text_head, encoder


def train_baseline_a(
    manifest_path: Path,
    cache_dir: Path,
    run_dir: Path,
    hyperparameters: BaselineHyperparameters,
    architecture_config: Optional[dict] = None,
    **kwargs,
) -> TrainingResult:
    vision_head, text_head, encoder = build_baseline_a_model(architecture_config)
    return train_pooled_infonce_baseline(
        manifest_path, cache_dir, run_dir, encoder, vision_head, text_head, hyperparameters,
        baseline_name="baseline_a_attention_pooled_infonce", **kwargs,
    )
