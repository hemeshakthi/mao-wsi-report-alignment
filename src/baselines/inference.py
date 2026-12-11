"""Live Baseline A attention-pooling inference from a real trained checkpoint, mirroring
src/learning/inference.py's compute_coupling -- the same "load checkpoint, load cache, project"
sequence, but exposing the per-patch attention WEIGHT vector rather than solving an OT coupling.
Phase 9's dashboard needs this to render Baseline A's pooled-attention heatmap side by side with
MAO's transport-mass heatmap for the identical WSI-report pair (System Specification Section 8).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor

from src.baselines.baseline_a import build_baseline_a_model
from src.baselines.checkpointing import load_baseline_checkpoint
from src.representation.feature_cache import SlideCache, cache_path_for_slide, read_slide_cache
from src.utils.config import load_config


@dataclass
class AttentionResult:
    attention_weights: Tensor  # (N,), detached
    slide_cache: SlideCache


def compute_baseline_attention(
    checkpoint_path: Path,
    cache_dir: Path,
    patient_id: str,
    file_uuid: str,
    architecture_config: Optional[dict] = None,
) -> AttentionResult:
    """Real, live inference: loads a real Baseline A checkpoint and real cached embeddings,
    projects them through the trained heads, and computes the real per-patch attention weight --
    never a precomputed or cached result. Fails loudly if the checkpoint or cache don't exist.
    """
    if architecture_config is None:
        architecture_config = load_config("architecture")

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {checkpoint_path}. Run Phase 5 baseline training first "
            "(src/baselines/training.py) -- this will not fabricate a substitute result."
        )

    cache_path = cache_path_for_slide(cache_dir, patient_id, file_uuid)
    slide_cache = read_slide_cache(cache_path)  # already fails loudly with a clear message if missing

    vision_head, text_head, encoder = build_baseline_a_model(architecture_config)
    load_baseline_checkpoint(checkpoint_path, encoder, vision_head, text_head)

    with torch.no_grad():
        projected_patches = vision_head(torch.from_numpy(slide_cache.patch_embeddings))
        weights = encoder.visual_attention_weights(projected_patches)

    return AttentionResult(attention_weights=weights, slide_cache=slide_cache)
