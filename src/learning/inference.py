"""Live MAO inference from a real trained checkpoint (System Specification Section 3.7's forward pass,
outside of training). Shared by src/visualization/heatmap.py-style callers and Phase 8's backend
-- both need the same "load checkpoint, load cache, project, run entropic_unbalanced_ot" sequence,
so it lives once here rather than being copied a third time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch
from torch import Tensor

from src.core.discrepancy import entropic_unbalanced_ot
from src.learning.checkpointing import load_checkpoint
from src.learning.projection_heads import build_projection_heads
from src.representation.feature_cache import SlideCache, cache_path_for_slide, read_slide_cache
from src.utils.config import load_config


def load_run_hyperparameters(run_dir: Path) -> dict:
    config_path = Path(run_dir) / "config_snapshot.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"no config_snapshot.json at {config_path}. Run Phase 4 training first "
            "(src/learning/training_engine.py) -- this will not fabricate hyperparameters."
        )
    snapshot = json.loads(config_path.read_text(encoding="utf-8"))
    if "hyperparameters" not in snapshot:
        raise ValueError(f"{config_path} has no 'hyperparameters' key -- is this a MAO run directory?")
    return snapshot["hyperparameters"]


def find_latest_checkpoint(run_dir: Path) -> Path:
    checkpoints_dir = Path(run_dir) / "checkpoints"
    checkpoints = (
        sorted(checkpoints_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        if checkpoints_dir.is_dir()
        else []
    )
    if not checkpoints:
        raise FileNotFoundError(
            f"no checkpoints found under {checkpoints_dir}. Run Phase 4/5 training first -- "
            "this will not fabricate a substitute checkpoint."
        )
    return checkpoints[-1]


def find_latest_run_dir(logs_dir: Path, prefix: str) -> Path:
    """Run directories are timestamped (e.g. mao_run_20260101T120000), which sorts correctly
    lexicographically -- the max match is the most recent run."""
    logs_dir = Path(logs_dir)
    candidates: List[Path] = (
        sorted(p for p in logs_dir.glob(f"{prefix}*") if p.is_dir()) if logs_dir.is_dir() else []
    )
    if not candidates:
        raise FileNotFoundError(
            f"no run directories matching '{prefix}*' under {logs_dir}. Run training first -- "
            "this will not fabricate a substitute run."
        )
    return candidates[-1]


@dataclass
class CouplingResult:
    pi: Tensor  # (N, M), detached
    slide_cache: SlideCache
    epsilon: float
    tau1: float
    tau2: float


def compute_coupling(
    checkpoint_path: Path,
    cache_dir: Path,
    patient_id: str,
    file_uuid: str,
    epsilon: float,
    tau1: float,
    tau2: float,
    architecture_config: Optional[dict] = None,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> CouplingResult:
    """Real, live inference: loads a real checkpoint and real cached embeddings, projects them
    through the trained heads, and solves for the real pi* -- never a precomputed or cached
    result. Fails loudly if the checkpoint or cache don't exist.
    """
    if architecture_config is None:
        architecture_config = load_config("architecture")

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {checkpoint_path}. Run Phase 4/5 training first -- this will not "
            "fabricate a substitute result."
        )

    cache_path = cache_path_for_slide(cache_dir, patient_id, file_uuid)
    slide_cache = read_slide_cache(cache_path)  # already fails loudly with a clear message if missing

    vision_head, text_head = build_projection_heads(architecture_config)
    load_checkpoint(checkpoint_path, vision_head, text_head)

    with torch.no_grad():
        projected_patches = vision_head(torch.from_numpy(slide_cache.patch_embeddings))
        projected_phrases = text_head(torch.from_numpy(slide_cache.phrase_embeddings))
        result = entropic_unbalanced_ot(
            projected_patches, projected_phrases, epsilon=epsilon, tau1=tau1, tau2=tau2,
            max_iter=max_iter, tol=tol,
        )

    return CouplingResult(pi=result.pi, slide_cache=slide_cache, epsilon=epsilon, tau1=tau1, tau2=tau2)
