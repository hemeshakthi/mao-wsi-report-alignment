"""Checkpointing for the pooled-InfoNCE baselines -- same run-directory layout and TrainingLogger
as Phase 4 (src/learning/checkpointing.py, reused directly here) so Phase 9's dashboard reads
every system's logs the same way. A separate save/load pair exists only because baselines have a
third trainable component (the attention-pooling encoder) that Phase 4's MAO-specific
save_checkpoint/load_checkpoint signature has no slot for.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

# Re-exported so callers only need to import from src.baselines.checkpointing.
from src.learning.checkpointing import TrainingLogger  # noqa: F401


def save_baseline_checkpoint(
    run_dir: Path,
    step: int,
    encoder: torch.nn.Module,
    vision_head: torch.nn.Module,
    text_head: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    extra: Optional[dict] = None,
) -> Path:
    checkpoints_dir = Path(run_dir) / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoints_dir / f"step_{step}.pt"

    payload = {
        "step": step,
        "encoder_state_dict": encoder.state_dict(),
        "vision_head_state_dict": vision_head.state_dict(),
        "text_head_state_dict": text_head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "lr_scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "extra": extra or {},
    }

    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_baseline_checkpoint(
    path: Path,
    encoder: torch.nn.Module,
    vision_head: torch.nn.Module,
    text_head: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    map_location: Optional[str] = None,
) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {path}. Run Phase 5 baseline training first "
            "(src/baselines/training.py) -- this will not fabricate a substitute."
        )
    payload = torch.load(path, map_location=map_location, weights_only=False)
    encoder.load_state_dict(payload["encoder_state_dict"])
    vision_head.load_state_dict(payload["vision_head_state_dict"])
    text_head.load_state_dict(payload["text_head_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if lr_scheduler is not None and payload.get("lr_scheduler_state_dict") is not None:
        lr_scheduler.load_state_dict(payload["lr_scheduler_state_dict"])
    return {"step": payload["step"], "extra": payload.get("extra", {})}
