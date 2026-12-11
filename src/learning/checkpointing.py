"""Checkpointing and structured logging (System Specification Section 5, Section 7 Stage G2/G3).

Layout under a run directory (results/logs/{run_id}/), deliberately stable and simple since
Phase 9's dashboard reads these files directly, not anything hand-summarized later:

    results/logs/{run_id}/config_snapshot.json   -- exact hyperparameters used, written once
    results/logs/{run_id}/metrics.jsonl          -- one JSON object per logged step (append-only)
    results/logs/{run_id}/checkpoints/step_{N}.pt -- projection-head + optimizer + scheduler state
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch


class TrainingLogger:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.config_path = self.run_dir / "config_snapshot.json"

    def write_config_snapshot(self, config: dict) -> None:
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, default=str)

    def log_step(self, record: dict) -> None:
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")


def save_checkpoint(
    run_dir: Path,
    step: int,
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
        "vision_head_state_dict": vision_head.state_dict(),
        "text_head_state_dict": text_head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "lr_scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "extra": extra or {},
    }

    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)  # atomic-ish, avoids a half-written checkpoint on crash
    return path


def load_checkpoint(
    path: Path,
    vision_head: torch.nn.Module,
    text_head: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    map_location: Optional[str] = None,
) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {path}. Run Phase 4 training first "
            "(src/learning/training_engine.py) -- this will not fabricate a substitute."
        )
    payload = torch.load(path, map_location=map_location, weights_only=False)
    vision_head.load_state_dict(payload["vision_head_state_dict"])
    text_head.load_state_dict(payload["text_head_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if lr_scheduler is not None and payload.get("lr_scheduler_state_dict") is not None:
        lr_scheduler.load_state_dict(payload["lr_scheduler_state_dict"])
    return {"step": payload["step"], "extra": payload.get("extra", {})}
