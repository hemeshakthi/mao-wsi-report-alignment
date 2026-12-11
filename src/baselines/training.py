"""Shared training loop for both pooled-InfoNCE baselines (System Specification Section 8: Baselines A and B
use an "identical Phase 4 training setup," differing only in the pooling architecture passed in).
Reuses Phase 4's CachedPairDataset/collate_pairs/TrainingLogger unchanged -- same manifest, same
cache, same patient-level splits as the MAO run, and the same structured results/logs/ format.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baselines.checkpointing import TrainingLogger, save_baseline_checkpoint
from src.baselines.hyperparameters import BaselineHyperparameters
from src.baselines.infonce_loss import infonce_loss
from src.baselines.pooled_encoder import AttentionPooledEncoder
from src.learning.dataset import CachedPairDataset, collate_pairs
from src.learning.projection_heads import LinearProjectionHead


@dataclass
class TrainingResult:
    run_dir: Path
    final_step: int
    final_loss: float


def _infinite_batches(loader: DataLoader) -> Iterator[dict]:
    for _ in itertools.count():
        for batch in loader:
            yield batch


def train_pooled_infonce_baseline(
    manifest_path: Path,
    cache_dir: Path,
    run_dir: Path,
    encoder: AttentionPooledEncoder,
    vision_head: LinearProjectionHead,
    text_head: LinearProjectionHead,
    hyperparameters: BaselineHyperparameters,
    device: Optional[str] = None,
    checkpoint_interval: int = 500,
    log_interval: int = 10,
    baseline_name: str = "baseline",
) -> TrainingResult:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(hyperparameters.seed)

    encoder.to(device)
    vision_head.to(device)
    text_head.to(device)

    dataset = CachedPairDataset(manifest_path, cache_dir, split="train")
    loader = DataLoader(
        dataset, batch_size=hyperparameters.batch_size, shuffle=True,
        collate_fn=collate_pairs, drop_last=True,
    )
    batches = _infinite_batches(loader)

    params = list(encoder.parameters()) + list(vision_head.parameters()) + list(text_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=hyperparameters.learning_rate, weight_decay=hyperparameters.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hyperparameters.total_steps)

    logger = TrainingLogger(run_dir)
    logger.write_config_snapshot(
        {
            "baseline_name": baseline_name,
            "hyperparameters": hyperparameters.__dict__,
            "num_visual_queries": encoder.num_visual_queries,
            "device": device,
        }
    )

    final_loss = float("nan")
    step = 0
    optimizer.zero_grad()

    while step < hyperparameters.total_steps:
        micro_losses = []

        for _ in range(hyperparameters.gradient_accumulation_steps):
            batch = next(batches)
            zs, ss = [], []
            for patch_emb, phrase_emb in zip(batch["patch_embeddings"], batch["phrase_embeddings"]):
                projected_patches = vision_head(patch_emb.to(device))
                projected_phrases = text_head(phrase_emb.to(device))
                z, s = encoder.encode_for_training(projected_patches, projected_phrases)
                zs.append(z)
                ss.append(s)

            Z = torch.stack(zs)
            S = torch.stack(ss)
            loss = infonce_loss(Z, S, temperature=hyperparameters.temperature)
            (loss / hyperparameters.gradient_accumulation_steps).backward()
            micro_losses.append(loss.item())

        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()
        step += 1
        final_loss = float(np.mean(micro_losses))

        if step % log_interval == 0 or step == hyperparameters.total_steps:
            logger.log_step(
                {
                    "step": step,
                    "loss": final_loss,
                    "learning_rate": lr_scheduler.get_last_lr()[0],
                }
            )

        if step % checkpoint_interval == 0 or step == hyperparameters.total_steps:
            save_baseline_checkpoint(run_dir, step, encoder, vision_head, text_head, optimizer, lr_scheduler)

    return TrainingResult(run_dir=Path(run_dir), final_step=step, final_loss=final_loss)
