"""The MAO training loop (System Specification Section 5, Section 7 Stages E/F/G).

Batch construction: each optimizer micro-step draws B real (WSI, report) pairs (CachedPairDataset)
and computes MAO's genuine B x B discrepancy matrix (src/core/mao_loss.py) -- REAL in-batch
negatives, never a memory bank or pseudo-batch. Gradient accumulation, when enabled, sums the
gradients of `gradient_accumulation_steps` such micro-steps before an optimizer.step() -- System Specification Section 5: "applied ON TOP OF real in-batch negatives, not instead of them." It does not enlarge
any single softmax ratio; it only changes how often the optimizer updates.

Forward/backward: the envelope-theorem gradient machinery (src/core/discrepancy.py,
envelope_gradient.py) already guarantees standard autograd on the returned D value differentiates
correctly through the projection heads without unrolling the Sinkhorn iterations (System Specification Section 3.7) -- this module does not reimplement any of that, it only calls it.

Stage G1/G2/G3 (Section 7): G2 (coupling entropy/sparsity) and G3 (marginal violation) are
computed from each TRUE pair's pi* (the diagonal of the discrepancy matrix, not all B^2 entries --
cheaper, and the meaningful case) and logged every `log_interval` steps. G1 (the N=M=1 balanced-
limit consistency probe) is not explicitly listed in this phase's module bullet list, but System Specification Section 7 frames all three as one coherent "built into the pipeline" requirement, and Section 11
item 5 is explicit that a broken Sinkhorn solver silently corrupts every downstream result without
raising -- so it's included here as a periodic circuit breaker: every `g1_check_interval` steps, a
forced-degenerate (N=M=1) probe is run at LARGE tau (never the run's real, finite tau -- System Specification Section 3.6/Section 7 G1) and training is HALTED if it drifts from the InfoNCE limit beyond
tolerance, since that would mean the solver itself regressed mid-run, not that anything about this
run's data or hyperparameters is unusual.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from src.core.cost import cosine_cost_matrix
from src.core.discrepancy import entropic_unbalanced_ot
from src.core.mao_loss import mao_loss_from_discrepancy
from src.core.sinkhorn import coupling_entropy, coupling_sparsity, marginal_violation
from src.learning.checkpointing import TrainingLogger, save_checkpoint
from src.learning.dataset import CachedPairDataset, collate_pairs
from src.learning.hyperparameters import TrainingHyperparameters
from src.learning.mixed_precision import MixedPrecisionPolicy
from src.learning.projection_heads import LinearProjectionHead, build_projection_heads
from src.learning.schedule import EpsilonTauSchedule
from src.utils.config import load_config

_DEFAULT_G1_LARGE_TAU = 1.0e6


@dataclass
class TrainingResult:
    run_dir: Path
    final_step: int
    final_loss: float


def _infinite_batches(loader: DataLoader) -> Iterator[dict]:
    for epoch in itertools.count():
        for batch in loader:
            yield batch


def _compute_discrepancy_matrix_with_diagnostics(
    zs: Sequence[Tensor],
    ss: Sequence[Tensor],
    epsilon: float,
    tau1: float,
    tau2: float,
    max_iter: int,
    tol: float,
) -> Tuple[Tensor, dict]:
    """The (B, B) discrepancy matrix (differentiable, envelope theorem), plus G2/G3 diagnostics
    averaged over the B TRUE pairs (the diagonal) -- cheaper than all B^2 entries and the
    scientifically meaningful case for "is the model's real coupling behaving sensibly"."""
    B = len(zs)
    rows: List[Tensor] = []
    entropies, sparsities, kl_mus, kl_nus, converged_flags = [], [], [], [], []

    for k in range(B):
        row = []
        for kp in range(B):
            result = entropic_unbalanced_ot(
                zs[k], ss[kp], epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=max_iter, tol=tol
            )
            row.append(result.D)
            if k == kp:
                entropies.append(coupling_entropy(result.pi).item())
                sparsities.append(coupling_sparsity(result.pi).item())
                mu = torch.full((zs[k].shape[0],), 1.0 / zs[k].shape[0], dtype=result.pi.dtype)
                nu = torch.full((ss[kp].shape[0],), 1.0 / ss[kp].shape[0], dtype=result.pi.dtype)
                kl_mu, kl_nu = marginal_violation(result.pi, mu, nu)
                kl_mus.append(kl_mu.item())
                kl_nus.append(kl_nu.item())
                converged_flags.append(result.sinkhorn.converged)
        rows.append(torch.stack(row))

    D_matrix = torch.stack(rows)
    diagnostics = {
        "coupling_entropy_mean": float(np.mean(entropies)),
        "coupling_sparsity_mean": float(np.mean(sparsities)),
        "marginal_violation_mu_mean": float(np.mean(kl_mus)),
        "marginal_violation_nu_mean": float(np.mean(kl_nus)),
        "sinkhorn_converged_fraction": float(np.mean(converged_flags)),
    }
    return D_matrix, diagnostics


def _run_g1_probe(
    vision_head: LinearProjectionHead,
    text_head: LinearProjectionHead,
    sample: dict,
    epsilon: float,
    device: str,
    tolerance: float,
    large_tau: float = _DEFAULT_G1_LARGE_TAU,
) -> float:
    """System Specification Section 7 G1: pool one real batch's first pair down to N=M=1 and confirm the
    discrepancy still matches the balanced (large-tau) InfoNCE limit C - epsilon. Deliberately
    uses `large_tau`, NEVER the run's real (finite, unbalanced) tau -- System Specification Section 3.6 is
    explicit the reduction only holds in that limit. Raises (halting training) if it doesn't,
    since that indicates the solver itself regressed, not anything about this run's data.
    """
    with torch.no_grad():
        z_pooled = vision_head(sample["patch_embeddings"][0].to(device)).mean(dim=0, keepdim=True)
        s_pooled = text_head(sample["phrase_embeddings"][0].to(device)).mean(dim=0, keepdim=True)
        cost = cosine_cost_matrix(z_pooled, s_pooled).item()
        result = entropic_unbalanced_ot(
            z_pooled, s_pooled, epsilon=epsilon, tau1=large_tau, tau2=large_tau,
            max_iter=2000, tol=1e-10,
        )
        gap = abs(result.D.item() - (cost - epsilon))

    if gap > tolerance:
        raise RuntimeError(
            f"Stage G1 consistency probe FAILED: N=M=1 discrepancy at large tau ({large_tau:.0e}) "
            f"deviates from the InfoNCE limit (C - epsilon) by {gap:.6f} (tolerance {tolerance}). "
            "Per System Specification Section 11 item 5, this means the Sinkhorn solver itself may be broken "
            "-- STOP and fix the implementation. Do not raise this tolerance and do not alter "
            "System Specification 's math to make this pass."
        )
    return gap


def train(
    manifest_path: Path,
    cache_dir: Path,
    run_dir: Path,
    hyperparameters: TrainingHyperparameters,
    architecture_config: Optional[dict] = None,
    mixed_precision_policy: Optional[MixedPrecisionPolicy] = None,
    device: Optional[str] = None,
    g1_check_interval: int = 100,
    g1_tolerance: float = 1e-2,
    checkpoint_interval: int = 500,
    log_interval: int = 10,
) -> TrainingResult:
    if architecture_config is None:
        architecture_config = load_config("architecture")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if mixed_precision_policy is None:
        mixed_precision_policy = MixedPrecisionPolicy(device_type=device if device in ("cuda", "cpu") else "cpu")

    torch.manual_seed(hyperparameters.seed)

    vision_head, text_head = build_projection_heads(architecture_config)
    vision_head.to(device)
    text_head.to(device)

    dataset = CachedPairDataset(manifest_path, cache_dir, split="train")
    loader = DataLoader(
        dataset, batch_size=hyperparameters.batch_size, shuffle=True,
        collate_fn=collate_pairs, drop_last=True,
    )
    batches = _infinite_batches(loader)

    optimizer = torch.optim.AdamW(
        list(vision_head.parameters()) + list(text_head.parameters()),
        lr=hyperparameters.learning_rate,
        weight_decay=hyperparameters.weight_decay,
    )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hyperparameters.total_steps)
    schedule = EpsilonTauSchedule(
        epsilon_start=hyperparameters.epsilon_start,
        epsilon_floor=hyperparameters.epsilon_floor,
        total_steps=hyperparameters.total_steps,
        tau1=hyperparameters.tau1,
        tau2=hyperparameters.tau2,
    )

    logger = TrainingLogger(run_dir)
    logger.write_config_snapshot(
        {
            "hyperparameters": hyperparameters.__dict__,
            "architecture_config": architecture_config,
            "device": device,
            "g1_check_interval": g1_check_interval,
            "g1_tolerance": g1_tolerance,
        }
    )

    final_loss = float("nan")
    step = 0
    optimizer.zero_grad()

    while step < hyperparameters.total_steps:
        epsilon = schedule.epsilon_at(step)
        tau1, tau2 = schedule.tau_at(step)

        micro_losses = []
        micro_diagnostics = []
        last_batch = None

        for _ in range(hyperparameters.gradient_accumulation_steps):
            batch = next(batches)
            last_batch = batch
            patch_embs = [pe.to(device) for pe in batch["patch_embeddings"]]
            phrase_embs = [pe.to(device) for pe in batch["phrase_embeddings"]]

            projected_z = [vision_head(pe) for pe in patch_embs]
            projected_s = [text_head(pe) for pe in phrase_embs]

            with mixed_precision_policy.sinkhorn_autocast():
                D_matrix, diagnostics = _compute_discrepancy_matrix_with_diagnostics(
                    projected_z, projected_s, epsilon, tau1, tau2,
                    max_iter=hyperparameters.max_sinkhorn_iter, tol=hyperparameters.sinkhorn_tol,
                )
            loss = mao_loss_from_discrepancy(D_matrix, gamma=hyperparameters.gamma)
            (loss / hyperparameters.gradient_accumulation_steps).backward()

            micro_losses.append(loss.item())
            micro_diagnostics.append(diagnostics)

        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()
        step += 1
        final_loss = float(np.mean(micro_losses))

        if step % g1_check_interval == 0:
            g1_gap = _run_g1_probe(vision_head, text_head, last_batch, epsilon, device, g1_tolerance)
        else:
            g1_gap = None

        if step % log_interval == 0 or step == hyperparameters.total_steps:
            record = {
                "step": step,
                "loss": final_loss,
                "epsilon": epsilon,
                "tau1": tau1,
                "tau2": tau2,
                "learning_rate": lr_scheduler.get_last_lr()[0],
                "coupling_entropy_mean": float(np.mean([d["coupling_entropy_mean"] for d in micro_diagnostics])),
                "coupling_sparsity_mean": float(np.mean([d["coupling_sparsity_mean"] for d in micro_diagnostics])),
                "marginal_violation_mu_mean": float(np.mean([d["marginal_violation_mu_mean"] for d in micro_diagnostics])),
                "marginal_violation_nu_mean": float(np.mean([d["marginal_violation_nu_mean"] for d in micro_diagnostics])),
                "sinkhorn_converged_fraction": float(np.mean([d["sinkhorn_converged_fraction"] for d in micro_diagnostics])),
                "g1_gap": g1_gap,
            }
            logger.log_step(record)

        if step % checkpoint_interval == 0 or step == hyperparameters.total_steps:
            save_checkpoint(run_dir, step, vision_head, text_head, optimizer, lr_scheduler)

    return TrainingResult(run_dir=Path(run_dir), final_step=step, final_loss=final_loss)
