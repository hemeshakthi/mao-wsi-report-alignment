"""Epsilon/tau schedule (System Specification Section 5, Section 3.9): epsilon on COSINE DECAY from a
stability-favoring start to a sharpness-favoring floor; tau_1, tau_2 FIXED for the whole run.

System Specification 's reasoning for the asymmetry (Section 5): epsilon governs training DYNAMICS that
change over time (early on, randomly-initialized projection heads produce near-noise embeddings,
so a large epsilon buys stability; as they converge, a small epsilon buys sharper correspondence,
per Section 3.9's trade-off). tau_1, tau_2 encode a STRUCTURAL fact about the data -- most patches
correspond to nothing -- that does not change over training, so they don't get a schedule.

diagnose_epsilon_tau_candidates() is the mechanism System Specification Section 5 actually prescribes for
picking epsilon_start/epsilon_floor/tau_1/tau_2's numeric values: "must be tuned empirically using
the coupling-diagnostics monitoring already specified in Section 7 ... not guessed in advance."
It is deliberately a REPORTING tool (returns diagnostics per candidate for a human to read), not
an auto-selector -- System Specification asks for empirical judgment here, not an automated heuristic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from src.core.discrepancy import entropic_unbalanced_ot
from src.core.sinkhorn import coupling_entropy, coupling_sparsity, marginal_violation


@dataclass(frozen=True)
class EpsilonTauSchedule:
    epsilon_start: float
    epsilon_floor: float
    total_steps: int
    tau1: float
    tau2: float

    def __post_init__(self):
        if self.epsilon_start <= 0 or self.epsilon_floor <= 0:
            raise ValueError("epsilon_start and epsilon_floor must both be > 0")
        if self.epsilon_floor > self.epsilon_start:
            raise ValueError(
                f"epsilon_floor ({self.epsilon_floor}) must be <= epsilon_start "
                f"({self.epsilon_start}); System Specification Section 5 decays FROM start TO floor"
            )
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {self.total_steps}")
        if self.tau1 <= 0 or self.tau2 <= 0:
            raise ValueError("tau1 and tau2 must both be > 0")

    def epsilon_at(self, step: int) -> float:
        """Cosine decay from epsilon_start (step 0) to epsilon_floor (step >= total_steps)."""
        progress = min(max(step, 0), self.total_steps) / self.total_steps
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 at step 0, 0 at total_steps
        return self.epsilon_floor + (self.epsilon_start - self.epsilon_floor) * cosine_factor

    def tau_at(self, step: int) -> Tuple[float, float]:
        """tau_1, tau_2 are fixed constants for the entire run (System Specification Section 5) -- `step` is
        accepted only so callers can treat epsilon_at/tau_at uniformly."""
        return self.tau1, self.tau2


def diagnose_epsilon_tau_candidates(
    pairs: Sequence[Tuple[Tensor, Tensor]],
    candidates: Sequence[Tuple[float, float, float]],
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> pd.DataFrame:
    """For each (epsilon, tau1, tau2) candidate, run entropic_unbalanced_ot over `pairs`
    (already-projected (z, s) embedding tensors -- e.g. from a random projection-head init, per
    Section 3.9's "near-noise embeddings" framing of why early-training stability matters) and
    report the System Specification Section 7 G2/G3 coupling diagnostics, averaged over `pairs`, for a human
    to read and choose from. Does not select a "best" candidate itself.
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")
    if not candidates:
        raise ValueError("candidates must be non-empty")

    records = []
    for epsilon, tau1, tau2 in candidates:
        entropies, sparsities, kl_mus, kl_nus, converged_flags = [], [], [], [], []
        for z, s in pairs:
            result = entropic_unbalanced_ot(
                z, s, epsilon=epsilon, tau1=tau1, tau2=tau2, max_iter=max_iter, tol=tol
            )
            entropies.append(coupling_entropy(result.pi).item())
            sparsities.append(coupling_sparsity(result.pi).item())
            mu = torch.full((z.shape[0],), 1.0 / z.shape[0], dtype=result.pi.dtype)
            nu = torch.full((s.shape[0],), 1.0 / s.shape[0], dtype=result.pi.dtype)
            kl_mu, kl_nu = marginal_violation(result.pi, mu, nu)
            kl_mus.append(kl_mu.item())
            kl_nus.append(kl_nu.item())
            converged_flags.append(result.sinkhorn.converged)

        records.append(
            {
                "epsilon": epsilon,
                "tau1": tau1,
                "tau2": tau2,
                "coupling_entropy_mean": float(np.mean(entropies)),
                "coupling_sparsity_mean": float(np.mean(sparsities)),
                "marginal_violation_mu_mean": float(np.mean(kl_mus)),
                "marginal_violation_nu_mean": float(np.mean(kl_nus)),
                "sinkhorn_converged_fraction": float(np.mean(converged_flags)),
            }
        )

    return pd.DataFrame(records)
