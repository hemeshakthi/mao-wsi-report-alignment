"""Validated baseline hyperparameter bundle. System Specification Section 8: baselines use an "identical
Phase 4 training setup" (optimizer, LR range, batch size range) -- the checks here mirror
src/learning/hyperparameters.py's for exactly that reason (kept as a small, separate duplication
rather than importing Phase 4 internals, so this module doesn't reach into and risk coupling
against already-tested MAO-specific code for a handful of shared range checks).

temperature (InfoNCE) has no default, same discipline as MAO's gamma (src/learning/
hyperparameters.py) -- System Specification doesn't hand this project a frozen value for it either, so it is
not guessed here.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.config import load_config

FIXED_WEIGHT_DECAY = 0.01


@dataclass(frozen=True)
class BaselineHyperparameters:
    learning_rate: float
    temperature: float
    total_steps: int
    batch_size: int = 8
    weight_decay: float = FIXED_WEIGHT_DECAY
    gradient_accumulation_steps: int = 1
    seed: int = 42

    def __post_init__(self):
        training_cfg = load_config("training")
        lr_min = training_cfg["optimizer"]["learning_rate"]["min"]
        lr_max = training_cfg["optimizer"]["learning_rate"]["max"]
        if not (lr_min <= self.learning_rate <= lr_max):
            raise ValueError(
                f"learning_rate must be in [{lr_min}, {lr_max}] per System Specification Section 5 "
                f"(Section 8: baselines use an identical training setup), got {self.learning_rate}"
            )

        if abs(self.weight_decay - FIXED_WEIGHT_DECAY) > 1e-12:
            raise ValueError(
                f"weight_decay is frozen at {FIXED_WEIGHT_DECAY} per System Specification Section 5, "
                f"got {self.weight_decay}"
            )

        batch_min = training_cfg["batch"]["size_min"]
        batch_max = training_cfg["batch"]["size_max"]
        if not (batch_min <= self.batch_size <= batch_max):
            raise ValueError(
                f"batch_size must be in [{batch_min}, {batch_max}] per System Specification Section 5, "
                f"got {self.batch_size}"
            )

        if self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {self.total_steps}")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
