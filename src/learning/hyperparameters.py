"""Validated training hyperparameter bundle (System Specification Section 5).

Every field is either:
  (a) a genuinely  System Specification value/range (weight_decay, learning_rate, batch_size) --
      validated against that exact constraint, or
  (b) a value System Specification explicitly leaves UN (epsilon_start, epsilon_floor, tau1, tau2,
      gamma) -- required as an explicit argument with NO default, because Section 5 says these
      "must be tuned empirically using the coupling-diagnostics monitoring ... not guessed in
      advance." Silently defaulting them to some plausible-looking number would be exactly the
      kind of fabrication this project's engineering discipline forbids. See schedule.py's
      diagnose_epsilon_tau_candidates() for the actual tuning mechanism System Specification prescribes.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.config import load_config

FIXED_WEIGHT_DECAY = 0.01


@dataclass(frozen=True)
class TrainingHyperparameters:
    learning_rate: float
    epsilon_start: float
    epsilon_floor: float
    tau1: float
    tau2: float
    gamma: float
    total_steps: int
    batch_size: int = 8
    weight_decay: float = FIXED_WEIGHT_DECAY
    gradient_accumulation_steps: int = 1
    max_sinkhorn_iter: int = 1000
    sinkhorn_tol: float = 1e-9
    seed: int = 42

    def __post_init__(self):
        training_cfg = load_config("training")
        lr_min = training_cfg["optimizer"]["learning_rate"]["min"]
        lr_max = training_cfg["optimizer"]["learning_rate"]["max"]
        if not (lr_min <= self.learning_rate <= lr_max):
            raise ValueError(
                f"learning_rate must be in [{lr_min}, {lr_max}] per System Specification Section 5, "
                f"got {self.learning_rate}"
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

        if self.epsilon_start <= 0 or self.epsilon_floor <= 0:
            raise ValueError(
                f"epsilon_start ({self.epsilon_start}) and epsilon_floor ({self.epsilon_floor}) "
                "must both be > 0 (System Specification Section 3.5)"
            )
        if self.epsilon_floor > self.epsilon_start:
            raise ValueError(
                f"epsilon_floor ({self.epsilon_floor}) must be <= epsilon_start "
                f"({self.epsilon_start}) -- System Specification Section 5: cosine decay FROM a "
                "stability-favoring start TO a sharpness-favoring floor, i.e. epsilon decreases "
                "over training, never increases"
            )
        if self.tau1 <= 0 or self.tau2 <= 0:
            raise ValueError(f"tau1 ({self.tau1}) and tau2 ({self.tau2}) must both be > 0")
        if self.gamma <= 0:
            raise ValueError(f"gamma ({self.gamma}) must be > 0")
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {self.total_steps}")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
