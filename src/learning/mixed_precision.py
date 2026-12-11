"""Per-module mixed-precision POLICY (System Specification Section 5, Section 3.9) -- never one blanket
setting for the whole training loop.

fp16/bf16 is safe for the frozen encoders' forward passes; fp32 is MANDATORY for the Sinkhorn
solver (Section 3.7's log-domain solver is numerically stabilized for fp32, not fp16/bf16, and
Section 3.9 documents small-epsilon instability as a real, non-hypothetical risk this project's
own epsilon-annealing schedule will actually reach). SINKHORN_DTYPE is therefore not a
constructor parameter at all -- there is no argument that could set it to anything but fp32,
so this can't be misconfigured by a caller, only bypassed by someone deliberately rewriting this
module (which is exactly the kind of change that should show up in a diff, not in a config file).

NOTE on where the encoder policy actually applies: in this project's v1 design, the frozen
encoders run ONCE, at Phase 3 cache time (System Specification Section 11 item 3: "computed ONCE, cached,
and reused -- not recomputed every step"), not inside Phase 4's training loop, which reads
Phase 3's cached embeddings directly. Section 3.8's complexity analysis frames the encoder cost
as a one-time, per-slide cost ("tractable ... in the order of minutes per slide"), which is only
consistent with a one-time-precompute design, not a per-training-step re-encode. encoder_autocast()
is provided here for wherever the encoder forward pass actually executes (Phase 3, or a future
augmentation-driven re-encoding step System Specification 's Section 6 augmentation note gestures at but this
project has not yet built) -- System Specification Section 5 states the encoder precision policy, but doesn't
resolve which phase invokes it, so this is flagged rather than silently assumed.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

_ALLOWED_ENCODER_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class MixedPrecisionPolicy:
    SINKHORN_DTYPE = torch.float32  # System Specification Section 5: mandatory, not configurable

    def __init__(self, encoder_dtype: torch.dtype = torch.float16, device_type: str = "cuda"):
        if encoder_dtype not in _ALLOWED_ENCODER_DTYPES:
            raise ValueError(f"encoder_dtype must be one of {_ALLOWED_ENCODER_DTYPES}, got {encoder_dtype}")
        if device_type not in ("cuda", "cpu"):
            raise ValueError(f"device_type must be 'cuda' or 'cpu', got {device_type!r}")
        self.encoder_dtype = encoder_dtype
        self.device_type = device_type

    @contextmanager
    def encoder_autocast(self):
        """Wrap a frozen encoder's forward pass in this. fp16/bf16 per System Specification Section 5."""
        enabled = self.encoder_dtype != torch.float32
        with torch.autocast(device_type=self.device_type, dtype=self.encoder_dtype, enabled=enabled):
            yield

    @contextmanager
    def sinkhorn_autocast(self):
        """Wrap the Sinkhorn solve in this. Explicitly DISABLES autocast (enabled=False), which
        forces fp32 regardless of any outer autocast context -- this is what makes the policy a
        genuine per-module override rather than a blanket setting the Sinkhorn code has to trust
        nothing upstream has silently changed."""
        with torch.autocast(device_type=self.device_type, enabled=False):
            yield
