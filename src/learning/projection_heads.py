"""Linear (not MLP) projection heads (CLAUDE.md Section 4): the ONLY trainable parameters in the
entire v1 system, since both encoders are frozen. d=512, matching CONCH's validated choice."""

from __future__ import annotations

from typing import Optional, Tuple

import torch.nn as nn
from torch import Tensor

from src.utils.config import load_config


class LinearProjectionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)


def build_projection_heads(
    architecture_config: Optional[dict] = None,
) -> Tuple[LinearProjectionHead, LinearProjectionHead]:
    """Returns (vision_projection_head, text_projection_head), dimensions read from
    configs/architecture.yaml rather than hardcoded. Fails loudly if the config ever specifies
    anything other than linear heads -- CLAUDE.md Section 4 is explicit that MLP heads are not
    used in v1, so a config edit toward "mlp" should break loudly here, not silently build the
    wrong architecture."""
    if architecture_config is None:
        architecture_config = load_config("architecture")

    proj_cfg = architecture_config["projection_heads"]
    if proj_cfg["type"] != "linear":
        raise ValueError(
            f"CLAUDE.md Section 4 mandates linear (not MLP) projection heads; "
            f"configs/architecture.yaml says type={proj_cfg['type']!r}. This is a frozen "
            "architectural decision -- report the conflict rather than building an MLP."
        )

    output_dim = proj_cfg["output_dim"]
    vision_dim = architecture_config["vision_encoder"]["embedding"]["output_dim"]
    text_dim = architecture_config["text_encoder"]["output_dim"]

    vision_head = LinearProjectionHead(vision_dim, output_dim)
    text_head = LinearProjectionHead(text_dim, output_dim)
    return vision_head, text_head
