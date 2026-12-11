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
    if architecture_config is None:
        architecture_config = load_config("architecture")

    proj_cfg = architecture_config["projection_heads"]
    if proj_cfg["type"] != "linear":
        raise ValueError(
            f"System Specification Section 4 mandates linear (not MLP) projection heads; "
            f"configs/architecture.yaml says type={proj_cfg['type']!r}."
        )

    output_dim = proj_cfg["output_dim"]
    vision_dim = architecture_config["vision_encoder"]["embedding"]["output_dim"]
    text_dim = architecture_config["text_encoder"]["output_dim"]

    vision_head = LinearProjectionHead(vision_dim, output_dim)
    text_head = LinearProjectionHead(text_dim, output_dim)
    return vision_head, text_head
