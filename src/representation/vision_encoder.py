"""Virchow2 wrapper (System Specification Section 4, Section 10).  -- no fine-tuning anywhere.

Output embedding = concat(CLS token, mean-pooled PATCH tokens) = 2560-dim, per System Specification Section 4's exact specification and Virchow2's own documented usage example. Do NOT use only the
raw 1280-dim hidden state -- that is a different, non-standard convention for this model.

Virchow2's backbone (unlike the original Virchow) is a DINOv2-with-registers ViT: its token
sequence is [CLS, register_0..register_3, patch_0, patch_1, ...] -- 4 register tokens sit between
the CLS token and the actual patch tokens, and must be excluded from the mean-pool (they are not
patch content). NUM_REGISTER_TOKENS below is set to 4 to match Virchow2's documented architecture
and published usage example. This is a from-memory transcription of that convention, not
independently re-verified against a live copy of the gated model in this session (no gated access
here) -- CALIBRATION NOTE: confirm this against the actual paige-ai/Virchow2 model card / a real
forward pass at first Kaggle run with real access, before trusting cached embeddings produced by
this module at scale. The forward() method below fails loudly (rather than silently mis-slicing)
if the backbone's output sequence length is inconsistent with 1 CLS + NUM_REGISTER_TOKENS + at
least one patch token, which would catch a wrong constant here as an explicit error, not silent
corruption.

Model loading (from_pretrained) is separated from the pooling logic (forward) specifically so the
pooling logic -- the part System Specification 's convention actually constrains -- is fully unit-testable
with a small fake backbone, without needing timm, gated HuggingFace access, or a GPU.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from src.utils.config import load_config

NUM_REGISTER_TOKENS = 4  # see module docstring: Virchow2's DINOv2-with-registers convention


class Virchow2Encoder(nn.Module):
    def __init__(self, backbone: nn.Module, token_dim: int = 1280, num_register_tokens: int = NUM_REGISTER_TOKENS):
        super().__init__()
        self.backbone = backbone
        self.token_dim = token_dim
        self.num_register_tokens = num_register_tokens
        self._pretrained_cfg: Optional[dict] = None

    @property
    def output_dim(self) -> int:
        return 2 * self.token_dim

    @torch.no_grad()
    def forward(self, pixel_values: Tensor) -> Tensor:
        """pixel_values: (batch, 3, H, W) -> (batch, 2*token_dim), CLS concat mean-pooled patches."""
        output = self.backbone(pixel_values)
        if output.ndim != 3:
            raise ValueError(
                f"expected backbone output shape (batch, seq_len, token_dim), got {tuple(output.shape)}"
            )
        _, seq_len, token_dim = output.shape
        if token_dim != self.token_dim:
            raise ValueError(f"expected token dim {self.token_dim}, got {token_dim}")

        num_patch_tokens = seq_len - 1 - self.num_register_tokens
        if num_patch_tokens <= 0:
            raise ValueError(
                f"backbone output sequence length ({seq_len}) is too short for 1 CLS token + "
                f"{self.num_register_tokens} register tokens plus at least one patch token"
            )

        cls_token = output[:, 0]
        patch_tokens = output[:, 1 + self.num_register_tokens :]
        pooled_patches = patch_tokens.mean(dim=1)
        return torch.cat([cls_token, pooled_patches], dim=-1)

    @classmethod
    def from_pretrained(cls, architecture_config: Optional[dict] = None) -> "Virchow2Encoder":
        """Load the real, gated Virchow2 backbone via timm. Requires `pip install timm` and prior
        HuggingFace authentication with approved access (System Specification Section 10) -- neither is
        available in this local dev session, so this path is untested here; it fails loudly with
        a clear message rather than silently substituting anything if either is missing."""
        if architecture_config is None:
            architecture_config = load_config("architecture")
        vision_cfg = architecture_config["vision_encoder"]
        huggingface_id = vision_cfg["huggingface_id"]

        try:
            import timm
            from timm.layers import SwiGLUPacked
        except ImportError as exc:
            raise ImportError(
                "timm is required to load the real Virchow2 backbone (`pip install timm`). Not "
                "required for unit tests, which inject a fake backbone directly into "
                "Virchow2Encoder.__init__."
            ) from exc

        try:
            backbone = timm.create_model(
                f"hf-hub:{huggingface_id}",
                pretrained=True,
                mlp_layer=SwiGLUPacked,
                act_layer=torch.nn.SiLU,
            )
        except Exception as exc:
            raise RuntimeError(
                f"failed to load {huggingface_id} via timm. This model is GATED (System Specification "
                "Section 10): request access at https://huggingface.co/paige-ai/Virchow2 with an "
                "institutional email, then authenticate (`huggingface_hub.login()` or the "
                f"HF_TOKEN env var) before retrying. Original error: {exc}"
            ) from exc

        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

        encoder = cls(backbone=backbone, token_dim=vision_cfg["embedding"]["cls_token_dim"])
        encoder._pretrained_cfg = getattr(backbone, "pretrained_cfg", None)
        return encoder

    def get_transform(self):
        """The image preprocessing transform matching this backbone's pretrained config (only
        available on an encoder loaded via from_pretrained())."""
        if self._pretrained_cfg is None:
            raise RuntimeError(
                "get_transform() requires an encoder loaded via Virchow2Encoder.from_pretrained(); "
                "this instance was constructed directly (e.g. with a test fake backbone) and has "
                "no associated pretrained_cfg."
            )
        import timm

        return timm.data.create_transform(**timm.data.resolve_data_config(self._pretrained_cfg))
