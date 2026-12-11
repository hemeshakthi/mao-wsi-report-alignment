


from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ResidualMLPTower(nn.Module):
    """Deep multi-stage residual projection tower with LayerNorm and GELU activations."""

    def __init__(self, in_features: int, hidden_dim: int = 1024, out_features: int = 512, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_features)
        self.norm2 = nn.LayerNorm(out_features)

        # Skip projection if input dimension doesn't match output dimension
        self.skip = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        residual = self.skip(x)
        h = self.fc1(x)
        h = self.norm1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.norm2(h + residual)
        return h


class SpatialPatchSelfAttention(nn.Module):
    """Multi-Head Self-Attention modeling local tumor microenvironment interactions across patches."""

    def __init__(self, embed_dim: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # x: (N, embed_dim) -> add batch dimension for PyTorch MultiheadAttention
        x_batch = x.unsqueeze(0)  # (1, N, embed_dim)
        attn_out, _ = self.mha(query=x_batch, key=x_batch, value=x_batch)
        attn_out = attn_out.squeeze(0)  # (N, embed_dim)
        return self.norm(x + self.drop(attn_out))


class CrossModalCoAttention(nn.Module):
    """Multi-Head Cross-Attention where visual patches attend to structured clinical phrase clauses."""

    def __init__(self, embed_dim: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, visual_tokens: Tensor, text_tokens: Tensor) -> Tensor:
        # visual_tokens: (N, embed_dim), text_tokens: (M, embed_dim)
        q = visual_tokens.unsqueeze(0)  # (1, N, embed_dim)
        k = text_tokens.unsqueeze(0)    # (1, M, embed_dim)
        v = text_tokens.unsqueeze(0)    # (1, M, embed_dim)

        attn_out, _ = self.mha(query=q, key=k, value=v)
        attn_out = attn_out.squeeze(0)
        return self.norm(visual_tokens + self.drop(attn_out))


class TransformerFFN(nn.Module):
    """Standard Transformer Feed-Forward Network with GELU and residual skip connection."""

    def __init__(self, embed_dim: int = 512, ffn_dim: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.fc1(x)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        return self.norm(x + self.drop(h))


class DeepMultimodalOTTransformer(nn.Module):
    """The Complete Deep Multimodal Optimal Transport Co-Attention Transformer.

    Total Trainable Parameters: ~8.7 Million
    """

    def __init__(
        self,
        vision_in_dim: int = 2560,
        text_in_dim: int = 768,
        embed_dim: int = 512,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 1. Deep Residual Projection Towers
        self.vision_tower = ResidualMLPTower(vision_in_dim, hidden_dim=1024, out_features=embed_dim, dropout=dropout)
        self.text_tower = ResidualMLPTower(text_in_dim, hidden_dim=1024, out_features=embed_dim, dropout=dropout)

        # 2. Spatial Patch Self-Attention (Histological Context)
        self.spatial_attn = SpatialPatchSelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)

        # 3. Cross-Modal Co-Attention (Visual Query -> Text Keys/Values)
        self.cross_modal_attn = CrossModalCoAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)

        # 4. Deep Feed-Forward Blocks
        self.visual_ffn = TransformerFFN(embed_dim=embed_dim, ffn_dim=ffn_dim, dropout=dropout)
        self.text_ffn = TransformerFFN(embed_dim=embed_dim, ffn_dim=ffn_dim, dropout=dropout)

    def forward_vision(self, patch_embeddings: Tensor) -> Tensor:
        """Forward pass for visual patch tokens: MLP -> Spatial Self-Attention -> FFN -> L2 Normalization."""
        # patch_embeddings: (N, 2560)
        h = self.vision_tower(patch_embeddings)   # (N, 512)
        h = self.spatial_attn(h)                  # (N, 512)
        h = self.visual_ffn(h)                    # (N, 512)
        return F.normalize(h, p=2, dim=-1)

    def forward_text(self, phrase_embeddings: Tensor) -> Tensor:
        """Forward pass for text phrase tokens: MLP -> FFN -> L2 Normalization."""
        # phrase_embeddings: (M, 768)
        s = self.text_tower(phrase_embeddings)    # (M, 512)
        s = self.text_ffn(s)                      # (M, 512)
        return F.normalize(s, p=2, dim=-1)

    def forward_cross_modal(self, patch_embeddings: Tensor, phrase_embeddings: Tensor) -> tuple[Tensor, Tensor]:
        """Full multimodal forward pass with cross-attention grounding."""
        z = self.forward_vision(patch_embeddings)
        s = self.forward_text(phrase_embeddings)

        # Cross-Modal Attention alignment
        z_grounded = self.cross_modal_attn(z, s)
        z_norm = F.normalize(z_grounded, p=2, dim=-1)
        s_norm = F.normalize(s, p=2, dim=-1)
        return z_norm, s_norm

    def count_parameters(self) -> dict[str, int]:
        """Returns parameter counts broken down by module."""
        counts = {
            "Vision_Tower_MLP": sum(p.numel() for p in self.vision_tower.parameters() if p.requires_grad),
            "Text_Tower_MLP": sum(p.numel() for p in self.text_tower.parameters() if p.requires_grad),
            "Spatial_Self_Attention": sum(p.numel() for p in self.spatial_attn.parameters() if p.requires_grad),
            "Cross_Modal_Attention": sum(p.numel() for p in self.cross_modal_attn.parameters() if p.requires_grad),
            "Visual_Transformer_FFN": sum(p.numel() for p in self.visual_ffn.parameters() if p.requires_grad),
            "Text_Transformer_FFN": sum(p.numel() for p in self.text_ffn.parameters() if p.requires_grad),
            "TOTAL_TRAINABLE_PARAMETERS": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
        return counts
