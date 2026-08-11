import pytest
import torch
import torch.nn as nn

from src.representation.vision_encoder import NUM_REGISTER_TOKENS, Virchow2Encoder


class FakeVirchowBackbone(nn.Module):
    """Returns a synthetic (batch, seq_len, token_dim) sequence with CLS, register, and patch
    tokens set to DISTINGUISHABLE constant values, so a wrong slicing offset (e.g. treating a
    register token as a patch token) is caught by the mean not matching the expected constant."""

    def __init__(self, token_dim=8, num_patches=6, num_register_tokens=NUM_REGISTER_TOKENS):
        super().__init__()
        self.token_dim = token_dim
        self.num_patches = num_patches
        self.num_register_tokens = num_register_tokens

    def forward(self, pixel_values):
        batch = pixel_values.shape[0]
        seq_len = 1 + self.num_register_tokens + self.num_patches
        tokens = torch.zeros(batch, seq_len, self.token_dim)
        tokens[:, 0, :] = 1.0  # CLS token marker
        tokens[:, 1 : 1 + self.num_register_tokens, :] = 1000.0  # register tokens: wildly different
        # patch tokens: each patch token i has value i+1, so mean-pool has a known closed form
        for i in range(self.num_patches):
            tokens[:, 1 + self.num_register_tokens + i, :] = float(i + 1)
        return tokens


class TestVirchow2EncoderForward:
    def test_output_shape_is_concat_of_cls_and_pooled_patches(self):
        backbone = FakeVirchowBackbone(token_dim=8, num_patches=6)
        encoder = Virchow2Encoder(backbone=backbone, token_dim=8)
        pixel_values = torch.zeros(2, 3, 4, 4)  # content irrelevant, fake backbone ignores it
        out = encoder(pixel_values)
        assert out.shape == (2, 16)  # 2 * token_dim
        assert encoder.output_dim == 16

    def test_cls_half_matches_cls_token(self):
        backbone = FakeVirchowBackbone(token_dim=8, num_patches=6)
        encoder = Virchow2Encoder(backbone=backbone, token_dim=8)
        out = encoder(torch.zeros(1, 3, 4, 4))
        assert torch.allclose(out[0, :8], torch.full((8,), 1.0))

    def test_pooled_half_excludes_register_tokens(self):
        # patch tokens are 1..6, so mean pool = 3.5 -- if register tokens (constant 1000) leaked
        # into the mean, this would be wildly different and the test would fail loudly.
        backbone = FakeVirchowBackbone(token_dim=8, num_patches=6)
        encoder = Virchow2Encoder(backbone=backbone, token_dim=8)
        out = encoder(torch.zeros(1, 3, 4, 4))
        expected_mean = sum(range(1, 7)) / 6  # 3.5
        assert torch.allclose(out[0, 8:], torch.full((8,), expected_mean), atol=1e-5)

    def test_wrong_num_register_tokens_gives_wrong_pooled_value(self):
        # sanity check on the test design itself: if we (incorrectly) tell the encoder there are
        # 0 register tokens when the backbone actually emits NUM_REGISTER_TOKENS of them, the
        # pooled half should NOT match the true patch-token mean -- confirms the test would catch
        # a real off-by-N slicing bug, not just pass trivially regardless of the offset.
        backbone = FakeVirchowBackbone(token_dim=8, num_patches=6, num_register_tokens=4)
        encoder = Virchow2Encoder(backbone=backbone, token_dim=8, num_register_tokens=0)
        out = encoder(torch.zeros(1, 3, 4, 4))
        true_patch_mean = sum(range(1, 7)) / 6
        assert not torch.allclose(out[0, 8:], torch.full((8,), true_patch_mean), atol=1e-3)

    def test_wrong_token_dim_raises(self):
        backbone = FakeVirchowBackbone(token_dim=8, num_patches=6)
        encoder = Virchow2Encoder(backbone=backbone, token_dim=99)  # mismatched on purpose
        with pytest.raises(ValueError, match="token dim"):
            encoder(torch.zeros(1, 3, 4, 4))

    def test_too_few_tokens_for_cls_plus_registers_raises(self):
        backbone = FakeVirchowBackbone(token_dim=8, num_patches=0, num_register_tokens=4)
        encoder = Virchow2Encoder(backbone=backbone, token_dim=8, num_register_tokens=4)
        with pytest.raises(ValueError, match="too short"):
            encoder(torch.zeros(1, 3, 4, 4))

    def test_non_3d_backbone_output_raises(self):
        class BadBackbone(nn.Module):
            def forward(self, x):
                return torch.zeros(x.shape[0], 8)  # missing the sequence dimension

        encoder = Virchow2Encoder(backbone=BadBackbone(), token_dim=8)
        with pytest.raises(ValueError, match="seq_len"):
            encoder(torch.zeros(1, 3, 4, 4))

    def test_forward_does_not_require_grad(self):
        backbone = FakeVirchowBackbone(token_dim=8, num_patches=6)
        encoder = Virchow2Encoder(backbone=backbone, token_dim=8)
        out = encoder(torch.zeros(1, 3, 4, 4))
        assert out.requires_grad is False


class TestVirchow2EncoderFromPretrained:
    def test_get_transform_without_pretrained_cfg_raises(self):
        backbone = FakeVirchowBackbone(token_dim=8, num_patches=6)
        encoder = Virchow2Encoder(backbone=backbone, token_dim=8)
        with pytest.raises(RuntimeError, match="from_pretrained"):
            encoder.get_transform()

    def test_from_pretrained_without_timm_raises_clear_import_error(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "timm":
                raise ImportError("no module named timm")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ImportError, match="timm"):
            Virchow2Encoder.from_pretrained()
