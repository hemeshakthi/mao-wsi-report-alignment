import pytest
import torch

from src.learning.projection_heads import LinearProjectionHead, build_projection_heads

TOY_CONFIG = {
    "vision_encoder": {"embedding": {"output_dim": 2560}},
    "text_encoder": {"output_dim": 768},
    "projection_heads": {"type": "linear", "output_dim": 512},
}


class TestLinearProjectionHead:
    def test_forward_shape(self):
        head = LinearProjectionHead(input_dim=100, output_dim=32)
        out = head(torch.randn(5, 100))
        assert out.shape == (5, 32)

    def test_is_linear_not_mlp(self):
        head = LinearProjectionHead(input_dim=10, output_dim=4)
        linear_layers = [m for m in head.modules() if isinstance(m, torch.nn.Linear)]
        non_linear_layers = [
            m for m in head.modules() if not isinstance(m, (torch.nn.Linear, LinearProjectionHead))
        ]
        assert len(linear_layers) == 1
        assert non_linear_layers == []

    def test_is_differentiable(self):
        head = LinearProjectionHead(input_dim=10, output_dim=4)
        x = torch.randn(3, 10, requires_grad=True)
        out = head(x)
        out.sum().backward()
        assert x.grad is not None


class TestBuildProjectionHeads:
    def test_dimensions_match_config(self):
        vision_head, text_head = build_projection_heads(TOY_CONFIG)
        v_out = vision_head(torch.randn(2, 2560))
        t_out = text_head(torch.randn(2, 768))
        assert v_out.shape == (2, 512)
        assert t_out.shape == (2, 512)

    def test_non_linear_type_raises(self):
        bad_config = {**TOY_CONFIG, "projection_heads": {"type": "mlp", "output_dim": 512}}
        with pytest.raises(ValueError, match="linear"):
            build_projection_heads(bad_config)

    def test_uses_real_config_by_default(self):
        vision_head, text_head = build_projection_heads()
        v_out = vision_head(torch.randn(1, 2560))
        t_out = text_head(torch.randn(1, 768))
        assert v_out.shape == (1, 512)
        assert t_out.shape == (1, 512)
