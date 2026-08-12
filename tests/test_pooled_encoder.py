import pytest
import torch

from src.baselines.pooled_encoder import AttentionPooledEncoder


class TestAttentionPooledEncoderBaselineAConfig:
    def test_encode_for_training_shapes_k1(self):
        encoder = AttentionPooledEncoder(embedding_dim=32, num_visual_queries=1, num_text_queries=1)
        z, s = encoder.encode_for_training(torch.randn(10, 32), torch.randn(4, 32))
        assert z.shape == (32,)
        assert s.shape == (32,)

    def test_no_aggregator_when_k1(self):
        encoder = AttentionPooledEncoder(embedding_dim=32, num_visual_queries=1)
        assert encoder.visual_aggregator is None

    def test_encode_visual_prompts_k1(self):
        encoder = AttentionPooledEncoder(embedding_dim=16, num_visual_queries=1)
        prompts = encoder.encode_visual_prompts(torch.randn(7, 16))
        assert prompts.shape == (1, 16)


class TestAttentionPooledEncoderBaselineBConfig:
    def test_encode_for_training_shapes_k8(self):
        encoder = AttentionPooledEncoder(embedding_dim=32, num_visual_queries=8, num_text_queries=1)
        z, s = encoder.encode_for_training(torch.randn(20, 32), torch.randn(5, 32))
        assert z.shape == (32,)  # aggregated down to one training vector
        assert s.shape == (32,)

    def test_has_aggregator_when_k_greater_than_1(self):
        encoder = AttentionPooledEncoder(embedding_dim=32, num_visual_queries=8)
        assert encoder.visual_aggregator is not None

    def test_encode_visual_prompts_returns_raw_k_prompts(self):
        encoder = AttentionPooledEncoder(embedding_dim=16, num_visual_queries=8)
        prompts = encoder.encode_visual_prompts(torch.randn(20, 16))
        assert prompts.shape == (8, 16)  # NOT aggregated -- for downstream OT scoring

    def test_num_visual_queries_attribute_matches_construction(self):
        encoder = AttentionPooledEncoder(embedding_dim=16, num_visual_queries=8)
        assert encoder.num_visual_queries == 8


class TestVisualAttentionWeights:
    def test_shape_and_normalization_k1(self):
        encoder = AttentionPooledEncoder(embedding_dim=16, num_visual_queries=1)
        weights = encoder.visual_attention_weights(torch.randn(12, 16))
        assert weights.shape == (12,)
        assert torch.all(weights >= 0)
        assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-5)

    def test_raises_for_multi_query_encoder(self):
        encoder = AttentionPooledEncoder(embedding_dim=16, num_visual_queries=8)
        with pytest.raises(ValueError, match="num_visual_queries=1"):
            encoder.visual_attention_weights(torch.randn(12, 16))


class TestGradientFlow:
    def test_gradients_flow_to_projected_inputs(self):
        encoder = AttentionPooledEncoder(embedding_dim=16, num_visual_queries=4)
        patches = torch.randn(10, 16, requires_grad=True)
        phrases = torch.randn(3, 16, requires_grad=True)
        z, s = encoder.encode_for_training(patches, phrases)
        (z.sum() + s.sum()).backward()
        assert patches.grad is not None and not torch.isnan(patches.grad).any()
        assert phrases.grad is not None and not torch.isnan(phrases.grad).any()

    def test_gradients_flow_to_encoder_parameters(self):
        encoder = AttentionPooledEncoder(embedding_dim=16, num_visual_queries=4)
        patches = torch.randn(10, 16)
        phrases = torch.randn(3, 16)
        z, s = encoder.encode_for_training(patches, phrases)
        (z.sum() + s.sum()).backward()
        for p in encoder.parameters():
            assert p.grad is not None
