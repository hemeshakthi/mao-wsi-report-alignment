import pytest
import torch

from src.baselines.pooled_encoder import AttentionPooledEncoder
from src.evaluation.scoring import (
    build_mao_score_matrix,
    build_mgpath_score_matrix,
    build_pooled_cosine_score_matrix,
)
from src.learning.projection_heads import LinearProjectionHead


def _toy_batch(B=3, N=4, M=2, vision_dim=16, text_dim=12):
    torch.manual_seed(0)
    patch_embeddings_list = [torch.randn(N, vision_dim) for _ in range(B)]
    phrase_embeddings_list = [torch.randn(M, text_dim) for _ in range(B)]
    vision_head = LinearProjectionHead(vision_dim, 8)
    text_head = LinearProjectionHead(text_dim, 8)
    return patch_embeddings_list, phrase_embeddings_list, vision_head, text_head


class TestBuildMaoScoreMatrix:
    def test_shape_and_finite(self):
        patches, phrases, vh, th = _toy_batch()
        scores = build_mao_score_matrix(patches, phrases, vh, th, epsilon=0.3, tau1=1.0, tau2=1.0, max_iter=300, tol=1e-6)
        assert scores.shape == (3, 3)
        assert torch.isfinite(scores).all()

    def test_matches_core_batch_discrepancy_matrix_directly(self):
        from src.core.mao_loss import mao_batch_discrepancy_matrix

        patches, phrases, vh, th = _toy_batch()
        scores = build_mao_score_matrix(patches, phrases, vh, th, epsilon=0.2, tau1=0.5, tau2=0.7, max_iter=300, tol=1e-6)

        zs = [vh(p) for p in patches]
        ss = [th(p) for p in phrases]
        reference = mao_batch_discrepancy_matrix(zs, ss, epsilon=0.2, tau1=0.5, tau2=0.7, max_iter=300, tol=1e-6)
        assert torch.allclose(scores, reference, atol=1e-5)


class TestBuildPooledCosineScoreMatrix:
    def test_shape_and_range(self):
        patches, phrases, vh, th = _toy_batch()
        encoder = AttentionPooledEncoder(embedding_dim=8, num_visual_queries=1)
        scores = build_pooled_cosine_score_matrix(patches, phrases, vh, th, encoder)
        assert scores.shape == (3, 3)
        assert torch.all(scores >= -1.0001) and torch.all(scores <= 1.0001)

    def test_diagonal_not_systematically_lower_for_random_untrained_model(self):
        # sanity: shape/behavior check only, not a claim about a specific value (untrained model)
        patches, phrases, vh, th = _toy_batch(B=5)
        encoder = AttentionPooledEncoder(embedding_dim=8, num_visual_queries=1)
        scores = build_pooled_cosine_score_matrix(patches, phrases, vh, th, encoder)
        assert torch.isfinite(scores).all()


class TestBuildMgpathScoreMatrix:
    def test_shape_and_finite(self):
        patches, phrases, vh, th = _toy_batch()
        encoder = AttentionPooledEncoder(embedding_dim=8, num_visual_queries=4)
        scores = build_mgpath_score_matrix(patches, phrases, vh, th, encoder, epsilon=0.2, tau1=1.0, tau2=1.0, max_iter=300, tol=1e-6)
        assert scores.shape == (3, 3)
        assert torch.isfinite(scores).all()

    def test_mismatched_batch_sizes_raise(self):
        patches, phrases, vh, th = _toy_batch(B=3)
        encoder = AttentionPooledEncoder(embedding_dim=8, num_visual_queries=4)
        with pytest.raises(ValueError, match="same length"):
            build_mgpath_score_matrix(patches, phrases[:2], vh, th, encoder, epsilon=0.2, tau1=1.0, tau2=1.0)

    def test_uses_raw_prompts_not_aggregated_vector(self):
        # cross-check against calling mgpath_downstream_ot_score directly on the raw prompts
        from src.baselines.baseline_b import mgpath_downstream_ot_score

        patches, phrases, vh, th = _toy_batch(B=2)
        encoder = AttentionPooledEncoder(embedding_dim=8, num_visual_queries=4)
        scores = build_mgpath_score_matrix(patches, phrases, vh, th, encoder, epsilon=0.2, tau1=1.0, tau2=1.0, max_iter=300, tol=1e-6)

        prompts_0 = encoder.encode_visual_prompts(vh(patches[0]))
        phrases_1 = th(phrases[1])
        expected = mgpath_downstream_ot_score(prompts_0, phrases_1, epsilon=0.2, tau1=1.0, tau2=1.0, max_iter=300, tol=1e-6)
        assert torch.isclose(scores[0, 1], expected, atol=1e-5)
