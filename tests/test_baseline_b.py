import torch

from src.baselines.baseline_b import DEFAULT_NUM_PROMPTS, build_baseline_b_model, mgpath_downstream_ot_score

TOY_CONFIG = {
    "vision_encoder": {"embedding": {"output_dim": 32}},
    "text_encoder": {"output_dim": 24},
    "projection_heads": {"type": "linear", "output_dim": 16},
}


class TestBuildBaselineBModel:
    def test_default_num_prompts(self):
        vision_head, text_head, encoder = build_baseline_b_model(TOY_CONFIG)
        assert encoder.num_visual_queries == DEFAULT_NUM_PROMPTS

    def test_custom_num_prompts(self):
        vision_head, text_head, encoder = build_baseline_b_model(TOY_CONFIG, num_prompts=3)
        assert encoder.num_visual_queries == 3

    def test_dims_match_config(self):
        vision_head, text_head, encoder = build_baseline_b_model(TOY_CONFIG, num_prompts=4)
        v_out = vision_head(torch.randn(2, 32))
        t_out = text_head(torch.randn(2, 24))
        assert v_out.shape == (2, 16)
        assert t_out.shape == (2, 16)
        prompts = encoder.encode_visual_prompts(v_out)
        assert prompts.shape == (4, 16)


class TestMgpathDownstreamOtScore:
    def test_returns_finite_scalar(self):
        torch.manual_seed(0)
        prompts = torch.randn(5, 8)
        phrases = torch.randn(3, 8)
        score = mgpath_downstream_ot_score(prompts, phrases, epsilon=0.2, tau1=1.0, tau2=1.0)
        assert score.ndim == 0
        assert torch.isfinite(score)

    def test_correlated_prompts_and_phrases_score_lower_than_unrelated(self):
        # mirrors src/core's own "identical measures give low discrepancy" test pattern
        torch.manual_seed(1)
        shared = torch.randn(5, 8)
        correlated_score = mgpath_downstream_ot_score(shared, shared, epsilon=0.1, tau1=1.0, tau2=1.0)

        unrelated_phrases = torch.randn(5, 8) * 5 + 10
        unrelated_score = mgpath_downstream_ot_score(shared, unrelated_phrases, epsilon=0.1, tau1=1.0, tau2=1.0)

        assert correlated_score.item() < unrelated_score.item()

    def test_reuses_core_solver_output_directly(self):
        # sanity: matches src.core.discrepancy.entropic_unbalanced_ot exactly for the same inputs
        from src.core.discrepancy import entropic_unbalanced_ot

        torch.manual_seed(2)
        prompts = torch.randn(4, 6)
        phrases = torch.randn(3, 6)
        score = mgpath_downstream_ot_score(prompts, phrases, epsilon=0.3, tau1=0.5, tau2=0.7)
        reference = entropic_unbalanced_ot(prompts, phrases, epsilon=0.3, tau1=0.5, tau2=0.7)
        assert torch.isclose(score, reference.D)
