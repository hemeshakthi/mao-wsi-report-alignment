import pytest
import torch

from src.baselines.attention_pooling import AttentionPooling


class TestAttentionPooling:
    def test_single_query_output_shape(self):
        pool = AttentionPooling(input_dim=16, num_queries=1)
        out = pool(torch.randn(10, 16))
        assert out.shape == (1, 16)

    def test_multi_query_output_shape(self):
        pool = AttentionPooling(input_dim=16, num_queries=5)
        out = pool(torch.randn(10, 16))
        assert out.shape == (5, 16)

    def test_output_is_convex_combination_of_inputs(self):
        # each pooled query vector must lie within the convex hull of the instances (weighted
        # average with non-negative weights summing to 1) -- direct property of softmax attention
        pool = AttentionPooling(input_dim=4, num_queries=3)
        x = torch.randn(6, 4)
        out = pool(x)
        for q in range(3):
            # find non-negative combination weights via least squares against x's rows is overkill;
            # instead check boundedness: each output coordinate lies within [min, max] of that
            # coordinate across instances -- a necessary condition for a convex combination.
            assert torch.all(out[q] <= x.max(dim=0).values + 1e-4)
            assert torch.all(out[q] >= x.min(dim=0).values - 1e-4)

    def test_zero_num_queries_raises(self):
        with pytest.raises(ValueError, match="num_queries"):
            AttentionPooling(input_dim=16, num_queries=0)

    def test_non_2d_input_raises(self):
        pool = AttentionPooling(input_dim=16, num_queries=1)
        with pytest.raises(ValueError, match="shape"):
            pool(torch.randn(2, 10, 16))

    def test_is_differentiable(self):
        pool = AttentionPooling(input_dim=8, num_queries=2)
        x = torch.randn(5, 8, requires_grad=True)
        out = pool(x)
        out.sum().backward()
        assert x.grad is not None and not torch.isnan(x.grad).any()

    def test_different_queries_can_attend_differently(self):
        # with distinguishable instances, different query heads should generally produce
        # different pooled vectors (not collapse to an identical result every time)
        torch.manual_seed(0)
        pool = AttentionPooling(input_dim=8, num_queries=4)
        x = torch.randn(20, 8) * 3  # spread out instances so attention has something to discriminate
        out = pool(x)
        pairwise_distinct = [
            not torch.allclose(out[i], out[j], atol=1e-3)
            for i in range(4) for j in range(i + 1, 4)
        ]
        assert any(pairwise_distinct)

    def test_single_instance_pools_to_itself(self):
        pool = AttentionPooling(input_dim=4, num_queries=2)
        x = torch.randn(1, 4)
        out = pool(x)
        assert torch.allclose(out[0], x[0], atol=1e-5)
        assert torch.allclose(out[1], x[0], atol=1e-5)


class TestAttentionWeights:
    def test_shape(self):
        pool = AttentionPooling(input_dim=8, num_queries=3)
        weights = pool.attention_weights(torch.randn(10, 8))
        assert weights.shape == (3, 10)

    def test_rows_are_valid_probability_distributions(self):
        pool = AttentionPooling(input_dim=8, num_queries=3)
        weights = pool.attention_weights(torch.randn(10, 8))
        assert torch.all(weights >= 0)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(3), atol=1e-5)

    def test_matches_forward_pass_pooling(self):
        # attention_weights must be the exact same weights forward() uses internally, not a
        # separately-computed approximation
        pool = AttentionPooling(input_dim=6, num_queries=2)
        x = torch.randn(9, 6)
        weights = pool.attention_weights(x)
        assert torch.allclose(weights @ x, pool(x), atol=1e-6)

    def test_non_2d_input_raises(self):
        pool = AttentionPooling(input_dim=8, num_queries=1)
        with pytest.raises(ValueError, match="shape"):
            pool.attention_weights(torch.randn(2, 5, 8))
