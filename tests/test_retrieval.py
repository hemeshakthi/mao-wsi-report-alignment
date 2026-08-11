import pytest
import torch

from src.evaluation.retrieval import evaluate_retrieval, per_query_hits, rank_positions, recall_at_k


class TestRankPositions:
    def test_perfect_scores_give_rank_zero(self):
        # true match (diagonal) is the best score for every query
        scores = torch.eye(4) * 10
        ranks = rank_positions(scores, larger_is_better=True)
        assert torch.equal(ranks, torch.zeros(4, dtype=ranks.dtype))

    def test_worst_possible_scores_give_last_rank(self):
        # true match is the WORST score for every query -> rank = N-1
        N = 4
        scores = torch.ones(N, N) * 10
        scores.fill_diagonal_(0)  # diagonal (true match) scores lowest; larger_is_better -> last rank
        ranks = rank_positions(scores, larger_is_better=True)
        assert torch.equal(ranks, torch.full((N,), N - 1, dtype=ranks.dtype))

    def test_lower_is_better_flips_interpretation(self):
        scores = torch.eye(4) * 10  # diagonal is the LARGEST value
        ranks = rank_positions(scores, larger_is_better=False)  # so with lower-is-better, diagonal is worst
        assert torch.equal(ranks, torch.full((4,), 3, dtype=ranks.dtype))

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            rank_positions(torch.randn(3, 4), larger_is_better=True)


class TestRecallAtK:
    def test_perfect_retrieval_gives_recall_one_everywhere(self):
        scores = torch.eye(5) * 10
        recalls = recall_at_k(scores, k_values=(1, 3, 5), larger_is_better=True)
        assert recalls == {1: 1.0, 3: 1.0, 5: 1.0}

    def test_worst_retrieval_gives_recall_zero_below_n(self):
        N = 5
        scores = torch.ones(N, N)
        scores.fill_diagonal_(0)
        recalls = recall_at_k(scores, k_values=(1, 3), larger_is_better=True)
        assert recalls[1] == 0.0
        assert recalls[3] == 0.0

    def test_k_exceeding_gallery_size_raises(self):
        with pytest.raises(ValueError, match="k values"):
            recall_at_k(torch.eye(3), k_values=(1, 10), larger_is_better=True)

    def test_partial_recall_known_case(self):
        # 4 queries: query 0's true match ranks 1st, query 1's ranks 2nd, query 2's ranks 3rd,
        # query 3's ranks 4th (worst) -- constructed by explicit score assignment.
        scores = torch.tensor(
            [
                [10.0, 1.0, 1.0, 1.0],   # true match (col 0) is highest -> rank 0
                [1.0, 9.0, 10.0, 1.0],   # true match (col 1) is 2nd highest -> rank 1
                [10.0, 9.0, 5.0, 1.0],   # true match (col 2) has 2 higher values -> rank 2
                [10.0, 9.0, 8.0, 1.0],   # true match (col 3) is 4th (worst) -> rank 3
            ]
        )
        recalls = recall_at_k(scores, k_values=(1, 2, 3, 4), larger_is_better=True)
        assert recalls[1] == pytest.approx(1 / 4)
        assert recalls[2] == pytest.approx(2 / 4)
        assert recalls[3] == pytest.approx(3 / 4)
        assert recalls[4] == pytest.approx(4 / 4)


class TestPerQueryHits:
    def test_matches_recall_at_k_aggregate(self):
        torch.manual_seed(0)
        scores = torch.randn(6, 6)
        hits = per_query_hits(scores, k=2, larger_is_better=True)
        recalls = recall_at_k(scores, k_values=(2,), larger_is_better=True)
        assert hits.mean() == pytest.approx(recalls[2])

    def test_returns_boolean_array_of_correct_length(self):
        scores = torch.eye(5) * 10
        hits = per_query_hits(scores, k=1, larger_is_better=True)
        assert hits.shape == (5,)
        assert hits.dtype == bool
        assert hits.all()


class TestEvaluateRetrieval:
    def test_returns_both_directions(self):
        scores = torch.eye(4) * 10
        result = evaluate_retrieval(scores, k_values=(1, 4))
        assert "image_to_text" in result and "text_to_image" in result
        assert result["image_to_text"] == {1: 1.0, 4: 1.0}
        assert result["text_to_image"] == {1: 1.0, 4: 1.0}
        assert result["n"] == 4

    def test_asymmetric_scores_give_different_directions(self):
        # a non-symmetric matrix should generally give different i2t vs t2i recall
        scores = torch.tensor(
            [
                [10.0, 1.0, 1.0],
                [1.0, 1.0, 10.0],  # true match (col 1) ranks last in this row
                [1.0, 1.0, 10.0],  # true match (col 2) ranks first (tied best) in this row
            ]
        )
        result = evaluate_retrieval(scores, k_values=(1,))
        assert result["image_to_text"][1] != result["text_to_image"][1]
