import pytest
import torch

from src.baselines.checkpointing import load_baseline_checkpoint, save_baseline_checkpoint
from src.baselines.pooled_encoder import AttentionPooledEncoder
from src.learning.projection_heads import LinearProjectionHead


def _build_trio(num_visual_queries=1):
    vision_head = LinearProjectionHead(10, 8)
    text_head = LinearProjectionHead(6, 8)
    encoder = AttentionPooledEncoder(embedding_dim=8, num_visual_queries=num_visual_queries)
    return vision_head, text_head, encoder


class TestSaveLoadBaselineCheckpoint:
    def test_round_trip_restores_all_three_components(self, tmp_path):
        vision_head, text_head, encoder = _build_trio(num_visual_queries=4)
        optimizer = torch.optim.AdamW(
            list(vision_head.parameters()) + list(text_head.parameters()) + list(encoder.parameters()),
            lr=1e-4,
        )
        path = save_baseline_checkpoint(tmp_path, step=7, encoder=encoder, vision_head=vision_head, text_head=text_head, optimizer=optimizer)
        assert path.name == "step_7.pt"

        new_vision_head, new_text_head, new_encoder = _build_trio(num_visual_queries=4)
        new_optimizer = torch.optim.AdamW(
            list(new_vision_head.parameters()) + list(new_text_head.parameters()) + list(new_encoder.parameters()),
            lr=1e-4,
        )
        meta = load_baseline_checkpoint(path, new_encoder, new_vision_head, new_text_head, optimizer=new_optimizer)

        assert meta["step"] == 7
        for p1, p2 in zip(encoder.parameters(), new_encoder.parameters()):
            assert torch.allclose(p1, p2)
        for p1, p2 in zip(vision_head.parameters(), new_vision_head.parameters()):
            assert torch.allclose(p1, p2)

    def test_missing_checkpoint_raises(self, tmp_path):
        vision_head, text_head, encoder = _build_trio()
        with pytest.raises(FileNotFoundError, match="Run Phase 5"):
            load_baseline_checkpoint(tmp_path / "missing.pt", encoder, vision_head, text_head)
