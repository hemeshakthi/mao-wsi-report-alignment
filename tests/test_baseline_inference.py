import numpy as np
import pytest
import torch

from src.baselines.baseline_a import build_baseline_a_model
from src.baselines.checkpointing import save_baseline_checkpoint
from src.baselines.inference import compute_baseline_attention
from src.representation.feature_cache import SlideCache, write_slide_cache

TOY_ARCHITECTURE_CONFIG = {
    "vision_encoder": {"embedding": {"output_dim": 32}},
    "text_encoder": {"output_dim": 24},
    "projection_heads": {"type": "linear", "output_dim": 16},
}


def _write_toy_case(cache_dir, patient_id="TCGA-XX-0001", file_uuid="uuid-1"):
    rng = np.random.default_rng(0)
    slide = SlideCache(
        patient_id=patient_id, slide_id=file_uuid, report_id=patient_id,
        patch_embeddings=rng.standard_normal((5, 32)).astype(np.float32),
        patch_coordinates=rng.integers(0, 1000, size=(5, 2)).astype(np.int32),
        phrase_embeddings=rng.standard_normal((3, 24)).astype(np.float32),
        phrase_texts=["a", "b", "c"],
        objective_power=20.0,
    )
    write_slide_cache(cache_dir, slide)


def _save_toy_baseline_a_checkpoint(checkpoint_dir):
    vision_head, text_head, encoder = build_baseline_a_model(TOY_ARCHITECTURE_CONFIG)
    optimizer = torch.optim.AdamW(
        list(vision_head.parameters()) + list(text_head.parameters()) + list(encoder.parameters()), lr=1e-4
    )
    return save_baseline_checkpoint(checkpoint_dir, step=1, encoder=encoder, vision_head=vision_head, text_head=text_head, optimizer=optimizer)


class TestComputeBaselineAttention:
    def test_missing_checkpoint_raises(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        with pytest.raises(FileNotFoundError, match="Run Phase 5"):
            compute_baseline_attention(
                tmp_path / "missing.pt", cache_dir, "TCGA-XX-0001", "uuid-1",
                architecture_config=TOY_ARCHITECTURE_CONFIG,
            )

    def test_missing_cache_raises(self, tmp_path):
        checkpoint_path = _save_toy_baseline_a_checkpoint(tmp_path / "ckpt")
        with pytest.raises(FileNotFoundError, match="Run the Phase 3"):
            compute_baseline_attention(
                checkpoint_path, tmp_path / "cache", "TCGA-XX-0001", "uuid-1",
                architecture_config=TOY_ARCHITECTURE_CONFIG,
            )

    def test_real_computation_produces_valid_weights(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        checkpoint_path = _save_toy_baseline_a_checkpoint(tmp_path / "ckpt")

        result = compute_baseline_attention(
            checkpoint_path, cache_dir, "TCGA-XX-0001", "uuid-1",
            architecture_config=TOY_ARCHITECTURE_CONFIG,
        )

        assert result.attention_weights.shape == (5,)
        assert result.attention_weights.requires_grad is False
        assert torch.all(result.attention_weights >= 0)
        assert torch.allclose(result.attention_weights.sum(), torch.tensor(1.0), atol=1e-5)
        assert result.slide_cache.patient_id == "TCGA-XX-0001"
