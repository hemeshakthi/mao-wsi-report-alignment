import json

import numpy as np
import pytest
import torch

from backend.services.inference_service import (
    list_available_pairs,
    list_phrases_for_pair,
    run_baseline_attention_inference,
    run_coupling_inference,
)
from src.baselines.baseline_a import build_baseline_a_model
from src.baselines.checkpointing import save_baseline_checkpoint
from src.learning.checkpointing import save_checkpoint
from src.learning.projection_heads import build_projection_heads
from src.representation.feature_cache import SlideCache, write_slide_cache

TOY_ARCHITECTURE_CONFIG = {
    "vision_encoder": {"embedding": {"output_dim": 2560}},
    "text_encoder": {"output_dim": 768},
    "projection_heads": {"type": "linear", "output_dim": 512},
}


def _write_real_run(logs_dir, run_name, n_steps=3):
    run_dir = logs_dir / run_name
    run_dir.mkdir(parents=True)
    (run_dir / "config_snapshot.json").write_text(
        json.dumps({"hyperparameters": {"epsilon_floor": 0.3, "tau1": 1.0, "tau2": 1.0}})
    )
    vision_head, text_head = build_projection_heads(TOY_ARCHITECTURE_CONFIG)
    optimizer = torch.optim.AdamW(list(vision_head.parameters()) + list(text_head.parameters()), lr=1e-4)
    save_checkpoint(run_dir, step=n_steps, vision_head=vision_head, text_head=text_head, optimizer=optimizer)
    return run_dir


def _write_real_cache(cache_dir, patient_id="TCGA-XX-0001", file_uuid="uuid-1"):
    rng = np.random.default_rng(0)
    slide = SlideCache(
        patient_id=patient_id, slide_id=file_uuid, report_id=patient_id,
        patch_embeddings=rng.standard_normal((4, 2560)).astype(np.float32),
        patch_coordinates=rng.integers(0, 1000, size=(4, 2)).astype(np.int32),
        phrase_embeddings=rng.standard_normal((2, 768)).astype(np.float32),
        phrase_texts=["first sentence.", "second sentence."],
        objective_power=20.0,
    )
    write_slide_cache(cache_dir, slide)


class TestRunCouplingInference:
    def test_no_runs_at_all_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="no run directories"):
            run_coupling_inference(tmp_path / "logs", tmp_path / "cache", "TCGA-XX-0001", "uuid-1", 0)

    def test_explicit_missing_run_id_raises(self, tmp_path):
        logs_dir = tmp_path / "logs"
        logs_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="Check the run_id"):
            run_coupling_inference(logs_dir, tmp_path / "cache", "p", "u", 0, run_id="does_not_exist")

    def test_defaults_to_latest_run_when_no_run_id_given(self, tmp_path):
        logs_dir = tmp_path / "logs"
        cache_dir = tmp_path / "cache"
        _write_real_run(logs_dir, "mao_run_20260101T000000")
        newest = _write_real_run(logs_dir, "mao_run_20260601T000000")
        _write_real_cache(cache_dir)

        result = run_coupling_inference(logs_dir, cache_dir, "TCGA-XX-0001", "uuid-1", 0)
        assert result["run_id"] == newest.name

    def test_result_contains_real_computed_fields(self, tmp_path):
        logs_dir = tmp_path / "logs"
        cache_dir = tmp_path / "cache"
        _write_real_run(logs_dir, "mao_run_20260101T000000")
        _write_real_cache(cache_dir)

        result = run_coupling_inference(logs_dir, cache_dir, "TCGA-XX-0001", "uuid-1", phrase_index=1)

        assert result["phrase_text"] == "second sentence."
        assert result["epsilon"] == 0.3
        assert result["tau1"] == 1.0
        assert result["tau2"] == 1.0
        assert len(result["transport_mass"]) == 4
        assert len(result["patch_coordinates"]) == 4
        assert result["checkpoint"] == "step_3.pt"

    def test_invalid_phrase_index_raises_value_error(self, tmp_path):
        logs_dir = tmp_path / "logs"
        cache_dir = tmp_path / "cache"
        _write_real_run(logs_dir, "mao_run_20260101T000000")
        _write_real_cache(cache_dir)

        with pytest.raises(ValueError, match="out of range"):
            run_coupling_inference(logs_dir, cache_dir, "TCGA-XX-0001", "uuid-1", phrase_index=50)


def _write_real_baseline_a_run(logs_dir, run_name, n_steps=3):
    run_dir = logs_dir / run_name
    run_dir.mkdir(parents=True)
    vision_head, text_head, encoder = build_baseline_a_model(TOY_ARCHITECTURE_CONFIG)
    optimizer = torch.optim.AdamW(
        list(vision_head.parameters()) + list(text_head.parameters()) + list(encoder.parameters()), lr=1e-4
    )
    save_baseline_checkpoint(run_dir, step=n_steps, encoder=encoder, vision_head=vision_head, text_head=text_head, optimizer=optimizer)
    return run_dir


class TestListAvailablePairs:
    def test_empty_cache_returns_empty_list(self, tmp_path):
        result = list_available_pairs(tmp_path / "cache")
        assert result == {"pairs": []}

    def test_real_cached_pair_is_listed(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_real_cache(cache_dir)
        result = list_available_pairs(cache_dir)
        assert len(result["pairs"]) == 1
        assert result["pairs"][0]["patient_id"] == "TCGA-XX-0001"
        assert result["pairs"][0]["slide_id"] == "uuid-1"


class TestListPhrasesForPair:
    def test_missing_cache_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Run the Phase 3"):
            list_phrases_for_pair(tmp_path / "cache", "TCGA-XX-0001", "uuid-1")

    def test_real_cached_phrases_are_returned(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_real_cache(cache_dir)
        result = list_phrases_for_pair(cache_dir, "TCGA-XX-0001", "uuid-1")
        assert result["phrase_texts"] == ["first sentence.", "second sentence."]


class TestRunBaselineAttentionInference:
    def test_no_runs_at_all_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="no run directories"):
            run_baseline_attention_inference(tmp_path / "logs", tmp_path / "cache", "TCGA-XX-0001", "uuid-1")

    def test_explicit_missing_run_id_raises(self, tmp_path):
        logs_dir = tmp_path / "logs"
        logs_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="Check the run_id"):
            run_baseline_attention_inference(logs_dir, tmp_path / "cache", "p", "u", run_id="does_not_exist")

    def test_defaults_to_latest_baseline_a_run_when_no_run_id_given(self, tmp_path):
        logs_dir = tmp_path / "logs"
        cache_dir = tmp_path / "cache"
        _write_real_baseline_a_run(logs_dir, "baseline_a_run_20260101T000000")
        newest = _write_real_baseline_a_run(logs_dir, "baseline_a_run_20260601T000000")
        _write_real_cache(cache_dir)

        result = run_baseline_attention_inference(logs_dir, cache_dir, "TCGA-XX-0001", "uuid-1")
        assert result["run_id"] == newest.name

    def test_result_contains_real_computed_fields(self, tmp_path):
        logs_dir = tmp_path / "logs"
        cache_dir = tmp_path / "cache"
        _write_real_baseline_a_run(logs_dir, "baseline_a_run_20260101T000000")
        _write_real_cache(cache_dir)

        result = run_baseline_attention_inference(logs_dir, cache_dir, "TCGA-XX-0001", "uuid-1")

        assert result["checkpoint"] == "step_3.pt"
        assert len(result["attention_weights"]) == 4  # matches _write_real_cache's 4 patches
        assert len(result["patch_coordinates"]) == 4
        assert abs(sum(result["attention_weights"]) - 1.0) < 1e-4

    def test_mao_run_prefix_does_not_satisfy_baseline_a_lookup(self, tmp_path):
        # a MAO run directory must never be silently picked up as a Baseline A run
        logs_dir = tmp_path / "logs"
        cache_dir = tmp_path / "cache"
        _write_real_run(logs_dir, "mao_run_20260101T000000")
        _write_real_cache(cache_dir)
        with pytest.raises(FileNotFoundError, match="no run directories"):
            run_baseline_attention_inference(logs_dir, cache_dir, "TCGA-XX-0001", "uuid-1")
