import json

import numpy as np
import pytest
import torch

from src.learning.checkpointing import save_checkpoint
from src.learning.inference import (
    compute_coupling,
    find_latest_checkpoint,
    find_latest_run_dir,
    load_run_hyperparameters,
)
from src.learning.projection_heads import build_projection_heads
from src.representation.feature_cache import SlideCache, write_slide_cache

TOY_ARCHITECTURE_CONFIG = {
    "vision_encoder": {"embedding": {"output_dim": 32}},
    "text_encoder": {"output_dim": 24},
    "projection_heads": {"type": "linear", "output_dim": 16},
}


class TestLoadRunHyperparameters:
    def test_missing_config_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Run Phase 4"):
            load_run_hyperparameters(tmp_path / "no_such_run")

    def test_loads_real_hyperparameters(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "config_snapshot.json").write_text(json.dumps({"hyperparameters": {"epsilon_floor": 0.3, "tau1": 1.0, "tau2": 1.0}}))
        hp = load_run_hyperparameters(run_dir)
        assert hp == {"epsilon_floor": 0.3, "tau1": 1.0, "tau2": 1.0}

    def test_missing_hyperparameters_key_raises(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "config_snapshot.json").write_text(json.dumps({"something_else": True}))
        with pytest.raises(ValueError, match="hyperparameters"):
            load_run_hyperparameters(run_dir)


class TestFindLatestCheckpoint:
    def test_missing_checkpoints_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Run Phase 4/5"):
            find_latest_checkpoint(tmp_path / "run")

    def test_picks_highest_step(self, tmp_path):
        checkpoints_dir = tmp_path / "run" / "checkpoints"
        checkpoints_dir.mkdir(parents=True)
        for step in (10, 500, 100):
            (checkpoints_dir / f"step_{step}.pt").write_bytes(b"fake")
        result = find_latest_checkpoint(tmp_path / "run")
        assert result.name == "step_500.pt"


class TestFindLatestRunDir:
    def test_no_matches_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="no run directories"):
            find_latest_run_dir(tmp_path, "mao_run")

    def test_picks_lexicographically_last_timestamp(self, tmp_path):
        for name in ("mao_run_20260101T000000", "mao_run_20260301T000000", "mao_run_20260215T000000"):
            (tmp_path / name).mkdir()
        result = find_latest_run_dir(tmp_path, "mao_run")
        assert result.name == "mao_run_20260301T000000"

    def test_ignores_non_matching_prefixes(self, tmp_path):
        (tmp_path / "baseline_a_run_20260101T000000").mkdir()
        (tmp_path / "mao_run_20260101T000000").mkdir()
        result = find_latest_run_dir(tmp_path, "mao_run")
        assert result.name == "mao_run_20260101T000000"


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


def _save_toy_checkpoint(checkpoint_dir):
    vision_head, text_head = build_projection_heads(TOY_ARCHITECTURE_CONFIG)
    optimizer = torch.optim.AdamW(list(vision_head.parameters()) + list(text_head.parameters()), lr=1e-4)
    return save_checkpoint(checkpoint_dir, step=1, vision_head=vision_head, text_head=text_head, optimizer=optimizer)


class TestComputeCoupling:
    def test_missing_checkpoint_raises(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        with pytest.raises(FileNotFoundError, match="Run Phase 4/5"):
            compute_coupling(
                tmp_path / "missing.pt", cache_dir, "TCGA-XX-0001", "uuid-1",
                epsilon=0.3, tau1=1.0, tau2=1.0, architecture_config=TOY_ARCHITECTURE_CONFIG,
            )

    def test_missing_cache_raises(self, tmp_path):
        checkpoint_path = _save_toy_checkpoint(tmp_path / "ckpt")
        with pytest.raises(FileNotFoundError, match="Run the Phase 3"):
            compute_coupling(
                checkpoint_path, tmp_path / "cache", "TCGA-XX-0001", "uuid-1",
                epsilon=0.3, tau1=1.0, tau2=1.0, architecture_config=TOY_ARCHITECTURE_CONFIG,
            )

    def test_real_computation_produces_valid_coupling(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        checkpoint_path = _save_toy_checkpoint(tmp_path / "ckpt")

        result = compute_coupling(
            checkpoint_path, cache_dir, "TCGA-XX-0001", "uuid-1",
            epsilon=0.3, tau1=1.0, tau2=1.0, architecture_config=TOY_ARCHITECTURE_CONFIG,
            max_iter=300, tol=1e-6,
        )

        assert result.pi.shape == (5, 3)
        assert result.pi.requires_grad is False
        assert torch.all(result.pi >= 0)
        assert result.slide_cache.patient_id == "TCGA-XX-0001"
