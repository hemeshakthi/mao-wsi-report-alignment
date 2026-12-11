"""Plumbing check for the Phase 4 training loop, on small synthetic toy data (NOT a real
evaluation -- no real cached embeddings exist yet, see PLACEHOLDERS.md). Confirms the whole
Phase 1-4 chain is structurally correct AND that real gradient descent through the envelope
theorem actually reduces MAO loss on a learnable toy problem -- a much stronger check than "does
not crash."

Toy problem construction: each of 8 synthetic "patients" gets a fixed random latent code. That
patient's patch/phrase embeddings are the latent code passed through FIXED random projection
matrices (standing in for "whatever arbitrary but fixed representation the frozen encoders would
produce") plus noise. Only a linear map can recover enough of this correlation to lower same-
patient cost below different-patient cost -- exactly what the (linear, per System Specification Section 4)
projection heads are being asked to learn.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.learning.hyperparameters import TrainingHyperparameters
from src.learning.training_engine import _run_g1_probe, train
from src.learning.projection_heads import build_projection_heads
from src.representation.feature_cache import SlideCache, write_slide_cache

VISION_DIM = 2560
TEXT_DIM = 768
LATENT_DIM = 4
N_PATCHES = 5
N_PHRASES = 3
N_PATIENTS = 8


def _build_toy_pilot(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    vision_proj = rng.standard_normal((LATENT_DIM, VISION_DIM)).astype(np.float32)
    text_proj = rng.standard_normal((LATENT_DIM, TEXT_DIM)).astype(np.float32)

    cache_dir = tmp_path / "cache"
    rows = []
    for i in range(N_PATIENTS):
        latent = rng.standard_normal(LATENT_DIM).astype(np.float32)
        patch_embeddings = (
            latent @ vision_proj + 0.05 * rng.standard_normal((N_PATCHES, VISION_DIM))
        ).astype(np.float32)
        phrase_embeddings = (
            latent @ text_proj + 0.05 * rng.standard_normal((N_PHRASES, TEXT_DIM))
        ).astype(np.float32)

        patient_id = f"TCGA-XX-{i:04d}"
        file_uuid = f"uuid-{i}"
        slide = SlideCache(
            patient_id=patient_id,
            slide_id=file_uuid,
            report_id=patient_id,
            patch_embeddings=patch_embeddings,
            patch_coordinates=rng.integers(0, 1000, size=(N_PATCHES, 2)).astype(np.int32),
            phrase_embeddings=phrase_embeddings,
            phrase_texts=[f"sentence {j}" for j in range(N_PHRASES)],
            objective_power=40.0,
        )
        write_slide_cache(cache_dir, slide)
        rows.append({"patient_id": patient_id, "file_uuid": file_uuid, "split": "train"})

    manifest_path = tmp_path / "pilot_manifest.json"
    pd.DataFrame(rows).to_json(manifest_path, orient="records", indent=2)
    return manifest_path, cache_dir


class TestTrainEndToEnd:
    def test_loss_decreases_over_training(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path)
        run_dir = tmp_path / "run"

        hp = TrainingHyperparameters(
            learning_rate=1e-3,
            epsilon_start=0.5,
            epsilon_floor=0.5,  # fixed epsilon -- isolates "did the heads learn" from schedule effects
            tau1=1.0,
            tau2=1.0,
            gamma=0.5,
            total_steps=150,
            batch_size=N_PATIENTS,
            max_sinkhorn_iter=300,
            sinkhorn_tol=1e-7,
            seed=0,
        )

        torch.manual_seed(0)
        result = train(
            manifest_path, cache_dir, run_dir, hp,
            device="cpu", g1_check_interval=50, checkpoint_interval=50, log_interval=5,
        )

        assert result.final_step == 150

        lines = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().strip().split("\n")]
        losses = [r["loss"] for r in lines]

        early_loss = float(np.mean(losses[:3]))
        late_loss = float(np.mean(losses[-3:]))
        assert late_loss < early_loss, (
            f"MAO loss did not decrease over toy training: early={early_loss:.4f}, late={late_loss:.4f}"
        )

    def test_writes_config_snapshot_and_checkpoints(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path)
        run_dir = tmp_path / "run"
        hp = TrainingHyperparameters(
            learning_rate=1e-3, epsilon_start=0.5, epsilon_floor=0.5, tau1=1.0, tau2=1.0,
            gamma=0.5, total_steps=20, batch_size=N_PATIENTS, max_sinkhorn_iter=200, sinkhorn_tol=1e-6,
        )
        train(manifest_path, cache_dir, run_dir, hp, device="cpu", g1_check_interval=10, checkpoint_interval=10, log_interval=5)

        assert (run_dir / "config_snapshot.json").exists()
        assert (run_dir / "checkpoints" / "step_10.pt").exists()
        assert (run_dir / "checkpoints" / "step_20.pt").exists()

    def test_metrics_include_g2_g3_diagnostics(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path)
        run_dir = tmp_path / "run"
        hp = TrainingHyperparameters(
            learning_rate=1e-3, epsilon_start=0.5, epsilon_floor=0.5, tau1=1.0, tau2=1.0,
            gamma=0.5, total_steps=10, batch_size=N_PATIENTS, max_sinkhorn_iter=200, sinkhorn_tol=1e-6,
        )
        train(manifest_path, cache_dir, run_dir, hp, device="cpu", g1_check_interval=100, checkpoint_interval=100, log_interval=5)

        lines = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().strip().split("\n")]
        expected_keys = {
            "coupling_entropy_mean", "coupling_sparsity_mean",
            "marginal_violation_mu_mean", "marginal_violation_nu_mean",
            "sinkhorn_converged_fraction",
        }
        for record in lines:
            assert expected_keys <= set(record.keys())

    def test_g1_probe_runs_and_is_logged_at_interval(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path)
        run_dir = tmp_path / "run"
        hp = TrainingHyperparameters(
            learning_rate=1e-3, epsilon_start=0.5, epsilon_floor=0.5, tau1=1.0, tau2=1.0,
            gamma=0.5, total_steps=10, batch_size=N_PATIENTS, max_sinkhorn_iter=200, sinkhorn_tol=1e-6,
        )
        train(manifest_path, cache_dir, run_dir, hp, device="cpu", g1_check_interval=5, checkpoint_interval=100, log_interval=5)

        lines = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().strip().split("\n")]
        g1_gaps = [r["g1_gap"] for r in lines]
        assert any(g is not None for g in g1_gaps)  # ran at least once (steps 5 and 10)
        assert all(g is None or g >= 0 for g in g1_gaps)

    def test_gradient_accumulation_still_progresses(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path)
        run_dir = tmp_path / "run"
        hp = TrainingHyperparameters(
            learning_rate=1e-3, epsilon_start=0.5, epsilon_floor=0.5, tau1=1.0, tau2=1.0,
            gamma=0.5, total_steps=6, batch_size=N_PATIENTS, gradient_accumulation_steps=3,
            max_sinkhorn_iter=200, sinkhorn_tol=1e-6,
        )
        result = train(manifest_path, cache_dir, run_dir, hp, device="cpu", g1_check_interval=100, checkpoint_interval=6, log_interval=1)

        # 6 OPTIMIZER steps (not 18 micro-batches) -- checkpoint naming confirms step-counting
        # semantics match "optimizer updates," not "batches consumed."
        assert result.final_step == 6
        assert (run_dir / "checkpoints" / "step_6.pt").exists()


class TestG1ProbeIsolated:
    def test_passes_with_generous_tolerance(self, tmp_path):
        vision_head, text_head = build_projection_heads()
        sample = {
            "patch_embeddings": [torch.randn(5, VISION_DIM)],
            "phrase_embeddings": [torch.randn(3, TEXT_DIM)],
        }
        gap = _run_g1_probe(vision_head, text_head, sample, epsilon=0.3, device="cpu", tolerance=1.0)
        assert gap >= 0

    def test_raises_with_unreasonably_tight_tolerance(self, tmp_path):
        # exercises the "halt training" path itself, without needing to actually break the solver
        vision_head, text_head = build_projection_heads()
        sample = {
            "patch_embeddings": [torch.randn(5, VISION_DIM)],
            "phrase_embeddings": [torch.randn(3, TEXT_DIM)],
        }
        with pytest.raises(RuntimeError, match="Stage G1"):
            _run_g1_probe(vision_head, text_head, sample, epsilon=0.3, device="cpu", tolerance=0.0)
