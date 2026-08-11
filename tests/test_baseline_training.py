"""Plumbing check for Phase 5's baseline training loops, on small synthetic toy data (NOT a real
evaluation -- see PLACEHOLDERS.md). Reuses the exact same toy-problem construction as Phase 4's
test_training_engine.py (latent-code-correlated patch/phrase embeddings only a learnable model can
exploit) so Baseline A/B are held to the same "loss must actually decrease" bar MAO was.
"""

import json

import numpy as np
import pandas as pd
import torch

from src.baselines.baseline_a import train_baseline_a
from src.baselines.baseline_b import train_baseline_b
from src.baselines.hyperparameters import BaselineHyperparameters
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
            patient_id=patient_id, slide_id=file_uuid, report_id=patient_id,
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


def _losses_from(run_dir):
    lines = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().strip().split("\n")]
    return [r["loss"] for r in lines]


class TestBaselineATraining:
    def test_loss_decreases_over_training(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path)
        run_dir = tmp_path / "run_a"
        hp = BaselineHyperparameters(learning_rate=1e-3, temperature=0.2, total_steps=150, batch_size=N_PATIENTS)

        torch.manual_seed(0)
        result = train_baseline_a(manifest_path, cache_dir, run_dir, hp, device="cpu", checkpoint_interval=50, log_interval=5)

        assert result.final_step == 150
        losses = _losses_from(run_dir)
        assert float(np.mean(losses[-3:])) < float(np.mean(losses[:3]))

    def test_writes_config_and_checkpoints(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path)
        run_dir = tmp_path / "run_a"
        hp = BaselineHyperparameters(learning_rate=1e-3, temperature=0.2, total_steps=20, batch_size=N_PATIENTS)
        train_baseline_a(manifest_path, cache_dir, run_dir, hp, device="cpu", checkpoint_interval=20, log_interval=5)

        assert (run_dir / "config_snapshot.json").exists()
        assert (run_dir / "checkpoints" / "step_20.pt").exists()
        config = json.loads((run_dir / "config_snapshot.json").read_text())
        assert config["baseline_name"] == "baseline_a_attention_pooled_infonce"
        assert config["num_visual_queries"] == 1


class TestBaselineBTraining:
    def test_loss_decreases_over_training(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path, seed=1)
        run_dir = tmp_path / "run_b"
        hp = BaselineHyperparameters(learning_rate=1e-3, temperature=0.2, total_steps=150, batch_size=N_PATIENTS)

        torch.manual_seed(1)
        result = train_baseline_b(manifest_path, cache_dir, run_dir, hp, num_prompts=4, device="cpu", checkpoint_interval=50, log_interval=5)

        assert result.final_step == 150
        losses = _losses_from(run_dir)
        assert float(np.mean(losses[-3:])) < float(np.mean(losses[:3]))

    def test_writes_config_with_num_prompts(self, tmp_path):
        manifest_path, cache_dir = _build_toy_pilot(tmp_path, seed=1)
        run_dir = tmp_path / "run_b"
        hp = BaselineHyperparameters(learning_rate=1e-3, temperature=0.2, total_steps=20, batch_size=N_PATIENTS)
        train_baseline_b(manifest_path, cache_dir, run_dir, hp, num_prompts=5, device="cpu", checkpoint_interval=20, log_interval=5)

        config = json.loads((run_dir / "config_snapshot.json").read_text())
        assert config["baseline_name"] == "baseline_b_mgpath_reimplementation"
        assert config["num_visual_queries"] == 5

    def test_downstream_ot_scoring_usable_after_training(self, tmp_path):
        # confirms the trained encoder's raw K prompts (not the aggregated training vector) are
        # usable with mgpath_downstream_ot_score, the actual point of reimplementing MGPath
        from src.baselines.baseline_b import build_baseline_b_model, mgpath_downstream_ot_score
        from src.baselines.checkpointing import load_baseline_checkpoint

        manifest_path, cache_dir = _build_toy_pilot(tmp_path, seed=2)
        run_dir = tmp_path / "run_b"
        hp = BaselineHyperparameters(learning_rate=1e-3, temperature=0.2, total_steps=10, batch_size=N_PATIENTS)
        train_baseline_b(manifest_path, cache_dir, run_dir, hp, num_prompts=4, device="cpu", checkpoint_interval=10, log_interval=5)

        vision_head, text_head, encoder = build_baseline_b_model(num_prompts=4)
        load_baseline_checkpoint(run_dir / "checkpoints" / "step_10.pt", encoder, vision_head, text_head)

        with torch.no_grad():
            projected_patches = vision_head(torch.randn(N_PATCHES, 2560))
            projected_phrases = text_head(torch.randn(N_PHRASES, 768))
            prompts = encoder.encode_visual_prompts(projected_patches)
            score = mgpath_downstream_ot_score(prompts, projected_phrases, epsilon=0.2, tau1=1.0, tau2=1.0)

        assert prompts.shape == (4, 512)
        assert torch.isfinite(score)
