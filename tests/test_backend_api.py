"""End-to-end tests for backend/ over real HTTP request/response cycles (FastAPI TestClient),
using real files written to tmp_path -- no mocked responses. Paths are redirected to tmp_path by
monkeypatching the path constants each API module bound at import time (backend/api/results.py,
backend/api/inference.py), the same pattern this project already uses for openslide-dependent
code (e.g. tests/test_feature_extraction.py's WSISlide patching).
"""

import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.main import app
from src.baselines.baseline_a import build_baseline_a_model
from src.baselines.checkpointing import save_baseline_checkpoint
from src.learning.checkpointing import save_checkpoint
from src.learning.projection_heads import build_projection_heads
from src.representation.feature_cache import SlideCache, write_slide_cache

client = TestClient(app)

TOY_ARCHITECTURE_CONFIG = {
    "vision_encoder": {"embedding": {"output_dim": 2560}},
    "text_encoder": {"output_dim": 768},
    "projection_heads": {"type": "linear", "output_dim": 512},
}


@pytest.fixture
def tables_dir(tmp_path, monkeypatch):
    d = tmp_path / "results" / "tables"
    d.mkdir(parents=True)
    monkeypatch.setattr("backend.api.results.RESULTS_TABLES_DIR", d)
    return d


@pytest.fixture
def logs_dir(tmp_path, monkeypatch):
    d = tmp_path / "results" / "logs"
    d.mkdir(parents=True)
    monkeypatch.setattr("backend.api.results.RESULTS_LOGS_DIR", d)
    monkeypatch.setattr("backend.api.inference.RESULTS_LOGS_DIR", d)
    return d


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "data" / "cache" / "embeddings"
    d.mkdir(parents=True)
    monkeypatch.setattr("backend.api.inference.DATA_CACHE_DIR", d)
    return d


def _write_real_mao_run(logs_dir, run_name="mao_run_20260101T000000", n_steps=5):
    run_dir = logs_dir / run_name
    run_dir.mkdir(parents=True)
    (run_dir / "config_snapshot.json").write_text(
        json.dumps({"hyperparameters": {"epsilon_floor": 0.3, "tau1": 1.0, "tau2": 1.0}})
    )
    with open(run_dir / "metrics.jsonl", "w") as f:
        for step in range(1, n_steps + 1):
            f.write(json.dumps({"step": step, "loss": 2.0 - 0.1 * step, "coupling_entropy_mean": 1.0}) + "\n")

    vision_head, text_head = build_projection_heads(TOY_ARCHITECTURE_CONFIG)
    optimizer = torch.optim.AdamW(list(vision_head.parameters()) + list(text_head.parameters()), lr=1e-4)
    save_checkpoint(run_dir, step=n_steps, vision_head=vision_head, text_head=text_head, optimizer=optimizer)
    return run_dir


def _write_real_cache(cache_dir, patient_id="TCGA-XX-0001", file_uuid="uuid-1"):
    rng = np.random.default_rng(0)
    slide = SlideCache(
        patient_id=patient_id, slide_id=file_uuid, report_id=patient_id,
        patch_embeddings=rng.standard_normal((6, 2560)).astype(np.float32),
        patch_coordinates=rng.integers(0, 1000, size=(6, 2)).astype(np.int32),
        phrase_embeddings=rng.standard_normal((3, 768)).astype(np.float32),
        phrase_texts=["Invasive carcinoma.", "Clear margins.", "No LVI."],
        objective_power=20.0,
    )
    write_slide_cache(cache_dir, slide)


def _write_real_baseline_a_run(logs_dir, run_name="baseline_a_run_20260101T000000", n_steps=5):
    run_dir = logs_dir / run_name
    run_dir.mkdir(parents=True)
    vision_head, text_head, encoder = build_baseline_a_model(TOY_ARCHITECTURE_CONFIG)
    optimizer = torch.optim.AdamW(
        list(vision_head.parameters()) + list(text_head.parameters()) + list(encoder.parameters()), lr=1e-4
    )
    save_baseline_checkpoint(run_dir, n_steps, encoder, vision_head, text_head, optimizer)
    return run_dir


class TestHealth:
    def test_health(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_cors_allows_the_frontend_dev_origin(self):
        # backend/main.py's CORSMiddleware must allow Phase 9's Vite dev server to call this API
        response = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


class TestResultsRetrieval:
    def test_nothing_available_returns_explicit_unavailable_statuses(self, tables_dir):
        response = client.get("/results/retrieval")
        assert response.status_code == 200
        body = response.json()
        assert body["systems"]["mao"]["available"] is False
        assert body["systems"]["baseline_a"]["available"] is False
        assert body["systems"]["baseline_c"]["available"] is False
        assert "pending my confirmation" in body["systems"]["baseline_c"]["message"]

    def test_real_mao_retrieval_data_is_returned(self, tables_dir):
        real_data = {"image_to_text": {"1": 0.4, "5": 0.7}, "text_to_image": {"1": 0.35, "5": 0.65}, "n": 50}
        (tables_dir / "retrieval_mao_test.json").write_text(json.dumps(real_data))

        response = client.get("/results/retrieval")
        body = response.json()
        assert body["systems"]["mao"]["available"] is True
        assert body["systems"]["mao"]["data"] == real_data
        assert body["systems"]["baseline_a"]["available"] is False  # still honestly unavailable

    def test_split_query_param_selects_file(self, tables_dir):
        (tables_dir / "retrieval_mao_val.json").write_text(json.dumps({"n": 10}))
        response = client.get("/results/retrieval", params={"split": "val"})
        body = response.json()
        assert body["split"] == "val"
        assert body["systems"]["mao"]["available"] is True


class TestResultsCorrespondence:
    def test_underpowered_caveat_always_present(self, tables_dir):
        response = client.get("/results/correspondence")
        body = response.json()
        assert "underpowered" in body["underpowered_caveat"].lower()
        assert body["accuracy"]["available"] is False

    def test_real_accuracy_data_is_returned(self, tables_dir):
        real = {"accuracy": 0.42, "n_annotated_phrases": 30}
        (tables_dir / "pointing_game_accuracy.json").write_text(json.dumps(real))
        response = client.get("/results/correspondence")
        body = response.json()
        assert body["accuracy"]["available"] is True
        assert body["accuracy"]["data"] == real
        # caveat still present even though real data now exists
        assert "underpowered" in body["underpowered_caveat"].lower()


class TestResultsAblations:
    def test_faithfulness_ablation_always_explicitly_unavailable(self, tables_dir):
        response = client.get("/results/ablations")
        body = response.json()
        assert body["faithfulness_ablation"]["available"] is False
        assert "pending my confirmation" in body["faithfulness_ablation"]["message"]

    def test_ablation1_points_to_retrieval_endpoint(self, tables_dir):
        response = client.get("/results/ablations")
        assert "retrieval" in response.json()["ablation1_mao_vs_baseline_a"]

    def test_real_ablation2_data_is_returned(self, tables_dir):
        real = {"ablation": "unbalanced_vs_forced_balanced", "observed_difference": 0.05}
        (tables_dir / "ablation2_unbalanced_vs_forced_balanced.json").write_text(json.dumps(real))
        response = client.get("/results/ablations")
        body = response.json()
        assert body["ablation2_unbalanced_vs_forced_balanced"]["available"] is True
        assert body["ablation2_unbalanced_vs_forced_balanced"]["data"] == real


class TestResultsTrainingDiagnostics:
    def test_no_runs_available(self, logs_dir):
        response = client.get("/results/training-diagnostics")
        assert response.status_code == 200
        body = response.json()
        assert body["available"] is False

    def test_real_run_returns_real_metrics(self, logs_dir):
        run_dir = _write_real_mao_run(logs_dir)
        response = client.get("/results/training-diagnostics")
        body = response.json()
        assert body["available"] is True
        assert body["run_id"] == run_dir.name
        assert len(body["data"]) == 5
        assert body["data"][0]["step"] == 1

    def test_explicit_run_id_not_found(self, logs_dir):
        _write_real_mao_run(logs_dir)
        response = client.get("/results/training-diagnostics", params={"run_id": "does_not_exist"})
        body = response.json()
        assert body["available"] is False


class TestInferenceCoupling:
    def test_missing_run_returns_404(self, logs_dir, cache_dir):
        response = client.post(
            "/inference/coupling",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1", "phrase_index": 0},
        )
        assert response.status_code == 404

    def test_missing_cache_returns_404(self, logs_dir, cache_dir):
        _write_real_mao_run(logs_dir)
        response = client.post(
            "/inference/coupling",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1", "phrase_index": 0},
        )
        assert response.status_code == 404

    def test_real_inference_returns_real_computed_data(self, logs_dir, cache_dir):
        _write_real_mao_run(logs_dir)
        _write_real_cache(cache_dir)

        response = client.post(
            "/inference/coupling",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1", "phrase_index": 0},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["phrase_text"] == "Invasive carcinoma."
        assert len(body["transport_mass"]) == 6  # one entry per cached patch
        assert len(body["patch_coordinates"]) == 6
        assert all(m >= 0 for m in body["transport_mass"])

    def test_different_phrase_index_gives_different_real_result(self, logs_dir, cache_dir):
        # proves this is genuinely live per-request inference, not a fixed cached response
        _write_real_mao_run(logs_dir)
        _write_real_cache(cache_dir)

        response_0 = client.post(
            "/inference/coupling",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1", "phrase_index": 0},
        )
        response_2 = client.post(
            "/inference/coupling",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1", "phrase_index": 2},
        )
        assert response_0.json()["phrase_text"] == "Invasive carcinoma."
        assert response_2.json()["phrase_text"] == "No LVI."
        assert response_0.json()["transport_mass"] != response_2.json()["transport_mass"]

    def test_invalid_phrase_index_returns_400(self, logs_dir, cache_dir):
        _write_real_mao_run(logs_dir)
        _write_real_cache(cache_dir)
        response = client.post(
            "/inference/coupling",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1", "phrase_index": 99},
        )
        assert response.status_code == 400

    def test_explicit_run_id_used_when_given(self, logs_dir, cache_dir):
        _write_real_mao_run(logs_dir, run_name="mao_run_20260101T000000")
        newer_run = _write_real_mao_run(logs_dir, run_name="mao_run_20260601T000000")
        _write_real_cache(cache_dir)

        response = client.post(
            "/inference/coupling",
            json={
                "patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1", "phrase_index": 0,
                "run_id": "mao_run_20260101T000000",
            },
        )
        assert response.status_code == 200
        assert response.json()["run_id"] == "mao_run_20260101T000000"
        assert response.json()["run_id"] != newer_run.name


class TestAvailablePairs:
    def test_empty_cache_returns_empty_list(self, cache_dir):
        response = client.get("/inference/available-pairs")
        assert response.status_code == 200
        assert response.json() == {"pairs": []}

    def test_real_cached_pair_is_listed(self, cache_dir):
        _write_real_cache(cache_dir)
        response = client.get("/inference/available-pairs")
        body = response.json()
        assert len(body["pairs"]) == 1
        assert body["pairs"][0]["patient_id"] == "TCGA-XX-0001"
        assert body["pairs"][0]["slide_id"] == "uuid-1"
        assert body["pairs"][0]["num_patches"] == 6
        assert body["pairs"][0]["num_phrases"] == 3


class TestPhrases:
    def test_missing_cache_returns_404(self, cache_dir):
        response = client.get("/inference/phrases", params={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1"})
        assert response.status_code == 404

    def test_real_cached_phrases_are_returned(self, cache_dir):
        _write_real_cache(cache_dir)
        response = client.get("/inference/phrases", params={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1"})
        assert response.status_code == 200
        assert response.json()["phrase_texts"] == ["Invasive carcinoma.", "Clear margins.", "No LVI."]


class TestBaselineAttentionInference:
    def test_missing_run_returns_404(self, logs_dir, cache_dir):
        response = client.post(
            "/inference/baseline-attention",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1"},
        )
        assert response.status_code == 404

    def test_real_inference_returns_real_computed_data(self, logs_dir, cache_dir):
        _write_real_baseline_a_run(logs_dir)
        _write_real_cache(cache_dir)

        response = client.post(
            "/inference/baseline-attention",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1"},
        )
        assert response.status_code == 200
        body = response.json()
        assert len(body["attention_weights"]) == 6  # one entry per cached patch
        assert len(body["patch_coordinates"]) == 6
        assert all(w >= 0 for w in body["attention_weights"])
        assert abs(sum(body["attention_weights"]) - 1.0) < 1e-4

    def test_mao_run_is_not_mistaken_for_a_baseline_a_run(self, logs_dir, cache_dir):
        _write_real_mao_run(logs_dir)  # only a MAO run exists, no baseline_a_run
        _write_real_cache(cache_dir)
        response = client.post(
            "/inference/baseline-attention",
            json={"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1"},
        )
        assert response.status_code == 404

    def test_explicit_run_id_used_when_given(self, logs_dir, cache_dir):
        _write_real_baseline_a_run(logs_dir, run_name="baseline_a_run_20260101T000000")
        newer_run = _write_real_baseline_a_run(logs_dir, run_name="baseline_a_run_20260601T000000")
        _write_real_cache(cache_dir)

        response = client.post(
            "/inference/baseline-attention",
            json={
                "patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1",
                "run_id": "baseline_a_run_20260101T000000",
            },
        )
        assert response.status_code == 200
        assert response.json()["run_id"] == "baseline_a_run_20260101T000000"
        assert response.json()["run_id"] != newer_run.name
