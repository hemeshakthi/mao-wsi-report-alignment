import json

import pandas as pd
import pytest

from backend.services.results_service import (
    BASELINE_C_NOTE,
    FAITHFULNESS_ABLATION_NOTE,
    get_ablation_results,
    get_correspondence_results,
    get_retrieval_results,
    get_training_diagnostics,
    load_csv_artifact,
    load_json_artifact,
)


class TestLoadJsonArtifact:
    def test_missing_file(self, tmp_path):
        result = load_json_artifact(tmp_path / "missing.json")
        assert result["available"] is False
        assert result["data"] is None
        assert "not found" in result["message"]

    def test_real_file(self, tmp_path):
        path = tmp_path / "real.json"
        path.write_text(json.dumps({"x": 1}))
        result = load_json_artifact(path)
        assert result["available"] is True
        assert result["data"] == {"x": 1}
        assert result["message"] is None


class TestLoadCsvArtifact:
    def test_missing_file(self, tmp_path):
        result = load_csv_artifact(tmp_path / "missing.csv")
        assert result["available"] is False

    def test_real_file(self, tmp_path):
        path = tmp_path / "real.csv"
        pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_csv(path, index=False)
        result = load_csv_artifact(path)
        assert result["available"] is True
        assert result["data"] == [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]


class TestGetRetrievalResults:
    def test_baseline_c_always_unavailable_with_standing_note(self, tmp_path):
        result = get_retrieval_results(tmp_path)
        assert result["systems"]["baseline_c"]["available"] is False
        assert result["systems"]["baseline_c"]["message"] == BASELINE_C_NOTE

    def test_default_split_is_test(self, tmp_path):
        result = get_retrieval_results(tmp_path)
        assert result["split"] == "test"

    def test_real_baseline_b_data_surfaces(self, tmp_path):
        (tmp_path / "retrieval_baseline_b_test.json").write_text(json.dumps({"n": 20}))
        result = get_retrieval_results(tmp_path)
        assert result["systems"]["baseline_b"]["available"] is True
        assert result["systems"]["baseline_a"]["available"] is False


class TestGetCorrespondenceResults:
    def test_underpowered_caveat_is_a_nonempty_string(self, tmp_path):
        result = get_correspondence_results(tmp_path)
        assert isinstance(result["underpowered_caveat"], str)
        assert len(result["underpowered_caveat"]) > 0

    def test_h1_and_h2_both_checked_independently(self, tmp_path):
        (tmp_path / "h1_correlation.json").write_text(json.dumps({"rho": 0.5}))
        result = get_correspondence_results(tmp_path)
        assert result["h1_correlation"]["available"] is True
        assert result["h2_correlation"]["available"] is False


class TestGetAblationResults:
    def test_faithfulness_note_matches_constant(self, tmp_path):
        result = get_ablation_results(tmp_path)
        assert result["faithfulness_ablation"]["message"] == FAITHFULNESS_ABLATION_NOTE

    def test_both_frozen_ablations_checked_independently(self, tmp_path):
        (tmp_path / "ablation2_unbalanced_vs_forced_balanced.json").write_text(json.dumps({"ok": True}))
        result = get_ablation_results(tmp_path)
        assert result["ablation2_unbalanced_vs_forced_balanced"]["available"] is True
        assert result["ablation3_annealed_vs_fixed_epsilon"]["available"] is False


class TestGetTrainingDiagnostics:
    def test_empty_logs_dir(self, tmp_path):
        result = get_training_diagnostics(tmp_path)
        assert result["available"] is False
        assert result["run_id"] is None

    def test_explicit_run_id_missing(self, tmp_path):
        result = get_training_diagnostics(tmp_path, run_id="nope")
        assert result["available"] is False
        assert result["run_id"] == "nope"

    def test_run_dir_exists_but_no_metrics(self, tmp_path):
        (tmp_path / "mao_run_1").mkdir()
        result = get_training_diagnostics(tmp_path, run_id="mao_run_1")
        assert result["available"] is False
        assert "metrics.jsonl" in result["message"]

    def test_real_metrics_parsed_correctly(self, tmp_path):
        run_dir = tmp_path / "mao_run_1"
        run_dir.mkdir()
        with open(run_dir / "metrics.jsonl", "w") as f:
            f.write(json.dumps({"step": 1, "loss": 1.5}) + "\n")
            f.write(json.dumps({"step": 2, "loss": 1.2}) + "\n")
        result = get_training_diagnostics(tmp_path, run_id="mao_run_1")
        assert result["available"] is True
        assert result["data"] == [{"step": 1, "loss": 1.5}, {"step": 2, "loss": 1.2}]
