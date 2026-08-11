import json

import pytest
from PIL import Image

from src.visualization.training_diagnostics import load_training_metrics, plot_training_diagnostics


def _write_metrics_jsonl(run_dir, records):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _mao_shaped_records(n=20):
    return [
        {
            "step": i,
            "loss": 2.0 - 0.05 * i,
            "epsilon": 1.0 - 0.01 * i,
            "tau1": 1.0,
            "tau2": 1.0,
            "learning_rate": 5e-4,
            "coupling_entropy_mean": 3.0 - 0.02 * i,
            "coupling_sparsity_mean": 0.1 + 0.01 * i,
            "marginal_violation_mu_mean": 0.5 - 0.005 * i,
            "marginal_violation_nu_mean": 0.4 - 0.004 * i,
            "sinkhorn_converged_fraction": 1.0,
            "g1_gap": None,
        }
        for i in range(1, n + 1)
    ]


class TestLoadTrainingMetrics:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Run Phase 4"):
            load_training_metrics(tmp_path / "no_such_run")

    def test_empty_file_raises(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "metrics.jsonl").write_text("")
        with pytest.raises(ValueError, match="no logged steps"):
            load_training_metrics(run_dir)

    def test_loads_real_records(self, tmp_path):
        run_dir = tmp_path / "run"
        _write_metrics_jsonl(run_dir, _mao_shaped_records(5))
        df = load_training_metrics(run_dir)
        assert len(df) == 5
        assert list(df["step"]) == [1, 2, 3, 4, 5]


class TestPlotTrainingDiagnostics:
    def test_missing_metrics_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Run Phase 4"):
            plot_training_diagnostics(tmp_path / "no_such_run", tmp_path / "out.png")

    def test_baseline_shaped_metrics_raise_clear_error(self, tmp_path):
        # a Baseline A/B run's metrics.jsonl has no coupling diagnostics at all
        run_dir = tmp_path / "baseline_run"
        baseline_records = [{"step": i, "loss": 1.0, "learning_rate": 5e-4} for i in range(1, 6)]
        _write_metrics_jsonl(run_dir, baseline_records)
        with pytest.raises(ValueError, match="missing expected column"):
            plot_training_diagnostics(run_dir, tmp_path / "out.png")

    def test_produces_a_real_image_file(self, tmp_path):
        run_dir = tmp_path / "mao_run"
        _write_metrics_jsonl(run_dir, _mao_shaped_records(30))
        output_path = tmp_path / "figures" / "diagnostics.png"

        result_path = plot_training_diagnostics(run_dir, output_path)

        assert result_path == output_path
        assert output_path.exists()
        img = Image.open(output_path)
        assert img.size[0] > 0 and img.size[1] > 0
