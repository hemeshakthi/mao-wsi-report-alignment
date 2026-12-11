"""Training-diagnostics plotter (System Specification Section 7 Stage G2/G3): reads the REAL
coupling-entropy/sparsity/marginal-violation logs a real Phase 4 MAO run wrote to its
metrics.jsonl (src/learning/checkpointing.py's TrainingLogger). Fails loudly, does not fabricate
a substitute plot, if that file doesn't exist, is empty, or is missing the expected columns
(e.g. because it's actually a Baseline A/B run's metrics.jsonl, which has no G2/G3 columns since
baselines never compute a coupling at all).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend -- this module only ever writes figures to disk

import matplotlib.pyplot as plt
import pandas as pd

REQUIRED_COLUMNS = {
    "step", "loss", "coupling_entropy_mean", "coupling_sparsity_mean",
    "marginal_violation_mu_mean", "marginal_violation_nu_mean",
}


def load_training_metrics(run_dir: Path) -> pd.DataFrame:
    metrics_path = Path(run_dir) / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"no metrics.jsonl at {metrics_path}. Run Phase 4 training first "
            "(src/learning/training_engine.py) -- this will not fabricate a substitute plot."
        )
    lines = [l for l in metrics_path.read_text(encoding="utf-8").strip().split("\n") if l]
    if not lines:
        raise ValueError(f"{metrics_path} exists but contains no logged steps")
    return pd.DataFrame(json.loads(l) for l in lines)


def plot_training_diagnostics(run_dir: Path, output_path: Path) -> Path:
    run_dir = Path(run_dir)
    df = load_training_metrics(run_dir)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"metrics.jsonl at {run_dir} is missing expected column(s) {sorted(missing)} -- "
            f"found columns {list(df.columns)}. This plotter is for MAO runs (System Specification Section "
            "7 Stage G2/G3); a Baseline A/B run's metrics.jsonl has no coupling diagnostics "
            "since baselines never compute pi* at all."
        )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    axes[0, 0].plot(df["step"], df["coupling_entropy_mean"])
    axes[0, 0].set_title("Coupling entropy (Stage G2)")
    axes[0, 0].set_ylabel("entropy")

    axes[0, 1].plot(df["step"], df["coupling_sparsity_mean"])
    axes[0, 1].set_title("Coupling sparsity (Stage G2)")
    axes[0, 1].set_ylabel("fraction of near-zero entries")

    axes[1, 0].plot(df["step"], df["marginal_violation_mu_mean"], label="mu (visual)")
    axes[1, 0].plot(df["step"], df["marginal_violation_nu_mean"], label="nu (text)")
    axes[1, 0].set_title("Marginal violation (Stage G3)")
    axes[1, 0].set_ylabel("KL(pi marginal || measure)")
    axes[1, 0].legend()

    axes[1, 1].plot(df["step"], df["loss"])
    axes[1, 1].set_title("MAO loss")
    axes[1, 1].set_ylabel("loss")

    for ax in axes[1, :]:
        ax.set_xlabel("training step")

    fig.suptitle(f"Training diagnostics: {run_dir.name}")
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
