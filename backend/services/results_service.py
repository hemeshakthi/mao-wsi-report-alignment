"""Reads REAL results already saved by Phase 4 (results/logs/) and Phase 6 (results/tables/).
No mocked or hardcoded responses anywhere: every value returned here is either read straight off
disk or an explicit, honest "not available yet" status -- never a fabricated number.

Design: each artifact is loaded independently and reported with an availability flag, rather than
the whole endpoint hard-failing the moment ONE expected file is missing. This is the more honest
choice, not a looser one -- System Specification 's "never fabricate a plausible-looking response" is about
not inventing numbers, not about hiding real numbers that ARE available just because a sibling
artifact isn't. The API layer (backend/api/results.py) decides HTTP status codes from this.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.evaluation.statistics import UNDERPOWERED_CAVEAT
from src.learning.inference import find_latest_run_dir

BASELINE_C_NOTE = (
    "Baseline C (attention-pooled InfoNCE, vision encoder unfrozen) is not implemented in this "
    "codebase -- System Specification Section 8 marks it 'pending my confirmation', which has not been "
    "given as of this phase."
)
FAITHFULNESS_ABLATION_NOTE = (
    "The faithfulness/ablation evaluation is not implemented in this codebase -- System Specification "
    "Section 8 marks it 'pending my confirmation', which has not been given as of this phase."
)


def _artifact_status(available: bool, path: Path, data: Optional[Any] = None, message: Optional[str] = None) -> Dict[str, Any]:
    return {"available": available, "path": str(path), "data": data, "message": message}


def load_json_artifact(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return _artifact_status(False, path, message=f"not found: {path}. Run the phase that produces it first.")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return _artifact_status(True, path, data=data)


def load_csv_artifact(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return _artifact_status(False, path, message=f"not found: {path}. Run the phase that produces it first.")
    df = pd.read_csv(path)
    return _artifact_status(True, path, data=df.to_dict(orient="records"))


def get_retrieval_results(tables_dir: Path, split: str = "test") -> Dict[str, Any]:
    """System Specification Section 8: Recall@1/5/10 for MAO, Baseline A, Baseline B (and C if approved --
    it isn't, so it's reported as explicitly unavailable, not omitted without comment), plus the
    real Phase 6 bootstrap confidence interval on the MAO-vs-Baseline-A difference.
    """
    tables_dir = Path(tables_dir)
    systems = {
        "mao": load_json_artifact(tables_dir / f"retrieval_mao_{split}.json"),
        "baseline_a": load_json_artifact(tables_dir / f"retrieval_baseline_a_{split}.json"),
        "baseline_b": load_json_artifact(tables_dir / f"retrieval_baseline_b_{split}.json"),
        "baseline_c": _artifact_status(False, tables_dir / "N/A", message=BASELINE_C_NOTE),
    }
    return {
        "split": split,
        "systems": systems,
        "mao_vs_baseline_a_bootstrap": load_json_artifact(tables_dir / f"mao_vs_baseline_a_recall1_{split}.json"),
    }


def get_correspondence_results(tables_dir: Path) -> Dict[str, Any]:
    """System Specification Section 8: pointing-game accuracy, per-phrase hits, and H1/H2 -- the mandatory
    underpowered-sample-size caveat is always included, regardless of whether results exist yet,
    per Section 8's instruction that it "must appear in any generated report output, not be
    silently omitted."
    """
    tables_dir = Path(tables_dir)
    return {
        "accuracy": load_json_artifact(tables_dir / "pointing_game_accuracy.json"),
        "per_phrase_hits": load_csv_artifact(tables_dir / "pointing_game_hits.csv"),
        "h1_correlation": load_json_artifact(tables_dir / "h1_correlation.json"),
        "h2_correlation": load_json_artifact(tables_dir / "h2_correlation.json"),
        "underpowered_caveat": UNDERPOWERED_CAVEAT,
    }


def get_ablation_results(tables_dir: Path) -> Dict[str, Any]:
    """System Specification Section 8's three ablations. Ablation 1 (MAO vs. Baseline A) is not a separate
    artifact -- it's exactly the retrieval comparison /results/retrieval already returns."""
    tables_dir = Path(tables_dir)
    return {
        "ablation1_mao_vs_baseline_a": (
            "Not a separate artifact -- see GET /results/retrieval's mao_vs_baseline_a_bootstrap field."
        ),
        "ablation2_unbalanced_vs_forced_balanced": load_json_artifact(
            tables_dir / "ablation2_unbalanced_vs_forced_balanced.json"
        ),
        "ablation3_annealed_vs_fixed_epsilon": load_json_artifact(
            tables_dir / "ablation3_annealed_vs_fixed_epsilon.json"
        ),
        "faithfulness_ablation": _artifact_status(False, tables_dir / "N/A", message=FAITHFULNESS_ABLATION_NOTE),
    }


def get_training_diagnostics(logs_dir: Path, run_id: Optional[str] = None) -> Dict[str, Any]:
    """System Specification Section 7 Stage G2/G3: real coupling-entropy/sparsity/marginal-violation logs
    from a real Phase 4 run. Defaults to the most recent MAO run if run_id isn't given."""
    logs_dir = Path(logs_dir)

    if run_id is not None:
        run_dir = logs_dir / run_id
        if not run_dir.is_dir():
            return {"available": False, "run_id": run_id, "data": None, "message": f"no run directory at {run_dir}"}
    else:
        try:
            run_dir = find_latest_run_dir(logs_dir, "mao_run")
        except FileNotFoundError as exc:
            return {"available": False, "run_id": None, "data": None, "message": str(exc)}

    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return {
            "available": False, "run_id": run_dir.name, "data": None,
            "message": f"no metrics.jsonl at {metrics_path}. Run Phase 4 training first.",
        }

    lines = [l for l in metrics_path.read_text(encoding="utf-8").strip().split("\n") if l]
    records = [json.loads(l) for l in lines]
    return {"available": True, "run_id": run_dir.name, "data": records, "message": None}
