"""Live coupling inference (System Specification Section 3.7's forward pass, run on demand): given a real
WSI ID and a real cached report phrase, loads a real trained MAO checkpoint and runs REAL
entropic-OT inference -- genuinely computed per request, never a precomputed or cached result.
Raises (the API layer converts to HTTP errors) if the checkpoint, run, or cache don't exist, or
phrase_index is invalid -- never fabricates a plausible-looking response.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.baselines.inference import compute_baseline_attention
from src.learning.inference import compute_coupling, find_latest_checkpoint, find_latest_run_dir, load_run_hyperparameters
from src.representation.feature_cache import cache_path_for_slide, load_index, read_slide_cache


def run_coupling_inference(
    logs_dir: Path,
    cache_dir: Path,
    patient_id: str,
    file_uuid: str,
    phrase_index: int,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    logs_dir = Path(logs_dir)

    if run_id is not None:
        run_dir = logs_dir / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(
                f"no run directory at {run_dir}. Check the run_id, or omit it to use the most "
                "recent MAO run."
            )
    else:
        run_dir = find_latest_run_dir(logs_dir, "mao_run")

    hyperparameters = load_run_hyperparameters(run_dir)
    checkpoint_path = find_latest_checkpoint(run_dir)

    coupling = compute_coupling(
        checkpoint_path, cache_dir, patient_id, file_uuid,
        epsilon=hyperparameters["epsilon_floor"], tau1=hyperparameters["tau1"], tau2=hyperparameters["tau2"],
    )

    n_phrases = coupling.slide_cache.phrase_embeddings.shape[0]
    if not (0 <= phrase_index < n_phrases):
        raise ValueError(
            f"phrase_index {phrase_index} out of range for {patient_id}/{file_uuid} "
            f"({n_phrases} cached phrases)"
        )

    return {
        "patient_id": patient_id,
        "file_uuid": file_uuid,
        "phrase_index": phrase_index,
        "phrase_text": coupling.slide_cache.phrase_texts[phrase_index],
        "run_id": run_dir.name,
        "checkpoint": checkpoint_path.name,
        "epsilon": coupling.epsilon,
        "tau1": coupling.tau1,
        "tau2": coupling.tau2,
        "patch_coordinates": coupling.slide_cache.patch_coordinates.tolist(),
        "transport_mass": coupling.pi[:, phrase_index].tolist(),
    }


def list_available_pairs(cache_dir: Path) -> Dict[str, Any]:
    """Real WSI-report pairs available for live inference, read straight from the Phase 3
    feature-cache index (data/cache/embeddings/index.json). An empty list is the honest state of
    a cache that hasn't been populated yet (see src/representation/feature_cache.py's own
    docstring) -- not an error, so this always returns 200 with whatever real entries exist."""
    df = load_index(cache_dir)
    return {"pairs": df.to_dict(orient="records")}


def list_phrases_for_pair(cache_dir: Path, patient_id: str, file_uuid: str) -> Dict[str, Any]:
    """Real cached phrase texts for one WSI-report pair (a plain data read off the Phase 3 cache,
    no model forward pass involved -- so it's a GET, unlike the live POST /inference/* endpoints)
    so the dashboard can populate a real phrase-selection dropdown without running inference once
    per phrase just to discover what the phrases are."""
    cache_path = cache_path_for_slide(cache_dir, patient_id, file_uuid)
    slide_cache = read_slide_cache(cache_path)  # fails loudly with a clear message if missing
    return {
        "patient_id": patient_id,
        "file_uuid": file_uuid,
        "phrase_texts": slide_cache.phrase_texts,
    }


def run_baseline_attention_inference(
    logs_dir: Path,
    cache_dir: Path,
    patient_id: str,
    file_uuid: str,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Baseline A's real, live pooled-attention weights for the identical WSI-report pair MAO's
    coupling was computed for -- Phase 9's dashboard shows these side by side (System Specification Section
    8). Unlike MAO's coupling, attention weights are phrase-agnostic (Baseline A pools patches into
    ONE vector, independent of any specific phrase) -- this asymmetry is itself part of the
    intended visual contrast, not a bug to paper over.
    """
    logs_dir = Path(logs_dir)

    if run_id is not None:
        run_dir = logs_dir / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(
                f"no run directory at {run_dir}. Check the run_id, or omit it to use the most "
                "recent Baseline A run."
            )
    else:
        run_dir = find_latest_run_dir(logs_dir, "baseline_a_run")

    checkpoint_path = find_latest_checkpoint(run_dir)
    result = compute_baseline_attention(checkpoint_path, cache_dir, patient_id, file_uuid)

    return {
        "patient_id": patient_id,
        "file_uuid": file_uuid,
        "run_id": run_dir.name,
        "checkpoint": checkpoint_path.name,
        "patch_coordinates": result.slide_cache.patch_coordinates.tolist(),
        "attention_weights": result.attention_weights.tolist(),
    }
