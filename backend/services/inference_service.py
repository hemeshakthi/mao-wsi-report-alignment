"""Live coupling inference (CLAUDE.md Section 3.7's forward pass, run on demand): given a real
WSI ID and a real cached report phrase, loads a real trained MAO checkpoint and runs REAL
entropic-OT inference -- genuinely computed per request, never a precomputed or cached result.
Raises (the API layer converts to HTTP errors) if the checkpoint, run, or cache don't exist, or
phrase_index is invalid -- never fabricates a plausible-looking response.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.learning.inference import compute_coupling, find_latest_checkpoint, find_latest_run_dir, load_run_hyperparameters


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
