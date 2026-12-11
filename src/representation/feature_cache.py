"""Feature caching (System Specification Section 11 item 3, Section 7 Stage B): both encoders are frozen, so
embeddings never change during training and must be computed ONCE, cached, and reused.

One HDF5 file per (WSI, report) pair -- NOT one file per patch (an explicit Phase 3 requirement) --
under data/cache/embeddings/{patient_id}/{slide_id}.h5, since MAO's own unit of computation
(System Specification Section 3.1) is exactly one such pair (mu_W, nu_T). An index (index.json) tracks which
slides have been cached, supporting resumable extraction runs: System Specification Section 10's "process one
WSI at a time" workflow can be interrupted and restarted without recomputing already-cached slides.

The index is state THIS module owns and creates -- starting empty on a fresh cache_dir is normal
first-run behavior, not a missing-placeholder situation. Reading an individual slide's .h5 cache
file that doesn't exist IS such a situation and raises accordingly (see read_slide_cache).
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import List

import h5py
import numpy as np
import pandas as pd

INDEX_COLUMNS = [
    "patient_id", "slide_id", "report_id", "cache_path", "num_patches", "num_phrases", "extracted_at",
]


@dataclass
class SlideCache:
    patient_id: str
    slide_id: str
    report_id: str
    patch_embeddings: np.ndarray  # (N, vision_dim) float32
    patch_coordinates: np.ndarray  # (N, 2) int32, level-0 (x, y) pixel coords, top-left corner
    phrase_embeddings: np.ndarray  # (M, text_dim) float32
    phrase_texts: List[str]
    objective_power: float  # slide's base objective power (e.g. 40.0) -- needed to recover each
    # patch's true level-0 pixel footprint (patch_size_px * objective_power / target_magnification)
    # for anything that needs a patch's real extent in slide coordinates, e.g. Phase 6's
    # pointing-game evaluation (src/evaluation/correspondence_recovery.py) locating a patch's
    # center point, not just its stored top-left corner.

    def __post_init__(self):
        if self.patch_embeddings.shape[0] != self.patch_coordinates.shape[0]:
            raise ValueError(
                f"patch_embeddings has {self.patch_embeddings.shape[0]} rows but "
                f"patch_coordinates has {self.patch_coordinates.shape[0]}"
            )
        if self.phrase_embeddings.shape[0] != len(self.phrase_texts):
            raise ValueError(
                f"phrase_embeddings has {self.phrase_embeddings.shape[0]} rows but "
                f"{len(self.phrase_texts)} phrase_texts were given"
            )


def cache_path_for_slide(cache_dir: Path, patient_id: str, slide_id: str) -> Path:
    return Path(cache_dir) / patient_id / f"{slide_id}.h5"


def write_slide_cache(cache_dir: Path, slide: SlideCache) -> Path:
    """Write one slide's cache atomically (write to a temp file, then rename) so a crash
    mid-write never leaves a corrupt, half-written .h5 file that a later run would misread."""
    path = cache_path_for_slide(cache_dir, slide.patient_id, slide.slide_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".h5.tmp")

    with h5py.File(tmp_path, "w") as f:
        f.create_dataset(
            "patch_embeddings", data=slide.patch_embeddings.astype(np.float32), compression="gzip"
        )
        f.create_dataset(
            "patch_coordinates", data=slide.patch_coordinates.astype(np.int32), compression="gzip"
        )
        f.create_dataset(
            "phrase_embeddings", data=slide.phrase_embeddings.astype(np.float32), compression="gzip"
        )
        f.create_dataset(
            "phrase_texts",
            data=np.array(slide.phrase_texts, dtype=h5py.string_dtype(encoding="utf-8")),
        )
        f.attrs["patient_id"] = slide.patient_id
        f.attrs["slide_id"] = slide.slide_id
        f.attrs["report_id"] = slide.report_id
        f.attrs["num_patches"] = int(slide.patch_embeddings.shape[0])
        f.attrs["num_phrases"] = int(slide.phrase_embeddings.shape[0])
        f.attrs["objective_power"] = float(slide.objective_power)

    tmp_path.replace(path)

    append_to_index(
        cache_dir,
        {
            "patient_id": slide.patient_id,
            "slide_id": slide.slide_id,
            "report_id": slide.report_id,
            "cache_path": str(path),
            "num_patches": int(slide.patch_embeddings.shape[0]),
            "num_phrases": int(slide.phrase_embeddings.shape[0]),
            "extracted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
    )
    return path


def read_slide_cache(path: Path) -> SlideCache:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"no cache file at {path}. Run the Phase 3 feature-extraction pipeline for this slide "
            "first (src/representation/feature_extraction.py) -- this reader will not fabricate a "
            "substitute."
        )
    with h5py.File(path, "r") as f:
        phrase_texts_raw = f["phrase_texts"][:]
        phrase_texts = [t.decode("utf-8") if isinstance(t, bytes) else str(t) for t in phrase_texts_raw]
        return SlideCache(
            patient_id=f.attrs["patient_id"],
            slide_id=f.attrs["slide_id"],
            report_id=f.attrs["report_id"],
            patch_embeddings=f["patch_embeddings"][:],
            patch_coordinates=f["patch_coordinates"][:],
            phrase_embeddings=f["phrase_embeddings"][:],
            phrase_texts=phrase_texts,
            objective_power=float(f.attrs["objective_power"]),
        )


def index_path(cache_dir: Path) -> Path:
    return Path(cache_dir) / "index.json"


def load_index(cache_dir: Path) -> pd.DataFrame:
    """Empty index (not an error) is the normal state of a cache directory that hasn't been
    populated yet -- this module owns and creates index.json, unlike an externally-produced
    artifact this project would otherwise need to fail loudly about."""
    path = index_path(cache_dir)
    if not path.exists():
        return pd.DataFrame(columns=INDEX_COLUMNS)
    return pd.read_json(path, orient="records", dtype={"slide_id": str, "patient_id": str, "report_id": str})


def append_to_index(cache_dir: Path, entry: dict) -> None:
    df = load_index(cache_dir)
    df = df[df["slide_id"] != entry["slide_id"]]  # replace any stale entry for a re-extracted slide
    df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
    path = index_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", indent=2)


def is_slide_cached(cache_dir: Path, slide_id: str) -> bool:
    df = load_index(cache_dir)
    return bool((df["slide_id"] == slide_id).any())
