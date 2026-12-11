"""Correspondence-recovery evaluation: pointing-game accuracy (System Specification Section 8) against real
expert annotations in data/eval/expert_annotations/. THIS REQUIRES REAL PATHOLOGIST TIME AND
CANNOT BE SUBSTITUTED WITH ANYTHING SCRAPED FROM PUBLIC DATA (Section 8, verbatim) -- if that
directory is empty, load_expert_annotations() raises loudly rather than skipping this evaluation
or substituting synthetic annotations. See PLACEHOLDERS.md.

Standard "pointing game" protocol (Zhang et al.): take the single highest-response location and
check whether it falls inside the ground-truth region. Here, "highest-response location" is the
CENTER of the patch with the highest transport mass pi*_ij for phrase j (System Specification Section 8's
own phrasing: "does the model's highest-transport-mass patch for a phrase fall within a
pathologist-marked region"). Computing that center (not just the cached top-left corner) needed
extending Phase 3's cache with each slide's objective_power -- see feature_cache.py's SlideCache
and this phase's commit message for why.

ANNOTATION FILE FORMAT (one JSON file per case under data/eval/expert_annotations/, schema
defined here since none exist yet to infer it from):
{
  "patient_id": "TCGA-XX-0001", "file_uuid": "<gdc file uuid>",
  "annotations": [
    {"phrase_index": 2, "phrase_text": "Invasive ductal carcinoma, grade 2.",
     "regions": [{"x_min": 100, "y_min": 200, "x_max": 500, "y_max": 600}]}
  ]
}
phrase_index must match the index into that slide's cached phrase_texts (sentence order from
src/data/sentence_segmentation.py) -- phrase_text is stored alongside it for human-readability and
is cross-checked at evaluation time; a mismatch raises rather than silently misattributing an
annotation to the wrong sentence (e.g. because segmentation logic changed after annotation).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch

from src.core.discrepancy import entropic_unbalanced_ot
from src.representation.feature_cache import cache_path_for_slide, read_slide_cache


@dataclass(frozen=True)
class PhraseAnnotation:
    phrase_index: int
    phrase_text: str
    regions: List[Tuple[float, float, float, float]]  # (x_min, y_min, x_max, y_max), level-0 px


@dataclass(frozen=True)
class CaseAnnotation:
    patient_id: str
    file_uuid: str
    phrase_annotations: List[PhraseAnnotation]


def load_expert_annotations(annotations_dir: Path) -> List[CaseAnnotation]:
    annotations_dir = Path(annotations_dir)
    json_files = sorted(annotations_dir.glob("*.json")) if annotations_dir.exists() else []
    if not json_files:
        raise FileNotFoundError(
            f"{annotations_dir} is empty (or does not exist). System Specification Section 8 is explicit: "
            "correspondence-recovery evaluation requires REAL pathologist-annotated cases and "
            "CANNOT be substituted with anything scraped from public data. H1 and H2 cannot be "
            "evaluated with real data until this exists -- see PLACEHOLDERS.md. This is not "
            "skippable and nothing here will fabricate a substitute."
        )

    cases = []
    for path in json_files:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        phrase_annotations = [
            PhraseAnnotation(
                phrase_index=a["phrase_index"],
                phrase_text=a["phrase_text"],
                regions=[(r["x_min"], r["y_min"], r["x_max"], r["y_max"]) for r in a["regions"]],
            )
            for a in raw["annotations"]
        ]
        cases.append(
            CaseAnnotation(
                patient_id=raw["patient_id"], file_uuid=raw["file_uuid"],
                phrase_annotations=phrase_annotations,
            )
        )
    return cases


def _patch_center(x: float, y: float, patch_size_px: int, objective_power: float, target_magnification: float) -> Tuple[float, float]:
    footprint = patch_size_px * (objective_power / target_magnification)
    return x + footprint / 2, y + footprint / 2


def _point_in_any_region(point: Tuple[float, float], regions: List[Tuple[float, float, float, float]]) -> bool:
    px, py = point
    return any(x_min <= px <= x_max and y_min <= py <= y_max for x_min, y_min, x_max, y_max in regions)


def evaluate_pointing_game(
    cases: List[CaseAnnotation],
    cache_dir: Path,
    vision_head: torch.nn.Module,
    text_head: torch.nn.Module,
    epsilon: float,
    tau1: float,
    tau2: float,
    patch_size_px: int,
    target_magnification: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> pd.DataFrame:
    """One row per annotated phrase across all cases: patient_id, file_uuid, phrase_index, hit.
    This per-phrase table (not just the aggregate accuracy) is what statistics.py's H1/H2 tests
    and per-case breakdowns need.
    """
    if not cases:
        raise ValueError("cases must be non-empty (did load_expert_annotations return nothing?)")

    records = []
    for case in cases:
        cache_path = cache_path_for_slide(cache_dir, case.patient_id, case.file_uuid)
        slide_cache = read_slide_cache(cache_path)

        with torch.no_grad():
            projected_patches = vision_head(torch.from_numpy(slide_cache.patch_embeddings))
            projected_phrases = text_head(torch.from_numpy(slide_cache.phrase_embeddings))
            result = entropic_unbalanced_ot(
                projected_patches, projected_phrases, epsilon=epsilon, tau1=tau1, tau2=tau2,
                max_iter=max_iter, tol=tol,
            )
        pi = result.pi

        for ann in case.phrase_annotations:
            n_phrases = slide_cache.phrase_embeddings.shape[0]
            if not (0 <= ann.phrase_index < n_phrases):
                raise ValueError(
                    f"annotation phrase_index {ann.phrase_index} out of range for "
                    f"{case.patient_id}/{case.file_uuid} (cache has {n_phrases} phrases)"
                )
            cached_text = slide_cache.phrase_texts[ann.phrase_index].strip()
            if cached_text != ann.phrase_text.strip():
                raise ValueError(
                    f"annotation/cache phrase text mismatch for {case.patient_id}/{case.file_uuid} "
                    f"at index {ann.phrase_index}: annotation says {ann.phrase_text!r}, cache has "
                    f"{cached_text!r}. The cached sentence segmentation may have changed since "
                    "annotation -- re-verify alignment before trusting this evaluation, do not "
                    "silently proceed on a possible misattribution."
                )

            best_patch_idx = int(torch.argmax(pi[:, ann.phrase_index]).item())
            x, y = slide_cache.patch_coordinates[best_patch_idx]
            center = _patch_center(
                float(x), float(y), patch_size_px, slide_cache.objective_power, target_magnification
            )
            hit = _point_in_any_region(center, ann.regions)

            records.append(
                {
                    "patient_id": case.patient_id,
                    "file_uuid": case.file_uuid,
                    "phrase_index": ann.phrase_index,
                    "best_patch_index": best_patch_idx,
                    "hit": hit,
                }
            )

    return pd.DataFrame(records)


def pointing_game_accuracy(hits_df: pd.DataFrame) -> float:
    if hits_df.empty:
        raise ValueError("no annotated phrases to evaluate -- hits_df is empty")
    return float(hits_df["hit"].mean())
