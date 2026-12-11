"""GET /results/* -- System Specification Section 8's results, read live from results/tables/ and
results/logs/. Always 200: each artifact carries its own "available" flag and, if missing, an
explicit message explaining why and what would produce it -- an honest way to report partial
real data (e.g. MAO's retrieval numbers exist but Baseline B's don't yet) without either
fabricating the missing piece or hiding the real numbers that DO exist behind a single
all-or-nothing error for the whole endpoint.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query

from backend.paths import RESULTS_LOGS_DIR, RESULTS_TABLES_DIR
from backend.services import results_service

router = APIRouter(prefix="/results", tags=["results"])


@router.get("/retrieval")
def get_retrieval(split: str = Query("test", description="evaluation split: 'val' or 'test'")):
    return results_service.get_retrieval_results(RESULTS_TABLES_DIR, split=split)


@router.get("/correspondence")
def get_correspondence():
    return results_service.get_correspondence_results(RESULTS_TABLES_DIR)


@router.get("/ablations")
def get_ablations():
    return results_service.get_ablation_results(RESULTS_TABLES_DIR)


@router.get("/training-diagnostics")
def get_training_diagnostics(
    run_id: Optional[str] = Query(None, description="specific run ID; defaults to the most recent MAO run"),
):
    return results_service.get_training_diagnostics(RESULTS_LOGS_DIR, run_id=run_id)
