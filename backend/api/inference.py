"""POST /inference/coupling -- runs REAL, live MAO inference (System Specification Section 3.7's forward
pass) against a real trained checkpoint and real cached embeddings. Never returns a precomputed
or cached image/result: every call recomputes pi* from scratch. Unlike GET /results/*, this is a
single atomic compute operation, so it uses ordinary HTTP error codes (404/400) rather than an
"available" envelope -- there's no meaningful "partial" version of one inference call.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from backend.paths import DATA_CACHE_DIR, RESULTS_LOGS_DIR
from backend.services import inference_service

router = APIRouter(prefix="/inference", tags=["inference"])


class CouplingInferenceRequest(BaseModel):
    patient_id: str
    file_uuid: str
    phrase_index: int
    run_id: Optional[str] = None


class BaselineAttentionRequest(BaseModel):
    patient_id: str
    file_uuid: str
    run_id: Optional[str] = None


@router.post("/coupling")
def post_coupling_inference(request: CouplingInferenceRequest):
    try:
        return inference_service.run_coupling_inference(
            RESULTS_LOGS_DIR, DATA_CACHE_DIR,
            request.patient_id, request.file_uuid, request.phrase_index, run_id=request.run_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/available-pairs")
def get_available_pairs():
    return inference_service.list_available_pairs(DATA_CACHE_DIR)


@router.get("/phrases")
def get_phrases(patient_id: str = Query(...), file_uuid: str = Query(...)):
    try:
        return inference_service.list_phrases_for_pair(DATA_CACHE_DIR, patient_id, file_uuid)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/baseline-attention")
def post_baseline_attention_inference(request: BaselineAttentionRequest):
    try:
        return inference_service.run_baseline_attention_inference(
            RESULTS_LOGS_DIR, DATA_CACHE_DIR,
            request.patient_id, request.file_uuid, run_id=request.run_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
