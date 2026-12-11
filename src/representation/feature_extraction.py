"""Feature extraction pipeline (System Specification Section 7 Stage B, Section 10, Section 11 item 3):
run both frozen encoders ONCE over the pilot dataset, not per training step.

Two entrypoints:
  - build_pilot_manifest(): composes Phase 1's linking/splitting (src/data/) against real GDC and
    TCGA-Reports listings into one patient-level-split manifest DataFrame.
  - run_pilot_extraction(): iterates that manifest, and for each row runs
    extract_and_cache_slide()'s download -> patch -> filter -> encode -> cache -> delete-raw-slide
    loop (System Specification Section 10's precaution: exactly one WSI on disk at a time).

CALIBRATION NOTE (be aware of this before trusting build_pilot_manifest's output at scale): the
exact column layout of a GDC Sample Sheet export and the exact distribution format of TCGA-Reports
(Kefeli et al., Mendeley) are assumed here based on general knowledge of those sources, not
verified against a live downloaded copy of either (neither exists locally in this session -- see
PLACEHOLDERS.md). Both loaders fail with a clear, specific error identifying exactly what was
expected vs. found if the assumption is wrong, rather than silently mis-parsing; if that happens
on the first real Kaggle run, fix the parsing here, not by loosening the check.
"""

from __future__ import annotations
import queue
import threading

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from src.data.patch_extraction import extract_patches_from_slide
from src.data.patch_filtering import PatchFilterConfig, filter_patch
from src.data.report_parsing import clean_report_text
from src.data.sentence_segmentation import split_sentences
from src.data.splitting import assert_no_patient_leakage, patient_level_split
from src.data.wsi_reader import WSISlide
from src.representation.feature_cache import SlideCache, is_slide_cached, write_slide_cache
from src.representation.gdc_download import delete_wsi, download_wsi
from src.representation.text_encoder import BioClinicalBERTEncoder
from src.representation.vision_encoder import Virchow2Encoder
from src.utils.config import load_config

_REQUIRED_SAMPLE_SHEET_COLUMNS = {"File ID", "File Name", "Case ID"}


def _load_reports(reports_path: Path) -> pd.DataFrame:
    """Returns a DataFrame[patient_id, report_text]. Accepts either a directory of one .txt file
    per case (named {patient_id}.txt) or a single CSV with recognizable ID/text columns -- see
    the module CALIBRATION NOTE above."""
    reports_path = Path(reports_path)
    if not reports_path.exists():
        raise FileNotFoundError(
            f"reports path not found: {reports_path}. TCGA-Reports (System Specification Section 10) must be "
            "downloaded from Mendeley Data (data.mendeley.com/datasets/hyg5xkznpx/1) first. "
            "See PLACEHOLDERS.md."
        )

    if reports_path.is_dir():
        records = [
            {"patient_id": txt_file.stem, "report_text": txt_file.read_text(encoding="utf-8", errors="replace")}
            for txt_file in sorted(reports_path.glob("*.txt"))
        ]
        if not records:
            raise FileNotFoundError(f"no .txt report files found in directory {reports_path}")
        return pd.DataFrame(records)

    df = pd.read_csv(reports_path)
    id_cols = [c for c in df.columns if c.lower() in ("patient_id", "case_id", "patientid", "caseid")]
    text_cols = [c for c in df.columns if c.lower() in ("report_text", "text", "report")]
    if not id_cols or not text_cols:
        raise ValueError(
            f"could not find a patient-ID column and a report-text column in {reports_path}; "
            f"found columns {list(df.columns)}. See this module's CALIBRATION NOTE -- the exact "
            "TCGA-Reports distribution format hasn't been verified against a real download yet."
        )
    return df.rename(columns={id_cols[0]: "patient_id", text_cols[0]: "report_text"})[["patient_id", "report_text"]]


def build_pilot_manifest(
    gdc_sample_sheet_path: Path,
    reports_path: Path,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Join a GDC Sample Sheet (WSI file UUIDs -> Case IDs) with TCGA-Reports text, patient-level
    split the result (System Specification Section 11 item 2), and verify no leakage. Returns a DataFrame
    with columns: patient_id, file_uuid, wsi_filename, report_text, split.
    """
    gdc_sample_sheet_path = Path(gdc_sample_sheet_path)
    if not gdc_sample_sheet_path.exists():
        raise FileNotFoundError(
            f"GDC sample sheet not found at {gdc_sample_sheet_path}. Export it from the GDC Data "
            "Portal (build a cart for the pilot cohort -- System Specification Section 6: 2-3 cancer types, "
            "breast/lung/colon are reasonable candidates -- then download its Sample Sheet, "
            "distinct from the file manifest used for gdc-client). See PLACEHOLDERS.md."
        )
    sample_sheet = pd.read_csv(gdc_sample_sheet_path, sep="\t")
    missing_cols = _REQUIRED_SAMPLE_SHEET_COLUMNS - set(sample_sheet.columns)
    if missing_cols:
        raise ValueError(
            f"GDC sample sheet at {gdc_sample_sheet_path} is missing expected column(s) "
            f"{missing_cols} -- found columns: {list(sample_sheet.columns)}. This assumes the "
            "standard GDC Sample Sheet export format; if GDC's export format has changed, update "
            "_REQUIRED_SAMPLE_SHEET_COLUMNS and the column access below."
        )

    wsi_df = sample_sheet.rename(
        columns={"File ID": "file_uuid", "File Name": "wsi_filename", "Case ID": "patient_id"}
    )[["file_uuid", "wsi_filename", "patient_id"]]

    reports_df = _load_reports(reports_path)

    merged = wsi_df.merge(reports_df, on="patient_id", how="inner")
    if merged.empty:
        raise ValueError(
            f"no patient_id overlap between the GDC sample sheet ({len(wsi_df)} slides, "
            f"{wsi_df['patient_id'].nunique()} patients) and the reports ({len(reports_df)} "
            "reports) -- check that both cover the same cohort."
        )

    records = merged.to_dict("records")
    split_result = patient_level_split(
        records, patient_id_fn=lambda r: r["patient_id"],
        train_frac=train_frac, val_frac=val_frac, test_frac=test_frac, seed=seed,
    )
    assert_no_patient_leakage(
        split_result.train, split_result.val, split_result.test,
        patient_id_fn=lambda r: r["patient_id"],
        group_names=["train", "val", "test"],
    )

    for split_name, group in (("train", split_result.train), ("val", split_result.val), ("test", split_result.test)):
        for r in group:
            r["split"] = split_name

    return pd.DataFrame(split_result.train + split_result.val + split_result.test)


def _process_downloaded_slide(
    svs_path: Path,
    file_uuid: str,
    patient_id: str,
    report_text: str,
    vision_encoder: Virchow2Encoder,
    text_encoder: BioClinicalBERTEncoder,
    cache_dir: Path,
    architecture_config: Optional[dict] = None,
    patch_filter_config: Optional[PatchFilterConfig] = None,
    device: str = "cpu",
    encode_batch_size: int = 32,
    min_tissue_fraction: float = 0.5,
) -> Path:
    if architecture_config is None:
        architecture_config = load_config("architecture")
    vision_cfg = architecture_config["vision_encoder"]
    patch_size_px = int(vision_cfg["input"]["patch_size_px"])
    magnification = float(str(vision_cfg["input"]["magnification"]).rstrip("xX"))

    with WSISlide(svs_path) as slide:
        objective_power = slide.objective_power
        raw_patches = list(
            extract_patches_from_slide(
                slide, objective_power=objective_power, target_magnification=magnification,
                patch_size_px=patch_size_px, min_tissue_fraction=min_tissue_fraction,
            )
        )

    if not raw_patches:
        raise RuntimeError(f"tissue detection found no candidate patches for file UUID {file_uuid}")

    filter_config = patch_filter_config or PatchFilterConfig()
    kept_patches = [p for p in raw_patches if filter_patch(np.asarray(p.image), filter_config).keep]
    if not kept_patches:
        raise RuntimeError(
            f"all {len(raw_patches)} candidate patches were rejected by patch filtering "
            f"(blur/pen-mark/fold, System Specification Section 11 item 1) for file UUID {file_uuid}"
        )

    transform = vision_encoder.get_transform()
    patch_embedding_batches = []
    for start in range(0, len(kept_patches), encode_batch_size):
        batch = kept_patches[start : start + encode_batch_size]
        pixel_values = torch.stack([transform(p.image) for p in batch]).to(device)
        patch_embedding_batches.append(vision_encoder(pixel_values).cpu().numpy())
    patch_embeddings = np.concatenate(patch_embedding_batches, axis=0)
    patch_coordinates = np.array([[p.x, p.y] for p in kept_patches], dtype=np.int32)

    sentences = split_sentences(clean_report_text(report_text))
    if not sentences:
        raise RuntimeError(f"report for patient {patient_id} (file UUID {file_uuid}) produced no sentences")
    phrase_embeddings = text_encoder.encode_texts(sentences, device=device).cpu().numpy()

    slide_cache = SlideCache(
        patient_id=patient_id,
        slide_id=file_uuid,
        report_id=patient_id,
        patch_embeddings=patch_embeddings,
        patch_coordinates=patch_coordinates,
        phrase_embeddings=phrase_embeddings,
        phrase_texts=sentences,
        objective_power=objective_power,
    )
    return write_slide_cache(cache_dir, slide_cache)


def extract_and_cache_slide(
    file_uuid: str,
    patient_id: str,
    report_text: str,
    vision_encoder: Virchow2Encoder,
    text_encoder: BioClinicalBERTEncoder,
    cache_dir: Path,
    raw_wsi_dir: Path,
    architecture_config: Optional[dict] = None,
    patch_filter_config: Optional[PatchFilterConfig] = None,
    device: str = "cpu",
    encode_batch_size: int = 32,
    min_tissue_fraction: float = 0.5,
) -> Path:
    """One full WSI's worth of System Specification Section 10's workflow: download -> patch -> filter ->
    encode -> cache -> delete raw slide. Exactly one .svs file exists on disk at any time within
    this function (deleted in a `finally` block so a mid-pipeline failure never leaves it behind).
    """
    svs_path = download_wsi(file_uuid, raw_wsi_dir)
    try:
        return _process_downloaded_slide(
            svs_path, file_uuid, patient_id, report_text, vision_encoder, text_encoder,
            cache_dir, architecture_config, patch_filter_config, device, encode_batch_size, min_tissue_fraction
        )
    finally:
        delete_wsi(svs_path)


def run_pilot_extraction(
    manifest: pd.DataFrame,
    vision_encoder: Virchow2Encoder,
    text_encoder: BioClinicalBERTEncoder,
    cache_dir: Path,
    raw_wsi_dir: Path,
    **extract_kwargs,
) -> pd.DataFrame:
    """Iterate `manifest` (from build_pilot_manifest), skipping already-cached slides (resumable
    across interrupted runs). One row's failure does not abort the rest of the pilot -- each
    outcome is recorded in the returned DataFrame instead of raised, so a single corrupt slide or
    transient download error doesn't lose progress on the remaining hundreds of slides.
    
    Implements a producer-consumer overlap: WSI N+1 is downloaded in a background thread while WSI N
    is encoded on the main thread (GPU bound), strictly limiting max on-disk raw SV files to two.
    """
    results = []
    q = queue.Queue(maxsize=1)
    
    def download_worker():
        for _, row in manifest.iterrows():
            file_uuid = row["file_uuid"]
            if is_slide_cached(cache_dir, file_uuid):
                q.put((row, None, None))
                continue
            
            try:
                svs_path = download_wsi(file_uuid, raw_wsi_dir)
                q.put((row, svs_path, None))
            except Exception as e:
                q.put((row, None, e))
        q.put(None)
        
    t = threading.Thread(target=download_worker, daemon=True)
    t.start()

    while True:
        item = q.get()
        if item is None:
            break
            
        row, svs_path, download_err = item
        file_uuid = row["file_uuid"]
        
        if download_err is not None:
            results.append({"file_uuid": file_uuid, "patient_id": row["patient_id"], "status": "failed", "error": f"Download failed: {download_err}"})
            continue
            
        if svs_path is None:
            results.append({"file_uuid": file_uuid, "patient_id": row["patient_id"], "status": "already_cached"})
            continue
            
        try:
            path = _process_downloaded_slide(
                svs_path=svs_path,
                file_uuid=file_uuid,
                patient_id=row["patient_id"],
                report_text=row["report_text"],
                vision_encoder=vision_encoder,
                text_encoder=text_encoder,
                cache_dir=cache_dir,
                **extract_kwargs,
            )
            results.append({"file_uuid": file_uuid, "patient_id": row["patient_id"], "status": "cached", "path": str(path)})
        except Exception as exc:
            results.append({"file_uuid": file_uuid, "patient_id": row["patient_id"], "status": "failed", "error": str(exc)})
        finally:
            delete_wsi(svs_path)

    return pd.DataFrame(results)
