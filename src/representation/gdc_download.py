"""GDC Data Transfer Tool wrapper (System Specification Section 10): fetch exactly one WSI at a time.

The GDC Data Transfer Tool ("gdc-client") is a separate binary, not a pip package -- it is not
and cannot be installed as part of this project's Python dependencies. This module shells out to
it and fails loudly with clear setup instructions if it isn't on PATH, rather than silently
skipping the download or fabricating a substitute file.

Per System Specification Section 10's PRECAUTION (raw .svs files are hundreds of MB to a few GB each; never
bulk-download the pilot set): this module downloads and deletes ONE slide at a time. Bulk/batch
download is deliberately not exposed here.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def download_wsi(file_uuid: str, destination_dir: Path, gdc_client_path: str = "gdc-client") -> Path:
    """Download a single WSI by its GDC file UUID. Returns the path to the downloaded .svs file."""
    if shutil.which(gdc_client_path) is None:
        raise FileNotFoundError(
            f"'{gdc_client_path}' not found on PATH. The GDC Data Transfer Tool is a separate "
            "binary (not pip-installable): download it from "
            "https://gdc.cancer.gov/access-data/gdc-data-transfer-tool and ensure it is on PATH "
            "(add an install step to notebooks/kaggle_entrypoint.ipynb's setup cell on Kaggle). "
            "System Specification Section 10."
        )

    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        [gdc_client_path, "download", file_uuid, "-d", str(destination_dir)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"gdc-client download failed for file UUID {file_uuid} (exit code {result.returncode}). "
            f"stderr: {result.stderr.strip()}"
        )

    slide_dir = destination_dir / file_uuid
    svs_files = sorted(slide_dir.glob("*.svs")) if slide_dir.is_dir() else []
    if not svs_files:
        raise FileNotFoundError(
            f"gdc-client reported success for {file_uuid} but no .svs file was found in {slide_dir} "
            "-- the tool's output layout may have changed; inspect the directory manually."
        )
    if len(svs_files) > 1:
        raise RuntimeError(
            f"expected exactly one .svs file in {slide_dir}, found {len(svs_files)}: {svs_files}"
        )
    return svs_files[0]


def delete_wsi(svs_path: Path) -> None:
    """Delete a raw slide after its embedding has been cached -- System Specification Section 10: raw slides
    are not the persistent artifact, embeddings are."""
    svs_path = Path(svs_path)
    if svs_path.exists():
        svs_path.unlink()
    try:
        svs_path.parent.rmdir()  # remove the now-empty gdc-client download dir, if empty
    except OSError:
        pass  # not empty, or already gone -- not this function's job to force-clean
