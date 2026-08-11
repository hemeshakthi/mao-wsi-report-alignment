"""Plumbing checks for the Phase 3 orchestration pipeline (src/representation/feature_extraction.py).

These confirm the code is structurally correct and every module connects to the next one, using
small synthetic toy data -- NOT a real evaluation of Virchow2/BioClinicalBERT/real WSIs, which
this repo has no access to yet (see PLACEHOLDERS.md). WSISlide, download_wsi, and delete_wsi are
monkeypatched here specifically because they require openslide and gdc-client respectively,
neither installed in this environment; the encoders are small fakes satisfying the same call
interface as the real Virchow2Encoder/BioClinicalBERTEncoder.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.representation.feature_cache import is_slide_cached, read_slide_cache
from src.representation.feature_extraction import (
    build_pilot_manifest,
    extract_and_cache_slide,
    run_pilot_extraction,
)

TOY_ARCHITECTURE_CONFIG = {
    "vision_encoder": {
        "input": {"patch_size_px": 8, "magnification": "20x"},
        "embedding": {"cls_token_dim": 1280, "mean_pooled_patch_tokens_dim": 1280, "output_dim": 2560},
    }
}


def _half_tissue_image(size: int = 32) -> np.ndarray:
    # Textured (checkerboard), not flat -- a flat-color patch has zero Laplacian variance and
    # the real blur filter (src/data/patch_filtering.py) correctly rejects it. Values are chosen
    # to stay clear of the fold filter's dark-fraction threshold too (grayscale > 0.2 everywhere).
    board = np.indices((size, size)).sum(axis=0) % 2
    tissue = np.where(board == 1, 90, 70).astype(np.uint8)
    background = np.where(board == 1, 250, 230).astype(np.uint8)
    img = np.repeat(background[:, :, None], 3, axis=2)
    left_half = size // 2
    img[:, :left_half] = np.repeat(tissue[:, :left_half, None], 3, axis=2)
    return img


class FakeSlideForFeatureExtraction:
    """Mimics WSISlide's public surface + context manager; ignores the given path entirely and
    always serves a small synthetic half-tissue image, since no real .svs file exists here."""

    def __init__(self, path):
        self.path = path
        self._image = Image.fromarray(_half_tissue_image(32), mode="RGB")
        self.level_dimensions = [(32, 32)]
        self.level_downsamples = [1.0]
        self.objective_power = 20.0

    def get_thumbnail(self, size):
        img = self._image.copy()
        img.thumbnail(size, Image.LANCZOS)
        return img

    def read_region(self, location, level, size):
        x, y = location
        w, h = size
        return self._image.crop((x, y, x + w, y + h))

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class FakeVisionEncoder:
    def get_transform(self):
        return lambda pil_image: torch.zeros(3, 8, 8)

    def __call__(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return torch.randn(pixel_values.shape[0], 2560)


class FakeTextEncoder:
    def encode_texts(self, texts, device=None):
        return torch.randn(len(texts), 768)


class TestBuildPilotManifest:
    def _write_sample_sheet(self, tmp_path, rows):
        path = tmp_path / "gdc_sample_sheet.tsv"
        pd.DataFrame(rows, columns=["File ID", "File Name", "Case ID"]).to_csv(path, sep="\t", index=False)
        return path

    def _write_reports_dir(self, tmp_path, patient_ids):
        reports_dir = tmp_path / "reports"
        reports_dir.mkdir()
        for pid in patient_ids:
            (reports_dir / f"{pid}.txt").write_text(
                "The margins were clear. No residual tumor was identified.", encoding="utf-8"
            )
        return reports_dir

    def test_missing_sample_sheet_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="GDC sample sheet"):
            build_pilot_manifest(tmp_path / "missing.tsv", tmp_path)

    def test_missing_reports_raises(self, tmp_path):
        sample_sheet = self._write_sample_sheet(tmp_path, [("uuid-1", "a.svs", "TCGA-XX-0001")])
        with pytest.raises(FileNotFoundError, match="reports path not found"):
            build_pilot_manifest(sample_sheet, tmp_path / "missing_reports")

    def test_sample_sheet_missing_columns_raises(self, tmp_path):
        path = tmp_path / "bad_sheet.tsv"
        pd.DataFrame({"wrong_col": [1, 2]}).to_csv(path, sep="\t", index=False)
        reports_dir = self._write_reports_dir(tmp_path, ["TCGA-XX-0001"])
        with pytest.raises(ValueError, match="missing expected column"):
            build_pilot_manifest(path, reports_dir)

    def test_builds_patient_level_split_manifest(self, tmp_path):
        patient_ids = [f"TCGA-XX-{i:04d}" for i in range(20)]
        rows = [(f"uuid-{i}", f"slide-{i}.svs", pid) for i, pid in enumerate(patient_ids)]
        sample_sheet = self._write_sample_sheet(tmp_path, rows)
        reports_dir = self._write_reports_dir(tmp_path, patient_ids)

        manifest = build_pilot_manifest(sample_sheet, reports_dir, seed=0)

        assert set(manifest.columns) >= {"patient_id", "file_uuid", "wsi_filename", "report_text", "split"}
        assert len(manifest) == 20
        assert set(manifest["split"]) <= {"train", "val", "test"}
        # every patient appears in exactly one split
        split_by_patient = manifest.groupby("patient_id")["split"].nunique()
        assert (split_by_patient == 1).all()

    def test_no_overlap_between_sample_sheet_and_reports_raises(self, tmp_path):
        sample_sheet = self._write_sample_sheet(tmp_path, [("uuid-1", "a.svs", "TCGA-XX-0001")])
        reports_dir = self._write_reports_dir(tmp_path, ["TCGA-YY-9999"])  # disjoint patient
        with pytest.raises(ValueError, match="no patient_id overlap"):
            build_pilot_manifest(sample_sheet, reports_dir)

    def test_reports_as_single_csv_also_works(self, tmp_path):
        patient_ids = [f"TCGA-XX-{i:04d}" for i in range(6)]
        rows = [(f"uuid-{i}", f"slide-{i}.svs", pid) for i, pid in enumerate(patient_ids)]
        sample_sheet = self._write_sample_sheet(tmp_path, rows)

        reports_csv = tmp_path / "reports.csv"
        pd.DataFrame({"patient_id": patient_ids, "report_text": ["Clear margins."] * 6}).to_csv(
            reports_csv, index=False
        )

        manifest = build_pilot_manifest(sample_sheet, reports_csv, seed=1)
        assert len(manifest) == 6


class TestExtractAndCacheSlidePlumbing:
    @patch("src.representation.feature_extraction.WSISlide", new=FakeSlideForFeatureExtraction)
    @patch("src.representation.feature_extraction.download_wsi")
    @patch("src.representation.feature_extraction.delete_wsi")
    def test_full_pipeline_produces_a_readable_cache(self, mock_delete_wsi, mock_download_wsi, tmp_path):
        mock_download_wsi.return_value = Path("/fake/download/dir/slide.svs")

        cache_path = extract_and_cache_slide(
            file_uuid="fake-uuid-1",
            patient_id="TCGA-XX-0001",
            report_text="The margins were clear. No residual tumor was identified.",
            vision_encoder=FakeVisionEncoder(),
            text_encoder=FakeTextEncoder(),
            cache_dir=tmp_path / "cache",
            raw_wsi_dir=tmp_path / "raw",
            architecture_config=TOY_ARCHITECTURE_CONFIG,
            min_tissue_fraction=0.1,
        )

        assert cache_path.exists()
        slide_cache = read_slide_cache(cache_path)
        assert slide_cache.patch_embeddings.shape[1] == 2560
        assert slide_cache.patch_embeddings.shape[0] > 0
        assert slide_cache.phrase_embeddings.shape == (2, 768)
        assert slide_cache.phrase_texts == ["The margins were clear.", "No residual tumor was identified."]
        mock_download_wsi.assert_called_once()
        mock_delete_wsi.assert_called_once()  # raw slide cleanup always runs

    @patch("src.representation.feature_extraction.WSISlide", new=FakeSlideForFeatureExtraction)
    @patch("src.representation.feature_extraction.download_wsi")
    @patch("src.representation.feature_extraction.delete_wsi")
    def test_raw_slide_deleted_even_if_encoding_fails(self, mock_delete_wsi, mock_download_wsi, tmp_path):
        mock_download_wsi.return_value = Path("/fake/download/dir/slide.svs")

        with pytest.raises(RuntimeError, match="no sentences"):
            extract_and_cache_slide(
                file_uuid="fake-uuid-2",
                patient_id="TCGA-XX-0002",
                report_text="   ",  # cleans to empty -> no sentences -> should raise
                vision_encoder=FakeVisionEncoder(),
                text_encoder=FakeTextEncoder(),
                cache_dir=tmp_path / "cache",
                raw_wsi_dir=tmp_path / "raw",
                architecture_config=TOY_ARCHITECTURE_CONFIG,
                min_tissue_fraction=0.1,
            )

        mock_delete_wsi.assert_called_once()  # cleanup still happens on failure (finally block)


class TestRunPilotExtraction:
    def _manifest(self, n=3):
        return pd.DataFrame(
            {
                "file_uuid": [f"uuid-{i}" for i in range(n)],
                "patient_id": [f"TCGA-XX-{i:04d}" for i in range(n)],
                "report_text": ["The margins were clear. No residual tumor was identified."] * n,
            }
        )

    @patch("src.representation.feature_extraction.WSISlide", new=FakeSlideForFeatureExtraction)
    @patch("src.representation.feature_extraction.download_wsi")
    @patch("src.representation.feature_extraction.delete_wsi")
    def test_processes_every_row_and_caches_all(self, mock_delete_wsi, mock_download_wsi, tmp_path):
        mock_download_wsi.return_value = Path("/fake/download/dir/slide.svs")
        manifest = self._manifest(3)

        results = run_pilot_extraction(
            manifest, FakeVisionEncoder(), FakeTextEncoder(),
            cache_dir=tmp_path / "cache", raw_wsi_dir=tmp_path / "raw",
            architecture_config=TOY_ARCHITECTURE_CONFIG, min_tissue_fraction=0.1,
        )

        assert len(results) == 3
        assert (results["status"] == "cached").all()
        for uuid in manifest["file_uuid"]:
            assert is_slide_cached(tmp_path / "cache", uuid)

    @patch("src.representation.feature_extraction.WSISlide", new=FakeSlideForFeatureExtraction)
    @patch("src.representation.feature_extraction.download_wsi")
    @patch("src.representation.feature_extraction.delete_wsi")
    def test_skips_already_cached_slides(self, mock_delete_wsi, mock_download_wsi, tmp_path):
        mock_download_wsi.return_value = Path("/fake/download/dir/slide.svs")
        manifest = self._manifest(2)
        cache_dir = tmp_path / "cache"

        run_pilot_extraction(
            manifest.iloc[[0]], FakeVisionEncoder(), FakeTextEncoder(),
            cache_dir=cache_dir, raw_wsi_dir=tmp_path / "raw",
            architecture_config=TOY_ARCHITECTURE_CONFIG, min_tissue_fraction=0.1,
        )
        calls_after_first_run = mock_download_wsi.call_count

        results = run_pilot_extraction(
            manifest, FakeVisionEncoder(), FakeTextEncoder(),
            cache_dir=cache_dir, raw_wsi_dir=tmp_path / "raw",
            architecture_config=TOY_ARCHITECTURE_CONFIG, min_tissue_fraction=0.1,
        )

        assert results.set_index("file_uuid").loc["uuid-0", "status"] == "already_cached"
        assert results.set_index("file_uuid").loc["uuid-1", "status"] == "cached"
        # uuid-0 must not have been downloaded again on the second run
        assert mock_download_wsi.call_count == calls_after_first_run + 1

    @patch("src.representation.feature_extraction.WSISlide", new=FakeSlideForFeatureExtraction)
    @patch("src.representation.feature_extraction.download_wsi")
    @patch("src.representation.feature_extraction.delete_wsi")
    def test_one_failure_does_not_abort_the_rest(self, mock_delete_wsi, mock_download_wsi, tmp_path):
        mock_download_wsi.return_value = Path("/fake/download/dir/slide.svs")
        manifest = self._manifest(3)
        manifest.loc[1, "report_text"] = "   "  # will fail: no sentences

        results = run_pilot_extraction(
            manifest, FakeVisionEncoder(), FakeTextEncoder(),
            cache_dir=tmp_path / "cache", raw_wsi_dir=tmp_path / "raw",
            architecture_config=TOY_ARCHITECTURE_CONFIG, min_tissue_fraction=0.1,
        )

        statuses = results.set_index("file_uuid")["status"]
        assert statuses["uuid-0"] == "cached"
        assert statuses["uuid-1"] == "failed"
        assert statuses["uuid-2"] == "cached"
