import numpy as np
import pandas as pd
import pytest
import torch

from src.learning.dataset import CachedPairDataset, collate_pairs
from src.representation.feature_cache import SlideCache, write_slide_cache


def _write_toy_cache(cache_dir, patient_id, file_uuid, n_patches=4, n_phrases=2):
    rng = np.random.default_rng(0)
    slide = SlideCache(
        patient_id=patient_id,
        slide_id=file_uuid,
        report_id=patient_id,
        patch_embeddings=rng.standard_normal((n_patches, 2560)).astype(np.float32),
        patch_coordinates=rng.integers(0, 1000, size=(n_patches, 2)).astype(np.int32),
        phrase_embeddings=rng.standard_normal((n_phrases, 768)).astype(np.float32),
        phrase_texts=[f"sentence {i}" for i in range(n_phrases)],
        objective_power=40.0,
    )
    write_slide_cache(cache_dir, slide)


def _write_manifest(tmp_path, rows):
    path = tmp_path / "manifest.json"
    pd.DataFrame(rows).to_json(path, orient="records", indent=2)
    return path


class TestCachedPairDataset:
    def test_missing_manifest_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="pilot manifest"):
            CachedPairDataset(tmp_path / "missing.json", tmp_path / "cache", split="train")

    def test_missing_split_column_raises(self, tmp_path):
        manifest_path = tmp_path / "manifest.json"
        pd.DataFrame({"patient_id": ["p1"], "file_uuid": ["u1"]}).to_json(manifest_path, orient="records")
        with pytest.raises(ValueError, match="split"):
            CachedPairDataset(manifest_path, tmp_path / "cache", split="train")

    def test_unknown_split_raises(self, tmp_path):
        manifest_path = _write_manifest(
            tmp_path, [{"patient_id": "p1", "file_uuid": "u1", "split": "train"}]
        )
        with pytest.raises(ValueError, match="test"):
            CachedPairDataset(manifest_path, tmp_path / "cache", split="test")

    def test_filters_to_requested_split(self, tmp_path):
        cache_dir = tmp_path / "cache"
        for i in range(3):
            _write_toy_cache(cache_dir, f"TCGA-XX-{i:04d}", f"uuid-{i}")
        rows = [
            {"patient_id": "TCGA-XX-0000", "file_uuid": "uuid-0", "split": "train"},
            {"patient_id": "TCGA-XX-0001", "file_uuid": "uuid-1", "split": "train"},
            {"patient_id": "TCGA-XX-0002", "file_uuid": "uuid-2", "split": "val"},
        ]
        manifest_path = _write_manifest(tmp_path, rows)

        train_dataset = CachedPairDataset(manifest_path, cache_dir, split="train")
        val_dataset = CachedPairDataset(manifest_path, cache_dir, split="val")

        assert len(train_dataset) == 2
        assert len(val_dataset) == 1

    def test_getitem_returns_correct_shapes(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_cache(cache_dir, "TCGA-XX-0000", "uuid-0", n_patches=7, n_phrases=3)
        manifest_path = _write_manifest(
            tmp_path, [{"patient_id": "TCGA-XX-0000", "file_uuid": "uuid-0", "split": "train"}]
        )
        dataset = CachedPairDataset(manifest_path, cache_dir, split="train")
        item = dataset[0]
        assert item["patch_embeddings"].shape == (7, 2560)
        assert item["phrase_embeddings"].shape == (3, 768)
        assert isinstance(item["patch_embeddings"], torch.Tensor)
        assert item["patient_id"] == "TCGA-XX-0000"

    def test_getitem_missing_cache_file_raises(self, tmp_path):
        manifest_path = _write_manifest(
            tmp_path, [{"patient_id": "TCGA-XX-0000", "file_uuid": "uuid-missing", "split": "train"}]
        )
        dataset = CachedPairDataset(manifest_path, tmp_path / "cache", split="train")
        with pytest.raises(FileNotFoundError, match="Run the Phase 3"):
            dataset[0]


class TestCollatePairs:
    def test_collates_into_lists_not_stacked_tensors(self):
        batch = [
            {"patient_id": "p1", "slide_id": "s1", "patch_embeddings": torch.randn(5, 2560), "phrase_embeddings": torch.randn(2, 768)},
            {"patient_id": "p2", "slide_id": "s2", "patch_embeddings": torch.randn(9, 2560), "phrase_embeddings": torch.randn(4, 768)},
        ]
        collated = collate_pairs(batch)
        assert collated["patient_id"] == ["p1", "p2"]
        assert len(collated["patch_embeddings"]) == 2
        assert collated["patch_embeddings"][0].shape == (5, 2560)
        assert collated["patch_embeddings"][1].shape == (9, 2560)
