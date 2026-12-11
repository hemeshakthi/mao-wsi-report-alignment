"""Reads Phase 3's pilot manifest + cached embeddings for training (System Specification Section 11 item 3:
embeddings are computed once, cached, and reused -- this dataset never invokes the frozen encoders,
only reads their precomputed output back off disk).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.representation.feature_cache import cache_path_for_slide, read_slide_cache


class CachedPairDataset(Dataset):
    def __init__(self, manifest_path: Path, cache_dir: Path, split: str):
        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"pilot manifest not found at {manifest_path}. Run "
                "src.representation.feature_extraction.build_pilot_manifest() first "
                "(see PLACEHOLDERS.md)."
            )

        manifest = pd.read_json(manifest_path, orient="records", dtype={"patient_id": str, "file_uuid": str})
        if "split" not in manifest.columns:
            raise ValueError(f"manifest at {manifest_path} has no 'split' column")
        if split not in set(manifest["split"]):
            raise ValueError(
                f"no rows with split={split!r} in manifest at {manifest_path}; "
                f"available splits: {sorted(manifest['split'].unique())}"
            )

        self.cache_dir = Path(cache_dir)
        self.rows = manifest[manifest["split"] == split].reset_index(drop=True)
        self.split = split

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.rows.iloc[idx]
        cache_path = cache_path_for_slide(self.cache_dir, row["patient_id"], row["file_uuid"])
        slide_cache = read_slide_cache(cache_path)  # fails loudly with a clear message if missing
        return {
            "patient_id": slide_cache.patient_id,
            "slide_id": slide_cache.slide_id,
            "patch_embeddings": torch.from_numpy(slide_cache.patch_embeddings),
            "phrase_embeddings": torch.from_numpy(slide_cache.phrase_embeddings),
        }


def collate_pairs(batch: List[Dict[str, object]]) -> Dict[str, list]:
    """Patch/phrase counts vary per pair, so embeddings stay as a list of variable-length
    tensors rather than being stacked into one fixed-size tensor."""
    return {
        "patient_id": [b["patient_id"] for b in batch],
        "slide_id": [b["slide_id"] for b in batch],
        "patch_embeddings": [b["patch_embeddings"] for b in batch],
        "phrase_embeddings": [b["phrase_embeddings"] for b in batch],
    }
