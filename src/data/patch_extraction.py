"""Patch extraction: exactly patch_size_px x patch_size_px at a single target magnification
(System Specification Section 4: 224x224 @ 20x, single scale; Section 7 Stage A).

extract_patches_from_slide takes any SlideLike (wsi_reader.SlideLike) -- a real WSISlide in
production, or a small synthetic fake in tests -- so the full extraction algorithm (level
selection, tissue masking, grid generation, region reads, exact-size resizing) is unit-tested
without real slides or the openslide library.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from PIL import Image

from src.data.tissue_detection import generate_patch_grid, otsu_tissue_mask
from src.data.wsi_reader import SlideLike, select_extraction_level


@dataclass(frozen=True)
class ExtractedPatch:
    x: int  # level-0 pixel coordinate, top-left
    y: int
    image: Image.Image  # exactly patch_size_px x patch_size_px, RGB


def extract_patches_from_slide(
    slide: SlideLike,
    objective_power: float,
    target_magnification: float,
    patch_size_px: int,
    min_tissue_fraction: float = 0.5,
    thumbnail_max_dim: int = 2000,
) -> Iterator[ExtractedPatch]:
    """Yield tissue-containing patches at exactly patch_size_px x patch_size_px, target_magnification x."""
    level0_dimensions = tuple(slide.level_dimensions[0])
    selection = select_extraction_level(
        level_downsamples=slide.level_downsamples,
        objective_power=objective_power,
        target_magnification=target_magnification,
        patch_size_px=patch_size_px,
    )

    thumbnail = slide.get_thumbnail((thumbnail_max_dim, thumbnail_max_dim))
    thumbnail_arr = np.asarray(thumbnail.convert("RGB"))
    tissue_mask = otsu_tissue_mask(thumbnail_arr)

    mask_downsample = level0_dimensions[0] / thumbnail_arr.shape[1]
    patch_size_level0 = patch_size_px * selection.target_downsample

    coords = generate_patch_grid(
        tissue_mask=tissue_mask,
        mask_downsample=mask_downsample,
        level0_dimensions=level0_dimensions,
        patch_size_level0=patch_size_level0,
        min_tissue_fraction=min_tissue_fraction,
    )

    region_size = (selection.region_size_at_level, selection.region_size_at_level)
    for x, y in coords:
        region = slide.read_region((x, y), selection.level, region_size)
        region = region.convert("RGB")
        if selection.needs_resize:
            region = region.resize((patch_size_px, patch_size_px), Image.LANCZOS)
        yield ExtractedPatch(x=x, y=y, image=region)
