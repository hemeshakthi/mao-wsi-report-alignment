"""Tissue detection via Otsu thresholding, and mapping the resulting mask to a patch grid
(System Specification Section 7, Stage A)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy import ndimage
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu


def otsu_threshold(gray: np.ndarray) -> float:
    """Thin wrapper around skimage's Otsu threshold, defensive against degenerate input.

    threshold_otsu raises on a constant image (undefined threshold); such an image is either
    all background or all tissue, so callers should treat this specially rather than crash a
    whole-slide pipeline over one flat thumbnail region.
    """
    if gray.size == 0:
        raise ValueError("cannot threshold an empty array")
    if np.unique(gray).size <= 1:
        raise ValueError("image is constant; Otsu threshold is undefined")
    return float(threshold_otsu(gray))


def otsu_tissue_mask(image_rgb: np.ndarray, morph_cleanup: bool = True) -> np.ndarray:
    """Boolean tissue mask from an RGB thumbnail via Otsu thresholding on grayscale intensity.

    Tissue (H&E-stained) is darker than the bright white glass/background, so pixels below the
    Otsu threshold are tissue. A constant-intensity image (e.g. an all-white synthetic thumbnail
    with no tissue) is treated as "no tissue" rather than raising, since that's a legitimate
    slide-processing outcome (an empty field of view), not a bug.

    morph_cleanup removes small speckle noise and fills small holes via binary opening/closing --
    standard practice so the patch grid isn't dominated by singleton noisy pixels.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 RGB array, got shape {image_rgb.shape}")

    gray = rgb2gray(image_rgb.astype(np.float64) / 255.0 if image_rgb.dtype != np.float64 else image_rgb)

    if np.unique(gray).size <= 1:
        return np.zeros(gray.shape, dtype=bool)

    threshold = otsu_threshold(gray)
    mask = gray < threshold

    if morph_cleanup:
        structure = np.ones((3, 3), dtype=bool)
        mask = ndimage.binary_opening(mask, structure=structure)
        mask = ndimage.binary_closing(mask, structure=structure)

    return mask


def generate_patch_grid(
    tissue_mask: np.ndarray,
    mask_downsample: float,
    level0_dimensions: Tuple[int, int],
    patch_size_level0: float,
    min_tissue_fraction: float = 0.5,
) -> List[Tuple[int, int]]:
    """Non-overlapping grid of level-0 top-left patch coordinates covering the tissue mask.

    tissue_mask is a boolean array over a thumbnail whose pixels each represent
    `mask_downsample` level-0 pixels. A candidate patch (patch_size_level0 x patch_size_level0
    in level-0 pixels) is kept only if the tissue fraction of its corresponding mask region is
    >= min_tissue_fraction, so patches that are mostly background/glass are dropped before any
    expensive full-resolution read.
    """
    if tissue_mask.ndim != 2:
        raise ValueError(f"tissue_mask must be 2D, got shape {tissue_mask.shape}")
    if mask_downsample <= 0:
        raise ValueError(f"mask_downsample must be positive, got {mask_downsample}")
    if patch_size_level0 <= 0:
        raise ValueError(f"patch_size_level0 must be positive, got {patch_size_level0}")
    if not (0.0 <= min_tissue_fraction <= 1.0):
        raise ValueError(f"min_tissue_fraction must be in [0, 1], got {min_tissue_fraction}")

    level0_width, level0_height = level0_dimensions
    mask_height, mask_width = tissue_mask.shape

    patch_size_mask = patch_size_level0 / mask_downsample
    if patch_size_mask <= 0:
        return []

    coords: List[Tuple[int, int]] = []
    y0 = 0.0
    while y0 < level0_height:
        x0 = 0.0
        while x0 < level0_width:
            mx0 = int(round(x0 / mask_downsample))
            my0 = int(round(y0 / mask_downsample))
            mx1 = min(mask_width, int(round((x0 + patch_size_level0) / mask_downsample)))
            my1 = min(mask_height, int(round((y0 + patch_size_level0) / mask_downsample)))

            if mx1 > mx0 and my1 > my0:
                region = tissue_mask[my0:my1, mx0:mx1]
                tissue_fraction = float(region.mean()) if region.size else 0.0
                if tissue_fraction >= min_tissue_fraction:
                    coords.append((int(round(x0)), int(round(y0))))

            x0 += patch_size_level0
        y0 += patch_size_level0

    return coords
