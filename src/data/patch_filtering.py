"""Patch filtering: reject blurry patches, pen/ink marks, and tissue folds (System Specification Section 11,
item 1 -- "never named in early architecture discussions but standard and necessary").

Thresholds below are standard starting points from the WSI quality-control literature (blur via
Laplacian variance; pen marks via HSV color gating; folds via a dark-pixel-fraction heuristic --
folded tissue self-occludes and reads darker than flat tissue at the same stain intensity), not
values empirically validated on this project's own data. They are exposed via PatchFilterConfig
so they can be retuned once real patches are available, per this project's general discipline of
marking what's assumed vs. what's measured (see System Specification Section 5's epsilon-schedule note for
the same pattern).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from scipy import ndimage
from skimage.color import rgb2gray, rgb2hsv


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian -- a standard focus/blur measure (Pech-Pacheco et al., 2000):
    sharp edges produce large second-derivative magnitude; blur suppresses it."""
    lap = ndimage.laplace(gray.astype(np.float64))
    return float(lap.var())


def is_blurry(patch_rgb: np.ndarray, threshold: float = 0.001) -> bool:
    """True if the patch's Laplacian variance falls below `threshold` (grayscale in [0, 1])."""
    gray = _to_gray01(patch_rgb)
    return laplacian_variance(gray) < threshold


# Hue ranges (skimage's [0, 1] scale, i.e. degrees/360) for common marker-pen ink colors, each
# requiring minimum saturation/value so we don't false-positive on dark or desaturated tissue.
DEFAULT_PEN_HUE_RANGES: Tuple[Tuple[float, float], ...] = (
    (0.50, 0.75),  # blue ink
    (0.22, 0.45),  # green/teal ink
)


def pen_mark_fraction(
    patch_rgb: np.ndarray,
    hue_ranges: Tuple[Tuple[float, float], ...] = DEFAULT_PEN_HUE_RANGES,
    min_saturation: float = 0.25,
    min_value: float = 0.20,
) -> float:
    """Fraction of pixels whose hue falls in a pen-ink range with enough saturation/brightness
    to be ink rather than shadow or stain noise."""
    hsv = rgb2hsv(_to_rgb01(patch_rgb))
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    plausible = (s >= min_saturation) & (v >= min_value)
    in_pen_hue = np.zeros_like(plausible)
    for lo, hi in hue_ranges:
        in_pen_hue |= (h >= lo) & (h <= hi)

    return float(np.mean(in_pen_hue & plausible))


def has_pen_marks(patch_rgb: np.ndarray, max_fraction: float = 0.02, **kwargs) -> bool:
    return pen_mark_fraction(patch_rgb, **kwargs) > max_fraction


def dark_fraction(patch_rgb: np.ndarray, intensity_threshold: float = 0.2) -> float:
    """Fraction of pixels darker than `intensity_threshold` (grayscale in [0, 1])."""
    gray = _to_gray01(patch_rgb)
    return float(np.mean(gray < intensity_threshold))


def has_tissue_fold(
    patch_rgb: np.ndarray, intensity_threshold: float = 0.2, max_dark_fraction: float = 0.15
) -> bool:
    """Folded tissue overlaps itself and reads substantially darker than flat tissue at the same
    stain; a large contiguous dark fraction is used as a lightweight proxy for folding."""
    return dark_fraction(patch_rgb, intensity_threshold) > max_dark_fraction


@dataclass(frozen=True)
class PatchFilterConfig:
    blur_threshold: float = 0.001
    pen_max_fraction: float = 0.02
    pen_hue_ranges: Tuple[Tuple[float, float], ...] = DEFAULT_PEN_HUE_RANGES
    pen_min_saturation: float = 0.25
    pen_min_value: float = 0.20
    fold_intensity_threshold: float = 0.2
    fold_max_dark_fraction: float = 0.15


@dataclass(frozen=True)
class FilterResult:
    keep: bool
    reasons: List[str] = field(default_factory=list)  # rejection reasons; empty iff keep is True


def filter_patch(patch_rgb: np.ndarray, config: PatchFilterConfig = PatchFilterConfig()) -> FilterResult:
    """Run all three quality checks and combine them into a single keep/reject decision."""
    reasons: List[str] = []

    if is_blurry(patch_rgb, threshold=config.blur_threshold):
        reasons.append("blurry")
    if has_pen_marks(
        patch_rgb,
        max_fraction=config.pen_max_fraction,
        hue_ranges=config.pen_hue_ranges,
        min_saturation=config.pen_min_saturation,
        min_value=config.pen_min_value,
    ):
        reasons.append("pen_mark")
    if has_tissue_fold(
        patch_rgb,
        intensity_threshold=config.fold_intensity_threshold,
        max_dark_fraction=config.fold_max_dark_fraction,
    ):
        reasons.append("tissue_fold")

    return FilterResult(keep=len(reasons) == 0, reasons=reasons)


def _to_rgb01(patch_rgb: np.ndarray) -> np.ndarray:
    if np.issubdtype(patch_rgb.dtype, np.floating):
        return patch_rgb
    return patch_rgb.astype(np.float64) / 255.0


def _to_gray01(patch_rgb: np.ndarray) -> np.ndarray:
    return rgb2gray(_to_rgb01(patch_rgb))
