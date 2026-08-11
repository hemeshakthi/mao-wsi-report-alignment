import numpy as np

from src.data.patch_filtering import (
    PatchFilterConfig,
    dark_fraction,
    filter_patch,
    has_pen_marks,
    has_tissue_fold,
    is_blurry,
    pen_mark_fraction,
)


def _uniform_patch(size: int = 16, color=(255, 255, 255)) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = color
    return img


def _checkerboard_patch(size: int = 16, low: int = 0, high: int = 255) -> np.ndarray:
    board = np.indices((size, size)).sum(axis=0) % 2
    values = np.where(board == 1, high, low).astype(np.uint8)
    return np.stack([values] * 3, axis=-1)


def _patch_with_region(size: int, base_color, region_color, region_frac: float) -> np.ndarray:
    img = _uniform_patch(size, base_color)
    n = int(size * (region_frac ** 0.5))  # square region whose area ~= region_frac * size^2
    img[:n, :n] = region_color
    return img


class TestIsBlurry:
    def test_uniform_patch_is_blurry(self):
        patch = _uniform_patch(16, (128, 128, 128))
        assert is_blurry(patch) is True

    def test_high_frequency_checkerboard_is_not_blurry(self):
        patch = _checkerboard_patch(16)
        assert is_blurry(patch) is False


class TestPenMarks:
    def test_blue_ink_region_detected(self):
        patch = _patch_with_region(20, base_color=(255, 255, 255), region_color=(0, 0, 255), region_frac=0.10)
        assert pen_mark_fraction(patch) > 0.02
        assert has_pen_marks(patch) is True

    def test_no_ink_not_detected(self):
        patch = _uniform_patch(20, (255, 255, 255))
        assert pen_mark_fraction(patch) == 0.0
        assert has_pen_marks(patch) is False

    def test_desaturated_dark_region_not_mistaken_for_ink(self):
        # gray shadow has low saturation even if its hue happens to fall in the pen range
        patch = _patch_with_region(20, base_color=(255, 255, 255), region_color=(90, 90, 100), region_frac=0.10)
        assert has_pen_marks(patch) is False


class TestTissueFold:
    def test_large_dark_region_detected_as_fold(self):
        patch = _patch_with_region(20, base_color=(220, 180, 200), region_color=(0, 0, 0), region_frac=0.30)
        assert dark_fraction(patch) > 0.15
        assert has_tissue_fold(patch) is True

    def test_no_dark_region_not_a_fold(self):
        patch = _uniform_patch(20, (220, 180, 200))
        assert dark_fraction(patch) == 0.0
        assert has_tissue_fold(patch) is False


class TestFilterPatch:
    def test_clean_patch_is_kept(self):
        # sharp (high-frequency), but neither dark enough for a fold nor saturated (grayscale)
        # so it shouldn't false-positive on any of the three checks.
        patch = _checkerboard_patch(20, low=180, high=255)
        result = filter_patch(patch)
        assert result.keep is True
        assert result.reasons == []

    def test_blurry_patch_is_rejected_with_reason(self):
        patch = _uniform_patch(20, (200, 190, 195))
        result = filter_patch(patch)
        assert result.keep is False
        assert "blurry" in result.reasons

    def test_custom_config_thresholds_are_respected(self):
        patch = _patch_with_region(20, base_color=(255, 255, 255), region_color=(0, 0, 255), region_frac=0.01)
        # default threshold (0.02) should NOT flag this; a stricter custom one should
        assert has_pen_marks(patch) is False
        strict_config = PatchFilterConfig(pen_max_fraction=0.001)
        result = filter_patch(patch, config=strict_config)
        assert "pen_mark" in result.reasons
