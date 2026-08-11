import numpy as np
import pytest

from src.data.tissue_detection import generate_patch_grid, otsu_tissue_mask, otsu_threshold


def _half_tissue_image(size: int = 40) -> np.ndarray:
    """size x size RGB image: left half dark 'tissue' (value 40), right half bright
    'background' (value 240)."""
    img = np.full((size, size, 3), 240, dtype=np.uint8)
    img[:, : size // 2, :] = 40
    return img


class TestOtsuThreshold:
    def test_constant_image_raises(self):
        with pytest.raises(ValueError, match="constant"):
            otsu_threshold(np.full((10, 10), 0.5))

    def test_empty_array_raises(self):
        with pytest.raises(ValueError, match="empty"):
            otsu_threshold(np.zeros((0,)))

    def test_separates_bimodal_image(self):
        gray = np.zeros((10, 10))
        gray[:, :5] = 0.1
        gray[:, 5:] = 0.9
        threshold = otsu_threshold(gray)
        assert 0.1 < threshold < 0.9


class TestOtsuTissueMask:
    def test_rejects_non_rgb_input(self):
        with pytest.raises(ValueError, match="HxWx3"):
            otsu_tissue_mask(np.zeros((10, 10)))

    def test_all_white_image_has_no_tissue(self):
        img = np.full((20, 20, 3), 255, dtype=np.uint8)
        mask = otsu_tissue_mask(img, morph_cleanup=False)
        assert mask.shape == (20, 20)
        assert not mask.any()

    def test_half_tissue_half_background_splits_correctly(self):
        img = _half_tissue_image(size=40)
        mask = otsu_tissue_mask(img, morph_cleanup=False)
        # left half (dark) should be mostly tissue, right half (bright) mostly not
        assert mask[:, :20].mean() > 0.9
        assert mask[:, 20:].mean() < 0.1

    def test_morph_cleanup_removes_speckle_noise(self):
        img = np.full((40, 40, 3), 255, dtype=np.uint8)
        img[:, :20, :] = 40  # tissue block
        img[5, 25, :] = 10  # single-pixel noise speck in the background half
        mask_raw = otsu_tissue_mask(img, morph_cleanup=False)
        mask_clean = otsu_tissue_mask(img, morph_cleanup=True)
        assert mask_raw[5, 25]  # the speck alone registers as "tissue"
        assert not mask_clean[5, 25]  # cleanup removes an isolated single-pixel region


class TestGeneratePatchGrid:
    def test_only_keeps_patches_meeting_tissue_fraction(self):
        mask = np.zeros((20, 20), dtype=bool)
        mask[:, :10] = True  # left half is tissue

        coords = generate_patch_grid(
            tissue_mask=mask,
            mask_downsample=1.0,
            level0_dimensions=(20, 20),
            patch_size_level0=10,
            min_tissue_fraction=0.5,
        )
        # 2x2 grid of 10x10 patches; only the two left-column patches should pass
        assert set(coords) == {(0, 0), (0, 10)}

    def test_empty_mask_yields_no_patches(self):
        mask = np.zeros((20, 20), dtype=bool)
        coords = generate_patch_grid(
            tissue_mask=mask, mask_downsample=1.0, level0_dimensions=(20, 20),
            patch_size_level0=10, min_tissue_fraction=0.5,
        )
        assert coords == []

    def test_full_mask_covers_whole_grid(self):
        mask = np.ones((20, 20), dtype=bool)
        coords = generate_patch_grid(
            mask, mask_downsample=1.0, level0_dimensions=(20, 20),
            patch_size_level0=10, min_tissue_fraction=0.5,
        )
        assert set(coords) == {(0, 0), (10, 0), (0, 10), (10, 10)}

    def test_mask_downsample_maps_coordinates_correctly(self):
        # 10x10 mask represents a 100x100 level-0 slide (downsample=10); mask is all-tissue.
        mask = np.ones((10, 10), dtype=bool)
        coords = generate_patch_grid(
            mask, mask_downsample=10.0, level0_dimensions=(100, 100),
            patch_size_level0=50, min_tissue_fraction=0.5,
        )
        assert set(coords) == {(0, 0), (50, 0), (0, 50), (50, 50)}

    def test_invalid_min_tissue_fraction_raises(self):
        mask = np.ones((10, 10), dtype=bool)
        with pytest.raises(ValueError):
            generate_patch_grid(mask, 1.0, (10, 10), 5, min_tissue_fraction=1.5)
