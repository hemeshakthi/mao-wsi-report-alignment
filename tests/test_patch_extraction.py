import numpy as np
from PIL import Image

from src.data.patch_extraction import extract_patches_from_slide


class FakeSlide:
    """Minimal SlideLike double backed by an in-memory numpy image -- no openslide, no real file."""

    def __init__(self, image_rgb: np.ndarray, level_downsamples=(1.0,)):
        self._image = Image.fromarray(image_rgb, mode="RGB")
        self.level_dimensions = [(image_rgb.shape[1], image_rgb.shape[0])]
        self.level_downsamples = list(level_downsamples)

    def get_thumbnail(self, size):
        img = self._image.copy()
        img.thumbnail(size, Image.LANCZOS)
        return img

    def read_region(self, location, level, size):
        x, y = location
        w, h = size
        return self._image.crop((x, y, x + w, y + h))


def _half_tissue_image(size: int) -> np.ndarray:
    img = np.full((size, size, 3), 240, dtype=np.uint8)
    img[:, : size // 2, :] = 40
    return img


class TestExtractPatchesFromSlide:
    def test_exact_level_match_no_resize(self):
        image = _half_tissue_image(64)
        slide = FakeSlide(image, level_downsamples=(1.0,))

        patches = list(
            extract_patches_from_slide(
                slide,
                objective_power=20.0,
                target_magnification=20.0,
                patch_size_px=8,
                min_tissue_fraction=0.5,
                thumbnail_max_dim=2000,
            )
        )

        assert len(patches) > 0
        for patch in patches:
            assert patch.image.size == (8, 8)
            assert patch.x < 32  # only the tissue (dark, left) half should be kept
            assert patch.x % 8 == 0 and patch.y % 8 == 0

        # every column in the tissue half should be represented
        xs = {p.x for p in patches}
        assert xs == {0, 8, 16, 24}

    def test_needs_resize_path_still_yields_exact_patch_size(self):
        # objective_power=40, target=20 -> target_downsample=2.0, but only a downsample=1.0
        # level exists, so region_size_at_level=16 must be read then resized down to 8x8.
        image = _half_tissue_image(128)
        slide = FakeSlide(image, level_downsamples=(1.0,))

        patches = list(
            extract_patches_from_slide(
                slide,
                objective_power=40.0,
                target_magnification=20.0,
                patch_size_px=8,
                min_tissue_fraction=0.5,
                thumbnail_max_dim=2000,
            )
        )

        assert len(patches) > 0
        for patch in patches:
            assert patch.image.size == (8, 8)
            assert patch.x < 64  # tissue half of the 128px-wide image

    def test_no_tissue_yields_no_patches(self):
        image = np.full((32, 32, 3), 255, dtype=np.uint8)
        slide = FakeSlide(image, level_downsamples=(1.0,))

        patches = list(
            extract_patches_from_slide(
                slide, objective_power=20.0, target_magnification=20.0, patch_size_px=8,
            )
        )
        assert patches == []
