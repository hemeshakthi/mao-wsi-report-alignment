import numpy as np
import pytest
import torch
from PIL import Image

from src.learning.checkpointing import save_checkpoint
from src.learning.projection_heads import build_projection_heads
from src.representation.feature_cache import SlideCache, write_slide_cache
from src.visualization.heatmap import _rasterize_transport_mass, generate_phrase_heatmap

TOY_ARCHITECTURE_CONFIG = {
    "vision_encoder": {"embedding": {"output_dim": 32}},
    "text_encoder": {"output_dim": 24},
    "projection_heads": {"type": "linear", "output_dim": 16},
}


class TestRasterizeTransportMass:
    def test_grid_shape_matches_resolution(self):
        coords = np.array([[0, 0], [10, 10], [20, 20]])
        mass = np.array([1.0, 2.0, 3.0])
        grid, extent = _rasterize_transport_mass(coords, mass, grid_resolution=10)
        assert grid.shape == (10, 10)
        assert extent == (0.0, 20.0, 0.0, 20.0)

    def test_single_point_per_bin_recovers_exact_mass(self):
        # 2 well-separated points, coarse grid -> each should land in its own bin, unaveraged
        coords = np.array([[0, 0], [100, 100]])
        mass = np.array([5.0, 9.0])
        grid, _ = _rasterize_transport_mass(coords, mass, grid_resolution=2)
        finite_values = sorted(grid[np.isfinite(grid)].tolist())
        assert finite_values == [5.0, 9.0]

    def test_empty_bins_are_nan(self):
        coords = np.array([[0, 0], [0, 0]])  # both patches in the same corner
        mass = np.array([1.0, 3.0])
        grid, _ = _rasterize_transport_mass(coords, mass, grid_resolution=10)
        assert np.isnan(grid).sum() > 0  # most of a 10x10 grid is empty given only one location

    def test_multiple_points_in_one_bin_are_averaged(self):
        coords = np.array([[0, 0], [1, 1], [1, 0], [0, 1]])  # all in the same coarse bin
        mass = np.array([2.0, 4.0, 6.0, 8.0])
        grid, _ = _rasterize_transport_mass(coords, mass, grid_resolution=1)
        assert grid.shape == (1, 1)
        assert grid[0, 0] == pytest.approx(5.0)  # mean of 2,4,6,8

    def test_degenerate_coordinate_range_does_not_crash(self):
        coords = np.array([[5, 5], [5, 5], [5, 5]])
        mass = np.array([1.0, 2.0, 3.0])
        grid, extent = _rasterize_transport_mass(coords, mass, grid_resolution=4)
        assert grid.shape == (4, 4)
        assert np.isfinite(np.nanmean(grid))

    def test_empty_coordinates_raise(self):
        with pytest.raises(ValueError, match="empty"):
            _rasterize_transport_mass(np.zeros((0, 2)), np.zeros((0,)))

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="rows"):
            _rasterize_transport_mass(np.zeros((3, 2)), np.zeros((2,)))


def _write_toy_case(cache_dir, patient_id="TCGA-XX-0001", file_uuid="uuid-1", n_patches=6, n_phrases=3):
    rng = np.random.default_rng(0)
    coords = np.array([[i * 100, (i % 3) * 100] for i in range(n_patches)], dtype=np.int32)
    slide = SlideCache(
        patient_id=patient_id, slide_id=file_uuid, report_id=patient_id,
        patch_embeddings=rng.standard_normal((n_patches, 32)).astype(np.float32),
        patch_coordinates=coords,
        phrase_embeddings=rng.standard_normal((n_phrases, 24)).astype(np.float32),
        phrase_texts=[f"sentence {i}" for i in range(n_phrases)],
        objective_power=20.0,
    )
    write_slide_cache(cache_dir, slide)


def _save_toy_checkpoint(checkpoint_dir):
    vision_head, text_head = build_projection_heads(TOY_ARCHITECTURE_CONFIG)
    optimizer = torch.optim.AdamW(list(vision_head.parameters()) + list(text_head.parameters()), lr=1e-4)
    return save_checkpoint(checkpoint_dir, step=1, vision_head=vision_head, text_head=text_head, optimizer=optimizer)


class TestGeneratePhraseHeatmap:
    def test_missing_checkpoint_raises(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        with pytest.raises(FileNotFoundError, match="Run Phase 4"):
            generate_phrase_heatmap(
                tmp_path / "missing.pt", cache_dir, "TCGA-XX-0001", "uuid-1", phrase_index=0,
                epsilon=0.3, tau1=1.0, tau2=1.0, output_path=tmp_path / "out.png",
                architecture_config=TOY_ARCHITECTURE_CONFIG,
            )

    def test_missing_cache_raises(self, tmp_path):
        checkpoint_path = _save_toy_checkpoint(tmp_path / "ckpt")
        with pytest.raises(FileNotFoundError, match="Run the Phase 3"):
            generate_phrase_heatmap(
                checkpoint_path, tmp_path / "cache", "TCGA-XX-0001", "uuid-1", phrase_index=0,
                epsilon=0.3, tau1=1.0, tau2=1.0, output_path=tmp_path / "out.png",
                architecture_config=TOY_ARCHITECTURE_CONFIG,
            )

    def test_invalid_phrase_index_raises(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir, n_phrases=3)
        checkpoint_path = _save_toy_checkpoint(tmp_path / "ckpt")
        with pytest.raises(ValueError, match="out of range"):
            generate_phrase_heatmap(
                checkpoint_path, cache_dir, "TCGA-XX-0001", "uuid-1", phrase_index=99,
                epsilon=0.3, tau1=1.0, tau2=1.0, output_path=tmp_path / "out.png",
                architecture_config=TOY_ARCHITECTURE_CONFIG,
            )

    def test_produces_a_real_image_file(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        checkpoint_path = _save_toy_checkpoint(tmp_path / "ckpt")
        output_path = tmp_path / "figures" / "heatmap.png"

        result_path = generate_phrase_heatmap(
            checkpoint_path, cache_dir, "TCGA-XX-0001", "uuid-1", phrase_index=1,
            epsilon=0.3, tau1=1.0, tau2=1.0, output_path=output_path,
            architecture_config=TOY_ARCHITECTURE_CONFIG, max_iter=300, tol=1e-6,
        )

        assert result_path == output_path
        assert output_path.exists()
        img = Image.open(output_path)
        assert img.size[0] > 0 and img.size[1] > 0

    def test_with_fake_wsi_background(self, tmp_path, monkeypatch):
        # Real .svs files are deleted by design after caching (System Specification Section 10) -- this
        # exercises the optional background-overlay path via a fake WSISlide, the same pattern
        # Phase 1/3's own tests use for openslide-dependent code.
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        checkpoint_path = _save_toy_checkpoint(tmp_path / "ckpt")

        class FakeSlide:
            def __init__(self, path):
                self.level_dimensions = [(1000, 1000)]

            def get_thumbnail(self, size):
                return Image.new("RGB", (200, 200), color=(220, 220, 220))

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

        monkeypatch.setattr("src.visualization.heatmap.WSISlide", FakeSlide)

        fake_svs = tmp_path / "fake.svs"
        fake_svs.write_bytes(b"not a real slide, just needs to exist")

        output_path = tmp_path / "figures" / "heatmap_with_bg.png"
        result_path = generate_phrase_heatmap(
            checkpoint_path, cache_dir, "TCGA-XX-0001", "uuid-1", phrase_index=0,
            epsilon=0.3, tau1=1.0, tau2=1.0, output_path=output_path,
            architecture_config=TOY_ARCHITECTURE_CONFIG, max_iter=300, tol=1e-6,
            wsi_path=fake_svs,
        )
        assert result_path.exists()

    def test_missing_wsi_path_falls_back_gracefully(self, tmp_path):
        # a wsi_path that doesn't exist on disk (the normal post-deletion case) must not raise --
        # it should just fall back to the coordinate-only heatmap.
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        checkpoint_path = _save_toy_checkpoint(tmp_path / "ckpt")
        output_path = tmp_path / "figures" / "heatmap.png"

        result_path = generate_phrase_heatmap(
            checkpoint_path, cache_dir, "TCGA-XX-0001", "uuid-1", phrase_index=0,
            epsilon=0.3, tau1=1.0, tau2=1.0, output_path=output_path,
            architecture_config=TOY_ARCHITECTURE_CONFIG, max_iter=300, tol=1e-6,
            wsi_path=tmp_path / "deleted_slide.svs",
        )
        assert result_path.exists()
