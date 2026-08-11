import numpy as np
import pytest

from src.representation.feature_cache import (
    SlideCache,
    append_to_index,
    cache_path_for_slide,
    is_slide_cached,
    load_index,
    read_slide_cache,
    write_slide_cache,
)


def _make_slide_cache(patient_id="TCGA-XX-0001", slide_id="slide-1", n_patches=5, n_phrases=3):
    rng = np.random.default_rng(0)
    return SlideCache(
        patient_id=patient_id,
        slide_id=slide_id,
        report_id=patient_id,
        patch_embeddings=rng.standard_normal((n_patches, 2560)).astype(np.float32),
        patch_coordinates=rng.integers(0, 10000, size=(n_patches, 2)).astype(np.int32),
        phrase_embeddings=rng.standard_normal((n_phrases, 768)).astype(np.float32),
        phrase_texts=[f"sentence {i}" for i in range(n_phrases)],
        objective_power=40.0,
    )


class TestSlideCacheValidation:
    def test_mismatched_patch_rows_raises(self):
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="patch_embeddings"):
            SlideCache(
                patient_id="p", slide_id="s", report_id="p",
                patch_embeddings=rng.standard_normal((5, 2560)).astype(np.float32),
                patch_coordinates=rng.integers(0, 100, size=(4, 2)).astype(np.int32),
                phrase_embeddings=rng.standard_normal((3, 768)).astype(np.float32),
                phrase_texts=["a", "b", "c"],
                objective_power=40.0,
            )

    def test_mismatched_phrase_rows_raises(self):
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="phrase_texts"):
            SlideCache(
                patient_id="p", slide_id="s", report_id="p",
                patch_embeddings=rng.standard_normal((5, 2560)).astype(np.float32),
                patch_coordinates=rng.integers(0, 100, size=(5, 2)).astype(np.int32),
                phrase_embeddings=rng.standard_normal((3, 768)).astype(np.float32),
                phrase_texts=["a", "b"],
                objective_power=40.0,
            )


class TestWriteReadRoundTrip:
    def test_round_trip_preserves_all_fields(self, tmp_path):
        slide = _make_slide_cache()
        path = write_slide_cache(tmp_path, slide)
        assert path == cache_path_for_slide(tmp_path, slide.patient_id, slide.slide_id)

        loaded = read_slide_cache(path)
        assert loaded.patient_id == slide.patient_id
        assert loaded.slide_id == slide.slide_id
        assert loaded.report_id == slide.report_id
        np.testing.assert_allclose(loaded.patch_embeddings, slide.patch_embeddings, atol=1e-6)
        np.testing.assert_array_equal(loaded.patch_coordinates, slide.patch_coordinates)
        np.testing.assert_allclose(loaded.phrase_embeddings, slide.phrase_embeddings, atol=1e-6)
        assert loaded.phrase_texts == slide.phrase_texts
        assert loaded.objective_power == slide.objective_power

    def test_reading_missing_file_raises_clear_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Run the Phase 3"):
            read_slide_cache(tmp_path / "does_not_exist.h5")

    def test_no_file_per_patch(self, tmp_path):
        # writing one slide should produce exactly one .h5 file, regardless of patch count
        slide = _make_slide_cache(n_patches=500)
        write_slide_cache(tmp_path, slide)
        h5_files = list(tmp_path.rglob("*.h5"))
        assert len(h5_files) == 1


class TestIndex:
    def test_empty_cache_dir_gives_empty_index_not_an_error(self, tmp_path):
        df = load_index(tmp_path)
        assert df.empty
        assert list(df.columns) != []  # still has the expected schema

    def test_writing_a_slide_registers_it_in_the_index(self, tmp_path):
        slide = _make_slide_cache(slide_id="slide-A")
        write_slide_cache(tmp_path, slide)
        assert is_slide_cached(tmp_path, "slide-A") is True
        assert is_slide_cached(tmp_path, "slide-B") is False

    def test_re_extraction_replaces_stale_index_entry_not_duplicates(self, tmp_path):
        slide_v1 = _make_slide_cache(slide_id="slide-A", n_patches=5)
        write_slide_cache(tmp_path, slide_v1)
        slide_v2 = _make_slide_cache(slide_id="slide-A", n_patches=9)
        write_slide_cache(tmp_path, slide_v2)

        df = load_index(tmp_path)
        matching = df[df["slide_id"] == "slide-A"]
        assert len(matching) == 1
        assert int(matching.iloc[0]["num_patches"]) == 9

    def test_multiple_slides_all_indexed(self, tmp_path):
        for i in range(4):
            write_slide_cache(tmp_path, _make_slide_cache(slide_id=f"slide-{i}"))
        df = load_index(tmp_path)
        assert len(df) == 4
        assert set(df["slide_id"]) == {"slide-0", "slide-1", "slide-2", "slide-3"}
