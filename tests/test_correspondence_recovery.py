import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.correspondence_recovery import (
    CaseAnnotation,
    PhraseAnnotation,
    _patch_center,
    _point_in_any_region,
    evaluate_pointing_game,
    load_expert_annotations,
    pointing_game_accuracy,
)
from src.learning.projection_heads import LinearProjectionHead
from src.representation.feature_cache import SlideCache, write_slide_cache


class TestLoadExpertAnnotationsFailsLoudly:
    """System Specification Section 8, verbatim: correspondence-recovery evaluation requires REAL
    pathologist time and CANNOT be substituted -- this must fail loudly and explicitly, not
    silently skip, if data/eval/expert_annotations/ is empty. This is the single most important
    behavior in this module."""

    def test_nonexistent_directory_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="CANNOT be substituted"):
            load_expert_annotations(tmp_path / "does_not_exist")

    def test_empty_directory_raises(self, tmp_path):
        empty_dir = tmp_path / "expert_annotations"
        empty_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="CANNOT be substituted"):
            load_expert_annotations(empty_dir)

    def test_directory_with_non_json_files_still_raises(self, tmp_path):
        empty_dir = tmp_path / "expert_annotations"
        empty_dir.mkdir()
        (empty_dir / "README.txt").write_text("not an annotation")
        with pytest.raises(FileNotFoundError, match="CANNOT be substituted"):
            load_expert_annotations(empty_dir)

    def test_error_message_mentions_placeholders(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="PLACEHOLDERS.md"):
            load_expert_annotations(tmp_path / "missing")


class TestLoadExpertAnnotationsParsing:
    def test_parses_well_formed_case(self, tmp_path):
        annotations_dir = tmp_path / "expert_annotations"
        annotations_dir.mkdir()
        payload = {
            "patient_id": "TCGA-XX-0001",
            "file_uuid": "uuid-1",
            "annotations": [
                {
                    "phrase_index": 1,
                    "phrase_text": "Invasive ductal carcinoma.",
                    "regions": [{"x_min": 100, "y_min": 200, "x_max": 500, "y_max": 600}],
                }
            ],
        }
        (annotations_dir / "case1.json").write_text(json.dumps(payload))

        cases = load_expert_annotations(annotations_dir)
        assert len(cases) == 1
        assert cases[0].patient_id == "TCGA-XX-0001"
        assert cases[0].file_uuid == "uuid-1"
        assert cases[0].phrase_annotations[0].phrase_index == 1
        assert cases[0].phrase_annotations[0].regions == [(100, 200, 500, 600)]

    def test_parses_multiple_cases_and_multiple_regions(self, tmp_path):
        annotations_dir = tmp_path / "expert_annotations"
        annotations_dir.mkdir()
        for i in range(2):
            payload = {
                "patient_id": f"TCGA-XX-{i:04d}",
                "file_uuid": f"uuid-{i}",
                "annotations": [
                    {
                        "phrase_index": 0,
                        "phrase_text": "Clear margins.",
                        "regions": [
                            {"x_min": 0, "y_min": 0, "x_max": 10, "y_max": 10},
                            {"x_min": 50, "y_min": 50, "x_max": 60, "y_max": 60},
                        ],
                    }
                ],
            }
            (annotations_dir / f"case{i}.json").write_text(json.dumps(payload))

        cases = load_expert_annotations(annotations_dir)
        assert len(cases) == 2
        assert len(cases[0].phrase_annotations[0].regions) == 2


class TestPatchCenter:
    def test_center_offset_by_half_footprint(self):
        # patch_size_px=8, objective_power=40, target_magnification=20 -> footprint = 8*2=16
        cx, cy = _patch_center(x=100, y=200, patch_size_px=8, objective_power=40.0, target_magnification=20.0)
        assert cx == pytest.approx(108.0)
        assert cy == pytest.approx(208.0)

    def test_no_resize_case(self):
        # objective_power == target_magnification -> footprint == patch_size_px
        cx, cy = _patch_center(x=0, y=0, patch_size_px=224, objective_power=20.0, target_magnification=20.0)
        assert cx == pytest.approx(112.0)
        assert cy == pytest.approx(112.0)


class TestPointInAnyRegion:
    def test_point_inside_single_region(self):
        assert _point_in_any_region((5, 5), [(0, 0, 10, 10)]) is True

    def test_point_outside_all_regions(self):
        assert _point_in_any_region((50, 50), [(0, 0, 10, 10)]) is False

    def test_point_on_boundary_counts_as_inside(self):
        assert _point_in_any_region((10, 10), [(0, 0, 10, 10)]) is True

    def test_point_inside_second_of_multiple_regions(self):
        regions = [(0, 0, 10, 10), (100, 100, 200, 200)]
        assert _point_in_any_region((150, 150), regions) is True


def _write_toy_case(cache_dir, patient_id="TCGA-XX-0001", file_uuid="uuid-1", n_patches=4, n_phrases=2):
    rng = np.random.default_rng(0)
    coords = np.array([[i * 1000, i * 1000] for i in range(n_patches)], dtype=np.int32)
    slide = SlideCache(
        patient_id=patient_id, slide_id=file_uuid, report_id=patient_id,
        patch_embeddings=rng.standard_normal((n_patches, 16)).astype(np.float32),
        patch_coordinates=coords,
        phrase_embeddings=rng.standard_normal((n_phrases, 12)).astype(np.float32),
        phrase_texts=[f"sentence {i}" for i in range(n_phrases)],
        objective_power=20.0,
    )
    write_slide_cache(cache_dir, slide)
    return coords


class TestEvaluatePointingGame:
    def _heads(self):
        return LinearProjectionHead(16, 8), LinearProjectionHead(12, 8)

    def test_region_covering_whole_slide_is_always_a_hit(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        vision_head, text_head = self._heads()
        case = CaseAnnotation(
            patient_id="TCGA-XX-0001", file_uuid="uuid-1",
            phrase_annotations=[
                PhraseAnnotation(phrase_index=0, phrase_text="sentence 0", regions=[(-1e9, -1e9, 1e9, 1e9)])
            ],
        )
        hits_df = evaluate_pointing_game(
            [case], cache_dir, vision_head, text_head, epsilon=0.3, tau1=1.0, tau2=1.0,
            patch_size_px=8, target_magnification=20.0, max_iter=300, tol=1e-6,
        )
        assert len(hits_df) == 1
        assert hits_df.iloc[0]["hit"] == True  # noqa: E712

    def test_region_covering_nothing_is_always_a_miss(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        vision_head, text_head = self._heads()
        case = CaseAnnotation(
            patient_id="TCGA-XX-0001", file_uuid="uuid-1",
            phrase_annotations=[
                PhraseAnnotation(phrase_index=0, phrase_text="sentence 0", regions=[(-100, -100, -50, -50)])
            ],
        )
        hits_df = evaluate_pointing_game(
            [case], cache_dir, vision_head, text_head, epsilon=0.3, tau1=1.0, tau2=1.0,
            patch_size_px=8, target_magnification=20.0, max_iter=300, tol=1e-6,
        )
        assert hits_df.iloc[0]["hit"] == False  # noqa: E712

    def test_phrase_index_out_of_range_raises(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir, n_phrases=2)
        vision_head, text_head = self._heads()
        case = CaseAnnotation(
            patient_id="TCGA-XX-0001", file_uuid="uuid-1",
            phrase_annotations=[PhraseAnnotation(phrase_index=5, phrase_text="x", regions=[(0, 0, 1, 1)])],
        )
        with pytest.raises(ValueError, match="out of range"):
            evaluate_pointing_game(
                [case], cache_dir, vision_head, text_head, epsilon=0.3, tau1=1.0, tau2=1.0,
                patch_size_px=8, target_magnification=20.0,
            )

    def test_phrase_text_mismatch_raises(self, tmp_path):
        cache_dir = tmp_path / "cache"
        _write_toy_case(cache_dir)
        vision_head, text_head = self._heads()
        case = CaseAnnotation(
            patient_id="TCGA-XX-0001", file_uuid="uuid-1",
            phrase_annotations=[
                PhraseAnnotation(phrase_index=0, phrase_text="this does not match the cache", regions=[(0, 0, 1, 1)])
            ],
        )
        with pytest.raises(ValueError, match="mismatch"):
            evaluate_pointing_game(
                [case], cache_dir, vision_head, text_head, epsilon=0.3, tau1=1.0, tau2=1.0,
                patch_size_px=8, target_magnification=20.0,
            )

    def test_empty_cases_raises(self, tmp_path):
        vision_head, text_head = self._heads()
        with pytest.raises(ValueError, match="non-empty"):
            evaluate_pointing_game(
                [], tmp_path / "cache", vision_head, text_head, epsilon=0.3, tau1=1.0, tau2=1.0,
                patch_size_px=8, target_magnification=20.0,
            )


class TestPointingGameAccuracy:
    def test_computes_mean(self):
        df = pd.DataFrame({"hit": [True, True, False, True]})
        assert pointing_game_accuracy(df) == pytest.approx(0.75)

    def test_empty_dataframe_raises(self):
        with pytest.raises(ValueError, match="empty"):
            pointing_game_accuracy(pd.DataFrame({"hit": []}))
