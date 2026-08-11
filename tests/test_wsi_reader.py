import pytest

from src.data.wsi_reader import get_objective_power, select_extraction_level


class TestGetObjectivePower:
    def test_parses_present_property(self):
        assert get_objective_power({"openslide.objective-power": "40"}) == 40.0

    def test_parses_float_string(self):
        assert get_objective_power({"openslide.objective-power": "20.0"}) == 20.0

    def test_missing_property_raises(self):
        with pytest.raises(ValueError, match="objective-power"):
            get_objective_power({})

    def test_non_numeric_property_raises(self):
        with pytest.raises(ValueError, match="not numeric"):
            get_objective_power({"openslide.objective-power": "not-a-number"})


class TestSelectExtractionLevel:
    def test_exact_level_match_needs_no_resize(self):
        # base 40x, target 20x -> target_downsample=2.0, and a level at downsample 2.0 exists
        selection = select_extraction_level(
            level_downsamples=[1.0, 2.0, 4.0], objective_power=40.0, target_magnification=20.0,
            patch_size_px=224,
        )
        assert selection.level == 1
        assert selection.level_downsample == 2.0
        assert selection.region_size_at_level == 224
        assert selection.needs_resize is False

    def test_no_exact_level_reads_finer_level_and_flags_resize(self):
        # base 40x, target 20x -> target_downsample=2.0, but only levels 1.0 and 4.0 exist;
        # must pick the finer level (1.0), read a larger region, and resize down.
        selection = select_extraction_level(
            level_downsamples=[1.0, 4.0], objective_power=40.0, target_magnification=20.0,
            patch_size_px=224,
        )
        assert selection.level == 0
        assert selection.level_downsample == 1.0
        assert selection.region_size_at_level == 448  # 224 * (2.0 / 1.0)
        assert selection.needs_resize is True

    def test_base_magnification_equals_target(self):
        # slide's native objective power already equals the target -> downsample 1.0, level 0
        selection = select_extraction_level(
            level_downsamples=[1.0, 4.0, 16.0], objective_power=20.0, target_magnification=20.0,
            patch_size_px=224,
        )
        assert selection.level == 0
        assert selection.region_size_at_level == 224
        assert selection.needs_resize is False

    def test_target_above_base_magnification_raises(self):
        with pytest.raises(ValueError, match="exceeds"):
            select_extraction_level(
                level_downsamples=[1.0], objective_power=20.0, target_magnification=40.0,
                patch_size_px=224,
            )

    def test_non_positive_objective_power_raises(self):
        with pytest.raises(ValueError):
            select_extraction_level(
                level_downsamples=[1.0], objective_power=0.0, target_magnification=20.0,
                patch_size_px=224,
            )

    def test_empty_level_downsamples_raises(self):
        with pytest.raises(ValueError):
            select_extraction_level(
                level_downsamples=[], objective_power=40.0, target_magnification=20.0,
                patch_size_px=224,
            )

    def test_picks_highest_resolution_level_not_exceeding_target(self):
        # base 80x, target 20x -> target_downsample=4.0; levels at 1, 2, 4, 8 -> should pick 4
        # (exact match), not 2 (which would waste resolution) or 8 (which would need upsampling).
        selection = select_extraction_level(
            level_downsamples=[1.0, 2.0, 4.0, 8.0], objective_power=80.0, target_magnification=20.0,
            patch_size_px=224,
        )
        assert selection.level == 2
        assert selection.level_downsample == 4.0
        assert selection.needs_resize is False
