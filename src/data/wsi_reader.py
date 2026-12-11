"""WSI ingestion (System Specification Section 7, Stage A).

OpenSlide is the real backend for reading .svs files, but importing it is deferred to
WSISlide.__init__ so this module (and everything that composes with SlideLike) can be
unit-tested without the openslide-python package or the system OpenSlide library installed --
neither is available in this Phase 1 CPU-only dev environment, and System Specification forbids downloading
real data in this phase anyway. All level-selection math is pure and takes plain values, so it is
exercised directly by tests; WSISlide is a thin, largely untested-here wrapper around the real
library for production use.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence, Tuple, runtime_checkable

# openslide-python's own name for the objective-power property on Aperio/.svs slides.
OBJECTIVE_POWER_PROPERTY = "openslide.objective-power"


@runtime_checkable
class SlideLike(Protocol):
    """The subset of openslide.OpenSlide's interface this project relies on.

    A real openslide.OpenSlide instance satisfies this natively. Tests use a small in-memory
    fake instead, so the extraction logic in patch_extraction.py is fully exercised without
    real slides.
    """

    level_dimensions: Sequence[Tuple[int, int]]
    level_downsamples: Sequence[float]

    def get_thumbnail(self, size: Tuple[int, int]):
        ...

    def read_region(self, location: Tuple[int, int], level: int, size: Tuple[int, int]):
        ...


def get_objective_power(properties: Mapping[str, str]) -> float:
    """Parse the slide's base objective power (e.g. 40.0) from its OpenSlide properties.

    Raises rather than assuming a default: scanners populate this property for a reason, and
    silently guessing a base magnification would silently corrupt every downstream 20x patch
    (System Specification Section 4 requires *exactly* 20x).
    """
    raw = properties.get(OBJECTIVE_POWER_PROPERTY)
    if raw is None:
        raise ValueError(
            f"slide properties are missing {OBJECTIVE_POWER_PROPERTY!r}; cannot determine "
            "objective power, and System Specification Section 4 requires exact 20x extraction, so this "
            "must not be guessed"
        )
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"objective power property is not numeric: {raw!r}") from exc


@dataclass(frozen=True)
class LevelSelection:
    """Result of choosing which pyramid level to read a target-magnification patch from."""

    level: int
    level_downsample: float
    target_downsample: float
    region_size_at_level: int  # size to pass to read_region's `size` arg (in level pixels)
    needs_resize: bool  # True unless level_downsample == target_downsample exactly


def select_extraction_level(
    level_downsamples: Sequence[float],
    objective_power: float,
    target_magnification: float,
    patch_size_px: int,
) -> LevelSelection:
    """Pick the highest-resolution pyramid level at or above the target magnification.

    OpenSlide levels are rarely spaced to exactly match an arbitrary target magnification, so
    this always reads from the finest level whose native resolution is >= target (i.e. whose
    downsample is <= target_downsample), then patch_extraction.py resizes the result down to
    exactly patch_size_px x patch_size_px -- guaranteeing System Specification Section 4's "EXACTLY 224x224
    pixels at 20x magnification" regardless of a scanner's particular pyramid structure.
    """
    if objective_power <= 0:
        raise ValueError(f"objective_power must be positive, got {objective_power}")
    if target_magnification <= 0:
        raise ValueError(f"target_magnification must be positive, got {target_magnification}")
    if target_magnification > objective_power:
        raise ValueError(
            f"target_magnification ({target_magnification}x) exceeds the slide's base objective "
            f"power ({objective_power}x); this slide cannot supply that resolution without "
            "upsampling, which System Specification Section 4 does not sanction"
        )
    if not level_downsamples:
        raise ValueError("level_downsamples must be non-empty")

    target_downsample = objective_power / target_magnification

    # Highest-resolution (smallest downsample) level whose downsample does not exceed target;
    # falls back to the finest available level (index 0) if every level is coarser than target.
    candidates = [
        (i, d) for i, d in enumerate(level_downsamples) if d <= target_downsample + 1e-9
    ]
    level, level_downsample = max(candidates, key=lambda p: p[1]) if candidates else (0, level_downsamples[0])

    region_size_at_level = round(patch_size_px * target_downsample / level_downsample)
    needs_resize = region_size_at_level != patch_size_px

    return LevelSelection(
        level=level,
        level_downsample=level_downsample,
        target_downsample=target_downsample,
        region_size_at_level=region_size_at_level,
        needs_resize=needs_resize,
    )


class WSISlide:
    """Thin openslide.OpenSlide wrapper: the real WSI ingestion entrypoint for .svs files."""

    def __init__(self, path: str | Path):
        try:
            import openslide
        except ImportError as exc:
            raise ImportError(
                "openslide-python (and the system OpenSlide library) is required to open real "
                "slides. `pip install openslide-python` and see https://openslide.org for the "
                "system library. Not needed for Phase 1 unit tests, which use synthetic fakes."
            ) from exc

        self.path = Path(path)
        self._slide = openslide.OpenSlide(str(self.path))

    @property
    def level_dimensions(self) -> Sequence[Tuple[int, int]]:
        return self._slide.level_dimensions

    @property
    def level_downsamples(self) -> Sequence[float]:
        return self._slide.level_downsamples

    @property
    def properties(self) -> Mapping[str, str]:
        return self._slide.properties

    @property
    def objective_power(self) -> float:
        return get_objective_power(self._slide.properties)

    def get_thumbnail(self, size: Tuple[int, int]):
        return self._slide.get_thumbnail(size)

    def read_region(self, location: Tuple[int, int], level: int, size: Tuple[int, int]):
        return self._slide.read_region(location, level, size)

    def close(self) -> None:
        self._slide.close()

    def __enter__(self) -> "WSISlide":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
