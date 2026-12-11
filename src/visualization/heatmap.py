"""Phrase transport-mass heatmap (System Specification Section 7, Stage C/D's pi*; Section 8's
pointing-game evaluation uses the same coupling).

CALIBRATION NOTE: this phase's own prompt describes the input as "a real pi* saved by Phase
4/5/6" -- no earlier phase actually persists a raw pi* tensor to disk (checked directly: Phase
4/5's checkpointing.py only saves model WEIGHTS; Phase 6's correspondence_recovery.py computes
pi* in memory and discards it). Saving every training step's full (N, M) coupling would also be
a lot of avoidable I/O for no documented reason. So generate_phrase_heatmap() instead RECOMPUTES
pi* on demand from real, already-saved artifacts -- a trained checkpoint (Phase 4/5) and cached
embeddings (Phase 3) -- using entropic_unbalanced_ot exactly as Phase 6 already does. This is
still "reading real files, never fabricating," just with one deterministic computation step
(identical to production inference) between the saved artifacts and the figure.

Background image: System Specification Section 10's own precaution means the raw .svs a slide's cache was
built from is normally DELETED right after caching ("embeddings are the persistent artifact; raw
slides are not") -- so a real WSI thumbnail is usually not available by the time this runs. The
primary heatmap mode therefore rasterizes transport mass directly in slide-pixel coordinate space
using the cached patch_coordinates (which DO persist) -- a real, data-grounded visualization, not
a placeholder. An optional wsi_path lets a caller overlay onto a real thumbnail when one happens
to still be available, without requiring it.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # non-interactive backend -- this module only ever writes figures to disk

from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.core.discrepancy import entropic_unbalanced_ot
from src.learning.checkpointing import load_checkpoint
from src.learning.projection_heads import build_projection_heads
from src.representation.feature_cache import cache_path_for_slide, read_slide_cache
from src.data.wsi_reader import WSISlide
from src.utils.config import load_config


def _rasterize_transport_mass(
    patch_coordinates: np.ndarray, mass: np.ndarray, grid_resolution: int = 60
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Bins per-patch transport mass into a 2D grid (mean per cell, NaN where no patch exists)
    for imshow -- patches sit on an extraction grid, not one-pixel-per-cell, so this is a real
    aggregation step, not just a reshape."""
    if patch_coordinates.shape[0] == 0:
        raise ValueError("patch_coordinates is empty")
    if patch_coordinates.shape[0] != mass.shape[0]:
        raise ValueError(
            f"patch_coordinates has {patch_coordinates.shape[0]} rows but mass has "
            f"{mass.shape[0]} entries"
        )

    x = patch_coordinates[:, 0].astype(float)
    y = patch_coordinates[:, 1].astype(float)
    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())
    if x_min == x_max:
        x_max = x_min + 1.0
    if y_min == y_max:
        y_max = y_min + 1.0

    value_range = [[x_min, x_max], [y_min, y_max]]
    sum_grid, _, _ = np.histogram2d(x, y, bins=grid_resolution, range=value_range, weights=mass)
    count_grid, _, _ = np.histogram2d(x, y, bins=grid_resolution, range=value_range)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_grid = np.where(count_grid > 0, sum_grid / np.maximum(count_grid, 1), np.nan)

    return mean_grid, (x_min, x_max, y_min, y_max)


def generate_phrase_heatmap(
    checkpoint_path: Path,
    cache_dir: Path,
    patient_id: str,
    file_uuid: str,
    phrase_index: int,
    epsilon: float,
    tau1: float,
    tau2: float,
    output_path: Path,
    architecture_config: Optional[dict] = None,
    max_iter: int = 1000,
    tol: float = 1e-9,
    grid_resolution: int = 60,
    wsi_path: Optional[Path] = None,
) -> Path:
    """Renders phrase `phrase_index`'s real transport-mass distribution over patches for one
    real cached slide, using a real trained checkpoint. Fails loudly (does not fabricate a
    substitute figure) if the checkpoint or cache don't exist, or phrase_index is invalid.
    """
    if architecture_config is None:
        architecture_config = load_config("architecture")

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {checkpoint_path}. Run Phase 4 (src/learning/training_engine.py) "
            "or Phase 5 baseline training first -- this will not fabricate a substitute heatmap."
        )

    cache_path = cache_path_for_slide(cache_dir, patient_id, file_uuid)
    slide_cache = read_slide_cache(cache_path)  # already fails loudly with a clear message if missing

    n_phrases = slide_cache.phrase_embeddings.shape[0]
    if not (0 <= phrase_index < n_phrases):
        raise ValueError(
            f"phrase_index {phrase_index} out of range for {patient_id}/{file_uuid} "
            f"({n_phrases} cached phrases)"
        )

    vision_head, text_head = build_projection_heads(architecture_config)
    load_checkpoint(checkpoint_path, vision_head, text_head)

    with torch.no_grad():
        projected_patches = vision_head(torch.from_numpy(slide_cache.patch_embeddings))
        projected_phrases = text_head(torch.from_numpy(slide_cache.phrase_embeddings))
        result = entropic_unbalanced_ot(
            projected_patches, projected_phrases, epsilon=epsilon, tau1=tau1, tau2=tau2,
            max_iter=max_iter, tol=tol,
        )
    mass = result.pi[:, phrase_index].numpy()

    fig, ax = plt.subplots(figsize=(8, 8))

    has_background = False
    if wsi_path is not None and Path(wsi_path).exists():
        with WSISlide(wsi_path) as slide:
            thumbnail = slide.get_thumbnail((2000, 2000))
            level0_width, level0_height = slide.level_dimensions[0]
        ax.imshow(np.asarray(thumbnail.convert("RGB")), extent=(0, level0_width, level0_height, 0))
        has_background = True

    grid, extent = _rasterize_transport_mass(slide_cache.patch_coordinates, mass, grid_resolution)
    cmap = plt.get_cmap("hot").copy()
    cmap.set_bad(alpha=0)  # empty cells fully transparent, so a background thumbnail shows through
    image = ax.imshow(
        np.ma.masked_invalid(grid).T, extent=extent, origin="lower", cmap=cmap,
        alpha=0.65 if has_background else 1.0,
    )
    fig.colorbar(image, ax=ax, label="transport mass pi*[:, phrase]")

    phrase_text = slide_cache.phrase_texts[phrase_index]
    ax.set_title(f"{patient_id} / {file_uuid}\nphrase {phrase_index}: {phrase_text!r}")
    ax.set_xlabel("level-0 x (px)")
    ax.set_ylabel("level-0 y (px)")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
