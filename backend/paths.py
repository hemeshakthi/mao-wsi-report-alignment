"""Repo-root-relative paths, resolved from this file's own location so the backend works
regardless of the working directory it's launched from (e.g. `uvicorn backend.main:app` from the
repo root vs. from inside backend/)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_TABLES_DIR = REPO_ROOT / "results" / "tables"
RESULTS_LOGS_DIR = REPO_ROOT / "results" / "logs"
DATA_CACHE_DIR = REPO_ROOT / "data" / "cache" / "embeddings"
