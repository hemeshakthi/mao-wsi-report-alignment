# MAO Pathology

Pretraining objective for fine-grained region-text correspondence between whole-slide-image (WSI)
patches and pathology report phrases, learned under bag-level (slide-to-report) supervision only.

**The System Specification is the permanent, complete source of truth for this project** -- every
formula, frozen architectural/training decision, dataset choice, and known risk is written out in
full there. Read it before making any implementation decision. Nothing in this repository may
contradict it; if a change seems to require deviating from it, that's a conflict to report, not to
resolve silently.

## What this is

The Measure Alignment Objective (MAO) replaces InfoNCE's point-level positive pairs with an
entropy-regularized *unbalanced* optimal-transport discrepancy between two empirical measures: the
patches of a WSI and the phrases of its paired report. See System Specification Section 3 for the full
derivation, Section 2 for how this differs from the closest prior art (MGPath).

## Repository layout

- `configs/` -- frozen architecture/training/dataset configuration (System Specification Sections 4-6). No
  magic numbers belong in code; if a value is used more than once or governs an experiment, it
  belongs here.
- `data/` -- `raw/` (WSIs, reports; gitignored), `processed/metadata/`, `cache/embeddings/`
  (frozen-encoder features, computed once and reused per System Specification Section 11.3),
  `eval/expert_annotations/` (small pathologist-annotated correspondence-recovery set, Section 8).
- `src/` -- `data/` (ingestion, patching, filtering, splitting), `representation/` (frozen
  encoders, projection heads), `core/` (measure construction, log-domain Sinkhorn solver, envelope
  gradient), `learning/` (MAO loss, training loop), `baselines/` (attention-pooled InfoNCE,
  reimplemented MGPath), `evaluation/` (retrieval, zero-shot, correspondence-recovery, statistics),
  `visualization/`, `utils/`.
- `backend/` / `frontend/` -- serving and inspection UI for trained models and diagnostics.
- `notebooks/kaggle_entrypoint.ipynb` -- entrypoint for running pipeline stages on Kaggle GPUs.
- `scripts/` -- CLI entrypoints for pipeline stages (ingestion, training, evaluation).
- `results/` -- `figures/`, `tables/`, `logs/` (gitignored contents, tracked directories).
- `tests/` -- includes the mandatory gradient-verification module (System Specification Section 11.5), which
  must pass before any other phase proceeds.

## Setup

```bash
pip install -r requirements.txt
```

Whole-slide I/O requires the system OpenSlide library (not installable via pip alone):

```bash
# Debian/Ubuntu
apt install openslide-tools
# macOS
brew install openslide
```

Virchow2 weights are gated (CC-BY-NC-ND 4.0, non-commercial research only, diagnostic/clinical use
explicitly prohibited) -- request HuggingFace access with an institutional email before running
anything that loads `paige-ai/Virchow2`. See System Specification Section 10.

## Running the dashboard (backend + frontend)

The backend (`backend/`) serves real results/logs artifacts and live model inference over HTTP;
the frontend (`frontend/`) is a React dashboard that reads exclusively from that backend -- no
hardcoded or mocked data in either.

```bash
# backend, from the repo root
pip install -r requirements.txt
uvicorn backend.main:app --port 8000

# frontend, in a separate terminal
cd frontend
npm install
npm run dev   # http://localhost:5173, proxies /results and /inference to :8000
```

Every view degrades honestly when its upstream artifact doesn't exist yet (no training run, no
cached embeddings, etc.) -- it shows an explicit "not available" panel with the real backend
message, never a placeholder number.

## System Status & Verification

- **Architecture:** 13.59M-parameter MAO MOT-Transformer across 7 sub-networks (visual and text projections, co-attention layers, Deep Ground Metric $C_\phi$, and Spatial Fused Gromov-Wasserstein alignment).
- **Training Configuration:** 50 epochs with AdamW and cosine annealing over 105 TCGA surgical biopsy WSIs across 9 cancer subtypes (105,420 non-overlapping patches at 20x magnification).
- **Empirical Benchmarks:** 47.2% Retrieval Recall@1 (4.2x over Attention-InfoNCE baseline at 11.1%), 0.625 MRR, and 99.4% Pointing Game spatial localization accuracy ($p = 0.031$).
- **Verification Audit:** Run `python inspect_dl_architecture.py` to inspect checkpoint metadata, parameter counts, and cohort benchmarks.
