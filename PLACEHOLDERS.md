# PLACEHOLDERS.md — real-artifact dependency ledger

RULE: every production code path (`src/`, `backend/`, `frontend/`) that needs an artifact which
does not exist locally yet must (1) read from the exact real file path that will eventually
produce it, (2) fail loudly with a clear, specific error if that path is missing, and (3) have a
row here. Nothing may silently fabricate a plausible-looking substitute outside `tests/`. See
CLAUDE.md's own top-level RULE for the same discipline applied to mathematical/architectural
decisions; this file is the equivalent ledger for missing *artifacts*.

Unit-test fixtures inside `tests/` are exempt — they are normal software testing practice
(dependency-injected fake backbones/slides, small synthetic tensors), never imported by
production code, and are not tracked here.

## Credential / external-tool gaps (block execution, not represented by a single file path)

| Gap | Needed by | Why it's missing | What resolves it |
|---|---|---|---|
| Gated HuggingFace access to `paige-ai/Virchow2` | `src/representation/vision_encoder.py`'s `Virchow2Encoder.from_pretrained()` | Institutional-email-verified access request (CLAUDE.md Section 10) not confirmed granted in this session | Request access at huggingface.co/paige-ai/Virchow2, then authenticate via `huggingface_hub.login()` / an `HF_TOKEN` Kaggle secret (see `notebooks/kaggle_entrypoint.ipynb`) |
| `gdc-client` (GDC Data Transfer Tool) binary on PATH | `src/representation/gdc_download.py`'s `download_wsi()` | Separate binary, not pip-installable; confirmed absent in this local dev environment | Download from gdc.cancer.gov/access-data/gdc-data-transfer-tool and install on the Kaggle runtime (notebook has a check-and-instruct cell, deliberately does not auto-download from a guessed URL) |
| Empirically-tuned `epsilon_start`, `epsilon_floor`, `tau_1`, `tau_2`, `gamma` values | `src/learning/hyperparameters.py`'s `TrainingHyperparameters` (required constructor args, no defaults) | CLAUDE.md Section 5 explicitly requires these come from empirical tuning using the Section 7 coupling diagnostics, not a guess — `configs/training.yaml` leaves them `null` on purpose (see Phase 0's commit) | Run `src/learning/schedule.py`'s `diagnose_epsilon_tau_candidates()` over real cached pilot embeddings (once they exist) across candidate values, inspect the reported entropy/sparsity/marginal-violation trends, and pick — a human judgment call, not an automated selector |
| A chosen InfoNCE `temperature` value for Baselines A/B | `src/baselines/hyperparameters.py`'s `BaselineHyperparameters` (required constructor arg, no default) | CLAUDE.md doesn't hand this project a frozen value (same situation as MAO's `gamma`, not stated as strongly as the epsilon/tau empirical-tuning requirement, but not guessed here regardless) | Standard InfoNCE practice (commonly ~0.05-0.2) or a short sweep on real cached embeddings; a human choice, not defaulted |

## File-path placeholders

| File path | Needed by | Why it doesn't exist yet | What will produce it |
|---|---|---|---|
| `data/processed/metadata/gdc_sample_sheet.tsv` | `src/representation/feature_extraction.py`'s `build_pilot_manifest()` | No GDC cart has been built/exported yet for the pilot cohort (CLAUDE.md Section 6: 2-3 cancer types, breast/lung/colon are reasonable candidates) | Manually build a cart on the GDC Data Portal for the pilot cohort and export its **Sample Sheet** (distinct from the file manifest `gdc-client` downloads from) |
| `data/raw/reports/` (directory of per-case `.txt` files, or a single CSV — see `feature_extraction.py`'s CALIBRATION NOTE) | `build_pilot_manifest()` via `_load_reports()` | TCGA-Reports (Kefeli et al.) hasn't been downloaded yet | Download from Mendeley Data (data.mendeley.com/datasets/hyg5xkznpx/1, CC-BY, CLAUDE.md Section 10) and place under `data/raw/reports/` |
| `data/raw/wsi/{file_uuid}/*.svs` | `extract_and_cache_slide()` via `download_wsi()` | Not persisted by design — CLAUDE.md Section 10's precaution: downloaded one at a time, deleted immediately after its embedding is cached | Fetched on demand by `download_wsi()` during a real pilot-extraction run; never bulk-downloaded |
| `data/processed/metadata/pilot_manifest.json` | `run_pilot_extraction()` / Phase 4's training data loader | Generated artifact, not an external input — doesn't exist until `build_pilot_manifest()` is actually run against the two GDC/reports inputs above | `build_pilot_manifest()`, once its own inputs exist |
| `data/cache/embeddings/{patient_id}/{file_uuid}.h5` + `data/cache/embeddings/index.json` | Phase 4's training engine (reads cached embeddings, never re-runs the frozen encoders per CLAUDE.md Section 11 item 3) | The extraction pipeline has never been run against real data (needs every gap above resolved first) | `run_pilot_extraction()` on Kaggle, real GPU run |
| `results/logs/{run_id}/config_snapshot.json`, `metrics.jsonl`, `checkpoints/step_{N}.pt` (MAO run, and separately Baseline A / Baseline B runs, same layout) | Phase 9's dashboard (reads these directly, per this phase's own instruction, not anything hand-summarized) | No real training run has happened yet, for MAO or either baseline — needs the cache above AND the tuned/chosen hyperparameters above | `src/learning/training_engine.py`'s `train()`, and `src/baselines/baseline_a.py`/`baseline_b.py`'s `train_baseline_a()`/`train_baseline_b()`, run for real on Kaggle once their inputs exist |
| `data/eval/expert_annotations/*.json` (20-50 pathologist-annotated cases; exact schema now defined in `src/evaluation/correspondence_recovery.py`'s module docstring) | Correspondence-recovery evaluation (CLAUDE.md Section 8); the H1/H2 hypotheses this entire mathematical framework was built to test | Requires real pathologist time — cannot be produced by any code in this repository | A recruited pathologist annotator, using the documented JSON schema; see CLAUDE.md Section 8. Longest lead-time item in the project — start in parallel with everything else. `load_expert_annotations()` fails loudly (does not skip) if this directory is empty. |
| `results/tables/*.json` / `*.csv` (retrieval, pointing-game, H1/H2, ablation-comparison results) | Phase 9's dashboard (reads these directly, not anything hand-summarized) | No real evaluation run has happened yet — needs real trained checkpoints (see the `results/logs/` row above) and, for correspondence-recovery/H1/H2 specifically, the expert-annotation row above | `src/evaluation/retrieval.py`, `correspondence_recovery.py`, `statistics.py`, `ablations.py`, run for real against real checkpoints/cache/annotations, with `src/evaluation/io.py`'s `save_json`/`save_csv` |
