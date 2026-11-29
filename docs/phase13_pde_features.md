# Phase 13: PDE/EKF incident features and cache

## Scope

Phase 13 summarizes the Phase 12 per-clip EKF trajectories into fixed-length
incident features, preserves the complete sampled parameter trajectories, and
provides a resumable extractor plus cache validation. These are diagnostic
features; this phase does not retrain or modify the violence classifier.

The RWF split manifest has 1,986 eligible clips. Its companion exclusions file
contains 14 duplicate clips, including duplicates of official test clips. The
extractor processes all 2,000 source clips. It writes eligible features to
`incident_features.csv` and the duplicate features to
`excluded_duplicate_features.csv`; those duplicate rows remain explicitly
excluded so later training/evaluation can use the safe eligible table.

## Artifacts

- `src/violence_detection/pde/features.py`: deterministic, fixed-width scalar
  summaries of the EKF parameter trajectories and motion fields.
- `scripts/extract_pde_features.py`: clip-level field extraction, stride-5 EKF,
  caching/resume, failure capture, and validation report generation.
- `notebooks/kaggle_phase13_pde_features.ipynb`: Kaggle runner that clones the
  repository, locates the attached RWF and crop-cache datasets, runs extraction,
  validates the cache, and packages outputs for download.

## Feature and raw-trajectory schema

Each successful incident row in `incident_features.csv` has one label and one
`clip_id`, plus:

- Motion intensity mean and 95th percentile over valid 16x16 field pixels;
  per-frame motion mean summaries; valid-frame fraction; and crop fallback rate.
- For `u`, `v`, diffusion, and lambda: mean, standard deviation, p05, median,
  p95, start, end, and time slope. EKF stores `log(D)` and `log(lambda)` but the
  summaries report positive physical `D` and `lambda` values.
- EKF update count, NIS and innovation diagnostics, parameter uncertainty,
  bound-hit rate, clip mode, FPS, source/config fingerprints, and processing
  duration.

The matching `raw_theta/<clip_id>.npz` preserves the sampled timestamps,
`parameter_mean` in `[u, v, log(D), log(lambda)]` order, standard deviations,
covariance matrices, NIS, innovations, bound-hit mask, per-frame motion means,
valid-motion mask, and crop fallback mask. JSON sidecars under `records/` make
individual clip completion and failures resumable and auditable.

## Run on Kaggle

Attach the RWF-2000 dataset and the interaction-crop-cache dataset to the
notebook. Push the Phase 13 code to GitHub first. In notebook cell 1, set
`GIT_REF` to the pushed commit SHA for reproducibility (or leave `main` to use
the latest code). Review the detected RWF root and crop-cache root in cell 2,
then run the extraction cell. Outputs go under
`/kaggle/working/phase13/rwf2000`; checkpoints refresh every 25 clips.

If a Kaggle session ends, rerun with the same output directory. Completed clip
records whose video hash and config fingerprint still match are skipped. The
default mode also skips failed records; add `--retry-failed` to retry them.
Processing is sequential, and OpenCV/BLAS thread counts are capped to limit CPU
load. This is PDE feature extraction rather than neural-network training, so
the T4 GPUs are intentionally unused.

The notebook zips the output directory as
`/kaggle/working/phase13_rwf2000_features.zip`. Download and place it in
`cache/phase13/` locally for review.

## Output files and acceptance

- `incident_features.csv`: one row for each successfully processed eligible
  clip; only numeric summaries are consumed as model features.
- `excluded_duplicate_features.csv`: features for the 14 duplicate source
  clips, separated so they are not accidentally included in later splits.
- `incident_index.csv`: one row for every source clip, including eligibility,
  pending/failed status, exclusion reason, and raw trajectory path.
- `raw_theta/`: one compressed trajectory array per successful source clip.
- `records/`: per-clip resumability sidecars.
- `failures.csv`: per-clip errors and their reasons.
- `exclusions.csv`: duplicate exclusions from the source manifest.
- `cache_validation.json`: row accounting, status/split/label counts, finite
  value checks, parameter/motion range checks, raw-array shape checks, and the
  final `valid` flag.

`valid` is true only if all 2,000 source clips have successful features, all 14
duplicate exclusions remain separated, the expected total is 2,000, and the
scalar and raw arrays pass finite-value and range checks. Any clip error is
retained in `failures.csv` and causes validation to fail so it is visible
before the cache is used downstream.
