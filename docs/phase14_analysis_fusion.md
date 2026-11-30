# Phase 14: PDE feature analysis and fusion

## Scope and split protocol

Phase 14 asks whether the Phase 13 per-incident PDE/EKF summaries add useful
information to the selected Swin3D-T violence classifier. The analysis is
restricted to eligible RWF-2000 clips. The 14 source duplicates identified
earlier remain in the excluded table and never enter a model or metric.

The eligible split counts are 1,268 train, 318 validation, and 400 official
test clips. Train rows are used for single-feature AUC and for fitting the
PDE-only logistic model. Its regularization is selected by validation ROC AUC
and its probability threshold by validation violent-class F1. The compact
fusion stack has five inputs: normalized NIS mean, normalized NIS p95,
innovation RMSE, `motion_p95`, and the Swin3D-T probability logit. A regularized
logistic model selects its C value and operating threshold with five-fold
stratified CV over validation, then refits on all validation rows. The official
test split is used once for the ablation report and never for fitting or
selection.

Swin3D-T validation and official-test probabilities are reused from Phase 7;
this avoids another expensive video decode/inference pass and ensures the same
pretrained classifier is compared. External RLVS/Hockey ablations are deferred
because Phase 13 PDE trajectories were generated only for RWF-2000.

## Files

- `scripts/package_phase14_inputs.py` validates and packages the compact Phase
  13 feature table and matching Phase 7 Swin3D probability files into
  `cache/phase14/phase14_analysis_inputs.zip`.
- `scripts/analyze_pde_fusion.py` produces train-only feature AUCs/plots, fits
  PDE-only and fused models under the split protocol above, calculates test
  metrics, and writes the honest results paragraph.
- `notebooks/kaggle_phase14_analysis.ipynb` runs the leakage check and analysis
  on Kaggle, then bundles the reports and model artifacts for download.

The feature inventory excludes file identity, label, split, clip mode, crop
paths, FPS, wall-clock processing time, raw hashes, and eligibility metadata.
The model uses numerical PDE summaries such as motion intensity and fallback
rate, parameter trajectory summaries for u/v/diffusion/lambda, uncertainty, and
EKF residual diagnostics.

## Run instructions

1. Run `python scripts/package_phase14_inputs.py` locally after Phase 13 and
   Phase 7 artifacts are available. It checks Phase 13's `valid` flag and
   verifies that the 318 validation and 400 test Swin3D rows map to the right
   eligible features and labels.
2. Upload `cache/phase14/phase14_analysis_inputs.zip` as a Kaggle dataset and
   attach it to `notebooks/kaggle_phase14_analysis.ipynb`.
3. Push the Phase 14 scripts/notebook to GitHub and pin `GIT_REF` in the Kaggle
   notebook to that commit. Run all cells with Internet enabled.
4. Download `/kaggle/working/phase14_results.zip` and extract it into
   `experiments/phase14/` for persistent project results.

The analysis uses scikit-learn logistic regressions on fewer than 1,300 rows
and a five-feature fusion stack. These runs are tiny compared with the video
models; one capped CPU thread is more efficient than GPU launch and
multi-GPU synchronization overhead. Kaggle T4 GPUs remain available for the
video classifier rather than being artificially occupied by these fits.

## Outputs and interpretation

- `feature_analysis/single_feature_auc_train.csv` and PNG plots use training
  rows only; a direction-free AUC is reported alongside raw AUC.
- `pde_only/` contains the train-fit model, validation tuning record, and test
  predictions/metrics.
- `fusion/` contains the five-feature stack, out-of-fold validation metrics
  used for tuning, and test predictions/metrics.
- `ablation_metrics.csv` compares Swin3D-T, PDE-only, and their fusion on the
  same RWF official test clips.
- `leakage/` contains a fresh SHA/frame-hash check and the project review
  decisions.
- `results.md` states the observed metrics and whether fusion helped; it also
  states that the result is limited to one RWF test set.

Cross-validation metrics guide regularization and threshold selection; the
official-test row in the ablation table is the generalization estimate. A
positive test delta does not establish cross-dataset benefit; PDE features
would need to be extracted and evaluated on RLVS/Hockey before making that
claim.
