# Phase 12 — EKF build and validation

## Implemented filter steps

`src/violence_detection/pde/ekf.py` contains two extended Kalman filters. Both
use the explicit finite-difference transition from `pde/model.py` and estimate
the parameter vector

```text
theta = [u, v, log(D), log(lambda)]
```

The two velocity components are uniform effective advection parameters for
this first filter version. `D` and `lambda` stay positive through log-space
estimation. Coefficient bounds and the CFL substep limit prevent a numerical
outlier from producing an unbounded decay estimate or an unstable PDE step.

- **Step A, parameter-only EKF:** the previous measured field is the known
  input; only four global parameters and their 4×4 covariance are filtered.
  This is inexpensive and provides a first parameter estimate.
- **Step B, joint EKF:** state is `[q.flatten(), theta]`. On the 16×16 grid it
  retains a 260×260 covariance, including field/parameter cross-covariances.
  It can follow a parameter change, but costs more CPU and remains a diagnostic
  implementation rather than a real-time inference component.

This Phase 12 prototype deliberately uses the full pixel field and jointly
estimates effective `u,v` so the state and parameter Jacobians can be tested
directly. The Phase 9 12-mode DCT state remains the compact production design
candidate; wiring and validating that reduced transition is a later integration
step. The current prototype's `u,v` are effective uniform advection terms and
should not be read as the spatial optical-flow maps described in the Phase 9
design.

The code also returns normalized innovation squared (NIS), parameter NEES,
joint-state NEES when ground truth is supplied, D/lambda local sensitivity
correlation and condition number, and a per-update flag when a parameter bound
was reached.

## Synthetic checks

The 120-frame synthetic run uses known uniform velocities and known `D` and
`lambda`, a midpoint parameter jump, noisy observations, and localized
observation-only activity bursts. Step A was evaluated on the stationary
pre-jump latent fields. It estimated `[u, v, D, lambda]` as approximately
`[0.1196, -0.0796, 0.01202, 0.1301]`, versus truth `[0.12, -0.08, 0.012,
0.12]`. Step B moved both `D` and `lambda` upward after the synthetic jump;
its post-jump mean was about `[0.0164, 0.1572]` versus new truth `[0.022,
0.20]`. It tracks the direction of the change but does not fully reach the new
coefficients in the remaining interval.

On a stationary, noisy synthetic segment, mean consistency ratios were:

| Diagnostic | Mean / degrees of freedom | Interpretation |
|---|---:|---|
| NIS | 0.696 | Slightly low; innovations are smaller than the assumed covariance predicts. |
| Parameter NEES | 2.24 | Parameter uncertainty remains underrepresented; tune before interpreting confidence. |
| Joint-state NEES | 1.44 | Within a useful first-pass range for this one synthetic sequence. |

These are one seeded sequence, not a statistical consistency study across
Monte Carlo trials. The plot and full arrays are in
`cache/phase12/synthetic/consistency.png` and
`cache/phase12/synthetic/synthetic_ekf_trajectories.npz`.

## Identifiability and ablation

For the synthetic pre-jump field, the normalized log-D/log-lambda sensitivity
correlation was 0.595 and the sensitivity condition number was 1.98. This
synthetic case did not show strong D/lambda confounding, so neither coefficient
was fixed. Real clip identifiability must be assessed separately because
camera motion, crop changes, and bursts can alter the observation field.

One-step latent-field ablation using the known synthetic parameters gave:

| Model | Mean squared field error |
|---|---:|
| Full advection + diffusion + decay | `6.3e-18` |
| No diffusion | `8.4e-6` |
| No decay | `2.2e-7` |

Both terms reduce error on data generated from the full PDE; diffusion has the
larger effect in this sequence. This is a simulator sanity check, not evidence
of better violence classification.

`cache/phase12/synthetic/sensitivity.csv` varies grid resolution (8×8 and
16×16), Q/R values, and initial parameter offsets using a seeded noisy field.
The final parameter error and NEES change materially with grid size and the
observation variance; the process-noise sweep has a smaller effect in this
short stationary window. These results argue for retaining the recorded grid
and rechecking calibration whenever the field resolution or observation
pipeline changes.

## Initial development-field calibration

The five saved Phase 10 fields (three violent and two nonviolent) were sampled
at every fifth frame. The labels were not used in calibration. The Q/R sweep
selected observation variance `0.03` and velocity/log-parameter process
variances `1e-6`, with median NIS/DOF `0.874` and a 4.1% parameter-bound-hit
rate across updates. These values are frozen as the initial development
configuration in `configs/pde_ekf.yaml`, with the source revision recorded by
the validation script.

Three of the five clips had NIS/DOF between 0.5 and 2 and no bound hits. Two
were flagged for inconsistent innovations or bound contact. In particular,
one estimate reached the configured maximum decay rate. This means the filter
is useful as a numerical prototype, but its real-field coefficient estimates
must not yet be treated as trustworthy incident features.

The 20 raw RWF development videos are not mounted in this local workspace.
`notebooks/kaggle_phase12_ekf_validation.ipynb` runs the synthetic checks and
then processes the full training-only `pde_dev20.csv` manifest using the
attached RWF-2000 and interaction crop-cache Kaggle datasets. It keeps the
frozen Q/R values, records the checked-out commit, and writes per-clip health
flags. Update this document and the calibration record after that Kaggle run.

## Sensitivity and reproducibility

The script writes `dev_qr_calibration.csv`, `dev_ekf_summary.csv`, per-clip
NPZ trajectories, NIS/NEES plots, the identifiability report, and the ablation
and sensitivity tables. It records `git rev-parse HEAD` and whether the
worktree is dirty in `phase12_summary.json`. The local validation was run on
the Phase 11 working tree before those changes were committed, so the recorded
parent commit is not a standalone identifier for this implementation. The
Kaggle run against the pushed clean commit supplies the reproducible Phase 12
revision.

Run the fast unit suite with:

```bash
python -m pytest -q tests/test_pde_ekf.py tests/test_pde_model.py
```

The local run passed all 11 checks. The EKF is small NumPy work and does not
train a network; the validation notebook limits CPU math threads to one. T4x2
is therefore not used in this phase.
