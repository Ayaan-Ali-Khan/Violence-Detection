# Phase 9 — PDE motion field and EKF design

## Goal and scope

Phase 9 establishes a small, interpretable motion-dynamics feature branch for
the existing detector, tracker, interaction-crop, and clip-classification
pipeline. It does not replace the Swin3D-T classifier and it does not assume
that PDE coefficients are physical measures of violence. They describe how a
chosen image-motion field evolves under the model below.

The initial development set is
[`data/splits/pde_dev20.csv`](../data/splits/pde_dev20.csv): 10 violent and 10
nonviolent RWF-2000 clips from the training split. Source groups represented
in validation or test are excluded, and no source group is repeated in the
20-clip list. The videos are referenced using the paths in
`data/splits/rwf2000.csv`; attach/mount RWF-2000 to resolve those paths when
running on Kaggle.

## Decisions for supervisor review

| Decision | Phase 9 choice | Reason |
|---|---|---|
| Image field | Smoothed, camera-compensated absolute grayscale frame difference on the tracked interaction crop; use the existing full-frame fallback when no stable pair crop is available. | Reuses the crop-selection behavior and measures local temporal change after suppressing global camera translation. |
| PDE | Linear advection-diffusion-decay: `∂q/∂t + u·∇q = D∇²q − λq`. | Small number of interpretable terms, with velocity `u` measured from flow and only two unknown coefficients. |
| Parameter scope | One global `D` and `λ` per clip, shared over the interaction ROI and estimated over time. | Avoids an underdetermined per-pixel parameter map on this small dataset. |
| EKF state | 12 reduced spatial coefficients for `q`, plus `log(D)` and `log(λ)`; the parameter states follow slow random walks. | Keeps the covariance small and enforces positive PDE coefficients. |
| Incident output | Store parameter estimates, uncertainty, motion summaries, fit residual, and usable-frame coverage. | Makes estimates auditable and indicates when the filter had weak evidence. |

Decision log: v1 recorded 2026-11-29 from the project design discussion and
Phase 9 task description. No supervisor-requested changes have been recorded
yet; update this table and the matching YAML when review changes a decision.

## Field and units

Coordinates are normalized to the selected ROI: `x,y ∈ [0,1]`. Time is in
seconds using the decoded clip's native FPS (a documented fallback is recorded
if the video does not report a valid FPS). The field is formed from grayscale
absolute frame differences after camera-motion compensation, per-frame median
removal, robust noise scaling, and smoothing. Its values are clipped to
`[0,1]`, so `q` is dimensionless. The field is exported at 32×32 and 16×16;
the reduced PDE state uses the 16×16 version.

`q(x,y,t)` is the latent motion-intensity field (dimensionless). `u(x,y,t)` is
the advection velocity estimated separately from optical flow in normalized
ROI coordinates per second; it is not the field measurement. The field
observation is the downsampled normalized absolute frame difference at each
update.

The PDE is:

```text
∂q/∂t + u·∇q = D ∇²q − λ q
```

`D ≥ 0` is a global diffusion coefficient in normalized-ROI²/second. `λ ≥ 0`
is a global decay rate in 1/second. Diffusion spreads local motion evidence;
decay removes stale evidence. There is no additional forcing term in v1: the
flow-derived field is the observation assimilated by the filter.

For each clip, project the 16×16 observation field onto 12 fixed DCT modes.
Apply a finite-difference spatial operator, substep the explicit integrator to
meet both advection and diffusion stability limits, project the PDE dynamics
into the same basis, and update the reduced state with an EKF. The augmented
state is

```text
x = [a₁, …, a₁₂, log(D), log(λ)]
```

where `aᵢ` are the reduced coefficients of `q`. The actual PDE coefficients
are recovered with `D = exp(log(D))` and `λ = exp(log(λ))`. Initial values and
noise scales in `configs/pde_ekf.yaml` are starting priors for development,
not learned or validated settings.

The finite-difference grid spacing is `1/(width−1)` and `1/(height−1)` in
normalized ROI coordinates. Substeps must satisfy the configured advection CFL
limit and the 2-D explicit-diffusion condition
`D Δt (1/Δx² + 1/Δy²) ≤ 1/2`; this avoids unstable field propagation when a
video frame interval is too large for the current `D` estimate.

## Incident features

Store one record per clip/incident with at least:

- `pde_model_version`, parameter scope, crop/fallback provenance, and EKF
  configuration hash;
- final and time-averaged `D` and `λ`, plus posterior standard deviations;
- parameter trajectory slope and range over the clip;
- mean and peak motion intensity, EKF update count, usable-frame fraction, and
  normalized observation residual;
- an explicit status for insufficient flow, missing timestamps, numerical
  failure, or a valid estimate.

The downstream video classifier must be retrained or combined with a trained
fusion model before it can use these features. Merely calculating and storing
them does not change the classifier verdict.

## Development sequence

1. Verify the 20 listed training clips resolve and decode. Do not use official
   test clips for parameter tuning.
2. Implement the motion-intensity field, the optical-flow advection velocity,
   spatial projection, PDE transition, and augmented EKF. Record field
   observations, posterior parameters, uncertainty, and residuals for each
   update.
3. Check parameter positivity, finite covariance, innovation/residual behavior,
   and repeatability on the development list. Inspect low-motion, camera-motion,
   missing-track, and fallback cases separately.
4. Only if estimates are stable, compare the current video classifier against
   a version with PDE features using source-disjoint train/validation splits.
   Tune all feature processing and fusion on training/validation only; reserve
   the official RWF-2000 test split and the Phase 7 external test sets for final
   reporting.

## Success criteria

- All 20 development entries are training-only, resolve to one clip each, and
  have a balanced 10/10 label count.
- The filter returns finite state, covariance, and nonnegative `D` and `λ` for
  clips with usable motion observations; failure/insufficient-data cases are
  explicit rather than silently replaced with confident values.
- Repeated runs with the same code, inputs, and configuration produce the same
  feature record within documented numerical tolerance.
- The project reports the added feature's latency and a held-out ablation. The
  PDE branch is retained as a classifier input only if the validation results
  support it; a failed lift is a valid result and the features may remain
  analysis metadata.

## Risks and limitations

The EKF covariance is conditional on the chosen PDE, discretization, and noise
assumptions; it is not a guarantee that the inferred coefficients are
physically true. Flat or weakly varying fields may not identify both
coefficients. Camera motion, compression artifacts, tracking errors, and
interaction-crop fallback can alter the field. Store the fit residual and
coverage beside every estimate, and do not interpret `D` or `λ` as a
person-specific violence score.
