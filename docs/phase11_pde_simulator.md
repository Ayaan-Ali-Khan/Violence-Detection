# Phase 11 — PDE simulator and numerical checks

## Deliverables

- `src/violence_detection/pde/model.py` builds the finite-difference
  advection-diffusion-decay generator, computes analytic transition Jacobians,
  chooses stable explicit-Euler substeps, and advances a field.
- `src/violence_detection/pde/synthetic.py` creates a deterministic known-field
  sequence with localized activity bursts in the observations, Gaussian noise,
  and a known midpoint change in `D` and `lambda`.
- `tests/test_pde_model.py` checks the state, log-parameter, and local velocity
  Jacobians against centered finite differences, plus boundary, repeatability,
  and stability behavior.

## Discretization and boundaries

The model advances

```text
q_next = q + dt * L(q),
L(q) = -u * Gx(q) - v * Gy(q) + D * Laplacian(q) - lambda * q.
```

Advection uses first-order upwind differences. Diffusion uses a five-point
Laplacian with reflected ghost cells, implementing homogeneous Neumann
(no-flux) boundaries. The velocity component normal to each outer edge is set
to zero. The grid spacing is in normalized ROI coordinates, consistent with
Phase 9. The generator is dense because the project field is only 16×16 (256
state values); it is intended for the small reduced-state PDE path and does not
need GPU acceleration.

For a fixed upwind branch, the state transition Jacobian is `I + dt*L`. The
coefficient sensitivities are `dt*Laplacian(q)` for `D` and `-dt*q` for
`lambda`; log-space sensitivities multiply these columns by their positive
coefficients. Velocity sensitivities are local diagonal derivatives and are
piecewise-defined at zero velocity, where the upwind direction changes.

## Stability and positivity

The simulator chooses the smallest substep count that satisfies all of:

```text
dt_sub * max(|u|/dx + |v|/dy) <= advection_cfl_limit
dt_sub * D/dx^2 <= diffusion_cfl_limit_per_axis
dt_sub * D/dy^2 <= diffusion_cfl_limit_per_axis
dt_sub * max_i(-L_ii) <= positivity_cfl_limit
```

The YAML defaults are 0.5, 0.25 per diffusion axis, and 0.9 respectively, with
at most 64 substeps per frame interval. For nonnegative `D` and `lambda`, the
upwind and Neumann diffusion generator has nonnegative off-diagonal entries.
When `dt_sub * max_i(-L_ii) <= 1`, the explicit-Euler transition matrix has
nonnegative entries, so a nonnegative input remains nonnegative. The tighter
0.9 threshold leaves a small numerical margin. The separate per-axis diffusion
limits are conservative; they imply the usual 2-D explicit diffusion bound
`D*dt_sub*(1/dx² + 1/dy²) <= 0.5`.

An example 16×16, 25 FPS interval with `u=0.8`, `v=-0.6`, `D=0.025`,
`lambda=0.2`, and normalized spacing `1/15` selected 2 substeps of 0.02 s.
Measured CFL ratios were 0.42 (advection), 0.1125 (each diffusion axis), and
0.874 (positivity), all within their limits. Starting from a nonnegative
impulse field, the result remained finite and nonnegative (observed range
0–0.5298). The automated stability test also checks that a coefficient/time
combination requiring more than 64 substeps is rejected rather than integrated
unstably.

## Synthetic data contract

`generate_sequence()` returns arrays shaped `(frames, height, width)` for the
latent PDE field, observed field, and activity bursts; 2-D `velocity_x` and
`velocity_y` fields; per-frame `diffusion` and `decay`; timestamps; and the
midpoint change index. Bursts are observation-only because Phase 9's v1 PDE has
no forcing term: the latent ground truth continues to obey the specified PDE,
while new activity appears in the measured field. Observations are clipped to
the field's `[0,1]` range after adding configurable seeded Gaussian noise.

Generate a portable sample with:

```bash
python -m violence_detection.pde.synthetic \
  --output-dir /kaggle/working/phase11_synthetic
```

This writes a compressed NPZ array bundle and a JSON summary. The generator is
deterministic for a fixed seed. It uses CPU NumPy operations over a small field;
no model training or GPU allocation occurs in Phase 11.

## Verification

Run the numerical checks from the repository root:

```bash
python -m pytest -q tests/test_pde_model.py
```

The implemented local run passed all seven tests. This verifies the finite
difference implementation and configured stability behavior; it does not
validate EKF parameter identifiability on real clips, which belongs to the
subsequent Phase 12 work.
