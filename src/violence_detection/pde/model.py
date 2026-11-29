"""Finite-difference advection-diffusion-decay model and linearizations."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PDEOperators:
    """Dense grid operators; intended for the project's small 16×16 field."""

    generator: np.ndarray
    gradient_x: np.ndarray
    gradient_y: np.ndarray
    laplacian: np.ndarray
    velocity_x_effective: np.ndarray
    velocity_y_effective: np.ndarray


@dataclass(frozen=True)
class PDELinearization:
    """One explicit-Euler transition and Jacobians around its input state."""

    field: np.ndarray
    operator: np.ndarray
    jacobian_state: np.ndarray
    jacobian_parameters: np.ndarray
    jacobian_log_parameters: np.ndarray
    jacobian_velocity_x: np.ndarray
    jacobian_velocity_y: np.ndarray


@dataclass(frozen=True)
class StabilityReport:
    """Substep count and CFL ratios for a single source-frame interval."""

    substeps: int
    dt: float
    dt_substep: float
    advection_cfl: float
    diffusion_cfl_x: float
    diffusion_cfl_y: float
    positivity_cfl: float
    limits_satisfied: bool


def _validate_grid(grid: np.ndarray) -> tuple[int, int]:
    if grid.ndim != 2 or min(grid.shape) < 3:
        raise ValueError("PDE fields and velocity maps must be 2-D and at least 3×3")
    if not np.isfinite(grid).all():
        raise ValueError("PDE inputs must contain only finite values")
    return int(grid.shape[0]), int(grid.shape[1])


def _validate_scalars(
    diffusion: float, decay: float, dx: float, dy: float
) -> tuple[float, float, float, float]:
    diffusion = float(diffusion)
    decay = float(decay)
    dx = float(dx)
    dy = float(dy)
    if not np.isfinite([diffusion, decay, dx, dy]).all():
        raise ValueError("PDE coefficients and grid spacing must be finite")
    if diffusion < 0 or decay < 0:
        raise ValueError("diffusion and decay must be non-negative")
    if dx <= 0 or dy <= 0:
        raise ValueError("dx and dy must be positive")
    return diffusion, decay, dx, dy


def _velocity_maps(
    velocity_x: np.ndarray | float,
    velocity_y: np.ndarray | float,
    shape: tuple[int, int],
    boundary: str,
) -> tuple[np.ndarray, np.ndarray]:
    if boundary != "no_flux":
        raise ValueError(f"Unsupported PDE boundary condition: {boundary!r}")
    height, width = shape
    vx = np.broadcast_to(np.asarray(velocity_x, dtype=np.float64), shape).copy()
    vy = np.broadcast_to(np.asarray(velocity_y, dtype=np.float64), shape).copy()
    if not np.isfinite(vx).all() or not np.isfinite(vy).all():
        raise ValueError("velocity fields must contain only finite values")
    # Impermeable edges: remove only the velocity component normal to each edge.
    vx[:, 0] = 0.0
    vx[:, width - 1] = 0.0
    vy[0, :] = 0.0
    vy[height - 1, :] = 0.0
    return vx, vy


def _spatial_operators(
    velocity_x: np.ndarray,
    velocity_y: np.ndarray,
    *,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create upwind gradients and a reflected-ghost Neumann Laplacian."""
    height, width = velocity_x.shape
    size = height * width
    gx = np.zeros((size, size), dtype=np.float64)
    gy = np.zeros((size, size), dtype=np.float64)
    lap = np.zeros((size, size), dtype=np.float64)

    def index(row: int, col: int) -> int:
        return row * width + col

    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dx2 = inv_dx * inv_dx
    inv_dy2 = inv_dy * inv_dy
    for row in range(height):
        for col in range(width):
            current = index(row, col)
            speed_x = velocity_x[row, col]
            if speed_x > 0.0 and col > 0:
                gx[current, current] = inv_dx
                gx[current, index(row, col - 1)] = -inv_dx
            elif speed_x < 0.0 and col < width - 1:
                gx[current, index(row, col + 1)] = inv_dx
                gx[current, current] = -inv_dx

            speed_y = velocity_y[row, col]
            if speed_y > 0.0 and row > 0:
                gy[current, current] = inv_dy
                gy[current, index(row - 1, col)] = -inv_dy
            elif speed_y < 0.0 and row < height - 1:
                gy[current, index(row + 1, col)] = inv_dy
                gy[current, current] = -inv_dy

            if col == 0:
                lap[current, current] -= 2.0 * inv_dx2
                lap[current, index(row, col + 1)] += 2.0 * inv_dx2
            elif col == width - 1:
                lap[current, current] -= 2.0 * inv_dx2
                lap[current, index(row, col - 1)] += 2.0 * inv_dx2
            else:
                lap[current, current] -= 2.0 * inv_dx2
                lap[current, index(row, col - 1)] += inv_dx2
                lap[current, index(row, col + 1)] += inv_dx2

            if row == 0:
                lap[current, current] -= 2.0 * inv_dy2
                lap[current, index(row + 1, col)] += 2.0 * inv_dy2
            elif row == height - 1:
                lap[current, current] -= 2.0 * inv_dy2
                lap[current, index(row - 1, col)] += 2.0 * inv_dy2
            else:
                lap[current, current] -= 2.0 * inv_dy2
                lap[current, index(row - 1, col)] += inv_dy2
                lap[current, index(row + 1, col)] += inv_dy2
    return gx, gy, lap


def build_operator(
    velocity_x: np.ndarray | float,
    velocity_y: np.ndarray | float,
    diffusion: float,
    decay: float,
    *,
    shape: tuple[int, int] | None = None,
    dx: float,
    dy: float,
    boundary: str = "no_flux",
) -> PDEOperators:
    """Build ``L`` for ``dq/dt = -u*q_x - v*q_y + D*lap(q) - λ*q``.

    Velocities are supplied in normalized ROI coordinates per second; ``dx``
    and ``dy`` use the same normalized coordinates. The upwind advection
    stencil and reflected-ghost Laplacian have non-negative off-diagonal
    generator entries. ``boundary='no_flux'`` zeroes normal edge velocities
    and applies homogeneous Neumann diffusion boundaries.
    """
    diffusion, decay, dx, dy = _validate_scalars(diffusion, decay, dx, dy)
    if shape is None:
        if np.ndim(velocity_x) == 0 or np.ndim(velocity_y) == 0:
            raise ValueError("shape is required when either velocity is scalar")
        shape = np.asarray(velocity_x).shape
    if len(shape) != 2 or min(shape) < 3:
        raise ValueError("shape must be a 2-D grid with both dimensions at least 3")
    vx, vy = _velocity_maps(velocity_x, velocity_y, shape, boundary)
    gx, gy, lap = _spatial_operators(vx, vy, dx=dx, dy=dy)
    flat_u = vx.reshape(-1)
    flat_v = vy.reshape(-1)
    generator = (
        -flat_u[:, None] * gx
        - flat_v[:, None] * gy
        + diffusion * lap
        - decay * np.eye(vx.size, dtype=np.float64)
    )
    return PDEOperators(generator, gx, gy, lap, vx, vy)


def linearize_step(
    field: np.ndarray,
    velocity_x: np.ndarray | float,
    velocity_y: np.ndarray | float,
    diffusion: float,
    decay: float,
    dt: float,
    *,
    dx: float,
    dy: float,
    boundary: str = "no_flux",
) -> PDELinearization:
    """Apply one Euler step and return analytic state/parameter Jacobians.

    Parameter Jacobians are ordered ``[diffusion, decay]``; log-parameter
    Jacobians are ordered ``[log(diffusion), log(decay)]``. Velocity Jacobians
    are with respect to each input grid value while holding its upwind branch
    fixed (the derivative is piecewise-defined at zero velocity).
    """
    q = np.asarray(field, dtype=np.float64)
    height, width = _validate_grid(q)
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    operators = build_operator(
        velocity_x,
        velocity_y,
        diffusion,
        decay,
        shape=(height, width),
        dx=dx,
        dy=dy,
        boundary=boundary,
    )
    flat_q = q.reshape(-1)
    n = flat_q.size
    lap_q = operators.laplacian @ flat_q
    grad_x_q = operators.gradient_x @ flat_q
    grad_y_q = operators.gradient_y @ flat_q
    operator = operators.generator
    next_flat = flat_q + dt * (operator @ flat_q)
    jacobian_parameters = dt * np.column_stack((lap_q, -flat_q))
    jacobian_log_parameters = jacobian_parameters * np.asarray(
        [float(diffusion), float(decay)], dtype=np.float64
    )[None, :]
    jacobian_u = np.diag(-dt * grad_x_q)
    jacobian_v = np.diag(-dt * grad_y_q)
    # Normal edge velocities are constrained to zero by the boundary model.
    effective_u = operators.velocity_x_effective.reshape(height, width)
    effective_v = operators.velocity_y_effective.reshape(height, width)
    constrained_u = np.zeros((height, width), dtype=bool)
    constrained_u[:, 0] = constrained_u[:, -1] = True
    constrained_v = np.zeros((height, width), dtype=bool)
    constrained_v[0, :] = constrained_v[-1, :] = True
    jacobian_u[np.flatnonzero(constrained_u.reshape(-1)), np.flatnonzero(constrained_u.reshape(-1))] = 0.0
    jacobian_v[np.flatnonzero(constrained_v.reshape(-1)), np.flatnonzero(constrained_v.reshape(-1))] = 0.0
    # Keep these references explicit for easier inspection/debugging of maps.
    del effective_u, effective_v
    return PDELinearization(
        field=next_flat.reshape(height, width),
        operator=operator,
        jacobian_state=np.eye(n, dtype=np.float64) + dt * operator,
        jacobian_parameters=jacobian_parameters,
        jacobian_log_parameters=jacobian_log_parameters,
        jacobian_velocity_x=jacobian_u,
        jacobian_velocity_y=jacobian_v,
    )


def stability_report(
    velocity_x: np.ndarray | float,
    velocity_y: np.ndarray | float,
    diffusion: float,
    decay: float,
    dt: float,
    *,
    shape: tuple[int, int],
    dx: float,
    dy: float,
    advection_cfl_limit: float = 0.5,
    diffusion_cfl_limit_per_axis: float = 0.25,
    positivity_cfl_limit: float = 0.9,
    max_substeps: int = 64,
    boundary: str = "no_flux",
) -> StabilityReport:
    """Select substeps satisfying advection, diffusion, and positivity bounds."""
    diffusion, decay, dx, dy = _validate_scalars(diffusion, decay, dx, dy)
    dt = float(dt)
    limits = np.asarray(
        [advection_cfl_limit, diffusion_cfl_limit_per_axis, positivity_cfl_limit],
        dtype=np.float64,
    )
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(limits).all() or np.any(limits <= 0) or np.any(limits > 1):
        raise ValueError("CFL limits must be finite values in (0, 1]")
    if max_substeps < 1:
        raise ValueError("max_substeps must be at least one")
    operators = build_operator(
        velocity_x,
        velocity_y,
        diffusion,
        decay,
        shape=shape,
        dx=dx,
        dy=dy,
        boundary=boundary,
    )
    vx = operators.velocity_x_effective
    vy = operators.velocity_y_effective
    max_advection_rate = float(np.max(np.abs(vx) / dx + np.abs(vy) / dy))
    max_exit_rate = float(np.max(-np.diag(operators.generator)))
    count = max(
        1,
        math.ceil(dt * max_advection_rate / advection_cfl_limit),
        math.ceil(dt * diffusion / (dx * dx * diffusion_cfl_limit_per_axis)),
        math.ceil(dt * diffusion / (dy * dy * diffusion_cfl_limit_per_axis)),
        math.ceil(dt * max_exit_rate / positivity_cfl_limit),
    )
    if count > max_substeps:
        raise ValueError(
            f"Stable integration needs {count} substeps; configured maximum is "
            f"{max_substeps}. Reduce dt or the model coefficients."
        )
    dt_substep = dt / count
    advection_cfl = dt_substep * max_advection_rate
    diffusion_cfl_x = dt_substep * diffusion / (dx * dx)
    diffusion_cfl_y = dt_substep * diffusion / (dy * dy)
    positivity_cfl = dt_substep * max_exit_rate
    tolerance = 1e-12
    stable = (
        advection_cfl <= advection_cfl_limit + tolerance
        and diffusion_cfl_x <= diffusion_cfl_limit_per_axis + tolerance
        and diffusion_cfl_y <= diffusion_cfl_limit_per_axis + tolerance
        and positivity_cfl <= positivity_cfl_limit + tolerance
    )
    return StabilityReport(
        substeps=count,
        dt=dt,
        dt_substep=dt_substep,
        advection_cfl=advection_cfl,
        diffusion_cfl_x=diffusion_cfl_x,
        diffusion_cfl_y=diffusion_cfl_y,
        positivity_cfl=positivity_cfl,
        limits_satisfied=stable,
    )


def simulate_interval(
    field: np.ndarray,
    velocity_x: np.ndarray | float,
    velocity_y: np.ndarray | float,
    diffusion: float,
    decay: float,
    dt: float,
    *,
    dx: float,
    dy: float,
    advection_cfl_limit: float = 0.5,
    diffusion_cfl_limit_per_axis: float = 0.25,
    positivity_cfl_limit: float = 0.9,
    max_substeps: int = 64,
    boundary: str = "no_flux",
) -> tuple[np.ndarray, StabilityReport]:
    """Advance one frame interval with stable explicit-Euler substeps."""
    q = np.asarray(field, dtype=np.float64).copy()
    shape = _validate_grid(q)
    report = stability_report(
        velocity_x,
        velocity_y,
        diffusion,
        decay,
        dt,
        shape=shape,
        dx=dx,
        dy=dy,
        advection_cfl_limit=advection_cfl_limit,
        diffusion_cfl_limit_per_axis=diffusion_cfl_limit_per_axis,
        positivity_cfl_limit=positivity_cfl_limit,
        max_substeps=max_substeps,
        boundary=boundary,
    )
    if not report.limits_satisfied:
        raise RuntimeError("Internal stability calculation returned an unsafe step")
    for _ in range(report.substeps):
        q = linearize_step(
            q,
            velocity_x,
            velocity_y,
            diffusion,
            decay,
            report.dt_substep,
            dx=dx,
            dy=dy,
            boundary=boundary,
        ).field
        if float(q.min()) < -1e-10:
            raise FloatingPointError(
                "Stable positive-coefficient PDE step produced a negative field; "
                "check operator or boundary settings."
            )
        # Remove only negative round-off after the positivity invariant check.
        q = np.maximum(q, 0.0)
    return q, report
