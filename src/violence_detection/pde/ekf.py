"""Parameter-only and joint-state extended Kalman filters for PDE motion fields."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from violence_detection.pde.model import linearize_step, stability_report


@dataclass(frozen=True)
class EKFConfig:
    """Numerical settings; variances are in the corresponding state units."""

    initial_velocity_x: float = 0.05
    initial_velocity_y: float = -0.05
    initial_diffusion: float = 0.02
    initial_decay: float = 0.15
    initial_velocity_variance: float = 0.04
    initial_log_parameter_variance: float = 0.5
    velocity_process_variance: float = 1.0e-5
    log_parameter_process_variance: float = 1.0e-4
    field_initial_variance: float = 0.25
    field_process_variance: float = 1.0e-4
    observation_variance: float = 0.03
    advection_cfl_limit: float = 0.5
    diffusion_cfl_limit_per_axis: float = 0.25
    positivity_cfl_limit: float = 0.9
    max_substeps: int = 64
    covariance_jitter: float = 1.0e-9
    maximum_velocity_abs: float = 1.0
    minimum_diffusion: float = 1.0e-5
    maximum_diffusion: float = 0.2
    minimum_decay: float = 1.0e-5
    maximum_decay: float = 5.0

    def __post_init__(self) -> None:
        if not np.isfinite([self.initial_velocity_x, self.initial_velocity_y]).all():
            raise ValueError("initial velocity values must be finite")
        positive = (
            self.initial_diffusion,
            self.initial_decay,
            self.initial_velocity_variance,
            self.initial_log_parameter_variance,
            self.field_initial_variance,
            self.observation_variance,
            self.covariance_jitter,
            self.maximum_velocity_abs,
            self.minimum_diffusion,
            self.maximum_diffusion,
            self.minimum_decay,
            self.maximum_decay,
        )
        nonnegative = (
            self.velocity_process_variance,
            self.log_parameter_process_variance,
            self.field_process_variance,
        )
        if any(not np.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("initial positive parameters and variances must be > 0")
        if any(not np.isfinite(value) or value < 0 for value in nonnegative):
            raise ValueError("process variances must be finite and non-negative")
        if self.max_substeps < 1:
            raise ValueError("max_substeps must be >= 1")
        if self.minimum_diffusion >= self.maximum_diffusion:
            raise ValueError("minimum_diffusion must be below maximum_diffusion")
        if self.minimum_decay >= self.maximum_decay:
            raise ValueError("minimum_decay must be below maximum_decay")


@dataclass(frozen=True)
class EKFResult:
    """Filter trajectories and consistency diagnostics for a sequence."""

    parameter_mean: np.ndarray
    parameter_covariance: np.ndarray
    state_covariance: np.ndarray | None
    predicted_fields: np.ndarray
    filtered_fields: np.ndarray | None
    innovations: np.ndarray
    nis: np.ndarray
    parameter_nees: np.ndarray | None
    state_nees: np.ndarray | None
    parameter_bound_hit: np.ndarray

    @property
    def parameter_std(self) -> np.ndarray:
        diagonal = np.diagonal(self.parameter_covariance, axis1=-2, axis2=-1)
        return np.sqrt(np.maximum(diagonal, 0.0))


@dataclass(frozen=True)
class ConsistencySummary:
    """NIS/NEES sample means and their expected chi-square degrees of freedom."""

    nis_mean: float
    nis_dof: int
    nis_ratio: float
    parameter_nees_mean: float | None
    parameter_nees_dof: int
    parameter_nees_ratio: float | None
    state_nees_mean: float | None
    state_nees_dof: int | None
    state_nees_ratio: float | None


def _initial_parameters(config: EKFConfig) -> np.ndarray:
    return np.asarray(
        [
            config.initial_velocity_x,
            config.initial_velocity_y,
            np.log(config.initial_diffusion),
            np.log(config.initial_decay),
        ],
        dtype=np.float64,
    )


def load_ekf_config(path: str | Path = "configs/pde_ekf.yaml") -> EKFConfig:
    """Read the PDE/EKF numerical settings from the project's YAML config."""
    import yaml

    data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    pde = data.get("pde", {})
    ekf = data.get("ekf", {})
    stability = pde.get("stability", {})
    return EKFConfig(
        initial_velocity_x=float(ekf.get("initial_velocity_x", 0.05)),
        initial_velocity_y=float(ekf.get("initial_velocity_y", -0.05)),
        initial_diffusion=float(pde.get("diffusion", {}).get("initial_value", 0.02)),
        initial_decay=float(pde.get("decay", {}).get("initial_value", 0.15)),
        initial_velocity_variance=float(ekf.get("initial_velocity_variance", 0.04)),
        initial_log_parameter_variance=float(
            ekf.get("initial_log_parameter_variance", 0.5)
        ),
        velocity_process_variance=float(ekf.get("velocity_process_variance", 1e-5)),
        log_parameter_process_variance=float(
            ekf.get("log_parameter_process_variance", 1e-4)
        ),
        field_initial_variance=float(ekf.get("initial_field_variance", 0.25)),
        field_process_variance=float(ekf.get("field_process_variance", 1e-4)),
        observation_variance=float(ekf.get("observation_variance", 4e-4)),
        advection_cfl_limit=float(stability.get("advection_cfl_limit", 0.5)),
        diffusion_cfl_limit_per_axis=float(
            stability.get("diffusion_cfl_limit_per_axis", 0.25)
        ),
        positivity_cfl_limit=float(stability.get("positivity_cfl_limit", 0.9)),
        max_substeps=int(stability.get("max_substeps_per_frame", 64)),
        covariance_jitter=float(ekf.get("covariance_jitter", 1e-9)),
        maximum_velocity_abs=float(ekf.get("maximum_velocity_abs", 1.0)),
        minimum_diffusion=float(ekf.get("minimum_diffusion", 1e-5)),
        maximum_diffusion=float(ekf.get("maximum_diffusion", 0.2)),
        minimum_decay=float(ekf.get("minimum_decay", 1e-5)),
        maximum_decay=float(ekf.get("maximum_decay", 5.0)),
    )


def _coefficients(theta: np.ndarray) -> tuple[float, float, float, float]:
    # Clip log-coefficients only to keep exp finite during poor initial guesses.
    return (
        float(theta[0]),
        float(theta[1]),
        float(np.exp(np.clip(theta[2], -20.0, 5.0))),
        float(np.exp(np.clip(theta[3], -20.0, 5.0))),
    )


def _bound_parameters(theta: np.ndarray, config: EKFConfig) -> tuple[np.ndarray, bool]:
    values = np.asarray(theta, dtype=np.float64)
    lower = np.asarray(
        [
            -config.maximum_velocity_abs,
            -config.maximum_velocity_abs,
            np.log(config.minimum_diffusion),
            np.log(config.minimum_decay),
        ]
    )
    upper = np.asarray(
        [
            config.maximum_velocity_abs,
            config.maximum_velocity_abs,
            np.log(config.maximum_diffusion),
            np.log(config.maximum_decay),
        ]
    )
    bounded = np.clip(values, lower, upper)
    return bounded, bool(np.any(bounded != values))


def _transition_and_jacobian(
    field: np.ndarray,
    theta: np.ndarray,
    dt: float,
    *,
    dx: float,
    dy: float,
    config: EKFConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return field transition and its derivatives wrt q and four parameters."""
    u, v, diffusion, decay = _coefficients(theta)
    report = stability_report(
        u,
        v,
        diffusion,
        decay,
        dt,
        shape=field.shape,
        dx=dx,
        dy=dy,
        advection_cfl_limit=config.advection_cfl_limit,
        diffusion_cfl_limit_per_axis=config.diffusion_cfl_limit_per_axis,
        positivity_cfl_limit=config.positivity_cfl_limit,
        max_substeps=config.max_substeps,
    )
    q = np.asarray(field, dtype=np.float64)
    size = q.size
    state_jacobian = np.eye(size, dtype=np.float64)
    parameter_jacobian = np.zeros((size, 4), dtype=np.float64)
    for _ in range(report.substeps):
        step = linearize_step(
            q,
            u,
            v,
            diffusion,
            decay,
            report.dt_substep,
            dx=dx,
            dy=dy,
        )
        local_parameters = np.column_stack(
            (
                step.jacobian_velocity_x.sum(axis=1),
                step.jacobian_velocity_y.sum(axis=1),
                step.jacobian_log_parameters,
            )
        )
        parameter_jacobian = (
            step.jacobian_state @ parameter_jacobian + local_parameters
        )
        state_jacobian = step.jacobian_state @ state_jacobian
        q = step.field
    return q, state_jacobian, parameter_jacobian


def _process_covariance(config: EKFConfig) -> np.ndarray:
    diagonal = [
        config.velocity_process_variance,
        config.velocity_process_variance,
        config.log_parameter_process_variance,
        config.log_parameter_process_variance,
    ]
    return np.diag(diagonal)


def _nis_parameter_update(
    covariance: np.ndarray, jacobian: np.ndarray, innovation: np.ndarray, variance: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Information-form update for a four-state filter with many pixel readings."""
    prior_information = np.linalg.inv(covariance)
    posterior_covariance = np.linalg.inv(
        prior_information + (jacobian.T @ jacobian) / variance
    )
    delta = posterior_covariance @ (jacobian.T @ innovation) / variance
    solved = innovation / variance - (
        jacobian
        @ (posterior_covariance @ (jacobian.T @ innovation))
        / (variance * variance)
    )
    nis = float(innovation @ solved)
    posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.T)
    return delta, posterior_covariance, max(nis, 0.0)


def _parameter_nees(theta: np.ndarray, covariance: np.ndarray, truth: np.ndarray) -> float:
    error = theta - truth
    return float(error @ np.linalg.solve(covariance, error))


def run_parameter_only_ekf(
    observations: np.ndarray,
    dt: float | np.ndarray,
    *,
    config: EKFConfig = EKFConfig(),
    dx: float | None = None,
    dy: float | None = None,
    true_parameters: np.ndarray | None = None,
) -> EKFResult:
    """Step A: estimate uniform ``u,v`` and positive ``D,lambda`` from fields.

    The previous observed field is treated as the known input at each update;
    only the four global parameters are in the filter state. Supply truth in
    `[u, v, log(D), log(lambda)]` order to calculate parameter NEES.
    """
    fields = np.asarray(observations, dtype=np.float64)
    if fields.ndim != 3 or fields.shape[0] < 2 or min(fields.shape[1:]) < 3:
        raise ValueError("observations must have shape [frames>=2, height>=3, width>=3]")
    if not np.isfinite(fields).all():
        raise ValueError("observations must be finite")
    steps = np.broadcast_to(np.asarray(dt, dtype=np.float64), (fields.shape[0] - 1,))
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("dt values must be finite and positive")
    height, width = fields.shape[1:]
    dx = float(dx if dx is not None else 1.0 / (width - 1))
    dy = float(dy if dy is not None else 1.0 / (height - 1))
    truth = None if true_parameters is None else np.asarray(true_parameters, dtype=float)
    if truth is not None and truth.shape != (4,):
        raise ValueError("true_parameters must be [u, v, log(D), log(lambda)]")

    theta = _initial_parameters(config)
    covariance = np.diag(
        [
            config.initial_velocity_variance,
            config.initial_velocity_variance,
            config.initial_log_parameter_variance,
            config.initial_log_parameter_variance,
        ]
    )
    process = _process_covariance(config)
    count, size = len(steps), height * width
    means = np.empty((count, 4), dtype=np.float64)
    covariances = np.empty((count, 4, 4), dtype=np.float64)
    predicted = np.empty((count, height, width), dtype=np.float32)
    innovations = np.empty((count, size), dtype=np.float32)
    nis_values = np.empty(count, dtype=np.float64)
    nees_values = np.full(count, np.nan, dtype=np.float64) if truth is not None else None
    bounds_hit = np.zeros(count, dtype=bool)

    for index, step_dt in enumerate(steps):
        covariance = covariance + process
        prediction, _, h_theta = _transition_and_jacobian(
            fields[index], theta, float(step_dt), dx=dx, dy=dy, config=config
        )
        innovation = fields[index + 1].reshape(-1) - prediction.reshape(-1)
        delta, covariance, nis = _nis_parameter_update(
            covariance, h_theta, innovation, config.observation_variance
        )
        theta, bounds_hit[index] = _bound_parameters(theta + delta, config)
        if not np.isfinite(theta).all() or not np.isfinite(covariance).all():
            raise FloatingPointError(f"non-finite parameter EKF state at step {index}")
        predicted[index] = prediction
        innovations[index] = innovation
        nis_values[index] = nis
        means[index] = theta
        covariances[index] = covariance
        if nees_values is not None:
            nees_values[index] = _parameter_nees(theta, covariance, truth)
    return EKFResult(
        parameter_mean=means,
        parameter_covariance=covariances,
        state_covariance=None,
        predicted_fields=predicted,
        filtered_fields=None,
        innovations=innovations,
        nis=nis_values,
        parameter_nees=nees_values,
        state_nees=None,
        parameter_bound_hit=bounds_hit,
    )


def run_joint_ekf(
    observations: np.ndarray,
    dt: float | np.ndarray,
    *,
    config: EKFConfig = EKFConfig(),
    dx: float | None = None,
    dy: float | None = None,
    true_parameters: np.ndarray | None = None,
    true_fields: np.ndarray | None = None,
) -> EKFResult:
    """Step B: jointly filter a 16×16 field and its four global parameters.

    The state is `[q.flatten(), u, v, log(D), log(lambda)]` (260 values on the
    configured 16×16 grid). The full covariance is retained so field/parameter
    cross-covariances can inform each update.
    """
    fields = np.asarray(observations, dtype=np.float64)
    if fields.ndim != 3 or fields.shape[0] < 2 or min(fields.shape[1:]) < 3:
        raise ValueError("observations must have shape [frames>=2, height>=3, width>=3]")
    if not np.isfinite(fields).all():
        raise ValueError("observations must be finite")
    steps = np.broadcast_to(np.asarray(dt, dtype=np.float64), (fields.shape[0] - 1,))
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("dt values must be finite and positive")
    height, width = fields.shape[1:]
    dx = float(dx if dx is not None else 1.0 / (width - 1))
    dy = float(dy if dy is not None else 1.0 / (height - 1))
    truth = None if true_parameters is None else np.asarray(true_parameters, dtype=float)
    if truth is not None and truth.shape != (4,):
        raise ValueError("true_parameters must be [u, v, log(D), log(lambda)]")
    if true_fields is not None:
        true_fields = np.asarray(true_fields, dtype=np.float64)
        if true_fields.shape != fields.shape:
            raise ValueError("true_fields must have the same shape as observations")

    size = height * width
    state_size = size + 4
    theta = _initial_parameters(config)
    state = np.concatenate((fields[0].reshape(-1), theta))
    covariance = np.diag(
        [config.field_initial_variance] * size
        + [
            config.initial_velocity_variance,
            config.initial_velocity_variance,
            config.initial_log_parameter_variance,
            config.initial_log_parameter_variance,
        ]
    )
    process = np.diag(
        [config.field_process_variance] * size
        + [
            config.velocity_process_variance,
            config.velocity_process_variance,
            config.log_parameter_process_variance,
            config.log_parameter_process_variance,
        ]
    )
    count = len(steps)
    means = np.empty((count, 4), dtype=np.float64)
    covariances = np.empty((count, 4, 4), dtype=np.float64)
    state_covariances = np.empty((count, state_size, state_size), dtype=np.float32)
    predicted = np.empty((count, height, width), dtype=np.float32)
    filtered = np.empty_like(predicted)
    innovations = np.empty((count, size), dtype=np.float32)
    nis_values = np.empty(count, dtype=np.float64)
    nees_values = np.full(count, np.nan, dtype=np.float64) if truth is not None else None
    state_nees_values = (
        np.full(count, np.nan, dtype=np.float64) if truth is not None else None
    )
    bounds_hit = np.zeros(count, dtype=bool)
    observation_noise = config.observation_variance

    for index, step_dt in enumerate(steps):
        q = state[:size].reshape(height, width)
        theta = state[size:]
        field_prediction, state_jacobian, parameter_jacobian = (
            _transition_and_jacobian(
                q, theta, float(step_dt), dx=dx, dy=dy, config=config
            )
        )
        transition_jacobian = np.eye(state_size, dtype=np.float64)
        transition_jacobian[:size, :size] = state_jacobian
        transition_jacobian[:size, size:] = parameter_jacobian
        state_prediction = np.concatenate((field_prediction.reshape(-1), theta))
        covariance_prediction = (
            transition_jacobian @ covariance @ transition_jacobian.T + process
        )
        covariance_prediction = 0.5 * (
            covariance_prediction + covariance_prediction.T
        )
        cross_covariance = covariance_prediction[:, :size]
        innovation_covariance = (
            covariance_prediction[:size, :size]
            + (observation_noise + config.covariance_jitter) * np.eye(size)
        )
        innovation = fields[index + 1].reshape(-1) - state_prediction[:size]
        try:
            solved_innovation = np.linalg.solve(innovation_covariance, innovation)
            gain = np.linalg.solve(
                innovation_covariance, cross_covariance.T
            ).T
        except np.linalg.LinAlgError as error:
            raise FloatingPointError(
                f"singular joint EKF innovation covariance at step {index}"
            ) from error
        state = state_prediction + gain @ innovation
        state[size:], bounds_hit[index] = _bound_parameters(state[size:], config)
        covariance = covariance_prediction - gain @ cross_covariance.T
        covariance = 0.5 * (covariance + covariance.T)
        covariance.flat[:: state_size + 1] += config.covariance_jitter
        if not np.isfinite(state).all() or not np.isfinite(covariance).all():
            raise FloatingPointError(f"non-finite joint EKF state at step {index}")

        predicted[index] = field_prediction
        filtered[index] = state[:size].reshape(height, width)
        innovations[index] = innovation
        nis_values[index] = max(float(innovation @ solved_innovation), 0.0)
        means[index] = state[size:]
        covariances[index] = covariance[size:, size:]
        state_covariances[index] = covariance.astype(np.float32)
        if nees_values is not None:
            truth_field = (
                true_fields[index + 1].reshape(-1)
                if true_fields is not None
                else fields[index + 1].reshape(-1)
            )
            truth_state = np.concatenate((truth_field, truth))
            error = state - truth_state
            parameter_error = state[size:] - truth
            nees_values[index] = float(
                parameter_error
                @ np.linalg.solve(covariance[size:, size:], parameter_error)
            )
            state_nees_values[index] = float(
                error @ np.linalg.solve(covariance, error)
            )
    return EKFResult(
        parameter_mean=means,
        parameter_covariance=covariances,
        state_covariance=state_covariances,
        predicted_fields=predicted,
        filtered_fields=filtered,
        innovations=innovations,
        nis=nis_values,
        parameter_nees=nees_values,
        state_nees=state_nees_values,
        parameter_bound_hit=bounds_hit,
    )


def summarize_consistency(result: EKFResult, *, nis_dof: int) -> ConsistencySummary:
    """Summarize mean NIS/NEES ratios against their expected degrees of freedom."""
    if nis_dof < 1:
        raise ValueError("nis_dof must be >= 1")
    finite_nis = result.nis[np.isfinite(result.nis)]
    if not len(finite_nis):
        raise ValueError("result contains no finite NIS values")
    nis_mean = float(finite_nis.mean())
    if result.parameter_nees is None:
        nees_mean = None
        nees_dof = 4
        nees_ratio = None
    else:
        finite_nees = result.parameter_nees[np.isfinite(result.parameter_nees)]
        if not len(finite_nees):
            nees_mean = None
            nees_dof = 4
            nees_ratio = None
        else:
            nees_mean = float(finite_nees.mean())
            nees_dof = 4
            nees_ratio = nees_mean / nees_dof
    if result.state_nees is None:
        state_nees_mean = None
        state_nees_dof = None
        state_nees_ratio = None
    else:
        finite_state_nees = result.state_nees[np.isfinite(result.state_nees)]
        if not len(finite_state_nees):
            state_nees_mean = None
            state_nees_dof = None
            state_nees_ratio = None
        else:
            state_nees_mean = float(finite_state_nees.mean())
            state_nees_dof = int(result.filtered_fields.shape[1] * result.filtered_fields.shape[2] + 4)
            state_nees_ratio = state_nees_mean / state_nees_dof
    return ConsistencySummary(
        nis_mean=nis_mean,
        nis_dof=nis_dof,
        nis_ratio=nis_mean / nis_dof,
        parameter_nees_mean=nees_mean,
        parameter_nees_dof=nees_dof,
        parameter_nees_ratio=nees_ratio,
        state_nees_mean=state_nees_mean,
        state_nees_dof=state_nees_dof,
        state_nees_ratio=state_nees_ratio,
    )


def identifiability_report(
    observations: np.ndarray,
    parameters: np.ndarray,
    dt: float,
    *,
    dx: float | None = None,
    dy: float | None = None,
    config: EKFConfig = EKFConfig(),
) -> dict[str, float | bool]:
    """Measure local D/lambda sensitivity correlation and conditioning."""
    fields = np.asarray(observations, dtype=np.float64)
    theta = np.asarray(parameters, dtype=np.float64)
    if fields.ndim != 3 or fields.shape[0] < 2 or theta.shape != (4,):
        raise ValueError("expected [frames,height,width] observations and 4 parameters")
    height, width = fields.shape[1:]
    dx = float(dx if dx is not None else 1.0 / (width - 1))
    dy = float(dy if dy is not None else 1.0 / (height - 1))
    sensitivities = []
    for current in fields[:-1]:
        _, _, jacobian = _transition_and_jacobian(
            current, theta, dt, dx=dx, dy=dy, config=config
        )
        sensitivities.append(jacobian[:, 2:4])
    design = np.concatenate(sensitivities, axis=0)
    norms = np.linalg.norm(design, axis=0)
    if np.any(norms < 1e-12):
        correlation = 1.0 if np.all(norms < 1e-12) else 0.0
        condition = float("inf")
    else:
        normalized = design / norms
        correlation = float(np.clip(normalized[:, 0] @ normalized[:, 1], -1, 1))
        singular = np.linalg.svd(normalized, compute_uv=False)
        condition = float(singular[0] / max(singular[-1], 1e-12))
    return {
        "logD_loglambda_correlation": correlation,
        "sensitivity_condition_number": condition,
        "strongly_correlated": abs(correlation) >= 0.95 or condition >= 30.0,
        "diffusion_sensitivity_norm": float(norms[0]),
        "decay_sensitivity_norm": float(norms[1]),
    }
