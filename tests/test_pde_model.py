import numpy as np
import pytest

from violence_detection.pde.model import (
    linearize_step,
    simulate_interval,
    stability_report,
)
from violence_detection.pde.synthetic import generate_sequence


def _example():
    rng = np.random.default_rng(17)
    height, width = 5, 6
    q = rng.uniform(0.1, 0.8, size=(height, width))
    vx = rng.uniform(0.04, 0.16, size=(height, width))
    vy = rng.uniform(-0.12, -0.03, size=(height, width))
    return q, vx, vy


def test_state_jacobian_matches_finite_differences():
    q, vx, vy = _example()
    result = linearize_step(
        q, vx, vy, 0.015, 0.12, 0.002, dx=0.2, dy=0.25
    )
    epsilon = 1e-6
    numerical = np.empty_like(result.jacobian_state)
    for index in range(q.size):
        plus = q.copy().reshape(-1)
        minus = q.copy().reshape(-1)
        plus[index] += epsilon
        minus[index] -= epsilon
        f_plus = linearize_step(
            plus.reshape(q.shape), vx, vy, 0.015, 0.12, 0.002, dx=0.2, dy=0.25
        ).field.reshape(-1)
        f_minus = linearize_step(
            minus.reshape(q.shape), vx, vy, 0.015, 0.12, 0.002, dx=0.2, dy=0.25
        ).field.reshape(-1)
        numerical[:, index] = (f_plus - f_minus) / (2 * epsilon)
    np.testing.assert_allclose(result.jacobian_state, numerical, rtol=1e-7, atol=1e-8)


def test_log_parameter_jacobians_match_finite_differences():
    q, vx, vy = _example()
    diffusion, decay, dt = 0.015, 0.12, 0.002
    result = linearize_step(q, vx, vy, diffusion, decay, dt, dx=0.2, dy=0.25)
    epsilon = 1e-6
    numerical = []
    for parameter in (diffusion, decay):
        plus = linearize_step(
            q,
            vx,
            vy,
            diffusion * np.exp(epsilon) if parameter == diffusion else diffusion,
            decay * np.exp(epsilon) if parameter == decay else decay,
            dt,
            dx=0.2,
            dy=0.25,
        ).field
        minus = linearize_step(
            q,
            vx,
            vy,
            diffusion * np.exp(-epsilon) if parameter == diffusion else diffusion,
            decay * np.exp(-epsilon) if parameter == decay else decay,
            dt,
            dx=0.2,
            dy=0.25,
        ).field
        numerical.append(((plus - minus) / (2 * epsilon)).reshape(-1))
    numerical_jacobian = np.column_stack(numerical)
    np.testing.assert_allclose(
        result.jacobian_log_parameters, numerical_jacobian, rtol=1e-6, atol=1e-8
    )


def test_velocity_jacobians_match_finite_differences_interior():
    q, vx, vy = _example()
    dt, epsilon = 0.002, 1e-6
    result = linearize_step(q, vx, vy, 0.0, 0.0, dt, dx=0.2, dy=0.25)
    row, col = 2, 2
    plus_x, minus_x = vx.copy(), vx.copy()
    plus_x[row, col] += epsilon
    minus_x[row, col] -= epsilon
    derivative_x = (
        linearize_step(q, plus_x, vy, 0.0, 0.0, dt, dx=0.2, dy=0.25).field
        - linearize_step(q, minus_x, vy, 0.0, 0.0, dt, dx=0.2, dy=0.25).field
    ) / (2 * epsilon)
    plus_y, minus_y = vy.copy(), vy.copy()
    plus_y[row, col] += epsilon
    minus_y[row, col] -= epsilon
    derivative_y = (
        linearize_step(q, vx, plus_y, 0.0, 0.0, dt, dx=0.2, dy=0.25).field
        - linearize_step(q, vx, minus_y, 0.0, 0.0, dt, dx=0.2, dy=0.25).field
    ) / (2 * epsilon)
    flat_index = row * q.shape[1] + col
    np.testing.assert_allclose(
        result.jacobian_velocity_x[:, flat_index],
        derivative_x.reshape(-1),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        result.jacobian_velocity_y[:, flat_index],
        derivative_y.reshape(-1),
        rtol=1e-6,
        atol=1e-8,
    )


def test_no_flux_operator_preserves_constant_without_decay():
    q = np.full((5, 7), 0.4, dtype=np.float64)
    result = linearize_step(
        q, 0.0, 0.0, 0.03, 0.0, 0.001, dx=1 / 6, dy=1 / 4
    )
    np.testing.assert_allclose(result.field, q, atol=1e-12)


def test_cfl_substeps_keep_nonnegative_field_and_obey_limits():
    q = np.zeros((16, 16), dtype=np.float64)
    q[7:9, 7:9] = 1.0
    vx = np.full_like(q, 0.8)
    vy = np.full_like(q, -0.6)
    result, report = simulate_interval(
        q,
        vx,
        vy,
        0.025,
        0.2,
        1 / 25,
        dx=1 / 15,
        dy=1 / 15,
        max_substeps=64,
    )
    assert report.limits_satisfied
    assert report.substeps > 1
    assert report.advection_cfl <= 0.5 + 1e-12
    assert report.diffusion_cfl_x <= 0.25 + 1e-12
    assert report.diffusion_cfl_y <= 0.25 + 1e-12
    assert report.positivity_cfl <= 0.9 + 1e-12
    assert np.isfinite(result).all()
    assert result.min() >= 0.0


def test_stability_guard_rejects_excessive_substep_requirement():
    with pytest.raises(ValueError, match="needs .* substeps"):
        stability_report(
            20.0,
            20.0,
            1.0,
            0.2,
            1.0,
            shape=(16, 16),
            dx=1 / 15,
            dy=1 / 15,
            max_substeps=64,
        )


def test_synthetic_sequence_is_repeatable_and_contains_change_and_bursts():
    first = generate_sequence(frames=40, seed=9)
    second = generate_sequence(frames=40, seed=9)
    np.testing.assert_array_equal(first.observations, second.observations)
    assert first.change_index == 20
    assert first.diffusion[0] != first.diffusion[-1]
    assert first.decay[0] != first.decay[-1]
    assert np.count_nonzero(first.activity_bursts.max(axis=(1, 2))) > 0
    assert first.observations.min() >= 0
    assert first.observations.max() <= 1
