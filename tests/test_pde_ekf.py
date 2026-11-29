import numpy as np

from violence_detection.pde.ekf import (
    EKFConfig,
    identifiability_report,
    run_joint_ekf,
    run_parameter_only_ekf,
    summarize_consistency,
)
from violence_detection.pde.synthetic import generate_sequence


def _known_parameters(sequence):
    return np.asarray(
        [
            sequence.true_velocity_x,
            sequence.true_velocity_y,
            np.log(sequence.diffusion[0]),
            np.log(sequence.decay[0]),
        ]
    )


def _config(**overrides):
    values = {
        "initial_velocity_x": 0.10,
        "initial_velocity_y": -0.06,
        "initial_diffusion": 0.015,
        "initial_decay": 0.15,
        "observation_variance": 0.001,
        "velocity_process_variance": 1e-6,
        "log_parameter_process_variance": 1e-5,
        "field_process_variance": 1e-4,
    }
    values.update(overrides)
    return EKFConfig(**values)


def test_parameter_only_ekf_recovers_known_stationary_coefficients():
    sequence = generate_sequence(frames=160, seed=5, noise_std=0.0)
    truth = _known_parameters(sequence)
    result = run_parameter_only_ekf(
        sequence.truth[: sequence.change_index],
        1 / 25,
        config=_config(),
        true_parameters=truth,
    )
    estimate = result.parameter_mean[-1]
    assert abs(estimate[0] - truth[0]) < 0.02
    assert abs(estimate[1] - truth[1]) < 0.02
    assert abs(np.exp(estimate[2]) - np.exp(truth[2])) < 0.003
    assert abs(np.exp(estimate[3]) - np.exp(truth[3])) < 0.04
    assert np.all(result.parameter_std >= 0)
    assert np.isfinite(result.nis).all()
    assert np.isfinite(result.parameter_nees).all()


def test_joint_ekf_tracks_direction_of_midclip_parameter_jump():
    sequence = generate_sequence(frames=40, seed=11, noise_std=0.0)
    truth = _known_parameters(sequence)
    result = run_joint_ekf(
        sequence.truth,
        1 / 25,
        config=_config(log_parameter_process_variance=1e-3),
        true_parameters=truth,
        true_fields=sequence.truth,
    )
    before = np.exp(result.parameter_mean[14:19, 2:]).mean(axis=0)
    after = np.exp(result.parameter_mean[30:, 2:]).mean(axis=0)
    assert after[0] > before[0]
    assert after[1] > before[1]
    assert np.isfinite(result.parameter_mean).all()
    assert np.isfinite(result.state_covariance).all()
    assert result.state_covariance.shape[1:] == (16 * 16 + 4, 16 * 16 + 4)
    assert np.allclose(
        result.state_covariance,
        np.swapaxes(result.state_covariance, -1, -2),
        atol=2e-4,
    )


def test_consistency_and_identifiability_diagnostics_are_finite():
    sequence = generate_sequence(frames=28, seed=19, noise_std=0.0)
    truth = _known_parameters(sequence)
    rng = np.random.default_rng(20)
    observations = sequence.truth[: sequence.change_index] + rng.normal(
        0, 0.01, sequence.truth[: sequence.change_index].shape
    )
    result = run_joint_ekf(
        observations,
        1 / 25,
        config=_config(observation_variance=1e-4),
        true_parameters=truth,
        true_fields=sequence.truth[: sequence.change_index],
    )
    summary = summarize_consistency(result, nis_dof=16 * 16)
    assert 0.25 < summary.nis_ratio < 3.0
    assert np.isfinite(summary.parameter_nees_ratio)
    assert np.isfinite(summary.state_nees_ratio)

    identifiability = identifiability_report(
        sequence.truth[: sequence.change_index], truth, 1 / 25, config=_config()
    )
    assert -1 <= identifiability["logD_loglambda_correlation"] <= 1
    assert identifiability["sensitivity_condition_number"] >= 1


def test_config_loader_uses_phase12_numerical_settings():
    from violence_detection.pde.ekf import load_ekf_config

    config = load_ekf_config("configs/pde_ekf.yaml")
    assert config.initial_velocity_x == 0.05
    assert config.initial_diffusion == 0.02
    assert config.observation_variance == 0.03


def test_parameter_bounds_flag_extreme_decay_update():
    observations = np.stack(
        [np.ones((16, 16), dtype=np.float32), np.zeros((16, 16), dtype=np.float32)]
    )
    result = run_parameter_only_ekf(
        observations,
        1 / 25,
        config=_config(observation_variance=1e-5),
    )
    assert result.parameter_bound_hit[0]
    assert np.exp(result.parameter_mean[0, 3]) <= 5.0
