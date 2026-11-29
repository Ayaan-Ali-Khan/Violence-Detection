"""Fixed-length, auditable summaries of per-clip PDE/EKF trajectories."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


FEATURES_VERSION = "pde-ekf-v1"
PARAMETER_ORDER = ("u", "v", "log_diffusion", "log_decay")


def _finite_array(name: str, value: np.ndarray, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {array.shape}")
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return array


def _series_summary(name: str, values: np.ndarray, timestamps: np.ndarray) -> dict[str, float]:
    values = _finite_array(name, values, ndim=1)
    if len(values) != len(timestamps):
        raise ValueError(f"{name} and timestamps must have the same length")
    centered_time = timestamps - timestamps.mean()
    denom = float(centered_time @ centered_time)
    slope = float(centered_time @ (values - values.mean()) / denom) if denom > 0 else 0.0
    return {
        f"{name}_mean": float(values.mean()),
        f"{name}_std": float(values.std()),
        f"{name}_p05": float(np.percentile(values, 5)),
        f"{name}_p50": float(np.percentile(values, 50)),
        f"{name}_p95": float(np.percentile(values, 95)),
        f"{name}_start": float(values[0]),
        f"{name}_end": float(values[-1]),
        f"{name}_slope_per_sec": slope,
    }


def summarize_ekf_trajectory(
    *,
    parameter_mean: np.ndarray,
    parameter_std: np.ndarray,
    timestamps_sec: np.ndarray,
    motion_fields: np.ndarray,
    valid_motion_mask: np.ndarray,
    fallback_mask: np.ndarray,
    nis: np.ndarray,
    innovations: np.ndarray,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Turn a clip's theta(t), motion field, and diagnostics into scalar features.

    `parameter_mean` columns are `[u, v, log(D), log(lambda)]`; the returned
    D and lambda summaries are transformed back to their positive physical
    parameter values. Motion mean/p95 summarize valid 16x16 motion-field pixels.
    """
    theta = _finite_array("parameter_mean", parameter_mean, ndim=2)
    sigma = _finite_array("parameter_std", parameter_std, ndim=2)
    if theta.shape[1] != 4 or sigma.shape != theta.shape:
        raise ValueError("parameter mean/std must have matching shape [updates, 4]")
    timestamps = _finite_array("timestamps_sec", timestamps_sec, ndim=1)
    if len(timestamps) != len(theta) or np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must be strictly increasing and match theta rows")
    motion = _finite_array("motion_fields", motion_fields, ndim=3)
    valid = np.asarray(valid_motion_mask, dtype=bool)
    fallback = np.asarray(fallback_mask, dtype=bool)
    nis = _finite_array("nis", nis, ndim=1)
    innovations = _finite_array("innovations", innovations, ndim=2)
    if len(motion) != len(valid) or len(motion) != len(fallback):
        raise ValueError("motion fields and masks must have matching frame counts")
    if len(nis) != len(theta):
        raise ValueError("NIS values must match the EKF update count")
    if innovations.shape[0] != len(theta):
        raise ValueError("innovation rows must match the EKF update count")
    if not valid.any():
        raise ValueError("clip has no valid motion frames")
    if motion.min() < -1e-6 or motion.max() > 1.0 + 1e-6:
        raise ValueError("motion intensity must remain in [0, 1]")

    diffusion = np.exp(np.clip(theta[:, 2], -20.0, 5.0))
    decay = np.exp(np.clip(theta[:, 3], -20.0, 5.0))
    result: dict[str, Any] = {
        "features_version": FEATURES_VERSION,
        "parameter_order": ",".join(PARAMETER_ORDER),
        "ekf_updates": int(len(theta)),
        "field_frames": int(len(motion)),
        "valid_motion_fraction": float(valid.mean()),
        "fallback_rate": float(fallback.mean()),
        "no_stable_pair": bool((metadata or {}).get("no_stable_pair", False)),
        "clip_mode": str((metadata or {}).get("clip_mode", "unknown")),
        "motion_mean": float(motion[valid].mean()),
        "motion_p95": float(np.percentile(motion[valid], 95)),
        "motion_frame_mean_mean": float(motion[valid].mean(axis=(1, 2)).mean()),
        "motion_frame_mean_p95": float(
            np.percentile(motion[valid].mean(axis=(1, 2)), 95)
        ),
        "nis_mean": float(nis.mean()),
        "nis_p95": float(np.percentile(nis, 95)),
        "nis_ratio_mean": float(nis.mean() / motion.shape[1] / motion.shape[2]),
        "innovation_rmse": float(np.sqrt(np.mean(innovations**2))),
    }
    result.update(_series_summary("u", theta[:, 0], timestamps))
    result.update(_series_summary("v", theta[:, 1], timestamps))
    result.update(_series_summary("diffusion", diffusion, timestamps))
    result.update(_series_summary("lambda", decay, timestamps))

    for index, name in enumerate(("u", "v", "log_diffusion", "log_decay")):
        result[f"{name}_uncertainty_mean"] = float(sigma[:, index].mean())
        result[f"{name}_uncertainty_final"] = float(sigma[-1, index])
    result["diffusion_uncertainty_mean"] = float(np.mean(diffusion * sigma[:, 2]))
    result["lambda_uncertainty_mean"] = float(np.mean(decay * sigma[:, 3]))

    for key, value in result.items():
        if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
            raise ValueError(f"summary feature {key} is not finite")
    return result
