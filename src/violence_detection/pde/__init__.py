"""PDE-based motion-field features and filtering."""

from violence_detection.pde.model import (
    PDELinearization,
    PDEOperators,
    StabilityReport,
    build_operator,
    linearize_step,
    simulate_interval,
    stability_report,
)
from violence_detection.pde.ekf import (
    ConsistencySummary,
    EKFConfig,
    EKFResult,
    identifiability_report,
    load_ekf_config,
    run_joint_ekf,
    run_parameter_only_ekf,
    summarize_consistency,
)


def __getattr__(name: str):
    """Load OpenCV-backed field extraction only when those names are requested."""
    if name in {"MotionFieldResult", "extract_motion_field"}:
        from violence_detection.pde.field import MotionFieldResult, extract_motion_field

        return {
            "MotionFieldResult": MotionFieldResult,
            "extract_motion_field": extract_motion_field,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MotionFieldResult",
    "ConsistencySummary",
    "EKFConfig",
    "EKFResult",
    "PDELinearization",
    "PDEOperators",
    "StabilityReport",
    "build_operator",
    "extract_motion_field",
    "linearize_step",
    "identifiability_report",
    "load_ekf_config",
    "run_joint_ekf",
    "run_parameter_only_ekf",
    "simulate_interval",
    "stability_report",
    "summarize_consistency",
]
