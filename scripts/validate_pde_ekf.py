"""Validate Phase 12 EKFs on synthetic fields and optional RWF dev fields."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

# Running a script by path puts ``scripts/`` on sys.path, not the repo's
# ``src/`` package directory. Keep this executable from a clean Kaggle clone
# without depending on editable installation or notebook parent-process state.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from violence_detection.pde.ekf import (
    EKFConfig,
    identifiability_report,
    load_ekf_config,
    run_joint_ekf,
    run_parameter_only_ekf,
    summarize_consistency,
)
from violence_detection.pde.model import simulate_interval
from violence_detection.pde.synthetic import generate_sequence


def _base_config() -> EKFConfig:
    return EKFConfig(
        initial_velocity_x=0.10,
        initial_velocity_y=-0.06,
        initial_diffusion=0.015,
        initial_decay=0.15,
        initial_velocity_variance=0.04,
        initial_log_parameter_variance=0.5,
        velocity_process_variance=1.0e-5,
        log_parameter_process_variance=1.0e-4,
        field_initial_variance=0.25,
        field_process_variance=1.0e-4,
        observation_variance=1.0e-3,
    )


def _truth_parameters(sequence) -> np.ndarray:
    return np.asarray(
        [
            sequence.true_velocity_x,
            sequence.true_velocity_y,
            np.log(sequence.diffusion[0]),
            np.log(sequence.decay[0]),
        ],
        dtype=np.float64,
    )


def _run_synthetic(output_dir: Path, seed: int) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence = generate_sequence(frames=120, seed=seed, noise_std=0.02)
    truth = _truth_parameters(sequence)
    fps = 25.0
    dt = 1.0 / fps
    initial = _base_config()

    # Step A estimates stationary coefficients using only the known pre-jump
    # half of the synthetic trajectory.
    step_a = run_parameter_only_ekf(
        sequence.truth[: sequence.change_index],
        dt,
        config=initial,
        true_parameters=truth,
    )
    step_a_summary = summarize_consistency(step_a, nis_dof=16 * 16)

    # Step B sees the parameter jump and updates the latent 16x16 field jointly.
    joint_config = EKFConfig(
        **{
            **initial.__dict__,
            "field_process_variance": 1.0e-4,
            "observation_variance": 1.0e-3,
            "velocity_process_variance": 1.0e-2,
            "log_parameter_process_variance": 1.0e-2,
        }
    )
    step_b = run_joint_ekf(
        sequence.truth,
        dt,
        config=joint_config,
        true_parameters=truth,
        true_fields=sequence.truth,
    )
    step_b_summary = summarize_consistency(step_b, nis_dof=16 * 16)

    # Consistency diagnostics use an independent white-noise measurement draw
    # and the stationary pre-change segment (a parameter jump is nonstationary).
    rng = np.random.default_rng(seed + 1)
    noisy_prejump = sequence.truth[: sequence.change_index] + rng.normal(
        0.0, 0.01, size=sequence.truth[: sequence.change_index].shape
    )
    consistency_config = EKFConfig(
        **{
            **initial.__dict__,
            "observation_variance": 5.0e-5,
            "field_process_variance": 1.0e-4,
            "velocity_process_variance": 1.0e-2,
            "log_parameter_process_variance": 1.0e-2,
        }
    )
    consistency = run_joint_ekf(
        noisy_prejump,
        dt,
        config=consistency_config,
        true_parameters=truth,
        true_fields=sequence.truth[: sequence.change_index],
    )
    consistency_summary = summarize_consistency(consistency, nis_dof=16 * 16)

    identifiability = identifiability_report(
        sequence.truth[: sequence.change_index],
        truth,
        dt,
        config=initial,
    )

    # Term ablation: one-step latent-field RMSE using true u/v and the same
    # starting field; this isolates whether diffusion and decay explain signal.
    height, width = sequence.truth.shape[1:]
    dx, dy = 1 / (width - 1), 1 / (height - 1)
    full_errors, no_diffusion_errors, no_decay_errors = [], [], []
    for index in range(sequence.change_index - 1):
        q = sequence.truth[index]
        target = sequence.truth[index + 1]
        args = (sequence.velocity_x, sequence.velocity_y)
        full, _ = simulate_interval(
            q,
            *args,
            float(sequence.diffusion[index]),
            float(sequence.decay[index]),
            dt,
            dx=dx,
            dy=dy,
        )
        no_diffusion, _ = simulate_interval(
            q,
            *args,
            0.0,
            float(sequence.decay[index]),
            dt,
            dx=dx,
            dy=dy,
        )
        no_decay, _ = simulate_interval(
            q,
            *args,
            float(sequence.diffusion[index]),
            0.0,
            dt,
            dx=dx,
            dy=dy,
        )
        full_errors.append(float(np.mean((full - target) ** 2)))
        no_diffusion_errors.append(float(np.mean((no_diffusion - target) ** 2)))
        no_decay_errors.append(float(np.mean((no_decay - target) ** 2)))
    ablation = {
        "full_mse": float(np.mean(full_errors)),
        "no_diffusion_mse": float(np.mean(no_diffusion_errors)),
        "no_decay_mse": float(np.mean(no_decay_errors)),
    }

    # Compact sensitivity sweep: grid size and starting theta. Q/R candidates
    # are evaluated on a short stationary section to keep this CPU-only check
    # quick on a Kaggle notebook.
    sensitivity_rows: list[dict[str, object]] = []
    for grid_size in (8, 16):
        sample = generate_sequence(
            frames=24,
            height=grid_size,
            width=grid_size,
            seed=seed,
            noise_std=0.0,
        )
        known = _truth_parameters(sample)
        sensitivity_rng = np.random.default_rng(seed + grid_size)
        noisy_sensitivity = sample.truth[: sample.change_index] + sensitivity_rng.normal(
            0.0, 0.01, size=sample.truth[: sample.change_index].shape
        )
        for observation_variance in (5.0e-5, 1.0e-4):
            for process_variance in (1.0e-6, 1.0e-3):
                for offset in (0.0, 1.0):
                    init = EKFConfig(
                        initial_velocity_x=sample.true_velocity_x + 0.02 * offset,
                        initial_velocity_y=sample.true_velocity_y - 0.02 * offset,
                        initial_diffusion=float(sample.diffusion[0])
                        * (1 + 0.25 * offset),
                        initial_decay=float(sample.decay[0]) * (1 + 0.25 * offset),
                        observation_variance=observation_variance,
                        velocity_process_variance=process_variance,
                        log_parameter_process_variance=process_variance,
                    )
                    fit = run_parameter_only_ekf(
                        noisy_sensitivity,
                        dt,
                        config=init,
                        true_parameters=known,
                    )
                    sensitivity_rows.append(
                        {
                            "grid_size": grid_size,
                            "observation_variance": observation_variance,
                            "process_variance_each": process_variance,
                            "initial_theta_offset": offset,
                            "final_parameter_rmse": float(
                                np.sqrt(np.mean((fit.parameter_mean[-1] - known) ** 2))
                            ),
                            "nis_ratio": float(
                                fit.nis.mean() / (grid_size * grid_size)
                            ),
                            "parameter_nees_ratio": float(
                                np.mean(fit.parameter_nees) / 4
                            ),
                        }
                    )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(output_dir / "sensitivity.csv", index=False)

    np.savez_compressed(
        output_dir / "synthetic_ekf_trajectories.npz",
        truth_parameters=truth,
        step_a_mean=step_a.parameter_mean,
        step_a_covariance=step_a.parameter_covariance,
        step_a_nis=step_a.nis,
        step_a_nees=step_a.parameter_nees,
        step_b_mean=step_b.parameter_mean,
        step_b_std=step_b.parameter_std,
        step_b_nis=step_b.nis,
        step_b_parameter_nees=step_b.parameter_nees,
        step_b_state_nees=step_b.state_nees,
        consistency_nis=consistency.nis,
        consistency_parameter_nees=consistency.parameter_nees,
        consistency_state_nees=consistency.state_nees,
        timestamps_sec=sequence.timestamps_sec,
    )
    _plot_consistency(consistency, output_dir / "consistency.png")
    change = sequence.change_index
    report: dict[str, object] = {
        "seed": seed,
        "grid": [16, 16],
        "frames": len(sequence.truth),
        "change_index": change,
        "truth_before": truth.tolist(),
        "truth_after": [
            sequence.true_velocity_x,
            sequence.true_velocity_y,
            float(np.log(sequence.diffusion[-1])),
            float(np.log(sequence.decay[-1])),
        ],
        "step_a_prejump_final_parameters": step_a.parameter_mean[-1].tolist(),
        "step_a_prejump_final_parameters_physical": [
            float(step_a.parameter_mean[-1, 0]),
            float(step_a.parameter_mean[-1, 1]),
            float(np.exp(step_a.parameter_mean[-1, 2])),
            float(np.exp(step_a.parameter_mean[-1, 3])),
        ],
        "step_a_consistency": step_a_summary.__dict__,
        "step_b_consistency": step_b_summary.__dict__,
        "stationary_noisy_consistency": consistency_summary.__dict__,
        "identifiability": identifiability,
        "ablation_one_step_latent_mse": ablation,
        "step_b_prejump_D_lambda": np.exp(step_b.parameter_mean[max(0, change - 5) : change, 2:]).mean(axis=0).tolist(),
        "step_b_postjump_D_lambda": np.exp(step_b.parameter_mean[change:, 2:]).mean(axis=0).tolist(),
        "sensitivity_rows": len(sensitivity_rows),
        "note": "Synthetic diagnostics only; real 20-clip calibration is reported separately.",
    }
    (output_dir / "synthetic_validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _plot_consistency(result, target: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(result.nis, label="NIS")
    axes[0].axhline(256, color="black", linestyle="--", label="expected dof")
    axes[0].set_ylabel("NIS")
    axes[0].legend()
    axes[1].plot(result.parameter_nees, label="parameter NEES")
    axes[1].axhline(4, color="black", linestyle="--", label="expected dof")
    axes[1].set_ylabel("parameter NEES")
    axes[1].legend()
    axes[2].plot(result.state_nees, label="joint state NEES")
    axes[2].axhline(260, color="black", linestyle="--", label="expected dof")
    axes[2].set_ylabel("state NEES")
    axes[2].set_xlabel("frame update")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def _find_video(root: Path, relative_path: str) -> Path:
    relative = Path(relative_path)
    suffix = Path(*relative.parts[3:]) if relative.parts[:2] == ("data", "raw") else relative
    candidates = (
        root / suffix,
        root / "rwf2000" / suffix,
        root / "real-world-fighting-dataset-rwf2000" / "rwf2000" / suffix,
        root / "rwf2000" / "rwf2000" / suffix,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = list(root.rglob(Path(relative_path).name))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Could not resolve {relative_path} below {root}; found {len(matches)} matches"
    )


def _crop_cache_path(root: Path, row: dict[str, object]) -> Path:
    relative = Path(str(row["relative_path"]))
    remainder = Path(*relative.parts[3:])
    candidates = (
        root / "rwf2000" / str(row["split"]) / remainder.parent / f"{remainder.name}.crop.npz",
        root / str(row["split"]) / remainder.parent / f"{remainder.name}.crop.npz",
        root / "rwf2000" / str(row["split"]) / remainder.parent / f"{remainder.name}.npz",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = list(root.rglob(f"{remainder.name}.crop.npz"))
    return matches[0] if len(matches) == 1 else Path()


def _load_dev_fields(args, output_dir: Path) -> list[tuple[str, int, np.ndarray, np.ndarray, float]]:
    """Return id/label/fields/timestamps/fallback-rate records."""
    if args.dev_field_dir:
        records = []
        for path in sorted(args.dev_field_dir.glob("*_motion_field.npz")):
            with np.load(path, allow_pickle=False) as archive:
                records.append(
                    (
                        path.stem.removesuffix("_motion_field"),
                        -1,
                        archive["motion_16"].copy(),
                        archive["timestamps_sec"].copy(),
                        float(np.mean(archive["fallback_mask"])),
                    )
                )
        return records
    if args.rwf_root is None:
        return []

    import cv2

    cv2.setNumThreads(1)
    from violence_detection.pde.field import extract_motion_field

    manifest = pd.read_csv(args.dev_manifest)
    crop_root = args.crop_cache_root
    records = []
    statuses = []
    for row in manifest.to_dict("records"):
        clip_id = str(row["dev_id"])
        try:
            video_path = _find_video(args.rwf_root, str(row["relative_path"]))
            crop_path = _crop_cache_path(crop_root, row) if crop_root else Path()
            if crop_path and crop_path.is_file():
                with np.load(crop_path, allow_pickle=False) as archive:
                    boxes = archive["crop_boxes_xyxy"].copy()
                    fallback = archive["fallback_mask"].astype(bool)
                    raw_metadata = archive.get("metadata")
                    metadata = json.loads(str(raw_metadata.item())) if raw_metadata is not None else {}
                has_pair = bool(metadata.get("pair_track_ids"))
            else:
                boxes = fallback = None
                has_pair = False
            result = extract_motion_field(
                video_path,
                boxes,
                fallback,
                has_stable_pair=has_pair,
                config=args.config,
            )
            records.append(
                (
                    clip_id,
                    int(row["label"]),
                    result.motion_16,
                    result.timestamps_sec,
                    result.fallback_rate,
                )
            )
            statuses.append({"dev_id": clip_id, "status": "ok", "video": str(video_path)})
        except Exception as error:  # preserve per-clip failures in the run report
            statuses.append({"dev_id": clip_id, "status": "failed", "reason": str(error)})
            if args.strict_dev:
                raise
    pd.DataFrame(statuses).to_csv(output_dir / "dev_clip_processing.csv", index=False)
    return records


def _run_dev(args, output_dir: Path) -> list[dict[str, object]]:
    records = _load_dev_fields(args, output_dir)
    if not records:
        return []
    config = load_ekf_config(args.config)
    calibration_rows = []
    # Calibration is deliberately limited to the first five dev sequences and
    # uses no class labels. The frozen config is checked against all supplied
    # sequences below, so the calibration subset is not also reported as a
    # held-out test set.
    calibration_records = records[: min(5, len(records))]
    for observation_variance in (() if args.skip_dev_calibration else (0.02, 0.03, 0.04)):
        for process_variance in (() if args.skip_dev_calibration else (1.0e-6, 1.0e-5, 1.0e-4)):
            clip_ratios = []
            clip_bounds = []
            for _, _, field_values, timestamps_values, _ in calibration_records:
                stride = max(5, args.temporal_stride)
                sampled = field_values[::stride]
                sampled_times = timestamps_values[::stride]
                if len(sampled) < 2:
                    continue
                candidate = replace(
                    config,
                    observation_variance=observation_variance,
                    velocity_process_variance=process_variance,
                    log_parameter_process_variance=process_variance,
                )
                candidate_result = run_parameter_only_ekf(
                    sampled, np.diff(sampled_times), config=candidate
                )
                dof = int(sampled.shape[1] * sampled.shape[2])
                clip_ratios.append(float(candidate_result.nis.mean() / dof))
                clip_bounds.append(float(candidate_result.parameter_bound_hit.mean()))
            if clip_ratios:
                median_ratio = float(np.median(clip_ratios))
                bound_fraction = float(np.mean(clip_bounds))
                calibration_rows.append(
                    {
                        "observation_variance": observation_variance,
                        "process_variance_each": process_variance,
                        "median_nis_ratio": median_ratio,
                        "bound_hit_fraction": bound_fraction,
                        "score": abs(float(np.log(max(median_ratio, 1e-8))))
                        + 5.0 * bound_fraction,
                    }
                )
    calibration_frame = pd.DataFrame(calibration_rows)
    if len(calibration_frame):
        calibration_frame = calibration_frame.sort_values("score")
    calibration_frame.to_csv(output_dir / "dev_qr_calibration.csv", index=False)
    recommendation = calibration_frame.iloc[0].to_dict() if len(calibration_frame) else {}
    if recommendation:
        config = replace(
            config,
            observation_variance=float(recommendation["observation_variance"]),
            velocity_process_variance=float(
                recommendation["process_variance_each"]
            ),
            log_parameter_process_variance=float(
                recommendation["process_variance_each"]
            ),
        )
    (output_dir / "dev_qr_calibration.json").write_text(
        json.dumps(
            {
                "calibration_clips": [record[0] for record in calibration_records],
                "uses_class_labels": False,
                "recommended": recommendation,
                "applied_to_dev_diagnostics": bool(recommendation),
                "skipped": args.skip_dev_calibration,
                "note": (
                    "Applied to diagnostics only; keep the resulting config fixed for the remaining dev clips."
                    if recommendation
                    else "Used the frozen YAML values without recalibration."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    rows = []
    for clip_id, label, fields, timestamps, fallback_rate in records:
        stride = max(1, args.temporal_stride)
        fields = fields[::stride]
        timestamps = timestamps[::stride]
        if len(fields) < 2:
            continue
        intervals = np.diff(timestamps)
        started = time.perf_counter()
        result = run_parameter_only_ekf(fields, intervals, config=config)
        elapsed = time.perf_counter() - started
        final = result.parameter_mean[-1]
        dof = int(fields.shape[1] * fields.shape[2])
        nis_ratio = float(result.nis.mean() / dof)
        bound_rate = float(result.parameter_bound_hit.mean())
        identifiability = identifiability_report(
            fields,
            final,
            float(np.median(intervals)),
            config=config,
        )
        health = (
            "ok"
            if 0.5 <= nis_ratio <= 2.0
            and bound_rate == 0.0
            and not identifiability["strongly_correlated"]
            else "inconsistent_or_bound_limited"
        )
        rows.append(
            {
                "dev_id": clip_id,
                "label": label,
                "fallback_rate": fallback_rate,
                "frames_used": len(fields),
                "u_effective": float(final[0]),
                "v_effective": float(final[1]),
                "D": float(np.exp(final[2])),
                "lambda": float(np.exp(final[3])),
                "nis_mean": float(result.nis.mean()),
                "nis_dof": dof,
                "nis_ratio": nis_ratio,
                "parameter_bound_hit_rate": bound_rate,
                "logD_loglambda_correlation": identifiability[
                    "logD_loglambda_correlation"
                ],
                "sensitivity_condition_number": identifiability[
                    "sensitivity_condition_number"
                ],
                "strongly_correlated": identifiability["strongly_correlated"],
                "filter_health": health,
                "innovation_rmse": float(np.sqrt(np.mean(result.innovations**2))),
                "elapsed_sec": elapsed,
            }
        )
        np.savez_compressed(
            output_dir / f"{clip_id}_ekf.npz",
            parameter_mean=result.parameter_mean,
            parameter_std=result.parameter_std,
            parameter_covariance=result.parameter_covariance,
            parameter_bound_hit=result.parameter_bound_hit,
            nis=result.nis,
            innovations=result.innovations,
            timestamps_sec=timestamps[1:],
        )
    result_frame = pd.DataFrame(rows)
    result_frame.to_csv(output_dir / "dev_ekf_summary.csv", index=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pde_ekf.yaml"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dev-manifest", type=Path, default=Path("data/splits/pde_dev20.csv"))
    parser.add_argument("--dev-field-dir", type=Path)
    parser.add_argument("--rwf-root", type=Path)
    parser.add_argument("--crop-cache-root", type=Path)
    parser.add_argument("--temporal-stride", type=int, default=5)
    parser.add_argument("--skip-dev-calibration", action="store_true")
    parser.add_argument("--strict-dev", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.temporal_stride < 1:
        parser.error("--temporal-stride must be >= 1")

    synthetic = _run_synthetic(args.output_dir / "synthetic", args.seed)
    dev = _run_dev(args, args.output_dir)
    calibration_path = args.output_dir / "dev_qr_calibration.json"
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    try:
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        dirty = None
    summary = {
        "source_commit": commit,
        "source_worktree_dirty": dirty,
        "synthetic": synthetic,
        "dev_clips_processed": len(dev),
        "dev_manifest_rows": len(pd.read_csv(args.dev_manifest)) if args.rwf_root else None,
        "dev_qr_calibration": (
            json.loads(calibration_path.read_text(encoding="utf-8"))
            if calibration_path.is_file()
            else None
        ),
        "dev_uses_labels_for_tuning": False,
        "temporal_stride": args.temporal_stride,
        "device": "CPU (small NumPy EKF; no neural training)",
    }
    (args.output_dir / "phase12_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
