"""Extract resumable per-clip PDE/EKF features from an RWF-2000 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd

from violence_detection.pde.ekf import load_ekf_config, run_parameter_only_ekf
from violence_detection.pde.features import FEATURES_VERSION, summarize_ekf_trajectory


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if frame.empty and len(frame.columns) == 0:
        # Keep zero-row tables parseable by pandas and spreadsheet tools.
        frame = pd.DataFrame(columns=["clip_id", "status"])
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _clip_id(row: dict[str, Any]) -> str:
    identity = f"{row['dataset']}|{row['split']}|{row['relative_path']}"
    return _sha256_text(identity)[:20]


def _video_path(root: Path, relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.parts[:2] == ("data", "raw"):
        relative = Path(*relative.parts[3:])
    candidates = (
        root / relative,
        root / "rwf2000" / relative,
        root / "real-world-fighting-dataset-rwf2000" / "rwf2000" / relative,
        root / "rwf2000" / "rwf2000" / relative,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    basename_matches = list(root.rglob(Path(relative_path).name))
    if len(basename_matches) == 1:
        return basename_matches[0]
    raise FileNotFoundError(
        f"Cannot resolve {relative_path} below {root}; "
        f"found {len(basename_matches)} same-name files"
    )


def _crop_path(
    root: Path,
    row: dict[str, Any],
    crop_index: dict[str, list[Path]],
) -> Path | None:
    relative = Path(str(row["relative_path"]))
    remainder = Path(*relative.parts[3:])
    filename = f"{remainder.name}.crop.npz"
    candidates = (
        root / "rwf2000" / remainder,
        root / remainder,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = crop_index.get(filename, [])
    if len(matches) == 1:
        return matches[0]
    if matches:
        # Prefer the expected dataset/split/category suffix when the archive
        # contains the same filename in multiple dataset copies.
        suffix = Path("rwf2000") / str(row["split"]) / remainder.parent / filename
        for candidate in matches:
            if candidate.as_posix().endswith(suffix.as_posix()):
                return candidate
    return None


def _crop_inputs(path: Path | None) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    if path is None:
        return None, None, False
    with np.load(path, allow_pickle=False) as archive:
        boxes = archive["crop_boxes_xyxy"].copy()
        fallback = archive["fallback_mask"].astype(bool)
        metadata_value = archive["metadata"] if "metadata" in archive.files else None
        metadata = (
            json.loads(str(metadata_value.item()))
            if metadata_value is not None
            else {}
        )
    return boxes, fallback, bool(metadata.get("pair_track_ids"))


def _config_fingerprint(config_path: Path, temporal_stride: int) -> str:
    digest = hashlib.sha256()
    digest.update(config_path.read_bytes())
    digest.update(FEATURES_VERSION.encode("utf-8"))
    digest.update(f"temporal_stride={temporal_stride}".encode("utf-8"))
    return digest.hexdigest()


def _existing_record(
    record_path: Path,
    raw_path: Path,
    *,
    source_sha256: str,
    config_hash: str,
) -> dict[str, Any] | None:
    if not record_path.is_file():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if record.get("source_sha256", "") != source_sha256:
        return None
    if record.get("config_sha256") != config_hash:
        return None
    if record.get("status") == "ok" and not raw_path.is_file():
        return None
    return record


def _read_manifest(manifest_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(manifest_path, dtype={"relative_path": str})
    required = {"dataset", "split", "relative_path", "label", "label_name"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")
    if frame["relative_path"].duplicated().any():
        duplicates = frame.loc[frame["relative_path"].duplicated(), "relative_path"]
        raise ValueError(f"Manifest has duplicate paths: {duplicates.head().tolist()}")
    return frame


def _accounting_rows(
    manifest: pd.DataFrame,
    exclusions_path: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = manifest.to_dict("records")
    for row in rows:
        row["clip_id"] = _clip_id(row)
        row["is_eligible"] = True
        row["exclusion_reason"] = ""
    if len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("Generated clip_id collision in manifest")
    exclusions = []
    if exclusions_path and exclusions_path.is_file():
        exclusions = pd.read_csv(exclusions_path).to_dict("records")
        for row in exclusions:
            row["clip_id"] = _clip_id(row)
            row["status"] = "excluded_duplicate"
            row["reason"] = row.get("exclusion_reason", "listed in exclusions manifest")
            row["is_eligible"] = False
            row["exclusion_reason"] = row["reason"]
    return rows, exclusions


def _write_tables(
    output_dir: Path,
    rows: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    *,
    manifest_count: int,
    config_hash: str,
    temporal_stride: int,
    expected_total: int | None,
) -> dict[str, Any]:
    records_dir = output_dir / "records"
    sidecars = []
    for record_path in sorted(records_dir.glob("*.json")):
        try:
            sidecars.append(json.loads(record_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    by_id = {record.get("clip_id"): record for record in sidecars}
    missing = [row["clip_id"] for row in rows if row["clip_id"] not in by_id]
    stale = [
        clip_id
        for clip_id, record in by_id.items()
        if record.get("config_sha256") != config_hash
    ]
    successful = [
        by_id[row["clip_id"]]
        for row in rows
        if row["clip_id"] in by_id and by_id[row["clip_id"]].get("status") == "ok"
    ]
    failed = [
        by_id[row["clip_id"]]
        for row in rows
        if row["clip_id"] in by_id and by_id[row["clip_id"]].get("status") != "ok"
    ]
    success_frame = pd.DataFrame([record["features"] for record in successful])
    eligible_success = success_frame[
        success_frame.get("is_eligible", pd.Series(dtype=bool)).astype(bool)
    ] if len(success_frame) else success_frame
    excluded_success = success_frame[
        ~success_frame.get("is_eligible", pd.Series(dtype=bool)).astype(bool)
    ] if len(success_frame) else success_frame
    failure_columns = [
        "clip_id",
        "dataset",
        "split",
        "relative_path",
        "label",
        "label_name",
        "is_eligible",
        "exclusion_reason",
        "status",
        "error_type",
        "reason",
    ]
    failure_frame = pd.DataFrame(
        [
            {
                key: record.get(key)
                for key in (
                    "clip_id",
                    "dataset",
                    "split",
                    "relative_path",
                    "label",
                    "label_name",
                    "is_eligible",
                    "exclusion_reason",
                    "status",
                    "error_type",
                    "reason",
                )
            }
            for record in failed
        ],
        columns=failure_columns,
    )
    index_frame = pd.DataFrame(
        [
            {
                "clip_id": row["clip_id"],
                "dataset": row["dataset"],
                "split": row["split"],
                "relative_path": row["relative_path"],
                "label": int(row["label"]),
                "label_name": row["label_name"],
                "is_eligible": bool(row.get("is_eligible", True)),
                "exclusion_reason": row.get("exclusion_reason", ""),
                "status": by_id.get(row["clip_id"], {}).get("status", "pending"),
                "raw_theta_path": by_id.get(row["clip_id"], {}).get("raw_theta_path", ""),
            }
            for row in rows
        ]
    )
    exclusions_frame = pd.DataFrame(exclusions)
    _atomic_csv(output_dir / "incident_features.csv", eligible_success)
    _atomic_csv(output_dir / "excluded_duplicate_features.csv", excluded_success)
    _atomic_csv(output_dir / "failures.csv", failure_frame)
    _atomic_csv(output_dir / "incident_index.csv", index_frame)
    _atomic_csv(output_dir / "exclusions.csv", exclusions_frame)

    numeric_columns = success_frame.select_dtypes(
        include=[np.number, "bool"]
    ).columns.tolist()
    numeric_nan_count = 0
    range_failures = []
    raw_missing = []
    raw_invalid = []
    for record in successful:
        raw_rel = record.get("raw_theta_path", "")
        raw_path = output_dir / raw_rel
        if not raw_rel or not raw_path.is_file():
            raw_missing.append(record.get("clip_id", ""))
            continue
        try:
            with np.load(raw_path, allow_pickle=False) as archive:
                theta = np.asarray(archive["parameter_mean"], dtype=np.float64)
                sigma = np.asarray(archive["parameter_std"], dtype=np.float64)
                covariance = np.asarray(archive["parameter_covariance"], dtype=np.float64)
                timestamps = np.asarray(archive["timestamps_sec"], dtype=np.float64)
                nis = np.asarray(archive["nis"], dtype=np.float64)
                innovations = np.asarray(archive["innovations"], dtype=np.float64)
                motion_mean = np.asarray(archive["motion_frame_mean"], dtype=np.float64)
                arrays_finite = all(
                    np.isfinite(array).all()
                    for array in (theta, sigma, covariance, timestamps, nis, innovations, motion_mean)
                )
                has_four_parameters = theta.ndim == 2 and theta.shape[1] == 4
                physical_diffusion = (
                    np.exp(theta[:, 2]) if has_four_parameters else np.array([])
                )
                physical_decay = (
                    np.exp(theta[:, 3]) if has_four_parameters else np.array([])
                )
                if (
                    theta.ndim != 2
                    or theta.shape[1] != 4
                    or sigma.shape != theta.shape
                    or covariance.shape != (len(theta), 4, 4)
                    or len(timestamps) != len(theta)
                    or len(nis) != len(theta)
                    or innovations.ndim != 2
                    or innovations.shape[0] != len(theta)
                    or not arrays_finite
                    or np.any(np.diff(timestamps) <= 0)
                    or np.any(sigma < 0)
                    or np.any(np.abs(theta[:, :2]) > 1.0 + 1e-6)
                    or np.any((physical_diffusion < 1e-5 - 1e-9) | (physical_diffusion > 0.2 + 1e-6))
                    or np.any((physical_decay < 1e-5 - 1e-9) | (physical_decay > 5.0 + 1e-6))
                    or np.any((motion_mean < 0.0) | (motion_mean > 1.0))
                ):
                    raw_invalid.append(record.get("clip_id", ""))
        except (OSError, ValueError, KeyError):
            raw_invalid.append(record.get("clip_id", ""))
    if len(success_frame):
        numeric_values = success_frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
        numeric_nan_count = int(numeric_values.isna().sum().sum())
        for column, lower, upper in (
            ("motion_mean", 0.0, 1.0),
            ("motion_p95", 0.0, 1.0),
            ("fallback_rate", 0.0, 1.0),
            ("valid_motion_fraction", 0.0, 1.0),
            ("u_mean", -1.0, 1.0),
            ("v_mean", -1.0, 1.0),
            ("diffusion_mean", 1e-5, 0.2),
            ("lambda_mean", 1e-5, 5.0),
        ):
            if column in success_frame:
                values = pd.to_numeric(success_frame[column], errors="coerce")
                bad = (~np.isfinite(values)) | (values < lower) | (values > upper)
                if bad.any():
                    range_failures.extend(success_frame.loc[bad, "clip_id"].tolist())

    accounted = len(successful) + len(failed)
    complete = not missing and not stale and accounted == len(rows)
    if expected_total is not None:
        complete = complete and accounted == expected_total
    valid = (
        complete
        and not failed
        and numeric_nan_count == 0
        and not range_failures
        and not raw_missing
        and not raw_invalid
    )
    report = {
        "features_version": FEATURES_VERSION,
        "manifest_rows": manifest_count,
        "eligible_rows": manifest_count,
        "excluded_duplicate_rows": len(exclusions),
        "processed_source_rows": len(rows),
        "accounted_rows": accounted,
        "successful_feature_rows": len(eligible_success),
        "successful_excluded_duplicate_rows": len(excluded_success),
        "failed_rows": len(failed),
        "failure_free": not failed,
        "pending_rows": len(missing),
        "stale_config_records": len(stale),
        "expected_total_rows": expected_total,
        "temporal_stride": temporal_stride,
        "config_sha256": config_hash,
        "numeric_nan_count": numeric_nan_count,
        "range_failure_count": len(set(range_failures)),
        "range_failure_clip_ids": sorted(set(range_failures)),
        "raw_theta_missing_count": len(raw_missing),
        "raw_theta_invalid_count": len(raw_invalid),
        "status_counts": index_frame["status"].value_counts().to_dict()
        if len(index_frame)
        else {},
        "split_counts": index_frame["split"].value_counts().to_dict()
        if len(index_frame)
        else {},
        "label_counts": index_frame["label_name"].value_counts().to_dict()
        if len(index_frame)
        else {},
        "valid": bool(valid),
    }
    _atomic_json(output_dir / "cache_validation.json", report)
    return report


def _load_extraction_inputs(
    row: dict[str, Any],
    *,
    raw_root: Path,
    crop_root: Path,
    crop_index: dict[str, list[Path]],
    config_path: Path,
    temporal_stride: int,
    config: Any,
    minimum_observations: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    import cv2

    from violence_detection.pde.field import extract_motion_field

    video = _video_path(raw_root, str(row["relative_path"]))
    crop = _crop_path(crop_root, row, crop_index)
    boxes, fallback, has_pair = _crop_inputs(crop)
    field = extract_motion_field(
        video,
        boxes,
        fallback,
        has_stable_pair=has_pair,
        config=config_path,
        keep_crop_previews=False,
    )
    sample_indices = np.arange(0, len(field.motion_16), temporal_stride, dtype=int)
    sampled_fields = field.motion_16[sample_indices]
    sampled_times = field.timestamps_sec[sample_indices]
    if len(sampled_fields) < minimum_observations + 1:
        raise ValueError(
            f"only {len(sampled_fields) - 1} sampled updates; minimum is {minimum_observations}"
        )
    ekf = run_parameter_only_ekf(
        sampled_fields,
        np.diff(sampled_times),
        config=config,
    )
    theta_times = sampled_times[1:]
    features = summarize_ekf_trajectory(
        parameter_mean=ekf.parameter_mean,
        parameter_std=ekf.parameter_std,
        timestamps_sec=theta_times,
        motion_fields=field.motion_16,
        valid_motion_mask=field.valid_motion_mask,
        fallback_mask=field.fallback_mask,
        nis=ekf.nis,
        innovations=ekf.innovations,
        metadata={
            "no_stable_pair": field.clip_mode == "full_frame_no_stable_pair",
            "clip_mode": field.clip_mode,
        },
    )
    features.update(
        {
            "fps": float(field.fps),
            "fps_fallback_used": bool(field.fps_fallback_used),
            "parameter_bound_hit_rate": float(ekf.parameter_bound_hit.mean()),
            "nis_ratio_p95": float(np.percentile(ekf.nis / (16 * 16), 95)),
            "uncertainty_status": (
                "bound_limited" if ekf.parameter_bound_hit.any() else "unbounded"
            ),
        }
    )
    if not np.isfinite(list(v for v in features.values() if isinstance(v, (int, float)))).all():
        raise ValueError("one or more feature values are not finite")
    raw = {
        "timestamps_sec": theta_times.astype(np.float64),
        "parameter_mean": ekf.parameter_mean.astype(np.float32),
        "parameter_std": ekf.parameter_std.astype(np.float32),
        "parameter_covariance": ekf.parameter_covariance.astype(np.float32),
        "nis": ekf.nis.astype(np.float32),
        "innovations": ekf.innovations.astype(np.float32),
        "parameter_bound_hit": ekf.parameter_bound_hit.astype(np.uint8),
        "motion_frame_mean": field.motion_16.mean(axis=(1, 2)).astype(np.float32),
        "valid_motion_mask": field.valid_motion_mask.astype(np.uint8),
        "fallback_mask": field.fallback_mask.astype(np.uint8),
    }
    del cv2
    return features, raw


def _process_row(
    row: dict[str, Any],
    *,
    args: argparse.Namespace,
    config_hash: str,
    crop_index: dict[str, list[Path]],
    ekf_config: Any,
    minimum_observations: int,
) -> dict[str, Any]:
    clip_id = row["clip_id"]
    source_hash = str(row.get("sha256", "") or "")
    records_dir = args.output_dir / "records"
    theta_dir = args.output_dir / "raw_theta"
    record_path = records_dir / f"{clip_id}.json"
    raw_path = theta_dir / f"{clip_id}.npz"
    existing = _existing_record(
        record_path,
        raw_path,
        source_sha256=source_hash,
        config_hash=config_hash,
    )
    if args.resume and not args.force and existing:
        if existing.get("status") == "ok" or not args.retry_failed:
            return existing

    base = {
        "clip_id": clip_id,
        "dataset": str(row["dataset"]),
        "split": str(row["split"]),
        "relative_path": str(row["relative_path"]),
        "label": int(row["label"]),
        "label_name": str(row["label_name"]),
        "is_eligible": bool(row.get("is_eligible", True)),
        "exclusion_reason": str(row.get("exclusion_reason", "")),
        "source_sha256": source_hash,
        "config_sha256": config_hash,
    }
    try:
        start = time.perf_counter()
        features, arrays = _load_extraction_inputs(
            row,
            raw_root=args.raw_root,
            crop_root=args.crop_cache_root,
            crop_index=crop_index,
            config_path=args.config,
            temporal_stride=args.temporal_stride,
            config=ekf_config,
            minimum_observations=minimum_observations,
        )
        features.update(base)
        features["status"] = "ok"
        features["processing_sec"] = float(time.perf_counter() - start)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_raw = raw_path.with_suffix(".npz.tmp")
        with temporary_raw.open("wb") as stream:
            np.savez_compressed(
                stream,
                **arrays,
                clip_id=np.asarray(clip_id),
                source_sha256=np.asarray(source_hash),
                config_sha256=np.asarray(config_hash),
                relative_path=np.asarray(str(row["relative_path"])),
            )
        temporary_raw.replace(raw_path)
        record = {
            **base,
            "status": "ok",
            "raw_theta_path": raw_path.relative_to(args.output_dir).as_posix(),
            "features": features,
        }
    except Exception as error:  # per-clip failure should not stop the manifest
        record = {
            **base,
            "status": "failed",
            "error_type": type(error).__name__,
            "reason": str(error)[:1000],
        }
    _atomic_json(record_path, record)
    return record


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/rwf2000.csv"))
    parser.add_argument(
        "--exclusions",
        type=Path,
        default=Path("data/splits/rwf2000_exclusions.csv"),
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pde_ekf.yaml"))
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--crop-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("cache/phase13/rwf2000"))
    parser.add_argument("--temporal-stride", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--max-clips", type=int, default=0, help="0 means process the full manifest")
    parser.add_argument("--expected-total", type=int, default=2000)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.temporal_stride < 1 or args.checkpoint_every < 1 or args.max_clips < 0:
        raise SystemExit("temporal stride/checkpoint must be positive; max-clips non-negative")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cv2 = __import__("cv2")
    cv2.setNumThreads(1)
    manifest = _read_manifest(args.manifest)
    rows, exclusions = _accounting_rows(
        manifest,
        args.exclusions if args.exclusions.is_file() else None,
    )
    all_rows = rows + exclusions
    config_hash = _config_fingerprint(args.config, args.temporal_stride)
    if args.validate_only:
        report = _write_tables(
            args.output_dir,
            all_rows,
            exclusions,
            manifest_count=len(rows),
            config_hash=config_hash,
            temporal_stride=args.temporal_stride,
            expected_total=args.expected_total,
        )
        print(json.dumps(report, indent=2))
        return

    # Index archive paths once; a Kaggle crop-cache root can point either at
    # yolo11n or directly at yolo11n/rwf2000.
    crop_index: dict[str, list[Path]] = {}
    for path in args.crop_cache_root.rglob("*.crop.npz"):
        crop_index.setdefault(path.name, []).append(path)
    ekf_config = load_ekf_config(args.config)
    import yaml

    yaml_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    minimum_observations = int(
        yaml_config.get("ekf", {}).get("minimum_observation_frames", 8)
    )
    if not crop_index:
        print(f"Warning: no .crop.npz files found under {args.crop_cache_root}; using full-frame fallback for every clip")
    selected_rows = all_rows[: args.max_clips] if args.max_clips else all_rows
    completed_this_run = 0
    start = time.perf_counter()
    for index, row in enumerate(selected_rows, start=1):
        record = _process_row(
            row,
            args=args,
            config_hash=config_hash,
            crop_index=crop_index,
            ekf_config=ekf_config,
            minimum_observations=minimum_observations,
        )
        completed_this_run += 1
        if index == 1 or index % 10 == 0 or index == len(selected_rows):
            elapsed = time.perf_counter() - start
            print(
                f"[{index}/{len(selected_rows)}] {record['relative_path']} "
                f"status={record['status']} elapsed={elapsed / 60:.1f} min",
                flush=True,
            )
        if index % args.checkpoint_every == 0 or index == len(selected_rows):
            report = _write_tables(
                args.output_dir,
                all_rows,
                exclusions,
                manifest_count=len(rows),
                config_hash=config_hash,
                temporal_stride=args.temporal_stride,
                expected_total=args.expected_total,
            )
            _atomic_json(
                args.output_dir / "run_state.json",
                {
                    "completed_this_run": completed_this_run,
                    "manifest_rows": len(rows),
                    "processed_rows": min(index, len(all_rows)),
                    "source_commit": _git_commit(),
                    "config_sha256": config_hash,
                    "cache_validation_valid": report["valid"],
                    "elapsed_sec": time.perf_counter() - start,
                },
            )
    if not selected_rows:
        report = _write_tables(
            args.output_dir,
            all_rows,
            exclusions,
            manifest_count=len(rows),
            config_hash=config_hash,
            temporal_stride=args.temporal_stride,
            expected_total=args.expected_total,
        )
    print(json.dumps(report, indent=2))


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    main()
