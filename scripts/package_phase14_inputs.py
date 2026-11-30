"""Package compact Phase 13/7 artifacts for the Phase 14 Kaggle analysis."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cache/phase14/phase14_analysis_inputs.zip"),
    )
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output

    phase13 = ROOT / "cache/phase13/phase13/rwf2000"
    validation_path = phase13 / "cache_validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if not validation.get("valid"):
        raise ValueError(f"Phase 13 cache is not marked valid: {validation}")

    files = {
        "pde/incident_features.csv": phase13 / "incident_features.csv",
        "pde/excluded_duplicate_features.csv": phase13 / "excluded_duplicate_features.csv",
        "pde/exclusions.csv": phase13 / "exclusions.csv",
        "pde/cache_validation.json": validation_path,
        "swin3d/validation/predictions.csv": ROOT
        / "experiments/phase7/calibration/swin3d_t_paired_views/validation/predictions.csv",
        "swin3d/validation/metrics.json": ROOT
        / "experiments/phase7/calibration/swin3d_t_paired_views/validation/metrics.json",
        "swin3d/validation/threshold.json": ROOT
        / "experiments/phase7/calibration/swin3d_t_paired_views/threshold.json",
        "swin3d/test/predictions.csv": ROOT
        / "experiments/phase7/reference_rwf_test/swin3d_t_paired_views/predictions.csv",
        "swin3d/test/metrics.json": ROOT
        / "experiments/phase7/reference_rwf_test/swin3d_t_paired_views/metrics.json",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Phase 14 inputs: {missing}")

    feature_rows = _rows(files["pde/incident_features.csv"])
    if len(feature_rows) != 1986 or any(row["is_eligible"] != "True" for row in feature_rows):
        raise ValueError("Expected 1,986 eligible Phase 13 feature rows")
    paths_to_labels = {row["relative_path"]: row["label"] for row in feature_rows}
    if len(paths_to_labels) != len(feature_rows):
        raise ValueError("PDE feature table contains duplicate relative_path rows")
    for split in ("validation", "test"):
        predictions = _rows(files[f"swin3d/{split}/predictions.csv"])
        split_rows = [row for row in feature_rows if row["split"] == split]
        if len(predictions) != len(split_rows):
            raise ValueError(
                f"Swin3D {split} rows ({len(predictions)}) do not match PDE rows ({len(split_rows)})"
            )
        for prediction in predictions:
            path = prediction["relative_path"]
            if path not in paths_to_labels or paths_to_labels[path] != prediction["label"]:
                raise ValueError(f"Swin3D {split} label/path mismatch: {path}")

    output.parent.mkdir(parents=True, exist_ok=True)
    readme = (
        "Phase 14 compact inputs\n"
        "Contains eligible Phase 13 RWF features and Phase 7 Swin3D-T RWF validation/test probabilities.\n"
        "Upload this ZIP as a Kaggle dataset and attach it to notebooks/kaggle_phase14_analysis.ipynb.\n"
        "Duplicate-excluded videos remain in a separate CSV and are not used for model fitting.\n"
    )
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for arcname, path in files.items():
            archive.write(path, arcname)
        archive.writestr("README.txt", readme)
    print(f"Packaged {len(files)} files: {output} ({output.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
