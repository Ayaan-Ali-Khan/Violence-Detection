"""Extract Phase 10 motion fields and write side-by-side GIF sanity checks."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from violence_detection.detection.detect_track import load_yolo
from violence_detection.inference import build_clip_crops
from violence_detection.pde.field import extract_motion_field


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _select_rows(
    rows: list[dict[str, str]], fight_count: int, nonfight_count: int
) -> list[dict[str, str]]:
    selected = []
    for label_name, count in (
        ("violent", fight_count),
        ("nonviolent", nonfight_count),
    ):
        candidates = sorted(
            (row for row in rows if row.get("label_name") == label_name),
            key=lambda row: row["dev_id"],
        )
        if len(candidates) < count:
            raise ValueError(
                f"Manifest has {len(candidates)} {label_name} clips; need {count}."
            )
        selected.extend(candidates[:count])
    return selected


def _save_field_gif(
    previews_bgr: np.ndarray,
    motion32: np.ndarray,
    *,
    destination: Path,
    fps: float,
    label: str,
    clip_mode: str,
    camera_compensated: np.ndarray,
    camera_response: np.ndarray,
) -> None:
    panel_size = 256
    frames: list[Image.Image] = []
    for index, (preview_bgr, intensity) in enumerate(
        zip(previews_bgr, motion32, strict=True)
    ):
        clip_panel = cv2.resize(
            preview_bgr, (panel_size, panel_size), interpolation=cv2.INTER_AREA
        )
        intensity_u8 = np.clip(intensity * 255.0, 0, 255).astype(np.uint8)
        heatmap_bgr = cv2.applyColorMap(intensity_u8, cv2.COLORMAP_INFERNO)
        heatmap_bgr = cv2.resize(
            heatmap_bgr, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST
        )
        combined = np.concatenate([clip_panel, heatmap_bgr], axis=1)
        combined_rgb = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(combined_rgb)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, panel_size - 1, 26), fill=(15, 15, 15))
        draw.rectangle((panel_size, 0, 2 * panel_size - 1, 26), fill=(15, 15, 15))
        draw.text((8, 6), "Cropped clip", fill=(255, 255, 255))
        draw.text((panel_size + 8, 6), "Motion field M (32x32)", fill=(255, 255, 255))
        status = (
            f"{label} | {clip_mode} | camera-comp="
            f"{int(bool(camera_compensated[index]))}"
            f" response={camera_response[index]:.2f}"
        )
        draw.rectangle((0, panel_size - 24, 2 * panel_size - 1, panel_size - 1), fill=(15, 15, 15))
        draw.text((8, panel_size - 19), status[:92], fill=(255, 255, 255))
        frames.append(image)
    if not frames:
        raise ValueError("No frames available for GIF output")
    duration_ms = max(20, round(1000.0 / fps))
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        destination,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/splits/pde_dev20.csv")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pde_ekf.yaml"))
    parser.add_argument(
        "--detection-config",
        type=Path,
        default=Path("configs/detection.yaml"),
    )
    parser.add_argument(
        "--crop-config",
        type=Path,
        default=Path("configs/interaction_crops.yaml"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("cache/pde/field_visualization"))
    parser.add_argument("--fight-count", type=int, default=3)
    parser.add_argument("--nonfight-count", type=int, default=2)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    manifest_path = args.manifest
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    rows = _read_manifest(manifest_path)
    selected = _select_rows(rows, args.fight_count, args.nonfight_count)
    detection_config_path = args.detection_config
    if not detection_config_path.is_absolute():
        detection_config_path = PROJECT_ROOT / detection_config_path
    detection_config: dict[str, Any] = yaml.safe_load(
        detection_config_path.read_text(encoding="utf-8")
    )
    weights = args.weights or Path(str(detection_config["weights"]))
    if not weights.is_absolute():
        local_weights = PROJECT_ROOT / weights
        weights = local_weights if local_weights.is_file() else weights
    detector = load_yolo(weights)

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row in selected:
        clip = Path(row["relative_path"])
        if not clip.is_absolute():
            clip = PROJECT_ROOT / clip
        if not clip.is_file():
            raise FileNotFoundError(
                f"Development video is not mounted: {clip}. Attach RWF-2000 and "
                "link its root under data/raw/rwf2000."
            )
        crop_output = build_clip_crops(
            clip,
            detector=detector,
            detection_config=detection_config_path,
            crop_config=(
                args.crop_config
                if args.crop_config.is_absolute()
                else PROJECT_ROOT / args.crop_config
            ),
            device=args.device,
        )
        field = extract_motion_field(
            clip,
            crop_output.crops.boxes_xyxy,
            crop_output.crops.fallback_mask,
            has_stable_pair=crop_output.selection is not None,
            config=(args.config if args.config.is_absolute() else PROJECT_ROOT / args.config),
            keep_crop_previews=True,
        )
        safe_id = row["dev_id"]
        gif_path = output_dir / f"{safe_id}_motion_field.gif"
        _save_field_gif(
            field.crop_previews_bgr,
            field.motion_32,
            destination=gif_path,
            fps=field.fps,
            label=row["label_name"],
            clip_mode=field.clip_mode,
            camera_compensated=field.camera_compensated_mask,
            camera_response=field.camera_response,
        )
        npz_path = output_dir / f"{safe_id}_motion_field.npz"
        np.savez_compressed(
            npz_path,
            motion_32=field.motion_32,
            motion_16=field.motion_16,
            mx=field.mx,
            my=field.my,
            laplacian=field.laplacian,
            timestamps_sec=field.timestamps_sec,
            camera_shifts_xy=field.camera_shifts_xy,
            camera_response=field.camera_response,
            camera_compensated_mask=field.camera_compensated_mask,
            fallback_mask=field.fallback_mask,
            valid_motion_mask=field.valid_motion_mask,
            per_frame_median=field.per_frame_median,
            noise_scale=field.noise_scale,
        )
        record = {
            "dev_id": safe_id,
            "relative_path": row["relative_path"],
            "label_name": row["label_name"],
            "frame_count": len(field.timestamps_sec),
            "fps": field.fps,
            "fps_fallback_used": field.fps_fallback_used,
            "clip_mode": field.clip_mode,
            "fallback_rate": field.fallback_rate,
            "usable_motion_frame_fraction": float(np.mean(field.valid_motion_mask)),
            "camera_compensated_frame_fraction": float(
                np.mean(field.camera_compensated_mask)
            ),
            "mean_motion_intensity": float(np.mean(field.motion_32)),
            "peak_motion_intensity": float(np.max(field.motion_32)),
            "gif_path": str(gif_path),
            "field_archive": str(npz_path),
        }
        records.append(record)
        print(
            f"{safe_id}: {field.clip_mode}; {record['frame_count']} frames; "
            f"fallback={field.fallback_rate:.1%}; GIF={gif_path}"
        )

    summary_path = output_dir / "field_visualization_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} GIFs and field archives to {output_dir}")
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
