"""Native-rate, camera-compensated motion-intensity fields for Phase 9/10."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class MotionFieldResult:
    """Per-frame motion fields and provenance needed by later PDE/EKF stages."""

    motion_32: np.ndarray
    motion_16: np.ndarray
    mx: np.ndarray
    my: np.ndarray
    laplacian: np.ndarray
    timestamps_sec: np.ndarray
    camera_shifts_xy: np.ndarray
    camera_response: np.ndarray
    camera_compensated_mask: np.ndarray
    fallback_mask: np.ndarray
    valid_motion_mask: np.ndarray
    per_frame_median: np.ndarray
    noise_scale: np.ndarray
    crop_previews_bgr: np.ndarray | None
    fps: float
    fps_fallback_used: bool
    clip_mode: str

    @property
    def fallback_rate(self) -> float:
        return float(np.mean(self.fallback_mask)) if len(self.fallback_mask) else 0.0


def load_field_config(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load the field subsection from the project YAML or accept it directly."""
    if isinstance(config, dict):
        data = config
    else:
        data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    field = data.get("field", data)
    required = ("width", "height", "crop_work_size")
    missing = [key for key in required if key not in field]
    if missing:
        raise ValueError(f"Field configuration is missing keys: {missing}")
    if int(field["width"]) < 3 or int(field["height"]) < 3:
        raise ValueError("Field width and height must each be at least 3")
    if int(field["crop_work_size"]) < 16:
        raise ValueError("crop_work_size must be at least 16")
    return field


def _safe_box(
    box: np.ndarray | None, width: int, height: int
) -> tuple[int, int, int, int]:
    if box is None or not np.isfinite(box).all():
        return (0, 0, width, height)
    x1, y1, x2, y2 = np.rint(box).astype(int).tolist()
    x1, x2 = sorted((min(max(x1, 0), width), min(max(x2, 0), width)))
    y1, y2 = sorted((min(max(y1, 0), height), min(max(y2, 0), height)))
    if x2 <= x1 or y2 <= y1:
        return (0, 0, width, height)
    return (x1, y1, x2, y2)


def _crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]


def _letterbox(
    image: np.ndarray, size: int, *, is_mask: bool = False
) -> np.ndarray:
    """Resize while preserving aspect ratio, with centered neutral padding."""
    height, width = image.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Cannot resize an empty image crop")
    scale = min(size / width, size / height)
    out_width = max(1, min(size, int(round(width * scale))))
    out_height = max(1, min(size, int(round(height * scale))))
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    resized = cv2.resize(image, (out_width, out_height), interpolation=interpolation)
    if image.ndim == 2:
        output = np.zeros((size, size), dtype=resized.dtype)
    else:
        output = np.zeros((size, size, image.shape[2]), dtype=resized.dtype)
    left = (size - out_width) // 2
    top = (size - out_height) // 2
    output[top : top + out_height, left : left + out_width] = resized
    return output


def _phase_shift(
    previous_gray: np.ndarray, current_gray: np.ndarray, field: dict[str, Any]
) -> tuple[float, float, float, bool]:
    """Estimate global translation in source pixels using phase correlation."""
    height, width = previous_gray.shape
    target = int(field.get("phase_correlation_size", 256))
    scale = min(target / width, target / height, 1.0)
    small_width = max(16, int(round(width * scale)))
    small_height = max(16, int(round(height * scale)))
    previous_small = cv2.resize(
        previous_gray, (small_width, small_height), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    current_small = cv2.resize(
        current_gray, (small_width, small_height), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    window = cv2.createHanningWindow(
        (small_width, small_height), cv2.CV_32F
    )
    shift, response = cv2.phaseCorrelate(previous_small, current_small, window)
    response = float(response) if np.isfinite(response) else 0.0
    scale_x = small_width / width
    scale_y = small_height / height
    dx = float(shift[0] / scale_x) if np.isfinite(shift[0]) else 0.0
    dy = float(shift[1] / scale_y) if np.isfinite(shift[1]) else 0.0
    maximum_fraction = float(field.get("maximum_camera_shift_fraction", 0.15))
    response_min = float(field.get("phase_response_min", 0.05))
    accepted = (
        response >= response_min
        and abs(dx) <= maximum_fraction * width
        and abs(dy) <= maximum_fraction * height
    )
    return (dx if accepted else 0.0, dy if accepted else 0.0, response, accepted)


def _derive_fields(
    motion: np.ndarray, field: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sigma = float(field.get("derivative_smoothing_sigma_grid", 0.5))
    if sigma > 0:
        smooth = cv2.GaussianBlur(
            motion,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT101,
        )
    else:
        smooth = motion
    dy = 1.0 / (motion.shape[0] - 1)
    dx = 1.0 / (motion.shape[1] - 1)
    my, mx = np.gradient(smooth, dy, dx, edge_order=2)
    dmx_dy, dmx_dx = np.gradient(mx, dy, dx, edge_order=2)
    dmy_dy, dmy_dx = np.gradient(my, dy, dx, edge_order=2)
    laplacian = dmx_dx + dmy_dy
    del dmx_dy, dmy_dx
    return (
        mx.astype(np.float32),
        my.astype(np.float32),
        laplacian.astype(np.float32),
    )


def extract_motion_field(
    video_path: str | Path,
    crop_boxes_xyxy: np.ndarray | None,
    crop_fallback_mask: np.ndarray | None,
    *,
    has_stable_pair: bool,
    config: str | Path | dict[str, Any] = "configs/pde_ekf.yaml",
    keep_crop_previews: bool = False,
) -> MotionFieldResult:
    """Build native-FPS motion fields using per-frame interaction crop boxes.

    Camera translation is estimated on full grayscale frames. The previous
    frame is translated into the current frame's coordinates before both
    frames are cropped and compared. A no-pair clip is processed as full-frame
    and is explicitly marked in ``clip_mode`` and ``fallback_mask``.
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    field = load_field_config(config)
    boxes = (
        np.asarray(crop_boxes_xyxy, dtype=np.float32)
        if crop_boxes_xyxy is not None
        else None
    )
    fallback_input = (
        np.asarray(crop_fallback_mask, dtype=bool)
        if crop_fallback_mask is not None
        else None
    )
    if boxes is not None and (boxes.ndim != 2 or boxes.shape[1] != 4):
        raise ValueError("crop_boxes_xyxy must have shape [frames, 4]")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {path}")
    reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps_fallback = not np.isfinite(reported_fps) or reported_fps <= 0
    fps = float(field.get("fallback_fps", 25.0)) if fps_fallback else reported_fps

    size = int(field["crop_work_size"])
    width32 = int(field.get("auxiliary_width", 32))
    height32 = int(field.get("auxiliary_height", 32))
    width16 = int(field["width"])
    height16 = int(field["height"])
    intensity_frames: list[np.ndarray] = []
    intensity16_frames: list[np.ndarray] = []
    timestamps: list[float] = []
    shifts: list[tuple[float, float]] = []
    responses: list[float] = []
    compensated: list[bool] = []
    fallbacks: list[bool] = []
    valid_motion: list[bool] = []
    medians: list[float] = []
    noise_scales: list[float] = []
    previews: list[np.ndarray] = []

    previous_gray: np.ndarray | None = None
    previous_box: tuple[int, int, int, int] | None = None
    previous_fallback = True
    frame_index = 0
    try:
        while True:
            ok, current_bgr = capture.read()
            if not ok or current_bgr is None:
                break
            frame_height, frame_width = current_bgr.shape[:2]
            current_gray = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2GRAY)
            supplied_box = (
                boxes[frame_index]
                if boxes is not None and frame_index < len(boxes)
                else None
            )
            requested_fallback = (
                not has_stable_pair
                or fallback_input is None
                or frame_index >= len(fallback_input)
                or bool(fallback_input[frame_index])
                or supplied_box is None
            )
            current_box = (
                (0, 0, frame_width, frame_height)
                if requested_fallback
                else _safe_box(supplied_box, frame_width, frame_height)
            )

            if previous_gray is None:
                current_crop = _crop(current_bgr, current_box)
                preview = _letterbox(current_crop, size)
                preview_gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
                zero32 = np.zeros((height32, width32), dtype=np.float32)
                zero16 = np.zeros((height16, width16), dtype=np.float32)
                shift_x = shift_y = response = 0.0
                accepted = False
                valid = False
                median = noise_scale = 0.0
            else:
                if current_bgr.shape[:2] != previous_frame_bgr.shape[:2]:
                    raise ValueError(
                        "Frame dimensions changed within the clip; camera-motion "
                        "compensation requires a fixed source resolution."
                    )
                dx, dy, response, accepted = _phase_shift(
                    previous_gray, current_gray, field
                )
                shift_x, shift_y = dx, dy
                transform = np.asarray([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                aligned_previous = cv2.warpAffine(
                    previous_frame_bgr,
                    transform,
                    (frame_width, frame_height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT101,
                )
                valid_source = np.ones((frame_height, frame_width), dtype=np.uint8)
                valid_aligned = cv2.warpAffine(
                    valid_source,
                    transform,
                    (frame_width, frame_height),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                mode_changed = previous_fallback != requested_fallback
                can_compare = not (
                    bool(field.get("skip_difference_if_fallback_mode_changes", True))
                    and mode_changed
                )
                if has_stable_pair and not requested_fallback:
                    previous_box_aligned = _safe_box(
                        np.asarray(previous_box, dtype=np.float32)
                        + np.asarray([dx, dy, dx, dy], dtype=np.float32),
                        frame_width,
                        frame_height,
                    )
                else:
                    previous_box_aligned = (0, 0, frame_width, frame_height)

                previous_crop = _crop(aligned_previous, previous_box_aligned)
                current_crop = _crop(current_bgr, current_box)
                previous_preview = _letterbox(previous_crop, size)
                preview = _letterbox(current_crop, size)
                previous_crop_gray = cv2.cvtColor(
                    previous_preview, cv2.COLOR_BGR2GRAY
                )
                preview_gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
                valid_crop = _crop(valid_aligned, previous_box_aligned)
                valid_preview = _letterbox(valid_crop, size, is_mask=True) > 0
                difference = cv2.absdiff(preview_gray, previous_crop_gray).astype(
                    np.float32
                )
                valid_pixels = difference[valid_preview]
                if not can_compare or valid_pixels.size < max(32, size):
                    zero32 = np.zeros((height32, width32), dtype=np.float32)
                    zero16 = np.zeros((height16, width16), dtype=np.float32)
                    valid = False
                    median = noise_scale = 0.0
                else:
                    median = float(np.median(valid_pixels))
                    mad = float(np.median(np.abs(valid_pixels - median)))
                    noise_scale = max(
                        1.4826 * mad, float(field.get("noise_floor_gray", 1.0))
                    )
                    residual = np.maximum(difference - median, 0.0)
                    residual[~valid_preview] = 0.0
                    divisor = noise_scale * float(field.get("noise_sigma_clip", 6.0))
                    normalized = np.clip(residual / max(divisor, 1e-6), 0.0, 1.0)
                    sigma = float(field.get("spatial_smoothing_sigma_px", 1.0))
                    if sigma > 0:
                        normalized = cv2.GaussianBlur(
                            normalized,
                            (0, 0),
                            sigmaX=sigma,
                            sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT101,
                        )
                    zero32 = cv2.resize(
                        normalized,
                        (width32, height32),
                        interpolation=cv2.INTER_AREA,
                    ).astype(np.float32)
                    zero16 = cv2.resize(
                        normalized,
                        (width16, height16),
                        interpolation=cv2.INTER_AREA,
                    ).astype(np.float32)
                    valid = True

            intensity_frames.append(zero32)
            intensity16_frames.append(zero16)
            timestamps.append(frame_index / fps)
            shifts.append((shift_x, shift_y))
            responses.append(response)
            compensated.append(accepted)
            fallbacks.append(requested_fallback)
            valid_motion.append(valid)
            medians.append(median)
            noise_scales.append(noise_scale)
            if keep_crop_previews:
                previews.append(preview)
            previous_gray = current_gray
            previous_box = current_box
            previous_fallback = requested_fallback
            previous_frame_bgr = current_bgr
            frame_index += 1
    finally:
        capture.release()

    if not intensity_frames:
        raise OSError(f"No decodable frames in video: {path}")
    fallback_array = np.asarray(fallbacks, dtype=bool)
    if not has_stable_pair:
        clip_mode = "full_frame_no_stable_pair"
    elif fallback_array.all():
        clip_mode = "full_frame_fallback"
    elif fallback_array.any():
        clip_mode = "interaction_crop_with_frame_fallback"
    else:
        clip_mode = "interaction_crop"

    motion32 = np.stack(intensity_frames).astype(np.float32, copy=False)
    motion16 = np.stack(intensity16_frames).astype(np.float32, copy=False)
    derivatives = [_derive_fields(frame, field) for frame in motion16]
    mx, my, laplacian = (np.stack(axis).astype(np.float32) for axis in zip(*derivatives))
    preview_array = np.stack(previews) if keep_crop_previews else None
    return MotionFieldResult(
        motion_32=motion32,
        motion_16=motion16,
        mx=mx,
        my=my,
        laplacian=laplacian,
        timestamps_sec=np.asarray(timestamps, dtype=np.float64),
        camera_shifts_xy=np.asarray(shifts, dtype=np.float32),
        camera_response=np.asarray(responses, dtype=np.float32),
        camera_compensated_mask=np.asarray(compensated, dtype=bool),
        fallback_mask=fallback_array,
        valid_motion_mask=np.asarray(valid_motion, dtype=bool),
        per_frame_median=np.asarray(medians, dtype=np.float32),
        noise_scale=np.asarray(noise_scales, dtype=np.float32),
        crop_previews_bgr=preview_array,
        fps=fps,
        fps_fallback_used=fps_fallback,
        clip_mode=clip_mode,
    )
