"""Deterministic synthetic fields for validating the PDE/EKF development path."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from violence_detection.pde.model import simulate_interval


@dataclass(frozen=True)
class SyntheticSequence:
    """Ground truth and noisy observations for one synthetic motion clip."""

    truth: np.ndarray
    observations: np.ndarray
    activity_bursts: np.ndarray
    velocity_x: np.ndarray
    velocity_y: np.ndarray
    diffusion: np.ndarray
    decay: np.ndarray
    timestamps_sec: np.ndarray
    change_index: int
    seed: int
    true_velocity_x: float
    true_velocity_y: float


def generate_sequence(
    *,
    frames: int = 120,
    height: int = 16,
    width: int = 16,
    fps: float = 25.0,
    seed: int = 2026,
    noise_std: float = 0.025,
) -> SyntheticSequence:
    """Generate a PDE trajectory, localized bursts, noise, and a mid-clip switch.

    Bursts are added to the *observations*, not the PDE dynamics, matching the
    Phase 9 model which has no forcing term. The parameters change at the
    midpoint, providing a controlled test case for online parameter tracking.
    """
    if frames < 4 or min(height, width) < 3 or fps <= 0 or noise_std < 0:
        raise ValueError("frames>=4, grid>=3, fps>0, and noise_std>=0 are required")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    x = xx / (width - 1)
    y = yy / (height - 1)
    dx, dy = 1.0 / (width - 1), 1.0 / (height - 1)

    # Constant interior velocities; the solver enforces zero normal edge flow.
    true_velocity_x, true_velocity_y = 0.12, -0.08
    velocity_x = np.full((height, width), true_velocity_x, dtype=np.float64)
    velocity_y = np.full((height, width), true_velocity_y, dtype=np.float64)
    velocity_x[:, (0, -1)] = 0.0
    velocity_y[(0, -1), :] = 0.0

    count = frames
    change_index = count // 2
    diffusion = np.full(count, 0.012, dtype=np.float64)
    decay = np.full(count, 0.12, dtype=np.float64)
    diffusion[change_index:] = 0.022
    decay[change_index:] = 0.20
    timestamps = np.arange(count, dtype=np.float64) / fps
    truth = np.zeros((count, height, width), dtype=np.float32)
    initial = np.exp(-((x - 0.38) ** 2 + (y - 0.52) ** 2) / (2 * 0.11**2))
    truth[0] = initial.astype(np.float32)
    for frame in range(1, count):
        truth[frame], _ = simulate_interval(
            truth[frame - 1],
            velocity_x,
            velocity_y,
            float(diffusion[frame - 1]),
            float(decay[frame - 1]),
            1.0 / fps,
            dx=dx,
            dy=dy,
            max_substeps=64,
        )

    bursts = np.zeros_like(truth, dtype=np.float32)
    centers = ((0.68, 0.35), (0.70, 0.68), (0.48, 0.50))
    durations = max(2, int(round(0.32 * fps)))
    for start in (int(0.22 * count), int(0.57 * count), int(0.78 * count)):
        cx, cy = centers[(start // max(1, int(0.22 * count))) % len(centers)]
        spatial = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 0.075**2))
        end = min(count, start + durations)
        envelope = np.sin(np.linspace(0.0, np.pi, end - start, dtype=np.float64))
        bursts[start:end] = (0.55 * envelope[:, None, None] * spatial).astype(
            np.float32
        )

    observations = np.clip(
        truth + bursts + rng.normal(0.0, noise_std, size=truth.shape), 0.0, 1.0
    ).astype(np.float32)
    return SyntheticSequence(
        truth=truth,
        observations=observations,
        activity_bursts=bursts,
        velocity_x=velocity_x.astype(np.float32),
        velocity_y=velocity_y.astype(np.float32),
        diffusion=diffusion,
        decay=decay,
        timestamps_sec=timestamps,
        change_index=change_index,
        seed=seed,
        true_velocity_x=true_velocity_x,
        true_velocity_y=true_velocity_y,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--height", type=int, default=16)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--noise-std", type=float, default=0.025)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sequence = generate_sequence(
        frames=args.frames,
        height=args.height,
        width=args.width,
        fps=args.fps,
        seed=args.seed,
        noise_std=args.noise_std,
    )
    np.savez_compressed(
        args.output_dir / "synthetic_pde_sequence.npz",
        **{key: value for key, value in asdict(sequence).items() if key != "seed"},
        seed=np.asarray(sequence.seed, dtype=np.int64),
    )
    summary = {
        "frames": args.frames,
        "grid": [args.height, args.width],
        "fps": args.fps,
        "seed": args.seed,
        "change_index": sequence.change_index,
        "change_time_sec": float(sequence.timestamps_sec[sequence.change_index]),
        "burst_frames": int(np.count_nonzero(sequence.activity_bursts.max(axis=(1, 2)))),
        "truth_range": [float(sequence.truth.min()), float(sequence.truth.max())],
        "observation_range": [
            float(sequence.observations.min()),
            float(sequence.observations.max()),
        ],
        "parameters_before": {
            "velocity_x": sequence.true_velocity_x,
            "velocity_y": sequence.true_velocity_y,
            "diffusion": float(sequence.diffusion[0]),
            "decay": float(sequence.decay[0]),
        },
        "parameters_after": {
            "diffusion": float(sequence.diffusion[-1]),
            "decay": float(sequence.decay[-1]),
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
