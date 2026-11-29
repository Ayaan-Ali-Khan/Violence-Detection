# Phase 10 — Motion-field extraction

Phase 10 implements the frame-level input field for the Phase 9 PDE design.
For each clip, `extract_motion_field` decodes every frame at the video's native
FPS, converts frames to grayscale, uses the per-frame boxes and fallback mask
from `build_clip_crops`, compensates global translation, and computes a
smoothed absolute frame difference. It removes each frame's median difference,
scales the residual by a robust MAD noise estimate with a configurable floor,
clips the intensity to `[0, 1]`, and exports 32×32 and 16×16 fields.

Camera motion is estimated with phase correlation on consecutive full-frame
grayscale images. When the response is weak or the shift is implausibly large,
the shift is set to zero and the rejected estimate remains visible in the
per-frame camera diagnostics. The previous frame is translated into the current
frame coordinates before extracting its previous interaction crop. OpenCV
documents phase correlation as a Fourier-domain method for estimating
translational shifts between images. [OpenCV phase correlation documentation](https://docs.opencv.org/4.11.0/d7/df3/group__imgproc__motion.html)

The module also computes smoothed `Mx`, `My`, and the 2-D Laplacian from each
16×16 field. Derivative coordinates use normalized ROI units, with grid spacing
`1/(width−1)` and `1/(height−1)`. The result includes timestamps, field medians,
noise scales, camera shifts/responses, a per-frame crop-fallback mask, a
valid-motion mask, and a clip-level mode: interaction crop, partial full-frame
fallback, full-frame fallback, or no stable pair.

## Generate the five visual sanity checks

The project workspace currently needs an attached/mounted RWF-2000 dataset.
Run locally after mounting it under `data/raw/rwf2000`, or use
[`notebooks/kaggle_phase10_field_visualization.ipynb`](../notebooks/kaggle_phase10_field_visualization.ipynb)
on Kaggle with RWF-2000 attached:

```bash
python scripts/visualize_pde_fields.py \
  --manifest data/splits/pde_dev20.csv \
  --config configs/pde_ekf.yaml \
  --fight-count 3 \
  --nonfight-count 2 \
  --output-dir cache/pde/field_visualization \
  --device 0
```

The script runs the existing detector/tracker and crop builder on three
violent and two nonviolent clips from the training-only Phase 9 development
manifest. It writes one side-by-side GIF per clip, a compressed `.npz` sidecar
with the fields and diagnostics, and `field_visualization_summary.csv`.
Inspect the GIFs for residual camera motion, noisy/static fields, crop changes,
and no-pair fallback behavior. Download Kaggle outputs to
`cache/pde/field_visualization/` for the local project record.

The source videos were processed on Kaggle because `data/raw` is not mounted
in this local workspace. The five generated GIFs and their field archives are
saved locally under `cache/phase10/phase10_field_visualization/`.

## Saved five-clip visual review

The five Kaggle outputs were downloaded to
`cache/phase10/phase10_field_visualization/` and visually inspected. Each clip
has 150 frames at 30 FPS, and no FPS fallback was used. The first frame of each
field is zero because no prior frame exists for differencing. All clips report
camera compensation accepted on 149/150 frames; the first frame is not
compensated because it has no previous frame.

| Dev clip | Label | Crop mode | Fallback rate | Mean motion intensity |
|---|---|---|---:|---:|
| `violent_01` | Violent | Full frame; no stable pair | 100% | 0.0396 |
| `violent_02` | Violent | Interaction crop with frame fallback | 52% | 0.1524 |
| `violent_03` | Violent | Interaction crop | 0% | 0.2157 |
| `nonviolent_01` | Nonviolent | Interaction crop | 0% | 0.1083 |
| `nonviolent_02` | Nonviolent | Interaction crop | 0% | 0.1574 |

The GIFs show spatially varying motion fields in several clips, and the two
fallback cases are explicitly represented. `violent_02`'s 52% fallback is a
trailing fallback: frames 72–149 (2.6 seconds) use the full frame. The Phase 2
per-clip tracking summary reports 31 unique IDs, 2.58 person detections per
frame, and a 12.7% no-detection rate for this clip. ID churn or loss of the
selected pair is a plausible explanation, but aggregate stats do not identify
the exact cause. Inspect the selected pair and frame-level track sequence
before using this clip to interpret PDE behavior. The no-pair result for
`violent_01` is handled as specified: full-frame differencing is retained and
the clip mode records that no stable pair was available. Its Phase 2 summary
reports two unique IDs, 0.8 detections per frame, and a 20% no-detection rate,
consistent with sparse tracking evidence.

Motion intensity is not a violence score: the nonviolent clips include fields
as bright as the violent clips, and `nonviolent_02`'s mean intensity is close
to `violent_02`'s. This five-clip check confirms the field and fallback path
run; it does not establish that these features distinguish the classes. Keep
them as candidate dynamics features and test their value with the planned
source-disjoint validation ablation.
