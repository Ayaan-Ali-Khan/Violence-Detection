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

The GIFs have not been generated in this local workspace because `data/raw`
contains no mounted video files. The notebook runs the visual check after the
dataset is attached. The five visual outputs remain the Phase 10 execution
artifact to download and inspect.
