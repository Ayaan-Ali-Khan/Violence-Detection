# Phase 14 final fusion artifact

This folder contains the fitted five-input logistic stack and its fit metadata.
The stack expects the ordered feature vector:

1. `nis_ratio_mean`
2. `nis_ratio_p95`
3. `innovation_rmse`
4. `motion_p95`
5. `swin3d_probability_logit`

Attach this folder with the Phase 6 Swin3D-T paired-view `best.pt` checkpoint
when running `notebooks/kaggle_final_swin3d_pde_inference.ipynb`. The video
classifier checkpoint is distributed separately because it is a large trained
weight file.
