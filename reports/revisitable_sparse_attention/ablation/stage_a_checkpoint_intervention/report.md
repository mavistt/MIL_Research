# ReSA-MIL v0 Stage A — Checkpoint Intervention

## Scope

This report records inference-only interventions using the existing ReSA-25%
Seed 0 Best Epoch 2 checkpoint. The checkpoint and all model parameters were
held fixed. Evaluation used all 207 Validation WSI and 192 Validation
patients. Test data was not read.

Checkpoint SHA-256:

f267fabc6c1926514765005e5f1a142e87027658e0a7de9fd8d443badd8c2bf0

## WSI-level AUROC

| Intervention | AUROC |
|---|---:|
| I0 Original Dynamic/Independent | 0.982920 |
| I1 Static second-layer reuse | 0.982920 |
| I2 Shared per-layer Head selection | 0.982170 |
| I3 Uniform Random seed 0 | 0.981700 |
| I3 Uniform Random seed 1 | 0.980199 |
| I3 Uniform Random seed 2 | 0.981794 |
| I3 Uniform Random seed 3 | 0.981700 |
| I3 Uniform Random seed 4 | 0.980668 |

Uniform Random mean AUROC is approximately 0.981212, with range
0.980199–0.981794.

## Interpretation boundary

The original checkpoint reproduces the previously reported WSI AUROC within
floating-point tolerance. Static inference intervention produced the same
AUROC on this checkpoint, while Shared and Uniform Random interventions were
slightly lower. These are fixed-weight inference interventions, not trained
ablation results; they cannot establish training-time mechanism superiority.

The complete per-WSI predictions, patient predictions, selection statistics,
and five random-seed summaries are stored alongside this report. The raw
selection index NPZ files remain on HPC and are not uploaded to GitHub.
Selection diversity is not pathological evidence quality; no lesion or expert
ROI conclusion is made.
