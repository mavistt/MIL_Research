# ReSA-MIL v0 Stage A Checkpoint Intervention — Corrected Run

This is the corrected rerun after fixing Patch-count reporting. The model
checkpoint and parameters were unchanged. The run evaluated all 207
Validation WSI and 192 Validation patients. Test data was not read.

Checkpoint SHA-256:

f267fabc6c1926514765005e5f1a142e87027658e0a7de9fd8d443badd8c2bf0

| Intervention | WSI AUROC | WSI count |
|---|---:|---:|
| I0 Original Dynamic/Independent | 0.982920420 | 207 |
| I1 Static second-layer reuse | 0.982920420 | 207 |
| I2 Shared per-layer Head selection | 0.982169670 | 207 |
| I3 Uniform Random seed 0 | 0.981700450 | 207 |
| I3 Uniform Random seed 1 | 0.980198949 | 207 |
| I3 Uniform Random seed 2 | 0.981794294 | 207 |
| I3 Uniform Random seed 3 | 0.981700450 | 207 |
| I3 Uniform Random seed 4 | 0.980668168 | 207 |

The corrected Selection Statistics now obtain Patch count from the actual
input bag length, not the largest selected index. Raw selection-index NPZ
files remain on HPC; lightweight predictions, summaries, and statistics are
stored with this report.

These are fixed-weight inference interventions, not trained ablation results.
They do not establish pathological evidence quality or mechanism superiority.
