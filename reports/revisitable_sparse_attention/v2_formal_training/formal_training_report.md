# ReSA-MIL V2 formal TCGA-NSCLC training report

## Status

Formal training completed for seeds 0, 1, and 2 on Train/Val only.
Test HDF5 was never read and BCNB was not downloaded.

## Configuration and provenance

- Architecture: `ReSAMilV2`, input 1536, hidden 256, 8 heads, 2 layers, budget 0.25.
- Optimizer: Adam, learning rate `1e-4`, weight decay `1e-5`.
- Maximum epochs: 30; early-stopping patience: 8; batch size: 1 WSI.
- Shared feature root: `/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features`.
- Manifest SHA256: `4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`.
- Initialization: V0-to-V2 shared initialization; alpha/beta start at zero.

## Validation results

| Seed | Epochs | Best epoch | Val AUROC | Val accuracy | Patient AUROC | Peak GPU MB | Time min |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12 | 4 | 0.988270 | 0.951691 | 0.986762 | 2283.38 | 105.86 |
| 1 | 12 | 4 | 0.986580 | 0.946860 | 0.985026 | 2285.98 | 110.72 |
| 2 | 9 | 1 | 0.985079 | 0.942029 | 0.983832 | 2289.09 | 82.17 |
| Mean ± Std | — | — | 0.986643 ± 0.001596 | 0.946860 ± 0.004831 | 0.985207 ± 0.001473 | 2286.150000 ± 2.858793 | 99.581945 ± 15.276839 |

## V0 same-seed comparison

Historical V0 seed 0 reference: Val AUROC `0.982920`, accuracy `0.917874`, patient AUROC `0.981554`, patient accuracy `0.916667`.
V2 seed 0: Val AUROC `0.988270`, accuracy `0.951691`, patient AUROC `0.986762`, patient accuracy `0.947917`.
The V0 reference is the existing same-seed formal artifact in this worktree; matched V0 seed 1/2 artifacts were not available, so no unsupported comparison is claimed.

## Alpha/beta learning

At each best epoch, alpha L2 was 0.004669 ± 0.000433 and beta L2 was 0.004180 ± 0.001108; both moved from their zero initialization in all three seeds.
Mean absolute alpha was 0.001360 ± 0.000089; mean absolute beta was 0.001253 ± 0.000387.

## Selection history

At the best epoch, Layer 2 versus Layer 1 validation-selection Jaccard was 0.150621 ± 0.018891, with 2383.160427 ± 65.004951 newly selected patches per head on average. This confirms history-conditioned reselection remained soft: Layer 2 did not inherit a hard candidate restriction.

## Checkpoint provenance

Checkpoint SHA256 and byte sizes for both best/latest checkpoints are recorded in `formal_summary.json` under `seed_payloads`.
All seed output directories contain complete checkpoints, history, per-epoch WSI/Patient predictions, logs, initialization audit, and run metadata.

## Reproducibility and restrictions

The exact code/config commit and manifest hash are recorded in each seed's `run_metadata.json`. No Test rows were loaded. No V0/V1 source code was modified.
