# ReSA-MIL v0 Ablation Study — Stage B1 Seed 0 Final Report

## Scope

This report records the completed Stage A checkpoint-intervention analysis and Stage B1 Seed 0 full-data ablation training for ReSA-MIL v0 on TCGA-NSCLC. It is a mechanism-screening result, not a multi-seed final claim.

All five comparison rows use the fixed NSCLC patient-level split, frozen UNI2-h features (1536 dimensions), the same full-data Train/Val scope (734 Train WSI / 207 Val WSI; 670 / 192 patients), Seed 0, 25% selection budget, and the same checkpoint-selection rule based on WSI-level AUROC. Test HDF5 and Test labels were forbidden and not accessed.

## Variants

| ID | Variant | Selection difference from M1 |
|---|---|---|
| M1 | ReSA-25% learned dynamic | Learned scorer; per-layer and per-head selection; later layers can reselect tokens. Existing formal Seed 0 run reused. |
| M2 | Frozen Scorer | Same selection interface, but scorer parameters are frozen and excluded from the optimizer. |
| M3 | Static | First-layer selection indices are reused in later layers; full token sequence, residual paths, and MLP remain present. |
| M4 | Shared | Each layer uses one shared patch index set across attention heads; Q/K/V projections remain head-specific. |
| M5 | Uniform Random | Deterministic uniform random selection; scorer is frozen and excluded from the optimizer. |

## Stage A checkpoint intervention

The existing M1 ReSA-25% Seed 0 checkpoint was evaluated on all 207 Validation WSI. The original intervention reproduced WSI AUROC `0.9829204204`. Static intervention reproduced the same AUROC (`0.9829204204`), shared-head intervention produced `0.9821696697`, and five uniform-random interventions ranged from `0.9801989490` to `0.9817942943`. These results are diagnostic interventions and are not pathology evidence.

## Stage B1 best-epoch results

Metrics below are from the best validation epoch selected by WSI-level AUROC. A single Seed 0 is insufficient for statistical claims.

| ID | Best epoch | WSI AUROC | WSI macro AP | WSI positive AP | WSI balanced acc. | WSI Macro-F1 | Patient AUROC | Patient macro AP | Patient positive AP | Patient balanced acc. | Patient Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 ReSA-25% | 2 | 0.982920 | 0.983666 | 0.983026 | 0.921312 | 0.917844 | 0.981554 | 0.982174 | 0.983786 | 0.916667 | 0.916440 |
| M2 Frozen Scorer | 2 | 0.982170 | 0.982918 | 0.982062 | 0.930321 | 0.927475 | 0.980794 | 0.981463 | 0.982883 | 0.921875 | 0.921703 |
| M3 Static | 3 | 0.980856 | 0.981485 | 0.982204 | 0.929195 | 0.931522 | 0.979709 | 0.980081 | 0.982991 | 0.927083 | 0.926957 |
| M4 Shared | 4 | 0.985267 | 0.985725 | 0.983857 | 0.936515 | 0.936821 | 0.983181 | 0.983839 | 0.983980 | 0.932292 | 0.932290 |
| M5 Uniform Random | 2 | 0.984422 | 0.984955 | 0.983147 | 0.937922 | 0.936986 | 0.982747 | 0.983432 | 0.983693 | 0.932292 | 0.932275 |

## Runtime and memory

| ID | Completed epochs | Runtime (s) | Runtime (h) | Peak GPU memory (MiB) |
|---|---:|---:|---:|---:|
| M1 ReSA-25% | 10 | 7942.96 | 2.21 | 2271.09 |
| M2 Frozen Scorer | 10 | 43532.98 | 12.09 | 2271.00 |
| M3 Static | 11 | 29413.63 | 8.17 | 2267.75 |
| M4 Shared | 12 | 46549.11 | 12.93 | 2267.22 |
| M5 Uniform Random | 10 | 43489.56 | 12.08 | 2195.84 |

The M2/M4/M5 wall-clock times include parallel execution under shared node CPU/storage load. They should not be interpreted as isolated GPU kernel benchmarks. Peak memory remained close to the v0 max-bag gate and no run failed due to OOM.

## Interpretation

1. The full-data Seed 0 runs completed for all requested ablation variants without Test access, NaN, or OOM failure.
2. M4 Shared and M5 Uniform Random obtained the highest single-seed validation AUROC, while M3 Static was lowest among M1–M5. This is an empirical screening pattern, not evidence that shared or random selection is generally superior.
3. M3 Static was below M1 by about 0.0021 WSI AUROC and 0.0018 patient AUROC in this seed, which is directionally compatible with a possible benefit from layer-wise re-selection, but requires multi-seed confirmation.
4. M2 Frozen Scorer was close to M1 and slightly lower in AUROC. This single seed does not establish a reliable learned-selection advantage.
5. M4 Shared was slightly above M1 in this seed, so the independent-head selection hypothesis is not supported by this result alone.
6. M5 Random was also competitive, which is a warning that the current NSCLC task may be too easy or that the selection budget/teacher setup is not sensitive enough to distinguish mechanisms.
7. These are prediction metrics only. They do not establish pathological evidence quality or lesion retention. No Test evaluation or lesion-ground-truth claim is made.

## Completed gates

- Stage A checkpoint intervention: complete.
- Fair initialization path: fixed and tested against the original ReSA construction path.
- Uniform Random scorer: frozen and excluded from the optimizer.
- Exact 47,520-patch maximum Train Bag forward/backward/optimizer gate: passed for M2/M3/M4/M5 and deferred budget variants M6/M7.
- Full Train/Val Seed 0 training for M3, M2, M5, and M4: complete.
- Test HDF5 and Test labels: forbidden and not performed.
- Checkpoints, Features, and HDF5 payloads: not added to Git.

## Limitations and next step

This is a Seed 0 screening study. The observed ranking is not sufficient to select a final architecture. The next justified step is to preserve this result, inspect the per-WSI selection/prediction behavior, and only then run the pre-registered multi-seed confirmation for the core contrasts if resources permit. M6/M7 budget ablations and any Router/Student development remain outside this round.

## Reproducibility

- Ablation branch: `research/resa-v0-ablation`
- Code commit used by M2/M3/M4/M5: `764a64119721e33841bc57bce33b602da2cb3c5e`
- Manifest SHA-256: `4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`
- Config SHA-256 values and run metadata are retained in the HPC output directories.
- HPC output root: `/data2/lyt/WSI-MIL-ReSA-MIL-ablation/outputs/revisitable_sparse_attention/ablation/b1_seed0/`
