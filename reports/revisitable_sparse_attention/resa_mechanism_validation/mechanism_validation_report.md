# ReSA V0 Mechanism Validation — Existing Checkpoint Audit

## Material Passport

- Type: frozen-checkpoint inference intervention and data audit
- Branch: `research/resa-mechanism-validation`
- Audit commit: `37974f31a683c50faf4c77efc9da1c949eb46511`
- Dataset/model: TCGA-NSCLC Validation, ReSA V0, UNI2-h 1536-d, hidden 256, 8 heads, 2 layers
- Test access: not performed
- Training: not performed
- Mechanism checkpoint used by the reused Phase 3B rows: historical ReSA V0 Seed 0; Seed 1 and Seed 2 formal checkpoints are inventoried separately and were not re-run in this resource-controlled pass.

## Existing Phase 3 reuse decision

Historical Phase 3B already contains the requested frozen-checkpoint intervention for all 207 Validation WSI / 192 patients. This round fixes the original training budget at 25% and reuses only the matching 25% rows: learned Dynamic, uniform Random (three fixed seeds selected from the existing five), and Static/Non-revisitable. These artifacts are reused; no new inference is launched.

- Phase 3B status: **complete**
- Phase 3B source: `/data2/lyt/WSI-MIL-ReSA-MIL-test-evaluation/reports/revisitable_sparse_attention/ablation/phase3b_mechanism_benefit_verification`
- V0 checkpoint SHA-256: `f267fabc6c1926514765005e5f1a142e87027658e0a7de9fd8d443badd8c2bf0`
- Available V0 checkpoint inventory:
  - `/data2/lyt/WSI-MIL-ReSA-MIL/outputs/revisitable_sparse_attention/phase2c_formal/resa25_seed0/checkpoint_best.pt` — present, SHA-256 f267fabc6c1926514765005e5f1a142e87027658e0a7de9fd8d443badd8c2bf0
  - `/data2/lyt/WSI-MIL-ReSA-MIL-v0-multiseed-crossdataset/outputs/revisitable_sparse_attention/v0_multiseed-crossdataset/nsclc/resa_v0_seed1/checkpoint_best.pt` — missing
  - `/data2/lyt/WSI-MIL-ReSA-MIL-v0-multiseed-crossdataset/outputs/revisitable_sparse_attention/v0_multiseed-crossdataset/nsclc/resa_v0_seed2/checkpoint_best.pt` — missing
- NSCLC manifest SHA-256: `4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`
- NSCLC Validation split: `207` WSI rows in the manifest; Phase 3B reports 207 WSI / 192 patients.
- Equal token count within each budget: **True**
- Equal attention tensor size within each budget: **True**

### Coverage matrix

|   budget | control                                 |   n_wsi |   n_patient |   selected_tokens_total_mean |   attention_score_elements_mean |
|---------:|:----------------------------------------|--------:|------------:|-----------------------------:|--------------------------------:|
|     0.25 | Dynamic learned                         |     207 |         192 |                        50445 |                     2.25133e+08 |
|     0.25 | Static                                  |     207 |         192 |                        50445 |                     2.25133e+08 |
|     0.25 | Non-revisitable                         |     207 |         192 |                        50445 |                     2.25133e+08 |
|     0.25 | Random (seed 0; 5 replicates available) |     207 |         192 |                        50445 |                     2.25133e+08 |
|     0.25 | Random seed 1                           |     207 |         192 |                        50445 |                     2.25133e+08 |
|     0.25 | Random seed 2                           |     207 |         192 |                        50445 |                     2.25133e+08 |

### Existing Validation metrics

|   budget | control                                 |   wsi_auroc |   wsi_auprc_positive_class_ap |   wsi_macro_f1 |   patient_auroc |   patient_auprc_positive_class_ap |   patient_macro_f1 |   head_new_rate_mean |   global_new_count_mean |   cumulative_union_coverage_mean |
|---------:|:----------------------------------------|------------:|------------------------------:|---------------:|----------------:|----------------------------------:|-------------------:|---------------------:|------------------------:|---------------------------------:|
|     0.25 | Dynamic learned                         |    0.98292  |                      0.983026 |       0.917844 |        0.981554 |                          0.983786 |           0.91644  |             0.846534 |                 1253.97 |                         0.998506 |
|     0.25 | Static                                  |    0.98292  |                      0.98242  |       0.912993 |        0.981662 |                          0.983347 |           0.911263 |             0        |                    0    |                         0.902167 |
|     0.25 | Non-revisitable                         |    0.98292  |                      0.98242  |       0.912993 |        0.981662 |                          0.983347 |           0.911263 |             0        |                    0    |                         0.902167 |
|     0.25 | Random (seed 0; 5 replicates available) |    0.981137 |                      0.981355 |       0.903379 |        0.980035 |                          0.982404 |           0.905882 |             0.750307 |                 1134.06 |                         0.990007 |
|     0.25 | Random seed 1                           |    0.982545 |                      0.982539 |       0.908204 |        0.981445 |                          0.983518 |           0.905882 |             0.750419 |                 1137.88 |                         0.99005  |
|     0.25 | Random seed 2                           |    0.981513 |                      0.981413 |       0.898551 |        0.980252 |                          0.982328 |           0.900586 |             0.7499   |                 1135.66 |                         0.990041 |

### Bag-length strata at the fixed 25% budget

| control                                 | bag_size_bin   |   n_wsi |   wsi_auroc |   wsi_auprc_positive_class_ap |   wsi_macro_f1 |   head_new_rate_mean |   global_new_count_mean |
|:----------------------------------------|:---------------|--------:|------------:|------------------------------:|---------------:|---------------------:|------------------------:|
| Dynamic learned                         | long           |      69 |    0.994828 |                      0.994089 |       0.941026 |             0.846749 |                2292.28  |
| Dynamic learned                         | medium         |      69 |    0.978151 |                      0.982135 |       0.882852 |             0.847804 |                1127.8   |
| Dynamic learned                         | short          |      69 |    0.975507 |                      0.973622 |       0.927475 |             0.845049 |                 341.826 |
| Static / Non-revisitable                | long           |      69 |    0.994828 |                      0.994089 |       0.941026 |             0        |                   0     |
| Static / Non-revisitable                | medium         |      69 |    0.976471 |                      0.980399 |       0.868571 |             0        |                   0     |
| Static / Non-revisitable                | short          |      69 |    0.977196 |                      0.974528 |       0.927475 |             0        |                   0     |
| Random (seed 0; 3 replicates available) | long           |      69 |    0.991379 |                      0.991158 |       0.941026 |             0.750012 |                1986.23  |
| Random (seed 0; 3 replicates available) | medium         |      69 |    0.973109 |                      0.979342 |       0.852564 |             0.749737 |                1087.12  |
| Random (seed 0; 3 replicates available) | short          |      69 |    0.976351 |                      0.973611 |       0.913025 |             0.751172 |                 328.841 |
| Random seed 1                           | long           |      69 |    0.992241 |                      0.991833 |       0.941026 |             0.749798 |                1993.88  |
| Random seed 1                           | medium         |      69 |    0.97563  |                      0.980703 |       0.867788 |             0.750234 |                1093.35  |
| Random seed 1                           | short          |      69 |    0.978885 |                      0.975516 |       0.913025 |             0.751224 |                 326.42  |
| Random seed 2                           | long           |      69 |    0.991379 |                      0.991158 |       0.941026 |             0.749994 |                1987.61  |
| Random seed 2                           | medium         |      69 |    0.973109 |                      0.979342 |       0.837159 |             0.750237 |                1090.83  |
| Random seed 2                           | short          |      69 |    0.978885 |                      0.975516 |       0.913025 |             0.749469 |                 328.551 |

### Selection Jaccard and cross-head diversity

| policy                  | control                  |   layerwise_jaccard_mean |   headwise_new_selection_rate_mean |   layer0_headwise_jaccard_mean |   layer1_headwise_jaccard_mean |   layer0_cross_head_union_coverage |   layer1_cross_head_union_coverage |
|:------------------------|:-------------------------|-------------------------:|-----------------------------------:|-------------------------------:|-------------------------------:|-----------------------------------:|-----------------------------------:|
| I0_original             | Dynamic learned          |                 0.08974  |                           0.846534 |                       0.155162 |                       0.178053 |                           0.902167 |                           0.844337 |
| I1_static               | Static / Non-revisitable |                 1        |                           0        |                       0.155162 |                       0.155162 |                           0.902167 |                           0.902167 |
| I3_uniform_random_seed0 | Random seed 0            |                 0.143224 |                           0.749539 |                       0.143205 |                       0.14316  |                           0.899783 |                           0.899972 |
| I3_uniform_random_seed1 | Random seed 1            |                 0.142697 |                           0.750337 |                       0.142935 |                       0.142856 |                           0.89999  |                           0.900515 |
| I3_uniform_random_seed2 | Random seed 2            |                 0.142832 |                           0.750139 |                       0.143183 |                       0.143131 |                           0.899673 |                           0.899762 |

## Three core questions

1. **Learned Selection vs Random — SUPPORTED (Validation-only, single frozen checkpoint).** At 25%, Dynamic is above each of the three selected random replicates on WSI AUROC and Macro-F1; exact values are in `policy_metrics_summary.csv`. This is a paired frozen-checkpoint comparison, not a from-scratch learning claim.
2. **Dynamic vs Static — PARTIALLY_SUPPORTED.** Dynamic changes Layer-2 selections substantially (mean per-head new-selection rate 0.8465; mean global new count 1,253.97) and improves Macro-F1 over Static/Non-revisitable, but AUROC is tied and patient AUROC is marginally lower; the mechanism is active, while universal performance superiority is not established.
3. **Revisitable Selection — PARTIALLY_SUPPORTED.** The dynamic model revisits the selection decision and adds previously unselected patches, while Static and Non-revisitable are exactly identical in the existing two-layer intervention. The observed classification gain is modest and metric-dependent, so this is evidence of practical value, not a definitive causal claim.

## What this does and does not establish

- Established: ReSA V0's learned dynamic policy, random controls, static/non-revisitable controls, equal-token comparisons, cross-layer selection changes, and existing context-dependent scoring behavior are present in frozen Validation artifacts.
- Not established: a newly trained mechanism effect, lesion-level evidence recovery, or Test generalization.
- Compute caveat: Phase 3B summary artifacts contain no per-policy wall-clock/peak-memory columns. Existing generic timing artifacts are not substituted for mechanism-specific timing. A dedicated timing-only pass is required before making a per-control latency or memory claim.

## Reproducibility artifacts

- `phase3_reuse_audit.json`
- `policy_coverage.csv`
- `policy_metrics_summary.csv`
- `selection_diversity_summary.csv`
- `nsclc_v0_mechanism_validation.yaml`
