# BRACS ReSA Low-Budget Inference Mechanism Validation

## Material Passport

- Branch: `research/resa-low-budget-inference`
- Base branch: `research/bracs-resa-mechanism-audit`
- Experiment type: fixed-checkpoint Validation inference pressure test
- Training checkpoint: ReSA V0 trained with 25% Budget, Seeds 42 and 123
- Inference Budget: 5%
- Validation: 63 WSI; Test HDF5 access: none
- No retraining, no architecture change, no Bag truncation; CLS retained
- Random seeds: 7, 17, 29
- Frozen Input Scoring: each layer uses its own `LayerNorm` on the initial representation; current-layer Attention still uses current representation

## Dynamic Forward Parity

- Compared custom Dynamic inference with the repository V0 forward at the same 5% Budget for 126 WSI.
- Maximum absolute logit difference: `9.537e-07`.
- WSI with any Top-K set mismatch after converting repository CLS-inclusive 1-based indices to 0-based patch indices: `0` / `126`.
- Random index generation and sorted index representation use the same downstream numerical path as Learned selection.

## 5% Validation Metrics

| Seed | Mode | Random seed | AUROC | AUPRC | Macro-F1 | Balanced Acc. | Accuracy | Atypical Recall | Cross-layer Jaccard | Cross-head Jaccard | New Patch Ratio | Global Coverage |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | frozen_input_scoring |  | 0.9015 | 0.8180 | 0.5958 | 0.6429 | 0.7460 | 0.0714 | 0.1939 | 0.2311 | 0.7323 | 0.2981 |
| 42 | original_dynamic |  | 0.9072 | 0.8245 | 0.5958 | 0.6429 | 0.7460 | 0.0714 | 0.1065 | 0.2043 | 0.8429 | 0.3371 |
| 42 | static_selection |  | 0.9167 | 0.8291 | 0.6410 | 0.6667 | 0.7619 | 0.1429 | 1.0000 | 0.1996 | 0.0000 | 0.2164 |
| 42 | uniform_random_17 | 17.0 | 0.9153 | 0.8101 | 0.6015 | 0.6190 | 0.7143 | 0.1429 | 0.0256 | 0.0259 | 0.9502 | 0.5608 |
| 42 | uniform_random_29 | 29.0 | 0.9166 | 0.8251 | 0.5870 | 0.6032 | 0.6984 | 0.1429 | 0.0255 | 0.0257 | 0.9503 | 0.5612 |
| 42 | uniform_random_7 | 7.0 | 0.9187 | 0.8217 | 0.6551 | 0.6587 | 0.7460 | 0.2143 | 0.0260 | 0.0258 | 0.9493 | 0.5602 |
| 123 | frozen_input_scoring |  | 0.8883 | 0.7679 | 0.5451 | 0.6230 | 0.7302 | 0.0000 | 0.0794 | 0.0933 | 0.8694 | 0.4056 |
| 123 | original_dynamic |  | 0.8917 | 0.7736 | 0.5451 | 0.6230 | 0.7302 | 0.0000 | 0.0881 | 0.1107 | 0.8552 | 0.4049 |
| 123 | static_selection |  | 0.9153 | 0.8033 | 0.5472 | 0.6190 | 0.7302 | 0.0000 | 1.0000 | 0.0490 | 0.0000 | 0.3038 |
| 123 | uniform_random_17 | 17.0 | 0.9076 | 0.7993 | 0.5341 | 0.6032 | 0.7143 | 0.0000 | 0.0256 | 0.0259 | 0.9502 | 0.5608 |
| 123 | uniform_random_29 | 29.0 | 0.8954 | 0.7938 | 0.5365 | 0.6032 | 0.7143 | 0.0000 | 0.0255 | 0.0257 | 0.9503 | 0.5612 |
| 123 | uniform_random_7 | 7.0 | 0.9132 | 0.8245 | 0.5393 | 0.6032 | 0.7143 | 0.0000 | 0.0260 | 0.0258 | 0.9493 | 0.5602 |

## Paired WSI Prediction Changes

| Seed | Mode | Final class changed | Mean max absolute probability delta |
|---:|---|---:|---:|
| 42 | frozen_input_scoring | 0 / 63 | 0.005105 |
| 42 | original_dynamic | 0 / 63 | 0.000000 |
| 42 | static_selection | 1 / 63 | 0.016183 |
| 42 | uniform_random_17 | 7 / 63 | 0.135647 |
| 42 | uniform_random_29 | 7 / 63 | 0.150814 |
| 42 | uniform_random_7 | 6 / 63 | 0.144639 |
| 123 | frozen_input_scoring | 0 / 63 | 0.002921 |
| 123 | original_dynamic | 0 / 63 | 0.000000 |
| 123 | static_selection | 4 / 63 | 0.044778 |
| 123 | uniform_random_17 | 5 / 63 | 0.103976 |
| 123 | uniform_random_29 | 6 / 63 | 0.112725 |
| 123 | uniform_random_7 | 7 / 63 | 0.124868 |

## Patient-Cluster Paired Bootstrap

- Bootstrap unit: Patient ID; each replicate resamples patient clusters with replacement and retains all Validation WSI belonging to sampled patients.
- Intervals are descriptive 95% percentile intervals for each strategy minus the same-seed Learned Dynamic strategy.

| Seed | Mode | Metric | Delta estimate | 95% CI low | 95% CI high | Valid reps |
|---:|---|---|---:|---:|---:|---:|
| 42 | frozen_input_scoring | accuracy | 0.0000 | 0.0000 | 0.0000 | 2000 |
| 42 | frozen_input_scoring | auprc_macro_ovr | -0.0063 | -0.0164 | -0.0003 | 2000 |
| 42 | frozen_input_scoring | auroc_macro_ovr | -0.0056 | -0.0143 | -0.0004 | 2000 |
| 42 | frozen_input_scoring | balanced_accuracy | 0.0000 | 0.0000 | 0.0000 | 2000 |
| 42 | frozen_input_scoring | macro_f1 | 0.0000 | 0.0000 | 0.0000 | 2000 |
| 42 | static_selection | accuracy | 0.0160 | 0.0000 | 0.0517 | 2000 |
| 42 | static_selection | auprc_macro_ovr | 0.0068 | -0.0179 | 0.0375 | 2000 |
| 42 | static_selection | auroc_macro_ovr | 0.0098 | -0.0070 | 0.0331 | 2000 |
| 42 | static_selection | balanced_accuracy | 0.0233 | 0.0000 | 0.0741 | 2000 |
| 42 | static_selection | macro_f1 | 0.0431 | 0.0000 | 0.1306 | 2000 |
| 42 | uniform_random_17 | accuracy | -0.0340 | -0.1364 | 0.0448 | 2000 |
| 42 | uniform_random_17 | auprc_macro_ovr | -0.0114 | -0.1059 | 0.0953 | 2000 |
| 42 | uniform_random_17 | auroc_macro_ovr | 0.0059 | -0.0520 | 0.0679 | 2000 |
| 42 | uniform_random_17 | balanced_accuracy | -0.0286 | -0.1505 | 0.0667 | 2000 |
| 42 | uniform_random_17 | macro_f1 | -0.0036 | -0.1841 | 0.1366 | 2000 |
| 42 | uniform_random_29 | accuracy | -0.0495 | -0.1515 | 0.0333 | 2000 |
| 42 | uniform_random_29 | auprc_macro_ovr | -0.0013 | -0.0997 | 0.1034 | 2000 |
| 42 | uniform_random_29 | auroc_macro_ovr | 0.0059 | -0.0476 | 0.0636 | 2000 |
| 42 | uniform_random_29 | balanced_accuracy | -0.0436 | -0.1667 | 0.0556 | 2000 |
| 42 | uniform_random_29 | macro_f1 | -0.0152 | -0.2040 | 0.1272 | 2000 |
| 42 | uniform_random_7 | accuracy | -0.0022 | -0.0870 | 0.0715 | 2000 |
| 42 | uniform_random_7 | auprc_macro_ovr | 0.0010 | -0.1024 | 0.1072 | 2000 |
| 42 | uniform_random_7 | auroc_macro_ovr | 0.0078 | -0.0505 | 0.0654 | 2000 |
| 42 | uniform_random_7 | balanced_accuracy | 0.0103 | -0.1001 | 0.1042 | 2000 |
| 42 | uniform_random_7 | macro_f1 | 0.0512 | -0.1209 | 0.1884 | 2000 |
| 123 | frozen_input_scoring | accuracy | 0.0000 | 0.0000 | 0.0000 | 2000 |
| 123 | frozen_input_scoring | auprc_macro_ovr | -0.0087 | -0.0349 | 0.0046 | 2000 |
| 123 | frozen_input_scoring | auroc_macro_ovr | -0.0039 | -0.0134 | 0.0049 | 2000 |
| 123 | frozen_input_scoring | balanced_accuracy | 0.0000 | 0.0000 | 0.0000 | 2000 |
| 123 | frozen_input_scoring | macro_f1 | 0.0000 | 0.0000 | 0.0000 | 2000 |
| 123 | static_selection | accuracy | 0.0014 | -0.0435 | 0.0500 | 2000 |
| 123 | static_selection | auprc_macro_ovr | 0.0263 | -0.0141 | 0.0735 | 2000 |
| 123 | static_selection | auroc_macro_ovr | 0.0246 | -0.0098 | 0.0735 | 2000 |
| 123 | static_selection | balanced_accuracy | -0.0044 | -0.0588 | 0.0370 | 2000 |
| 123 | static_selection | macro_f1 | 0.0018 | -0.0389 | 0.0395 | 2000 |
| 123 | uniform_random_17 | accuracy | -0.0154 | -0.0741 | 0.0364 | 2000 |
| 123 | uniform_random_17 | auprc_macro_ovr | 0.0251 | -0.0599 | 0.1132 | 2000 |
| 123 | uniform_random_17 | auroc_macro_ovr | 0.0151 | -0.0458 | 0.0791 | 2000 |
| 123 | uniform_random_17 | balanced_accuracy | -0.0230 | -0.0972 | 0.0257 | 2000 |
| 123 | uniform_random_17 | macro_f1 | -0.0135 | -0.0684 | 0.0309 | 2000 |
| 123 | uniform_random_29 | accuracy | -0.0168 | -0.0715 | 0.0357 | 2000 |
| 123 | uniform_random_29 | auprc_macro_ovr | 0.0176 | -0.0963 | 0.1210 | 2000 |
| 123 | uniform_random_29 | auroc_macro_ovr | 0.0030 | -0.0709 | 0.0707 | 2000 |
| 123 | uniform_random_29 | balanced_accuracy | -0.0238 | -0.0952 | 0.0267 | 2000 |
| 123 | uniform_random_29 | macro_f1 | -0.0123 | -0.0637 | 0.0316 | 2000 |
| 123 | uniform_random_7 | accuracy | -0.0169 | -0.0727 | 0.0371 | 2000 |
| 123 | uniform_random_7 | auprc_macro_ovr | 0.0474 | -0.0667 | 0.1488 | 2000 |
| 123 | uniform_random_7 | auroc_macro_ovr | 0.0231 | -0.0364 | 0.0806 | 2000 |
| 123 | uniform_random_7 | balanced_accuracy | -0.0240 | -0.0926 | 0.0267 | 2000 |
| 123 | uniform_random_7 | macro_f1 | -0.0090 | -0.0627 | 0.0380 | 2000 |

## 25% Reference and 5% Comparison

- The 25% results below are copied from the completed mechanism audit; they were not rerun.
- Historical 25% `topk_jaccard_mean` is retained only as a legacy field. It was a cross-head statistic in the prior audit and is not relabeled as cross-layer Jaccard.

| Seed | Strategy | 25% AUROC | 5% AUROC | Δ | 25% Macro-F1 | 5% Macro-F1 | Δ | 25% Atypical Recall unavailable | 5% Atypical Recall |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 42 | Learned Dynamic | 0.9154 | 0.9072 | -0.0083 | 0.6269 | 0.5958 | -0.0311 | not recorded | 0.0714 |
| 123 | Learned Dynamic | 0.9253 | 0.8917 | -0.0335 | 0.5472 | 0.5451 | -0.0021 | not recorded | 0.0000 |

## Answers to the Research Questions

1. **Does Learned Dynamic beat Random at 5%?** Mean differences are computed against the three fixed Random seeds. Seed 42 Dynamic AUROC is `0.9072` versus Random mean `0.9169`; Seed 123 is `0.8917` versus `0.9054`. Use the paired bootstrap intervals above; no superiority is claimed unless the interval supports it.
2. **Does Dynamic beat Static?** Seed 42 Dynamic/Static Macro-F1 are `0.5958`/`0.6410`; Seed 123 are `0.5451`/`0.5472`.
3. **Is updated Representation more valuable than Frozen Input?** Compare the paired WSI probability deltas and bootstrap results. The report keeps this separate from the historical Frozen Input definition because the 5% version uses per-layer initial-representation LayerNorm.
4. **Does the mechanism gain expand relative to 25%?** This is a stress-test comparison only: the checkpoint was trained at 25%, so any 5% change reflects inference-budget sensitivity, not native 5% training capability.
5. **Does 5% cause severe classification degradation?** Judge this from the 5%-versus-25% paired metric table, Atypical Recall, and bootstrap intervals. This is not a claim about a 5%-trained model.

## Scope and Interpretation

- This is a 25%-trained / 5%-inference pressure test.
- Fixed-checkpoint intervention results do not establish the result of retraining at 5% Budget.
- Cross-layer and cross-head Jaccard are reported as separate columns.
- `paired_wsi_predictions.csv` contains per-WSI probability and final-class changes; `selection_statistics.csv` contains selection-only statistics.
- Optional efficiency validation was skipped because no GPU window was available without affecting other formal jobs.

## Artifacts

- `mechanism_summary.md`
- `per_seed_metrics.csv`
- `paired_wsi_predictions.csv`
- `selection_statistics.csv`
- `bootstrap_results.csv`
- `protocol.json`
- `dynamic_forward_parity.csv`
- `dynamic_forward_parity_corrected.csv`
- `check_low_budget_parity.py`
- `reference_25pct_v0_summary.csv`
