# Independent Frozen-Checkpoint Test Evaluation

This report evaluates existing best-validation checkpoints only. No architecture change, retraining, new split, or Test-label threshold search was performed. Binary thresholds were selected on Validation predictions by maximum Macro-F1 and then frozen for Test.

## Status policy

- `formal_complete` entries are eligible for Mean ± Sample Std summaries.
- V1 Seed 2 uses the existing `checkpoint_best.pt` and is labeled `partial_existing_checkpoint`; it is excluded from formal-complete aggregation.
- Missing checkpoints remain explicitly listed in `evaluation_manifest.json` and are not imputed.

## Per-seed default-threshold results

| Dataset | Model | Seed | Status | Test WSI AUROC | Test WSI Macro-F1 | Test Patient AUROC | Test Patient Macro-F1 | Val threshold |
|---|---|---:|---|---:|---:|---:|---:|---:|
| NSCLC | abmil | 1 | formal_complete | 0.9677 | 0.9373 | 0.9674 | 0.9468 | 0.5804 |
| NSCLC | abmil | 2 | formal_complete | 0.9763 | 0.9552 | 0.9742 | 0.9468 | 0.5000 |
| NSCLC | clam_sb | 1 | formal_complete | 0.9850 | 0.9464 | 0.9855 | 0.9361 | 0.3704 |
| NSCLC | clam_sb | 2 | formal_complete | 0.9751 | 0.9462 | 0.9733 | 0.9468 | 0.3135 |
| NSCLC | dense_transformer | 1 | formal_complete | 0.9767 | 0.9000 | 0.9778 | 0.9037 | 0.0333 |
| NSCLC | dense_transformer | 2 | formal_complete | 0.9731 | 0.9462 | 0.9724 | 0.9468 | 0.4218 |
| NSCLC | resa_v0 | 1 | formal_complete | 0.9799 | 0.9464 | 0.9792 | 0.9361 | 0.9857 |
| NSCLC | resa_v0 | 2 | formal_complete | 0.9744 | 0.9641 | 0.9742 | 0.9574 | 0.2858 |
| NSCLC | resa_v1 | 0 | formal_complete | 0.9786 | 0.9464 | 0.9783 | 0.9361 | 0.5674 |
| NSCLC | resa_v1 | 1 | formal_complete | 0.9869 | 0.9460 | 0.9878 | 0.9468 | 0.0957 |
| NSCLC | resa_v1 | 2 | partial_existing_checkpoint | 0.9744 | 0.9641 | 0.9728 | 0.9574 | 0.5000 |
| NSCLC | resa_v2 | 0 | formal_complete | 0.9831 | 0.9373 | 0.9828 | 0.9468 | 0.2711 |
| NSCLC | resa_v2 | 1 | formal_complete | 0.9751 | 0.9193 | 0.9724 | 0.9042 | 0.4133 |
| NSCLC | resa_v2 | 2 | formal_complete | 0.9741 | 0.9463 | 0.9733 | 0.9468 | 0.7483 |
| HER2_binary | abmil | 42 | formal_complete | 0.7715 | 0.6514 | 0.7715 | 0.6514 | 0.4394 |
| HER2_binary | abmil | 123 | formal_complete | 0.8190 | 0.6058 | 0.8190 | 0.6058 | 0.3884 |
| HER2_binary | clam_sb | 42 | formal_complete | 0.7593 | 0.6482 | 0.7593 | 0.6482 | 0.2478 |
| HER2_binary | clam_sb | 123 | formal_complete | 0.8167 | 0.6089 | 0.8167 | 0.6089 | 0.3493 |
| HER2_binary | resa_v0 | 42 | formal_complete | 0.8068 | 0.4202 | 0.8068 | 0.4202 | 0.1163 |
| HER2_binary | resa_v0 | 123 | formal_complete | 0.7996 | 0.5820 | 0.7996 | 0.5820 | 0.3503 |
| RCC | abmil | 0 | formal_complete | 0.9978 | 0.9834 | 0.9976 | 0.9809 | NA |
| RCC | abmil | 1 | formal_complete | 0.9978 | 0.9834 | 0.9977 | 0.9809 | NA |
| RCC | abmil | 2 | formal_complete | 0.9987 | 0.9834 | 0.9984 | 0.9809 | NA |
| RCC | clam_sb | 0 | formal_complete | 0.9974 | 0.9672 | 0.9973 | 0.9625 | NA |
| RCC | clam_sb | 1 | formal_complete | 0.9984 | 0.9577 | 0.9988 | 0.9809 | NA |
| RCC | clam_sb | 2 | formal_complete | 0.9970 | 0.9756 | 0.9969 | 0.9812 | NA |
| RCC | dense_transformer | 0 | formal_complete | 0.9937 | 0.9256 | 0.9941 | 0.9220 | NA |
| RCC | dense_transformer | 1 | formal_complete | 0.9902 | 0.9500 | 0.9890 | 0.9463 | NA |
| RCC | dense_transformer | 2 | formal_complete | 0.9990 | 0.9753 | 0.9992 | 0.9812 | NA |
| RCC | resa_v0 | 0 | formal_complete | 0.9858 | 0.9407 | 0.9847 | 0.9618 | NA |
| RCC | resa_v0 | 1 | formal_complete | 0.9968 | 0.9502 | 0.9975 | 0.9551 | NA |
| RCC | resa_v0 | 2 | formal_complete | 0.9862 | 0.9834 | 0.9835 | 0.9809 | NA |

## Formal-complete mean ± sample std

| Dataset | Model | Level | AUROC | Macro-F1 |
|---|---|---|---:|---:|
| HER2_binary | abmil | WSI | 0.7953 ± 0.0336 | 0.6286 ± 0.0322 |
| HER2_binary | abmil | Patient | 0.7953 ± 0.0336 | 0.6286 ± 0.0322 |
| HER2_binary | clam_sb | WSI | 0.7880 ± 0.0406 | 0.6285 ± 0.0278 |
| HER2_binary | clam_sb | Patient | 0.7880 ± 0.0406 | 0.6285 ± 0.0278 |
| HER2_binary | resa_v0 | WSI | 0.8032 ± 0.0051 | 0.5011 ± 0.1144 |
| HER2_binary | resa_v0 | Patient | 0.8032 ± 0.0051 | 0.5011 ± 0.1144 |
| NSCLC | abmil | WSI | 0.9720 ± 0.0061 | 0.9462 ± 0.0127 |
| NSCLC | abmil | Patient | 0.9708 ± 0.0048 | 0.9468 ± 0.0000 |
| NSCLC | clam_sb | WSI | 0.9800 ± 0.0070 | 0.9463 ± 0.0001 |
| NSCLC | clam_sb | Patient | 0.9794 ± 0.0086 | 0.9415 ± 0.0075 |
| NSCLC | dense_transformer | WSI | 0.9749 ± 0.0025 | 0.9231 ± 0.0326 |
| NSCLC | dense_transformer | Patient | 0.9751 ± 0.0038 | 0.9253 ± 0.0305 |
| NSCLC | resa_v0 | WSI | 0.9771 ± 0.0038 | 0.9553 ± 0.0125 |
| NSCLC | resa_v0 | Patient | 0.9767 ± 0.0035 | 0.9467 ± 0.0151 |
| NSCLC | resa_v1 | WSI | 0.9827 ± 0.0059 | 0.9462 ± 0.0003 |
| NSCLC | resa_v1 | Patient | 0.9830 ± 0.0067 | 0.9414 ± 0.0075 |
| NSCLC | resa_v2 | WSI | 0.9774 ± 0.0049 | 0.9343 ± 0.0137 |
| NSCLC | resa_v2 | Patient | 0.9762 ± 0.0058 | 0.9326 ± 0.0246 |
| RCC | abmil | WSI | 0.9981 ± 0.0006 | 0.9834 ± 0.0000 |
| RCC | abmil | Patient | 0.9979 ± 0.0005 | 0.9809 ± 0.0000 |
| RCC | clam_sb | WSI | 0.9976 ± 0.0007 | 0.9668 ± 0.0090 |
| RCC | clam_sb | Patient | 0.9977 ± 0.0010 | 0.9749 ± 0.0107 |
| RCC | dense_transformer | WSI | 0.9943 ± 0.0045 | 0.9503 ± 0.0248 |
| RCC | dense_transformer | Patient | 0.9941 ± 0.0051 | 0.9498 ± 0.0298 |
| RCC | resa_v0 | WSI | 0.9896 ± 0.0062 | 0.9581 ± 0.0224 |
| RCC | resa_v0 | Patient | 0.9885 ± 0.0078 | 0.9659 ± 0.0134 |

## Threshold and BCNB calibration diagnostics

See `test_metrics_by_seed.csv` and each per-checkpoint `metrics.json` for both default 0.5 and Validation-frozen thresholds, Positive-class AUPRC, Brier score, and positive/negative probability means. Test labels were used only after threshold freezing for final evaluation.

## Learning and mechanism diagnostics

Each `metrics.json` preserves checkpoint history when available and records Validation-only ReSA traces. V0 scorer updates, V1 CLS-interaction intervention, and V2 history-disabled Layer-2 Top-K changes are stored under the `mechanism` field. These diagnostics are not used to select Test results.

## Provenance

- `evaluation_manifest.json`: all requested entries and explicit missing/partial status.
- `metrics_all.json`: complete per-seed JSON metrics and checkpoint SHA-256 provenance.
- `test_metrics_by_seed.csv`: long-form WSI/Patient metrics.
- `test_metrics_mean_std.csv`: formal-complete Mean ± Sample Std.
- `predictions_*`: Validation and independent Test WSI/Patient predictions per checkpoint.
- `frozen_test_evaluation.yaml`: evaluation protocol and requested matrix.
