# BRACS ReSA Mechanism and Learning-Effectiveness Audit

## Material Passport

- Type: fixed-checkpoint mechanism audit
- Branch: `research/bracs-resa-mechanism-audit`
- Source branch: `experiments/bracs-conch-v15`
- Data split used for interventions: Validation only
- Test HDF5 access: forbidden; existing Test Predictions were used only for descriptive distribution checks
- No retraining, no architecture edits, no budget scan

## Evidence Classification

| Question | Classification | Evidence |
|---|---|---|
| Do ReSA parameters learn? | SUPPORTED | Existing V0/V1/V2 histories contain non-zero scorer gradients and parameter-change diagnostics; V2 alpha/beta are non-zero after training. |
| Do learned parameters change selection? | SUPPORTED | Selection score/Top-K summaries and V0 paired interventions show layer/head selection changes under fixed checkpoints. |
| Does selection affect predictions? | PARTIALLY_SUPPORTED | Fixed V0 interventions change AUROC/AUPRC in some seeds, while Macro-F1/accuracy are often unchanged; V1/V2 outputs must be interpreted per mechanism and seed. |
| Does selection provide positive performance contribution? | NOT_SUPPORTED | V0 Static/Frozen can improve AUROC in Seed 42 but not consistently in Seed 123; Random controls are competitive and no mechanism-specific gain is stable. |
| Does V1 CLS Conditioning alter the forward computation? | SUPPORTED | Disable/swap changes the condition term and per-WSI probabilities, but not aggregate validation metrics at the frozen checkpoint. |
| Does V1 CLS Conditioning provide positive performance contribution? | NOT_SUPPORTED | AUROC/AUPRC/Macro-F1 are unchanged to the reported precision for both seeds; retrained-ablation evidence is out of scope. |
| Does V2 Selection History alter the forward computation? | SUPPORTED | Alpha/beta are non-zero; disabling them changes selection statistics and per-WSI probabilities slightly. |
| Does V2 Selection History provide positive performance contribution? | NOT_SUPPORTED | Disabling alpha/beta leaves aggregate validation metrics unchanged at the frozen checkpoint; retrained-ablation evidence is out of scope. |

## Task A — Existing Learning Records

- Epoch metric rows: 2313
- Protocol rows: 12
- Baseline per-epoch Macro-F1/class metrics are marked missing when the formal baseline trainer did not save per-epoch WSI predictions.
- Validation metrics are WSI-level. Patient-level metrics are not used for mechanism conclusions because BRACS patients can contain mixed labels.

### Best-Epoch Alignment

| Model | Seed | Best AUROC epoch | Best Macro-F1 epoch | Same epoch |
|---|---:|---:|---:|---|
| abmil | 42 | 5 | NA | None |
| abmil | 123 | 9 | NA | None |
| clam_sb | 42 | 5 | NA | None |
| clam_sb | 123 | 13 | NA | None |
| dense_transformer | 42 | 4 | 12 | False |
| dense_transformer | 123 | 9 | 5 | False |
| resa_v0 | 42 | 8 | 16 | False |
| resa_v0 | 123 | 2 | 5 | False |
| resa_v1 | 42 | 16 | 16 | True |
| resa_v1 | 123 | 3 | 8 | False |
| resa_v2 | 42 | 1 | 5 | False |
| resa_v2 | 123 | 2 | 5 | False |

### Seed 123 F1-Drop Diagnosis

- Dense/V0/V1 Seed 123 validation AUROC remains 0.9132/0.9253/0.9158, but Atypical (class 1) recall is 0.000/0.000/0.071 with predicted-class counts 0/0/1 out of 14 true Atypical WSIs; this is a concrete Atypical prediction collapse.
- The class-level CSV and epoch details show that the F1 drop is primarily a decision/class-recall problem: benign and malignant recall remain high while Atypical is suppressed.
- This is a descriptive diagnosis, not a claim that the architecture is disproven.

## Task B — V0 Fixed-Checkpoint Interventions

- All modes use the same validation WSI, checkpoint, CLS path, layer/head token counts, and 25% budget.
- Random controls use fixed seeds 7, 17, and 29.
- Cumulative/new coverage is compared against Random through `newly_selected_patch_ratio_mean`; high coverage alone is not treated as evidence of usefulness.

| Seed | Mode | AUROC | AUPRC | Macro-F1 | Δ AUROC vs Original | Δ Macro-F1 vs Original | Top-K Jaccard | Cross-head diversity |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | frozen_input_scoring | 0.9185 | 0.8214 | 0.6269 | 0.0030 | 0.0000 | 0.3256 | 0.6744 |
| 42 | original_dynamic | 0.9154 | 0.8174 | 0.6269 | 0.0000 | 0.0000 | 0.2991 | 0.7009 |
| 42 | static_selection | 0.9218 | 0.8316 | 0.6294 | 0.0064 | 0.0025 | 0.2780 | 0.7220 |
| 42 | uniform_random_17 | 0.9256 | 0.8270 | 0.6156 | 0.0102 | -0.0113 | 0.1430 | 0.8570 |
| 42 | uniform_random_29 | 0.9115 | 0.8081 | 0.6294 | -0.0039 | 0.0025 | 0.1429 | 0.8571 |
| 42 | uniform_random_7 | 0.9229 | 0.8260 | 0.6294 | 0.0075 | 0.0025 | 0.1429 | 0.8571 |
| 123 | frozen_input_scoring | 0.9248 | 0.8258 | 0.5472 | -0.0005 | 0.0000 | 0.2049 | 0.7951 |
| 123 | original_dynamic | 0.9253 | 0.8263 | 0.5472 | 0.0000 | 0.0000 | 0.2103 | 0.7897 |
| 123 | static_selection | 0.9116 | 0.7991 | 0.5496 | -0.0137 | 0.0024 | 0.1570 | 0.8430 |
| 123 | uniform_random_17 | 0.9108 | 0.8078 | 0.5341 | -0.0145 | -0.0131 | 0.1430 | 0.8570 |
| 123 | uniform_random_29 | 0.9170 | 0.8114 | 0.5365 | -0.0083 | -0.0107 | 0.1429 | 0.8571 |
| 123 | uniform_random_7 | 0.9134 | 0.8044 | 0.5365 | -0.0119 | -0.0107 | 0.1429 | 0.8571 |

## Task C — V1/V2 Minimal Interventions

| Model | Seed | Mode | AUROC | AUPRC | Macro-F1 | Condition term | Top-K Jaccard |
|---|---:|---|---:|---:|---:|---:|---:|
| resa_v1 | 42 | cross_wsi_cls_swap | 0.9251 | 0.8240 | 0.7669 | 0.0183 | 0.3849 |
| resa_v1 | 42 | disable_layer2_cls | 0.9251 | 0.8240 | 0.7669 | 0.0152 | 0.3849 |
| resa_v1 | 42 | original_cls | 0.9251 | 0.8240 | 0.7669 | 0.0183 | 0.3849 |
| resa_v1 | 123 | cross_wsi_cls_swap | 0.9158 | 0.8100 | 0.5980 | 0.0208 | 0.1804 |
| resa_v1 | 123 | disable_layer2_cls | 0.9158 | 0.8100 | 0.5980 | 0.0201 | 0.1803 |
| resa_v1 | 123 | original_cls | 0.9158 | 0.8100 | 0.5980 | 0.0208 | 0.1804 |
| resa_v2 | 42 | disable_alpha_beta | 0.9015 | 0.7890 | 0.5365 | 0.0000 | 0.2952 |
| resa_v2 | 42 | original_history | 0.9015 | 0.7890 | 0.5365 | 0.0024 | 0.2960 |
| resa_v2 | 123 | disable_alpha_beta | 0.9120 | 0.8063 | 0.5341 | 0.0000 | 0.2100 |
| resa_v2 | 123 | original_history | 0.9120 | 0.8063 | 0.5341 | 0.0014 | 0.2102 |

## Interpretation

1. Parameter-learning evidence is stronger than performance-contribution evidence: scorer gradients and updates are present, but fixed interventions do not show a consistent positive gain over the learned dynamic policy.
2. Seed 123 F1 degradation is compatible with a decision/calibration/class-recall problem: AUROC can stay high while Atypical recall and Macro-F1 fall.
3. Random selection is a necessary baseline for coverage claims. Dynamic/revisitable selection should not be credited merely because it has a different or higher cumulative coverage pattern.
4. V1/V2 paths are active enough to change internal terms and some per-WSI probabilities, but the changes are too small to produce aggregate metric movement at the frozen checkpoint; retrained ablations are still required for causal performance claims.

## Recommended Next Steps — Not Started

- First validate decision-side fixes: class-balanced loss or calibration/threshold analysis on Validation only, with the same Test protocol held out.
- Then run small, prespecified retrained ablations for V0 versus Random/Static/Frozen and V1/V2 mechanism removals; keep the current fixed-checkpoint audit as a diagnostic companion.
- Track scorer gradient/update health, selection stability, Atypical recall, and paired selection deltas jointly; do not optimize AUROC alone.

## Artifacts

- `task_a_epoch_metrics.csv`, `task_a_epoch_metric_details.json`
- `task_a_prediction_distribution.csv`, `task_a_best_epoch_alignment.json`
- `task_a_confusion_matrices.csv`
- `task_a_training_diagnostics.json`, `task_a_selection_score_summary.csv`
- `task_a_protocol_audit.json`
- `task_b_v0_summary.csv`, `task_b_v0_paired_wsi.csv`, `task_b_v0_paired_deltas.csv`
- `task_c_summary.csv`, `task_c_paired_wsi.csv` when available
