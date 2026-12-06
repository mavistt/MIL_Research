# Phase 3 Mechanism Verification Report

## Material Passport

- Type: inference-only ReSA-MIL mechanism verification
- Status: COMPLETE for the executed Validation scope
- Dataset: TCGA-NSCLC Validation only (207 WSI / 192 patients)
- Test access: forbidden and not performed
- Checkpoint SHA-256: `f267fabc6c1926514765005e5f1a142e87027658e0a7de9fd8d443badd8c2bf0`
- Manifest SHA-256: `4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`
- Code commit: `71a45f4a15ad3fde1a1061bbbc93fa739b45ef5f`

## Selection behavior

The Stage A I0/I1/I2/random selection indices were reused. Patch counts are taken from the validated Manifest and checked against the actual Validation bags. `layer2_global_new_count` means the size of union(Layer 2 selections) minus union(Layer 1 selections), so a patch already visited by another head is not counted as globally new.

| policy                  |   n_wsi |   layerwise_jaccard_mean |   headwise_new_selection_rate_mean |   layer2_global_new_count_mean |   cross_layer_union_coverage_mean |
|:------------------------|--------:|-------------------------:|-----------------------------------:|-------------------------------:|----------------------------------:|
| I0_original             |     207 |                0.08974   |                           0.846534 |                        1253.97 |                          0.998506 |
| I1_static               |     207 |                1         |                           0        |                           0    |                          0.902167 |
| I2_shared               |     207 |                0.0241123 |                           0.967708 |                        3078.84 |                          0.492139 |
| I3_uniform_random_seed0 |     207 |                0.143224  |                           0.749539 |                        1136.43 |                          0.989993 |
| I3_uniform_random_seed1 |     207 |                0.142697  |                           0.750337 |                        1135.9  |                          0.990069 |
| I3_uniform_random_seed2 |     207 |                0.142832  |                           0.750139 |                        1138.5  |                          0.989971 |
| I3_uniform_random_seed3 |     207 |                0.142999  |                           0.749894 |                        1132.82 |                          0.989992 |
| I3_uniform_random_seed4 |     207 |                0.143184  |                           0.749597 |                        1134.31 |                          0.989933 |

## Context-dependent re-selection

Layer-2 Q/K/V always use the normally updated Layer-2 input. Only the scoring basis is changed for the pre-MLP and pre-block controls, after applying the same Layer-2 LayerNorm as the normal path. Therefore these controls do not test a new model; they test whether the fixed Layer-2 scorer is sensitive to intermediate context.

| selection_basis         |   n_wsi |   topk_jaccard_mean |   scorer_rank_spearman_mean |   absolute_probability_difference_mean |   correct_class_margin_delta_mean |   loss_delta_mean |   prediction_flip_rate |
|:------------------------|--------:|--------------------:|----------------------------:|---------------------------------------:|----------------------------------:|------------------:|-----------------------:|
| normal_updated_features |     207 |            1        |                    1        |                             0          |                         0         |        0          |                      0 |
| pre_mlp_features        |     207 |            0.626077 |                    0.879948 |                             0.00194008 |                         0.0602765 |       -0.00116261 |                      0 |
| pre_block1_features     |     207 |            0.405202 |                    0.630742 |                             0.00186846 |                         0.0450076 |       -0.00121995 |                      0 |

### Context-control classification metrics

| selection_basis         |   WSI AUROC |   WSI positive AP |   WSI Macro-F1 |   Patient AUROC |   Patient positive AP |   Patient Macro-F1 |
|:------------------------|------------:|------------------:|---------------:|----------------:|----------------------:|-------------------:|
| normal_updated_features |    0.98292  |          0.983026 |       0.917844 |        0.981554 |              0.983786 |            0.91644 |
| pre_mlp_features        |    0.983014 |          0.983061 |       0.917844 |        0.981662 |              0.983824 |            0.91644 |
| pre_block1_features     |    0.982733 |          0.982755 |       0.917844 |        0.981337 |              0.983515 |            0.91644 |

## Newly selected token contribution

`no_revisit` masks Layer-1-selected patches before Layer-2 top-k. `matched_random_new` preserves each head's original number of new patches and replaces those new identities with deterministic random candidates outside the Layer-1 set, while preserving the original reused count. Both controls keep the Layer-2 budget and attention tensor shape unchanged.

| variant            |   n_wsi |   n_patients |   wsi_benefit_fraction_margin |   wsi_harm_fraction_margin |   wsi_neutral_fraction_margin |   wsi_prediction_flip_rate |   mean_margin_delta |   mean_loss_delta |   mean_probability_difference |
|:-------------------|--------:|-------------:|------------------------------:|---------------------------:|------------------------------:|---------------------------:|--------------------:|------------------:|------------------------------:|
| dynamic_original   |     207 |          192 |                      0        |                   0        |                             1 |                          0 |           0         |        0          |                   0           |
| no_revisit         |     207 |          192 |                      0.821256 |                   0.178744 |                             0 |                          0 |           0.0274134 |        0.00128821 |                   0.000928166 |
| matched_random_new |     207 |          192 |                      0.410628 |                   0.589372 |                             0 |                          0 |          -0.0347302 |       -0.00944231 |                   0.00575769  |

### Prediction metrics under contribution controls

| variant            |   WSI AUROC |   WSI positive AP |   WSI Macro-F1 |   Patient AUROC |   Patient positive AP |   Patient Macro-F1 |
|:-------------------|------------:|------------------:|---------------:|----------------:|----------------------:|-------------------:|
| dynamic_original   |    0.98292  |          0.983026 |       0.917844 |        0.981554 |              0.983786 |            0.91644 |
| no_revisit         |    0.982733 |          0.982871 |       0.917844 |        0.981337 |              0.983625 |            0.91644 |
| matched_random_new |    0.982357 |          0.98202  |       0.917844 |        0.981011 |              0.982895 |            0.91644 |

### Patient-level paired bootstrap

| variant            | metric                         |         mean |       ci_low |     ci_high |   n_boot |   seed |
|:-------------------|:-------------------------------|-------------:|-------------:|------------:|---------:|-------:|
| dynamic_original   | patient_margin_delta           |  0           |  0           |  0          |    10000 |  12345 |
| dynamic_original   | patient_loss_delta             |  0           |  0           |  0          |    10000 |  12346 |
| dynamic_original   | patient_probability_difference |  0           |  0           |  0          |    10000 |  12347 |
| no_revisit         | patient_margin_delta           |  0.0274134   |  0.0217865   |  0.0326973  |    10000 |  12345 |
| no_revisit         | patient_loss_delta             |  0.00128821  |  0.000153317 |  0.00264929 |    10000 |  12346 |
| no_revisit         | patient_probability_difference |  0.000928166 |  0.000695995 |  0.00119422 |    10000 |  12347 |
| matched_random_new | patient_margin_delta           | -0.0347302   | -0.0579884   | -0.0110574  |    10000 |  12345 |
| matched_random_new | patient_loss_delta             | -0.00944231  | -0.0180555   | -0.0025781  |    10000 |  12346 |
| matched_random_new | patient_probability_difference |  0.00575769  |  0.00380966  |  0.00811369 |    10000 |  12347 |

## Interpretation guardrails

1. Selection changes and non-zero re-selection rates establish that the dynamic policy is operational, not that it selects true pathology evidence.
2. A positive margin delta or lower loss in a control is a model-prediction effect, not a lesion-localization result.
3. All reported comparisons are single-checkpoint, single-seed Validation analyses. No multi-seed stability or Test generalization claim is made.
4. Coordinates are used only for selection heatmaps; without independently validated lesion annotations, the heatmaps are not pathology evidence maps.

## Output inventory

- `selection_behavior_per_wsi.csv` and `selection_behavior_summary.csv`
- `context_dependent_selection_per_wsi.csv`, `context_dependent_selection_summary.csv`, and JSON summary
- `new_token_contribution_per_wsi.csv`, summary, and patient-level paired bootstrap CSV
- `figures/` with distributions, intervention plots, and representative selection heatmaps
- `run_metadata.json` and `config_snapshot.json`
