# ReSA-MIL v0 Multi-seed Cross-dataset Summary

All entries are validation-only; Test HDF5 was not opened or used for selection.

## Completion

- NSCLC: 4/12 model-seed runs have both WSI and patient predictions.
- RCC: 0/12 model-seed runs have both WSI and patient predictions.

## Mean ± Std

| Dataset | Model | Level | AUROC | Macro AUPRC | Macro-F1 | Balanced Accuracy | GPU memory MiB |
|---|---|---|---:|---:|---:|---:|---:|
| NSCLC | abmil | patient | 0.975369 ± 0.000000 | 0.975830 ± 0.000000 | 0.937493 ± 0.000000 | 0.937500 ± 0.000000 | 368.190000 ± 0.000000 |
| NSCLC | abmil | wsi | 0.977947 ± 0.000000 | 0.978487 ± 0.000000 | 0.941635 ± 0.000000 | 0.941019 ± 0.000000 | 368.190000 ± 0.000000 |
| NSCLC | clam_sb | patient | 0.982964 ± 0.000000 | 0.983334 ± 0.000000 | 0.937473 ± 0.000000 | 0.937500 ± 0.000000 | 1237.550000 ± 0.000000 |
| NSCLC | clam_sb | wsi | 0.984985 ± 0.000000 | 0.985061 ± 0.000000 | 0.941536 ± 0.000000 | 0.940315 ± 0.000000 | 1237.550000 ± 0.000000 |
| NSCLC | dense_transformer | patient | 0.983398 ± 0.000000 | 0.983776 ± 0.000000 | 0.947911 ± 0.000000 | 0.947917 ± 0.000000 | 2103.210000 ± 0.000000 |
| NSCLC | dense_transformer | wsi | 0.984797 ± 0.000000 | 0.985241 ± 0.000000 | 0.951363 ± 0.000000 | 0.950732 ± 0.000000 | 2103.210000 ± 0.000000 |
| NSCLC | resa_v0 | patient | 0.981554 ± 0.000000 | 0.982174 ± 0.000000 | 0.916440 ± 0.000000 | 0.916667 ± 0.000000 | 2271.090000 ± 0.000000 |
| NSCLC | resa_v0 | wsi | 0.982920 ± 0.000000 | 0.983666 ± 0.000000 | 0.917844 ± 0.000000 | 0.921312 ± 0.000000 | 2271.090000 ± 0.000000 |
| RCC | abmil | patient | NA | NA | NA | NA | NA |
| RCC | abmil | wsi | NA | NA | NA | NA | NA |
| RCC | clam_sb | patient | NA | NA | NA | NA | NA |
| RCC | clam_sb | wsi | NA | NA | NA | NA | NA |
| RCC | dense_transformer | patient | NA | NA | NA | NA | NA |
| RCC | dense_transformer | wsi | NA | NA | NA | NA | NA |
| RCC | resa_v0 | patient | NA | NA | NA | NA | NA |
| RCC | resa_v0 | wsi | NA | NA | NA | NA | NA |
