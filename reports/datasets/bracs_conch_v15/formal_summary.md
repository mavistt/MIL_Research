# BRACS CONCH v1.5 Formal Experiment Summary

- Branch: `experiments/bracs-conch-v15`
- Code commit at summary time: `9b548375b70fdeb71617a42691ceee5271ba3d39`
- Feature revision: `a511289348760870f0bb2ac397fb4134b0b04e52`
- HDF5: 547; input dimension: 768; classes: 3
- Effective split: train 397, val 63, test 87
- Bag length: min 193, median 12740.0, mean 13642.9, P95 24639.1, max 31554
- Primary metrics are WSI-level. Patient-level metrics are not reported because BRACS patients can contain mixed labels.
- Test evaluation used the best validation checkpoint; test was not used for model selection, tuning, or thresholding.

## Mean ± Sample Std

| Model | AUROC OVR | AUPRC | Macro-F1 | Balanced Acc. | Accuracy |
|---|---:|---:|---:|---:|---:|
| abmil | 0.8830 ± 0.0071 | 0.7682 ± 0.0032 | 0.6217 ± 0.0378 | 0.6653 ± 0.0160 | 0.7184 ± 0.0081 |
| clam_sb | 0.9046 ± 0.0014 | 0.8041 ± 0.0076 | 0.7149 ± 0.0306 | 0.7221 ± 0.0234 | 0.7586 ± 0.0163 |
| dense_transformer | 0.9028 ± 0.0021 | 0.8084 ± 0.0118 | 0.6144 ± 0.1255 | 0.6569 ± 0.0746 | 0.7069 ± 0.0569 |
| resa_v0 | 0.8913 ± 0.0052 | 0.7845 ± 0.0264 | 0.6257 ± 0.1459 | 0.6662 ± 0.0877 | 0.7126 ± 0.0650 |
| resa_v1 | 0.9009 ± 0.0095 | 0.7965 ± 0.0034 | 0.6454 ± 0.1569 | 0.6848 ± 0.0993 | 0.7241 ± 0.0650 |
| resa_v2 | 0.8914 ± 0.0225 | 0.7768 ± 0.0138 | 0.5225 ± 0.0045 | 0.5990 ± 0.0074 | 0.6609 ± 0.0081 |

## Interpretation Notes

- These results are descriptive rather than a prespecified claim that ReSA must outperform baselines.
- Compare both seeds and all metrics; AUROC alone does not capture the atypical-class behavior.
- The BRACS bags are much longer than the existing BCNB CONCH v1 bags, so runtime and memory should be reported alongside accuracy metrics.
