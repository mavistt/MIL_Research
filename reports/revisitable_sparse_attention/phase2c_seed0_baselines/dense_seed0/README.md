# Phase 2C Seed 0 Dense Transformer Baseline

This snapshot records the completed full-data Dense Transformer baseline.
Only small metrics, predictions, history, and metadata are synchronized.
Checkpoints, HDF5, and Feature Cache are excluded.

- Task: TCGA-NSCLC
- Validation: 207 WSI / 192 patients
- Seed: 0
- Actual epochs: 16
- Best epoch: 8
- WSI AUROC: 0.9847972973
- WSI macro OVR AP: 0.9852412373
- WSI positive-class AP: 0.9842857971
- WSI Macro-F1: 0.9513627820
- Patient AUROC: 0.9833984375
- Patient macro OVR AP: 0.9837760117
- Patient positive-class AP: 0.9848404648
- Patient Macro-F1: 0.9479110147
- Runtime: 32270.23 seconds
- Peak GPU memory: 2103.21 MiB
- Test HDF5 access: forbidden/not performed

The source run completed without Test access and used the full Train/Val
split. The result is a Seed 0 baseline, not a cross-seed conclusion.
