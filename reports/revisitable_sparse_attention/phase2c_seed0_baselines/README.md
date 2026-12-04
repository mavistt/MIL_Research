# Phase 2C Seed 0 Baseline Result Sync

This directory contains the completed ABMIL Seed 0 Validation snapshot copied
from the HPC output directory. It contains only small, reviewable metrics,
predictions, training history, and metadata. Checkpoints, HDF5 files, Feature
Cache, and temporary logs are intentionally excluded.

## ABMIL

- Task: TCGA-NSCLC
- Split: existing patient-level seed-1234 split
- Validation: 207 WSI / 192 patients
- Seed: 0
- Best epoch: 2
- Actual epochs: 10
- WSI AUROC: 0.9779466967
- WSI macro OVR AP: 0.9784873719
- WSI positive-class AP: 0.9766866143
- WSI Macro-F1: 0.9416353383
- Patient AUROC: 0.9753689236
- Patient macro OVR AP: 0.9758295624
- Patient Macro-F1: 0.9374932176
- Peak GPU memory: 368.19 MiB
- Test HDF5 access: forbidden/not performed

Dense Transformer was still running when this snapshot was synchronized and
is intentionally not represented as a completed result here.
