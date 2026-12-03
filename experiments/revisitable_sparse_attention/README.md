# ReSA-MIL Independent HPC Workspace

This directory is the isolated workspace for ReSA-MIL dataset readiness and later experiments. It is separate from CAMELYON16 and from the Conditional Evidence Selection work.

The canonical HPC root is `/data2/lyt/WSI-MIL-ReSA-MIL`. Large data and runtime outputs stay outside Git history.

```text
WSI-MIL-ReSA-MIL/
├── data/
│   ├── external/uni2h_features/        # 1947 UNI2-h HDF5 files; excluded from Git
│   ├── manifests/                      # frozen patient-level manifests
│   └── samples/                         # explicitly selected samples only
├── experiments/revisitable_sparse_attention/
│   ├── dataset_feature_audit/
│   │   ├── diagnostics/                 # HTTP/HF/HDF5 diagnostic outputs
│   │   ├── logs/                        # audit logs
│   │   ├── manifests/                   # audit-stage manifests
│   │   ├── reports/                     # HPC-side summaries
│   │   └── samples/                     # small authenticated samples
│   ├── baselines/                       # future 1536-D baseline runs
│   ├── resa_mil/                        # future ReSA-MIL runs; empty in Phase 1
│   └── artifacts/
│       ├── figures/
│       └── tables/
├── outputs/revisitable_sparse_attention/ # generated outputs, not checkpoints
└── checkpoints/revisitable_sparse_attention/ # reserved; no Teacher or baseline files copied
```

Phase 1 downloaded and audited exactly five UNI2-h Cohorts: NSCLC (LUAD/LUSC, 1053 files) and RCC (KICH/KIRC/KIRP, 894 files), 1947 files total. CONCH v1.5 remains index-only; CPTAC, WSI, Encoder weights, checkpoints, and model outputs are not stored here. HDF5 payloads and caches remain outside Git history.

The labels in the manifests are derived from the TCGA Cohort/project and are not independent pathology annotations. The full payload audit and Bag-size profiling included all five Cohorts, including Test rows as data-integrity metadata; Test has not been opened for model development, training, model selection, threshold choice, or metric tuning.

Split policy for the new datasets:

- If an official or previously frozen split exists, audit its class counts and patient leakage but do not replace it.
- If a split must be constructed, first report patient-level class counts and WSI-per-patient counts.
- Construct a patient-level stratified split at approximately 70/20/10 for Train/Validation/Test, with a fixed seed and the realized counts recorded in the manifest.
- Never split slides from the same patient across partitions, and never use Test to choose model or selection settings.

Phase 2A uses the separate HDF5 adapter under `src/datasets/revisitable_sparse_attention/`, with tests under `tests/revisitable_sparse_attention/`. Future model runs must use the frozen manifests and keep generated outputs under `experiments/revisitable_sparse_attention/` subdirectories.
