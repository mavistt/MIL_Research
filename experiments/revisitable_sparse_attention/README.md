# ReSA-MIL Independent HPC Workspace

This directory is the isolated workspace for ReSA-MIL dataset readiness and later experiments. It is separate from CAMELYON16 and from the Conditional Evidence Selection work.

The canonical HPC root is `/data2/lyt/WSI-MIL-ReSA-MIL`. Large data and runtime outputs stay outside Git history.

```text
WSI-MIL-ReSA-MIL/
├── data/
│   ├── external/uni2h_features/        # authenticated Feature cache; no full download yet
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

Phase 1 only populates `dataset_feature_audit`. No full HDF5 cohort, WSI, checkpoint, Token, or Test data is stored in this workspace. The next allowed operation is to validate the remaining selected HDF5 samples, then freeze patient-level manifests before any model training.
