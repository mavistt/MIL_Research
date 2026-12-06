# ReSA-MIL v0 Multi-seed & Cross-dataset Validation

This directory is the isolated formal-validation branch for the v0 architecture.
It does not modify the v1 development worktree and does not include checkpoints or HDF5 features.

## Matrix

- Models: ABMIL, CLAM-SB, matched Dense Transformer, ReSA-MIL v0 Learned Dynamic at 25% budget.
- NSCLC: reuse the verified historical Seed 0 artifacts; train Seeds 1 and 2.
- RCC: train Seeds 0, 1 and 2; `n_classes=3`, KICH/KIRC/KIRP mapping.
- Selection metric: validation WSI macro-OVR AUROC.
- Patient aggregation: mean WSI probability per patient.
- Test HDF5 access: forbidden and not performed.

The exact task list is `task_queue.tsv`. The queue runner stops on a non-zero run and does not silently retry crashed jobs. A `checkpoint_latest.pt` requires an explicit resume command.

## Gates completed

- NSCLC manifest: 1053 WSI, 734/207/112 WSI splits, 670/192/94 patients, no patient leakage.
- RCC manifest: 894 WSI, 624/176/94 WSI splits, no patient leakage; 77/519/298 KICH/KIRC/KIRP.
- Train/Val HDF5 audit: 941 NSCLC and 800 RCC files passed shape, size, finite-value and coordinate checks.
- Test metadata only: 112 NSCLC and 94 RCC files exist with matching recorded byte sizes; HDF5 contents were not opened.
- RCC largest Train Bag: 36,937 patches; all four formal models passed real three-class forward, backward and optimizer-step checks.

## Historical NSCLC Seed 0

The existing verified Seed 0 artifacts are reused without retraining or modification. They remain in the original tracked reports and are marked as historical provenance in the final aggregation.
