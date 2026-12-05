# ReSA-MIL v0 M3 Static — Seed 0

Completed on the full NSCLC Train/Val split with no Test access.

- Train: 734 WSI
- Val: 207 WSI / 192 patients
- Actual epochs: 11
- Best epoch: 3
- WSI AUROC: 0.9808558559
- WSI macro OVR AP: 0.9814852437
- WSI positive-class AP: 0.9822037268
- WSI Macro-F1: 0.9315217391
- Patient AUROC: 0.9797092014
- Patient macro OVR AP: 0.9800812764
- Patient positive-class AP: 0.9829909204
- Patient Macro-F1: 0.9269565217
- Runtime: 29413.63 seconds
- Peak GPU memory: 2267.75 MiB
- Test HDF5 access: forbidden/not performed

M3 Static reused the first-layer selection indices in later layers while
retaining the complete token sequence, residual path, and MLP. This is a
Seed 0 result only and is not a multi-seed conclusion.
