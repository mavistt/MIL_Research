# ReSA-MIL V2 formal-training preparation status

## Ready checks

- Branch: `research/resa-v2-history-development`.
- Shared feature root: `/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features`.
- HDF5 data is referenced in place; no feature files were copied.
- V2 manifest SHA256 matches the V0/V1 manifest:
  `4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`.
- V2 unit/V0 regression tests: 21 passed.
- Real Train/Val smoke: passed, with strict checkpoint reload.
- Maximum Train Bag gate: passed on CPU with the complete 47,520-patch bag.
- CPU trainer development smoke: one epoch, one Train WSI, one Val WSI passed.

## Formal-run gate

Formal three-seed GPU training was **not started** in this preparation run.
The `nvidia-smi` snapshot showed active processes on all GPUs, including
long-running feature extraction and other training workloads. No process was
terminated and no GPU was claimed while those workloads were active.

The formal command remains configured for serial seeds `0, 1, 2`, 30 epochs,
Adam (`lr=1e-4`, `weight_decay=1e-5`), batch size 1 WSI, and patience 8. It
must be started only after a GPU is explicitly available and the maximum-Bag
gate is rechecked on that GPU.

## Outputs intentionally absent

No formal seed checkpoint, validation result, or three-seed aggregate is
reported yet. Test rows were never loaded, and BCNB was not downloaded.
