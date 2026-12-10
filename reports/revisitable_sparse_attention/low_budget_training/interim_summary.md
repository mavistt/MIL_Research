# BRACS ReSA low-budget training — interim summary

Status: RUNNING — Seed 42 Learned completed; Seed 42 Random running

This report belongs to branch `research/resa-low-budget-training`, based on
`research/bracs-resa-mechanism-audit`. The experiment is restricted to BRACS
CONCH v1.5 Train/Validation data and does not read Test HDF5 files.

## Queue

P0 is paired from scratch training at Budget 5%: Learned Dynamic and Uniform
Random for Seeds 42 and 123. Static Selection for Seeds 42 and 123 is P1 and
will be started only if resources remain available. No other runs are planned.

## Data and protocol

- 547 HDF5 files are available in the shared read-only source.
- Formal manifest SHA256: `0291b5d59f92d2f41dab69580f7832445f36cad3d2525554173555ba0411ce61`.
- Train/Validation/Test rows are 397/63/87; only Train and Validation are used.
- WSI-level validation metrics are primary. Because 56 patients contain mixed
  lesion labels across WSIs, single-label patient metrics are auxiliary and
  exclude mixed-label patients.
- All runs use the existing ablation model and policy implementation; no
  scorer, layer, loss, or data changes are introduced.

## Current evidence

Preflight PASS: CPU loaded the complete Train WSI `BRACS_280` (15,287 patches)
without truncation. Learned Ablation and the original V0 produced identical
logits and Top-K indices under shared weights. Three-class cross-entropy,
Layer-1/Layer-2 scorer gradients, parameter update, and strict checkpoint
reload all passed. Validation and Test HDF5 files were not opened.

The machine was checked without terminating or interfering with other users'
processes. The shared HDF5 data are not copied.

Seed 42 Learned Dynamic completed on shared physical GPU 4 after 15 epochs of
early stopping. Best epoch was 7 with Validation Macro AUROC `0.9387107`.
Layer 1 and Layer 2 scorer gradients were finite and non-zero throughout the
reported epochs, and Best/Latest Checkpoints plus per-epoch predictions were
written. The matched Seed 42 Uniform Random run is now running on shared
physical GPU 4.

Per-epoch CSV, predictions, checkpoints, and status JSON are written during a
run, so an interim report remains inspectable before training finishes.

## Interpretation guardrails

The 25% historical results are a reference only. They will not be mixed with
the from-scratch 5% Random training as though they were the same control.
