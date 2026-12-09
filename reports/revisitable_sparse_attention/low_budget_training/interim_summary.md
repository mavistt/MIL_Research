# BRACS ReSA low-budget training — interim summary

Status: PREPARING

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

Preflight and formal runs are pending GPU availability. The machine was checked
without terminating or interfering with other users' processes; all visible
GPUs were occupied at the last check. The shared HDF5 data are not copied.

Per-epoch CSV, predictions, checkpoints, and status JSON are written during a
run, so an interim report remains inspectable before training finishes.

## Interpretation guardrails

The 25% historical results are a reference only. They will not be mixed with
the from-scratch 5% Random training as though they were the same control.
