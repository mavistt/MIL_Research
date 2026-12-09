# BRACS ReSA low-budget meeting summary

## Hypothesis

At a strict 5% Attention Budget, a learned dynamic scorer may preserve useful
patch selection better than a fixed per-WSI uniform random subset. Recomputing
the scorer after the first sparse-attention block may add value beyond static
selection, but this is a secondary P1 comparison.

## Design

From-scratch BRACS CONCH v1.5 ReSA ablation, 3 classes, 768→256 projection,
8 heads, 2 layers, 5% budget, Adam 1e-4/1e-5, 30 epochs with patience 8.
P0 runs are Learned Dynamic versus deterministic Uniform Random for matched
Seeds 42 and 123. Random subsets are fixed by Seed, Slide ID, Layer, and Head;
they are not resampled each epoch. Test is not read.

## Evidence status

No scientific conclusion is available before the paired runs complete. The
formal reports will mark each requested claim as SUPPORTED,
PARTIALLY_SUPPORTED, NOT_SUPPORTED, or INSUFFICIENT_EVIDENCE and will report
negative results explicitly.

## Resource status

Shared HDF5 data are referenced read-only. GPU availability is checked before
each launch; other processes are not stopped. If the queue is incomplete, the
report will compare only matched Seed/Policy/epoch evidence and mark the run
status explicitly.
