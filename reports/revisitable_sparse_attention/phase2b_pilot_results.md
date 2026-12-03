# Phase 2B Pilot Results

## Revised status

The project has switched from a broad six-model baseline matrix to a focused
architecture pilot: ABMIL, CLAM-SB, Dense Transformer, and ReSA-MIL v0 on
TCGA-NSCLC Seed 0.

At the start of this revised scope, the earlier matrix was stopped before the
first ABMIL epoch completed. Therefore this report currently contains no final
classification result from that abandoned matrix.

The earlier matrix log and empty partial output locations are retained under
`reports/revisitable_sparse_attention/phase2b_artifacts/`; they were not
deleted or overwritten. The first revised pilot has not yet been launched
because all visible GPUs were occupied by unrelated jobs during the resource
availability check.

## Reporting rule

Results will be added only after the corresponding run has completed and its
configuration, input split, output directory, log, and checkpoint have been
verified. Synthetic correctness results and real-bag resource measurements
remain separate from trained-model metrics.

## Planned comparison

The Dense Transformer and ReSA-MIL runs will use identical bags and matched
backbone settings. The comparison will report validation classification,
layer/head selection diagnostics, selection/attention/scatter/forward timing,
and peak GPU memory when measurable. Test is excluded.

## Seed 0 bounded subset pilot

Because a complete 1,053-WSI epoch did not produce an epoch boundary after
approximately five minutes, that unbounded run was stopped before an epoch
completed. A separate deterministic pilot then used the same manifest and the
same bag-size-spaced subset for all four models: 24 Train WSI and 12 Val WSI.
This is a trainability/resource pilot, not a full validation experiment.

| Model | Epochs | Train loss | Val loss | Val AUROC | Total time (s) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| ABMIL | 1 | 0.6945 | 0.6736 | NaN* | 100.35 | 367.43 |
| CLAM-SB | 1 | 0.6910 | 0.6347 | NaN* | 89.82 | 1236.13 |
| Dense Transformer | 1 | 0.8495 | 0.2786 | NaN* | 134.16 | 2105.53 |
| ReSA-MIL v0, 25% | 1 | 1.4754 | 0.4379 | NaN* | 78.97 | 2196.82 |

`*` The 12-WSI Val subset did not contain both classes, so AUROC is undefined;
the NaN values are not performance evidence. All four runs completed forward,
backward, checkpoint, and metadata writing. The manifest SHA-256 was identical
(`4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`) and
`test_hdf5_access` was recorded as forbidden and not performed for every run.

The earlier failed ABMIL attempt caused only a metric-gating failure and is
retained in `revised_abmil_nsclc_seed_0_subset.log`; it was rerun with an
explicit first-checkpoint fallback for undefined AUROC. No baseline model
implementation was changed.

These results establish that the four isolated paths can execute on the same
small Train/Val subset. They do not establish a classification ranking,
generalization result, or ReSA speedup.

## Balanced pilot after gradient and metric gates

The original size-spaced subset was not retained for interpretation because
its Val labels were incomplete. A new deterministic manifest was constructed
from the existing patient-level split and used identically for all four models:
32 Train WSI (16 per class) and 16 Val WSI (8 per class), 48 unique patients,
no Train/Val patient overlap, and no Test rows. The selected HDF5 gate passed
48/48.

| Model | Train loss | Val loss | AUROC | Positive-class AP* | Macro-F1 | Balanced Acc. | Train time (s) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ABMIL | 0.6712 | 0.6628 | 0.7344 | 0.8147 | 0.6190 | 0.6250 | 153.58 | 367.43 |
| CLAM-SB | 0.6808 | 0.6404 | 0.8438 | 0.7481 | 0.8118 | 0.8125 | 143.42 | 1237.45 |
| Dense Transformer | 0.9625 | 0.6041 | 0.7500 | 0.6964 | 0.7460 | 0.7500 | 157.09 | 2103.65 |
| ReSA-MIL v0 (25%) | 0.9130 | 0.6806 | 0.8594 | 0.7603 | 0.6537 | 0.6875 | 117.82 | 2271.80 |

`*` These historical pilot values use the positive-class AP calculation from
the pre-review metric implementation. The corrected implementation now emits
both `auprc_positive_class_ap` and `auprc_macro_ovr`; historical files are
preserved and not overwritten.

The ReSA scorer audit during this run recorded non-None finite gradients for
both layers and all 8 heads. Every one of the 32 Train batches changed both
layer scorer weights; maximum per-layer weight gradient norms were `0.00571`
and `0.00471`.

These are one-epoch, 16-WSI validation pilot numbers. They are useful for
checking training and diagnostics, not for claiming final performance,
generalization, or innovation. Complete 1,053-WSI training remains deferred.

## Phase 2B.2 status

The prior bounded pilot remains unchanged and is not mixed with the new
preflight outputs. Full-data one-epoch rehearsals were subsequently completed
in new directories for Dense and ReSA-25% using 734 Train and 207 Val WSI.
The rehearsal metrics and runtimes are recorded in
`phase2b_full_data_preflight.md`; they are explicitly not formal performance
results. No multi-epoch or multi-seed training was started.

