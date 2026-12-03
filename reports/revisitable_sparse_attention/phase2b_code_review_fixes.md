# ReSA-MIL Phase 2B.1 Code Review Fixes

## Scope

This review is based on commit `4716ffda3319531030703178d7c5f0a132aa9e2b`.
It changes code correctness, profiling, test coverage, and trainer readiness
only. No formal training was started in this review.

## P0 — ST Gate index alignment

Top-K is initially obtained with `sorted=False`, but the selected token indices
are sorted before Q/K/V gathering. The implementation now sorts the patch
indices first and uses that same sorted tensor for both the gathered
softmax-probability gate and the Q/K/V indices. A dedicated test compares the
sorted indices and gate probabilities directly.

## P1 — strict zero scatter semantics

The attention output projection now has `bias=False`. Therefore a token omitted
by every head receives an all-zero scattered tensor and remains a strict zero
attention contribution before the block residual. A module-level forward test
checks the actual output, not only the pre-projection tensor. Budget-1
Dense/ReSA numerical equivalence remains covered.

## P1 — scorer bias removal

For one head, adding a constant scorer bias to every patch score shifts all
scores equally. It cannot change Top-K and cancels from the softmax. The scorer
is now `bias=False`; gradient audits and tests report only meaningful per-head
weight gradients.

## P1 — GPU profiling

`AttentionTrace` now separates QKV projection, selection, attention, and
scatter/output projection. CUDA paths use CUDA Events with synchronization;
CPU paths use `perf_counter`. The synthetic profiler additionally reports
forward-only, backward-only, and total forward+backward time. The post-review
artifact is `phase2b_artifacts/resa_mil_v0_timing_post_review_gpu7.json`.

## P1 — matched initialization and data order

`synchronize_dense_resa_initialization` copies only shared Dense/ReSA backbone
parameters and excludes the independent scorer. Both trainers now pass an
independent fixed DataLoader Generator derived from the seed and split, so
model comparisons do not depend on global RNG consumption.

The ReSA v0 trainer explicitly constructs the matched Dense control under the
same seed and invokes this synchronization before returning the ReSA model.

## P1 — formal trainer readiness

The isolated trainers now support best-checkpoint selection, early stopping,
validation WSI/patient metrics, complete history, GPU name and capacity,
peak memory, code commit, config SHA-256, and manifest SHA-256. The full
NSCLC configuration remains Train 734 / Val 207 / Test 112 by the existing
manifest; Test access remains forbidden. This review does not launch that
formal run.

## P2 — AUPRC naming

Binary metrics now expose both `auprc_macro_ovr` and
`auprc_positive_class_ap`. Historical one-epoch pilot tables used the earlier
positive-class calculation and are not silently rewritten; future runs will
contain both fields explicitly.

