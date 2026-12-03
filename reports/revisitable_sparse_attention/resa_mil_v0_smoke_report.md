# ReSA-MIL v0 Smoke Report

## Purpose

This report records the synthetic mechanism gate and the status of the first
real-bag resource check. It is intentionally separate from the formal pilot
results.

## Synthetic gate

The dedicated test file is
`tests/revisitable_sparse_attention/test_resa_v0.py`. It covers forward and
backward finiteness, checkpoint reload, CLS retention, selected-token count,
zero attention contribution before residual for unselected tokens,
head/layer-specific selections, output-length restoration, and the budget-1
Dense/ReSA attention control.

The tests must be run from the HPC project environment and the exact command
and result are appended after each verified run.

Verified on HPC:

```text
PYTHONPATH=. /data2/lyt/WSI-MIL-Resarch/.venv/bin/pytest \
  tests/revisitable_sparse_attention/test_resa_v0.py -q
6 passed in 2.58s

The isolated regression bundle also passed:

```text
26 passed in 11.83s
```

This bundle covered the v0 tests plus the existing Phase 2A HDF5 adapter and
Phase 2B model compatibility tests. It was run with the project-local
`.venv/bin/python`, which resolves to the verified `torch 2.3.0+cu121` runtime.
```

## Real-bag gate

The first real-bag check must use only NSCLC Train/Val bags, including a short,
median, and longest bag. It must record selection, attention, scatter, total
forward time, and peak GPU memory when the device API is available. An
unavailable memory statistic is recorded as unavailable with its actual error;
it is never replaced by a fabricated value.

## Current boundary

The prior six-model matrix was paused before the first epoch. No formal ReSA
training result is reported here until the new matched Dense/ReSA resource and
synthetic gates are complete.

At this checkpoint all eight visible GPUs were occupied by unrelated jobs
(approximately 13--16 GiB used per 24 GiB GPU and 81--100% utilization). The
real-bag GPU resource test was therefore not started, preserving the required
serial GPU policy.

The follow-up check used GPU 0 once it had sufficient free memory, without
requiring the other GPUs to be idle. It selected three NSCLC bags from Train or
Val only:

| Split | Patch count | Purpose |
|---|---:|---|
| Train | 88 | shortest Train bag |
| Train | 12,121 | median pooled Train/Val bag |
| Val | 31,230 | longest Val bag |

Dense, ReSA 10%, and ReSA 25% all completed for all 3 bags (9/9 entries
`status=ok`). Gradients were finite and logits had the expected `[1, 2]`
shape. Peak allocated GPU memory ranged from 33 MiB on the shortest bag to
1.63 GiB on the longest Val bag. The full JSON, including per-layer selection,
attention, scatter, and total forward/backward timing, is retained at
`reports/revisitable_sparse_attention/phase2b_artifacts/resa_mil_v0_real_smoke_gpu0_train_val.json`.

This is a resource/forward smoke result only; it is not a trained-model
classification result.

## Critical gradient gate

After the original hard-Top-K gradient issue was identified, the scorer path
was repaired with a deterministic straight-through softmax surrogate. The
updated v0 suite passed `11 passed`; the combined v0, baseline compatibility,
HDF5, and binary-metric regression suite passed `31 passed`. The standalone
gradient audit reports finite nonzero weight gradients for every layer and
every head, and actual parameter changes after an optimizer step.

## Balanced pilot data gate

The new pilot manifest contains 32 Train and 16 Val WSI, with 16/16 and 8/8
class counts respectively. It contains 48 unique patients, no Train/Val
patient overlap, no Test rows, and the source manifest SHA-256 is
`4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`.
All 48 selected HDF5 files loaded successfully with 1536-dimensional finite
features and `[N,2]` finite coordinates.

## Phase 2B.1 review gate

After the P0/P1 review fixes, the full regression suite passed `35 passed`.
It includes explicit sorted Gate/token alignment, real module-forward strict
zero scatter output, budget-1 Dense/ReSA equivalence, scorer gradient/update,
shared initialization, multiple Bag lengths, HDF5 adapter, and binary metric
tests. A CUDA Event profiling smoke on GPU 7 completed successfully with
separate QKV, Selection, Attention, Scatter/Output Projection, Forward,
Backward, and Forward+Backward fields. No formal training was started during
this review.

## Phase 2B.2 full-data preflight

The maximum Train bag gate passed at 47,520 patches for Dense, ReSA-10%, and
ReSA-25%, including Forward, Backward, Optimizer Step, finite gradients, and
ReSA scorer updates. The synchronized 10-warmup/30-measurement benchmark and
the full-data one-epoch rehearsal are documented separately in
`phase2b_full_data_preflight.md` and the `phase2b2_artifacts/` directory.
Dense and ReSA-25% each processed the complete 734/207 Train/Val split with
no Test access. These are preflight/resource results, not final model
performance.

