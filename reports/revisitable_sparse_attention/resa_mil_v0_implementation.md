# ReSA-MIL v0 Implementation

## Scope

This document describes the first minimal ReSA-MIL implementation. It is an
architecture and mechanism validation artifact, not a claim of final model
quality or efficiency.

## Code layout

- `src/models/revisitable_sparse_attention/v0/attention.py`: matched dense
  attention and per-head revisitable sparse attention.
- `src/models/revisitable_sparse_attention/v0/models.py`: shared Transformer
  MIL backbone, `DenseTransformerMIL`, and `ReSAMilV0`.
- `tests/revisitable_sparse_attention/test_resa_v0.py`: synthetic unit tests.

## Forward mechanism

For each encoder layer, ReSA-MIL first projects the full restored sequence to
Q/K/V. A learnable linear scorer produces one score per patch and per head.
The top-k patch indices are selected independently for each head, while the
CLS index is forcibly added. The same indices gather Q, K, and V. Attention is
then evaluated only on this compressed sequence. The result is scattered into
the original sequence positions; positions not selected at this layer receive
zero attention contribution and retain their previous state through the block
residual. The full restored sequence is passed to the next layer, which scores
all patches again.

This is deliberately synchronous Q/K/V compression and scatter restoration. It
is not the different approximation in which every query attends to a reduced
key/value set.

## Scorer gradient repair

Hard Top-K indices are discrete, so the original implementation had no
differentiable path from classification loss to the scorer parameters. v0 now
uses deterministic hard Top-K in the forward pass plus a straight-through gate:
the forward gate is exactly one on selected Q/K/V tokens, while the backward
surrogate follows a temperature-controlled softmax over all patch scores. This
keeps the hard selection, synchronous compression, scatter, residual, and later
re-selection semantics intact while making the score function trainable through
an explicit biased surrogate estimator.

The strict audit requires non-None, finite, nonzero per-head gradients and
actual scorer parameter changes after optimizer steps. It does not claim that
the discrete arg-top-k operation itself is differentiable.

The post-review implementation also sorts the Top-K patch indices before both
Q/K/V gathering and soft-gate gathering, removes scorer bias, and removes the
attention output-projection bias so omitted-by-all-heads tokens remain strict
zero attention contributions.

## Matched dense control

`DenseTransformerMIL` uses the same projection, hidden size, head count, layer
count, MLP, normalization, CLS token, and classifier. Its attention path uses
all tokens. ReSA-MIL adds only the sparse scorer and selection/gather/scatter
path, so the mechanism comparison has a defined control.

## Known v0 boundaries

- The current adapter expects batch size one or an unpadded common sequence.
- Variable-length WSI bags are therefore evaluated one bag at a time.
- There is no causal window, attention cache, memory module, router, or
  diversity objective.
- Runtime and memory must be measured empirically; no speedup is inferred from
  the sparse asymptotic form.
- A budget of 1.0 is a numerical mechanism control, not the intended sparse
  operating point.

## Phase 2B.2 implementation readiness

The isolated preflight adds a full-data formal dispatcher, independent full
NSCLC configurations, resumable optimizer-bearing checkpoints, and a
Split-filtered manifest reader. Dense and ReSA configurations remain matched
at hidden dimension 256, 8 heads, 2 layers, MLP ratio 4, dropout 0, Adam,
learning rate `1e-4`, and weight decay `1e-5`; ReSA-25% is the main setting.
The full-data rehearsal used no max-WSI limits and passed on 734 Train / 207
Val WSI. Formal multi-epoch training remains outside this preflight.

