# ReSA-MIL Research Scope

## Core question

Can a frozen WSI foundation-model feature bag benefit from revisitable,
layer-wise and head-wise sparse self-attention, where tokens are never deleted
from the sequence and can be selected again by a later layer?

This branch is independent of CAMELYON16 Conditional Evidence Selection. The
earlier conditional-removability work is background only; its code, features,
checkpoints, splits, and results are not used as ReSA-MIL experiments.

## Phase 2B revised scope

The first architecture pilot retains only:

1. ABMIL;
2. official CLAM-SB;
3. a Dense Transformer with the exact same backbone dimensions as ReSA-MIL;
4. ReSA-MIL v0.

Mean Pooling, Gated ABMIL, DSMIL, and TransMIL formal training are deferred.
The first pilot uses TCGA-NSCLC, frozen patient-level seed-1234 splits, and
Seed 0 only. Test remains frozen and is not read.

## ReSA-MIL v0 definition

- Input: `[B, N, 1536]` frozen UNI2-h patch features.
- A linear projection maps 1536 dimensions to the shared Transformer hidden
  dimension.
- A persistent CLS token is prepended.
- Every layer and every attention head computes an independent learnable linear
  token score.
- Top-K patch tokens are selected separately per head; CLS is always included.
- Q, K, and V are gathered using the same selected indices.
- Attention is computed only on the compressed per-head sequence.
- The compressed result is scattered back to the original sequence length.
- The block residual preserves unselected token representations.
- The next layer scores the complete restored sequence again, so a token that
  was unselected at one layer can be selected later.
- The final CLS representation is used for classification.

The implementation does not use MoE, Memory, Router, Prototype, diversity
loss, or a second selector.

## Matched Dense control

Dense Transformer and ReSA-MIL v0 share projection, hidden dimension, number of
heads, number of layers, MLP ratio, dropout, CLS token, normalization, and
classification head. Dense attention is the only intended architectural
difference. The pilot records actual memory and timing rather than inferring
speedup from asymptotic complexity.

## Evaluation boundary

The first gate asks whether the mechanism is correct and trainable:

- selection differs across heads and layers;
- CLS is never removed;
- Gather/Scatter preserves sequence length;
- unselected tokens retain the residual path;
- checkpoints reload;
- Dense and ReSA use identical input bags for comparison;
- no Test data is read.

Only after this gate will the project consider Seed 1/2, RCC, larger budget
ablations, or more complex scoring mechanisms.
