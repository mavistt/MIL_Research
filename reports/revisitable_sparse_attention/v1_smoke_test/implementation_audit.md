# ReSA v0.1 Implementation Audit

Date: 2026-12-07  
Branch: `research/resa-v1-smoke-validation`  
Base commit: `dd36576d4b9734da27ba58a2b5d2d77d099afca7`  
Worktree: `/data2/lyt/WSI-MIL-ReSA-MIL/v1-smoke-validation`

## Scope

This audit covers the existing ReSA v0.1 implementation and the additional
Smoke-test gates on this isolated branch. It does not modify ReSA v0,
`research/revisitable-sparse-attention`, `research/resa-v0-ablation`, or the
development branch.

## Implementation findings

The V1 scorer in `src/models/revisitable_sparse_attention/v1/attention.py`
implements the intended non-constant Patch--CLS interaction:

\[
s_{l,h,i}=w_{l,h}^{T}z_{l,i} + \gamma_{l,h}
 (u_{l,h}^{T}z_{l,i})(v_{l,h}^{T}g_l).
\]

`patch_interaction` varies with each patch, `global_interaction` varies with
the current CLS state, and `interaction_scale` is a per-head learnable scale.
Therefore the CLS term is not a patch-independent bias and can change Top-K.

The V1 block and model wrappers preserve the V0 sparse-attention core:

- persistent CLS and complete patch sequence;
- two Transformer layers and independent per-head Top-K selection;
- synchronous Q/K/V Gather using the same sorted indices;
- sparse self-attention followed by Scatter restoration;
- zero attention contribution for tokens omitted by all heads, with residual
  and MLP paths retaining those tokens;
- fresh scoring at every layer, so Layer 2 receives the Layer 1-updated
  sequence and current CLS state;
- no MoE, GNN, extra Transformer layer, or permanent token deletion.

`interaction_init=0.1` is fixed in the configuration; no tuning or search was
performed.

## Correctness gates

The branch adds tests for:

1. V0/V1 direct attention equivalence at `gamma=0`, including indices and
   attention output;
2. Patch--CLS interaction changing Top-K;
3. independent per-head Top-K behavior;
4. finite, nonzero gradients and optimizer updates for all new scorer
   parameters;
5. CLS preservation, legal indices, sorted per-head selection, full output
   length, and strict zero output for tokens omitted by every head;
6. strict checkpoint save/load with identical logits.

## Data and execution boundary

The NSCLC manifest and UNI2-h HDF5 data are reused. The resolved data root is
the parent project's real data directory (`/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features`), not a copied payload. The CPU Smoke script creates
only Train and Val dataset objects; Test records and Test HDF5 are never
constructed or read.

No formal training was started on this branch. The prior V1 formal Seed 0/1
outputs remain in the separate development worktree and are not overwritten.
