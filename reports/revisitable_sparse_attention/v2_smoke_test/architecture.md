# ReSA-MIL V2 architecture

## Scope

This implementation is isolated in the worktree `/data2/lyt/WSI-MIL-ReSA-MIL-v2-history` on branch `research/resa-v2-history-development`, created from commit `babaaf77c9d90af5096e66039d3129eeff1b2f11`. V0 and V1 worktrees are not modified.

## Selection history

For layer `l > 0`, head `h`, and patch `i`:

```text
s(l,h,i) = w(l,h)^T z(l,i)
           + alpha(l,h) * zscore(s(l-1,h,:))[i]
           + beta(l,h) * mask(l-1,h,i)
```

The previous layer is standardized independently for each WSI and head over
the patch axis. Zero-variance histories become zero. `SelectionHistory` is
patch-only (`[B,H,P]`), so CLS is never mixed into either history tensor.

`alpha` and `beta` are per-head parameters, initialized to zero. Thus the
history-conditioned scorer starts with the V0 selection function. For models
with more than two layers, each layer consumes only its immediately preceding
layer's history.

## Preserved contracts

- CLS token and complete patch sequence remain in every block.
- Per-head hard Top-K, fixed budget, and straight-through gate are retained.
- Q/K/V are gathered synchronously from the same selected indices.
- Sparse attention is scattered back to the original sequence length before
  residual and MLP processing.
- Unselected patches remain in the residual sequence and can be selected by a
  later layer.
- No CLS-conditioned scorer, Patch-CLS interaction, extra Transformer layer,
  MoE, or GNN was added.
