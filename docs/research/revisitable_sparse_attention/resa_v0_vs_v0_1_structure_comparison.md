# ReSA v0 vs ReSA v0.1 Structure Comparison

## Design boundary

ReSA v0.1 is a scorer refinement, not a new sparse-attention architecture. All v0 attention semantics remain fixed.

| Component | ReSA v0 | ReSA v0.1 proposal | Changed? |
|---|---|---|---|
| Input | Frozen UNI2-h patch features, 1536-d | Same | No |
| CLS token | Persistent and retained | Same | No |
| Token sequence | Full sequence preserved | Same | No |
| Selection granularity | Per layer, per head | Same | No |
| Selection budget | Registered fixed budget | Same | No |
| Scorer input | Current patch representation | Current patch + current CLS state | Yes |
| Scorer interaction | Local linear score | Local term plus Patch–CLS multiplicative interaction | Yes |
| Q/K/V | Synchronous gather on selected indices | Same | No |
| Attention | Sparse attention on selected Q/K/V | Same | No |
| Restoration | Scatter to original positions | Same | No |
| Unselected patches | Residual/MLP path retained | Same | No |
| Later-layer re-selection | Allowed | Allowed | No |
| Inference | Deterministic hard Top-K | Same | No |
| Test access | Sealed | Sealed | No |

## Mathematical contrast

For normalized patch state (z_i) and CLS state (g):

\[
s_i^{v0}=w^\top z_i.
\]

\[
s_i^{v0.1}=w^\top z_i+\gamma (u^\top z_i)(v^\top g).
\]

The added term is patch-dependent. A term of the form (b(g)) alone would shift every patch equally and could not change Top-K; such a design is explicitly rejected.

## Information and gradient difference

In v0, the scorer receives only (z_i). In v0.1, the Layer 2 scorer receives the current CLS state produced by the preceding layer, so the selection decision can depend on an updated global WSI summary. The gradient audit must separately report (\nabla_u\), (\nabla_v\), and (\nabla_\gamma\), in addition to the existing scorer gradients.

## What is not allowed to change in v0.1

- no permanent token deletion;
- no replacement of synchronized Q/K/V compression with query-to-selected-key attention;
- no new memory, router, MoE, prototype, or diversity-loss module;
- no new position/coordinate pathway unless separately registered;
- no selection supervision from lesion annotations;
- no hyperparameter search disguised as architecture comparison.

