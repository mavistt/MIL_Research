# ReSA Attention Hybrid Selection — Architecture Design

## Research scope

This is an isolated v0-compatible architecture experiment. It does not modify historical V0, V1, or V2 code, configurations, checkpoints, or results. The goal is to test whether attention-derived scoring and controlled random exploration can improve the selection mechanism without increasing the fixed 25% token budget.

## A2: CLS Query Scoring

For layer `l`, head `h`, with current CLS representation `c_l` and patch representations `z_{l,i}`:

\[
q^{cls}_{l,h}=W^Q_{l,h}c_l,\qquad k_{l,h,i}=W^K_{l,h}z_{l,i}
\]
\[
s_{l,h,i}=\frac{\langle q^{cls}_{l,h}, k_{l,h,i}\rangle}{\sqrt{d_h}}.
\]

The score is the pre-softmax CLS-to-patch attention logit. It is recomputed at every layer, so layer 2 receives the layer-1-updated CLS and patch states. Only the score vector `[B,H,N_patch]` is created; no full patch-to-patch score matrix is built.

## Execution flow

1. Project K for all CLS and patch tokens; this is required for scoring.
2. Project the CLS Q and compute CLS-to-patch scores.
3. Select exact per-head budget, retaining CLS.
4. Gather selected full-dimensional states per head.
5. Project Q/V only for the selected states; gather selected K from the already-computed K tensor.
6. Run SDPA on `[B,H,T,d_h]` selected Q/K/V, whose logical interaction shape is `[B,H,T,T]`.
7. Scatter selected outputs into the full sequence and apply bias-free output projection.
8. Return the full attention contribution; the caller preserves omitted tokens through residual and MLP paths.

The new module deliberately uses split Q/K/V projections. This makes the intended compute order inspectable. It does not claim a speedup until hardware measurements are available.

## A1/A3 hybrid selection

For total patch budget `T`, the hybrid selector chooses `ceil(0.5T)` learned patches from the score Top-K and chooses `T-ceil(0.5T)` patches uniformly without replacement from the complement of the learned set. The union is sorted before the synchronized Q/K/V gather. Thus there are no duplicates and the total number of selected patches remains exactly `T`.

Training mode uses fresh random sampling. Evaluation mode uses a deterministic generator seeded by `selection_seed + layer_index * 1,000,003`; this supports reproducible inference and controlled random-seed analyses.

## A4 random control

A4 samples all `T` patches uniformly without replacement, independently per head. It does not use a learned scorer or an artificial score gradient. The CLS token is still retained.

## Multi-query alternative (design only)

An optional future design can use four learned probe queries `p_{l,h,r}` and compute `p_{l,h,r}^T k_{l,h,i}` for each patch. Mean aggregation estimates broad agreement across probes; max aggregation emphasizes at least one strong relation but is more sensitive to outliers. This costs approximately 4x the CLS-query scoring dot products while remaining linear in `N`, and it is intentionally not part of this smoke implementation.

## Complexity and expected memory

Let `N` include CLS, `T≈0.25N`, hidden dimension `D`, and head dimension `d`:

- V0 projection: all-token fused QKV, approximately `O(ND)` projection work and full Q/K/V activations.
- New scoring: all-token K plus one CLS Q, approximately `O(ND)` projection work and `O(HN)` score storage.
- New selected projection: Q/V for `T` tokens, approximately `O(TD)` per projection.
- Both sparse attention paths: logical `O(HT^2d)` interactions and full-length scatter storage.

The expected Q/V activation reduction is substantial at low budget, but K and Scatter remain full-length. Backend SDPA may use different internal workspaces; actual allocated/reserved memory and latency are therefore required before claiming efficiency.

## Fair comparison variants

| Variant | Scorer | Selection |
|---|---|---|
| V0 Reference | historical linear | 100% learned Top-K |
| A1 | new linear | 50% learned + 50% complement random |
| A2 | CLS attention logit | 100% learned Top-K |
| A3 | CLS attention logit | 50% learned + 50% complement random |
| A4 | none | 100% uniform random |

All variants keep the same layer/head count, hidden size, 25% total budget, CLS retention, residual path, and sparse attention contract.
