# ReSA Attention-Hybrid Selection Implementation Report

## Scope and isolation

- Git branch: `research/resa-attention-hybrid-selection`
- Base: current `main`
- Historical V0/V1/V2 source and branches: unchanged
- Formal training: not started
- Smoke inputs: synthetic tensors only; no dataset or PathBench files accessed
- Smoke code: `tests/smoke/resa_attention_hybrid_selection/` and `scripts/smoke/resa_attention_hybrid_selection/`
- Results: `reports/resa_attention_hybrid_selection/`

## Implemented variants

The existing variant config keeps the requested matched comparison:

| Variant | Scorer | Selection |
|---|---|---|
| V0 Reference | historical Linear | 100% Top-K |
| A1 | Linear | 50% Top-K + 50% Random |
| A2 | CLS Attention | 100% Top-K |
| A3 | CLS Attention | 50% Top-K + 50% Random |
| A4 | Random | 100% Random |

The implementation under test is the isolated hybrid module. V0 Reference remains imported from the historical V0 module rather than copied or edited.

## Gradient and selection checks

The dedicated suite plus the existing hybrid suite passed:

```text
28 passed in 3.13s
```

Covered checks include forward shapes, CLS retention, exact budget, per-head uniqueness, complement-only random sampling, deterministic eval selection, training-time random resampling, CLS-derived score sensitivity, Q/K finite non-zero gradients, parameter updates, and budget-one dense/sparse forward parity.

## CPU Smoke results

The smoke runner recorded 16 benchmark rows for requested lengths 1k, 4k, 8k and 16k. Sparse forward was run through 16k. Dense forward was run through 4k; dense 8k/16k were explicitly recorded as skipped by the CPU resource guard. Training forward/backward was run at 1k and explicitly skipped for longer CPU cases.

Representative trace shapes (the direct attention smoke input includes CLS in the reported sequence length):

| Input length | Dense attention | Sparse attention | Selected patch tokens |
|---:|---|---|---:|
| 1,000 | `(1,8,1000,1000)` | `(1,8,251,251)` | 250 |
| 4,000 | `(1,8,4000,4000)` | `(1,8,1001,1001)` | 1,000 |
| 8,000 | skipped | `(1,8,2001,2001)` | 2,000 |
| 16,000 | skipped | `(1,8,4001,4001)` | 4,000 |

For A3, every recorded head had exactly a 50/50 split and `unique_count == total_count`. Every sparse trace reported `full_attention_matrix_materialized=False`.

CUDA profiling is pending because all eight RTX 3090 devices were occupied by other jobs at smoke-test time. The benchmark CSV therefore has `None` for CUDA allocated/reserved memory, rather than claiming a GPU result.

## Answers for the next decision

1. **How the new scorer uses attention:** current-layer CLS Q and all patch K produce per-head scaled dot-product logits; Layer 2 repeats this using Layer 1's updated CLS.
2. **Why no independent Linear scorer is needed for A2/A3:** the score is derived from the same Q/K projections used by the attention layer, so it has no extra scorer network or disconnected importance signal.
3. **How hybrid avoids duplicates:** learned Top-K is converted into a complement mask; random indices are sampled without replacement only from that complement; CLS is inserted separately.
4. **Does it really reduce memory:** the implementation removes full Q/V projection before selection and avoids an N×N attention matrix. It still computes all K for CLS scoring and still allocates a full-length scatter buffer, so GPU peak-memory improvement must be measured on an idle GPU before making a quantitative claim.
5. **Ready for the next small experiment:** A2 CLS Attention + Top-K, A3 CLS Attention + Hybrid, and matched V0 Reference are ready for a controlled smoke/pilot comparison with the same 2-layer/8-head/25% protocol.
6. **Still requiring validation:** idle-GPU allocated/reserved memory, end-to-end GPU latency, multi-seed stability, real-bag behavior on PathBench/TCGA, and the optional four-probe Multi-Query scorer. Multi-Query Mean vs Max remains a design alternative, not a formal variant in this branch.
