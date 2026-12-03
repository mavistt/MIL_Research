# ReSA-MIL v0 Critical Gradient Audit

## Original issue

The first v0 implementation used scorer values only to obtain discrete
`topk(...).indices`. Those indices were then used for gather, so the scorer
parameters had no differentiable path to the classification loss. A successful
backward through the rest of the model was not sufficient evidence that the
scorer was trainable.

## v0 repair

The revised implementation keeps deterministic hard Top-K selection in the
forward pass. It computes a per-head softmax over all patch scores and gathers
the selected probabilities. A straight-through gate is formed as

```text
hard_gate + soft_gate - stop_gradient(soft_gate)
```

The forward value is exactly one for every selected Q/K/V token, so the hard
Q/K/V compression, attention, scatter restoration, residual path, and later
re-selection remain unchanged. In the backward pass, the selected gate follows
the softmax score function; because softmax is coupled across all patches, the
surrogate gradient reaches every patch score. This is explicitly a
straight-through surrogate, not a claim that the discrete arg-top-k operation
itself is differentiable.

Trade-off: the inference selection remains deterministic and auditable, while
the gradient is biased by the soft surrogate. Gumbel-TopK or continuous sorting
relaxations could provide different estimators, but would add stochasticity or
complexity that is not justified for the first WSI architecture gate.

## Strict checks

The v0 tests now require scorer gradients to be non-None, finite, and nonzero;
they check per-head gradient norms, optimizer parameter changes, independent
head selection, layerwise re-selection, budget-1 Dense equivalence, and
multiple bag lengths.

The standalone audit artifact is
`reports/revisitable_sparse_attention/phase2b_artifacts/resa_mil_v0_gradient_audit.json`.

