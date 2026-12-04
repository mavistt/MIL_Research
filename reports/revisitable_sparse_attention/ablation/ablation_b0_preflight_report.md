# ReSA-MIL v0 Ablation — Stage B0 Preflight Update

## Fairness fixes

- Ablation model construction now follows the original v0 path: construct
  Dense Transformer first, construct ReSA second, then synchronize only shared
  backbone parameters.
- Scorer initialization is therefore matched to the original ReSA Seed 0
  initialization stream.
- Uniform Random scorer parameters are frozen and excluded from the optimizer.
- Stage A Patch count is taken from the actual input bag length, not inferred
  from the largest selected index.

## Tests

- New ablation tests: 9 passed.
- Existing ReSA/model/metrics/HDF5 regression tests: 35 passed.

## Real maximum-bag gate

The exact largest Train bag was used:

- Slide: TCGA-J2-8192-01Z-00-DX1.A784F381-7906-480F-99A1-0B88005953A0
- Patch count: 47,520
- Input feature dimension: 1536

All six configurations completed Forward, cross-entropy loss, Backward, and
Adam Optimizer Step.

| Variant | Loss finite | Gradients finite | Scorer behavior | Peak GPU MiB |
|---|---|---|---|---:|
| M2 Frozen Scorer | yes | yes | frozen/no gradient | 2269.42 |
| M3 Static | yes | yes | layer 0 updated; layer 1 unused | 2272.14 |
| M4 Shared | yes | yes | both layers updated | 2322.13 |
| M5 Uniform Random | yes | yes | frozen/no gradient | 2198.90 |
| M6 Budget 10% | yes | yes | both layers updated | 2171.60 |
| M7 Budget 50% | yes | yes | both layers updated | 2448.25 |

Output logits were [1, 2] for every variant. No truncation or shortened bag
was used. The complete machine-readable result is max_bag_gate.json.

## Resource boundary

The original Dense Phase 2C process was still running during this gate. The
gate used available memory on GPU2 and did not terminate or modify any other
process. Formal B1 training remains subject to the current GPU resource
check.
