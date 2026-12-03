# ReSA-MIL Phase 2B Official Implementation Audit

## Scope

This audit covers the isolated ReSA-MIL Phase 2B adapters for frozen UNI2-h
1536-dimensional features. Historical CAMELYON16 wrappers and configurations
remain unchanged. The implementation is evaluated as “official core reused plus
explicit project adaptation”; a project wrapper is not called an author
implementation when the author repository did not provide a WSI-ready,
multiclass implementation.

## Sources and fidelity

| Baseline | Core source | Fidelity and Phase 2B adaptation |
|---|---|---|
| Mean Pooling | Project control | Masked mean followed by a K-class linear head; not claimed as an author model. |
| ABMIL | TorchMIL 1.0.2, formula checked against [AttentionDeepMIL](https://github.com/AMLab-Amsterdam/AttentionDeepMIL/tree/eb0434ba2795711a45d693d60120ae53532b1b93) | Reuses TorchMIL attention pooling, Tanh attention and optional gated Sigmoid branch. Replaces only the one-logit head with an untrained K-class head and uses CrossEntropy for K-class training. |
| Gated ABMIL | Same TorchMIL core with `gated=True` | Same adaptation; gating remains the attention branch, not a simplified ABMIL substitute. |
| CLAM-SB | Vendored [CLAM commit `53e2409d4a8189c682c173382964a85f114f923c`](https://github.com/mahmoodlab/CLAM/tree/53e2409d4a8189c682c173382964a85f114f923c) | Reuses `CLAM_SB`, gated attention, top/bottom instance sampling and instance classifiers. Uses `subtyping=True`, K classes, 1536-D embedding and the recorded bag/instance loss. |
| DSMIL | Vendored [DSMIL commit `80465ed534ac49b5e550833da56c27936f0b9440`](https://github.com/binli123/dsmil-wsi/tree/80465ed534ac49b5e550833da56c27936f0b9440) | Reuses `FCLayer`, `BClassifier`, `MILNet`, critical-instance selection and query attention. Uses official bag branch, one-vs-rest BCE for K-class one-hot targets, and 0.5 bag + 0.5 max-instance loss. |
| TransMIL | Vendored [TransMIL commit `9d6aee57c7c72375fb9132dc58cd8c9b0f0a949c`](https://github.com/szc19990412/TransMIL/tree/9d6aee57c7c72375fb9132dc58cd8c9b0f0a949c) | Reuses two Nyström layers, 8 heads, CLS token, PPEG, 512-D hidden space and square padding. Only `_fc1` is changed from 1024 to 1536 input; the K-class head is retained. Original within-bag order is preserved. |

## Loss and optimizer protocol

- Mean Pooling, ABMIL and Gated ABMIL: K-class CrossEntropy, Adam, `lr=1e-4`.
- CLAM-SB: `0.7 * bag CrossEntropy + 0.3 * instance CrossEntropy`, Adam,
  `lr=1e-4`, weight decay `1e-5`, `subtyping=True`.
- DSMIL: official bag branch plus max-instance branch with one-vs-rest
  BCEWithLogits, `0.5/0.5` weighting, Adam betas `(0.5, 0.9)`, weight decay
  `1e-3`, cosine schedule.
- TransMIL: CrossEntropy, vendored RAdam wrapped by vendored Lookahead,
  `lr=2e-4`, weight decay `1e-5`, `alpha=0.5`, `k=6`.

Validation checkpoint selection is project-level `val_wsi_auroc_macro_ovr` for
all models. This is explicitly separated from the authors' original training
scripts. Test is not opened in Phase 2B training or model selection.

## Spatial-order audit for TransMIL

Six Train-only representative bags (small/medium/large for each task) were
checked. In all six samples, coordinates were unique and lexicographically
ordered in the stored feature sequence. The implementation therefore preserves
the provided sequence and does not sort, truncate, or randomly sample patches.
PPEG's spatial prior is still an architectural assumption of TransMIL; the
coordinate audit supports sequence consistency but does not prove that every
bag forms a complete rectangular grid.

## Files

- Adapters: `src/models/revisitable_sparse_attention/baselines/models.py`
- Training: `scripts/revisitable_sparse_attention/baselines/train.py`
- Configurations: `configs/experiments/revisitable_sparse_attention/`
- Synthetic tests: `tests/revisitable_sparse_attention/test_phase2b_models.py`
