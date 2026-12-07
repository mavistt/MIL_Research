# ReSA v0.1 NSCLC Smoke Test Report

Date: 2026-12-07  
Branch: `research/resa-v1-smoke-validation`  
Script: `scripts/revisitable_sparse_attention/v1/smoke_test.py`  
Result JSON: `reports/revisitable_sparse_attention/v1_smoke_test/smoke_test.json`

## Protocol

- CPU-first execution (`CUDA_VISIBLE_DEVICES=""`); no formal training.
- Existing NSCLC manifest and UNI2-h 1536-dimensional HDF5 features.
- One Train WSI and one Val WSI.
- At most 512 patches per WSI.
- One training-side Adam optimizer step; the Val pass performs forward and
  backward checks without an optimizer update.
- Checkpoint save/load uses `strict=True` and is performed in a temporary
  file, so no large checkpoint is committed.
- Test dataset and Test HDF5 were not instantiated or read.

## Real-data result

The real NSCLC path executed successfully; synthetic fallback was not used.

| Item | Result |
|---|---|
| Train manifest records | 734 |
| Val manifest records | 207 |
| Train WSI | `TCGA-05-4244-01Z-00-DX1.d4ff32cd-38cf-40ea-8213-45c2b100ac01` |
| Train patches used | 512 |
| Val WSI | `TCGA-05-4390-01Z-00-DX1.858E64DF-DD3E-4F43-B7C1-CE35B33F1C90` |
| Val patches used | 199 |
| Feature dimension | 1536 |
| V1 layers / heads | 2 / 8 |
| Selection budget | 25% |
| Train selected tokens | 129 per head, including CLS |
| Val selected tokens | 51 per head, including CLS |

Both Train and Val logits/losses were finite. For every layer and Head, the
CLS index was zero, indices were in range, and the output sequence retained
the full input length. All `patch_interaction`, `global_interaction`, and
`interaction_scale` parameters received finite nonzero gradients. The Train
optimizer step changed all new scorer parameter groups. The Val check also
produced finite nonzero gradients but deliberately did not update parameters.

Checkpoint strict round-trip passed with maximum logit error `0.0`.

## Interpretation

This is an implementation and data-path validation only. It demonstrates
that V1 can consume real UNI2-h NSCLC bags, execute the intended sparse
attention contract, backpropagate through the new scorer, update its
parameters, and reload a checkpoint. It is not evidence of classification
improvement and is not a formal training result.

## Gates

- Implementation audit: PASS
- Existing V0/V1 regression tests: PASS (51/51)
- Synthetic-equivalent correctness coverage: PASS through unit tests
- Real NSCLC Train/Val Smoke: PASS
- Formal V1 training on this branch: NOT RUN
- Test access: FORBIDDEN and NOT PERFORMED
