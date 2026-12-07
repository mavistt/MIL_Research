# ReSA-MIL V2 smoke test report

## Outcome

- Architecture implemented: **yes**.
- Unit tests: **passed**, 21 tests.
- Synthetic smoke: **passed** on CPU, one optimizer step.
- Real NSCLC smoke: **not executed** because
  `data/external/uni2h_features/` is unavailable in the V2 worktree.
- Formal training: **not performed**.
- Test split read: **no**.
- BCNB downloaded: **no**.

## Synthetic run

Command:

```bash
python scripts/revisitable_sparse_attention/v2/smoke.py \
  --project-root /data2/lyt/WSI-MIL-ReSA-MIL-v2-history \
  --device cpu --max-patches 512 --synthetic-patches 128 \
  --output reports/revisitable_sparse_attention/v2_smoke_test/smoke_test.json
```

The run used 128 synthetic UNI2-h-shaped patches (below the 512-patch cap),
two layers, four heads, and budget 0.25. Forward, classification loss,
backward, and one AdamW step completed with finite gradients. Both `alpha` and
`beta` changed from zero. The JSON records per-layer selection counts,
per-head Jaccard, Layer 2 new-patch counts, timings, and parameter counts.

The matched synthetic parameter counts were 26,818 for V0 and 26,826 for V2;
the difference is the two per-head history coefficient vectors on Layer 2.

## Reproducibility

The seed is `20261207`. Exact unit-test output is stored in
`unit_test_results.txt`; machine-readable smoke output is stored in
`smoke_test.json`.
