# ReSA-MIL V2 smoke test report

## Outcome

- Architecture implemented: **yes**.
- Unit tests: **passed**, 21 tests.
- Synthetic smoke: **passed** on CPU, one optimizer step.
- Real NSCLC smoke: **passed** using the shared read-only feature root
  `/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features`.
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

The real-data run used one Train WSI (512-patch smoke cap) and one Val WSI
(199 patches). Feature loading, loss, backward, alpha/beta gradients,
optimizer update, history consumption, strict checkpoint reload, and output
equality all passed. The manifest SHA256 matches the V0/V1 manifest:
`4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`.

The full maximum-Train-Bag gate also passed on CPU without truncation: 47,520
patches, finite loss/gradients, and one optimizer step. Its machine-readable
result is `reports/revisitable_sparse_attention/v2_formal_training/max_bag_gate_cpu.json`.

The matched synthetic parameter counts were 26,818 for V0 and 26,826 for V2;
the difference is the two per-head history coefficient vectors on Layer 2.

## Reproducibility

The seed is `20261207`. Exact unit-test output is stored in
`unit_test_results.txt`; machine-readable smoke output is stored in
`smoke_test.json`.
