# ReSA-MIL Phase 2B Model Compatibility Gate

## Gate result

The isolated synthetic adapter suite passed **20 tests**. The real-data resource
gate passed **36/36 cases**: six baselines × two tasks × smallest, median-sized,
and largest Train/Val bag.

Every case passed:

- finite forward output with the expected 2-class or 3-class shape;
- model-specific training loss;
- backward pass and finite gradients;
- optimizer step changing trainable parameters;
- checkpoint save and reload;
- finite evaluation output.

No Test HDF5 or Test label was opened.

## Real resource boundary

The gate used GPU 0 sequentially, with no concurrent Phase 2B model processes.
Largest observed training peak GPU allocation:

| Task | Baseline | Largest tested bag | Peak GPU allocation |
|---|---|---:|---:|
| NSCLC | TransMIL | 47,520 | 5,629.59 MB |
| RCC | TransMIL | 43,703 | 5,235.42 MB |
| NSCLC | CLAM-SB | 47,520 | 1,234.31 MB |
| RCC | CLAM-SB | 43,703 | 1,136.99 MB |
| NSCLC | Mean Pooling | 47,520 | 640.73 MB |
| RCC | Mean Pooling | 43,703 | 595.99 MB |
| NSCLC | DSMIL | 47,520 | 697.19 MB |
| RCC | DSMIL | 43,703 | 643.32 MB |
| NSCLC | Gated ABMIL | 47,520 | 418.92 MB |
| RCC | Gated ABMIL | 43,703 | 387.22 MB |
| NSCLC | ABMIL | 47,520 | 371.76 MB |
| RCC | ABMIL | 43,703 | 343.79 MB |

No case was truncated or retried after OOM. The detailed machine-readable
records are in
`reports/revisitable_sparse_attention/phase2b_artifacts/memory_speed_benchmark_v2.json`;
the corresponding log is `memory_speed_benchmark_v2.log`. The first attempt
with a missing `PYTHONPATH` is preserved separately as an invocation failure and
did not access data.

CPU RSS in the JSON is the process-level high-water mark and is not interpreted
as a per-model isolated allocation. The reported GPU values are
`torch.cuda.max_memory_allocated`, not fabricated device statistics.

## Known warnings

One existing cuDNN plan warning appeared during a CLAM backward pass, but the
loss, gradients, optimizer step, checkpoint reload, and finite-output checks
passed. It is recorded for monitoring during formal training.
