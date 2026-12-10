# ReSA Attention Hybrid Selection — Implementation and Smoke Report

## Material Passport

- Branch: `research/resa-attention-hybrid-selection`.
- Base commit at worktree creation: `0760b8f05f1a5a9919ded0fe4834f520925498d6`.
- Scope: isolated implementation and CPU Smoke Test only.
- Historical V0/V1/V2 code, checkpoints, HDF5, Test labels and Test features: not modified or accessed.
- Environment: existing project virtual environment `/data2/lyt/WSI-MIL-ReSA-MIL/.venv`.

## Implemented files

- `src/models/revisitable_sparse_attention/hybrid/attention.py`
- `src/models/revisitable_sparse_attention/hybrid/models.py`
- `src/models/revisitable_sparse_attention/hybrid/__init__.py`
- `tests/revisitable_sparse_attention/hybrid/test_attention_hybrid.py`
- `scripts/revisitable_sparse_attention/hybrid/smoke_test.py`
- `configs/experiments/revisitable_sparse_attention/attention_hybrid/variants.yaml`

The implementation is isolated under `hybrid/`; it does not import-and-edit the historical V0 classes. The legacy V0 modules are only instantiated as comparison controls in tests and the smoke script.

## Correctness gates

The isolated hybrid test file passed 7 tests. The full inherited `tests/revisitable_sparse_attention` suite passed 58 tests.

The tests cover:

- CLS-derived scores changing when CLS changes, including a constructed Top-K change;
- exact 25% budget, no duplicate selection, and random-complement disjointness;
- deterministic evaluation sampling;
- finite and nonzero Q/K gradients plus optimizer updates;
- selected Q/K/V and logical attention shapes;
- explicit assertion that the sparse path does not materialize a full attention matrix;
- Budget=1 numerical parity with V0 `DenseSelfAttention` after copying shared projection weights;
- random-control uniqueness and exact budget.

## CPU Smoke result

The smoke script ran on CPU because the HPC GPUs had active workloads. CUDA was present in the environment, but no GPU was used or disturbed. The end-to-end model used `input_dim=1536`, `hidden_dim=256`, 8 heads, 2 layers, 25% budget, and performed one forward, cross-entropy loss, backward pass, and optimizer step.

- Status: PASS.
- Logits shape: `[1, 2]`.
- Loss: finite (`1.2024004459` in the recorded run).
- Test HDF5 access: false.
- Training: not started; this was a single synthetic optimizer-step smoke only.

## Shape benchmark observations

The artifact is `smoke_artifacts/memory_benchmark.csv`.

- Dense at length 1000 reports logical attention shape `[1,8,1000,1000]`.
- V0 at length 1000 selects 250 patches plus CLS and reports `[1,8,251,251]`.
- A2 at length 1000 selects 250 patches plus CLS and reports `[1,8,251,251]`.
- A3 at length 1000 selects 125 learned plus 125 complement-random patches plus CLS and reports `[1,8,251,251]`.
- The same exact-budget pattern was observed at length 4000.
- Lengths 8000 and 16000 were recorded as `skipped_cpu_guard_no_truncation`; no input was silently shortened.
- Peak CUDA allocated/reserved memory is `null` for this CPU run. No GPU memory reduction claim is made.

The smoke timings are exploratory single-pass timings without a CUDA warm-up protocol. They are not formal efficiency results. A dedicated GPU benchmark with warm-up, repeated measurements, CUDA Events, and a safe device is still required before claiming a speedup.

## Interpretation

The implementation demonstrates that attention-derived CLS scoring can be integrated with per-head Top-K and the V0 scatter/residual contract without constructing a full `N×N` sparse attention input. The 50/50 hybrid selector keeps the exact total budget and samples only from the learned complement. The tests establish code-level correctness and gradient flow, not clinical evidence quality or improved classification.

## Remaining work before formal training

1. Run the memory benchmark on a safe GPU for 1k/4k/8k/16k and the longest feasible real bag.
2. Compare repeated CUDA Event medians and P90 for Dense, V0, A2 and A3.
3. Add real NSCLC one-Train/one-Val loader integration only if required by the next approved smoke gate.
4. Only after those gates, decide whether any variant enters a separately approved formal training experiment.
