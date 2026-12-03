# ReSA-MIL Phase 2B Memory and Speed Benchmark

The complete benchmark result is stored in
`phase2b_artifacts/memory_speed_benchmark_v2.json`. It contains 36 records and
all records have `status: passed`.

The benchmark selected the smallest, median-sized, and largest available
Train/Val bag separately for NSCLC and RCC. It measured forward time, training
loss/backward time, finite gradients, optimizer-step change, checkpoint reload,
GPU peak allocation, and process CPU high-water RSS. Test was excluded by
construction.

The largest observed bags were 47,520 patches for NSCLC and 43,703 for RCC.
TransMIL was the most memory-intensive model, reaching 5.63 GB and 5.24 GB of
GPU allocation respectively, while still completing without truncation or OOM.
Full per-case timings and memory values remain in the JSON artifact rather than
being reduced to a misleading single average.

The benchmark is a compatibility/resource gate, not a predictive performance
result. Formal training uses the same frozen manifests and model-specific
protocols only after this gate.
