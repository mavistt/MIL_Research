# ReSA Attention-Hybrid Selection Smoke Area

This directory is intentionally separate from formal training and historical model tests.

- `tests/smoke/resa_attention_hybrid_selection/`: synthetic unit/shape/gradient checks.
- `scripts/smoke/resa_attention_hybrid_selection/run_smoke.py`: CPU/GPU shape and latency smoke runner.
- `reports/resa_attention_hybrid_selection/`: generated CSV/JSON results and design documents.

The smoke runner does not load a dataset, create checkpoints, or start formal multi-seed training.
