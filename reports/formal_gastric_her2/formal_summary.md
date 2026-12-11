# Gastric HER2 Formal Experiment Summary

Test was evaluated once after all 16 model/seed checkpoints were present. Thresholds came from each model/seed best validation predictions.

| Model | Test AUROC mean ± sample SD | Test AUPRC mean ± sample SD | Test Macro-F1 mean ± sample SD | Test Balanced Accuracy mean ± sample SD |
|---|---:|---:|---:|---:|
| abmil | 0.5759 ± 0.0473 | 0.2284 ± 0.0329 | 0.5305 ± 0.0141 | 0.5463 ± 0.0020 |
| clam_sb | 0.6403 ± 0.0054 | 0.3002 ± 0.0080 | 0.5127 ± 0.0007 | 0.5524 ± 0.0565 |
| dense | 0.7022 ± 0.0373 | 0.3479 ± 0.0336 | 0.5118 ± 0.0966 | 0.5279 ± 0.0589 |
| v0_reference | 0.7362 ± 0.0022 | 0.3950 ± 0.0199 | 0.5224 ± 0.1018 | 0.5419 ± 0.0592 |
| a1 | 0.6941 ± 0.0450 | 0.3395 ± 0.0565 | 0.5747 ± 0.0101 | 0.5675 ± 0.0100 |
| a2 | 0.6875 ± 0.0089 | 0.3485 ± 0.0036 | 0.6004 ± 0.0340 | 0.6260 ± 0.0238 |
| a3 | 0.7166 ± 0.0532 | 0.3641 ± 0.0300 | 0.6238 ± 0.0122 | 0.6362 ± 0.0218 |
| a4 | 0.6766 ± 0.0070 | 0.3429 ± 0.0073 | 0.5874 ± 0.0113 | 0.5933 ± 0.0170 |

## Selection comparisons

- A1 vs A3 isolates Linear vs CLS-Attention scoring under the same 50/50 hybrid selection.
- A2 vs A3 isolates 100% learned Top-K vs 50/50 exploration under CLS-Attention scoring.
- A3 vs A4 isolates learned selection from random selection.
- V0 vs A3 compares the historical scorer path with the repaired attention-derived hybrid path.
- Dense vs sparse efficiency is recorded in `memory_benchmark.csv`.
