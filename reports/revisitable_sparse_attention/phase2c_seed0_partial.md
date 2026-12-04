# Phase 2C Seed 0 — Completed Results Snapshot

## Scope

This snapshot records only the models that have completed successfully on the
full NSCLC Train/Val split. ABMIL recovery v2 and Dense Transformer were still
running when this snapshot was created and are intentionally excluded from
the completed-results table. No Test HDF5, Test labels, or Test evaluation
was used.

Branch: `research/revisitable-sparse-attention`  
Code commit: `9770427fb6bfdd76604b6a0a22f1af361dbe0912`  
Dataset: TCGA-NSCLC, UNI2-h 1536-dim features  
Split: 734 Train WSI / 207 Val WSI / 192 Val patients  
Seed: 0

## Completed model results

| Model | Actual epochs | Best epoch | Val WSI AUROC | Val WSI macro AUPRC | Peak GPU MiB | Test access |
|---|---:|---:|---:|---:|---:|---|
| CLAM-SB | 13 | 3 | 0.984985 | 0.985061 | 1237.55 | forbidden/not performed |
| ReSA-MIL v0, 25% | 10 | 2 | 0.982920 | 0.983666 | 2271.09 | forbidden/not performed |

CLAM-SB also produced complete WSI-level and Patient-level final prediction
files, metrics, training history, metadata, and best Checkpoint. ReSA produced
complete WSI/Patient best predictions, per-epoch history, metadata, and best
Checkpoint. ReSA scorer diagnostics recorded finite gradients and parameter
updates for both layers across all 734 Train batches.

## Stored result artifacts

The Git-tracked result artifacts are under:

- `reports/revisitable_sparse_attention/phase2c_seed0_partial/clam_sb_seed0/`
- `reports/revisitable_sparse_attention/phase2c_seed0_partial/resa25_seed0/`

Checkpoint files remain only in the HPC output directories and are not
uploaded to GitHub. HDF5, Feature Cache, and other large data files are not
included.

## Code and tests

The Phase 2B.2 code and test suite already present at the recorded commit are
the exact code used by these runs. The relevant regression suite was previously
verified as `35 passed`; no code change was made while these two completed
runs were executing. The unfinished ABMIL/Dense runs must be reported
separately after completion or failure.

## Interpretation boundary

These are Seed 0 validation results only. They are not Test results, not
cross-seed conclusions, and not evidence that ReSA is superior. The remaining
ABMIL recovery and Dense runs are required before the four-model comparison is
complete.
