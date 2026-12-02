## Material Passport

- **Material ID:** conditional-evidence-selection-m4-m5-smoke-v2
- **Type:** Code Experiment Result / Implementation Validation
- **Verification Status:** ANALYZED
- **Date:** 2026-12-02 Asia/Shanghai
- **Branch:** research/conditional-evidence-selection-m4-m5-smoke-v2
- **Experiment code commit:** 59fc046
- **Report commit:** 826fd94
- **Parent v1 commit preserved:** 25b1fe2
- **Scientific interpretation:** Smoke Test validates implementation and numerical consistency only; it does not establish the research hypothesis.

# M4/M5 Smoke Test Report

## Scope

This is the isolated v2 implementation attempt for the first-stage Selection Diagnostic. It uses one existing frozen Gated-ABMIL Teacher Checkpoint and reads only Validation WSI. It does not retrain the Encoder, extract Features, retrain the Teacher, read Test data, develop a Router, or start the full Validation experiment.

The research document now explicitly separates:

- Phenomenon: whether deletion impact depends on the current retained set;
- Utility: whether conditional selection improves evidence retention, prediction, or efficiency at the same budget;
- Method: whether the phenomenon can become a trainable, lightweight, pluggable Selection Module.

The Smoke Test is evidence about implementation correctness only. It is not evidence that SCPS is novel or that the scientific hypothesis is supported.

## Exact run

Remote project root:

/data2/lyt/WSI-MIL-Resarch

Teacher configuration:

/data2/lyt/WSI-MIL-Resarch/configs/experiments/abmil_gated.yaml

Teacher Checkpoint:

/data2/lyt/WSI-MIL-Resarch/outputs/camelyon16_uni/gated_abmil/seed_0/checkpoint_best.pt

Output directory:

/data2/lyt/WSI-MIL-Resarch/experiments/conditional_evidence_selection/m4-m5-diagnostic-smoke-v2/outputs/val_seed_0_n8_sync_timing

Run log:

/data2/lyt/WSI-MIL-Resarch/experiments/conditional_evidence_selection/m4-m5-diagnostic-smoke-v2/run_sync_timing.log

Executed command:

    cd /data2/lyt/WSI-MIL-Resarch
    .venv/bin/python experiments/conditional_evidence_selection/m4-m5-diagnostic-smoke-v2/diagnostic.py \
      --project-root /data2/lyt/WSI-MIL-Resarch \
      --config configs/experiments/abmil_gated.yaml \
      --checkpoint outputs/camelyon16_uni/gated_abmil/seed_0/checkpoint_best.pt \
      --partition val \
      --max-wsis 8 \
      --seed 0 \
      --output-dir experiments/conditional_evidence_selection/m4-m5-diagnostic-smoke-v2/outputs/val_seed_0_n8_sync_timing

## Data scope

- Partition: Validation only
- WSI count: 8
- Labels: 4 positive and 4 negative
- WSI IDs: normal_003, normal_004, normal_015, normal_020, tumor_009, tumor_018, tumor_020, tumor_022
- Feature dimension: 1024
- Bag size range: 600–10,613
- Mean bag size: 5,830.75
- Budgets: 1%, 5%, 10%, 20%, 40%
- Removal batch fraction: 5% of the original bag per dynamic step
- Test data accessed: false

## Leave-one-out numerical validation

For each of the 8 WSI, 8 random Patch removals were checked by comparing:

1. the exact analytical Gated-ABMIL leave-one-out probability; and
2. a real forward pass after physically deleting that Patch.

Results:

- 64 random Patch checks total
- All checks passed
- Maximum absolute probability error: 1.1920929e-07
- Maximum per-WSI mean absolute error: 5.2154064e-08
- Pass threshold: 1e-05

This validates the analytical formula for the current TorchMIL Gated-ABMIL implementation. It does not validate the formula for other MIL aggregators.

## M4/M5 protocol consistency

| Control | M4 Static | M5 Dynamic | Result |
|---|---|---|---|
| Teacher | Same Gated-ABMIL seed 0 | Same Gated-ABMIL seed 0 | PASS |
| Features | Same UNI Feature Cache | Same UNI Feature Cache | PASS |
| WSI set | Same 8 Validation WSI | Same 8 Validation WSI | PASS |
| Budget fractions | 1/5/10/20/40% | 1/5/10/20/40% | PASS |
| Budget counts | Same ceil-based counts | Same ceil-based counts | PASS |
| Removal batch schedule | Fixed ranking is equivalent to applying the same 5% schedule | 5% batch, exact re-scoring after every batch | PASS |
| Primary difference | One full-bag score computation | Recompute current-set scores | PASS |
| Test access | None | None | PASS |

M4 retains the top-impact patches from one full-bag ranking. M5 removes the least-impact batch and recomputes the exact current-set impacts before the next batch. The output manifest records this protocol check explicitly.

## Output integrity

The output directory contains:

- predictions.csv
- metrics.csv
- selection_diagnostics.csv
- timing.csv
- loo_consistency.csv
- manifest.json
- static_vs_dynamic_auroc.png
- static_vs_dynamic_ranking.png

Integrity checks:

- 200 prediction rows: 5 methods × 5 budgets × 8 WSI
- 25 metric rows: 5 methods × 5 budgets
- 40 dynamic diagnostic rows: 5 budgets × 8 WSI
- All metric values finite
- All required visualizations generated
- XML/Mask lesion metrics not run because the repository audit found no verified XML/Mask-to-coordinate mapping

## Smoke metrics

All M4 and M5 validation AUROC values were 1.0 at the five budgets on this 8-WSI smoke subset. This is an expectedly small and easy diagnostic subset and must not be interpreted as evidence that M4/M5 improves the scientific task.

The dynamic ranking diagnostics showed measurable but budget-dependent disagreement with the initial static ranking:

| Retained Budget | Mean Spearman | Mean Kendall | Mean Top-K Overlap |
|---:|---:|---:|---:|
| 1% | 0.6353 | 0.5044 | 0.5488 |
| 5% | 0.5311 | 0.4184 | 0.3751 |
| 10% | 0.5007 | 0.4055 | 0.3197 |
| 20% | 0.4639 | 0.3796 | 0.2829 |
| 40% | 0.4257 | 0.3586 | 0.3236 |

These values indicate that the diagnostic is observing ranking changes in this smoke subset, but they are not sufficient to establish stable Conditional Removability, clinical evidence preservation, or novelty.

## Timing and memory

GPU kernels were synchronized around the M4 and M5 selection timing measurements.

Mean per-WSI selection time:

- M4 Static: approximately 0.043 seconds
- M5 Dynamic: approximately 0.118 seconds

Mean subset forward time per output:

- M4 Static: approximately 0.0031 seconds
- M5 Dynamic: approximately 0.0030 seconds

The CUDA peak-memory API remained unavailable in this process:

- Device: NVIDIA GeForce RTX 3090, cuda:0
- Recorded GPU peak memory: null
- Recorded error: RuntimeError: Invalid device argument

This is an honest auxiliary-statistics fallback. No memory number was fabricated, and the unavailable statistic did not block the core experiment.

## Regression test

The existing baseline regression suite was run with the correct project import path:

    PYTHONPATH=. .venv/bin/pytest -q

Result:

- 19 passed
- 2 existing dependency warnings
- No baseline implementation files were modified

The first test invocation without PYTHONPATH failed during test collection with ModuleNotFoundError for src/scripts. That was an environment invocation error; the corrected run passed all 19 tests.

## Interpretation gate

Implementation gate: PASS.

Scientific gates:

- Phenomenon: preliminary smoke observation only; NOT CONFIRMED
- Utility: NOT ASSESSED
- Lesion evidence preservation: BLOCKED pending XML/Mask mapping
- Cross-seed stability: NOT ASSESSED
- Novelty against CoRePrune, DeCo-MIL, and CICS: NOT COMPLETE
- Router development: NO-GO at this stage

The current result supports proceeding to the next controlled diagnostic step only after user confirmation. It does not support claiming SCPS innovation or entering Router development.

## Next command after confirmation

Do not run this command yet. After confirmation, run the full 54-WSI Validation diagnostic in a new output namespace for each existing Teacher seed:

    cd /data2/lyt/WSI-MIL-Resarch
    for seed in 0 1 2; do
      .venv/bin/python experiments/conditional_evidence_selection/m4-m5-diagnostic-smoke-v2/diagnostic.py \
        --project-root /data2/lyt/WSI-MIL-Resarch \
        --config configs/experiments/abmil_gated.yaml \
        --checkpoint outputs/camelyon16_uni/gated_abmil/seed_<seed>/checkpoint_best.pt \
        --partition val \
        --max-wsis 54 \
        --seed <seed> \
        --output-dir experiments/conditional_evidence_selection/full-validation-v1/seed_<seed>
    done

That full run must remain a separate attempt namespace and must not overwrite the v2 Smoke Test outputs.

