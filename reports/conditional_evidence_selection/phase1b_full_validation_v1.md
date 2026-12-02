# Phase 1B: Full Validation of Conditional Removability

Status: Seed 0 completed; Seed 1 and Seed 2 intentionally not started.

Branch base: `598e6ed` (`research/conditional-evidence-selection-m4-m5-smoke-v2`)

Phase 1B branch: `research/conditional-evidence-selection-full-validation-v1`

## Scope and protocol

This phase tests the phenomenon and the immediate utility of conditional removal
with the frozen Gated-ABMIL Teacher. It is a Selection Diagnostic, not a trained
SCPS method and not evidence that a new method is already novel. No Router,
Student Aggregator, Encoder training, feature extraction, split change, or Test
access was performed.

The three sensitivity runs and the full run use the same 1024-dimensional UNI
features, fixed `seed1234` split, Seed 0 Teacher checkpoint, WSI identities,
budgets `1%, 5%, 10%, 20%, 40%`, and exact analytic Gated-ABMIL LOO scoring.
M4 computes one full-bag ranking; M5 recomputes the same score after each fixed
5% batch (or the sensitivity fraction). Selection never reads `Y` or `y_inst`.

Teacher checkpoint:

`outputs/camelyon16_uni/gated_abmil/seed_0/checkpoint_best.pt`

Full Validation command:

```text
.venv/bin/python experiments/conditional_evidence_selection/full-validation-v1/runner.py \
  --project-root /data2/lyt/WSI-MIL-Resarch \
  --config configs/experiments/abmil_gated.yaml \
  --checkpoint outputs/camelyon16_uni/gated_abmil/seed_0/checkpoint_best.pt \
  --partition val --max-wsis 0 --seed 0 \
  --removal-batch-fraction 0.05 \
  --output-dir experiments/conditional_evidence_selection/full-validation-v1/seed_0_full
```
## Data and annotation audit

The HPC data tree contains the Hugging Face mirror `torchmil/Camelyon16_MIL`:

- `features_UNI.tar.gz`
- `labels.tar.gz`
- `coords.tar.gz`
- `patch_labels.tar.gz`
- `splits.csv`

The project has no raw SVS/ TIFF WSI, XML annotation files, or binary lesion
masks under `data/`; the extracted data and archives contain only the array
representation and README files. The project loader reads `X`, `Y`, `coords`,
and `y_inst` from separate same-named `.npy` files and checks equal lengths in
the data audit. It does not reconstruct an XML polygon or raster mask.

The upstream TorchMIL documentation states that `patch_label=1` means more
than 50% of the patch pixels are annotated as metastatic and that a positive
WSI has at least one positive patch. The upstream loader exposes the same four
arrays and normalizes its raw coordinates by the 512 patch size for grid use.
The TorchMIL WSI example treats coordinates as level-0 locations for reading
512-pixel regions. These sources support the provenance and intended
coordinate convention, but they do not substitute for a local XML/WSI
round-trip audit.

Sources:

- [CAMELYON16 official data page](https://camelyon16.grand-challenge.org/Data/)
- [TorchMIL CAMELYON16 dataset documentation](https://torchmil.readthedocs.io/en/latest/api/datasets/camelyon16mil_dataset/)
- [TorchMIL dataset card](https://huggingface.co/datasets/torchmil/Camelyon16_MIL)
- [TorchMIL loader implementation](https://github.com/Franblueee/torchmil/blob/main/torchmil/datasets/camelyon16mil_dataset.py)
- [TorchMIL WSI coordinate example](https://torchmil.readthedocs.io/en/main/examples/wsi_classification/)

Therefore, this phase does **not** report `Lesion Coverage@K` or `Lesion
Hit Rate@K`. The available `y_inst` can be described as an upstream-derived
patch label, but an independently verified patch-to-original-annotation
mapping is not present in this workspace. It must not be presented as a newly
validated pathology evidence metric.

## Batch-fraction sensitivity

The same 8 WSI used by the v2 smoke test were run with removal fractions 1%,
2.5%, and 5%. The 5% value remains the pre-specified default for the full
run; it was not selected retrospectively from the results.

The complete table is stored in `sensitivity/batch_fraction_sensitivity.csv`.
All three runs produced finite metrics, passed the analytic LOO checks, and
had 4 positive/4 negative WSI. Classification was saturated on this tiny
subset (`AUROC=1.0` for M5 at every budget), so it cannot distinguish the
fractions. The dynamic ranking statistics changed with the batch fraction,
which confirms that the removal schedule is a real protocol parameter. For
example, at 1% retained budget, mean Spearman was 0.7454, 0.6156, and 0.6353
for 1%, 2.5%, and 5%; at 40% retained budget it was 0.3135, 0.3890, and
0.4257. This motivates reporting the fraction explicitly and keeping 5% fixed
for the main protocol rather than tuning it on Validation.

## Seed 0 full Validation integrity

Output directory:

`experiments/conditional_evidence_selection/full-validation-v1/seed_0_full/`

- 54 Validation WSI were processed using `--max-wsis 0`.
- Bag sizes: minimum 296, median 9,084, mean 9,075.30, maximum 24,270.
- 54/54 WSI passed the analytic-vs-physical deletion LOO check.
- Maximum absolute probability error: `1.1920928955078125e-07`.
- Maximum WSI-level mean absolute probability error: `7.450580596923828e-08`.
- The manifest records `partition=val`, `test_data_accessed=false`, and no Test path was read.
- CUDA device: NVIDIA GeForce RTX 3090.
- GPU peak memory: unavailable; the exact fallback record is `RuntimeError: Invalid device argument`. The output stores `null`, not an invented number.

## Phenomenon: conditional ranking changes

The ranking report is `seed_0_full/ranking_summary.csv`, and the figure is
`seed_0_full/static_vs_dynamic_ranking.png`. Across 54 WSI, mean agreement
between the full-bag static score and final dynamic score was:

| Retained budget | Spearman mean ± SD | Kendall mean ± SD | Top-K overlap mean ± SD |
|---:|---:|---:|---:|
| 1% | 0.614 ± 0.313 | 0.511 ± 0.289 | 0.585 ± 0.301 |
| 5% | 0.556 ± 0.276 | 0.455 ± 0.255 | 0.322 ± 0.262 |
| 10% | 0.426 ± 0.329 | 0.352 ± 0.305 | 0.256 ± 0.214 |
| 20% | 0.342 ± 0.306 | 0.289 ± 0.285 | 0.249 ± 0.174 |
| 40% | 0.273 ± 0.289 | 0.237 ± 0.270 | 0.354 ± 0.185 |

This is evidence that conditional removability is not identical to a single
static ranking in this Teacher/feature setting. It is not yet evidence of
pathological evidence retention, generalization across seeds, or novelty.

## Utility: classification and Teacher Prediction Preservation

The full classification table is `seed_0_full/metrics.csv`. For this Seed 0,
M4 and M5 both obtained `AUROC=1.0`, `AUPRC=1.0`, accuracy `0.9815`, F1
`0.9778`, and sensitivity at 95% specificity `1.0` at every retained budget.
The full-bag Teacher itself had the same values. Thus there is no Seed 0
classification advantage of M5 over M4; the Validation set is too easy or the
Teacher is too strong for this metric to resolve the distinction.

Prediction Preservation is a separate Teacher-output analysis, not a claim
about true pathology evidence. The summary is
`seed_0_full/prediction_preservation/prediction_preservation_summary.csv` and
the figure is `seed_0_full/prediction_preservation_curves.png`.

For M4 versus M5, mean absolute probability difference from Full Bag was:

| Retained budget | M4 | M5 |
|---:|---:|---:|
| 1% | 0.0548 | 0.0458 |
| 5% | 0.0330 | 0.0269 |
| 10% | 0.0267 | 0.0233 |
| 20% | 0.0187 | 0.0193 |
| 40% | 0.0107 | 0.0135 |

M5 therefore shows lower Teacher probability drift at the three smallest
budgets, but not uniformly across budgets. Prediction flip rate was zero for
both M4 and M5 in this Seed 0 run. These are preservation results, not lesion
evidence results.

## Efficiency

The timing summary is `seed_0_full/timing_summary.csv`. Averaged over WSI and
budgets, M4 selection took about `0.0145 s` and M5 about `0.1300 s`, roughly
9.0× more selection time. Including selected-bag inference, the corresponding
means were `0.0182 s` versus `0.1338 s` per method-budget row. M5's cost is
therefore a measurable consequence of exact re-scoring and should be reported
against bag size; this is not a free replacement for static selection.

## Current Go/No-Go interpretation

### Phenomenon

**Provisional Go.** Seed 0 across all 54 Validation WSI shows substantial
static/dynamic ranking disagreement, especially at more aggressive retention
budgets. This supports continuing the phenomenon test across Seeds 1 and 2.

### Utility

**Not yet established.** M5 has a limited low-budget Teacher-preservation
advantage over M4, but no classification advantage and no independently
validated lesion evidence metric. The result is compatible with conditional
removability affecting model sensitivity without proving better pathology
evidence retention.

### Method / Router

**No-Go for now.** Do not develop a Router yet. The required next check is
cross-Seed replication using the same protocol and the existing Seed 1/2
Teacher checkpoints. If the phenomenon and utility survive, a later Student
Aggregator experiment is still required before claiming a complete method.
Novelty must also be checked explicitly against CoRePrune, DeCo-MIL, CICS, and
other dynamic or context-conditioned selection work; conditional reranking
alone must not be called an original contribution.

## Reproducibility files and hashes

The HPC project is not a Git worktree. Code identity is anchored to the local
Git branch/commit and checked by SHA-256 on the actual HPC files:

| HPC file | SHA-256 |
|---|---|
| v2 `m4-m5-diagnostic-smoke-v2/diagnostic.py` | `491cbf9198d81f1461edd534ee815fc91f2fa132bf702867a3bf47914ca04188` |
| Phase 1B `runner.py` | `ca9436decf4fb66ff30c2ca58a7a73328ee545020be0b2e545afec081793d560` |
| Phase 1B `prediction_preservation.py` | `1bc84fa664207c384dc53646c7092fb6cb65089d65c24271f5d78f1dcedb748d` |
| Phase 1B `analyze_phase1b.py` | `2e75cceebad0c45a4938c6d751e43cc655a82615952fdec8df3e0d4cb0d20d77` |
| Phase 1B `summarize_sensitivity.py` | recorded with the branch commit |
| `configs/experiments/abmil_gated.yaml` | `e4acc625c2dd559d3db5ddbd113310c49d4a5a58fdf1f0f1b1a3e3a10a002b18` |
| Seed 0 Teacher checkpoint | `c18507b582ddd2eeb949814f6034395260ebcda2e1005e7d1d370e57df5fa50d` |

The previous v2 branch and its outputs remain untouched. The first failed
full-run command only created an empty `seed_0/run.log` directory and was
retained separately as a command-layer failure record; the successful output
is isolated under `seed_0_full`.

## Next command, after user confirmation

Do not run this automatically in the current phase. After confirmation, run
the same command with Seed 1's existing checkpoint and a new output directory,
then repeat for Seed 2 only after checking Seed 1:

```text
.venv/bin/python experiments/conditional_evidence_selection/full-validation-v1/runner.py \
  --project-root /data2/lyt/WSI-MIL-Resarch \
  --config configs/experiments/abmil_gated.yaml \
  --checkpoint outputs/camelyon16_uni/gated_abmil/seed_1/checkpoint_best.pt \
  --partition val --max-wsis 0 --seed 1 \
  --removal-batch-fraction 0.05 \
  --output-dir experiments/conditional_evidence_selection/full-validation-v1/seed_1_full
```

