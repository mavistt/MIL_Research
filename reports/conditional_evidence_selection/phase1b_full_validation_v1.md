# Phase 1B: Full Validation of Conditional Removability

Status: Seed 0, Seed 1, and Seed 2 completed; Phase 1B stopped after the planned three-seed validation.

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

## Seed 1 and cross-seed comparison

Seed 1 output is isolated under `seed_1_full/`. The raw files include
`predictions.csv`, `prediction_preservation/prediction_preservation_per_wsi.csv`,
`m5_vs_m4_paired_effects_per_wsi.csv`, and the corresponding summary CSVs. The
cross-seed tables are under `cross_seed_summary/`.

Integrity checks:

- Seed 1 processed 54 WSI, with the exact same WSI ID list as Seed 0.
- All five budgets and the 5% removal batch are identical.
- Seed 1 LOO checks: 54/54 passed; maximum absolute probability error `1.7881393432617188e-07`.
- Seed 1 manifest records `partition=val` and `test_data_accessed=false`.
- Seed 1 GPU fallback is the same explicit `RuntimeError: Invalid device argument` and stores `null`.

The ranking trend is consistent across seeds:

| Retained budget | Spearman Seed 0 | Spearman Seed 1 | Kendall Seed 0 | Kendall Seed 1 | Top-K overlap Seed 0 | Top-K overlap Seed 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1% | 0.614 | 0.621 | 0.511 | 0.511 | 0.585 | 0.573 |
| 5% | 0.556 | 0.537 | 0.455 | 0.450 | 0.322 | 0.292 |
| 10% | 0.426 | 0.468 | 0.352 | 0.401 | 0.256 | 0.214 |
| 20% | 0.342 | 0.344 | 0.289 | 0.298 | 0.249 | 0.211 |
| 40% | 0.273 | 0.254 | 0.237 | 0.226 | 0.354 | 0.318 |

Both seeds therefore support a conditional ranking shift, although the
WSI-level standard deviations remain substantial.

M5's mean absolute probability drift relative to Full Bag was lower than M4
at 1%, 5%, and 10% in Seed 1, and the paired Seed 1 Bootstrap analysis confirms
the clearest effects at 1% and 5%. At 20% and 40%, the M5 advantage disappears
or reverses. Prediction flip rate was zero for both M4 and M5 in both seeds.

The extra M5 selection cost is stable in order of magnitude: mean selection
time was `0.1300 s` for Seed 0 and `0.1365 s` for Seed 1. M4 was `0.0145 s`
and `0.0091 s`, respectively. The exact ratio is affected by timing noise and
GPU state, but M5 remains roughly an order of magnitude more expensive.

## Seed 2 and final three-seed comparison

Seed 2 output is isolated under `seed_2_full/`. Its raw files include the
complete `predictions.csv`, `prediction_preservation_per_wsi.csv`,
`m5_vs_m4_paired_effects_per_wsi.csv`, manifest, timing tables, ranking tables,
plots, and run log. The final three-seed tables are isolated under
`cross_seed_summary_3seed/`; the earlier two-seed directory is preserved.

Integrity:

- All three seeds processed the same 54 WSI IDs.
- All three used the same five budgets and 5% removal batch.
- LOO passed for 54/54 WSI in every seed.
- Maximum absolute LOO probability errors were `1.192e-7` (Seed 0) and
  `1.788e-7` (Seeds 1 and 2).
- All three manifests record `partition=val` and `test_data_accessed=false`.
- The three Teacher checkpoints load into the same Gated-ABMIL structure with
  263,553 parameters and identical state-key/shape sets.
- HPC contains the nested `prediction_preservation/` files for Seeds 0 and 1;
  no rerun was needed. The GitHub-root per-WSI CSVs were compared row-by-row
  against those nested files and matched exactly, including numeric values.

Three-seed ranking Mean ± SD:

| Retained budget | Spearman | Kendall | Top-K overlap |
|---:|---:|---:|---:|
| 1% | 0.628 ± 0.019 | 0.519 ± 0.014 | 0.576 ± 0.008 |
| 5% | 0.564 ± 0.032 | 0.471 ± 0.032 | 0.298 ± 0.022 |
| 10% | 0.452 ± 0.023 | 0.384 ± 0.028 | 0.227 ± 0.026 |
| 20% | 0.356 ± 0.024 | 0.311 ± 0.030 | 0.221 ± 0.024 |
| 40% | 0.281 ± 0.031 | 0.250 ± 0.033 | 0.326 ± 0.025 |

The decreasing Spearman/Kendall trend is stable across all three seeds. The
Top-K overlap has the same low-overlap region around 10–20% and a partial
rebound at 40%, so the phenomenon is not a simple monotonic ranking collapse.

Three-seed M4/M5 Teacher-preservation Mean ± SD for mean absolute probability
drift is:

| Retained budget | M4 | M5 |
|---:|---:|---:|
| 1% | 0.0496 ± 0.0163 | 0.0360 ± 0.0108 |
| 5% | 0.0319 ± 0.0114 | 0.0212 ± 0.0052 |
| 10% | 0.0245 ± 0.0074 | 0.0185 ± 0.0044 |
| 20% | 0.0163 ± 0.0034 | 0.0151 ± 0.0037 |
| 40% | 0.0090 ± 0.0016 | 0.0105 ± 0.0026 |

The M5 advantage is consistent in the mean at 1–20%, strongest at 1–5%, and
reverses at 40%. Per-seed WSI-level Bootstrap CIs are stored in each
`m5_vs_m4_paired_effects_bootstrap.csv`; the three-seed Mean ± SD of the
per-seed estimates is in `cross_seed_paired_effects_mean_std.csv`. This is a
summary of per-seed effects, not a pooled-patch confidence interval.

Classification remains close to saturated. Across three seeds, M4 AUROC is
`0.9995 ± 0.0008` at 1%/5% and `1.0 ± 0.0` at 10–40%; M5 AUROC is `1.0 ± 0.0`
at every budget. M5 has slightly better low-budget accuracy than M4 because
Seed 2 has four false positives for M4 at 1%/5%, but this is not a robust
pathology-evidence result. No XML/Mask lesion metric was computed.

Mean selection time across the three seeds was `0.0115 ± 0.0027 s` for M4 and
`0.1394 ± 0.0112 s` for M5 per method-budget row. The exact M5/M4 ratio varies
with GPU timing state, but the dynamic method consistently costs about an order
of magnitude more.

## Current Go/No-Go interpretation

### Phenomenon

**Go for the phenomenon, with bounded interpretation.** All three seeds show
substantial static/dynamic ranking disagreement, with mean Spearman decreasing
from `0.628 ± 0.019` at 1% retained budget to `0.281 ± 0.031` at 40%.
Kendall follows the same direction. This is stable evidence for conditional
ranking change in the frozen-feature/Gated-ABMIL diagnostic.

### Utility

**Partially supported for Teacher preservation, not for pathology evidence.**
Across three seeds, M5 has lower mean absolute probability drift than M4 at
1–20%, with the clearest and most stable paired effects at 1% and 5%; the
advantage reverses at 40%. Classification is saturated or nearly saturated,
and no independently validated lesion evidence metric exists. Therefore the
utility result is a Teacher-preservation signal, not proof of better pathology
evidence retention.

### Method / Router

**No-Go for Router development.** The phenomenon is supported, but the current
utility evidence is limited to frozen-Teacher prediction preservation and the
classification set is saturated. A later Student Aggregator experiment,
independently verified lesion mapping, and the planned novelty checks against
CoRePrune, DeCo-MIL, CICS, and related dynamic selection work are still
required before claiming a complete method.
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
| Phase 1B `paired_effects.py` | `5c72c6435dfa0849f40c35b3007d55700dd9712c0a26277b39542341e5787ff0` |
| Phase 1B `compare_seeds.py` | `6a70ea0b06f0f9aa042d798305350e68e5f6b1463cca625f2523fcf4f5c3e258` |
| `configs/experiments/abmil_gated.yaml` | `e4acc625c2dd559d3db5ddbd113310c49d4a5a58fdf1f0f1b1a3e3a10a002b18` |
| `data/splits/seed1234.csv` | `dd07e2e746c88effb7b74b3e71df3257a986b936a3a166717042a7e9ebe7710e` |
| Seed 0 Teacher checkpoint | `c18507b582ddd2eeb949814f6034395260ebcda2e1005e7d1d370e57df5fa50d` |
| Seed 2 Teacher checkpoint | `b1b96240f7213407564cad35b1102cbaf0dd2e3eae659d9ac60c98a2850cb01a` |

The previous v2 branch and its outputs remain untouched. The first failed
full-run command only created an empty `seed_0/run.log` directory and was
retained separately as a command-layer failure record; the successful output
is isolated under `seed_0_full`.

## Next gate

Phase 1B is complete and no further experiment was started automatically.
The next decision is whether to pursue annotation acquisition/round-trip
validation and a Student Aggregator diagnostic. Router development remains
paused pending that decision.

