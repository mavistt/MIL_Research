# ReSA-MIL Phase 2B.2 — Full-data Preflight

## Scope and execution boundary

This report is a full-data readiness gate for the isolated branch
`research/revisitable-sparse-attention`. It does not report a formal trained
model result. No multi-epoch run, seed matrix, Router, Student Aggregator, or
Test evaluation was started.

The runs used the HPC project `/data2/lyt/WSI-MIL-ReSA-MIL`, base commit
`673d3ef19cf61b14bc86abd2383ecf15dacb6e7f`, the existing seed-1234 patient
split, and UNI2-h 1536-dimensional features. The preflight artifacts are
isolated under `reports/revisitable_sparse_attention/phase2b2_artifacts/`.

Execution provenance note: the runs were launched from that base HEAD with
the Phase 2B.2 changes present in the HPC worktree but not yet committed.
The exact changes used by the runs are now committed and pushed as the final
Phase 2B.2 commit `832a9652e2603e0bf9aba0130d99c308676f068b`. The
`run_metadata.json` files consequently retain the base Git commit
`673d3ef...`; this report records the distinction rather than presenting the
base commit as a complete reproduction point.

## A. Data and Manifest Gate — PASS

The full NSCLC manifest was audited without opening Test HDF5 files. Test
rows were used only for WSI/patient split integrity; Test labels were not
accessed by the dedicated gate.

| Split | WSI | Patients | Labels used in this gate |
|---|---:|---:|---|
| Train | 734 | 670 | 0: 371, 1: 363 |
| Val | 207 | 192 | 0: 111, 1: 96 |
| Test | 112 | 94 | not accessed |

Checks passed:

- Slide IDs are unique (1,053/1,053).
- Patient overlap is zero for Train/Val, Train/Test, and Val/Test.
- Train and Val both contain both classes.
- Feature dimension is 1536 for all split metadata.
- Patient total Patch count equals the sum of its Train/Val WSI Patch counts.
- Test HDF5 access: not performed.
- Test label access in the gate: not performed.

The manifest SHA-256 is
`4407027a847007e843a4d5410edc3cd151952a04ede5a62f367fbc13b4512b23`.
Machine-readable evidence is in
`phase2b2_artifacts/manifest_gate/manifest_gate.json`.

The largest Train bag is:

- Slide: `TCGA-J2-8192-01Z-00-DX1.A784F381-7906-480F-99A1-0B88005953A0`
- Patient: `TCGA-J2-8192`
- Patches: 47,520
- HDF5: `data/external/uni2h_features/TCGA/TCGA-LUAD/TCGA-J2-8192-01Z-00-DX1.A784F381-7906-480F-99A1-0B88005953A0.h5`

## B. Maximum-Bag Dense/ReSA Gate — PASS

The exact 47,520-patch Train bag was loaded without truncation. Dense,
ReSA-10%, and ReSA-25% used the same input and matched shared backbone
initialization. Each model completed Forward, cross-entropy Backward, and an
Adam Optimizer Step.

| Model | Logits | Loss finite | Gradients finite | Scorer update | Peak GPU MiB |
|---|---|---|---|---|---:|
| Dense | [1, 2] | yes | yes | n/a | 2,091.18 |
| ReSA 10% | [1, 2] | yes | yes | both layers | 2,219.41 |
| ReSA 25% | [1, 2] | yes | yes | both layers | 2,384.59 |

ReSA selected 4,753 tokens per head at 10% and 11,881 tokens per head at
25% (including the persistent CLS token). The complete JSON is
`phase2b2_artifacts/max_bag_gate.json`.

## C. GPU Benchmark — PASS

The benchmark used the same 47,520-patch input on one NVIDIA GeForce RTX
3090. It used 10 warm-up and 30 measured runs. End-to-end Forward and
Forward+Backward did not request a trace. Trace profiling was a separate
single forward diagnostic. CUDA Events were synchronized before recording
the timings.

| Model | Forward median / P90 (s) | Forward+Backward median / P90 (s) | Peak Forward MiB | Peak F+B MiB |
|---|---:|---:|---:|---:|
| Dense | 2.145 / 2.181 | 7.831 / 7.885 | 851.83 | 2,105.76 |
| ReSA 10% | 0.051 / 0.067 | 0.164 / 0.187 | 922.53 | 2,235.14 |
| ReSA 25% | 0.154 / 0.169 | 0.582 / 0.597 | 983.89 | 2,397.54 |

Separate trace stage totals (two layers) were:

| Model | QKV (s) | Selection (s) | Attention (s) | Scatter/Projection (s) |
|---|---:|---:|---:|---:|
| Dense | 0.00533 | 0 | 2.08104 | 0.00062 |
| ReSA 10% | 0.00467 | 0.00067 | 0.01766 | 0.00252 |
| ReSA 25% | 0.00460 | 0.00066 | 0.11771 | 0.00081 |

These are mechanism/resource measurements on one maximum Train bag. They do
not establish end-to-end training throughput or classification superiority.
The raw artifact is `phase2b2_artifacts/head_to_head_benchmark.json`.

## D. Formal entry points and configurations

Added independent full-data configurations:

- `configs/experiments/revisitable_sparse_attention/phase2b2_full/phase2b2_full_nsclc_abmil.yaml`
- `configs/experiments/revisitable_sparse_attention/phase2b2_full/phase2b2_full_nsclc_clam_sb.yaml`
- `configs/experiments/revisitable_sparse_attention/phase2b2_full/phase2b2_full_nsclc_dense.yaml`
- `configs/experiments/revisitable_sparse_attention/phase2b2_full/phase2b2_full_nsclc_resa.yaml`

The Dense/ReSA configurations match hidden dimension 256, 8 heads, 2 layers,
MLP ratio 4, dropout 0, Adam, learning rate `1e-4`, and weight decay `1e-5`.
The ReSA formal configuration uses budget 25% and temperature 1.0. The 10%
configuration is reserved for a later ablation and is not mixed into the main
configuration.

Added `scripts/revisitable_sparse_attention/phase2b2_preflight/run_formal.py`
as a single explicit dispatcher for ABMIL, CLAM-SB, Dense Transformer, and
ReSA v0. Existing official ABMIL/CLAM model cores and their original
configuration files were not modified. The isolated trainers now save
optimizer state, history, epoch, best-score state, and support `--resume`.

The HDF5 adapter now filters by Split before converting the label field, so a
Train or Val DataLoader does not load Test labels into its record list. It
still uses the original full manifest and does not open Test HDF5.

## E. Full-data one-epoch rehearsal — PASS

The rehearsal used no `max-train-wsis` or `max-val-wsis` limits and wrote to
new output directories. Both runs used seed 0 and GPU7 (visible as
`cuda:0` inside `CUDA_VISIBLE_DEVICES=7`).

| Model | Train/Val processed | Train loss | Val loss | Val AUROC | Runtime | Peak GPU MiB |
|---|---|---:|---:|---:|---:|---:|
| Dense | 734 / 207 | 0.31793 | 0.19260 | 0.98048 | 3,078.86 s | 2,103.21 |
| ReSA 25% | 734 / 207 | 0.30640 | 0.19168 | 0.98198 | 2,193.51 s | 2,270.30 |

Both outputs contain `checkpoint_best.pt`, epoch checkpoint, validation WSI
and patient predictions, `history.json`, and `run_metadata.json`. ReSA
recorded 734 training batches with finite scorer gradients and parameter
updates in both layers. These one-epoch values are rehearsal diagnostics, not
formal performance claims.

Outputs:

- `phase2b2_artifacts/preflight_dense_seed0/`
- `phase2b2_artifacts/preflight_resa25_seed0/`

## F. Remaining issues and severity

1. **Medium — runtime.** Full one-epoch Dense and ReSA rehearsal took about
   51.3 and 36.6 minutes on the selected RTX 3090. Formal multi-epoch runs
   should be scheduled with resumable checkpoints and monitored time limits.
2. **Medium — benchmark scope.** The head-to-head timing is a maximum-bag
   mechanism benchmark, not a full-dataset throughput benchmark.
3. **Medium — no classification conclusion.** One epoch and one seed are
   only trainability checks. No formal model ranking is supported.
4. **Low — Test remains frozen.** No Test HDF5 or Test labels were used by the
   gate or rehearsal; Test counts were retained only for split integrity.

## Formal-training commands (not executed in Phase 2B.2)

Run one model at a time, with no `--max-*` arguments:

```bash
cd /data2/lyt/WSI-MIL-ReSA-MIL
PYTHONPATH=. .venv/bin/python scripts/revisitable_sparse_attention/phase2b2_preflight/run_formal.py \
  --model abmil --project-root . \
  --config configs/experiments/revisitable_sparse_attention/phase2b2_full/phase2b2_full_nsclc_abmil.yaml \
  --seed 0 --output-dir outputs/revisitable_sparse_attention/phase2b2_formal/abmil_seed0

PYTHONPATH=. .venv/bin/python scripts/revisitable_sparse_attention/phase2b2_preflight/run_formal.py \
  --model clam_sb --project-root . \
  --config configs/experiments/revisitable_sparse_attention/phase2b2_full/phase2b2_full_nsclc_clam_sb.yaml \
  --seed 0 --output-dir outputs/revisitable_sparse_attention/phase2b2_formal/clam_sb_seed0

PYTHONPATH=. .venv/bin/python scripts/revisitable_sparse_attention/phase2b2_preflight/run_formal.py \
  --model dense_transformer --project-root . \
  --config configs/experiments/revisitable_sparse_attention/phase2b2_full/phase2b2_full_nsclc_dense.yaml \
  --seed 0 --output-dir outputs/revisitable_sparse_attention/phase2b2_formal/dense_seed0

PYTHONPATH=. .venv/bin/python scripts/revisitable_sparse_attention/phase2b2_preflight/run_formal.py \
  --model resa_v0 --project-root . \
  --config configs/experiments/revisitable_sparse_attention/phase2b2_full/phase2b2_full_nsclc_resa.yaml \
  --seed 0 --output-dir outputs/revisitable_sparse_attention/phase2b2_formal/resa25_seed0
```

## Final gate

**Phase 2B.2 Full-data Preflight: PASS.** The data, maximum-bag numerical
stability, GPU benchmark, formal configuration, checkpoint-resume plumbing,
and one-epoch full Train/Val rehearsal gates passed. The branch is ready for
formal NSCLC Seed 0 training, subject to the user’s explicit decision to
start it. No formal multi-epoch or multi-seed training was started here.
