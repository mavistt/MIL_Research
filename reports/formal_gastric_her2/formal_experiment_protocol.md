# Gastric HER2 ReSA Attention-Hybrid Selection

## Scope

This formal experiment is isolated in the worktree `/data2/lyt/gastric-her2-resa-attention-hybrid` on branch `experiments/gastric-her2-resa-attention-hybrid`, based on architecture commit `707a11d`. Historical V0/V1/V2 branches and the source NAS data are not modified.

The task is the PathBench Gastric HER2 IHC binary classification task. Features are the verified local UNI2 tensors (`1536` dimensions) copied only for the manifest cases. The manifest contains 675 slides/cases, with patient-level splitting and no cross-split patient leakage.

## Models and fixed protocol

The eight models are `ABMIL`, `CLAM-SB`, `Dense Transformer`, `ReSA V0`, `A1`, `A2`, `A3`, and `A4`; each runs seeds `42` and `123`. Transformer models use 2 layers, 8 heads, hidden dimension 256, and 25% budget. A1 is Linear scorer plus 50% Top-K/50% random, A2 is CLS-attention scorer plus 100% Top-K, A3 is CLS-attention plus 50% Top-K/50% random, and A4 is 100% random. All models use the same feature files, split manifest, batch size one, AdamW learning rate `1e-4`, weight decay `1e-5`, maximum 40 epochs, and validation patience 8.

The training process never reads test labels. The best checkpoint is selected by validation AUROC; the binary threshold is selected on the corresponding best validation predictions by validation balanced accuracy. Test predictions are generated once after all completed runs have checkpoints.

## Data split

Split seed is `20261210`, with patient-level approximately 70/10/20 stratification by cohort and numeric task label. The task CSV numeric mapping is preserved (`0 -> 0`, `1 -> 1`) because the PathBench task JSON defines the two classes numerically and no safe biological relabeling was inferred.

## Resource policy

GPU jobs are process-isolated and use only currently available gaps. No existing process is killed or modified. Each run has a separate log directory and checkpoint directory. Feature tensors, checkpoints, and large intermediate files remain outside ordinary Git tracking.

## Gate evidence

Before formal launch, all 33 architecture/hybrid tests passed, all 675 local feature tensors passed shape/finite-value validation, and real P95 (`24,930`) and maximum (`38,573`) bags passed GPU forward/backward preflight for A1–A4, Dense, and V0 without truncation or OOM. A2/A3 traces showed sparse selected attention shapes rather than full `N x N` execution.
