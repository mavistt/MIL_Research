# Conditional Evidence Selection — Repository Audit

**Audit date:** 2026-12-02 (Asia/Shanghai)  
**Scope:** local Git baseline and the HPC snapshot used for experiments  
**Research branch:** research/conditional-evidence-selection  
**Base commit:** 9597588 — Add completed baseline comparison reports

## 1. Repository identity and version control

The local working copy is:

C:\Users\a1369\Documents\Codex\2026-11-24\li\work\WSI-MIL-Research

It is the expected repository:

- Remote: https://github.com/mavistt/MIL_Research.git
- Baseline branch before this work: main
- Baseline HEAD before this work: 9597588
- Baseline pre-change status: clean; no tracked or untracked research changes were present
- Research branch created from that verified baseline: research/conditional-evidence-selection

The user-facing HPC directory is:

/data2/lyt/WSI-MIL-Resarch

The spelling Resarch is the actual directory name. It is a copied project tree, not a Git worktree: no .git directory, branch, remote, or commit metadata was found. Therefore the branch/version anchor is maintained in the local Git clone; future HPC execution must use an explicitly named isolated attempt directory and record the local code commit used.

An additional directory, /data2/lyt/MIL_Research_official_refs, contains third-party reference implementations (AttentionDeepMIL, CLAM, DSMIL, and TransMIL) but is also not a Git worktree.

## 2. Dataset and split

The HPC snapshot contains CAMELYON16 processed patch data under:

/data2/lyt/WSI-MIL-Resarch/data/camelyon16/patches_512/

The verified fixed split is:

- Train: 216 WSI
- Validation: 54 WSI
- Test: 129 WSI
- Official train source partition: 270 WSI
- Official test source partition: 129 WSI
- Split file: data/splits/seed1234.csv
- Split seed: 1234
- Split file has 399 data rows plus a header

The data audit reports 399 manifest rows versus the 400-slide CAMELYON16 challenge expectation, with the known missing WSI test_049. There is no train/test overlap and no duplicate WSI ID.

## 3. Feature cache and labels

- Encoder: frozen UNI features
- Feature dimension: 1024
- Feature directory: data/camelyon16/patches_512/features/features_UNI/
- WSI label directory: data/camelyon16/patches_512/labels/
- Coordinate directory: data/camelyon16/patches_512/coords/
- Patch-label directory: data/camelyon16/patches_512/patch_labels/
- Required feature, label, coordinate, and patch-label files: no missing files reported
- Feature manifest coverage: complete; no extra feature WSI and no duplicate candidate paths
- Observed patch count range: 140–44,402
- Mean patch count: 9,066.62
- Median patch count: 7,984
- Feature shape audit: every observed feature has final dimension 1024 and no invalid values
- WSI label versus any-positive patch label mismatches: 0
- Illegal patch-label values: 0
- Data directory size reported by the audit: 13.88 GiB

The existing loader is src/datasets/camelyon16.py. It resolves feature, WSI label, coordinate, and patch-label files by canonical WSI ID, supports memory-mapped NumPy loading, and exposes X, Y, coords, and y_inst. The training collator intentionally consumes only X, Y, and a padding mask.

## 4. Annotation alignment status

No XML, mask, raw SVS, annotation, or mask-named files were found under the HPC project data tree. The repository does contain coordinates and dataset-provided patch labels, and their array/file alignment is internally consistent according to the existing audit. However, this is not sufficient to claim a validated geometric mapping from Feature coordinates to original XML or lesion masks.

Consequences for this phase:

- Do not report XML/Mask-based Lesion Coverage@K or Lesion Hit Rate@K.
- Do not infer lesion geometry from the existence of y_inst alone.
- Patch-label statistics may be reported only as a separately named dataset-provided proxy after the protocol explicitly approves it; they are not substituted for XML/Mask lesion coverage.
- The research report must mark lesion-metric status as unavailable until an external annotation source and coordinate convention are verified.

## 5. Training entry points and evaluation

Main entry points:

- Training: scripts/train.py
- Multi-seed training: scripts/run_seeds.py
- Evaluation: scripts/evaluate.py
- Data audit: scripts/audit_data.py
- Split generation: scripts/make_splits.py
- Smoke tests: scripts/smoke_test.py and scripts/official_smoke_test.py
- Result aggregation: scripts/summarize_results.py

The training configuration uses batch size 1, preserves within-WSI patch order, shuffles only training WSI order, and uses validation AUROC for checkpoint selection in the current Gated-ABMIL configuration. The existing train.py evaluates the test partition after training for baseline reporting; the new selection diagnostic must not use test features, labels, or test metrics for selection or parameter decisions.

## 6. Baseline implementations

| Baseline | Implementation location | Status |
|---|---|---|
| Mean Pooling | src/models/mean_pooling/model.py and src/models/pooling/mean.py | Implemented project control |
| ABMIL | src/models/abmil/model.py | TorchMIL 1.0.2 adapter |
| Gated-ABMIL | src/models/gated_abmil/model.py plus shared TorchMILABMIL adapter | Implemented; frozen Teacher candidate |
| CLAM-SB | src/models/clam_sb/ | Official-core adapter |
| DSMIL | src/models/dsmil/ | Official-core adapter |
| TransMIL | src/models/transmil/ | Official-core adapter with documented PyTorch/Nyström compatibility |

The model registry is src/models/registry.py. The project-wide model contract is a masked forward(x, mask) plus model-specific training/validation loss hooks. No existing baseline core implementation is modified by this research branch.

## 7. Existing Checkpoints and results

The HPC snapshot contains Gated-ABMIL checkpoints at:

- outputs/camelyon16_uni/gated_abmil/seed_0/checkpoint_best.pt
- outputs/camelyon16_uni/gated_abmil/seed_1/checkpoint_best.pt
- outputs/camelyon16_uni/gated_abmil/seed_2/checkpoint_best.pt

The reported Gated-ABMIL three-seed summary is:

| Metric | Mean | Sample Std | n |
|---|---:|---:|---:|
| AUROC | 0.976276 | 0.022678 | 3 |
| AUPRC | 0.973405 | 0.021844 | 3 |
| Accuracy | 0.943152 | 0.016137 | 3 |
| Sensitivity/Recall | 0.870748 | 0.031174 | 3 |
| Specificity | 0.987500 | 0.012500 | 3 |
| F1 | 0.920743 | 0.023130 | 3 |

The three existing validation checkpoint files report validation AUROC 1.0; this is a validation observation, not permission to use test data for selection.

Other existing summaries include:

- ABMIL: AUROC 0.971837 ± 0.014991 over five recorded runs, including historical seed 1234
- Mean Pooling: AUROC 0.542857 ± 0.024531 over three seeds
- CLAM-SB: a three-seed summary file exists, but the project’s own baseline report states that a strict complete formal run was not accepted as the final baseline
- DSMIL and TransMIL: summary files exist, but the project’s own baseline report states that they were not accepted as complete formal multi-seed baselines for that phase

The new conditional-selection results must never be written into the existing outputs/camelyon16_uni/<baseline>/ or logs/<baseline>/ directories.

## 8. Isolation policy for every attempt

Every experiment attempt will have all of the following:

- a unique Git branch or an explicitly recorded branch/commit identity;
- a unique attempt directory under experiments/conditional_evidence_selection/<attempt-id>/;
- a unique HPC execution directory, without writing into the baseline output tree;
- an attempt-local configuration snapshot;
- attempt-local logs, CSV results, figures, timing, and memory records;
- read-only references to the existing Gated-ABMIL Checkpoints;
- a manifest recording code commit, data root, split hash, checkpoint paths, seed, budget list, and whether test data was accessed.

Proposed first attempt ID: m4-m5-diagnostic-smoke-v1. If a later attempt changes implementation or protocol, it receives a new branch and attempt ID; it must not reuse or overwrite this attempt’s artifacts.

## 9. Current gate status

- Repository identity: PASS for the local Git clone; HPC copy is confirmed as a non-Git snapshot
- Baseline pre-change cleanliness: PASS
- Fixed split and feature dimension: PASS
- Gated-ABMIL seed 0/1/2 Checkpoints: PASS
- Existing loader and evaluation entry points: PASS
- XML/Mask lesion mapping: NOT VERIFIED; lesion metrics are blocked
- Selection diagnostic implementation: NOT STARTED at audit time
- Leave-one-out numerical consistency test: NOT STARTED
- 8-WSI smoke test: NOT STARTED
- Full 54-WSI validation: NOT STARTED

This report intentionally does not claim any Static-vs-Dynamic result or support for the research hypotheses before those gated experiments are run.

