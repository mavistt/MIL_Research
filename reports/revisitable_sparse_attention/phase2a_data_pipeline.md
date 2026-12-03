# ReSA-MIL Phase 2A: Data Pipeline Engineering

## Scope and isolation

This phase validates the independent UNI2-h HDF5 data pipeline for the ReSA-MIL
branch only. It does not modify CAMELYON16 baselines, frozen features,
checkpoints, patient splits, or the conditional-evidence branches. It does not
train a model, run an optimizer step, download CONCH/WSI/weights, or implement
ReSA-MIL.

The model-development checks used only frozen Train and Val records. No Test
HDF5 was opened; `test_records_used = 0` in the real-data smoke output. Test
records remain present only for the pre-existing integrity and bag-size audit.

## Documentation and audit corrections

- UNI2-h payload status is now documented as complete for the target cohorts:
  NSCLC 1053 files and RCC 894 files, 1947 total.
- CONCH v1.5 remains index-only; no CONCH payload was downloaded.
- CPTAC, original WSI, and encoder weights were not downloaded.
- Labels are derived from TCGA cohort membership, not independent pathology
  annotations.
- The full `file_integrity.csv` remains HPC-only at
  `experiments/revisitable_sparse_attention/dataset_feature_audit/reports/full_download_audit/file_integrity.csv`.
- The Phase 1 report now distinguishes the pre-download index snapshot from
  the completed target-payload audit.

## Frozen manifest gate

The existing patient manifests were validated without regeneration:

| Task | Rows | Cohorts | Feature dimension | Patient leakage | Patch checks |
|---|---:|---|---:|---|---|
| TCGA-NSCLC | 1053 | LUAD 541, LUSC 512 | 1536 | PASS | PASS |
| TCGA-RCC | 894 | KICH 77, KIRC 519, KIRP 298 | 1536 | PASS | PASS |

Slide IDs are unique within each task. Patient IDs do not cross Train/Val/Test.
For every patient, the recorded total Patch count is constant and equals the
sum of that patient's WSI Patch counts. The detailed gate is recorded in
`phase2a_manifest_validation.md`.

## Adapter and audit implementation

The independent adapter is under `src/datasets/revisitable_sparse_attention/`:

- `Uni2HHDF5Bags` reads one HDF5 on demand and closes the handle per item,
  avoiding unsafe shared handles across DataLoader workers.
- Features are returned as float32; coordinates, labels, task/cohort, Slide ID,
  Patient ID, and Split are retained.
- `collate_uni2h` pads variable-length bags and emits a boolean valid-patch mask.
- Runtime checks reject missing datasets, wrong rank, wrong dimensions, empty
  bags, row-count mismatch, and non-finite values.

The downloaded-cohort audit now treats remote-size mismatch and feature-shape
mismatch as hard errors and exposes a `passed` status. It does not rescan all
feature values; the existing sampled finite-value gate remains in use.

## Tests

- Synthetic UNI2-h HDF5 tests: **8 passed**.
- Full repository test suite with the required project-root `PYTHONPATH`: **27
  passed, 2 warnings**. The warnings are an existing `distutils` deprecation
  and a PyTorch `addcmul_` deprecation in the existing TransMIL optimizer test.
- The same full suite without `PYTHONPATH=.` fails at import collection because
  the repository's `pytest.ini` does not add the project root; this is an
  invocation issue, not a code failure.

## Real-data loader and forward smoke

The isolated script `scripts/revisitable_sparse_attention/phase2a_forward_smoke.py`
selected the smallest and largest Train/Val bag in each cohort. It covered all
five cohorts and bag sizes from 88 to 47,520 patches for NSCLC and 514 to
43,703 patches for RCC. Both single-worker and two-worker DataLoader reads
passed for every selected item.

The real-data output is saved in
`phase2a_forward_smoke.json`. The result was:

- NSCLC: Mean Pooling and TorchMIL ABMIL output shape `[1, 2]`.
- RCC: Mean Pooling and TorchMIL ABMIL output shape `[1, 3]`.
- All checked tensors were finite.
- No optimizer, training, or checkpoint operation was performed.
- Elapsed smoke time: about 105.9 seconds on HPC.

The multiclass checks use isolated smoke adapters under
`src/models/revisitable_sparse_attention/`. They reuse the existing Mean
Pooling and TorchMIL ABMIL pooling/attention implementations and widen only an
untrained classifier head for output-shape compatibility. Existing baseline
model files and their default binary behavior were not changed.

## Engineering interpretation

The branch has passed the data-readiness gate for standard MIL development:
the frozen manifests are consistent, the adapter handles variable-length bags,
multi-worker access works on representative real files, and both target tasks
can execute finite 1536-dimensional forward passes. This is a pipeline and
compatibility result, not a performance result and not evidence for the ReSA-MIL
research hypothesis.

Remaining risks for the next phase are memory and throughput on the largest
bags, and the fact that cohort-derived labels are not independent lesion-level
pathology annotations. The next phase should benchmark standard baselines on
the frozen patient-level Train/Val/Test splits, with Test held out from model
selection and tuning, before implementing any sparse-attention architecture.
