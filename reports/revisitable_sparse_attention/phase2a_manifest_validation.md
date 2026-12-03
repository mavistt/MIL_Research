# Phase 2A Manifest Validation Report

- Scope: frozen UNI2-h NSCLC/RCC patient manifests
- HDF5 access: not performed by this validator; this is a metadata-only gate
- Test usage: no Test HDF5 was opened for model development
- Label authority: TCGA Cohort-derived labels, not independent pathology labels

| Task | Rows | Cohorts | Feature dimension | Positive patch-count check | Patient leakage |
|---|---:|---|---|---|---|
| NSCLC | 1053 | LUAD/LUSC | 1536 | PASS | PASS |
| RCC | 894 | KICH/KIRC/KIRP | 1536 | PASS | PASS |

## Checks

Status: **PASS**

- NSCLC: 1053 rows; LUAD 541 and LUSC 512.
- RCC: 894 rows; KICH 77, KIRC 519, KIRP 298.
- Slide IDs are unique within each task.
- Patient IDs do not cross Train/Val/Test.
- All feature dimensions are 1536 and all Patch counts are positive.
- Patient total Patch count is constant per patient and equals the sum of slide Patch counts.
