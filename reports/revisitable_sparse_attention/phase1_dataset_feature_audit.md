# ReSA-MIL Phase 1 Dataset and Feature Readiness Audit

## Material Passport

- **ID:** `resa-mil-phase1-dataset-feature-audit-2026-12-02`
- **Type:** Dataset and feature-source readiness audit
- **Status:** COMPLETED WITH ACCESS LIMITATION
- **Repository:** `mavistt/MIL_Research`
- **Branch:** `research/revisitable-sparse-attention`
- **Audit base:** `origin/main` at `9597588f65e463893d1a43790234fc47a2c43249`
- **Scope:** TCGA-LUAD, TCGA-LUSC, TCGA-KICH, TCGA-KIRC, TCGA-KIRP; UNI2-h and CONCH v1.5 feature indexes
- **Prohibited actions respected:** no training, no WSI download, no complete feature download, no baseline/checkpoint/split modification, no Test use, no ReSA-MIL implementation

## Executive conclusion

The two proposed tasks are feasible at the **remote-index level**. The UNI2-h index contains the expected target Cohort counts: LUAD 541, LUSC 512, KICH 77, KIRC 519, and KIRP 298. The CONCH v1.5 index has the same target counts. Both sources use one HDF5 file per slide and expose a filename structure from which the TCGA patient barcode can be provisionally parsed.

The audit cannot yet certify HDF5 payload integrity or Patch-count distributions. The repository tree is readable, but direct HDF5 access is gated by Hugging Face and returned an authentication/terms-access error. Therefore this report does **not** claim that any HDF5 bag opens, has the advertised shape, contains valid finite values, has non-empty features, or has valid coordinates. Those checks must be the first follow-up after the user accepts the dataset terms and supplies an authenticated read path.

## 1. Feature source audit

### 1.1 UNI2-h

Source: [sofieneb/uni2h_features](https://huggingface.co/datasets/sofieneb/uni2h_features)

The dataset card declares UNI2-h embeddings extracted with TRIDENT, 1536 dimensions, 256 x 256 patches at 20X, no overlap, and one `.h5` file per WSI. It declares `features` with shape `(N, 1536)` and `coords` with shape `(N, 2)`, with extraction metadata stored as HDF5 attributes. The card also states that labels are not included and that features are per slide rather than per patient.

Remote tree audit performed on 2026-12-02:

| Cohort | Indexed HDF5 files | Expected in plan | Result |
|---|---:|---:|---|
| TCGA-LUAD | 541 | 541 | match |
| TCGA-LUSC | 512 | 512 | match |
| TCGA-KICH | 77 | 77 | match |
| TCGA-KIRC | 519 | 519 | match |
| TCGA-KIRP | 298 | 298 | match |

The full remote index returned 11,803 HDF5 files: 9,882 under `TCGA/` and 1,921 under `CPTAC/`. The current README text says 9,838 TCGA slides and 11,759 total slides, while the remote tree contains an additional `TCGA-RCC` group with 44 files. This discrepancy does not change any of the five target counts, but it must be resolved before quoting a global dataset total.

The file naming pattern is consistent with the card, for example:

`TCGA/TCGA-LUAD/TCGA-05-4384-01Z-00-DX1.<uuid>.h5`

### 1.2 CONCH v1.5

Source: [sofieneb/conch_v15_features](https://huggingface.co/datasets/sofieneb/conch_v15_features)

The dataset card declares CONCH v1.5 embeddings, 768 dimensions, 512 x 512 patches at 20X, no overlap, one `.h5` per WSI, `features` shape `(N, 768)`, and `coords` shape `(N, 2)`. Its declared license is CC BY-NC-ND 4.0. The remote tree audit found 11,804 HDF5 files. The target Cohort counts are identical to UNI2-h. The index total is one file larger than the current card’s stated 11,760 slides, so the same type of release-version discrepancy exists.

This source is suitable as a later encoder-robustness candidate, but it is not interchangeable with UNI2-h: both feature dimension and patch grid differ.

### 1.3 HDF5 sample audit status

Two smallest candidate files per target Cohort were selected from the remote index, for ten UNI2-h sample files in total. Direct download of every selected sample was attempted. Hugging Face returned:

`Access to dataset sofieneb/uni2h_features is restricted. You must have access to it and be authenticated to access it.`

Downloaded HDF5 payloads: **0**. Consequently the following remain **not audited**:

- HDF5 open/readability and corruption;
- actual dataset keys and dtypes;
- actual feature and coordinate shapes;
- HDF5 attributes;
- Patch counts;
- NaN/Inf values;
- empty bags;
- coordinate-to-feature row alignment.

The dataset card declarations are source metadata, not a substitute for these payload checks.

## 2. Label and Patient ID audit

The feature cards explicitly state that labels are not bundled with the HDF5 files. For the proposed tasks, the provisional slide-level label is the TCGA project/Cohort:

- NSCLC: `TCGA-LUAD` -> `LUAD`, `TCGA-LUSC` -> `LUSC`;
- RCC: `TCGA-KICH` -> `KICH`, `TCGA-KIRC` -> `KIRC`, `TCGA-KIRP` -> `KIRP`.

This is a project-derived classification label, not a patch-level annotation and not an independent pathology read. It must be documented as such in any later experiment.

The [GDC TCGA Barcode documentation](https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/) describes the participant barcode as part of biospecimen identifiers. The feature card also demonstrates taking the first 12 characters of a TCGA slide filename as the case identifier. The audit applied the pattern `TCGA-XX-XXXX` to the full slide filename, after removing the HDF5 suffix. All 3,894 target inventory rows produced a non-empty provisional Patient ID.

Five representative Case IDs were queried from the public [GDC Cases API](https://api.gdc.cancer.gov/cases):

| Parsed Case ID | GDC project returned | Expected Cohort | Result |
|---|---|---|---|
| TCGA-05-4384 | TCGA-LUAD | LUAD | match |
| TCGA-18-3406 | TCGA-LUSC | LUSC | match |
| TCGA-KN-8432 | TCGA-KICH | KICH | match |
| TCGA-A3-A8CQ | TCGA-KIRC | KIRC | match |
| TCGA-A4-7288 | TCGA-KIRP | KIRP | match |

### 2.1 Patient multiplicity

Counts below are from the remote filename inventory, not from HDF5 contents:

| Cohort | Slides | Unique provisional patients | Patients with multiple slides | Maximum slides per patient |
|---|---:|---:|---:|---:|
| LUAD | 541 | 478 | 21 | 10 |
| LUSC | 512 | 478 | 10 | 9 |
| KICH | 77 | 77 | 0 | 1 |
| KIRC | 519 | 513 | 5 | 3 |
| KIRP | 298 | 274 | 11 | 9 |

No shared provisional Patient ID was observed between LUAD and LUSC, or between any two of KICH/KIRC/KIRP. This does not remove the need for patient-level splitting: within-cohort repeated slides are present, and a future split must group by Patient ID before stratification.

## 3. Patch-count readiness

No valid full or sample Patch-count distribution can be reported. Remote file byte size is not a Patch count and was not used as a proxy. The requested mean, median, P50, P90, P95, and maximum therefore remain **pending authenticated HDF5 access**.

The inventory records one row per remote HDF5 file and preserves the remote byte size only as an index-level download-cost field. It does not label that byte size as a Patch count.

## 4. Compatibility with MIL_Research

The current main branch is CAMELYON16-specific in its data adapter:

- `src/datasets/camelyon16.py:56-60` fixes the `patches_512` NPY directory layout;
- `src/datasets/camelyon16.py:99-101` resolves `.npy` feature and coordinate files;
- `src/datasets/camelyon16.py:140-161` pads variable-length bags and infers the feature dimension from the loaded tensor, so the padding logic itself is dimension-agnostic;
- the current collate path does not preserve coordinates in its returned batch, so an HDF5 adapter for ReSA-MIL must carry coordinates explicitly.

Model compatibility is mixed:

- ABMIL, Mean Pooling, CLAM-SB, and DSMIL receive `input_dim` from configuration or constructor arguments and are structurally suitable for a later 1536-dimensional adapter;
- the existing experiment YAML files use `input_dim: 1024` and must not be silently reused for UNI2-h;
- `scripts/audit_data.py:83` hard-codes a 1024-dimensional audit check;
- the current TransMIL adapter rejects any dimension other than 1024 and assumes two classes (`src/models/transmil/model.py:16-17`), so it is not directly compatible with 1536-dimensional three-class RCC;
- no HDF5 dataset adapter is present in `src/datasets`, and `h5py` is not listed in `requirements.txt`.

Conclusion: the existing generic MIL model interfaces are reusable, but the current dataset adapter, configs, audit script, and TransMIL path are not directly ready. No baseline code was modified in this phase.

## 5. Download cost and licensing

The remote index reports the following target-cohort aggregate HDF5 byte sizes for UNI2-h:

| Cohort | Approximate indexed bytes |
|---|---:|
| LUAD | 42.26 GB |
| LUSC | 41.97 GB |
| KICH | 7.74 GB |
| KIRC | 49.34 GB |
| KIRP | 25.66 GB |

The five-cohort UNI2-h total is approximately 166.97 GB before filesystem overhead. This is an index-based estimate and not a download performed by this audit.

The UNI2-h card states that the features use CC BY-NC-ND 4.0 and that the underlying UNI2-h weights are for non-commercial academic research, with TCGA/TCIA data-use policies also applying. The CONCH v1.5 card declares CC BY-NC-ND 4.0. License acceptance and institutional data-use compliance must be confirmed before downloading payloads or publishing derived artifacts.

## 6. Deliverables and reproducibility

- Remote-index audit script: `scripts/revisitable_sparse_attention/audit_feature_sources.py`
- Inventory: `reports/revisitable_sparse_attention/feature_inventory.csv`
- Machine-readable index summary: `reports/revisitable_sparse_attention/feature_index_summary.json`
- This report: `reports/revisitable_sparse_attention/phase1_dataset_feature_audit.md`

The audit script follows Hugging Face tree pagination, counts only `.h5` files, parses provisional Patient IDs from filenames, and deliberately leaves Patch count blank until HDF5 payload access is available. It does not download complete cohorts.

## 7. Answers to the required questions

1. **Can TCGA-NSCLC be used?** Yes at the index and label-design level. LUAD/LUSC counts match the plan, GDC project mapping is confirmed for representative cases, and patient-level grouping is required. HDF5 payload validation is still pending.
2. **Can TCGA-RCC be used?** Yes at the same provisional level. KICH/KIRC/KIRP counts match the plan and repeated patients are present. HDF5 payload validation and a patient-level split manifest are still pending.
3. **Is UNI2-h reliable?** It is a credible and well-described public feature source, but this audit cannot yet certify the actual HDF5 payloads because access is gated. Treat it as **conditionally ready, not yet payload-validated**.
4. **Can a leakage-free split be built?** Yes, provided the split is generated from the parsed/verified Patient ID and all slides from a patient remain in one partition. The repeated-slide audit demonstrates why slide-level random splitting is invalid.
5. **Can the current code handle 1536-dimensional features?** The generic ABMIL/Mean/CLAM/DSMIL constructors can be configured for 1536, but the current HDF5 loader is absent, configs and audit utilities are 1024-based, and TransMIL is explicitly 1024/two-class. It is not plug-and-play.
6. **Must features be extracted locally?** Not necessarily. The public repositories may avoid encoder extraction, but authenticated access and HDF5 payload validation are prerequisites. Re-extraction should be a fallback, not the first choice.
7. **What is the next best operation?** Obtain accepted/authenticated access, download only the ten selected sample HDF5 files, run structural/finite-value/coordinate checks, then freeze a patient-level manifest for the two primary tasks. Only after that should an independent HDF5 adapter and a 1536-dimensional baseline configuration be added on this branch.

## Go / No-Go for Phase 2

**No-Go for model experiments yet.** The remote inventory and provisional label mapping are promising, but the missing HDF5 payload audit is a hard data-readiness gate. Do not start training, do not create a split, and do not develop ReSA-MIL until the sample HDF5 checks pass and the patient-level manifest is frozen.
