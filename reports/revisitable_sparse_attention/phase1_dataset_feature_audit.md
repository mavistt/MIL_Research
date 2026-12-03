# ReSA-MIL Phase 1 Dataset and Feature Readiness Audit

## Material Passport

- **ID:** `resa-mil-phase1-dataset-feature-audit-2026-12-02`
- **Type:** Dataset and feature-source readiness audit
- **Status:** COMPLETED — TARGET PAYLOADS DOWNLOADED AND AUDITED
- **Repository:** `mavistt/MIL_Research`
- **Branch:** `research/revisitable-sparse-attention`
- **Audit base:** `origin/main` at `9597588f65e463893d1a43790234fc47a2c43249`
- **Scope:** TCGA-LUAD, TCGA-LUSC, TCGA-KICH, TCGA-KIRC, TCGA-KIRP; UNI2-h and CONCH v1.5 feature indexes
- **Prohibited actions respected:** no training, no WSI download, no baseline/checkpoint modification, no Test-based model development or tuning, no ReSA-MIL implementation; only the five explicitly authorized UNI2-h Cohorts were downloaded

## Executive conclusion

The two proposed tasks are feasible for the target UNI2-h payload. The complete target set contains exactly 1,947 HDF5 files: LUAD 541, LUSC 512, KICH 77, KIRC 519, and KIRP 298. All 1,947 files were downloaded into the independent HPC workspace, matched the remote byte-size manifest, opened successfully as HDF5, and passed finite-value/row-alignment checks on deterministic sampled rows. The CONCH v1.5 index remains a later robustness candidate and was not downloaded.

The earlier failure was an authentication-state problem, not a bad path or an HPC Xet/CDN connectivity failure. The Hugging Face page is publicly viewable and its README says “no login is needed,” but the same page marks the repository as gated and shows that the account has been granted access. Unauthenticated HDF5 requests return `401 GatedRepo`; after the authorized HPC account logged in, the official `hf_hub_download` call succeeded. The complete target payload and metadata/feature-profile audit are now complete. No model training, WSI download, Test-based model selection/metric tuning, or ReSA-MIL implementation was performed.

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

Two smallest candidate files per target Cohort were selected from the remote index, for ten UNI2-h sample files in total. Before authentication, all ten direct requests returned HTTP `401 Unauthorized` with `X-Error-Code: GatedRepo`; no sample returned 403 or 404. After the user completed the authorized Hugging Face browser login on HPC, the official `hf_hub_download` call succeeded for one sample.

`Access to dataset sofieneb/uni2h_features is restricted. You must have access to it and be authenticated to access it.`

Authenticated sample: `TCGA/TCGA-LUAD/TCGA-05-4384-01Z-00-DX1.CA68BF29-BBE3-4C8E-B48B-554431A9EE13.h5` from `sofieneb/uni2h_features`.

- Size: 394,696 bytes; SHA-256 `bdd9a1debb27bb99d000f64f42be5a55b411d3f36dd41e8bb67bf6a87642e94f`.
- HDF5 datasets: `features` `(62, 1536)` float32 and `coords` `(62, 2)` int64.
- Attributes: none observed in this file.
- Features and coordinates finite; feature bag non-empty; coordinate rows aligned with features.

The initial ten-sample diagnostic was intentionally superseded by the full target audit below. The ten files were not used as a substitute for the full audit.

The dataset card declarations were therefore checked against payloads rather than treated as a substitute for them.

### 1.6 Full target download and payload audit

The download used the official `huggingface_hub` snapshot mechanism with the five explicit `TCGA/<Cohort>/*` patterns and a resumable local directory. No CPTAC, WSI, encoder weights, or full repository snapshot was requested.

| Cohort | Files | Indexed bytes (approx.) |
|---|---:|---:|
| TCGA-LUAD | 541 | 42.26 GB |
| TCGA-LUSC | 512 | 41.97 GB |
| TCGA-KICH | 77 | 7.74 GB |
| TCGA-KIRC | 519 | 49.34 GB |
| TCGA-KIRP | 298 | 25.66 GB |
| **Total** | **1,947** | **166.97 GB indexed** |

The post-download audit reported `manifest_rows=1947`, `size_matches=1947`, `h5_open=1947`, `sample_finite=1947`, and `errors=[]`. Every file exposed rank-2 `features` and `coords` datasets with aligned row counts; the feature width was 1536, and deterministic 32-row-per-file samples were finite. The detailed per-file CSV is HPC-only at `/data2/lyt/WSI-MIL-ReSA-MIL/experiments/revisitable_sparse_attention/dataset_feature_audit/reports/full_download_audit/file_integrity.csv`; the compact audit summary and cohort/patient summaries are retained in the repository.

### 1.4 Download failure diagnosis

The ten failed requests used the verified repository ID `sofieneb/uni2h_features` and the exact remote paths recorded in `reports/revisitable_sparse_attention/hdf5_diagnostics/sample_1.json` through `sample_10.json`. Every request had zero redirects and final hostname `huggingface.co`, with `WWW-Authenticate: Bearer` and `X-Error-Code: GatedRepo`. The failure happened at Hugging Face before any redirect to Xet/CDN storage.

On HPC, DNS and TCP 443 connectivity succeeded for `huggingface.co` over IPv4, `cas-server.xethub.hf.co`, and `transfer.xethub.hf.co`. IPv6 addresses were unreachable, but IPv4 connections succeeded. The public `README.md` downloaded successfully through the official `huggingface_hub` client, proving that the HPC network and client path were functional. The minimal fix was to authenticate the already-authorized HF account on HPC; no new dataset permission application was required. The account token is stored only in the HPC user cache and is not included in this repository, report, logs, or Git history.

### 1.5 Independent HPC directory layout

All new activity is isolated under `/data2/lyt/WSI-MIL-ReSA-MIL/`:

```text
dataset_feature_audit/
├── diagnostics/
│   ├── sample_1 ... sample_10/       # unauthenticated diagnostics
│   └── sample_01_after_auth/          # one authenticated sample and inspection
├── manifests/                         # reserved for frozen manifests
├── samples/                           # authenticated sample only
└── reports/                           # integrity and feature-profile summaries
```

The downloaded target payload is at `/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features/`. The old CAMELYON16 project `/data2/lyt/WSI-MIL-Resarch/` was not overwritten. The repository branch contains only code, reports, inventories, and sanitized diagnostic metadata; it does not contain HDF5 payloads or any Token.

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

## 3. Patch counts, feature profile, and split policy

Patch counts below are read from the downloaded HDF5 `features.shape[0]` for all 1,947 files, not inferred from byte size. The feature summary uses 32 deterministic rows per file for a lightweight distribution profile; it is not presented as an exact all-token global feature moment.

| Cohort | WSI | Patients | Patch min | Mean | Median | P90 | P95 | Max | Sampled feature mean / std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KICH | 77 | 77 | 2,893 | 16,071.9 | 16,773 | 22,367 | 23,880 | 26,817 | 0.00370 / 0.4483 |
| KIRC | 519 | 513 | 1,211 | 15,200.7 | 15,677 | 24,006 | 26,042 | 36,544 | 0.00416 / 0.4445 |
| KIRP | 298 | 274 | 514 | 13,767.8 | 13,600 | 23,877 | 26,100 | 43,703 | 0.00258 / 0.4183 |
| LUAD | 541 | 478 | 62 | 12,487.7 | 11,597 | 24,292 | 27,543 | 47,520 | 0.00345 / 0.4148 |
| LUSC | 512 | 478 | 583 | 13,106.3 | 13,020 | 23,931 | 27,210 | 41,530 | 0.00345 / 0.3966 |

This confirms the user’s concern: the classes are not identical in Bag-size profile, and some cohorts have long tails. Therefore the split was not a mechanical WSI-count split. No official split was supplied by the feature repository, so a deterministic patient-level split was generated with seed 1234, approximately 70/20/10, stratified jointly by Cohort/class and patient total Patch-count quartile. All slides of a patient remain in one partition.

| Dataset | Split | Patients | WSI | Total patches |
|---|---|---:|---:|---:|
| NSCLC | train / val / test | 670 / 192 / 94 | 734 / 207 / 112 | 9,388,649 / 2,609,378 / 1,468,273 |
| RCC | train / val / test | 605 / 172 / 87 | 624 / 176 / 94 | 9,223,908 / 2,575,284 / 1,430,315 |

The per-Cohort split table is in `patient_split_summary.csv`; the separate manifests are `tcga_nsclc_patient_manifest.csv` and `tcga_rcc_patient_manifest.csv`. These are data manifests, not model results. Test rows were included in the pre-model data-integrity audit and Bag-size profiling used to document the frozen dataset, but no Test HDF5, label, metric, or output was used for training, model selection, threshold choice, or metric tuning.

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

The five-cohort UNI2-h total is approximately 166.97 GB by remote index, and the completed target directory occupies approximately 156G by `du -sh`. Before download, `/data2/lyt` had about 955G free; after download it had about 799G free. The `quota` command was not installed on HPC, so user quota was not independently reported; filesystem free-space checks were available and remained sufficient.

The UNI2-h card states that the features use CC BY-NC-ND 4.0 and that the underlying UNI2-h weights are for non-commercial academic research, with TCGA/TCIA data-use policies also applying. The CONCH v1.5 card declares CC BY-NC-ND 4.0. License acceptance and institutional data-use compliance must be confirmed before downloading payloads or publishing derived artifacts.

## 6. Deliverables and reproducibility

- Remote-index audit script: `scripts/revisitable_sparse_attention/audit_feature_sources.py`
- Download diagnostic script: `scripts/revisitable_sparse_attention/diagnose_hf_download.py`
- Ten-sample runner: `scripts/revisitable_sparse_attention/run_hf_sample_diagnostics.sh`
- HDF5 sample inspector: `scripts/revisitable_sparse_attention/inspect_hdf5_sample.py`
- Inventory: `reports/revisitable_sparse_attention/feature_inventory.csv`
- Machine-readable index summary: `reports/revisitable_sparse_attention/feature_index_summary.json`
- This report: `reports/revisitable_sparse_attention/phase1_dataset_feature_audit.md`
- Download diagnostics: `reports/revisitable_sparse_attention/hdf5_diagnostics/sample_1.json` through `sample_10.json`
- Authenticated sample inspection: `reports/revisitable_sparse_attention/hdf5_diagnostics/sample_01_after_auth_hdf5_inspection.json`
- Full download integrity: `reports/revisitable_sparse_attention/full_download_audit/audit_summary.json`
- Per-file integrity: HPC-only at `/data2/lyt/WSI-MIL-ReSA-MIL/experiments/revisitable_sparse_attention/dataset_feature_audit/reports/full_download_audit/file_integrity.csv`; intentionally omitted from GitHub because it is a large derived CSV
- Cohort Patch profile: `reports/revisitable_sparse_attention/full_download_audit/cohort_patch_summary.csv`
- Sampled feature profile: `reports/revisitable_sparse_attention/full_download_audit/sampled_feature_summary.csv`
- Patient-level split summary: `reports/revisitable_sparse_attention/patient_split_summary.csv`
- Patient-level manifests: `reports/revisitable_sparse_attention/tcga_nsclc_patient_manifest.csv` and `tcga_rcc_patient_manifest.csv`

The audit script follows Hugging Face tree pagination, counts only `.h5` files, parses provisional Patient IDs from filenames, and records remote byte sizes. The downloaded-cohort audit opens every target HDF5, checks sizes/shapes/alignment, and samples finite feature values. The download and audit scripts are restricted to the five explicit target Cohorts; no data payload is committed to GitHub.

## 7. Answers to the required questions

1. **Can TCGA-NSCLC be used?** Yes for the data-readiness phase: all 1,053 target files are present, byte-matched, HDF5-readable, and represented in a leakage-controlled patient manifest.
2. **Can TCGA-RCC be used?** Yes for the same reason: all 894 target files passed the same audit and have a separate patient-level manifest.
3. **Is UNI2-h reliable?** The target payload is now **full-set structurally audited**: 1,947/1,947 files matched remote sizes, opened, exposed the expected 1536-dimensional feature arrays with aligned coordinates, and passed deterministic finite-value samples. This is not a guarantee of biological validity or absence of every possible silent corruption, but it is sufficient for the next data-loader gate.
4. **Can a leakage-free split be built?** Yes, provided the split is generated from the parsed/verified Patient ID and all slides from a patient remain in one partition. The repeated-slide audit demonstrates why slide-level random splitting is invalid.
5. **Can the current code handle 1536-dimensional features?** The generic ABMIL/Mean/CLAM/DSMIL constructors can be configured for 1536, but the current HDF5 loader is absent, configs and audit utilities are 1024-based, and TransMIL is explicitly 1024/two-class. It is not plug-and-play.
6. **Must features be extracted locally?** Not necessarily. The public repositories may avoid encoder extraction, but authenticated access and HDF5 payload validation are prerequisites. Re-extraction should be a fallback, not the first choice.
7. **What is the next best operation?** Freeze the downloaded data snapshot and manifests, then add an isolated HDF5 loader plus loader unit tests and a 1536-dimensional baseline configuration. Only after loader tests pass should ReSA-MIL v0 or training begin.

## Go / No-Go for Phase 2

**Go for the next data-engineering gate; No-Go for model experiments.** The complete target payload, integrity audit, feature profile, and patient-level split manifests are complete. Do not start training or develop the ReSA-MIL architecture until the independent HDF5 loader and its tests pass.
