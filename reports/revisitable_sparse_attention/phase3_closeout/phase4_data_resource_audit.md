# Phase 4 Data Resource Audit

## 1. Audit scope

This is a read-only inventory of WSI, feature, coordinate, and annotation resources already present on HPC. It does not download WSI, extract features, train a model, alter a split, or open sealed Test payloads. For TLS, the pre-existing aggregate summary metadata contains split counts; Test CSV rows, Test feature tensors, and Test annotation contents were not opened.

Server root inspected: `/data2/lyt`.

The filesystem is close to capacity (approximately 798 GB free in the audit snapshot). No full repository download or cleanup is proposed.

## 2. Available resources

| Resource | Location | WSI / feature status | Coordinates | Independent annotation | Readiness |
|---|---|---:|---|---|---|
| ReSA TCGA-NSCLC | `/data2/lyt/WSI-MIL-ReSA-MIL*` | 1,053 UNI2-h HDF5, 1536-d; already used | Present in feature bags/manifests | No independently validated lesion ROI for this branch | Frozen source task; not a new Phase 4 task |
| ReSA TCGA-RCC | `/data2/lyt/WSI-MIL-ReSA-MIL*` | 894 UNI2-h HDF5, 1536-d; audited/downloaded | Present | No independent lesion ROI for this branch | Candidate classification resource, not preferred evidence task |
| CAMELYON16 references/data | `/data2/lyt/WSI-MIL-ReSA-MIL/data/camelyon16`, `/data2/lyt/MIL_Research_official_refs` | Patch features/labels/coordinates and official reference assets exist | Patch coordinates exist | XML/Mask mapping not verified in this branch | Backup candidate; mapping gate required |
| TLS Detection Starter | `/data2/lyt/TLS_Detection_Starter` | 284 `.pt` feature bags, all `[N,1536]`; H-optimus-1 | 284 coordinate HDF5, `[N,2]`, row-matched | 2,924 Primary + 2,871 Secondary XML instances; masks/boxes present | Strongest Phase 4 candidate |

## 3. TLS Detection Starter audit

The existing project audit reports the following, which was rechecked against the server inventory and sample files:

- 284 WSI-level feature tensors and 284 coordinate HDF5 files.
- Feature tensors are float32 with shape `[N, 1536]`.
- Coordinate arrays are `[N, 2]`; feature and coordinate row counts match.
- Patch counts range approximately from 4,551 to 51,286.
- XML annotations contain 5,795 instances in total: 2,924 Primary TLS and 2,871 Secondary TLS.
- The project’s full audit reports no invalid or out-of-range XML geometry and no incomplete feature payloads.
- Existing split is case-disjoint. The project’s current formal split is `data/splits_v3`; it should be treated as immutable for Phase 4.
- Existing split metadata: 199 Train WSI / 57 Validation WSI / 28 Test WSI, with 102 / 34 / 16 cases respectively. Train/Val/Test case overlap is zero according to the existing audit.
- XML and feature coordinates are in plausible common level-0 ranges in the inspected sample, but a complete patch-rectangle-to-polygon mapping gate is still required before lesion retention numbers are published.

### Important annotation caveats

This dataset is a strong evidence-task candidate, but it is not a drop-in replacement for a WSI-level classifier. The project documentation defines the primary task as detection, type, and count. A pure WSI ABMIL/ReSA model can answer slide-level presence endpoints, but it cannot replace the detector because it discards explicit instance localization and count structure.

There are many very small annotated objects: the existing audit reports approximately 2,861/5,795 objects smaller than one patch and 3,618/5,795 smaller than two patches under the current patch geometry. Therefore Phase 4 must report strict and relaxed overlap definitions and must not collapse “not retained” into “not diagnosed.” Three Train WSI are marked as dense-stress cases and should be reported separately in sensitivity analysis, not silently removed.

## 4. CAMELYON16 audit status

CAMELYON16 assets are present in the server tree, including patch features, patch coordinates, labels/patch-label archives, and official implementation references. However, the current ReSA branch does not have a completed, independently checked XML/Mask-to-feature-coordinate mapping report. It is therefore not valid to use CAMELYON16 selection heatmaps as lesion evidence without another mapping gate.

CAMELYON16 remains useful as a backup because it is a familiar lymph-node metastasis task. It should not be treated as already annotation-ready for the Phase 4 primary endpoint.

## 5. Label and split interpretation

For TLS, the XML-derived labels are independent object annotations with Primary/Secondary type. For the minimal cross-task study, the safe first endpoints are slide-level presence labels (`any Primary`, `any Secondary`) derived from the existing case-disjoint split. The selection policies must not read these annotation labels during patch selection; annotations are post-hoc evaluation only.

No new split should be generated in this closeout. If a future experiment requires a different endpoint, it must be registered as a new split artifact with patient/case-level leakage checks before training.

## 6. Recommendation

Use `TLS_Detection_Starter` for the first Phase 4 mechanism test because it combines frozen 1536-d features, coordinates, and independent XML/Mask resources already on the server. Use CAMELYON16 only after its coordinate-to-lesion mapping is explicitly validated. Do not use the absence of a lesion map in NSCLC as evidence against ReSA; it is a measurement limitation.

## 7. Files and audit boundaries

Relevant existing resources include:

- `TLS_Detection_Starter/docs/DATA_AND_LABEL_AUDIT.md`
- `TLS_Detection_Starter/docs/TRAINING_RUNBOOK.md`
- `TLS_Detection_Starter/docs/ARCHITECTURE_DECISION.md`
- `TLS_Detection_Starter/data/splits_v3/`
- `TLS_Detection_Starter/outputs/prepath/full/features/pt_files/h-optimus-1/`
- `TLS_Detection_Starter/outputs/prepath/full/coords/patches/`
- `TLS_Detection_Starter/data/annotations_labeled/`

The actual feature payloads, WSI files, checkpoints, and sealed Test contents are not part of the GitHub deliverable.

