# BCNB-HER2 + CONCH v1

This directory contains the auditable metadata and locked manifests for the
BCNB-HER2 experiment. The raw CONCH CSV features, source clinical workbook,
source split JSON files, outputs, and logs are intentionally ignored by Git.

## Provenance

- Feature source: `WinstonHu/LoC-Path-Data`, `features/conch_v1/bcnb_csv/**`.
- Feature extractor: CONCH v1. The usage terms and required citations are in
  the downloaded `DATA_TERMS.md` and are not superseded by this repository.
- Labels: official BCNB clinical table `preprocessed-type-0.xlsx`, using
  `is_her2_negative`; model label is `1 - is_her2_negative`.
- Splits: official BALNMP type-0 WSI membership JSONs. Their embedded JSON
  labels are not used because their distribution does not match the HER2
  clinical target.

## Locked audits

- `manifest_audit.json`: label, split, source-hash, and coverage audit.
- `feature_audit.json`: all 1058 CSVs, 512-D shape, finite values, patch
  coordinate parsing, duplicate checks, and HF SHA-256 checks.
- `smoke_test.json`: real maximum-bag forward, backward, and optimizer-step
  smoke test for ReSA v0, official ABMIL, and official CLAM-SB.

Training uses only the `train` and `val` rows in the manifest. Test rows are
held out and are not loaded by the stage-1 training scripts.
