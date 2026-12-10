#!/usr/bin/env python3
"""Audit the approved Gastric HER2 task and create a patient-level manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.revisitable_sparse_attention.acquire_pathbench_gastric_her2 import (  # noqa: E402
    COHORTS,
    cross_check_feature_xlsx,
    make_records,
)


SPLIT_SEED = 20261210
SPLITS = ("train", "val", "test")


def _xlsx_audit(xlsx_path: Path) -> dict[str, object]:
    import openpyxl

    workbook = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    sheet = workbook["feature status"]
    rows = list(sheet.iter_rows(values_only=True))
    header = [str(value).strip() if value is not None else "" for value in rows[2]]
    result = {}
    for row in rows[3:]:
        if not row or row[0] is None or str(row[0]).strip() not in COHORTS:
            continue
        values = {header[i]: row[i] for i in range(min(len(header), len(row)))}
        result[str(row[0]).strip()] = values
    return result


def _stratified_patient_split(records, seed: int) -> dict[str, str]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for record in records:
        groups[(record.cohort, record.numeric_label)].append(record.patient_id)
    rng = random.Random(seed)
    assignments: dict[str, str] = {}
    for key, values in sorted(groups.items()):
        patients = sorted(set(values))
        rng.shuffle(patients)
        n = len(patients)
        n_train = max(1, round(n * 0.70))
        n_val = max(1, round(n * 0.10)) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_val = max(1, n - n_train - 1)
        n_test = n - n_train - n_val
        if n >= 3 and n_test < 1:
            n_test = 1
            n_train = n - n_val - n_test
        for patient in patients[:n_train]:
            assignments[patient] = "train"
        for patient in patients[n_train:n_train + n_val]:
            assignments[patient] = "val"
        for patient in patients[n_train + n_val:]:
            assignments[patient] = "test"
    return assignments


def _audit_records(records, xlsx_info: dict[str, object]) -> dict[str, object]:
    errors = [record for record in records if record.matching_status != "matched"]
    patient_labels: dict[str, set[str]] = defaultdict(set)
    for record in records:
        patient_labels[record.patient_id].add(record.numeric_label)
    inconsistent_patients = {patient: sorted(labels) for patient, labels in patient_labels.items() if len(labels) > 1}
    duplicate_slides = [key for key, count in Counter((r.cohort, r.slide_id) for r in records).items() if count > 1]
    return {
        "task": "IHC-HER-2",
        "cohorts": sorted(COHORTS),
        "excluded_cohorts": ["Zhefuyi-GC"],
        "records": len(records),
        "matched_records": len(records) - len(errors),
        "matching_errors": [{"cohort": r.cohort, "slide_id": r.slide_id, "status": r.matching_status, "error": r.error} for r in errors],
        "cohort_counts": {cohort: Counter(r.numeric_label for r in records if r.cohort == cohort) for cohort in COHORTS},
        "duplicate_slide_keys": [list(key) for key in duplicate_slides],
        "duplicate_patient_count": len(records) - len(set(r.patient_id for r in records)),
        "inconsistent_patient_labels": inconsistent_patients,
        "label_definition": "Preserve the task CSV numeric class exactly: class 0 -> 0, class 1 -> 1. No biological remapping is inferred.",
        "feature_registry": xlsx_info,
        "foundation_model_evidence": "The task mapping and feature_path.xlsx registry point to the cohort-specific pt_files/uni2 roots; local tensor validation must confirm finite [N,1536] tensors. The .pt payload itself is not self-describing.",
    }


def _write_manifest(path: Path, records, assignments: dict[str, str], local_root: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "Task", "Cohort", "Patient ID", "Case ID", "Slide ID", "Original class label", "Numeric label",
        "Split", "Split Seed", "Feature Source", "Feature Relative Path", "Coordinate Source",
        "Coordinate Relative Path", "Foundation Model", "Feature Dimension", "Feature Shape", "Patch Count",
        "Label Definition", "Matching Status",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for record in records:
            feature_name = record.feature_src.name if record.feature_src else ""
            feature_relative = f"features/{record.cohort}/{feature_name}" if feature_name else ""
            coord_name = f"{record.feature_src.stem}.npy" if record.feature_src else ""
            coord_relative = f"coords/{record.cohort}/{coord_name}" if coord_name else ""
            row = {
                "Task": record.task,
                "Cohort": record.cohort,
                "Patient ID": record.patient_id,
                "Case ID": record.case_id,
                "Slide ID": record.slide_id,
                "Original class label": record.original_class,
                "Numeric label": record.numeric_label,
                "Split": assignments.get(record.patient_id, "UNASSIGNED"),
                "Split Seed": SPLIT_SEED,
                "Feature Source": str(record.feature_src or ""),
                "Feature Relative Path": feature_relative,
                "Coordinate Source": str(record.patch_src or ""),
                "Coordinate Relative Path": coord_relative,
                "Foundation Model": "UNI2",
                "Feature Dimension": "1536",
                "Feature Shape": "PENDING_LOCAL_VALIDATION",
                "Patch Count": "PENDING_LOCAL_VALIDATION",
                "Label Definition": "PathBench task CSV numeric class; no remap",
                "Matching Status": record.matching_status,
            }
            writer.writerow(row)


def _validate_local(manifest_path: Path, local_root: Path, output_path: Path) -> None:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    results = []
    failures = []
    for index, row in enumerate(rows, 1):
        path = local_root / row["Feature Relative Path"]
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            tensor = payload if isinstance(payload, torch.Tensor) else next(value for value in payload.values() if isinstance(value, torch.Tensor))
            if tensor.ndim != 2 or tensor.shape[1] != 1536 or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"shape={tuple(tensor.shape)} finite={bool(torch.isfinite(tensor).all())}")
            row["Feature Shape"] = str(list(tensor.shape))
            row["Patch Count"] = str(int(tensor.shape[0]))
            results.append({"cohort": row["Cohort"], "slide_id": row["Slide ID"], "shape": list(tensor.shape), "bytes": path.stat().st_size})
        except Exception as exc:
            failures.append({"row": index, "path": str(path), "error": f"{type(exc).__name__}: {exc}"})
        if index % 25 == 0 or index == len(rows):
            print(f"validated {index}/{len(rows)}", flush=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    output_path.write_text(json.dumps({"manifest_rows": len(rows), "validated": len(results), "failures": failures, "dimension": 1536, "all_finite": not failures}, indent=2), encoding="utf-8")
    if failures:
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=Path("/jhcnas7/Pathology/PathTasks/feature_path.xlsx"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--validate-local", type=Path, default=None)
    parser.add_argument("--validation-output", type=Path, default=None)
    args = parser.parse_args()
    records, xlsx_status = make_records(args.xlsx)
    audit = _audit_records(records, xlsx_status)
    audit["split_seed"] = SPLIT_SEED
    audit["split_ratios_target"] = {"train": 0.70, "val": 0.10, "test": 0.20}
    if audit["matching_errors"] or audit["duplicate_slide_keys"] or audit["inconsistent_patient_labels"]:
        raise SystemExit(json.dumps(audit, indent=2))
    assignments = _stratified_patient_split(records, SPLIT_SEED)
    _write_manifest(args.manifest, records, assignments)
    split_summary = Counter((row["Cohort"], row["Numeric label"], row["Split"]) for row in csv.DictReader(args.manifest.open(encoding="utf-8")))
    audit["split_counts"] = {"|".join(key): count for key, count in sorted(split_summary.items())}
    audit["patient_count"] = len(assignments)
    audit["manifest"] = str(args.manifest)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2, default=lambda value: dict(value)), encoding="utf-8")
    if args.validate_local:
        if args.validation_output is None:
            raise ValueError("--validation-output is required with --validate-local")
        _validate_local(args.manifest, args.validate_local, args.validation_output)
    print(json.dumps({"records": len(records), "patients": len(assignments), "split_counts": audit["split_counts"]}, indent=2))


if __name__ == "__main__":
    main()
