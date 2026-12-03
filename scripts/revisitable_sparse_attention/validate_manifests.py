#!/usr/bin/env python3
"""Validate frozen UNI2-h patient manifests without opening Test HDF5 files."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


EXPECTED = {
    "NSCLC": {"TCGA-LUAD": (541, 0), "TCGA-LUSC": (512, 1)},
    "RCC": {"TCGA-KICH": (77, 0), "TCGA-KIRC": (519, 1), "TCGA-KIRP": (298, 2)},
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate_task(task: str, rows: list[dict[str, str]]) -> list[str]:
    errors: list[str] = []
    expected_total = sum(item[0] for item in EXPECTED[task].values())
    if len(rows) != expected_total:
        errors.append(f"{task}: row count {len(rows)} != {expected_total}")
    if len({row["Slide ID"] for row in rows}) != len(rows):
        errors.append(f"{task}: duplicate Slide ID")
    for cohort, (expected_count, expected_label) in EXPECTED[task].items():
        selected = [row for row in rows if row["Cohort"] == cohort]
        if len(selected) != expected_count:
            errors.append(f"{cohort}: row count {len(selected)} != {expected_count}")
        labels = {int(row["Numeric label"]) for row in selected}
        if labels != {expected_label}:
            errors.append(f"{cohort}: labels {sorted(labels)} != [{expected_label}]")
    if {row["Task"] for row in rows} != {task}:
        errors.append(f"{task}: unexpected Task values")
    if any(int(row["Feature dimension"]) != 1536 for row in rows):
        errors.append(f"{task}: Feature dimension is not uniformly 1536")
    if any(int(row["Patch count"]) <= 0 for row in rows):
        errors.append(f"{task}: non-positive Patch count")
    split_by_patient: dict[str, set[str]] = defaultdict(set)
    patient_totals: dict[str, set[int]] = defaultdict(set)
    patient_patch_sum: dict[str, int] = defaultdict(int)
    for row in rows:
        patient = row["Patient ID"]
        split_by_patient[patient].add(row["Split"])
        patient_totals[patient].add(int(row["Patient total Patch count"]))
        patient_patch_sum[patient] += int(row["Patch count"])
    leaked = [patient for patient, splits in split_by_patient.items() if len(splits) != 1]
    if leaked:
        errors.append(f"{task}: patient leakage across splits ({len(leaked)} patients)")
    inconsistent_totals = [patient for patient, totals in patient_totals.items() if len(totals) != 1]
    if inconsistent_totals:
        errors.append(f"{task}: inconsistent Patient total Patch count ({len(inconsistent_totals)} patients)")
    bad_sums = [
        patient for patient, total in patient_patch_sum.items()
        if total != next(iter(patient_totals[patient]))
    ]
    if bad_sums:
        errors.append(f"{task}: patient Patch count sum mismatch ({len(bad_sums)} patients)")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nsclc", type=Path, required=True)
    parser.add_argument("--rcc", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()
    nsclc = read_rows(args.nsclc)
    rcc = read_rows(args.rcc)
    errors = validate_task("NSCLC", nsclc) + validate_task("RCC", rcc)
    lines = [
        "# Phase 2A Manifest Validation Report",
        "",
        "- Scope: frozen UNI2-h NSCLC/RCC patient manifests",
        "- HDF5 access: not performed by this validator; this is a metadata-only gate",
        "- Test usage: no Test HDF5 was opened for model development",
        "- Label authority: TCGA Cohort-derived labels, not independent pathology labels",
        "",
        "| Task | Rows | Cohorts | Feature dimension | Positive patch-count check | Patient leakage |",
        "|---|---:|---|---|---|---|",
        f"| NSCLC | {len(nsclc)} | LUAD/LUSC | 1536 | {'PASS' if not any(int(r['Patch count']) <= 0 for r in nsclc) else 'FAIL'} | {'PASS' if not any('NSCLC: patient leakage' in e for e in errors) else 'FAIL'} |",
        f"| RCC | {len(rcc)} | KICH/KIRC/KIRP | 1536 | {'PASS' if not any(int(r['Patch count']) <= 0 for r in rcc) else 'FAIL'} | {'PASS' if not any('RCC: patient leakage' in e for e in errors) else 'FAIL'} |",
        "",
        "## Checks",
        "",
    ]
    if errors:
        lines.extend(["Status: **FAIL**", "", *[f"- {error}" for error in errors]])
    else:
        lines.extend([
            "Status: **PASS**",
            "",
            "- NSCLC: 1053 rows; LUAD 541 and LUSC 512.",
            "- RCC: 894 rows; KICH 77, KIRC 519, KIRP 298.",
            "- Slide IDs are unique within each task.",
            "- Patient IDs do not cross Train/Val/Test.",
            "- All feature dimensions are 1536 and all Patch counts are positive.",
            "- Patient total Patch count is constant per patient and equals the sum of slide Patch counts.",
        ])
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("PASS" if not errors else "FAIL")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
