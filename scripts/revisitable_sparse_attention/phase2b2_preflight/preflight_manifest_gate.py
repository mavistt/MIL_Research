"""Phase 2B.2 NSCLC manifest gate.

The manifest is inspected without opening any HDF5 file.  Test rows are used
only for split and patient-count integrity; their label field is deliberately
not accessed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED = {"train": (734, 670), "val": (207, 192), "test": (112, 94)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    manifest = (root / args.manifest).resolve() if not args.manifest.is_absolute() else args.manifest.resolve()
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    split_rows: Counter[str] = Counter()
    split_patients: dict[str, set[str]] = defaultdict(set)
    split_slides: dict[str, set[str]] = defaultdict(set)
    split_dims: dict[str, set[int]] = defaultdict(set)
    split_labels: dict[str, Counter[int]] = defaultdict(Counter)
    patient_totals: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    max_train: dict[str, str | int] | None = None
    test_labels_accessed = False

    # csv.reader is used row-by-row.  The label column is accessed only for
    # Train/Val rows; Test rows contribute no label information.
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        index = {name: i for i, name in enumerate(header)}
        required = ["Numeric label", "Slide ID", "Patient ID", "Source path", "Feature dimension", "Split", "Patient total Patch count", "Patch count"]
        missing = [name for name in required if name not in index]
        if missing:
            raise ValueError(f"Manifest missing columns: {missing}")
        for row in reader:
            split = row[index["Split"]]
            slide_id = row[index["Slide ID"]]
            patient_id = row[index["Patient ID"]]
            patch_count = int(row[index["Patch count"]])
            split_rows[split] += 1
            split_patients[split].add(patient_id)
            split_slides[split].add(slide_id)
            split_dims[split].add(int(row[index["Feature dimension"]]))
            if split in {"train", "val"}:
                split_labels[split][int(row[index["Numeric label"]])] += 1
                patient_totals[patient_id].append((split, patch_count, int(row[index["Patient total Patch count"]])))
                if split == "train" and (max_train is None or patch_count > int(max_train["patch_count"])):
                    max_train = {"slide_id": slide_id, "patient_id": patient_id, "source_path": row[index["Source path"]], "patch_count": patch_count}

    overlaps = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps[f"{left}_{right}"] = len(split_patients[left] & split_patients[right])
    patient_total_consistent = all(total == sum(patches for _, patches, _ in values) and len({total for _, _, total in values}) == 1 for values in patient_totals.values() for total in [{v[2] for v in values}.pop()])
    gate = {
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "split_rows": dict(split_rows),
        "split_patient_counts": {split: len(values) for split, values in split_patients.items()},
        "split_slide_counts": {split: len(values) for split, values in split_slides.items()},
        "split_feature_dimensions": {split: sorted(values) for split, values in split_dims.items()},
        "train_labels": dict(split_labels["train"]),
        "val_labels": dict(split_labels["val"]),
        "patient_overlap": overlaps,
        "patient_total_patch_consistent_train_val": patient_total_consistent,
        "max_train_bag": max_train,
        "test_labels_accessed": test_labels_accessed,
        "test_hdf5_accessed": False,
    }
    checks = {
        "expected_split_rows_and_patients": all((split_rows[split], len(split_patients[split])) == expected for split, expected in EXPECTED.items()),
        "unique_slide_ids": sum(len(values) for values in split_slides.values()) == sum(split_rows.values()),
        "no_patient_leakage": all(value == 0 for value in overlaps.values()),
        "train_val_both_classes": set(split_labels["train"]) == {0, 1} and set(split_labels["val"]) == {0, 1},
        "train_val_feature_dim_1536": split_dims["train"] == {1536} and split_dims["val"] == {1536},
        "patient_total_patch_consistency": patient_total_consistent,
        "max_train_patch_count_47520": max_train is not None and int(max_train["patch_count"]) == 47520,
        "test_not_read": not test_labels_accessed and not gate["test_hdf5_accessed"],
    }
    gate["checks"] = checks
    gate["status"] = "PASS" if all(checks.values()) else "FAIL"
    (output / "manifest_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    lines = ["# Phase 2B.2 NSCLC Manifest Gate", "", f"Status: **{gate['status']}**", "", "| Check | Result |", "|---|---|"]
    lines.extend(f"| {name} | {'PASS' if value else 'FAIL'} |" for name, value in checks.items())
    lines.extend(["", f"Train/Val labels: {gate['train_labels']} / {gate['val_labels']}", f"Max Train Bag: {max_train}", "", "Test label access: **not performed**", "Test HDF5 access: **not performed**"])
    (output / "manifest_gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(gate, indent=2))
    if gate["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
