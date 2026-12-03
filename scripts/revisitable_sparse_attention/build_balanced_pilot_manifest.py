"""Build a deterministic, class-balanced Train/Val pilot manifest.

The source manifest is never modified. Test rows are rejected from the output.
Selection is WSI-level and bag-size-spaced within each split/class so that the
pilot covers short, medium, and long bags while retaining both classes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _select(rows: list[dict[str, str]], count: int, seed: int) -> list[dict[str, str]]:
    if count > len(rows):
        raise ValueError(f"Requested {count} rows but only {len(rows)} are available")
    ordered = sorted(rows, key=lambda row: (int(row["Patch count"]), row["Slide ID"]))
    positions = np.linspace(0, len(ordered) - 1, count, dtype=int).tolist()
    selected = [ordered[position] for position in positions]
    # The seed is recorded for reproducibility. Sorting is deterministic and
    # deliberately does not randomize away the bag-size coverage.
    return sorted(selected, key=lambda row: row["Slide ID"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--train-wsis", type=int, default=32)
    parser.add_argument("--val-wsis", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.source_manifest.open(newline="", encoding="utf-8")))
    if not rows:
        raise ValueError("Source manifest is empty")
    if any(row["Split"] not in {"train", "val", "test"} for row in rows):
        raise ValueError("Unexpected split label")
    selected: list[dict[str, str]] = []
    requested = {"train": args.train_wsis, "val": args.val_wsis}
    available = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["Split"] in requested:
            available[row["Split"]][row["Numeric label"]].append(row)
    for split, total in requested.items():
        labels = sorted(available[split])
        if not labels:
            raise ValueError(f"No {split} rows found")
        if total % len(labels) != 0:
            raise ValueError(f"{split}-wsis={total} is not divisible across labels {labels}")
        per_class = total // len(labels)
        for label in labels:
            selected.extend(_select(available[split][label], per_class, args.seed))
    slide_ids = [row["Slide ID"] for row in selected]
    if len(slide_ids) != len(set(slide_ids)):
        raise ValueError("Selected Slide IDs are duplicated")
    train_patients = {row["Patient ID"] for row in selected if row["Split"] == "train"}
    val_patients = {row["Patient ID"] for row in selected if row["Split"] == "val"}
    overlap = sorted(train_patients & val_patients)
    if overlap:
        raise ValueError(f"Patient leakage between selected Train/Val rows: {overlap}")
    fieldnames = rows[0].keys()
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(selected, key=lambda row: (row["Split"], row["Numeric label"], row["Slide ID"])))
    summary = {
        "source_manifest": str(args.source_manifest),
        "source_manifest_sha256": _sha256(args.source_manifest),
        "output_manifest": str(args.output_manifest),
        "seed": args.seed,
        "test_rows_in_output": 0,
        "slide_count": len(selected),
        "patient_count": len({row["Patient ID"] for row in selected}),
        "patient_overlap_train_val": overlap,
        "counts_by_split_label": {split: dict(Counter(row["Numeric label"] for row in selected if row["Split"] == split)) for split in requested},
        "patch_count_by_split": {
            split: {
                "min": min(int(row["Patch count"]) for row in selected if row["Split"] == split),
                "median": float(np.median([int(row["Patch count"]) for row in selected if row["Split"] == split])),
                "max": max(int(row["Patch count"]) for row in selected if row["Split"] == split),
            }
            for split in requested
        },
    }
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

