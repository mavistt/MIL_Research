"""Download exactly the five UNI2-h target cohorts with resumable HF caching."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from huggingface_hub import snapshot_download


TARGETS = {
    "TCGA-LUAD": ("NSCLC", 0, 541),
    "TCGA-LUSC": ("NSCLC", 1, 512),
    "TCGA-KICH": ("RCC", 0, 77),
    "TCGA-KIRC": ("RCC", 1, 519),
    "TCGA-KIRP": ("RCC", 2, 298),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    with args.inventory.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["Dataset"] == "UNI2-h" and row["Cohort"] in TARGETS:
                task, label, expected = TARGETS[row["Cohort"]]
                row["Task"] = task
                row["Numeric label"] = str(label)
                rows.append(row)

    for cohort, (_, _, expected) in TARGETS.items():
        actual = sum(row["Cohort"] == cohort for row in rows)
        if actual != expected:
            raise RuntimeError(f"Inventory count mismatch for {cohort}: {actual} != {expected}")
    if len(rows) != 1947:
        raise RuntimeError(f"Expected 1947 target files, found {len(rows)}")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Task", "Cohort", "Numeric label", "Slide ID", "Patient ID",
        "Source path", "Remote size bytes", "Feature dimension",
    ]
    with args.manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    patterns = [f"TCGA/{cohort}/*" for cohort in TARGETS]
    args.data_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="sofieneb/uni2h_features",
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(args.data_dir),
        max_workers=4,
    )
    print(f"downloaded_or_resumed_files={len(rows)}")
    print(f"manifest={args.manifest}")
    print(f"data_dir={args.data_dir}")


if __name__ == "__main__":
    main()
