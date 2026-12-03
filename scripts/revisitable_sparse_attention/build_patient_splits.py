#!/usr/bin/env python3
"""Build deterministic patient-level, class-and-bag-size stratified splits."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bag_bin(value: int, cutpoints: list[int]) -> int:
    for index, cutpoint in enumerate(cutpoints):
        if value <= cutpoint:
            return index
    return len(cutpoints)


def quotas(n: int, fractions: tuple[float, float, float]) -> list[int]:
    raw = [n * fraction for fraction in fractions]
    result = [int(value) for value in raw]
    for index in sorted(range(3), key=lambda i: raw[i] - result[i], reverse=True)[: n - sum(result)]:
        result[index] += 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--patient-summary", type=Path, required=True)
    parser.add_argument("--integrity", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    slides = read_csv(args.manifest)
    patient_summary = read_csv(args.patient_summary)
    integrity = read_csv(args.integrity)
    patch_lookup = {row["Slide ID"]: int(row["patch_count"]) for row in integrity if row["patch_count"]}
    patient_lookup = {(row["Task"], row["Patient ID"]): row for row in patient_summary}
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in slides:
        key = (row["Task"], row["Patient ID"])
        patient = patient_lookup[key]
        groups[row["Task"]].append(
            {
                "Task": row["Task"],
                "Cohort": row["Cohort"],
                "Patient ID": row["Patient ID"],
                "WSI count": int(patient["WSI count"]),
                "Patch count": int(patient["Patch count"]),
            }
        )
    unique_groups = {task: {item["Patient ID"]: item for item in items} for task, items in groups.items()}
    rng = random.Random(args.seed)
    assignments: dict[tuple[str, str], str] = {}
    split_names = ("train", "val", "test")
    fractions = (0.7, 0.2, 0.1)

    for task, by_patient in sorted(unique_groups.items()):
        patients = list(by_patient.values())
        patch_values = sorted(item["Patch count"] for item in patients)
        cutpoints = [
            patch_values[max(0, int(len(patch_values) * fraction) - 1)]
            for fraction in (0.25, 0.50, 0.75)
        ]
        strata: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for patient in patients:
            patient["Bag size bin"] = bag_bin(patient["Patch count"], cutpoints)
            strata[(patient["Cohort"], patient["Bag size bin"])].append(patient)
        for stratum_key, stratum in sorted(strata.items()):
            rng.shuffle(stratum)
            counts = quotas(len(stratum), fractions)
            cursor = 0
            for split, count in zip(split_names, counts):
                for patient in stratum[cursor : cursor + count]:
                    assignments[(task, patient["Patient ID"])] = split
                cursor += count

    enriched = []
    for row in slides:
        key = (row["Task"], row["Patient ID"])
        patient = patient_lookup[key]
        enriched.append(
            {
                **row,
                "Split": assignments[key],
                "Patient WSI count": patient["WSI count"],
                "Patient total Patch count": patient["Patch count"],
                "Patch count": patch_lookup.get(row["Slide ID"], ""),
            }
        )
    enriched.sort(key=lambda row: (row["Task"], row["Split"], row["Cohort"], row["Patient ID"], row["Slide ID"]))
    nsclc = [row for row in enriched if row["Task"] == "NSCLC"]
    rcc = [row for row in enriched if row["Task"] == "RCC"]
    write_csv(args.output_dir / "tcga_nsclc_patient_manifest.csv", nsclc)
    write_csv(args.output_dir / "tcga_rcc_patient_manifest.csv", rcc)

    patient_rows = []
    for (task, patient_id), split in sorted(assignments.items()):
        patient = patient_lookup[(task, patient_id)]
        cohort = next(row["Cohort"] for row in slides if row["Task"] == task and row["Patient ID"] == patient_id)
        patient_rows.append({**patient, "Cohort": cohort, "Split": split})
    write_csv(args.output_dir / "patient_split_assignments.csv", patient_rows)

    summary = []
    for task in sorted(unique_groups):
        for cohort in sorted({row["Cohort"] for row in slides if row["Task"] == task}):
            for split in split_names:
                selected_patients = [row for row in patient_rows if row["Task"] == task and row["Cohort"] == cohort and row["Split"] == split]
                selected_slides = [row for row in enriched if row["Task"] == task and row["Cohort"] == cohort and row["Split"] == split]
                summary.append(
                    {
                        "Task": task,
                        "Cohort": cohort,
                        "Split": split,
                        "Patient count": len(selected_patients),
                        "WSI count": len(selected_slides),
                        "Patch count": sum(int(row["Patch count"]) for row in selected_slides),
                        "Patient total Patch count": sum(int(row["Patch count"]) for row in selected_patients),
                    }
                )
    write_csv(args.output_dir / "patient_split_summary.csv", summary)
    print(f"slides={len(enriched)} patients={len(patient_rows)} seed={args.seed}")
    print("; ".join(f"{row['Task']}/{row['Cohort']}/{row['Split']}: patients={row['Patient count']} WSI={row['WSI count']}" for row in summary))


if __name__ == "__main__":
    main()
