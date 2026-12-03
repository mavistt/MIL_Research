#!/usr/bin/env python3
"""Audit downloaded UNI2-h HDF5 files and build metadata/feature summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def h5_summary(path: Path, sample_rows: int) -> dict:
    result = {
        "file_exists": path.is_file(),
        "h5_open": False,
        "features_shape": None,
        "coords_shape": None,
        "feature_dtype": None,
        "coords_dtype": None,
        "patch_count": None,
        "sample_rows": 0,
        "sample_finite": False,
        "sample_min": None,
        "sample_max": None,
        "sample_mean": None,
        "sample_std": None,
        "error": "",
    }
    if not result["file_exists"]:
        result["error"] = "missing"
        return result
    try:
        with h5py.File(path, "r") as handle:
            if "features" not in handle or "coords" not in handle:
                result["error"] = f"missing datasets: {sorted(handle.keys())}"
                return result
            features = handle["features"]
            coords = handle["coords"]
            result.update(
                h5_open=True,
                features_shape=list(features.shape),
                coords_shape=list(coords.shape),
                feature_dtype=str(features.dtype),
                coords_dtype=str(coords.dtype),
                patch_count=int(features.shape[0]) if len(features.shape) == 2 else None,
            )
            if len(features.shape) != 2:
                result["error"] = "features must be rank-2"
                return result
            if len(coords.shape) != 2:
                result["error"] = "coords must be rank-2"
                return result
            if features.shape[1] != 1536:
                result["error"] = f"features dimension mismatch: {features.shape[1]} != 1536"
                return result
            if coords.shape[1] != 2:
                result["error"] = f"coords dimension mismatch: {coords.shape[1]} != 2"
                return result
            if features.shape[0] != coords.shape[0]:
                result["error"] = "feature/coordinate row mismatch"
                return result
            count = int(features.shape[0])
            if count == 0:
                result["error"] = "empty feature bag"
                return result
            take = min(sample_rows, count)
            indices = np.unique(np.linspace(0, count - 1, take, dtype=np.int64))
            sampled = np.asarray(features[indices], dtype=np.float32)
            sampled_coords = np.asarray(coords[indices])
            finite = bool(np.isfinite(sampled).all() and np.isfinite(sampled_coords).all())
            result.update(
                sample_rows=int(len(indices)),
                sample_finite=finite,
                sample_min=float(np.min(sampled)),
                sample_max=float(np.max(sampled)),
                sample_mean=float(np.mean(sampled)),
                sample_std=float(np.std(sampled)),
            )
            if not finite:
                result["error"] = "non-finite values in sampled rows"
    except Exception as exc:  # keep auditing remaining files
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-rows-per-file", type=int, default=32)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    integrity_rows: list[dict] = []
    patient_rows: dict[tuple[str, str], dict] = {}
    cohort_patch_counts: dict[str, list[int]] = defaultdict(list)
    cohort_feature_acc: dict[str, dict] = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0, "min": math.inf, "max": -math.inf})

    for index, row in enumerate(manifest, start=1):
        local_path = args.data_dir / row["Source path"]
        summary = h5_summary(local_path, args.sample_rows_per_file)
        expected = int(row["Remote size bytes"])
        actual = local_path.stat().st_size if local_path.is_file() else None
        cohort = row["Cohort"]
        patient_key = (row["Task"], row["Patient ID"])
        patient = patient_rows.setdefault(
            patient_key,
            {"Task": row["Task"], "Cohort": cohort, "Patient ID": row["Patient ID"], "WSI count": 0, "Patch count": 0},
        )
        patient["WSI count"] += 1
        if summary["patch_count"] is not None:
            patient["Patch count"] += summary["patch_count"]
            cohort_patch_counts[cohort].append(summary["patch_count"])
        if actual != expected:
            mismatch = f"file size mismatch: {actual} != {expected}"
            summary["error"] = f"{summary['error']}; {mismatch}" if summary["error"] else mismatch
        if summary["sample_finite"] and not summary["error"]:
            with h5py.File(local_path, "r") as handle:
                count = int(handle["features"].shape[0])
                take = min(args.sample_rows_per_file, count)
                indices = np.unique(np.linspace(0, count - 1, take, dtype=np.int64))
                sampled = np.asarray(handle["features"][indices], dtype=np.float64)
            acc = cohort_feature_acc[cohort]
            acc["n"] += sampled.size
            acc["sum"] += float(sampled.sum())
            acc["sumsq"] += float(np.square(sampled).sum())
            acc["min"] = min(acc["min"], float(sampled.min()))
            acc["max"] = max(acc["max"], float(sampled.max()))
        integrity_rows.append(
            {
                **row,
                "Local path": str(local_path),
                "Local size bytes": actual,
                "Size matches": actual == expected,
                **summary,
            }
        )
        if index % 100 == 0:
            print(f"audited={index}/{len(manifest)}", flush=True)

    cohort_rows = []
    for cohort, values in sorted(cohort_patch_counts.items()):
        task = next(row["Task"] for row in manifest if row["Cohort"] == cohort)
        labels = sorted({row["Numeric label"] for row in manifest if row["Cohort"] == cohort})
        cohort_rows.append(
            {
                "Task": task,
                "Cohort": cohort,
                "Numeric labels": ",".join(labels),
                "WSI count": len(values),
                "Patient count": len({row["Patient ID"] for row in manifest if row["Cohort"] == cohort}),
                "Patch count min": min(values),
                "Patch count mean": float(np.mean(values)),
                "Patch count median": float(np.median(values)),
                "Patch count p90": percentile(values, 90),
                "Patch count p95": percentile(values, 95),
                "Patch count max": max(values),
            }
        )
    feature_rows = []
    for cohort, acc in sorted(cohort_feature_acc.items()):
        mean = acc["sum"] / acc["n"]
        variance = max(acc["sumsq"] / acc["n"] - mean * mean, 0.0)
        feature_rows.append(
            {
                "Cohort": cohort,
                "Sample rows per file": args.sample_rows_per_file,
                "Sampled scalar count": acc["n"],
                "Sampled feature mean": mean,
                "Sampled feature std": math.sqrt(variance),
                "Sampled feature min": acc["min"],
                "Sampled feature max": acc["max"],
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "file_integrity.csv", integrity_rows)
    write_csv(args.output_dir / "cohort_patch_summary.csv", cohort_rows)
    write_csv(args.output_dir / "patient_summary.csv", list(patient_rows.values()))
    write_csv(args.output_dir / "sampled_feature_summary.csv", feature_rows)
    audit = {
        "manifest_rows": len(manifest),
        "size_matches": sum(bool(row["Size matches"]) for row in integrity_rows),
        "h5_open": sum(bool(row["h5_open"]) for row in integrity_rows),
        "sample_finite": sum(bool(row["sample_finite"]) for row in integrity_rows),
        "errors": [row for row in integrity_rows if row["error"]],
        "sample_rows_per_file": args.sample_rows_per_file,
    }
    audit["passed"] = bool(
        audit["manifest_rows"] > 0
        and audit["size_matches"] == audit["manifest_rows"]
        and audit["h5_open"] == audit["manifest_rows"]
        and audit["sample_finite"] == audit["manifest_rows"]
        and not audit["errors"]
    )
    (args.output_dir / "audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if not audit["passed"]:
        raise SystemExit("Downloaded-cohort audit failed; see audit_summary.json and file_integrity.csv")


if __name__ == "__main__":
    main()
