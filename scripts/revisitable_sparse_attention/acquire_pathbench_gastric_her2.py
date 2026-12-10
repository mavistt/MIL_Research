#!/usr/bin/env python3
"""Acquire task-matched PathBench Gastric HER2 UNI2 features from NAS.

This script intentionally does not train a model and does not create a split.
It copies only slides listed in the three approved task CSVs, extracts coords
from the matching NAS HDF5 files, and writes an auditable local manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

import h5py
import numpy as np
import torch


COHORTS = {
    "NanFang-GC": {
        "csv": "/jhcnas4/Pathology/code/PathTasks/data/gastric/IHC-HER-2/output/NanFang_Gastric_IHC-HER-2.csv",
        "feature_dir": "/jhcnas7/Pathology/Patches/Gastric/Nanfang_GC/pt_files/uni2",
        "patch_dir": "/jhcnas7/Pathology/Patches/Gastric/Nanfang_GC/patches",
        "xlsx_dataset": "NanFang-GC",
        "xlsx_feature_root": "/jhcnas7/Pathology/Patches/Gastric/Nanfang_GC",
    },
    "YNCH-GC": {
        "csv": "/jhcnas4/Pathology/code/PathTasks/data/gastric/IHC-HER-2/output/YNCH_Gastric_IHC-HER-2.csv",
        "feature_dir": "/jhcnas7/Pathology/Patches/Gastric/FUSAN/pt_files/uni2",
        "patch_dir": "/jhcnas7/Pathology/Patches/Gastric/FUSAN/patches",
        "xlsx_dataset": "YNCH-GC",
        "xlsx_feature_root": "/jhcnas7/Pathology/Patches/Gastric/FUSAN",
    },
    "YNFirst-GC": {
        "csv": "/jhcnas4/Pathology/code/PathTasks/data/gastric/IHC-HER-2/output/YNFirst_Gastric_IHC-HER-2.csv",
        "feature_dir": "/jhcnas7/Pathology/Patches/Gastric/FUYI/pt_files/uni2",
        "patch_dir": "/jhcnas7/Pathology/Patches/Gastric/FUYI/patches",
        "xlsx_dataset": "YNFirst-GC",
        "xlsx_feature_root": "/jhcnas7/Pathology/Patches/Gastric/FUYI",
    },
}


@dataclass(frozen=True)
class SlideRecord:
    task: str
    cohort: str
    patient_id: str
    case_id: str
    slide_id: str
    original_class: str
    numeric_label: str
    feature_src: Path | None
    patch_src: Path | None
    matching_status: str
    feature_path: str = ""
    coordinate_path: str = ""
    feature_dim: str = ""
    patch_count: str = ""
    sha256: str = ""
    coordinate_sha256: str = ""
    error: str = ""


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_stem(value: str) -> str:
    token = value.strip().replace("\\", "/").split("/")[-1]
    for suffix in (".pt", ".h5", ".hdf5"):
        if token.lower().endswith(suffix):
            token = token[: -len(suffix)]
    return token


def index_files(directory: Path, suffix: str) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(directory.glob(f"*{suffix}")):
        result[normalized_stem(path.name)].append(path)
    return dict(result)


def load_rows(path: Path, cohort: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"dataset", "case", "slide", "class"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path}: required columns are missing: {required}")
    for row in rows:
        if row["dataset"] != cohort:
            raise ValueError(f"{path}: dataset field {row['dataset']!r} != expected {cohort!r}")
    return rows


def cross_check_feature_xlsx(xlsx_path: Path) -> dict[str, str]:
    import openpyxl

    workbook = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    sheet = workbook["feature status"]
    rows = list(sheet.iter_rows(values_only=True))
    header = [str(value).strip() if value is not None else "" for value in rows[2]]
    dataset_col = header.index("Dataset")
    feature_col = header.index("Feature Path")
    result: dict[str, str] = {}
    for row in rows[3:]:
        if not row or row[dataset_col] is None:
            continue
        result[str(row[dataset_col]).strip()] = str(row[feature_col] or "")
    return result


def make_records(xlsx_path: Path) -> tuple[list[SlideRecord], dict[str, Any]]:
    xlsx_paths = cross_check_feature_xlsx(xlsx_path)
    records: list[SlideRecord] = []
    xlsx_status: dict[str, Any] = {}
    for cohort, spec in COHORTS.items():
        csv_path = Path(spec["csv"])
        feature_dir = Path(spec["feature_dir"])
        patch_dir = Path(spec["patch_dir"])
        feature_index = index_files(feature_dir, ".pt")
        patch_index = index_files(patch_dir, ".h5")
        xlsx_feature_root = xlsx_paths.get(spec["xlsx_dataset"], "")
        xlsx_status[cohort] = {
            "xlsx_dataset": spec["xlsx_dataset"],
            "xlsx_feature_path": xlsx_feature_root,
            "expected_root": spec["xlsx_feature_root"],
            "matches_expected_root": spec["xlsx_feature_root"] in xlsx_feature_root,
        }
        for row in load_rows(csv_path, cohort):
            slide_tokens = [
                token.strip()
                for token in row["slide"].replace("\\", "/").split("/")
                if token.strip()
            ]
            if len(slide_tokens) != 1:
                # Keep each task row auditable; a multi-slide row becomes one record per token.
                tokens = slide_tokens
            else:
                tokens = slide_tokens
            for slide_id in tokens:
                stem = normalized_stem(slide_id)
                feature_candidates = feature_index.get(stem, [])
                patch_candidates = patch_index.get(stem, [])
                if len(feature_candidates) != 1:
                    status = "missing" if not feature_candidates else "ambiguous"
                    records.append(
                        SlideRecord(
                            task="IHC-HER-2",
                            cohort=cohort,
                            patient_id=f"{cohort}:{row['case']}",
                            case_id=row["case"],
                            slide_id=slide_id,
                            original_class=row["class"],
                            numeric_label=row["class"],
                            feature_src=None,
                            patch_src=None,
                            matching_status=status,
                            error=f"feature_candidates={len(feature_candidates)}",
                        )
                    )
                    continue
                if len(patch_candidates) != 1:
                    status = "missing" if not patch_candidates else "ambiguous"
                    records.append(
                        SlideRecord(
                            task="IHC-HER-2",
                            cohort=cohort,
                            patient_id=f"{cohort}:{row['case']}",
                            case_id=row["case"],
                            slide_id=slide_id,
                            original_class=row["class"],
                            numeric_label=row["class"],
                            feature_src=feature_candidates[0],
                            patch_src=None,
                            matching_status=status,
                            error=f"patch_candidates={len(patch_candidates)}",
                        )
                    )
                    continue
                records.append(
                    SlideRecord(
                        task="IHC-HER-2",
                        cohort=cohort,
                        patient_id=f"{cohort}:{row['case']}",
                        case_id=row["case"],
                        slide_id=slide_id,
                        original_class=row["class"],
                        # This is the source CSV numeric value; no positive-class remapping is inferred.
                        numeric_label=row["class"],
                        feature_src=feature_candidates[0],
                        patch_src=patch_candidates[0],
                        matching_status="matched",
                    )
                )
    return records, xlsx_status


def inspect_tensor(path: Path) -> tuple[torch.Tensor, str]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, torch.Tensor):
        return payload, "tensor"
    if isinstance(payload, dict):
        tensors = [(str(key), value) for key, value in payload.items() if isinstance(value, torch.Tensor)]
        if len(tensors) == 1:
            return tensors[0][1], f"dict:{tensors[0][0]}"
    raise ValueError(f"unsupported or ambiguous torch payload: {type(payload).__name__}")


def rsync_to_temp(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    subprocess.run(
        ["rsync", "-a", "--partial", "--append-verify", str(source), str(partial)],
        check=True,
    )
    if partial.stat().st_size != source.stat().st_size:
        raise IOError(f"size mismatch after rsync: {source} -> {partial}")
    if sha256_file(partial) != sha256_file(source):
        raise IOError(f"checksum mismatch after rsync: {source} -> {partial}")
    os.replace(partial, destination)


def save_coords(source: Path, destination: Path) -> tuple[int, str]:
    with h5py.File(source, "r") as handle:
        if "coords" not in handle:
            raise KeyError(f"coords dataset missing: {source}")
        coords = np.asarray(handle["coords"])
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"unexpected coords shape {coords.shape}: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    np.save(partial, coords)
    # np.save appends .npy when the path does not already end with it.
    actual_partial = partial if partial.exists() else partial.with_name(partial.name + ".npy")
    os.replace(actual_partial, destination)
    return int(coords.shape[0]), sha256_file(destination)


def write_manifest(path: Path, records: list[SlideRecord]) -> None:
    fieldnames = [
        "Task", "Cohort", "Patient ID", "Case ID", "Slide ID", "Original class label",
        "Numeric label", "Split status", "Feature path", "Coordinate path", "Feature dimension",
        "Patch count", "Source path", "SHA256", "Coordinate SHA256", "Matching status", "Error",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({
                "Task": record.task,
                "Cohort": record.cohort,
                "Patient ID": record.patient_id,
                "Case ID": record.case_id,
                "Slide ID": record.slide_id,
                "Original class label": record.original_class,
                "Numeric label": record.numeric_label,
                "Split status": "UNASSIGNED",
                "Feature path": record.feature_path,
                "Coordinate path": record.coordinate_path,
                "Feature dimension": record.feature_dim,
                "Patch count": record.patch_count,
                "Source path": str(record.feature_src or ""),
                "SHA256": record.sha256,
                "Coordinate SHA256": record.coordinate_sha256,
                "Matching status": record.matching_status,
                "Error": record.error,
            })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("/data2/lyt/WSI-MIL-ReSA-MIL"))
    parser.add_argument("--xlsx", type=Path, default=Path("/jhcnas7/Pathology/PathTasks/feature_path.xlsx"))
    parser.add_argument("--destination", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    destination = args.destination or (project_root / "data/external/pathbench_gastric_her2")
    destination = destination.resolve()
    feature_root = destination / "features"
    coord_root = destination / "coords"
    manifest_root = destination / "manifests"
    report_path = destination / "acquisition_report.md"
    checksum_path = destination / "copy_checksums.sha256"
    destination.mkdir(parents=True, exist_ok=True)

    records, xlsx_status = make_records(args.xlsx)
    matched = [record for record in records if record.matching_status == "matched"]
    unique_features = {(record.cohort, record.feature_src) for record in matched}
    estimated_feature_bytes = sum(path.stat().st_size for _, path in unique_features if path)
    free_bytes = shutil.disk_usage(destination).free
    required_with_headroom = int(estimated_feature_bytes * 1.15 + estimated_feature_bytes * 0.05)
    if free_bytes < required_with_headroom:
        raise RuntimeError(
            f"insufficient local storage: free={free_bytes}, required_with_headroom={required_with_headroom}"
        )

    conflicts: list[str] = []
    for cohort, source in unique_features:
        if source is None:
            continue
        target = feature_root / cohort / source.name
        if target.exists() and (
            target.stat().st_size != source.stat().st_size or sha256_file(target) != sha256_file(source)
        ):
            conflicts.append(str(target))
    if conflicts:
        raise RuntimeError("refusing to overwrite files with different checksums:\n" + "\n".join(conflicts))
    if args.dry_run:
        print(json.dumps({
            "records": len(records),
            "matched_rows": len(matched),
            "unique_features": len(unique_features),
            "estimated_feature_bytes": estimated_feature_bytes,
            "free_bytes": free_bytes,
            "xlsx_status": xlsx_status,
        }, indent=2))
        return 0

    checksums: list[str] = []
    errors: list[str] = []
    validated: list[SlideRecord] = []
    for index, record in enumerate(records, start=1):
        if record.matching_status != "matched" or record.feature_src is None or record.patch_src is None:
            validated.append(record)
            continue
        try:
            feature_target = feature_root / record.cohort / record.feature_src.name
            if not feature_target.exists():
                rsync_to_temp(record.feature_src, feature_target)
            feature_hash = sha256_file(feature_target)
            tensor, _ = inspect_tensor(feature_target)
            if tensor.ndim != 2 or tensor.shape[1] != 1536:
                raise ValueError(f"feature shape {tuple(tensor.shape)} is not [N,1536]")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("feature tensor contains non-finite values")
            coordinate_target = coord_root / record.cohort / f"{record.feature_src.stem}.npy"
            if coordinate_target.exists():
                coords = np.load(coordinate_target, mmap_mode="r")
                if coords.ndim != 2 or coords.shape[1] != 2:
                    raise ValueError(f"invalid existing coords shape {coords.shape}")
                coord_hash = sha256_file(coordinate_target)
                patch_count = int(coords.shape[0])
            else:
                patch_count, coord_hash = save_coords(record.patch_src, coordinate_target)
            if int(tensor.shape[0]) != patch_count:
                raise ValueError(f"feature/coords count mismatch {tensor.shape[0]} != {patch_count}")
            feature_rel = str(feature_target.relative_to(destination))
            coord_rel = str(coordinate_target.relative_to(destination))
            checksums.extend([f"{feature_hash}  {feature_rel}", f"{coord_hash}  {coord_rel}"])
            validated.append(SlideRecord(
                **{**record.__dict__, "matching_status": "READY", "feature_path": feature_rel,
                   "coordinate_path": coord_rel, "feature_dim": str(int(tensor.shape[1])),
                   "patch_count": str(patch_count), "sha256": feature_hash,
                   "coordinate_sha256": coord_hash}
            ))
        except Exception as exc:  # retain row-level auditability and continue other slides
            error = f"{type(exc).__name__}: {exc}"
            errors.append(f"{record.cohort}/{record.slide_id}: {error}")
            validated.append(SlideRecord(**{**record.__dict__, "matching_status": "ERROR", "error": error}))
        if index % 25 == 0 or index == len(records):
            print(f"processed {index}/{len(records)}", flush=True)

    manifest_root.mkdir(parents=True, exist_ok=True)
    write_manifest(manifest_root / "gastric_her2_manifest.csv", validated)
    checksum_path.write_text("\n".join(sorted(set(checksums))) + "\n", encoding="utf-8")

    ready = [record for record in validated if record.matching_status == "READY"]
    dim_counts = Counter(record.feature_dim for record in ready)
    patch_counts = [int(record.patch_count) for record in ready]
    by_cohort = Counter(record.cohort for record in validated)
    ready_by_cohort = Counter(record.cohort for record in ready)
    status_counts = Counter(record.matching_status for record in validated)
    copied_bytes = sum((feature_root / record.cohort / Path(record.feature_path).name).stat().st_size for record in ready)
    disk = shutil.disk_usage(destination)
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write("# PathBench Gastric HER2 UNI2 acquisition report\n\n")
        handle.write(f"- Acquisition time: {datetime.now().astimezone().isoformat()}\n")
        handle.write("- Project branch model: `main`; architecture: ReSA-MIL V3\n")
        handle.write("- Feature source: NAS UNI2 `.pt`; coordinates: NAS patch HDF5 `coords` dataset\n")
        handle.write("- Split status: all rows `UNASSIGNED`; no training was started\n")
        handle.write("- Zhefuyi-GC: excluded because its feature directory is unavailable\n")
        handle.write(f"- Final data directory: `{destination}`\n\n")
        handle.write("## Counts by cohort\n\n| Cohort | CSV/task rows | Unique matched features | READY |\n|---|---:|---:|---:|\n")
        for cohort in COHORTS:
            total = sum(1 for record in validated if record.cohort == cohort)
            unique = len({(record.cohort, record.feature_src) for record in validated if record.cohort == cohort and record.feature_src})
            handle.write(f"| {cohort} | {total} | {unique} | {ready_by_cohort[cohort]} |\n")
        handle.write(f"\n- Status counts: `{dict(status_counts)}`\n")
        handle.write(f"- Total unique copied feature files: `{len({(r.cohort, r.feature_src) for r in ready})}`\n")
        handle.write(f"- Total READY task-slide rows: `{len(ready)}`\n")
        handle.write(f"- Total copied feature bytes: `{copied_bytes}`\n")
        handle.write(f"- Feature dimension distribution: `{dict(dim_counts)}`\n")
        if patch_counts:
            handle.write(f"- Patch-count distribution: n={len(patch_counts)}, min={min(patch_counts)}, median={median(patch_counts)}, mean={mean(patch_counts):.2f}, max={max(patch_counts)}\n")
        handle.write(f"- Feature/coords mismatch count: `{sum(1 for r in validated if 'mismatch' in r.error)}`\n")
        handle.write(f"- Current destination disk usage: `{disk.used}` used / `{disk.free}` free\n")
        handle.write("\n## XLSX feature-path cross-check\n\n```json\n")
        handle.write(json.dumps(xlsx_status, ensure_ascii=False, indent=2))
        handle.write("\n```\n\n")
        handle.write("## Unresolved or failed rows\n\n")
        if errors:
            handle.write("\n".join(f"- {error}" for error in errors))
        else:
            handle.write("None.")
        handle.write("\n")
    print(f"READY task-slide rows: {len(ready)}")
    print(f"READY unique features: {len({(r.cohort, r.feature_src) for r in ready})}")
    print(f"destination: {destination}")
    return 0 if not errors and all(record.matching_status != "missing" and record.matching_status != "ambiguous" for record in validated) else 2


if __name__ == "__main__":
    raise SystemExit(main())
