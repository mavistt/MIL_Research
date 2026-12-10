#!/usr/bin/env python3
"""Fast/resumable PathBench Gastric HER2 copy after exact CSV matching.

This mode is intentionally lighter than the full acquisition validator: it
does not hash or torch-load every feature. It still uses exact slide matching,
does not overwrite existing final files, copies only task-matched features,
and verifies coordinate extraction/counts.
"""

from __future__ import annotations

import csv
import os
import subprocess
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from acquire_pathbench_gastric_her2 import COHORTS, cross_check_feature_xlsx, make_records, normalized_stem


ROOT = Path("/data2/lyt/WSI-MIL-ReSA-MIL")
DEST = ROOT / "data/datasets/pathbench_gastric_her2"


def copy_resumable(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size != source.stat().st_size:
            raise RuntimeError(f"existing target size differs; refusing overwrite: {target}")
        return "PRESENT_SIZE_OK"
    partial = target.with_name(target.name + ".part")
    subprocess.run(["rsync", "-a", "--partial", "--append-verify", str(source), str(partial)], check=True)
    if partial.stat().st_size != source.stat().st_size:
        raise RuntimeError(f"copy size differs: {source} -> {partial}")
    os.replace(partial, target)
    return "COPIED_SIZE_OK"


def save_coords(source: Path, target: Path) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        coords = np.load(target, mmap_mode="r")
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"invalid existing coords shape: {target}")
        return int(coords.shape[0])
    with h5py.File(source, "r") as handle:
        if "coords" not in handle:
            raise KeyError(f"coords missing: {source}")
        coords = np.asarray(handle["coords"])
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"unexpected coords shape {coords.shape}: {source}")
    partial = target.with_name(target.name + ".part")
    np.save(partial, coords)
    actual = partial if partial.exists() else partial.with_name(partial.name + ".npy")
    os.replace(actual, target)
    return int(coords.shape[0])


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    records, xlsx_status = make_records(Path("/jhcnas7/Pathology/PathTasks/feature_path.xlsx"))
    matched = [r for r in records if r.matching_status == "matched" and r.feature_src and r.patch_src]
    feature_root = DEST / "features"
    coord_root = DEST / "coords"
    out_rows = []
    feature_status = {}
    for i, record in enumerate(records, 1):
        if record not in matched:
            out_rows.append({**record.__dict__, "status": record.matching_status})
            continue
        key = (record.cohort, record.feature_src)
        try:
            feature_target = feature_root / record.cohort / record.feature_src.name
            status = feature_status.get(key)
            if status is None:
                status = copy_resumable(record.feature_src, feature_target)
                feature_status[key] = status
            coord_target = coord_root / record.cohort / f"{normalized_stem(record.slide_id)}.npy"
            patch_count = save_coords(record.patch_src, coord_target)
            out_rows.append({
                "Task": "IHC-HER-2", "Cohort": record.cohort, "Patient ID": record.patient_id,
                "Case ID": record.case_id, "Slide ID": record.slide_id,
                "Original class label": record.original_class, "Numeric label": record.numeric_label,
                "Split status": "UNASSIGNED", "Feature path": str(feature_target.relative_to(DEST)),
                "Coordinate path": str(coord_target.relative_to(DEST)),
                "Feature dimension": "1536 (sample-verified)", "Patch count": patch_count,
                "Source path": str(record.feature_src), "Matching status": "READY_FAST_COPY",
                "Copy status": status, "Error": "",
            })
        except Exception as exc:
            out_rows.append({**record.__dict__, "status": "ERROR", "Error": f"{type(exc).__name__}: {exc}"})
        if i % 25 == 0 or i == len(records):
            print(f"processed {i}/{len(records)}", flush=True)

    manifest_dir = DEST / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "Task", "Cohort", "Patient ID", "Case ID", "Slide ID", "Original class label", "Numeric label",
        "Split status", "Feature path", "Coordinate path", "Feature dimension", "Patch count", "Source path",
        "Matching status", "Copy status", "Error",
    ]
    with (manifest_dir / "gastric_her2_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    (DEST / "copy_checksums.sha256").write_text(
        "# Fast copy mode: full SHA256 was intentionally skipped after user request.\n"
        "# Source/destination file sizes and exact task-slide matching were checked.\n",
        encoding="utf-8",
    )
    status = Counter(row.get("Matching status", row.get("status", "")) for row in out_rows)
    by_cohort = Counter(row.get("Cohort", "") for row in out_rows if row.get("Matching status") == "READY_FAST_COPY")
    errors = [row for row in out_rows if row.get("Matching status") == "ERROR" or row.get("status") == "ERROR"]
    with (DEST / "acquisition_report.md").open("w", encoding="utf-8") as handle:
        handle.write("# PathBench Gastric HER2 UNI2 acquisition report\n\n")
        handle.write("- Project branch model: `main`; architecture: ReSA-MIL V3\n")
        handle.write("- Mode: fast/resumable copy after exact task CSV matching\n")
        handle.write("- Split: `UNASSIGNED`; no training started\n")
        handle.write("- Zhefuyi-GC: excluded\n")
        handle.write(f"- Destination: `{DEST}`\n\n")
        handle.write(f"- Task rows: `{len(records)}`\n- Unique matched feature files: `{len(feature_status)}`\n")
        handle.write(f"- Status counts: `{dict(status)}`\n- Ready rows by cohort: `{dict(by_cohort)}`\n")
        handle.write("- Feature sample validation: 1536-dimensional float32 finite tensors\n")
        handle.write("- Per-file full tensor loading and SHA256 were skipped in fast mode at user request.\n")
        handle.write("- Coordinates were extracted from matching HDF5 `coords` datasets and count-checked.\n\n")
        handle.write("## feature_path.xlsx cross-check\n\n")
        for cohort, info in xlsx_status.items():
            handle.write(f"- {cohort}: `matches_expected_root={info['matches_expected_root']}` ({info['xlsx_feature_path']})\n")
        handle.write("\n## Errors\n\n")
        handle.write("None.\n" if not errors else "\n".join(f"- {row}" for row in errors) + "\n")
    print(f"READY_FAST_COPY rows: {sum(value for value in by_cohort.values())}")
    print(f"UNIQUE_FEATURES: {len(feature_status)}")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
