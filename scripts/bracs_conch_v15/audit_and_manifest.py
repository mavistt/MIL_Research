"""Audit BRACS CONCH v1.5 bags and build a patient-disjoint manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from openpyxl import load_workbook

HF_REVISION = "a511289348760870f0bb2ac397fb4134b0b04e52"
LABEL_MAP = {"N": "Benign", "PB": "Benign", "UDH": "Benign", "FEA": "Atypical", "ADH": "Atypical", "DCIS": "Malignant", "IC": "Malignant"}
CLASS_ID = {name: i for i, name in enumerate(("Benign", "Atypical", "Malignant"))}
SET_MAP = {"Training": "train", "Validation": "val", "Testing": "test"}
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_labels(path: Path) -> list[dict[str, Any]]:
    sheet = load_workbook(path, read_only=True, data_only=True)["WSI_Information"]
    values = list(sheet.iter_rows(values_only=True))
    header = {str(v).strip(): i for i, v in enumerate(values[0]) if v is not None}
    required = {"WSI Filename", "Patient Id", "WSI label", "Set"}
    if not required <= set(header):
        raise ValueError(f"Missing official BRACS columns: {required - set(header)}")
    rows = []
    for raw in values[1:]:
        slide = str(raw[header["WSI Filename"]]).strip() if raw[header["WSI Filename"]] is not None else ""
        label = str(raw[header["WSI label"]]).strip() if raw[header["WSI label"]] is not None else ""
        split_name = str(raw[header["Set"]]).strip() if raw[header["Set"]] is not None else ""
        if slide and label in LABEL_MAP and split_name in SET_MAP:
            rows.append({"slide_id": slide, "patient_id": str(raw[header["Patient Id"]]).strip(), "label_7": label, "label_3": LABEL_MAP[label], "numeric_label": CLASS_ID[LABEL_MAP[label]], "original_split": SET_MAP[split_name]})
    if len(rows) != 547 or len({r["slide_id"] for r in rows}) != 547:
        raise ValueError(f"Expected 547 unique official BRACS slides, got {len(rows)}")
    return rows


def patient_effective_split(rows: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, list[str]]]:
    patients: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        patients[row["patient_id"]].append(row)
    effective, overlaps = {}, {}
    for patient, items in patients.items():
        counts = Counter(item["original_split"] for item in items)
        splits = sorted(counts, key=lambda s: (-counts[s], SPLIT_PRIORITY[s]))
        chosen = splits[0]
        if len(counts) > 1:
            overlaps[patient] = sorted(counts, key=lambda s: SPLIT_PRIORITY[s])
        for item in items:
            effective[item["slide_id"]] = chosen
    return effective, overlaps


def audit_h5(feature_dir: Path, expected_ids: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inventory, problems = [], []
    for index, path in enumerate(sorted(feature_dir.glob("*.h5")), 1):
        slide = path.stem
        item: dict[str, Any] = {"slide_id": slide, "relative_path": str(path), "size_bytes": path.stat().st_size, "feature_dim": None, "bag_length": None, "coords_present": False, "coords_shape": None, "finite_features": False, "finite_coords": None, "magnification": None, "patch_size_px": None}
        if slide not in expected_ids:
            problems.append({"slide_id": slide, "kind": "extra_feature"})
            inventory.append(item)
            continue
        try:
            with h5py.File(path, "r") as handle:
                if "features" not in handle:
                    raise ValueError("missing features dataset")
                ds = handle["features"]
                shape = tuple(ds.shape)
                item["bag_length"] = int(shape[0]) if shape else None
                item["feature_dim"] = int(shape[1]) if len(shape) == 2 else None
                item["coords_present"] = "coords" in handle
                if "coords" in handle:
                    item["coords_shape"] = list(handle["coords"].shape)
                for key in ("magnification", "patch_size_px"):
                    if key in handle.attrs:
                        value = handle.attrs[key]
                        if isinstance(value, bytes):
                            value = value.decode("utf-8", errors="replace")
                        item[key] = value.item() if hasattr(value, "item") else value
                item["finite_features"] = True
                for start in range(0, int(shape[0]), 262144):
                    if not np.isfinite(np.asarray(ds[start:start + 262144])).all():
                        item["finite_features"] = False
                        break
                if "coords" in handle:
                    item["finite_coords"] = True
                    coords = handle["coords"]
                    for start in range(0, int(coords.shape[0]), 262144):
                        if not np.isfinite(np.asarray(coords[start:start + 262144])).all():
                            item["finite_coords"] = False
                            break
                if shape != (item["bag_length"], 768):
                    problems.append({"slide_id": slide, "kind": "feature_shape", "shape": list(shape)})
                if item["coords_present"] and item["coords_shape"] != [item["bag_length"], 2]:
                    problems.append({"slide_id": slide, "kind": "coords_shape", "shape": item["coords_shape"]})
                if not item["finite_features"]:
                    problems.append({"slide_id": slide, "kind": "nonfinite_features"})
                if item["finite_coords"] is False:
                    problems.append({"slide_id": slide, "kind": "nonfinite_coords"})
                if int(item["bag_length"]) <= 0:
                    problems.append({"slide_id": slide, "kind": "empty_bag"})
        except Exception as exc:
            problems.append({"slide_id": slide, "kind": type(exc).__name__, "message": str(exc)})
        inventory.append(item)
        if index % 50 == 0:
            print(f"audited_hdf5={index}", flush=True)
    found = {item["slide_id"] for item in inventory if item["slide_id"] in expected_ids}
    for slide in sorted(expected_ids - found):
        problems.append({"slide_id": slide, "kind": "missing_feature"})
    return inventory, problems


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["slide_id"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    data = root / "data/bracs_conch_v15/conch_v1_5/loc_path_data"
    labels_path = root / "data/bracs_conch_v15/official_labels/BRACS.xlsx"
    report = root / "reports/datasets/bracs_conch_v15"
    official = read_labels(labels_path)
    effective, overlaps = patient_effective_split(official)
    inventory, problems = audit_h5(data / "features/conch_v15/BRACS", {r["slide_id"] for r in official})
    by_id = {item["slide_id"]: item for item in inventory}
    manifest = []
    for row in official:
        item = by_id.get(row["slide_id"], {})
        manifest.append({"Task": "BRACS", "Cohort": "BRACS", "Numeric label": row["numeric_label"], "Label 3": row["label_3"], "Label 7": row["label_7"], "Slide ID": row["slide_id"], "Patient ID": row["patient_id"], "Source path": f"features/conch_v15/BRACS/{row['slide_id']}.h5", "Feature dimension": item.get("feature_dim"), "Split": effective[row["slide_id"]], "original_split": row["original_split"], "Patch count": item.get("bag_length")})
    write_csv(report / "bracs_manifest.csv", manifest)
    write_csv(report / "hdf5_inventory.csv", inventory)
    files = []
    for path in sorted(data.rglob("*")):
        if path.is_file() and ".cache" not in path.parts and not path.name.endswith(".lock"):
            files.append({"relative_path": str(path.relative_to(data)), "size_bytes": path.stat().st_size, "sha256": sha256(path) if path.suffix in {".csv", ".xlsx", ".json", ".md"} else ""})
    write_csv(report / "download_file_inventory.csv", files)
    lengths = np.asarray([int(r["Patch count"]) for r in manifest if r["Patch count"] is not None], dtype=float)
    effective_leakage = defaultdict(set)
    for row in manifest:
        effective_leakage[row["Patient ID"]].add(row["Split"])
    summary = {"dataset": "BRACS", "feature_source": "OzzyChen97/TC-SSA", "hf_revision": HF_REVISION, "feature_index_sha256": sha256(data / "metadata/file_index.csv"), "official_label_source": "BRACS official BRACS.xlsx / WSI_Information", "official_label_sha256": sha256(labels_path), "official_source_url": "https://www.bracs.icar.cnr.it/details/", "hdf5_count": len(inventory), "official_slide_count": len(official), "feature_slide_count": len({r["slide_id"] for r in inventory if r["slide_id"] in {x["slide_id"] for x in official}}), "feature_dimensions": dict(Counter(r["feature_dim"] for r in inventory)), "coordinates": dict(Counter("present" if r["coords_present"] else "missing" for r in inventory)), "finite_features_all": all(bool(r["finite_features"]) for r in inventory), "finite_coords_all": all(r["finite_coords"] is not False for r in inventory), "problems": problems, "raw_patient_split_leakage": overlaps, "effective_patient_split_leakage": {p: sorted(s) for p, s in effective_leakage.items() if len(s) > 1}, "effective_split_rule": "majority official split per patient; ties train > val > test", "raw_split_counts": dict(Counter(r["original_split"] for r in official)), "effective_split_counts": dict(Counter(r["Split"] for r in manifest)), "raw_split_label_counts": {s: dict(Counter(r["label_3"] for r in official if r["original_split"] == s)) for s in ("train", "val", "test")}, "effective_split_label_counts": {s: dict(Counter(r["Label 3"] for r in manifest if r["Split"] == s)) for s in ("train", "val", "test")}, "patient_count": len({r["patient_id"] for r in official}), "bag_length": {"min": int(lengths.min()), "median": float(np.median(lengths)), "mean": float(lengths.mean()), "p75": float(np.percentile(lengths, 75)), "p90": float(np.percentile(lengths, 90)), "p95": float(np.percentile(lengths, 95)), "max": int(lengths.max()), "empty": int((lengths == 0).sum())}, "three_class_mapping": LABEL_MAP, "three_class_ids": CLASS_ID, "no_raw_wsi_extensions": {ext: count for ext, count in Counter(p.suffix.lower() for p in (root / "data/bracs_conch_v15").rglob("*") if p.is_file() and ".cache" not in p.parts).items() if ext in {".svs", ".ndpi", ".tif", ".tiff", ".qpdata"}}}
    (report / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8")
    lines = ["# BRACS CONCH v1.5 data audit", "", f"HF revision: `{HF_REVISION}`", f"Official label SHA256: `{summary['official_label_sha256']}`", f"HDF5 files: {len(inventory)}; matched official slides: {summary['feature_slide_count']}", f"Feature dimensions: `{summary['feature_dimensions']}`; coordinates: `{summary['coordinates']}`", f"Official patient leakage: `{overlaps}`", f"Effective patient leakage: `{summary['effective_patient_split_leakage']}", "", "Three-class mapping: `Benign=N/PB/UDH`; `Atypical=FEA/ADH`; `Malignant=DCIS/IC`.", "", "| statistic | patches |", "|---|---:|"]
    for key, value in summary["bag_length"].items(): lines.append(f"| {key} | {value} |")
    lines += ["", "`bracs_manifest.csv` is the formal patient-disjoint manifest; `original_split` preserves the official split.", f"Problems recorded: {len(problems)}."]
    (report / "audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"problems": len(problems), "bag_length": summary["bag_length"], "manifest": str(report / "bracs_manifest.csv")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
