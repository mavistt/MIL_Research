"""Build locked BCNB-HER2 manifests from official split IDs and labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _cell_value(cell: ET.Element, shared: list[str]) -> str:
    kind = cell.attrib.get("t")
    value = cell.find("m:v", NS)
    if kind == "inlineStr":
        return "".join(node.text or "" for node in cell.findall(".//m:t", NS))
    if value is None:
        return ""
    text = value.text or ""
    return shared[int(text)] if kind == "s" else text


def read_clinical(path: Path) -> dict[str, dict[str, str]]:
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.text or "" for node in item.findall(".//m:t", NS)) for item in root.findall("m:si", NS)]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relmap = {item.attrib["Id"]: item.attrib["Target"] for item in rels}
        sheet = next(iter(workbook.find("m:sheets", NS)))
        target = relmap[sheet.attrib["{%s}id" % NS["r"]]].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        root = ET.fromstring(archive.read(target))
        rows = root.findall(".//m:sheetData/m:row", NS)
        header = [_cell_value(cell, shared) for cell in rows[0].findall("m:c", NS)]
        result = {}
        for row in rows[1:]:
            values = [_cell_value(cell, shared) for cell in row.findall("m:c", NS)]
            result[values[0]] = dict(zip(header, values))
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    data = root / "data/bcnb_her2_conch_v1"
    report = root / "reports/datasets/bcnb_her2"
    report.mkdir(parents=True, exist_ok=True)
    clinical_path = data / "labels_source/official/preprocessed-type-0.xlsx"
    feature_manifest_path = data / "loc_path_data/metadata/feature_manifest.json"
    clinical = read_clinical(clinical_path)
    if set(clinical) != {str(i) for i in range(1, 1059)}:
        raise RuntimeError("Official clinical table does not contain exactly p_id 1..1058")
    if set(clinical[next(iter(clinical))]) < {"p_id", "is_her2_negative"}:
        raise RuntimeError("Official clinical table lacks is_her2_negative")
    split_sets: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        source = data / f"splits_source/official/{split}-type-0.json"
        rows = json.loads(source.read_text(encoding="utf-8"))
        ids = {str(item["id"]) for item in rows}
        if len(ids) != len(rows) and split == "test":
            # JSON is patch-level; duplicate IDs are expected. The WSI set is
            # what defines the official patient-level split.
            pass
        split_sets[split] = ids
    if set().union(*split_sets.values()) != set(clinical):
        raise RuntimeError("Official split IDs do not cover the clinical table")
    if any(split_sets[a] & split_sets[b] for a in split_sets for b in split_sets if a < b):
        raise RuntimeError("Official split IDs overlap")
    with feature_manifest_path.open(encoding="utf-8") as handle:
        feature_manifest = json.load(handle)
    patch_counts = {str(item["slide_id"].removeprefix("BCNB-")): int(item["feature_shape"][0]) for item in feature_manifest if item.get("slide_id", "").startswith("BCNB-")}
    if len(patch_counts) != 1058:
        raise RuntimeError(f"Feature manifest BCNB coverage is {len(patch_counts)}, expected 1058")
    rows = []
    for patient_id in sorted(clinical, key=int):
        negative = int(float(clinical[patient_id]["is_her2_negative"]))
        label = 1 - negative
        split = next(name for name, ids in split_sets.items() if patient_id in ids)
        rows.append({"dataset": "BCNB-HER2", "task": "HER2_binary", "split": split, "label": label,
                     "label_name": "HER2_positive" if label else "HER2_negative", "slide_id": f"BCNB-{patient_id}",
                     "patient_id": patient_id, "source_path": f"features/conch_v1/bcnb_csv/{patient_id}.csv",
                     "feature_dim": 512, "patch_count": patch_counts[patient_id]})
    fields = list(rows[0])
    out = report / "bcnb_her2_conch_v1_manifest.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    for split in ("train", "val", "test"):
        split_out = report / f"bcnb_her2_conch_v1_{split}_manifest.csv"
        with split_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(row for row in rows if row["split"] == split)
    summary = {"dataset": "BCNB-HER2", "label_source": str(clinical_path), "label_source_sha256": sha256(clinical_path),
               "official_split_sources": {split: str(data / f"splits_source/official/{split}-type-0.json") for split in split_sets},
               "official_split_counts": {split: len(ids) for split, ids in split_sets.items()},
               "total_patients": len(rows), "label_counts": dict(Counter(row["label_name"] for row in rows)),
               "feature_manifest_sha256": sha256(feature_manifest_path), "test_labels_used_for_training": False,
               "notes": "Official JSON labels were not used; only their WSI split membership was used. HER2 labels come from is_her2_negative in the official clinical table."}
    (report / "manifest_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
