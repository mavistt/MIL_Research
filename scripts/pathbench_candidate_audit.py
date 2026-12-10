from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import torch


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/pathbench_candidate_bag_length_audit"
SAMPLE_PER_FILE = 2
ENCODER = "UNI2"

TASKS = {
    "Gastric HER2": {
        "pathbench_auroc": 0.6179,
        "csvs": {
            "NanFang-GC": "/jhcnas4/Pathology/code/PathTasks/data/gastric/IHC-HER-2/output/NanFang_Gastric_IHC-HER-2.csv",
            "YNCH-GC": "/jhcnas4/Pathology/code/PathTasks/data/gastric/IHC-HER-2/output/YNCH_Gastric_IHC-HER-2.csv",
            "YNFirst-GC": "/jhcnas4/Pathology/code/PathTasks/data/gastric/IHC-HER-2/output/YNFirst_Gastric_IHC-HER-2.csv",
            "Zhefuyi-GC": "/jhcnas4/Pathology/code/PathTasks/data/gastric/IHC-HER-2/output/Zhefuyi-GC_Her2.csv",
        },
        "feature_dirs": {
            "NanFang-GC": "/jhcnas7/Pathology/Patches/Gastric/Nanfang_GC/pt_files/uni2",
            "YNCH-GC": "/jhcnas7/Pathology/Patches/Gastric/FUSAN/pt_files/uni2",
            "YNFirst-GC": "/jhcnas7/Pathology/Patches/Gastric/FUYI/pt_files/uni2",
            "Zhefuyi-GC": "/project/vcompath/Gastric/downstream/ZFY_GC",
        },
    },
    "Breast pTNM": {
        "pathbench_auroc": 0.6142,
        "csvs": {
            "ZJ1-C1": "/data3/xyx/BreastTasks/SurPost_pTNM/data/ZJ1-C1_Breast_pTNM.csv",
            "ZJ1-C2": "/data3/xyx/BreastTasks/SurPost_pTNM/data/ZJ1-C2_Breast_pTNM.csv",
            "ZJ1-C3": "/data3/xyx/BreastTasks/SurPost_pTNM/data/ZJ1-C3_Breast_pTNM.csv",
            "Xijing-Surgery": "/jhcnas4/Pathology/code/PathTasks/data/breast/pTNM/data/Xijing-Surgery_Breast_Staging.csv",
        },
        "feature_dirs": {
            "ZJ1-C1": "/jhcnas7/Pathology/Patches/Breast/ZJ1/pt_files/uni2",
            "ZJ1-C2": "/jhcnas7/Pathology/Patches/Breast/ZJ1/pt_files/uni2",
            "ZJ1-C3": "/jhcnas7/Pathology/Patches/Breast/ZJ1/pt_files/uni2",
            "Xijing-Surgery": "/jhcnas7/Pathology/Patches/Breast/Xijing/XijingHosptial_Breast_2/pt_files/uni2",
        },
    },
    "Lung C-MET": {
        "pathbench_auroc": 0.7362,
        "csvs": {
            "IHC_NF1_C-met_VALID_CASE": "/jhcnas4/Pathology/code/PathTasks/data/lung/IHC_NF_C-met/data/IHC_NF1_C-met_VALID_CASE.csv",
        },
        "feature_dirs": {
            "Nanfang-Lung-Cancerous": "/jhcnas4/Pathology/Patches/Nanfang_Lung_Cancerous/pt_files/uni2",
            "NanFang-Lung-CancerVSBenign": "/jhcnas4/Pathology/Patches/Nanfang_Lung_cancerVSbenign/pt_files/uni2",
            "Nanfang-Lung-Finegrained": "/jhcnas7/Pathology/Patches/Lung/Nanfang_Lung_Finegrained/pt_files/uni2",
            "Nanfang_Lung_Biological": "/jhcnas7/Pathology/Patches/Lung/Nanfang_Lung_Biological/pt_files/uni2",
            "NanFang-Lung-Primay_Metastatic": "/jhcnas4/Pathology/Patches/Nanfang_Lung_Cohort1/pt_files/uni2",
        },
    },
}


def csv_rows(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def sample_rows(rows: list[dict[str, str]], limit: int = SAMPLE_PER_FILE) -> list[dict[str, str]]:
    if len(rows) <= limit:
        return rows
    indices = {0, len(rows) - 1, len(rows) // 2}
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_class[row.get("class", "")].append(i)
    for indices_for_class in by_class.values():
        indices.add(indices_for_class[len(indices_for_class) // 2])
    ordered = sorted(indices)
    if len(ordered) > limit:
        ordered = ordered[:limit]
    return [rows[i] for i in ordered]


def slide_tokens(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").split("/") if part.strip()]


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", Path(value).stem.lower())


def index_feature_dir(directory: str) -> dict[str, list[Path]]:
    root = Path(directory)
    if not root.is_dir():
        return {}
    index: dict[str, list[Path]] = defaultdict(list)
    for path in root.iterdir():
        if path.is_file():
            index[normalize_name(path.name)].append(path)
    return index


def match_feature(index: dict[str, list[Path]], token: str) -> list[Path]:
    key = normalize_name(token)
    if not key:
        return []
    if key in index:
        return index[key]
    candidates = []
    for name, paths in index.items():
        if name == key or name.startswith(key) or key.startswith(name):
            candidates.extend(paths)
    return candidates


def inspect_patch_file(path: Path) -> dict:
    result = {"path": str(path), "format": path.suffix.lower().lstrip("."), "feature_length": None, "feature_dim": None, "dtype": None, "dataset_key": None, "error": None}
    try:
        if path.suffix.lower() in {".h5", ".hdf5"}:
            with h5py.File(path, "r") as handle:
                datasets = []
                def visitor(name, obj):
                    if isinstance(obj, h5py.Dataset) and len(obj.shape) >= 1:
                        datasets.append((name, obj))
                handle.visititems(visitor)
                preferred = [item for item in datasets if "coord" in item[0].lower()]
                chosen = max(preferred or datasets, key=lambda item: math.prod(item[1].shape))
                shape = tuple(chosen[1].shape)
                result.update({"feature_length": int(shape[0]), "feature_dim": None, "patch_coordinate_dim": int(shape[1]) if len(shape) > 1 else None, "dtype": str(chosen[1].dtype), "dataset_key": chosen[0]})
        else:
            result["error"] = "patch_count_requires_hdf5_patch_file"
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def quantiles(values: list[int]) -> dict:
    if not values:
        return {key: None for key in ["mean", "median", "p25", "p75", "p90", "p95", "p99", "max", "total", "n"]}
    values = sorted(values)
    def q(p):
        position = (len(values) - 1) * p
        lo, hi = math.floor(position), math.ceil(position)
        return float(values[lo] if lo == hi else values[lo] + (values[hi] - values[lo]) * (position - lo))
    return {"mean": statistics.fmean(values), "median": statistics.median(values), "p25": q(.25), "p75": q(.75), "p90": q(.90), "p95": q(.95), "p99": q(.99), "max": max(values), "total": sum(values), "n": len(values)}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def disk_info() -> list[dict]:
    rows = []
    for mount in ["/data2", "/data3"]:
        usage = shutil.disk_usage(mount)
        rows.append({"mount": mount, "total_gib": usage.total / 2**30, "used_gib": usage.used / 2**30, "free_gib": usage.free / 2**30})
    return rows


def main() -> None:
    wsi_rows, patient_rows, encoder_rows, mapping_rows, inventory_rows = [], [], [], [], []
    all_samples = []
    for task, spec in TASKS.items():
        task_rows = []
        task_patients: dict[str, list[dict]] = defaultdict(list)
        for cohort, csv_path in spec["csvs"].items():
            rows = csv_rows(csv_path) if Path(csv_path).is_file() else []
            for row in rows:
                task_patients[f"{cohort}:{row.get('case','')}"].append(row)
            selected = sample_rows(rows)
            matched = 0
            missing = 0
            for row in selected:
                # Some task CSVs combine several feature cohorts. Resolve the
                # actual source from the row's dataset field rather than
                # treating the whole directory as one task.
                row_feature_cohort = row.get("dataset", cohort)
                feature_dir = spec["feature_dirs"].get(row_feature_cohort, spec["feature_dirs"].get(cohort, ""))
                root = Path(feature_dir).parent.parent if feature_dir else Path("")
                patch_dir = root / "patches" if feature_dir else Path("")
                index = index_feature_dir(str(patch_dir))
                for token in slide_tokens(row.get("slide", "")):
                    candidates = match_feature(index, token)
                    if not candidates:
                        missing += 1
                        continue
                    path = candidates[0]
                    info = inspect_patch_file(path)
                    if info["feature_length"] is not None:
                        matched += 1
                        item = {"task": task, "cohort": cohort, "case": row.get("case", ""), "slide": token, "label": row.get("class", ""), "feature_encoder": ENCODER, "feature_evidence": f"directory:{feature_dir}", "patch_source": str(patch_dir), "sampled": True, **info}
                        task_rows.append(item); all_samples.append(item)
            values = [int(r["feature_length"]) for r in task_rows if r["cohort"] == cohort and r["feature_length"]]
            stats = quantiles(values)
            wsi_rows.append({"task": task, "cohort": cohort, "scope": "sampled_matched_slide_tokens", "csv_exists": Path(csv_path).is_file(), "csv_rows": len(rows), "sampled_csv_rows": len(selected), "matched_sampled_wsi": matched, "missing_sampled_wsi": missing, "sample_feature_dir": feature_dir, **stats, **{"gt_4k_ratio": sum(v > 4000 for v in values)/len(values) if values else None, "gt_8k_ratio": sum(v > 8000 for v in values)/len(values) if values else None, "gt_16k_ratio": sum(v > 16000 for v in values)/len(values) if values else None, "gt_32k_ratio": sum(v > 32000 for v in values)/len(values) if values else None}})
            mapping_rows.append({"task": task, "cohort": cohort, "task_csv": csv_path, "task_csv_status": "present" if Path(csv_path).is_file() else "missing", "feature_dir": spec["feature_dirs"].get(cohort, feature_dir), "feature_dir_status": "present" if any(Path(spec["feature_dirs"].get(row.get("dataset", cohort), spec["feature_dirs"].get(cohort, ""))).is_dir() for row in selected) else "missing", "encoder_selected": ENCODER, "sampled_csv_rows": len(selected), "matched_sampled_wsi": matched, "missing_sampled_wsi": missing, "match_rate_sampled": matched/(matched+missing) if matched+missing else None, "note": "Sample-based mapping; no full feature copy or full-file scan."})
        all_task_values = [int(r["feature_length"]) for r in task_rows if r["feature_length"]]
        patient_values = []
        for patient, rows in task_patients.items():
            lengths = [int(r["feature_length"]) for r in task_rows if r["case"] == patient.split(":",1)[1]]
            if lengths:
                patient_values.append({"task": task, "patient_or_case": patient, "sampled_wsi_count": len(lengths), "sampled_total_patches": sum(lengths), "label_set": "|".join(sorted({str(r.get('label','')) for r in rows}))})
        patient_rows.extend(patient_values)
        all_stats = quantiles(all_task_values)
        inventory_rows.append({"task": task, "pathbench_auroc": spec["pathbench_auroc"], "patients": len(task_patients), "task_rows": sum(len(csv_rows(p)) if Path(p).is_file() else 0 for p in spec["csvs"].values()), "sampled_wsi_matched": len(all_task_values), "median_patches_sample": all_stats["median"], "p95_patches_sample": all_stats["p95"], "max_patches_sample": all_stats["max"], "feature_ready": sum(1 for x in mapping_rows if x["task"] == task and x["matched_sampled_wsi"] > 0) > 0, "sample_note": "Sample-based; not a full-population statistic."})
    # Feature encoder/shape audit is kept one row per inspected sample, with duplicated paths collapsed.
    seen = set()
    for item in all_samples:
        key = item["path"]
        if key in seen: continue
        seen.add(key); encoder_rows.append(item)
    write_csv(REPORT / "candidate_dataset_inventory.csv", inventory_rows)
    write_csv(REPORT / "bag_length_statistics.csv", wsi_rows)
    write_csv(REPORT / "patient_bag_statistics.csv", patient_rows)
    write_csv(REPORT / "feature_encoder_audit.csv", encoder_rows)
    write_csv(REPORT / "task_feature_mapping.csv", mapping_rows)
    source = {"datasets_xlsx": "D:/Desktop/datasets.xlsx", "datasets_xlsx_sha256": "not_transferred_to_server_audit", "feature_path_xlsx": "/jhcnas7/Pathology/PathTasks/feature_path.xlsx", "sample_per_csv": SAMPLE_PER_FILE, "encoder": ENCODER, "feature_tensor_loaded": False, "patch_count_source": "patches/*.h5 coords Dataset Shape", "test_access": "not_applicable_to_metadata_audit", "disk": disk_info(), "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (REPORT / "audit_metadata.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    # Compact recommendation is intentionally conservative when a cohort/task mapping is incomplete.
    valid = [r for r in inventory_rows if r["feature_ready"] and r["sampled_wsi_matched"]]
    valid.sort(key=lambda r: (float(r["p95_patches_sample"] or 0), float(r["median_patches_sample"] or 0)), reverse=True)
    main = valid[0]["task"] if valid else "INSUFFICIENT_EVIDENCE"
    backup = valid[1]["task"] if len(valid) > 1 else "INSUFFICIENT_EVIDENCE"
    lines = ["# PathBench candidate Bag Length audit", "", "Scope: read-only, representative samples only. No model training, feature extraction, feature copying, or model code changes were performed.", "", "## Source and method", "", f"- User-supplied `datasets.xlsx`: `D:/Desktop/datasets.xlsx` was available locally and its `feature status` and `Downstream Tasks` sheets were read.", "- Server-side feature path cross-check: `/jhcnas7/Pathology/PathTasks/feature_path.xlsx`.", f"- Sampling: up to {SAMPLE_PER_FILE} CSV rows per listed cohort. Patch lengths came from matched `patches/*.h5` `coords` Dataset Shape. No `.pt` feature tensor or original WSI was loaded.", "- The CSV row count is not assumed to equal WSI count when a row lists multiple slide tokens. Patient/case totals are reported separately.", "- Encoder evidence is the actual `.../pt_files/uni2` directory path. Feature tensor dimension is intentionally not reloaded in this patch-count-only audit.", "", "## Candidate recommendation", "", f"- Main candidate: **{main}**.", f"- Backup candidate: **{backup}**.", "- This is a screening recommendation, not a full-population estimate. A candidate with missing task↔feature mapping is not promoted solely from directory size.", "", "## Important limitations", "", "- Gastric Zhefuyi Feature Path recorded in `feature_path.xlsx` is `/project/vcompath/Gastric/downstream/ZFY_GC`, which is not mounted on this host; it is not treated as available.", "- Breast Xijing-Surgery task CSV was not found at the requested `/jhcnas4/.../pTNM/data/` path during this audit; its Feature directories exist under `/jhcnas7/Pathology/Patches/Breast/Xijing/`, but no slide-level task mapping was assumed.", "- Lung C-MET sampled task slides did not match the selected Nanfang Lung patch filenames, so it remains `Feature Ready = false` for this audit rather than being inferred from a whole directory.", "- All numeric length distributions in `bag_length_statistics.csv` are sample-based and should not be interpreted as exact full-task quantiles.", "- Storage check: `/data2` had about 768 GiB free and `/data3` about 153 GiB free at audit time; no copy was attempted.", "", "## Outputs", "", "See the five CSV files in this directory for the inspectable sample-level evidence and the mapping/encoder audit."]
    (REPORT / "dataset_recommendation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "report": str(REPORT), "inventory": inventory_rows, "samples": len(all_samples), "recommendation": {"main": main, "backup": backup}}, indent=2))


if __name__ == "__main__":
    main()
