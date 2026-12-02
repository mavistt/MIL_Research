"""Audit public feature indexes without downloading complete feature bags.

This script deliberately audits only the Hugging Face repository tree. HDF5
payload inspection is opt-in and is not attempted by default, because the
candidate repositories may require an authenticated, accepted dataset access
agreement. It never downloads a complete cohort.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urljoin
from urllib.request import Request, urlopen


TARGET_COHORTS = ("TCGA-LUAD", "TCGA-LUSC", "TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP")
PATIENT_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")

SOURCES: dict[str, dict[str, Any]] = {
    "UNI2-h": {
        "repo": "sofieneb/uni2h_features",
        "feature_dim": 1536,
        "patch_size": "256x256",
        "magnification": "20X",
        "license": "CC BY-NC-ND 4.0",
    },
    "CONCH v1.5": {
        "repo": "sofieneb/conch_v15_features",
        "feature_dim": 768,
        "patch_size": "512x512",
        "magnification": "20X",
        "license": "CC BY-NC-ND 4.0",
    },
}


def fetch_json(url: str) -> tuple[Any, dict[str, str]]:
    request = Request(url, headers={"User-Agent": "MIL-Research-ReSA-audit/1.0"})
    with urlopen(request, timeout=90) as response:  # noqa: S310 - fixed HTTPS URLs
        payload = json.loads(response.read().decode("utf-8"))
        headers = {key.lower(): value for key, value in response.headers.items()}
    return payload, headers


def fetch_tree(repo: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    items: list[dict[str, Any]] = []
    while url:
        payload, headers = fetch_json(url)
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected tree response for {repo}: {type(payload).__name__}")
        items.extend(payload)
        link = headers.get("link", "")
        match = re.search(r"<([^>]+)>;\s*rel=\"next\"", link)
        url = urljoin(url, match.group(1)) if match else ""
    return items


def parse_slide_id(path: str) -> str:
    return Path(path).stem


def parse_patient_id(slide_id: str) -> str:
    match = PATIENT_RE.match(slide_id)
    return match.group(1) if match else "UNRESOLVED"


def target_file_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        item
        for item in items
        if item.get("type") == "file"
        and str(item.get("path", "")).endswith(".h5")
        and any(f"TCGA/{cohort}/" in str(item.get("path", "")) for cohort in TARGET_COHORTS)
    ]


def cohort_from_path(path: str) -> str:
    parts = path.split("/")
    return parts[1] if len(parts) > 1 else "UNRESOLVED"


def build_inventory(source_name: str, source: dict[str, Any], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in sorted(target_file_items(items), key=lambda value: str(value["path"])):
        path = str(item["path"])
        cohort = cohort_from_path(path)
        slide_id = parse_slide_id(path)
        rows.append(
            {
                "Dataset": source_name,
                "Cohort": cohort,
                "Slide ID": slide_id,
                "Patient ID": parse_patient_id(slide_id),
                "Label": cohort.removeprefix("TCGA-"),
                "Feature dimension": source["feature_dim"],
                "Patch count": "",
                "Coordinates availability": "declared_by_card; payload_not_inspected",
                "File availability": "remote_indexed; hdf5_access_gated",
                "Source path": path,
                "Remote size bytes": item.get("size", ""),
                "Patch count status": "not_audited_without_hdf5_access",
            }
        )
    return rows


def summarize(source: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    h5_items = [item for item in items if item.get("type") == "file" and str(item.get("path", "")).endswith(".h5")]
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in h5_items:
        path = str(item["path"])
        parts = path.split("/")
        root = parts[0] if parts else "UNRESOLVED"
        cohort = parts[1] if len(parts) > 1 else "UNRESOLVED"
        groups.setdefault(f"{root}/{cohort}", []).append(item)
    return {
        "repo": source["repo"],
        "h5_count": len(h5_items),
        "groups": {
            key: {"count": len(values), "bytes": sum(int(value.get("size", 0)) for value in values)}
            for key, values in sorted(groups.items())
        },
        "target_counts": {
            cohort: sum(1 for item in h5_items if f"TCGA/{cohort}/" in str(item.get("path", "")))
            for cohort in TARGET_COHORTS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for source_name, source in SOURCES.items():
        items = fetch_tree(source["repo"])
        summaries[source_name] = summarize(source, items)
        all_rows.extend(build_inventory(source_name, source, items))

    inventory_path = args.output_dir / "feature_inventory.csv"
    fieldnames = list(all_rows[0].keys()) if all_rows else []
    with inventory_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    metadata = {
        "target_cohorts": list(TARGET_COHORTS),
        "hdf5_sample_audit": {
            "status": "blocked_by_huggingface_dataset_access_gate",
            "attempted": True,
            "payloads_downloaded": 0,
            "not_claimed": ["HDF5 integrity", "dataset shapes", "attributes", "patch counts", "NaN/Inf scan", "empty bags"],
        },
        "sources": summaries,
        "inventory_rows": len(all_rows),
    }
    (args.output_dir / "feature_index_summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
