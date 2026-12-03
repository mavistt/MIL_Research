"""Validate selected pilot HDF5 files without touching Test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for split in ("train", "val"):
        dataset = Uni2HHDF5Bags(args.manifest, args.data_root, split=split, task="NSCLC")
        for index in range(len(dataset)):
            item = dataset[index]
            features = item["features"].numpy()
            coords = item["coords"].numpy()
            rows.append({
                "slide_id": item["slide_id"],
                "split": split,
                "label": int(item["label"]),
                "patch_count_manifest": int(dataset.records[index].patch_count),
                "patch_count_loaded": int(features.shape[0]),
                "feature_dim": int(features.shape[1]),
                "coords_shape": list(coords.shape),
                "features_finite": bool(np.isfinite(features).all()),
                "coords_finite": bool(np.isfinite(coords).all()),
            })
    errors = []
    for row in rows:
        if row["patch_count_manifest"] != row["patch_count_loaded"]:
            errors.append(f"Patch count mismatch: {row['slide_id']}")
        if row["feature_dim"] != 1536 or row["coords_shape"][1] != 2:
            errors.append(f"Shape mismatch: {row['slide_id']}")
        if not row["features_finite"] or not row["coords_finite"]:
            errors.append(f"Non-finite values: {row['slide_id']}")
    result = {
        "status": "PASS" if not errors else "FAIL",
        "rows_loaded": len(rows),
        "counts_by_split_label": {
            split: {str(label): sum(row["split"] == split and row["label"] == label for row in rows) for label in (0, 1)}
            for split in ("train", "val")
        },
        "test_rows_loaded": 0,
        "errors": errors,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

