"""Inspect one authenticated HDF5 feature sample without training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def json_value(value: object) -> object:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with h5py.File(args.input, "r") as handle:
        datasets = {
            key: {
                "shape": list(handle[key].shape),
                "dtype": str(handle[key].dtype),
            }
            for key in handle.keys()
            if isinstance(handle[key], h5py.Dataset)
        }
        attrs = {str(key): json_value(value) for key, value in handle.attrs.items()}
        features = np.asarray(handle["features"][:])
        coords = np.asarray(handle["coords"][:])

    result = {
        "file": str(args.input),
        "size_bytes": args.input.stat().st_size,
        "sha256": sha256(args.input),
        "datasets": datasets,
        "attributes": attrs,
        "features": {
            "empty": bool(features.shape[0] == 0),
            "finite": bool(np.isfinite(features).all()),
            "min": float(features.min()) if features.size else None,
            "max": float(features.max()) if features.size else None,
        },
        "coordinates": {
            "finite": bool(np.isfinite(coords).all()),
            "shape_matches_features": bool(coords.shape == (features.shape[0], 2)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
