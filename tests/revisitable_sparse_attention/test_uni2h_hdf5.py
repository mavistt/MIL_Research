from __future__ import annotations

import csv
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h


def _write_manifest(path: Path, rows: list[dict]) -> None:
    fields = [
        "Task", "Cohort", "Numeric label", "Slide ID", "Patient ID",
        "Source path", "Remote size bytes", "Feature dimension", "Split",
        "Patient WSI count", "Patient total Patch count", "Patch count",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _row(name: str, label: int = 0, n: int = 3) -> dict:
    return {
        "Task": "NSCLC",
        "Cohort": "TCGA-LUAD",
        "Numeric label": str(label),
        "Slide ID": name,
        "Patient ID": f"TCGA-00-{name}",
        "Source path": f"TCGA/TCGA-LUAD/{name}.h5",
        "Remote size bytes": "0",
        "Feature dimension": "1536",
        "Split": "train",
        "Patient WSI count": "1",
        "Patient total Patch count": str(n),
        "Patch count": str(n),
    }


def _write_h5(root: Path, name: str, n: int = 3, dim: int = 1536, coords_dim: int = 2, nan: bool = False) -> None:
    path = root / "TCGA" / "TCGA-LUAD" / f"{name}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    features = np.ones((n, dim), dtype=np.float32)
    coords = np.zeros((n, coords_dim), dtype=np.int64)
    if nan:
        features[0, 0] = np.nan
    with h5py.File(path, "w") as handle:
        handle.create_dataset("features", data=features)
        handle.create_dataset("coords", data=coords)


def test_reads_float32_features_coordinates_and_metadata(tmp_path: Path) -> None:
    _write_h5(tmp_path, "slide_a", n=4)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [_row("slide_a", label=1, n=4)])
    item = Uni2HHDF5Bags(manifest, tmp_path, split="train")[0]
    assert item["features"].shape == (4, 1536)
    assert item["features"].dtype == torch.float32
    assert item["coords"].shape == (4, 2)
    assert item["label"].item() == 1
    assert item["slide_id"] == "slide_a"


def test_collate_pads_variable_length_bags(tmp_path: Path) -> None:
    _write_h5(tmp_path, "slide_a", n=2)
    _write_h5(tmp_path, "slide_b", n=5)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [_row("slide_a", n=2), _row("slide_b", n=5)])
    dataset = Uni2HHDF5Bags(manifest, tmp_path)
    batch = collate_uni2h([dataset[0], dataset[1]])
    assert batch["features"].shape == (2, 5, 1536)
    assert batch["coords"].shape == (2, 5, 2)
    assert batch["mask"].tolist() == [[True, True, False, False, False], [True] * 5]


def test_worker_safe_dataloader(tmp_path: Path) -> None:
    _write_h5(tmp_path, "slide_a", n=2)
    _write_h5(tmp_path, "slide_b", n=4)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [_row("slide_a", n=2), _row("slide_b", n=4)])
    loader = DataLoader(Uni2HHDF5Bags(manifest, tmp_path), batch_size=1, num_workers=2, collate_fn=collate_uni2h)
    batches = list(loader)
    assert len(batches) == 2
    assert all(batch["features"].shape[0] == 1 for batch in batches)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"dim": 1024}, "Invalid features shape"),
        ({"coords_dim": 3}, "Invalid coords shape"),
        ({"n": 0}, "Invalid feature/coordinate rows"),
        ({"nan": True}, "Non-finite features or coords"),
    ],
)
def test_invalid_hdf5_fails_closed(tmp_path: Path, kwargs: dict, message: str) -> None:
    _write_h5(tmp_path, "bad", **kwargs)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [_row("bad", n=max(1, kwargs.get("n", 3)))])
    dataset = Uni2HHDF5Bags(manifest, tmp_path)
    with pytest.raises(ValueError, match=message):
        _ = dataset[0]


def test_missing_datasets_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "TCGA" / "TCGA-LUAD" / "missing.h5"
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("features", data=np.ones((2, 1536), dtype=np.float32))
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [_row("missing", n=2)])
    with pytest.raises(ValueError, match="Missing features/coords"):
        _ = Uni2HHDF5Bags(manifest, tmp_path)[0]
