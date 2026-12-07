"""Variable-length BCNB-HER2 CSV adapter for CONCH v1 features.

The adapter deliberately reads only the requested split from the manifest.  It
never opens the held-out test split during training or validation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

EXPECTED_FEATURE_DIM = 512


@dataclass(frozen=True)
class BCNBRecord:
    dataset: str
    task: str
    split: str
    label: int
    label_name: str
    slide_id: str
    patient_id: str
    source_path: str
    feature_dim: int
    patch_count: int


def _read_manifest(path: Path, split: str | None = None) -> list[BCNBRecord]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "dataset", "task", "split", "label", "label_name", "slide_id",
            "patient_id", "source_path", "feature_dim", "patch_count",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Manifest missing required columns: {path}")
        records = []
        for row in reader:
            # Filter before converting the label. Test labels therefore remain
            # outside the training/validation process by construction.
            if split is not None and row["split"] != split:
                continue
            records.append(BCNBRecord(
                dataset=row["dataset"], task=row["task"], split=row["split"],
                label=int(row["label"]), label_name=row["label_name"],
                slide_id=row["slide_id"], patient_id=row["patient_id"],
                source_path=row["source_path"], feature_dim=int(row["feature_dim"]),
                patch_count=int(row["patch_count"]),
            ))
    if not records:
        raise ValueError(f"No records selected from {path} split={split!r}")
    return records


class BCNBConchCSVBags(Dataset):
    """Read one BCNB WSI bag at a time from CONCH v1 CSV files."""

    def __init__(self, manifest: str | Path, data_root: str | Path,
                 split: str | None = None,
                 task: str | None = None,
                 expected_feature_dim: int = EXPECTED_FEATURE_DIM) -> None:
        self.manifest_path = Path(manifest)
        self.data_root = Path(data_root)
        self.expected_feature_dim = int(expected_feature_dim)
        self._records = _read_manifest(self.manifest_path, split=split)
        if task is not None:
            self._records = [record for record in self._records if record.task == task]
        for record in self._records:
            if record.feature_dim != self.expected_feature_dim:
                raise ValueError(f"Feature dimension mismatch for {record.slide_id}")
            if record.patch_count <= 0:
                raise ValueError(f"Empty bag in manifest: {record.slide_id}")

    @property
    def records(self) -> list[BCNBRecord]:
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self._records[index]
        path = self.data_root / record.source_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing CONCH CSV: {path}")
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            expected = [str(i) for i in range(self.expected_feature_dim)] + ["patch_name"]
            if reader.fieldnames != expected:
                raise ValueError(f"Unexpected CSV header in {path}: {reader.fieldnames}")
            features: list[list[float]] = []
            coords: list[tuple[int, int]] = []
            patch_names: list[str] = []
            seen: set[str] = set()
            for row in reader:
                name = row["patch_name"]
                if name in seen:
                    raise ValueError(f"Duplicate patch_name in {path}: {name}")
                seen.add(name)
                stem = name.rsplit("/", 1)[-1].removesuffix(".jpg")
                pieces = stem.split("_")
                if len(pieces) != 4 or not all(piece.isdigit() for piece in pieces):
                    raise ValueError(f"Cannot parse patch coordinates: {name}")
                coords.append((int(pieces[2]), int(pieces[3])))
                patch_names.append(name)
                values = [float(row[str(i)]) for i in range(self.expected_feature_dim)]
                features.append(values)
        array = np.asarray(features, dtype=np.float32)
        coord_array = np.asarray(coords, dtype=np.int64)
        if array.ndim != 2 or array.shape[1] != self.expected_feature_dim or array.shape[0] == 0:
            raise ValueError(f"Invalid feature shape {array.shape}: {path}")
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite feature value: {path}")
        if array.shape[0] != record.patch_count:
            raise ValueError(f"Patch count mismatch for {record.slide_id}: {array.shape[0]} != {record.patch_count}")
        return {
            "features": torch.from_numpy(array),
            "coords": torch.from_numpy(coord_array),
            "patch_names": patch_names,
            "label": torch.tensor(record.label, dtype=torch.long),
            "task": record.task, "dataset": record.dataset,
            "cohort": "BCNB-HER2",
            "slide_id": record.slide_id, "patient_id": record.patient_id,
            "split": record.split,
        }


def collate_bcnb(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    features = [item["features"] for item in batch]
    coords = [item["coords"] for item in batch]
    dim = int(features[0].shape[1])
    max_n = max(int(value.shape[0]) for value in features)
    padded = torch.zeros(len(batch), max_n, dim, dtype=torch.float32)
    coord_pad = torch.zeros(len(batch), max_n, 2, dtype=torch.long)
    mask = torch.zeros(len(batch), max_n, dtype=torch.bool)
    for i, (value, coord) in enumerate(zip(features, coords)):
        n = int(value.shape[0])
        padded[i, :n] = value
        coord_pad[i, :n] = coord
        mask[i, :n] = True
    return {
        "features": padded, "coords": coord_pad, "mask": mask,
        "label": torch.stack([item["label"] for item in batch]),
        "task": [item["task"] for item in batch],
        "dataset": [item["dataset"] for item in batch],
        "cohort": [item["cohort"] for item in batch],
        "slide_id": [item["slide_id"] for item in batch],
        "patient_id": [item["patient_id"] for item in batch],
        "split": [item["split"] for item in batch],
        "patch_names": [item["patch_names"] for item in batch],
    }
