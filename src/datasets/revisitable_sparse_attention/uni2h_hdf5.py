"""On-demand UNI2-h HDF5 MIL adapter for the isolated ReSA-MIL workspace."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


EXPECTED_FEATURE_DIM = 1536


@dataclass(frozen=True)
class Uni2HRecord:
    task: str
    cohort: str
    label: int
    slide_id: str
    patient_id: str
    source_path: str
    split: str
    feature_dim: int
    patch_count: int


def _read_manifest(path: Path, split: str | None = None) -> list[Uni2HRecord]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "Task", "Cohort", "Numeric label", "Slide ID", "Patient ID",
            "Source path", "Feature dimension", "Split", "Patch count",
        }
        if reader.fieldnames is None:
            raise ValueError(f"Manifest is empty: {path}")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Manifest missing columns {sorted(missing)}: {path}")
        records = []
        for row in reader:
            # Filter before converting the label field. A Train/Val dataset
            # therefore never loads Test labels into the Python process.
            if split is not None and row["Split"] != split:
                continue
            records.append(
                Uni2HRecord(
                    task=row["Task"],
                    cohort=row["Cohort"],
                    label=int(row["Numeric label"]),
                    slide_id=row["Slide ID"],
                    patient_id=row["Patient ID"],
                    source_path=row["Source path"],
                    split=row["Split"],
                    feature_dim=int(row["Feature dimension"]),
                    patch_count=int(row["Patch count"]),
                )
            )
    return records


class Uni2HHDF5Bags(Dataset):
    """Read one variable-length UNI2-h bag per item without shared HDF5 handles.

    Files are opened and closed inside ``__getitem__``. This deliberately avoids
    sharing h5py handles across DataLoader worker processes.
    """

    def __init__(
        self,
        manifest: str | Path,
        data_root: str | Path,
        split: str | None = None,
        task: str | None = None,
        cohorts: Sequence[str] | None = None,
        expected_feature_dim: int = EXPECTED_FEATURE_DIM,
    ) -> None:
        self.manifest_path = Path(manifest)
        self.data_root = Path(data_root)
        self.expected_feature_dim = int(expected_feature_dim)
        records = _read_manifest(self.manifest_path, split=split)
        allowed_cohorts = None if cohorts is None else set(cohorts)
        self._records = [
            record
            for record in records
            if (task is None or record.task == task)
            and (allowed_cohorts is None or record.cohort in allowed_cohorts)
        ]
        if not self._records:
            raise ValueError(f"No records selected from {self.manifest_path}")
        for record in self._records:
            if record.feature_dim != self.expected_feature_dim:
                raise ValueError(
                    f"Manifest feature dimension mismatch for {record.slide_id}: "
                    f"{record.feature_dim} != {self.expected_feature_dim}"
                )
            if record.patch_count <= 0:
                raise ValueError(f"Manifest contains an empty bag: {record.slide_id}")

    @property
    def records(self) -> list[Uni2HRecord]:
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def _path(self, record: Uni2HRecord) -> Path:
        return self.data_root / record.source_path

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self._records[index]
        path = self._path(record)
        if not path.is_file():
            raise FileNotFoundError(f"Missing UNI2-h HDF5 for {record.slide_id}: {path}")
        with h5py.File(path, "r") as handle:
            if "features" not in handle or "coords" not in handle:
                raise ValueError(f"Missing features/coords datasets: {path}")
            features = np.asarray(handle["features"], dtype=np.float32)
            coords = np.asarray(handle["coords"])
        if features.ndim != 2 or features.shape[1] != self.expected_feature_dim:
            raise ValueError(f"Invalid features shape {features.shape}: {path}")
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"Invalid coords shape {coords.shape}: {path}")
        if features.shape[0] != coords.shape[0] or features.shape[0] == 0:
            raise ValueError(f"Invalid feature/coordinate rows: {path}")
        if not np.isfinite(features).all() or not np.isfinite(coords).all():
            raise ValueError(f"Non-finite features or coords: {path}")
        return {
            "features": torch.from_numpy(features),
            "coords": torch.from_numpy(coords.copy()),
            "label": torch.tensor(record.label, dtype=torch.long),
            "task": record.task,
            "cohort": record.cohort,
            "slide_id": record.slide_id,
            "patient_id": record.patient_id,
            "split": record.split,
        }


def collate_uni2h(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length bags while retaining coordinates and metadata."""
    if not batch:
        raise ValueError("Cannot collate an empty UNI2-h batch")
    feature_values = [item["features"] for item in batch]
    coord_values = [item["coords"] for item in batch]
    if not all(isinstance(value, torch.Tensor) and value.ndim == 2 for value in feature_values):
        raise TypeError("Each item must contain rank-2 feature tensor")
    if not all(isinstance(value, torch.Tensor) and value.ndim == 2 and value.shape[1] == 2 for value in coord_values):
        raise TypeError("Each item must contain rank-2 coordinate tensor with width 2")
    dim = int(feature_values[0].shape[1])
    if any(int(value.shape[1]) != dim for value in feature_values):
        raise ValueError("Feature dimensions differ within a batch")
    max_n = max(int(value.shape[0]) for value in feature_values)
    features = torch.zeros(len(batch), max_n, dim, dtype=torch.float32)
    coords = torch.zeros(len(batch), max_n, 2, dtype=coord_values[0].dtype)
    mask = torch.zeros(len(batch), max_n, dtype=torch.bool)
    for index, (feature, coord) in enumerate(zip(feature_values, coord_values)):
        if feature.shape[0] != coord.shape[0]:
            raise ValueError("Feature and coordinate lengths differ")
        n = int(feature.shape[0])
        features[index, :n] = feature.float()
        coords[index, :n] = coord
        mask[index, :n] = True
    return {
        "features": features,
        "coords": coords,
        "mask": mask,
        "label": torch.stack([item["label"].long() for item in batch]),
        "task": [str(item["task"]) for item in batch],
        "cohort": [str(item["cohort"]) for item in batch],
        "slide_id": [str(item["slide_id"]) for item in batch],
        "patient_id": [str(item["patient_id"]) for item in batch],
        "split": [str(item["split"]) for item in batch],
    }
