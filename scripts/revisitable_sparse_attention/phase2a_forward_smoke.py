"""Run real Train/Val UNI2-h loader and MIL forward smoke tests.

This script intentionally excludes Test records.  It selects the smallest and
largest available Train/Val bag in each cohort, validates an on-demand read,
checks a multi-worker DataLoader, and performs untrained Mean Pooling and
TorchMIL ABMIL forwards for the 2-class NSCLC and 3-class RCC tasks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--nsclc-manifest", type=Path, required=True)
    parser.add_argument("--rcc-manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def _representative_indices(dataset) -> list[int]:
    by_cohort: dict[str, list[tuple[int, int]]] = {}
    for index, record in enumerate(dataset.records):
        by_cohort.setdefault(record.cohort, []).append((record.patch_count, index))
    selected: list[int] = []
    for cohort in sorted(by_cohort):
        values = sorted(by_cohort[cohort])
        selected.extend([values[0][1], values[-1][1]])
    return selected


class _TrainValDataset(Dataset):
    """Concatenate frozen Train and Val adapter views while excluding Test."""

    def __init__(self, train, val) -> None:
        self._datasets = (train, val)
        self.records = train.records + val.records

    def __len__(self) -> int:
        return sum(len(dataset) for dataset in self._datasets)

    def __getitem__(self, index: int):
        train_len = len(self._datasets[0])
        if index < train_len:
            return self._datasets[0][index]
        return self._datasets[1][index - train_len]


def _check_loader(dataset, indices: list[int], num_workers: int) -> dict:
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=__import__("src.datasets.revisitable_sparse_attention", fromlist=["collate_uni2h"]).collate_uni2h,
    )
    rows = []
    for batch in loader:
        assert batch["features"].ndim == 3
        assert batch["features"].shape[0] == 1
        assert batch["features"].shape[2] == 1536
        assert batch["coords"].shape[:2] == batch["mask"].shape
        assert bool(torch.isfinite(batch["features"]).all())
        rows.append(
            {
                "slide_id": batch["slide_id"][0],
                "cohort": batch["cohort"][0],
                "split": batch["split"][0],
                "patch_count": int(batch["mask"].sum().item()),
            }
        )
    return {"num_workers": num_workers, "num_batches": len(rows), "rows": rows}


def _run_forward(dataset, indices: list[int], task: str, n_classes: int) -> dict:
    from src.models.revisitable_sparse_attention import (
        MulticlassABMILSmoke,
        MulticlassMeanPoolingSmoke,
    )
    from src.datasets.revisitable_sparse_attention import collate_uni2h

    loader = DataLoader(
        Subset(dataset, indices[:2]),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_uni2h,
    )
    mean_model = MulticlassMeanPoolingSmoke(1536, n_classes).eval()
    abmil_model = MulticlassABMILSmoke(1536, 128, True, n_classes).eval()
    outputs = []
    with torch.no_grad():
        for batch in loader:
            mean_logits = mean_model(batch["features"], batch["mask"])
            abmil_logits = abmil_model(batch["features"], batch["mask"])
            assert tuple(mean_logits.shape) == (1, n_classes)
            assert tuple(abmil_logits.shape) == (1, n_classes)
            assert bool(torch.isfinite(mean_logits).all())
            assert bool(torch.isfinite(abmil_logits).all())
            outputs.append(
                {
                    "slide_id": batch["slide_id"][0],
                    "mean_pooling_shape": list(mean_logits.shape),
                    "abmil_shape": list(abmil_logits.shape),
                }
            )
    return {"task": task, "n_classes": n_classes, "outputs": outputs}


def main() -> int:
    args = _parse_args()
    sys.path.insert(0, str(args.project_root))
    from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags

    start = time.perf_counter()
    nsclc = _TrainValDataset(
        Uni2HHDF5Bags(args.nsclc_manifest, args.data_root, split="train", task="NSCLC"),
        Uni2HHDF5Bags(args.nsclc_manifest, args.data_root, split="val", task="NSCLC"),
    )
    rcc = _TrainValDataset(
        Uni2HHDF5Bags(args.rcc_manifest, args.data_root, split="train", task="RCC"),
        Uni2HHDF5Bags(args.rcc_manifest, args.data_root, split="val", task="RCC"),
    )
    datasets = {"NSCLC": (nsclc, 2), "RCC": (rcc, 3)}
    result = {
        "project_root": str(args.project_root),
        "test_records_used": 0,
        "selection_rule": "smallest and largest Train/Val bag per cohort; Test excluded",
        "tasks": {},
    }
    for task, (dataset, n_classes) in datasets.items():
        assert all(record.split in {"train", "val"} for record in dataset.records)
        indices = _representative_indices(dataset)
        result["tasks"][task] = {
            "records_available": len(dataset),
            "representatives": _check_loader(dataset, indices, num_workers=0),
            "representatives_multiworker": _check_loader(dataset, indices, num_workers=2),
            "forward": _run_forward(dataset, indices, task, n_classes),
        }
    result["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
