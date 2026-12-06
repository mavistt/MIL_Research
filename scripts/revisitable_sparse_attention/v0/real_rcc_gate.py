"""Real RCC three-class forward/backward/optimizer and largest-bag gate."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

from src.models.revisitable_sparse_attention.baselines import build_baseline
from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL, ReSAMilV0, synchronize_dense_resa_initialization


def _finite(parameters) -> bool:
    return all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in parameters)


def _v0_from_config(cfg: dict):
    model = cfg["model"]
    common = dict(
        input_dim=int(model["input_dim"]), n_classes=int(model["n_classes"]), hidden_dim=int(model["hidden_dim"]),
        heads=int(model["heads"]), layers=int(model["layers"]), mlp_ratio=float(model.get("mlp_ratio", 4.0)),
        dropout=float(model.get("dropout", 0.0)),
    )
    if model["name"] == "dense_transformer":
        return DenseTransformerMIL(**common)
    dense = DenseTransformerMIL(**common)
    resa = ReSAMilV0(**common, budget=float(model["budget"]), selection_temperature=float(model.get("selection_temperature", 1.0)))
    synchronize_dense_resa_initialization(dense, resa)
    return resa


def _run(name: str, model: torch.nn.Module, x: torch.Tensor, mask: torch.Tensor, label: torch.Tensor, device: torch.device) -> dict:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    started = time.perf_counter()
    logits, loss, details = model.compute_training_loss(label, x, mask)
    loss.backward()
    gradients_finite = _finite(model.parameters())
    before = [parameter.detach().clone() for parameter in model.parameters() if parameter.requires_grad]
    optimizer.step()
    updates = [float(torch.linalg.vector_norm(parameter.detach() - old).cpu()) for parameter, old in zip((p for p in model.parameters() if p.requires_grad), before)]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    record = {
        "model": name,
        "status": "PASS" if bool(torch.isfinite(logits).all() and torch.isfinite(loss) and gradients_finite and any(update > 0 for update in updates)) else "FAIL",
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "details_finite": all(bool(torch.isfinite(value).all()) for value in details.values() if isinstance(value, torch.Tensor)),
        "gradients_finite": gradients_finite,
        "optimizer_update_max_norm": max(updates) if updates else 0.0,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mb": None if device.type != "cuda" else round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2),
    }
    del optimizer, logits, loss, details, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    manifest = (root / args.manifest).resolve()
    data_root = (root / args.data_root).resolve()
    output = (root / args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(manifest, usecols=["Slide ID", "Patient ID", "Source path", "Split", "Patch count", "Numeric label"])
    train = rows[rows["Split"] == "train"]
    row = train.loc[train["Patch count"].idxmax()]
    path = data_root / str(row["Source path"])
    with h5py.File(path, "r") as handle:
        features = np.asarray(handle["features"], dtype=np.float32)
        coords = np.asarray(handle["coords"])
    if features.shape != (int(row["Patch count"]), 1536) or coords.shape != (features.shape[0], 2):
        raise ValueError(f"HDF5 mismatch: features={features.shape}, coords={coords.shape}, manifest={row['Patch count']}")
    if not np.isfinite(features).all() or not np.isfinite(coords).all():
        raise ValueError("RCC max-bag HDF5 contains non-finite values")
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(features).unsqueeze(0).to(device)
    mask = torch.ones((1, features.shape[0]), dtype=torch.bool, device=device)
    label = torch.tensor([int(row["Numeric label"])], dtype=torch.long, device=device)
    configs = {
        "abmil": "configs/experiments/revisitable_sparse_attention/rcc_abmil.yaml",
        "clam_sb": "configs/experiments/revisitable_sparse_attention/rcc_clam_sb.yaml",
        "dense_transformer": "configs/experiments/revisitable_sparse_attention/rcc_dense.yaml",
        "resa_v0": "configs/experiments/revisitable_sparse_attention/rcc_resa.yaml",
    }
    results = []
    for name, config_path in configs.items():
        cfg = yaml.safe_load((root / config_path).read_text(encoding="utf-8"))
        model = build_baseline(cfg) if name in {"abmil", "clam_sb"} else _v0_from_config(cfg)
        results.append(_run(name, model, x, mask, label, device))
    payload = {
        "status": "PASS" if all(item["status"] == "PASS" and item["details_finite"] for item in results) else "FAIL",
        "task": "RCC",
        "n_classes": 3,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "slide_id": str(row["Slide ID"]),
        "patient_id": str(row["Patient ID"]),
        "patch_count": int(row["Patch count"]),
        "hdf5": str(path),
        "test_hdf5_access": False,
        "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip(),
        "results": results,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
