"""Forward/backward/optimizer gate on the complete largest NSCLC Train bag."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL, ReSAMilV0, synchronize_dense_resa_initialization


def _finite(parameters) -> bool:
    return all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in parameters)


def _run(name, model, x, mask, label, device):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    started = time.perf_counter()
    output = model(x, mask, return_trace=True)
    logits, traces = output
    loss = F.cross_entropy(logits, label)
    loss.backward()
    grad_finite = _finite(model.parameters())
    scorer = [block.attn.scorer for block in getattr(model, "blocks", []) if hasattr(block.attn, "scorer")]
    scorer_grad_norms = [None if module.weight.grad is None else float(torch.linalg.vector_norm(module.weight.grad).detach().cpu()) for module in scorer]
    before = [module.weight.detach().clone() for module in scorer]
    optimizer.step()
    scorer_updates = [float(torch.linalg.vector_norm(module.weight.detach() - old).cpu()) for module, old in zip(scorer, before)]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    record = {
        "model": name,
        "status": "ok",
        "logits_shape": list(logits.shape),
        "token_count_in": int(x.shape[1]),
        "loss": float(loss.detach().cpu()),
        "logits_finite": bool(torch.isfinite(logits).all()),
        "loss_finite": bool(torch.isfinite(loss)),
        "gradients_finite": grad_finite,
        "scorer_grad_norms": scorer_grad_norms,
        "scorer_parameter_update_norms": scorer_updates,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mb": None if device.type != "cuda" else round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2),
        "selected_token_counts": [] if not traces else [[int(index.shape[-1]) for index in trace.indices] for trace in traces],
    }
    record["status"] = "ok" if all([record["logits_finite"], record["loss_finite"], record["gradients_finite"], all(value is not None and value > 0 for value in scorer_updates) if scorer else True]) else "FAIL"
    del optimizer, logits, loss, output
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    manifest = (root / args.manifest).resolve()
    data_root = (root / args.data_root).resolve()
    output = (root / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    # The gate validates numerical stability, not classification correctness;
    # a dummy class is sufficient and avoids reading any Test label field.
    records = pd.read_csv(manifest, usecols=["Slide ID", "Patient ID", "Source path", "Split", "Patch count"])
    train = records[records["Split"] == "train"]
    row = train.loc[train["Patch count"].idxmax()]
    path = data_root / str(row["Source path"])
    with h5py.File(path, "r") as handle:
        features = np.asarray(handle["features"], dtype=np.float32)
        coords = np.asarray(handle["coords"])
    if features.shape != (int(row["Patch count"]), 1536) or coords.shape != (features.shape[0], 2):
        raise ValueError(f"Max-bag HDF5 mismatch: features={features.shape}, coords={coords.shape}, manifest={row['Patch count']}")
    if not np.isfinite(features).all() or not np.isfinite(coords).all():
        raise ValueError("Max-bag HDF5 contains non-finite values")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    dense = DenseTransformerMIL(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, mlp_ratio=4.0, dropout=0.0)
    resa10 = ReSAMilV0(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, mlp_ratio=4.0, dropout=0.0, budget=0.10, selection_temperature=1.0)
    resa25 = ReSAMilV0(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, mlp_ratio=4.0, dropout=0.0, budget=0.25, selection_temperature=1.0)
    synchronize_dense_resa_initialization(dense, resa10)
    synchronize_dense_resa_initialization(dense, resa25)
    x = torch.from_numpy(features).unsqueeze(0).to(device)
    mask = torch.ones((1, features.shape[0]), dtype=torch.bool, device=device)
    label = torch.zeros((1,), dtype=torch.long, device=device)
    results = [_run("dense", dense, x, mask, label, device), _run("resa10", resa10, x, mask, label, device), _run("resa25", resa25, x, mask, label, device)]
    payload = {"status": "PASS" if all(item["status"] == "ok" for item in results) else "FAIL", "device": str(device), "slide_id": row["Slide ID"], "patient_id": row["Patient ID"], "patch_count": int(row["Patch count"]), "hdf5": str(path), "results": results, "test_hdf5_access": False}
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
