"""Train one isolated Dense/ReSA v0 pilot on Train/Val only."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL, ReSAMilV0


def _resolve(root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _make_model(cfg: dict):
    model = cfg["model"]
    common = dict(
        input_dim=int(model["input_dim"]),
        n_classes=int(model["n_classes"]),
        hidden_dim=int(model["hidden_dim"]),
        heads=int(model["heads"]),
        layers=int(model["layers"]),
        mlp_ratio=float(model.get("mlp_ratio", 4.0)),
        dropout=float(model.get("dropout", 0.0)),
    )
    if model["name"] == "dense_transformer":
        return DenseTransformerMIL(**common)
    if model["name"] == "resa_v0":
        return ReSAMilV0(**common, budget=float(model["budget"]))
    raise ValueError(f"Unknown v0 model: {model['name']}")


def _loader(root: Path, cfg: dict, split: str, max_wsis: int = 0) -> DataLoader:
    data = cfg["data"]
    dataset = Uni2HHDF5Bags(
        _resolve(root, data["manifest"]),
        _resolve(root, data["data_root"]),
        split=split,
        task=str(data["task"]),
        expected_feature_dim=int(cfg["model"]["input_dim"]),
    )
    indices = list(range(len(dataset)))
    if max_wsis > 0 and max_wsis < len(indices):
        indices = sorted(indices, key=lambda i: dataset.records[i].patch_count)
        positions = np.linspace(0, len(indices) - 1, max_wsis, dtype=int).tolist()
        indices = [indices[position] for position in positions]
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=1, shuffle=split == "train", num_workers=0, collate_fn=collate_uni2h)


def _step(model, batch, device, optimizer=None):
    x = batch["features"].to(device)
    mask = batch["mask"].to(device)
    y = batch["label"].to(device)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    logits, loss, _ = model.compute_training_loss(y, x, mask)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss for {batch['slide_id'][0]}")
    if optimizer is not None:
        loss.backward()
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
            raise FloatingPointError(f"Non-finite gradient for {batch['slide_id'][0]}")
        optimizer.step()
    return logits.detach(), loss.detach()


@torch.no_grad()
def _evaluate(model, loader, device, n_classes: int):
    model.eval()
    labels, probs, rows = [], [], []
    losses = []
    for batch in loader:
        logits, loss = _step(model, batch, device)
        probability = torch.softmax(logits, dim=1).cpu().numpy()[0]
        label = int(batch["label"][0])
        labels.append(label)
        probs.append(probability.tolist())
        losses.append(float(loss.cpu()))
        row = {"slide_id": batch["slide_id"][0], "patient_id": batch["patient_id"][0], "label": label, "predicted_label": int(probability.argmax())}
        row.update({f"probability_{i}": float(probability[i]) for i in range(n_classes)})
        rows.append(row)
    return {"loss": float(np.mean(losses)), "metrics": classification_metrics(labels, probs, n_classes), "predictions": pd.DataFrame(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-wsis", type=int, default=0)
    parser.add_argument("--max-val-wsis", type=int, default=0)
    args = parser.parse_args()
    root = args.project_root.resolve()
    config_path = _resolve(root, str(args.config))
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = _resolve(root, str(args.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    _seed(args.seed)
    device = _device(str(cfg["training"].get("device", "auto")))
    model = _make_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"].get("weight_decay", 0.0)))
    train_loader = _loader(root, cfg, "train", args.max_train_wsis)
    val_loader = _loader(root, cfg, "val", args.max_val_wsis)
    history = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        model.train()
        train_losses = []
        train_started = time.perf_counter()
        for batch in train_loader:
            _, loss = _step(model, batch, device, optimizer)
            train_losses.append(float(loss.cpu()))
        val = _evaluate(model, val_loader, device, int(cfg["model"]["n_classes"]))
        record = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val["loss"], "val_metrics": val["metrics"], "train_seconds": time.perf_counter() - train_started}
        history.append(record)
        val["predictions"].to_csv(output / f"predictions_val_epoch_{epoch}.csv", index=False)
        torch.save({"model": model.state_dict(), "config": cfg, "seed": args.seed, "epoch": epoch, "val_metrics": val["metrics"]}, output / f"checkpoint_epoch_{epoch}.pt")
        print({"epoch": epoch, "train_loss": record["train_loss"], "val_loss": record["val_loss"], "val_auroc": record["val_metrics"]["auroc_macro_ovr"]}, flush=True)
    metadata = {
        "model": cfg["model"]["name"], "task": cfg["data"]["task"], "seed": args.seed, "device": str(device),
        "epochs": len(history), "total_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None,
        "manifest_sha256": hashlib.sha256(_resolve(root, cfg["data"]["manifest"]).read_bytes()).hexdigest(),
        "max_train_wsis": args.max_train_wsis,
        "max_val_wsis": args.max_val_wsis,
        "test_hdf5_access": "forbidden_and_not_performed",
    }
    (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=True), encoding="utf-8")
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=True), encoding="utf-8")
    print(f"completed={output}", flush=True)


if __name__ == "__main__":
    main()

