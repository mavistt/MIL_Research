"""Train ReSA-MIL v0.1 Global-conditioned on NSCLC Train/Val only."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL
from src.models.revisitable_sparse_attention.v1 import ReSAMilV01, synchronize_dense_v01_initialization


def _resolve(root: Path, path: str | Path) -> Path:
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


def _make_model(cfg: dict) -> ReSAMilV01:
    model_cfg = cfg["model"]
    common = dict(
        input_dim=int(model_cfg["input_dim"]),
        n_classes=int(model_cfg["n_classes"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        heads=int(model_cfg["heads"]),
        layers=int(model_cfg["layers"]),
        mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )
    dense_control = DenseTransformerMIL(**common)
    resa = ReSAMilV01(
        **common,
        budget=float(model_cfg["budget"]),
        selection_temperature=float(model_cfg.get("selection_temperature", 1.0)),
        interaction_init=float(model_cfg.get("interaction_init", 0.1)),
    )
    synchronize_dense_v01_initialization(dense_control, resa)
    return resa


def _loader(root: Path, cfg: dict, split: str, max_wsis: int = 0, seed: int = 0) -> DataLoader:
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
    generator = torch.Generator().manual_seed(int(seed) + (0 if split == "train" else 1))
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=split == "train",
        generator=generator,
        num_workers=0,
        collate_fn=collate_uni2h,
    )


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
        bad = [name for name, param in model.named_parameters() if param.grad is not None and not bool(torch.isfinite(param.grad).all())]
        if bad:
            raise FloatingPointError(f"Non-finite gradients for {batch['slide_id'][0]}: {bad[:8]}")
        optimizer.step()
    return logits.detach(), loss.detach()


def _selector_parameters(model: torch.nn.Module):
    keys = ("scorer", "patch_interaction", "global_interaction", "interaction_scale")
    return [(name, param) for name, param in model.named_parameters() if any(key in name for key in keys)]


def _selector_diagnostics(model: torch.nn.Module, before: dict[str, torch.Tensor] | None = None) -> dict:
    rows = {}
    for name, param in _selector_parameters(model):
        grad = param.grad
        row = {
            "grad_is_none": grad is None,
            "grad_norm": None if grad is None else float(torch.linalg.vector_norm(grad.detach())),
            "grad_abs_sum": None if grad is None else float(grad.detach().abs().sum()),
        }
        if before is not None:
            row["parameter_change_norm"] = float(torch.linalg.vector_norm(param.detach() - before[name]))
            row["parameter_changed"] = bool(not torch.equal(param.detach(), before[name]))
        rows[name] = row
    return rows


@torch.no_grad()
def _evaluate(model, loader, device, n_classes: int):
    model.eval()
    rows, losses = [], []
    for batch in loader:
        logits, loss = _step(model, batch, device)
        probability = torch.softmax(logits, dim=1).cpu().numpy()[0]
        label = int(batch["label"][0])
        losses.append(float(loss.cpu()))
        row = {
            "slide_id": batch["slide_id"][0],
            "patient_id": batch["patient_id"][0],
            "label": label,
            "predicted_label": int(probability.argmax()),
        }
        row.update({f"probability_{i}": float(probability[i]) for i in range(n_classes)})
        rows.append(row)
    predictions = pd.DataFrame(rows)
    patient_rows = []
    for patient_id, group in predictions.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group["label"].iloc[0])}
        for class_id in range(n_classes):
            row[f"probability_{class_id}"] = float(group[f"probability_{class_id}"].mean())
        row["predicted_label"] = int(np.argmax([row[f"probability_{i}"] for i in range(n_classes)]))
        patient_rows.append(row)
    patient_predictions = pd.DataFrame(patient_rows)
    return {
        "loss": float(np.mean(losses)),
        "metrics": classification_metrics(predictions["label"], predictions[[f"probability_{i}" for i in range(n_classes)]], n_classes),
        "patient_metrics": classification_metrics(patient_predictions["label"], patient_predictions[[f"probability_{i}" for i in range(n_classes)]], n_classes),
        "predictions": predictions,
        "patient_predictions": patient_predictions,
    }


def _checkpoint_payload(model, optimizer, cfg, args, epoch, history, best_score, best_epoch, stale_epochs):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": cfg,
        "seed": args.seed,
        "epoch": epoch,
        "history": history,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "stale_epochs": stale_epochs,
        "model_type": "resa_v01_global_conditioned",
        "test_hdf5_access": "forbidden_and_not_performed",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-train-wsis", type=int, default=0)
    parser.add_argument("--max-val-wsis", type=int, default=0)
    args = parser.parse_args()
    root = args.project_root.resolve()
    config_path = _resolve(root, args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = _resolve(root, args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and args.resume is None:
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    (output / "config_snapshot.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    _seed(args.seed)
    device = _device(str(cfg["training"].get("device", "auto")))
    model = _make_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"].get("weight_decay", 0.0)))
    train_loader = _loader(root, cfg, "train", args.max_train_wsis, args.seed)
    val_loader = _loader(root, cfg, "val", args.max_val_wsis, args.seed)
    history = []
    best_score = -float("inf")
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    resumed_from = None
    if args.resume is not None:
        resume_path = _resolve(root, args.resume)
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = list(checkpoint.get("history", []))
        best_score = float(checkpoint.get("best_score", best_score))
        best_epoch = int(checkpoint.get("best_epoch", best_epoch))
        stale_epochs = int(checkpoint.get("stale_epochs", stale_epochs))
        start_epoch = int(checkpoint["epoch"]) + 1
        resumed_from = str(resume_path)

    parameter_count = sum(param.numel() for param in model.parameters())
    selector_parameter_count = sum(param.numel() for _, param in _selector_parameters(model))
    (output / "parameter_count.json").write_text(json.dumps({"total": parameter_count, "selector": selector_parameter_count}, indent=2), encoding="utf-8")

    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, int(cfg["training"]["epochs"]) + 1):
        model.train()
        train_losses = []
        scorer_diagnostics = []
        train_started = time.perf_counter()
        for batch in train_loader:
            before = {name: param.detach().clone() for name, param in _selector_parameters(model)}
            _, loss = _step(model, batch, device, optimizer)
            train_losses.append(float(loss.cpu()))
            scorer_diagnostics.append(_selector_diagnostics(model, before))
        val = _evaluate(model, val_loader, device, int(cfg["model"]["n_classes"]))
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val["loss"],
            "val_metrics": val["metrics"],
            "val_patient_metrics": val["patient_metrics"],
            "train_seconds": time.perf_counter() - train_started,
            "selector_diagnostics_last_batch": scorer_diagnostics[-1] if scorer_diagnostics else None,
            "selector_diagnostics_batches": len(scorer_diagnostics),
        }
        history.append(record)
        val["predictions"].to_csv(output / f"predictions_val_epoch_{epoch}.csv", index=False)
        val["patient_predictions"].to_csv(output / f"predictions_val_patient_epoch_{epoch}.csv", index=False)
        score = float(val["metrics"]["auroc_macro_ovr"])
        improved = (np.isfinite(score) and score > best_score) or (best_epoch == 0 and np.isfinite(val["loss"]))
        if improved:
            best_score = score if np.isfinite(score) else best_score
            best_epoch = epoch
            stale_epochs = 0
            torch.save(_checkpoint_payload(model, optimizer, cfg, args, epoch, history, best_score, best_epoch, stale_epochs), output / "checkpoint_best.pt")
            val["predictions"].to_csv(output / "predictions_val_wsi_best.csv", index=False)
            val["patient_predictions"].to_csv(output / "predictions_val_patient_best.csv", index=False)
        elif bool(cfg["training"].get("early_stopping", True)):
            stale_epochs += 1
        torch.save(_checkpoint_payload(model, optimizer, cfg, args, epoch, history, best_score, best_epoch, stale_epochs), output / "checkpoint_latest.pt")
        print({"epoch": epoch, "train_loss": record["train_loss"], "val_loss": record["val_loss"], "val_auroc": record["val_metrics"]["auroc_macro_ovr"], "best_epoch": best_epoch}, flush=True)
        if bool(cfg["training"].get("early_stopping", True)) and stale_epochs >= int(cfg["training"].get("early_stopping_patience", 8)):
            break

    metadata = {
        "model": cfg["model"]["name"],
        "task": cfg["data"]["task"],
        "seed": args.seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_memory_mb": round(torch.cuda.get_device_properties(device).total_memory / (1024 * 1024), 2) if device.type == "cuda" else None,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "total_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None,
        "parameter_count_total": parameter_count,
        "parameter_count_selector": selector_parameter_count,
        "interaction_init": float(cfg["model"].get("interaction_init", 0.1)),
        "initialization": "DenseTransformerMIL same-seed shared-backbone copy; v0.1 scorer independent",
        "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(_resolve(root, cfg["data"]["manifest"]).read_bytes()).hexdigest(),
        "train_wsi_limit": args.max_train_wsis,
        "val_wsi_limit": args.max_val_wsis,
        "test_hdf5_access": "forbidden_and_not_performed",
        "resumed_from": resumed_from,
    }
    (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=True), encoding="utf-8")
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=True), encoding="utf-8")
    print(f"completed={output}", flush=True)


if __name__ == "__main__":
    main()

