"""Train one isolated Dense/ReSA v0 pilot on Train/Val only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL, ReSAMilV0, synchronize_dense_resa_initialization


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
        # Build the matched Dense control from the same seed, then copy only
        # shared backbone parameters. The ReSA scorer remains independent.
        dense_control = DenseTransformerMIL(**common)
        resa = ReSAMilV0(**common, budget=float(model["budget"]), selection_temperature=float(model.get("selection_temperature", 1.0)))
        synchronize_dense_resa_initialization(dense_control, resa)
        return resa
    raise ValueError(f"Unknown v0 model: {model['name']}")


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
    return DataLoader(dataset, batch_size=1, shuffle=split == "train", generator=generator, num_workers=0, collate_fn=collate_uni2h)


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


def _scorer_modules(model: torch.nn.Module):
    return [block.attn.scorer for block in getattr(model, "blocks", []) if hasattr(block.attn, "scorer")]


def _scorer_diagnostics(model: torch.nn.Module, before: list[torch.Tensor] | None = None) -> list[dict]:
    diagnostics = []
    for layer, scorer in enumerate(_scorer_modules(model)):
        weight_grad = scorer.weight.grad
        row = {
            "layer": layer,
            "weight_grad_is_none": weight_grad is None,
            "weight_grad_norm": None if weight_grad is None else float(torch.linalg.vector_norm(weight_grad.detach())),
            "head_weight_grad_norms": None if weight_grad is None else [float(torch.linalg.vector_norm(row.detach())) for row in weight_grad],
        }
        if before is not None:
            row["weight_parameter_change_norm"] = float(torch.linalg.vector_norm(scorer.weight.detach() - before[layer]))
            row["weight_parameter_changed"] = bool(not torch.equal(scorer.weight.detach(), before[layer]))
        diagnostics.append(row)
    return diagnostics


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
    predictions = pd.DataFrame(rows)
    patient_rows = []
    for patient_id, group in predictions.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group["label"].iloc[0])}
        for class_id in range(n_classes):
            row[f"probability_{class_id}"] = float(group[f"probability_{class_id}"].mean())
        row["predicted_label"] = int(np.argmax([row[f"probability_{class_id}"] for class_id in range(n_classes)]))
        patient_rows.append(row)
    patient_predictions = pd.DataFrame(patient_rows)
    patient_metrics = classification_metrics(
        patient_predictions["label"],
        patient_predictions[[f"probability_{i}" for i in range(n_classes)]],
        n_classes,
    )
    return {"loss": float(np.mean(losses)), "metrics": classification_metrics(labels, probs, n_classes), "patient_metrics": patient_metrics, "predictions": predictions, "patient_predictions": patient_predictions}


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
    config_path = _resolve(root, str(args.config))
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = _resolve(root, str(args.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and args.resume is None:
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    code_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip()
    manifest = _resolve(root, cfg["data"]["manifest"])
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assigned_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    (output / "resolved_config.json").write_text(json.dumps({"config": cfg, "config_path": str(config_path), "code_commit": code_commit, "config_sha256": config_sha256, "manifest": str(manifest), "manifest_sha256": manifest_sha256, "training_seed": int(args.seed), "assigned_gpu": assigned_gpu}, indent=2, allow_nan=True), encoding="utf-8")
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
    resume_record = []
    if args.resume is not None:
        resume_path = _resolve(root, str(args.resume))
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = list(checkpoint.get("history", []))
        best_score = float(checkpoint.get("best_score", best_score))
        best_epoch = int(checkpoint.get("best_epoch", best_epoch))
        stale_epochs = int(checkpoint.get("stale_epochs", stale_epochs))
        start_epoch = int(checkpoint["epoch"]) + 1
        resume_record.append({"checkpoint": str(resume_path), "checkpoint_epoch": int(checkpoint["epoch"]), "checkpoint_code_commit": checkpoint.get("code_commit"), "resume_target_epoch": start_epoch})
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, int(cfg["training"]["epochs"]) + 1):
        model.train()
        train_losses = []
        scorer_diagnostics = []
        train_started = time.perf_counter()
        for batch in train_loader:
            scorer_before = [scorer.weight.detach().clone() for scorer in _scorer_modules(model)]
            _, loss = _step(model, batch, device, optimizer)
            train_losses.append(float(loss.cpu()))
            if scorer_before:
                scorer_diagnostics.append(_scorer_diagnostics(model, scorer_before))
        val = _evaluate(model, val_loader, device, int(cfg["model"]["n_classes"]))
        scorer_summary = None
        if scorer_diagnostics:
            scorer_summary = {
                "batches": len(scorer_diagnostics),
                "last_batch": scorer_diagnostics[-1],
                "max_weight_grad_norm_by_layer": [max(float(batch[layer]["weight_grad_norm"]) for batch in scorer_diagnostics if batch[layer]["weight_grad_norm"] is not None) for layer in range(len(scorer_diagnostics[-1]))],
                "changed_batches_by_layer": [sum(bool(batch[layer]["weight_parameter_changed"]) for batch in scorer_diagnostics) for layer in range(len(scorer_diagnostics[-1]))],
            }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val["loss"], "val_metrics": val["metrics"], "val_patient_metrics": val["patient_metrics"], "train_seconds": time.perf_counter() - train_started, "scorer_diagnostics": scorer_summary}
        history.append(record)
        val["predictions"].to_csv(output / f"predictions_val_epoch_{epoch}.csv", index=False)
        val["patient_predictions"].to_csv(output / f"predictions_val_patient_epoch_{epoch}.csv", index=False)
        score = float(val["metrics"]["auroc_macro_ovr"])
        improved = (np.isfinite(score) and score > best_score) or (best_epoch == 0 and np.isfinite(val["loss"]))
        should_stop = False
        if improved:
            best_score = score if np.isfinite(score) else best_score
            best_epoch = epoch
            stale_epochs = 0
        elif bool(cfg["training"].get("early_stopping", True)):
            stale_epochs += 1
            if stale_epochs >= int(cfg["training"].get("early_stopping_patience", 10)):
                should_stop = True
        checkpoint_payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg, "seed": args.seed, "epoch": epoch, "val_metrics": val["metrics"], "val_patient_metrics": val["patient_metrics"], "history": history, "best_score": best_score, "best_epoch": best_epoch, "stale_epochs": stale_epochs, "code_commit": code_commit, "config_sha256": config_sha256, "manifest_sha256": manifest_sha256, "assigned_gpu": assigned_gpu}
        torch.save(checkpoint_payload, output / f"checkpoint_epoch_{epoch}.pt")
        torch.save(checkpoint_payload, output / "checkpoint_latest.pt")
        if improved:
            torch.save(checkpoint_payload, output / "checkpoint_best.pt")
            val["predictions"].to_csv(output / "predictions_val_wsi_best.csv", index=False)
            val["patient_predictions"].to_csv(output / "predictions_val_patient_best.csv", index=False)
        if should_stop:
            break
        print({"epoch": epoch, "train_loss": record["train_loss"], "val_loss": record["val_loss"], "val_auroc": record["val_metrics"]["auroc_macro_ovr"]}, flush=True)
    metadata = {
        "model": cfg["model"]["name"], "task": cfg["data"]["task"], "seed": args.seed, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_memory_mb": round(torch.cuda.get_device_properties(device).total_memory / (1024 * 1024), 2) if device.type == "cuda" else None,
        "epochs": len(history), "best_epoch": best_epoch, "total_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None,
        "code_commit": code_commit,
        "config_path": str(config_path), "config_sha256": config_sha256,
        "manifest": str(manifest), "manifest_sha256": manifest_sha256,
        "max_train_wsis": args.max_train_wsis,
        "max_val_wsis": args.max_val_wsis,
        "test_hdf5_access": "forbidden_and_not_performed", "assigned_gpu": assigned_gpu,
        "resumed_from": None if args.resume is None else str(_resolve(root, str(args.resume))), "resume_record": resume_record, "latest_checkpoint": str(output / "checkpoint_latest.pt"),
    }
    (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=True), encoding="utf-8")
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=True), encoding="utf-8")
    print(f"completed={output}", flush=True)


if __name__ == "__main__":
    main()

