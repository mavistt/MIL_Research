from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.ablation.core import build_model


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(root, cfg, split, seed):
    dataset = Uni2HHDF5Bags(resolve(root, cfg["data"]["manifest"]), resolve(root, cfg["data"]["data_root"]), split=split, task=cfg["data"]["task"], expected_feature_dim=int(cfg["model"]["input_dim"]))
    generator = torch.Generator().manual_seed(seed + (0 if split == "train" else 1))
    return DataLoader(dataset, batch_size=1, shuffle=split == "train", generator=generator, num_workers=0, collate_fn=collate_uni2h), generator


@torch.no_grad()
def evaluate(model, loader, device, n_classes):
    model.eval()
    rows, losses = [], []
    for batch in loader:
        context = {"seed": int(getattr(model, "_run_seed", 0)), "slide_ids": list(batch["slide_id"])}
        x, mask, y = batch["features"].to(device), batch["mask"].to(device), batch["label"].to(device)
        logits, loss, _ = model.compute_training_loss(y, x, mask, context=context)
        probability = torch.softmax(logits, 1).cpu().numpy()[0]
        row = {"slide_id": batch["slide_id"][0], "patient_id": batch["patient_id"][0], "label": int(y[0]), "predicted_label": int(probability.argmax())}
        row.update({f"probability_{i}": float(probability[i]) for i in range(n_classes)})
        rows.append(row)
        losses.append(float(loss))
    predictions = pd.DataFrame(rows)
    pcols = [f"probability_{i}" for i in range(n_classes)]
    patient_rows = []
    for patient_id, group in predictions.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group.label.iloc[0])}
        for i in range(n_classes):
            row[f"probability_{i}"] = float(group[f"probability_{i}"].mean())
        row["predicted_label"] = int(np.argmax([row[c] for c in pcols]))
        patient_rows.append(row)
    patient = pd.DataFrame(patient_rows)
    return {"loss": float(np.mean(losses)), "metrics": classification_metrics(predictions.label.tolist(), predictions[pcols].to_numpy(), n_classes), "patient_metrics": classification_metrics(patient.label.tolist(), patient[pcols].to_numpy(), n_classes), "predictions": predictions, "patient_predictions": patient}


def atomic_torch_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    cfg_path = resolve(root, args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    output = resolve(root, args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and args.resume is None:
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    seed_all(args.seed)
    device_name = cfg["training"].get("device", "auto")
    device = torch.device("cuda:0" if device_name == "auto" and torch.cuda.is_available() else device_name if device_name != "auto" else "cpu")
    model = build_model(cfg).to(device)
    model._run_seed = args.seed
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"].get("weight_decay", 0.0)))
    train_loader, train_generator = make_loader(root, cfg, "train", args.seed)
    val_loader, _ = make_loader(root, cfg, "val", args.seed)
    history, best_score, best_epoch, stale, start = [], -float("inf"), 0, 0, 1
    if args.resume:
        checkpoint = torch.load(resolve(root, args.resume), map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = list(checkpoint.get("history", []))
        best_score, best_epoch, stale = float(checkpoint.get("best_score", best_score)), int(checkpoint.get("best_epoch", 0)), int(checkpoint.get("stale_epochs", 0))
        start = int(checkpoint["epoch"]) + 1
        if checkpoint.get("rng_state") is not None:
            torch.set_rng_state(checkpoint["rng_state"])
        if checkpoint.get("cuda_rng_state") is not None and device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        if checkpoint.get("loader_generator_state") is not None:
            train_generator.set_state(checkpoint["loader_generator_state"])
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start, int(cfg["training"]["epochs"]) + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            context = {"seed": args.seed, "slide_ids": list(batch["slide_id"])}
            logits, loss, _ = model.compute_training_loss(batch["label"].to(device), batch["features"].to(device), batch["mask"].to(device), context=context)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at {batch['slide_id'][0]}")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError(f"non-finite gradient at {batch['slide_id'][0]}")
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        val = evaluate(model, val_loader, device, int(cfg["model"]["n_classes"]))
        record = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val["loss"], "val_metrics": val["metrics"], "val_patient_metrics": val["patient_metrics"]}
        history.append(record)
        val["predictions"].to_csv(output / f"predictions_val_epoch_{epoch}.csv", index=False)
        val["patient_predictions"].to_csv(output / f"predictions_val_patient_epoch_{epoch}.csv", index=False)
        score = float(val["metrics"]["auroc_macro_ovr"])
        improved = np.isfinite(score) and score > best_score
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg, "seed": args.seed, "epoch": epoch, "history": history, "best_score": best_score, "best_epoch": best_epoch, "stale_epochs": stale}, output / "checkpoint_best.pt")
            val["predictions"].to_csv(output / "predictions_val_wsi_best.csv", index=False)
            val["patient_predictions"].to_csv(output / "predictions_val_patient_best.csv", index=False)
        else:
            stale += 1
        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg, "seed": args.seed, "epoch": epoch, "history": history, "best_score": best_score, "best_epoch": best_epoch, "stale_epochs": stale, "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None, "loader_generator_state": train_generator.get_state()}
        atomic_torch_save(payload, output / "checkpoint_latest.pt")
        print({"epoch": epoch, "train_loss": record["train_loss"], "val_loss": record["val_loss"], "val_auroc": record["val_metrics"]["auroc_macro_ovr"]}, flush=True)
        if bool(cfg["training"].get("early_stopping", True)) and stale >= int(cfg["training"].get("early_stopping_patience", 8)):
            break
    metadata = {"model": cfg["model"].get("policy", cfg["model"].get("name", "ablation")), "task": cfg["data"]["task"], "seed": args.seed, "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "epochs": len(history), "best_epoch": best_epoch, "total_seconds": time.perf_counter() - started, "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None, "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip(), "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(), "manifest_sha256": hashlib.sha256(resolve(root, cfg["data"]["manifest"]).read_bytes()).hexdigest(), "test_hdf5_access": "forbidden_and_not_performed"}
    (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=True), encoding="utf-8")
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=True), encoding="utf-8")


if __name__ == "__main__":
    main()
