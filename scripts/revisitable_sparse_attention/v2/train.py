"""Formal ReSA-MIL v2 trainer for TCGA-NSCLC Train/Val only.

The trainer intentionally operates on one WSI per batch. It never constructs a
Test dataset and never truncates bags; optional WSI limits are for development
smoke runs only and are recorded in metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

# Allow direct script execution from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.v0.models import ReSAMilV0
from src.models.revisitable_sparse_attention.v2 import ReSAMilV2, synchronize_v0_v2_initialization


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _make_model(cfg: dict[str, Any]) -> tuple[ReSAMilV2, dict[str, Any]]:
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
    v0 = ReSAMilV0(**common, budget=float(model_cfg["budget"]), selection_temperature=float(model_cfg.get("selection_temperature", 1.0)))
    v2 = ReSAMilV2(**common, budget=float(model_cfg["budget"]), selection_temperature=float(model_cfg.get("selection_temperature", 1.0)))
    shared_keys = synchronize_v0_v2_initialization(v0, v2)
    alpha_zero = all(torch.equal(block.attn.alpha, torch.zeros_like(block.attn.alpha)) for block in v2.blocks[1:])
    beta_zero = all(torch.equal(block.attn.beta, torch.zeros_like(block.attn.beta)) for block in v2.blocks[1:])
    return v2, {
        "source": "ReSAMilV0 -> synchronize_v0_v2_initialization",
        "shared_parameter_count": len(shared_keys),
        "alpha_initialized_zero": alpha_zero,
        "beta_initialized_zero": beta_zero,
        "v0_parameter_count": sum(parameter.numel() for parameter in v0.parameters()),
        "v2_parameter_count": sum(parameter.numel() for parameter in v2.parameters()),
        "history_conditioned_layers": list(range(1, int(model_cfg["layers"]))),
    }


def _loader(root: Path, cfg: dict[str, Any], split: str, max_wsis: int, seed: int) -> DataLoader:
    data = cfg["data"]
    dataset = Uni2HHDF5Bags(
        _resolve(root, data["manifest"]),
        _resolve(root, data["feature_root"]),
        split=split,
        task=str(data["task"]),
        expected_feature_dim=int(cfg["model"]["input_dim"]),
    )
    indices = list(range(len(dataset)))
    if max_wsis > 0 and max_wsis < len(indices):
        indices = sorted(indices, key=lambda index: dataset.records[index].patch_count)
        positions = np.linspace(0, len(indices) - 1, max_wsis, dtype=int).tolist()
        dataset = Subset(dataset, [indices[position] for position in positions])
    generator = torch.Generator().manual_seed(int(seed) + (0 if split == "train" else 1))
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=split == "train",
        generator=generator,
        num_workers=int(cfg["training"].get("num_workers", 0)),
        collate_fn=collate_uni2h,
    )


def _pairwise_head_jaccard(mask: torch.Tensor) -> list[float]:
    values = []
    for left in range(mask.shape[1]):
        for right in range(left + 1, mask.shape[1]):
            union = (mask[:, left] | mask[:, right]).sum(dim=-1).float().clamp_min(1.0)
            intersection = (mask[:, left] & mask[:, right]).sum(dim=-1).float()
            values.append(float((intersection / union).mean().detach().cpu()))
    return values


def _selection_summary(traces) -> dict[str, Any]:
    rows: dict[str, Any] = {"layers": {}}
    for index, trace in enumerate(traces):
        mask = trace.selection_mask
        row: dict[str, Any] = {
            "selected_patches_per_head": mask.sum(dim=-1).detach().cpu().float().mean(dim=0).tolist(),
            "head_pairwise_jaccard": _pairwise_head_jaccard(mask),
            "history_consumed": trace.history_scores is not None,
        }
        if index > 0:
            previous = traces[index - 1].selection_mask
            union = (previous | mask).sum(dim=-1).float().clamp_min(1.0)
            row["selection_jaccard_vs_previous"] = ((previous & mask).sum(dim=-1).float() / union).detach().cpu().mean(dim=0).tolist()
            row["new_patch_count_vs_previous"] = (mask & ~previous).sum(dim=-1).detach().cpu().float().mean(dim=0).tolist()
        rows["layers"][str(index)] = row
    return rows


def _merge_selection_summaries(values: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not values:
        return None
    output: dict[str, Any] = {"layers": {}}
    layer_ids = sorted({layer for value in values for layer in value["layers"]}, key=int)
    for layer in layer_ids:
        rows = [value["layers"][layer] for value in values if layer in value["layers"]]
        merged: dict[str, Any] = {
            "selected_patches_per_head_mean": np.nanmean([row["selected_patches_per_head"] for row in rows], axis=0).tolist(),
            "head_pairwise_jaccard_mean": np.nanmean([row["head_pairwise_jaccard"] for row in rows], axis=0).tolist(),
            "history_consumed": bool(any(row["history_consumed"] for row in rows)),
        }
        if "selection_jaccard_vs_previous" in rows[0]:
            merged["selection_jaccard_vs_previous_mean"] = np.nanmean([row["selection_jaccard_vs_previous"] for row in rows], axis=0).tolist()
            merged["new_patch_count_vs_previous_mean"] = np.nanmean([row["new_patch_count_vs_previous"] for row in rows], axis=0).tolist()
        output["layers"][layer] = merged
    output["num_bags"] = len(values)
    return output


def _scorer_diagnostics(model: ReSAMilV2) -> dict[str, Any]:
    diagnostics = {}
    for layer, block in enumerate(model.blocks):
        scorer = block.attn.scorer
        diagnostics[f"blocks.{layer}.attn.scorer.weight"] = {
            "grad_is_none": scorer.weight.grad is None,
            "grad_norm": None if scorer.weight.grad is None else float(torch.linalg.vector_norm(scorer.weight.grad.detach())),
            "grad_abs_sum": None if scorer.weight.grad is None else float(scorer.weight.grad.detach().abs().sum()),
        }
        for name in ("alpha", "beta"):
            if hasattr(block.attn, name):
                parameter = getattr(block.attn, name)
                diagnostics[f"blocks.{layer}.attn.{name}"] = {
                    "grad_is_none": parameter.grad is None,
                    "grad_norm": None if parameter.grad is None else float(torch.linalg.vector_norm(parameter.grad.detach())),
                    "grad_abs_sum": None if parameter.grad is None else float(parameter.grad.detach().abs().sum()),
                }
    return diagnostics


def _step(model: ReSAMilV2, batch: dict[str, Any], device: torch.device, optimizer: torch.optim.Optimizer | None):
    x = batch["features"].to(device)
    mask = batch["mask"].to(device)
    y = batch["label"].to(device)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    logits, traces = model(x, mask, return_trace=True)
    loss = torch.nn.functional.cross_entropy(logits, y.reshape(-1).long())
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss for {batch['slide_id'][0]}")
    if optimizer is not None:
        loss.backward()
        bad = [name for name, parameter in model.named_parameters() if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())]
        if bad:
            raise FloatingPointError(f"Non-finite gradients for {batch['slide_id'][0]}: {bad[:8]}")
        optimizer.step()
    return logits.detach(), loss.detach(), traces


@torch.no_grad()
def _evaluate(model: ReSAMilV2, loader: DataLoader, device: torch.device, n_classes: int) -> dict[str, Any]:
    model.eval()
    rows, losses, selection = [], [], []
    for batch in loader:
        logits, loss, traces = _step(model, batch, device, None)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
        label = int(batch["label"][0])
        losses.append(float(loss.cpu()))
        selection.append(_selection_summary(traces))
        row = {"slide_id": batch["slide_id"][0], "patient_id": batch["patient_id"][0], "label": label, "predicted_label": int(probabilities.argmax())}
        row.update({f"probability_{index}": float(probabilities[index]) for index in range(n_classes)})
        rows.append(row)
    predictions = pd.DataFrame(rows)
    patient_rows = []
    for patient_id, group in predictions.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group["label"].iloc[0])}
        for index in range(n_classes):
            row[f"probability_{index}"] = float(group[f"probability_{index}"].mean())
        row["predicted_label"] = int(np.argmax([row[f"probability_{index}"] for index in range(n_classes)]))
        patient_rows.append(row)
    patient_predictions = pd.DataFrame(patient_rows)
    probability_columns = [f"probability_{index}" for index in range(n_classes)]
    return {
        "loss": float(np.mean(losses)),
        "metrics": classification_metrics(predictions["label"], predictions[probability_columns], n_classes),
        "patient_metrics": classification_metrics(patient_predictions["label"], patient_predictions[probability_columns], n_classes),
        "predictions": predictions,
        "patient_predictions": patient_predictions,
        "selection_history": _merge_selection_summaries(selection),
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
        "model_type": "resa_v2_explicit_cross_layer_selection_history",
        "test_hdf5_access": "forbidden_and_not_performed",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Development override; formal runs use the YAML value.")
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
    _seed(args.seed)
    device = _device(args.device or str(cfg["training"].get("device", "auto")))
    model, initialization = _make_model(cfg)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"].get("weight_decay", 0.0)))
    train_loader = _loader(root, cfg, "train", args.max_train_wsis, args.seed)
    val_loader = _loader(root, cfg, "val", args.max_val_wsis, args.seed)
    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    resumed_from = None
    if args.resume is not None:
        resume_path = _resolve(root, args.resume)
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = list(checkpoint.get("history", []))
        best_score = float(checkpoint.get("best_score", best_score))
        best_epoch = int(checkpoint.get("best_epoch", best_epoch))
        stale_epochs = int(checkpoint.get("stale_epochs", stale_epochs))
        start_epoch = int(checkpoint["epoch"]) + 1
        resumed_from = str(resume_path)
    (output / "initialization_audit.json").write_text(json.dumps(initialization, indent=2), encoding="utf-8")
    (output / "parameter_count.json").write_text(json.dumps({"total": initialization["v2_parameter_count"], "v0_reference": initialization["v0_parameter_count"]}, indent=2), encoding="utf-8")
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    total_epochs = int(args.epochs if args.epochs is not None else cfg["training"]["epochs"])
    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        train_losses, train_selection, train_scorer = [], [], []
        epoch_started = time.perf_counter()
        for batch in train_loader:
            _, loss, traces = _step(model, batch, device, optimizer)
            train_losses.append(float(loss.cpu()))
            train_selection.append(_selection_summary(traces))
            train_scorer.append(_scorer_diagnostics(model))
        validation = _evaluate(model, val_loader, device, int(cfg["model"]["n_classes"]))
        val_score = float(validation["metrics"]["auroc_macro_ovr"])
        comparable_score = val_score if math.isfinite(val_score) else -float(validation["loss"])
        improved = comparable_score > best_score or best_epoch == 0
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": validation["loss"],
            "val_metrics": validation["metrics"],
            "val_patient_metrics": validation["patient_metrics"],
            "epoch_seconds": time.perf_counter() - epoch_started,
            "train_selection_history": _merge_selection_summaries(train_selection),
            "val_selection_history": validation["selection_history"],
            "scorer_gradient_last_batch": train_scorer[-1] if train_scorer else None,
            "alpha": {name: parameter.detach().cpu().tolist() for name, parameter in model.named_parameters() if name.endswith(".alpha")},
            "beta": {name: parameter.detach().cpu().tolist() for name, parameter in model.named_parameters() if name.endswith(".beta")},
        }
        history.append(record)
        validation["predictions"].to_csv(output / f"predictions_val_epoch_{epoch}.csv", index=False)
        validation["patient_predictions"].to_csv(output / f"predictions_val_patient_epoch_{epoch}.csv", index=False)
        if improved:
            best_score = comparable_score
            best_epoch = epoch
            stale_epochs = 0
            payload = _checkpoint_payload(model, optimizer, cfg, args, epoch, history, best_score, best_epoch, stale_epochs)
            torch.save(payload, output / "checkpoint_best.pt")
            validation["predictions"].to_csv(output / "predictions_val_wsi_best.csv", index=False)
            validation["patient_predictions"].to_csv(output / "predictions_val_patient_best.csv", index=False)
        elif bool(cfg["training"].get("early_stopping", True)):
            stale_epochs += 1
        torch.save(_checkpoint_payload(model, optimizer, cfg, args, epoch, history, best_score, best_epoch, stale_epochs), output / "checkpoint_latest.pt")
        print({"epoch": epoch, "train_loss": record["train_loss"], "val_loss": record["val_loss"], "val_auroc": val_score, "best_epoch": best_epoch}, flush=True)
        if bool(cfg["training"].get("early_stopping", True)) and stale_epochs >= int(cfg["training"].get("early_stopping_patience", 8)):
            break
    manifest_path = _resolve(root, cfg["data"]["manifest"])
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
        "parameter_count_total": initialization["v2_parameter_count"],
        "parameter_count_v0_reference": initialization["v0_parameter_count"],
        "initialization_audit": initialization,
        "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "feature_root": str(_resolve(root, cfg["data"]["feature_root"])),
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
