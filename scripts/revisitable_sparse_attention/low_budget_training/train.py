from __future__ import annotations

import argparse
import csv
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


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(root: Path, cfg: dict, split: str, seed: int):
    dataset = Uni2HHDF5Bags(
        resolve(root, cfg["data"]["manifest"]), resolve(root, cfg["data"]["data_root"]),
        split=split, task=cfg["data"]["task"], expected_feature_dim=int(cfg["model"]["input_dim"]),
    )
    generator = torch.Generator().manual_seed(seed + (0 if split == "train" else 1))
    loader = DataLoader(dataset, batch_size=1, shuffle=split == "train", generator=generator, num_workers=0, collate_fn=collate_uni2h)
    return loader, generator


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf-8")
    temporary.replace(path)


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def parameter_hash(model: torch.nn.Module, exclude_scorer: bool = False) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if exclude_scorer and ".scorer." in name:
            continue
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def selection_summary(traces, patch_count: int) -> dict:
    selected = []
    for trace in traces:
        # Trace indices contain CLS at index zero. Selection metrics are patch-only.
        selected.append([[int(v) - 1 for v in row[1:].detach().cpu().tolist()] for row in trace.indices[0]])
    layer_jaccard = []
    newly_selected_ratio = []
    diversity = []
    coverage = []
    for layer_sets in selected:
        union = set().union(*(set(row) for row in layer_sets))
        coverage.append(len(union) / max(1, patch_count))
        pairwise = []
        for i in range(len(layer_sets)):
            for j in range(i + 1, len(layer_sets)):
                a, b = set(layer_sets[i]), set(layer_sets[j])
                pairwise.append(len(a & b) / max(1, len(a | b)))
        diversity.append(1.0 - float(np.mean(pairwise)) if pairwise else 0.0)
    if len(selected) >= 2:
        for a, b in zip(selected[:-1], selected[1:]):
            layer_jaccard.append(float(np.mean([
                len(set(x) & set(y)) / max(1, len(set(x) | set(y))) for x, y in zip(a, b)
            ])))
            newly_selected_ratio.append(float(np.mean([
                len(set(y) - set(x)) / max(1, len(set(y))) for x, y in zip(a, b)
            ])))
    return {
        "layer_wise_selection_jaccard": layer_jaccard,
        "layer2_newly_selected_patch_ratio": newly_selected_ratio,
        "cross_head_selection_diversity": diversity,
        "overall_patch_coverage": coverage,
        "tokens_per_head": [len(row) + 1 for layer in selected for row in layer],
    }


@torch.no_grad()
def evaluate(model, loader, device, n_classes: int) -> dict:
    model.eval()
    rows, losses, selection_rows, forward_seconds = [], [], [], []
    for batch in loader:
        context = {"seed": int(getattr(model, "_run_seed", 0)), "slide_ids": list(batch["slide_id"])}
        x, mask, y = batch["features"].to(device), batch["mask"].to(device), batch["label"].to(device)
        started = time.perf_counter()
        logits, traces = model(x, mask, context=context, return_trace=True)
        forward_seconds.append(time.perf_counter() - started)
        loss = torch.nn.functional.cross_entropy(logits, y.reshape(-1).long())
        probability = torch.softmax(logits, 1).cpu().numpy()[0]
        row = {"slide_id": batch["slide_id"][0], "patient_id": batch["patient_id"][0], "label": int(y[0]), "predicted_label": int(probability.argmax())}
        row.update({f"probability_{i}": float(probability[i]) for i in range(n_classes)})
        rows.append(row)
        losses.append(float(loss.cpu()))
        selection_rows.append(selection_summary(traces, int(mask[0].sum().item()) - 0))
    predictions = pd.DataFrame(rows)
    pcols = [f"probability_{i}" for i in range(n_classes)]
    patient_rows = []
    single_label_rows = []
    mixed_patients = 0
    for patient_id, group in predictions.groupby("patient_id", sort=True):
        labels = set(group.label.astype(int).tolist())
        row = {"patient_id": patient_id, "label": int(group.label.iloc[0])}
        for i in range(n_classes):
            row[f"probability_{i}"] = float(group[f"probability_{i}"].mean())
        row["predicted_label"] = int(np.argmax([row[c] for c in pcols]))
        patient_rows.append(row)
        if len(labels) == 1:
            single_label_rows.append(row)
        else:
            mixed_patients += 1
    patient = pd.DataFrame(patient_rows)
    single_patient = pd.DataFrame(single_label_rows)
    metrics = classification_metrics(predictions.label.tolist(), predictions[pcols].to_numpy(), n_classes)
    patient_metrics = classification_metrics(single_patient.label.tolist(), single_patient[pcols].to_numpy(), n_classes) if len(single_patient) else {}
    return {
        "loss": float(np.mean(losses)), "metrics": metrics,
        "patient_metrics_single_label": patient_metrics,
        "mixed_patients_excluded": mixed_patients,
        "predictions": predictions, "patient_predictions": patient,
        "selection": {
            "layer_wise_selection_jaccard": list(np.nanmean([r["layer_wise_selection_jaccard"] for r in selection_rows], axis=0)) if selection_rows and selection_rows[0]["layer_wise_selection_jaccard"] else [],
            "layer2_newly_selected_patch_ratio": list(np.nanmean([r["layer2_newly_selected_patch_ratio"] for r in selection_rows], axis=0)) if selection_rows and selection_rows[0]["layer2_newly_selected_patch_ratio"] else [],
            "cross_head_selection_diversity": list(np.nanmean([r["cross_head_selection_diversity"] for r in selection_rows], axis=0)),
            "overall_patch_coverage": list(np.nanmean([r["overall_patch_coverage"] for r in selection_rows], axis=0)),
            "tokens_per_head": selection_rows[0]["tokens_per_head"] if selection_rows else [],
        },
        "forward_seconds": float(np.sum(forward_seconds)),
    }


def scorer_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.named_parameters() if ".scorer." in name}


def scorer_summary(model: torch.nn.Module, before: dict[str, torch.Tensor]) -> tuple[dict, dict]:
    grads, updates = {}, {}
    for name, value in model.named_parameters():
        if ".scorer." not in name:
            continue
        layer = name.split(".")[1]
        key = f"layer_{layer}"
        grads[key] = grads.get(key, 0.0) + (float(value.grad.detach().norm().cpu()) if value.grad is not None else 0.0)
        if name in before:
            updates[key] = updates.get(key, 0.0) + float((value.detach() - before[name]).norm().cpu())
    return grads, updates


def flatten_metrics(prefix: str, value: dict, row: dict) -> None:
    for key, item in value.items():
        if isinstance(item, (dict, list)):
            row[f"{prefix}{key}"] = json.dumps(item, sort_keys=True, allow_nan=True)
        else:
            row[f"{prefix}{key}"] = item


def write_epoch_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(args) -> None:
    root = args.project_root.resolve()
    cfg_path = resolve(root, args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    output = resolve(root, args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and args.resume is None:
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    status_path = output / "experiment_status.json"
    seed_all(args.seed)
    requested = args.device or cfg["training"].get("device", "auto")
    device = torch.device("cuda:0" if requested == "auto" and torch.cuda.is_available() else requested if requested != "auto" else "cpu")
    model = build_model(cfg).to(device)
    model._run_seed = args.seed
    init_hash = parameter_hash(model, exclude_scorer=True)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"].get("weight_decay", 0.0)))
    train_loader, train_generator = make_loader(root, cfg, "train", args.seed)
    val_loader, _ = make_loader(root, cfg, "val", args.seed)
    history, epoch_rows = [], []
    best_score, best_epoch, stale, start = -float("inf"), 0, 0, 1
    if args.resume:
        checkpoint = torch.load(resolve(root, args.resume), map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = list(checkpoint.get("history", []))
        epoch_rows = list(checkpoint.get("epoch_rows", []))
        best_score, best_epoch, stale = float(checkpoint.get("best_score", best_score)), int(checkpoint.get("best_epoch", 0)), int(checkpoint.get("stale_epochs", 0))
        start = int(checkpoint["epoch"]) + 1
        if checkpoint.get("rng_state") is not None:
            torch.set_rng_state(checkpoint["rng_state"])
        if checkpoint.get("cuda_rng_state") is not None and device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        if checkpoint.get("loader_generator_state") is not None:
            train_generator.set_state(checkpoint["loader_generator_state"])
    run_status = {"status": "RUNNING", "policy": cfg["model"].get("policy"), "seed": args.seed, "budget": cfg["model"].get("budget"), "current_epoch": start - 1, "best_epoch": best_epoch, "test_access": "forbidden_and_not_performed", "output_dir": str(output)}
    atomic_json(run_status, status_path)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start, int(cfg["training"]["epochs"]) + 1):
        model.train()
        train_losses, grad_acc, update_acc, step_count = [], {}, {}, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            before = scorer_snapshot(model)
            context = {"seed": args.seed, "slide_ids": list(batch["slide_id"])}
            logits, loss, _ = model.compute_training_loss(batch["label"].to(device), batch["features"].to(device), batch["mask"].to(device), context=context)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at {batch['slide_id'][0]}")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError(f"non-finite gradient at {batch['slide_id'][0]}")
            optimizer.step()
            grads, updates = scorer_summary(model, before)
            for key, value in grads.items(): grad_acc[key] = grad_acc.get(key, 0.0) + value
            for key, value in updates.items(): update_acc[key] = update_acc.get(key, 0.0) + value
            train_losses.append(float(loss.detach().cpu()))
            step_count += 1
        val = evaluate(model, val_loader, device, int(cfg["model"]["n_classes"]))
        record = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val["loss"], "val_metrics": val["metrics"], "val_patient_metrics_single_label": val["patient_metrics_single_label"], "selection": val["selection"], "scorer_grad_norm": {k: v / max(1, step_count) for k, v in grad_acc.items()}, "scorer_update_norm": {k: v / max(1, step_count) for k, v in update_acc.items()}, "validation_forward_seconds": val["forward_seconds"], "mixed_patients_excluded": val["mixed_patients_excluded"]}
        history.append(record)
        row = {"epoch": epoch, "train_loss": record["train_loss"], "val_loss": record["val_loss"], "validation_forward_seconds": val["forward_seconds"], "mixed_patients_excluded": val["mixed_patients_excluded"]}
        flatten_metrics("val_", val["metrics"], row)
        flatten_metrics("patient_single_label_", val["patient_metrics_single_label"], row)
        flatten_metrics("selection_", val["selection"], row)
        row["scorer_grad_norm"] = json.dumps(record["scorer_grad_norm"], sort_keys=True)
        row["scorer_update_norm"] = json.dumps(record["scorer_update_norm"], sort_keys=True)
        epoch_rows.append(row)
        write_epoch_csv(epoch_rows, output / "per_epoch_metrics.csv")
        val["predictions"].to_csv(output / f"predictions_val_epoch_{epoch}.csv", index=False)
        val["patient_predictions"].to_csv(output / f"predictions_val_patient_epoch_{epoch}.csv", index=False)
        score = float(val["metrics"]["auroc_macro_ovr"])
        improved = np.isfinite(score) and score > best_score
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg, "seed": args.seed, "epoch": epoch, "history": history, "epoch_rows": epoch_rows, "best_score": best_score, "best_epoch": best_epoch, "stale_epochs": stale}, output / "checkpoint_best.pt")
            val["predictions"].to_csv(output / "predictions_val_wsi_best.csv", index=False)
            val["patient_predictions"].to_csv(output / "predictions_val_patient_best.csv", index=False)
        else:
            stale += 1
        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg, "seed": args.seed, "epoch": epoch, "history": history, "epoch_rows": epoch_rows, "best_score": best_score, "best_epoch": best_epoch, "stale_epochs": stale, "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None, "loader_generator_state": train_generator.get_state()}
        atomic_torch_save(payload, output / "checkpoint_latest.pt")
        run_status.update({"status": "RUNNING", "current_epoch": epoch, "best_epoch": best_epoch, "best_validation_macro_auroc": best_score, "stale_epochs": stale, "latest_checkpoint": str(output / "checkpoint_latest.pt"), "best_checkpoint": str(output / "checkpoint_best.pt") if best_epoch else None})
        atomic_json(run_status, status_path)
        print({"epoch": epoch, "train_loss": record["train_loss"], "val_loss": record["val_loss"], "val_auroc": score, "scorer_grad_norm": record["scorer_grad_norm"]}, flush=True)
        if bool(cfg["training"].get("early_stopping", True)) and stale >= int(cfg["training"].get("early_stopping_patience", 8)):
            break
    elapsed = time.perf_counter() - started
    metadata = {"status": "COMPLETED", "policy": cfg["model"].get("policy"), "task": cfg["data"]["task"], "seed": args.seed, "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "epochs": len(history), "best_epoch": best_epoch, "best_validation_macro_auroc": best_score, "total_seconds": elapsed, "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None, "shared_initialization_hash": init_hash, "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip(), "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(), "manifest_sha256": hashlib.sha256(resolve(root, cfg["data"]["manifest"]).read_bytes()).hexdigest(), "test_hdf5_access": "forbidden_and_not_performed", "patient_metric_note": "WSI-level metrics are primary. Simple-mean patient metrics are auxiliary; mixed-label patients are excluded from the single-label patient summary."}
    atomic_json(metadata, output / "run_metadata.json")
    atomic_json(history[-1] if history else {}, output / "latest_epoch_metrics.json")
    run_status.update(metadata)
    atomic_json(run_status, status_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else args.project_root / args.output_dir
    try:
        run(args)
    except Exception as exc:
        output.mkdir(parents=True, exist_ok=True)
        atomic_json({"status": "FAILED", "seed": args.seed, "error": repr(exc), "test_access": "forbidden_and_not_performed"}, output / "experiment_status.json")
        raise


if __name__ == "__main__":
    main()
