"""Train one isolated ReSA-MIL Phase 2B baseline seed on Train/Val only."""

from __future__ import annotations

import argparse
import copy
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

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.baselines import build_baseline
from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics, save_json


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-train-wsis", type=int, default=0)
    parser.add_argument("--max-val-wsis", type=int, default=0)
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _optimizer(model: torch.nn.Module, cfg: dict):
    name = str(cfg.get("optimizer", "adam")).lower()
    lr = float(cfg["learning_rate"])
    wd = float(cfg.get("weight_decay", 0.0))
    betas = tuple(float(v) for v in cfg.get("betas", [0.9, 0.999]))
    if name == "lookahead_radam":
        from src.models.transmil.official_lookahead import Lookahead
        from src.models.transmil.official_radam import RAdam

        base = RAdam(model.parameters(), lr=lr, betas=betas, weight_decay=wd)
        return Lookahead(base, alpha=float(cfg.get("lookahead_alpha", 0.5)), k=int(cfg.get("lookahead_k", 6)))
    return torch.optim.Adam(model.parameters(), lr=lr, betas=betas, weight_decay=wd)


def _loader(root: Path, cfg: dict, split: str, max_wsis: int = 0, seed: int = 0) -> DataLoader:
    data_cfg = cfg["data"]
    manifest = _resolve(root, data_cfg["manifest"])
    dataset = Uni2HHDF5Bags(
        manifest,
        _resolve(root, data_cfg["data_root"]),
        split=split,
        task=str(data_cfg["task"]),
        expected_feature_dim=int(cfg["model"]["input_dim"]),
    )
    indices = list(range(len(dataset)))
    if max_wsis > 0 and max_wsis < len(indices):
        indices = sorted(indices, key=lambda i: dataset.records[i].patch_count)
        positions = np.linspace(0, len(indices) - 1, max_wsis, dtype=int).tolist()
        dataset = Subset(dataset, [indices[position] for position in positions])
    generator = torch.Generator().manual_seed(int(seed) + (0 if split == "train" else 1))
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=split == "train",
        num_workers=int(cfg["training"].get("num_workers", 0)),
        pin_memory=False,
        collate_fn=collate_uni2h,
        generator=generator,
    )


def _move(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return batch["features"].to(device), batch["mask"].to(device), batch["label"].to(device)


def _train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    count = 0
    started = time.perf_counter()
    for batch in loader:
        x, mask, y = _move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model.compute_training_loss(y, x, mask)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss for {batch['slide_id'][0]}")
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"Non-finite gradient for {batch['slide_id'][0]}")
        optimizer.step()
        total += float(loss.detach().cpu())
        count += 1
        del x, mask, y, batch
    return total / max(count, 1), time.perf_counter() - started, count


@torch.no_grad()
def _evaluate(model, loader, device, n_classes: int):
    model.eval()
    labels: list[int] = []
    probabilities: list[list[float]] = []
    rows: list[dict] = []
    losses = []
    started = time.perf_counter()
    for batch in loader:
        x, mask, y = _move(batch, device)
        logits, loss, _ = model.compute_validation_loss(y, x, mask)
        probs = torch.softmax(logits, dim=1)
        labels.extend(y.cpu().numpy().astype(int).tolist())
        probabilities.extend(probs.cpu().numpy().tolist())
        losses.append(float(loss.cpu()))
        for index, slide_id in enumerate(batch["slide_id"]):
            row = {"slide_id": slide_id, "patient_id": batch["patient_id"][index], "cohort": batch["cohort"][index], "split": batch["split"][index], "label": int(y[index].cpu())}
            row.update({f"probability_{class_id}": float(probs[index, class_id].cpu()) for class_id in range(n_classes)})
            row["predicted_label"] = int(probs[index].argmax().cpu())
            rows.append(row)
        del x, mask, y, batch
    probs_array = np.asarray(probabilities, dtype=float)
    wsi_metrics = classification_metrics(labels, probs_array, n_classes)
    frame = pd.DataFrame(rows)
    patient_rows = []
    for patient_id, group in frame.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group["label"].iloc[0]), "wsi_count": int(len(group))}
        for class_id in range(n_classes):
            row[f"probability_{class_id}"] = float(group[f"probability_{class_id}"].mean())
        row["predicted_label"] = int(np.argmax([row[f"probability_{class_id}"] for class_id in range(n_classes)]))
        patient_rows.append(row)
    patient_frame = pd.DataFrame(patient_rows)
    patient_metrics = classification_metrics(patient_frame["label"], patient_frame[[f"probability_{i}" for i in range(n_classes)]], n_classes)
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "wsi_metrics": wsi_metrics,
        "patient_metrics": patient_metrics,
        "wsi_predictions": frame,
        "patient_predictions": patient_frame,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    args = _args()
    root = args.project_root.resolve()
    config_path = _resolve(root, str(args.config))
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("reproducibility", {})["training_seed"] = int(args.seed)
    _seed_everything(args.seed)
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
    device = _device(str(cfg["training"].get("device", "auto")))
    n_classes = int(cfg["model"]["n_classes"])
    train_loader = _loader(root, cfg, "train", args.max_train_wsis, args.seed)
    val_loader = _loader(root, cfg, "val", args.max_val_wsis, args.seed)
    model = build_baseline(cfg).to(device)
    optimizer = _optimizer(model, cfg["training"])
    scheduler = None
    if str(cfg["training"].get("scheduler", "")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["training"]["epochs"]), eta_min=float(cfg["training"].get("scheduler_eta_min", 0.0)))
    best = -float("inf")
    best_epoch = 0
    stale = 0
    history = []
    start_epoch = 1
    resume_record = []
    if args.resume is not None:
        resume_path = _resolve(root, str(args.resume))
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = list(checkpoint.get("history", []))
        best = float(checkpoint.get("best", best))
        best_epoch = int(checkpoint.get("best_epoch", best_epoch))
        stale = int(checkpoint.get("stale", stale))
        start_epoch = int(checkpoint["epoch"]) + 1
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        resume_record.append({"checkpoint": str(resume_path), "checkpoint_epoch": int(checkpoint["epoch"]), "checkpoint_code_commit": checkpoint.get("code_commit"), "resume_target_epoch": start_epoch})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_all = time.perf_counter()
    for epoch in range(start_epoch, int(cfg["training"]["epochs"]) + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_loss, train_seconds, train_count = _train_epoch(model, train_loader, optimizer, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val = _evaluate(model, val_loader, device, n_classes)
        score = float(val["wsi_metrics"]["auroc_macro_ovr"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"], "val_auroc_macro_ovr": score, "val_auprc_macro_ovr": val["wsi_metrics"]["auprc_macro_ovr"], "train_seconds": train_seconds, "train_wsi_count": train_count, "val_seconds": val["elapsed_seconds"]})
        print(history[-1], flush=True)
        fallback_first_checkpoint = best_epoch == 0 and np.isfinite(val["loss"])
        improved = (np.isfinite(score) and score > best) or fallback_first_checkpoint
        should_stop = False
        if improved:
            best = score if np.isfinite(score) else best
            best_epoch = epoch
            stale = 0
        elif bool(cfg["training"].get("early_stopping", True)):
            stale += 1
            if epoch >= int(cfg["training"].get("early_stopping_min_epoch", 1)) and stale >= int(cfg["training"].get("early_stopping_patience", 10)):
                should_stop = True
        if scheduler is not None:
            scheduler.step()
        checkpoint_payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": None if scheduler is None else scheduler.state_dict(), "epoch": epoch, "val_metrics": val["wsi_metrics"], "config": cfg, "history": history, "best": best, "best_epoch": best_epoch, "stale": stale, "seed": int(args.seed), "code_commit": code_commit, "config_sha256": config_sha256, "manifest_sha256": manifest_sha256, "assigned_gpu": assigned_gpu}
        torch.save(checkpoint_payload, output / "checkpoint_latest.pt")
        if improved:
            torch.save(checkpoint_payload, output / "checkpoint_best.pt")
            val["wsi_predictions"].to_csv(output / "predictions_val_wsi.csv", index=False)
            val["patient_predictions"].to_csv(output / "predictions_val_patient.csv", index=False)
            save_json(val["wsi_metrics"], output / "metrics_val_wsi.json")
            save_json(val["patient_metrics"], output / "metrics_val_patient.json")
        if should_stop:
            break
    if not (output / "checkpoint_best.pt").exists():
        raise RuntimeError("No finite validation checkpoint was produced")
    checkpoint = torch.load(output / "checkpoint_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    final_val = _evaluate(model, val_loader, device, n_classes)
    final_val["wsi_predictions"].to_csv(output / "predictions_val_wsi_final.csv", index=False)
    final_val["patient_predictions"].to_csv(output / "predictions_val_patient_final.csv", index=False)
    save_json(final_val["wsi_metrics"], output / "metrics_val_wsi_final.json")
    save_json(final_val["patient_metrics"], output / "metrics_val_patient_final.json")
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    metadata = {
        "task": cfg["data"]["task"], "baseline": cfg["model"]["name"], "seed": args.seed, "device": str(device),
        "code_commit": code_commit, "config_sha256": config_sha256,
        "config_path": str(config_path), "manifest": str(manifest), "manifest_sha256": manifest_sha256,
        "input_dim": cfg["model"]["input_dim"], "n_classes": n_classes, "best_epoch": best_epoch, "actual_epochs": len(history),
        "max_train_wsis": args.max_train_wsis, "max_val_wsis": args.max_val_wsis,
        "total_training_seconds": time.perf_counter() - started_all, "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "assigned_gpu": assigned_gpu, "gpu_total_memory_mb": round(torch.cuda.get_device_properties(device).total_memory / (1024 * 1024), 2) if device.type == "cuda" else None, "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None,
        "test_hdf5_access": "forbidden_and_not_performed", "selection_metric": "val_wsi_auroc_macro_ovr", "patient_aggregation": "mean_probability_per_patient", "resumed_from": None if args.resume is None else str(_resolve(root, str(args.resume))), "resume_record": resume_record, "latest_checkpoint": str(output / "checkpoint_latest.pt"),
    }
    save_json(metadata, output / "run_metadata.json")
    print(f"completed={output}", flush=True)


if __name__ == "__main__":
    main()
