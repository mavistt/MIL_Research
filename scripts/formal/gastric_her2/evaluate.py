#!/usr/bin/env python3
"""Evaluate completed formal Gastric HER2 checkpoints exactly once on Test."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/formal/gastric_her2"))
from train import GastricBags, MODEL_NAMES, choose_threshold, collate_one, make_model  # noqa: E402


def metrics(labels: list[int], probs: list[float], threshold: float) -> dict:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    try:
        auroc = float(roc_auc_score(y, p))
    except ValueError:
        auroc = float("nan")
    try:
        auprc = float(average_precision_score(y, p))
    except ValueError:
        auprc = float("nan")
    return {
        "n": int(len(y)),
        "auroc": auroc,
        "auprc": auprc,
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "confusion_matrix": cm.tolist(),
        "threshold": float(threshold),
    }


@torch.no_grad()
def evaluate_one(model, name, loader, device, threshold):
    model.eval()
    labels, probs, records = [], [], []
    for x, y, mask, slide_id, row in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        if name in {"a1", "a2", "a3", "a4"}:
            logits = model(x, mask, profile=False, slide_ids=slide_id)
        else:
            logits = model(x, mask)
        p = float(torch.softmax(logits, dim=1)[0, 1].item())
        label = int(y.item())
        labels.append(label)
        probs.append(p)
        records.append({"model": name, "Slide ID": slide_id, "Patient ID": row["Patient ID"], "label": label, "prob_1": p, "pred_threshold": int(p >= threshold), "pred_argmax": int(p >= 0.5)})
    return metrics(labels, probs, threshold), records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--metrics-csv", type=Path, required=True)
    ap.add_argument("--predictions-csv", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows = [r for r in csv.DictReader(args.manifest.open(encoding="utf-8")) if r["Split"] == "test"]
    loader = DataLoader(GastricBags(rows, args.data_root), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_one, pin_memory=device.type == "cuda")
    metric_rows, prediction_rows = [], []
    for name in MODEL_NAMES:
        for seed in (42, 123):
            run_dir = args.output_root / name / f"seed_{seed}"
            summary_path = run_dir / "run_summary.json"
            checkpoint = run_dir / "best.pt"
            if not summary_path.exists() or not checkpoint.exists():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            threshold = float(summary["val_threshold"])
            best_val_path = run_dir / "val_predictions_best.json"
            if best_val_path.exists():
                threshold = choose_threshold(json.loads(best_val_path.read_text(encoding="utf-8")))
            model = make_model(name).to(device)
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(state["model"])
            result, records = evaluate_one(model, name, loader, device, threshold)
            base = {"model": name, "seed": seed, "best_epoch": summary["best_epoch"], "best_val_auroc": summary["best_val_auroc"], **result}
            metric_rows.append(base)
            for record in records:
                prediction_rows.append({"seed": seed, **record})
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    args.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    args.predictions_csv.parent.mkdir(parents=True, exist_ok=True)
    if metric_rows:
        with args.metrics_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
            writer.writeheader(); writer.writerows(metric_rows)
        with args.predictions_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
            writer.writeheader(); writer.writerows(prediction_rows)
    print(json.dumps({"completed_runs": len(metric_rows), "metrics": str(args.metrics_csv), "predictions": str(args.predictions_csv)}))


if __name__ == "__main__":
    main()
