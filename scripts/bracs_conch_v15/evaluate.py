"""Independent Test evaluation using one selected validation checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics, save_json
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from scripts.bracs_conch_v15.max_bag_gate import model_for, resolve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config_path = resolve(root, args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkpoint_path = resolve(root, args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint.get("config"), dict):
        cfg = checkpoint["config"]
    requested_device = args.device
    device = torch.device("cuda:0" if requested_device == "auto" and torch.cuda.is_available() else ("cpu" if requested_device == "auto" else requested_device))
    model_name = str(checkpoint.get("model_name", cfg["model"]["name"]))
    # V1's frozen trainer stores its canonical config name; the shared gate
    # factory accepts the short experiment key.
    factory_name = {"resa_v01_global_conditioned": "resa_v1"}.get(model_name, model_name)
    model = model_for(cfg, factory_name).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    data = cfg["data"]
    feature_root = data.get("data_root", data.get("feature_root"))
    dataset = Uni2HHDF5Bags(resolve(root, data["manifest"]), resolve(root, feature_root), split="test", task=str(data["task"]), expected_feature_dim=int(cfg["model"]["input_dim"]))
    rows, labels, probabilities, losses = [], [], [], []
    with torch.no_grad():
        for index in range(len(dataset)):
            batch = collate_uni2h([dataset[index]])
            x, mask, y = batch["features"].to(device), batch["mask"].to(device), batch["label"].to(device)
            logits, loss, _ = model.compute_validation_loss(y, x, mask)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy().astype(float)
            labels.append(int(y[0].cpu()))
            probabilities.append(probs.tolist())
            losses.append(float(loss.cpu()))
            row = {"slide_id": batch["slide_id"][0], "patient_id": batch["patient_id"][0], "label": int(y[0].cpu()), "predicted_label": int(np.argmax(probs))}
            row.update({f"probability_{class_id}": float(probs[class_id]) for class_id in range(int(cfg["model"]["n_classes"]))})
            rows.append(row)
    predictions = pd.DataFrame(rows)
    metrics = classification_metrics(labels, np.asarray(probabilities), int(cfg["model"]["n_classes"]))
    output = resolve(root, args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "predictions_test.csv", index=False)
    save_json(metrics, output / "metrics_test.json")
    metadata = {"model": model_name, "checkpoint": str(checkpoint_path), "checkpoint_epoch": checkpoint.get("epoch"), "selection_source": "best_validation_checkpoint", "test_used_for_selection": False, "test_used_for_threshold": False, "n_test_wsi": len(predictions), "mean_test_loss": float(np.mean(losses)), "metrics_level": "WSI", "patient_level_metrics": "not_reported_due_to_mixed_BRACS_labels_per_patient", "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip(), "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(), "manifest_sha256": hashlib.sha256(resolve(root, cfg["data"]["manifest"]).read_bytes()).hexdigest(), "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    save_json(metadata, output / "run_metadata.json")
    print(json.dumps({"output": str(output), "model": model_name, "n_test_wsi": len(predictions), "metrics": metrics}, indent=2, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
