from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.ablation.core import build_model


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _jaccard(a: set[int], b: set[int]) -> float:
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def _loader(root: Path, cfg: dict) -> DataLoader:
    dataset = Uni2HHDF5Bags(
        _resolve(root, cfg["data"]["manifest"]),
        _resolve(root, cfg["data"]["data_root"]),
        split="val",
        task=str(cfg["data"]["task"]),
        expected_feature_dim=1536,
    )
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_uni2h)


def _model(root: Path, cfg: dict, checkpoint: Path, policy: str, device: torch.device):
    cfg = json.loads(json.dumps(cfg))
    cfg["model"]["policy"] = policy
    model = build_model(cfg).to(device)
    state = torch.load(_resolve(root, checkpoint), map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def _run(root: Path, cfg: dict, checkpoint: Path, policy: str, random_seed: int, output: Path, device: torch.device):
    model = _model(root, cfg, checkpoint, policy, device)
    labels, probabilities, prediction_rows, all_indices, patch_counts = [], [], [], {}, {}
    for batch in _loader(root, cfg):
        x = batch["features"].to(device)
        mask = batch["mask"].to(device)
        context = {"seed": random_seed, "slide_ids": list(batch["slide_id"])}
        logits, traces = model(x, mask, context=context, return_trace=True)
        probability = torch.softmax(logits, dim=1).cpu().numpy()[0]
        label = int(batch["label"][0])
        slide = str(batch["slide_id"][0])
        labels.append(label)
        probabilities.append(probability.tolist())
        row = {"slide_id": slide, "patient_id": str(batch["patient_id"][0]), "label": label, "predicted_label": int(np.argmax(probability))}
        row.update({f"probability_{i}": float(probability[i]) for i in range(len(probability))})
        prediction_rows.append(row)
        layer_indices = []
        for trace in traces:
            values = trace.indices[0, :, 1:].detach().cpu().numpy()
            layer_indices.append(values)
        all_indices[slide] = np.asarray(layer_indices, dtype=np.int64)
        patch_counts[slide] = int(x.shape[1] - 1)
    predictions = pd.DataFrame(prediction_rows)
    probs = predictions[[c for c in predictions.columns if c.startswith("probability_")]].to_numpy()
    metrics = classification_metrics(predictions["label"].tolist(), probs, int(cfg["model"]["n_classes"]))
    patient_rows = []
    for patient_id, group in predictions.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group["label"].iloc[0])}
        for cls in range(int(cfg["model"]["n_classes"])):
            row[f"probability_{cls}"] = float(group[f"probability_{cls}"].mean())
        row["predicted_label"] = int(np.argmax([row[f"probability_{cls}"] for cls in range(int(cfg["model"]["n_classes"]))]))
        patient_rows.append(row)
    patient = pd.DataFrame(patient_rows)
    patient_metrics = classification_metrics(patient["label"].tolist(), patient[[c for c in patient.columns if c.startswith("probability_")]].to_numpy(), int(cfg["model"]["n_classes"]))
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    patient.to_csv(output / "patient_predictions.csv", index=False)
    np.savez_compressed(output / "selection_indices.npz", **{str(k): v for k, v in all_indices.items()})
    stats = {}
    for slide, values in all_indices.items():
        layer_stats = []
        for layer, layer_values in enumerate(values):
            sets = [set(map(int, row)) for row in layer_values]
            pairwise = [_jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
            layer_stats.append({
                "layer": layer,
                "head_jaccard_mean": float(np.mean(pairwise)) if pairwise else 1.0,
                "union_size": len(set().union(*sets)),
                "per_head_k": [len(s) for s in sets],
            })
        if len(values) > 1:
            previous = [set(map(int, row)) for row in values[0]]
            current = [set(map(int, row)) for row in values[1]]
            layer_stats[1]["layer_jaccard_by_head"] = [_jaccard(a, b) for a, b in zip(previous, current)]
            layer_stats[1]["headwise_new_selection_rate"] = [len(b - a) / len(b) for a, b in zip(previous, current)]
        union = set().union(*(set(map(int, row)) for layer in values for row in layer))
        stats[slide] = {"patch_count": patch_counts[slide], "layers": layer_stats, "global_union_size": len(union)}
    (output / "selection_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    summary = {"policy": policy, "random_seed": random_seed, "n_wsi": len(predictions), "n_patients": len(patient), "metrics": metrics, "patient_metrics": patient_metrics}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = args.project_root.resolve()
    cfg = yaml.safe_load(_resolve(root, args.config).read_text())
    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    variants = [("I0_original", "learned_dynamic_independent", 0), ("I1_static", "static", 0), ("I2_shared", "shared", 0)]
    for seed in range(5):
        variants.append((f"I3_uniform_random_seed{seed}", "uniform_random", seed))
    report = {}
    for name, policy, seed in variants:
        report[name] = _run(root, cfg, args.checkpoint, policy, seed, _resolve(root, args.output_dir) / name, device)
    (_resolve(root, args.output_dir) / "stage_a_summary.json").write_text(json.dumps(report, indent=2, allow_nan=True), encoding="utf-8")


if __name__ == "__main__":
    main()
