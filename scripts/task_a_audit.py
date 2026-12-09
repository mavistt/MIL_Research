#!/usr/bin/env python3
"""CPU-first audit of existing BRACS training records and validation predictions.

This script never trains, never selects a checkpoint, and never opens Test HDF5
features. Test prediction CSVs are summarized only descriptively.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics
from scripts.bracs_conch_v15.max_bag_gate import model_for
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h


MODELS = ["abmil", "clam_sb", "dense_transformer", "resa_v0", "resa_v1", "resa_v2"]
SEEDS = [42, 123]
METRICS = ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]


def json_dump(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf-8")


def finite(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load_predictions(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path)
    probability_columns = [f"probability_{i}" for i in range(3)]
    probabilities = frame[probability_columns].to_numpy(dtype=float)
    labels = frame["label"].to_numpy(dtype=int)
    metrics = classification_metrics(labels, probabilities, 3)
    return frame, metrics


def metric_rows(model: str, seed: int, epoch, metrics: dict, source: str) -> list[dict]:
    rows = [{"model": model, "seed": seed, "epoch": epoch, "source": source, "metric": metric, "value": metrics.get(metric)} for metric in METRICS]
    for class_id, values in metrics.get("per_class", {}).items():
        for metric in ["precision", "recall", "f1", "support"]:
            rows.append({"model": model, "seed": seed, "epoch": epoch, "source": source, "metric": f"class_{class_id}_{metric}", "value": values.get(metric)})
    return rows


def history_metrics(model_dir: Path, model: str, seed: int, output_root: Path) -> tuple[list[dict], list[dict], dict]:
    epoch_rows: list[dict] = []
    detail_rows: list[dict] = []
    diagnostics: dict = {}
    history_json = model_dir / "history.json"
    history_csv = model_dir / "training_history.csv"
    if history_json.exists():
        history = json.loads(history_json.read_text(encoding="utf-8"))
        diagnostics = {"history_epochs": len(history), "history_keys": sorted(history[0].keys()) if history else []}
        for record in history:
            epoch = int(record["epoch"])
            pred_path = model_dir / f"predictions_val_epoch_{epoch}.csv"
            if pred_path.exists():
                _, metrics = load_predictions(pred_path)
                source = "epoch_prediction_csv"
            else:
                metrics = record.get("val_metrics", {})
                source = "history_json"
            epoch_rows.extend(metric_rows(model, seed, epoch, metrics, source))
            detail_rows.append({"model": model, "seed": seed, "epoch": epoch, "source": source, "metrics": metrics})
        diagnostics["history"] = history
    elif history_csv.exists():
        frame = pd.read_csv(history_csv)
        diagnostics = {"history_epochs": int(len(frame)), "history_keys": list(frame.columns), "per_epoch_class_metrics": "missing_from_formal_baseline_records"}
        for record in frame.to_dict(orient="records"):
            epoch = int(record["epoch"])
            for metric, key in [("auroc_macro_ovr", "val_auroc_macro_ovr"), ("auprc_macro_ovr", "val_auprc_macro_ovr")]:
                epoch_rows.append({"model": model, "seed": seed, "epoch": epoch, "source": "training_history_csv", "metric": metric, "value": record.get(key)})
            epoch_rows.append({"model": model, "seed": seed, "epoch": epoch, "source": "training_history_csv", "metric": "val_loss", "value": record.get("val_loss")})
            epoch_rows.append({"model": model, "seed": seed, "epoch": epoch, "source": "training_history_csv", "metric": "train_loss", "value": record.get("train_loss")})
    final_candidates = [model_dir / "predictions_val_wsi_final.csv", model_dir / "predictions_val_wsi_best.csv"]
    final_path = next((path for path in final_candidates if path.exists()), None)
    if final_path is not None:
        _, final_metrics = load_predictions(final_path)
        epoch_rows.extend(metric_rows(model, seed, "final_checkpoint", final_metrics, "final_validation_prediction"))
        detail_rows.append({"model": model, "seed": seed, "epoch": "final_checkpoint", "source": "final_validation_prediction", "metrics": final_metrics})
    return epoch_rows, detail_rows, diagnostics


def prediction_distribution(source_root: Path, model: str, seed: int, scope: str, path: Path) -> list[dict]:
    if not path.exists():
        return [{"model": model, "seed": seed, "scope": scope, "status": "missing", "path": str(path)}]
    frame = pd.read_csv(path)
    probabilities = frame[[f"probability_{i}" for i in range(3)]].to_numpy(dtype=float)
    rows = []
    for class_id in range(3):
        values = probabilities[:, class_id]
        rows.append({"model": model, "seed": seed, "scope": scope, "class_id": class_id, "status": "ok", "path": str(path), "n": len(frame), "true_count": int((frame["label"] == class_id).sum()), "predicted_count": int((frame["predicted_label"] == class_id).sum()), "probability_mean": float(values.mean()), "probability_std": float(values.std()), "probability_p05": float(np.quantile(values, 0.05)), "probability_median": float(np.quantile(values, 0.5)), "probability_p95": float(np.quantile(values, 0.95))})
    return rows


def alignment(rows: list[dict]) -> list[dict]:
    result = []
    for model in MODELS:
        for seed in SEEDS:
            current = [row for row in rows if row["model"] == model and row["seed"] == seed and isinstance(row["epoch"], int)]
            metric_values: dict[str, list[tuple[int, float]]] = {metric: [] for metric in ["auroc_macro_ovr", "macro_f1"]}
            for row in current:
                value = finite(row.get("value"))
                if row["metric"] in metric_values and value is not None:
                    metric_values[row["metric"]].append((int(row["epoch"]), value))
            auroc = max(metric_values["auroc_macro_ovr"], key=lambda pair: pair[1]) if metric_values["auroc_macro_ovr"] else None
            macro_f1 = max(metric_values["macro_f1"], key=lambda pair: pair[1]) if metric_values["macro_f1"] else None
            result.append({"model": model, "seed": seed, "best_auroc_epoch": None if auroc is None else auroc[0], "best_auroc": None if auroc is None else auroc[1], "best_macro_f1_epoch": None if macro_f1 is None else macro_f1[0], "best_macro_f1": None if macro_f1 is None else macro_f1[1], "same_best_epoch": None if auroc is None or macro_f1 is None else auroc[0] == macro_f1[0], "evidence": "missing_per_epoch_macro_f1_for_baseline" if macro_f1 is None else "per_epoch_validation_predictions_or_history"})
    return result


def diagnostics(source_root: Path) -> dict:
    result = {}
    for model in ["resa_v0", "resa_v1", "resa_v2"]:
        for seed in SEEDS:
            path = source_root / "outputs/formal/bracs_conch_v15" / model / f"seed{seed}" / "history.json"
            if not path.exists():
                result[f"{model}_seed{seed}"] = {"status": "missing"}
                continue
            history = json.loads(path.read_text(encoding="utf-8"))
            if model == "resa_v0":
                entries = []
                for record in history:
                    diag = record.get("scorer_diagnostics") or {}
                    entries.append({"epoch": record.get("epoch"), "max_weight_grad_norm_by_layer": diag.get("max_weight_grad_norm_by_layer"), "changed_batches_by_layer": diag.get("changed_batches_by_layer"), "last_batch": diag.get("last_batch")})
                result[f"{model}_seed{seed}"] = {"status": "ok", "scorer": entries}
            elif model == "resa_v1":
                entries = []
                for record in history:
                    diagnostics_value = record.get("selector_diagnostics_last_batch", {})
                    entries.append({"epoch": record.get("epoch"), "selector": diagnostics_value, "batch_count": record.get("selector_diagnostics_batches")})
                result[f"{model}_seed{seed}"] = {"status": "ok", "selector": entries}
            else:
                result[f"{model}_seed{seed}"] = {"status": "ok", "scorer_gradient": [{"epoch": r.get("epoch"), "value": r.get("scorer_gradient_last_batch") } for r in history], "alpha": [{"epoch": r.get("epoch"), "value": r.get("alpha")} for r in history], "beta": [{"epoch": r.get("epoch"), "value": r.get("beta")} for r in history]}
    return result


def score_trace_audit(source_root: Path, output_root: Path, device_name: str) -> list[dict]:
    rows: list[dict] = []
    device = torch.device(device_name)
    config_dir = source_root / "configs/experiments/bracs_conch_v15"
    for model in ["resa_v0", "resa_v1", "resa_v2"]:
        for seed in SEEDS:
            cfg_path = config_dir / f"bracs_config_{model}.yaml"
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            checkpoint_path = source_root / "outputs/formal/bracs_conch_v15" / model / f"seed{seed}" / "checkpoint_best.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model_obj = model_for(cfg, model).to(device)
            model_obj.load_state_dict(checkpoint["model"], strict=True)
            model_obj.eval()
            data = cfg["data"]
            feature_root = data.get("data_root", data.get("feature_root"))
            dataset = Uni2HHDF5Bags(source_root / data["manifest"], source_root / feature_root, split="val", task=str(data["task"]), expected_feature_dim=int(cfg["model"]["input_dim"]))
            for index in range(len(dataset)):
                sample = collate_uni2h([dataset[index]])
                x = sample["features"].to(device)
                mask = sample["mask"].to(device)
                captured: dict[int, torch.Tensor] = {}
                hooks = []
                for layer, block in enumerate(model_obj.blocks):
                    hooks.append(block.attn.register_forward_pre_hook(lambda module, args, layer=layer: captured.__setitem__(layer, args[0].detach())))
                with torch.no_grad():
                    _, traces = model_obj(x, mask, return_trace=True)
                for hook in hooks:
                    hook.remove()
                for layer, trace in enumerate(traces):
                    attn = model_obj.blocks[layer].attn
                    if hasattr(trace, "scores") and trace.scores.numel() > 0:
                        scores = trace.scores.detach()
                    elif hasattr(attn, "_scores"):
                        scores = attn._scores(captured[layer]).detach()
                    else:
                        scores = attn.scorer(captured[layer][:, 1:]).transpose(1, 2).detach()
                    probs = torch.softmax(scores / float(cfg["model"].get("selection_temperature", 1.0)), dim=-1)
                    indices = trace.indices[:, :, 1:].detach()
                    selected_prob = torch.gather(probs, dim=-1, index=indices - 1)
                    entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)
                    pair_jaccards = []
                    new_ratio = None
                    if layer > 0:
                        previous = traces[layer - 1].indices[:, :, 1:].detach()
                        new_ratio = float(np.mean([1.0 - len(set(previous[0, head].tolist()) & set(indices[0, head].tolist())) / max(1, indices.shape[-1]) for head in range(indices.shape[1])]))
                    for left in range(indices.shape[1]):
                        for right in range(left + 1, indices.shape[1]):
                            left_set, right_set = set(indices[0, left].tolist()), set(indices[0, right].tolist())
                            pair_jaccards.append(len(left_set & right_set) / max(1, len(left_set | right_set)))
                    rows.append({"model": model, "seed": seed, "slide_id": sample["slide_id"][0], "layer": layer, "patches": int(scores.shape[-1]), "heads": int(scores.shape[1]), "selected_per_head": int(indices.shape[-1]), "score_mean": float(scores.mean()), "score_std": float(scores.std()), "score_p05": float(torch.quantile(scores, 0.05)), "score_median": float(torch.quantile(scores, 0.5)), "score_p95": float(torch.quantile(scores, 0.95)), "softmax_weight_mean": float(probs.mean()), "softmax_weight_std": float(probs.std()), "softmax_entropy_mean": float(entropy.mean()), "selected_softmax_weight_mean": float(selected_prob.mean()), "head_pairwise_jaccard": float(np.mean(pair_jaccards)) if pair_jaccards else None, "cross_head_diversity": float(1.0 - np.mean(pair_jaccards)) if pair_jaccards else None, "newly_selected_patch_ratio": new_ratio})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("reports/mechanism_audit"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    epoch_rows, detail_rows = [], []
    all_diagnostics = {}
    distributions = []
    for model in MODELS:
        for seed in SEEDS:
            model_dir = source_root / "outputs/formal/bracs_conch_v15" / model / f"seed{seed}"
            rows, details, diag = history_metrics(model_dir, model, seed, output_root)
            epoch_rows.extend(rows)
            detail_rows.extend(details)
            all_diagnostics[f"{model}_seed{seed}"] = diag
            val_path = next((path for path in [model_dir / "predictions_val_wsi_final.csv", model_dir / "predictions_val_wsi_best.csv"] if path.exists()), model_dir / "predictions_val_wsi_final.csv")
            distributions.extend(prediction_distribution(source_root, model, seed, "validation", val_path))
            distributions.extend(prediction_distribution(source_root, model, seed, "test_descriptive_only", model_dir / "test_eval/predictions_test.csv"))
    pd.DataFrame(epoch_rows).to_csv(output_root / "task_a_epoch_metrics.csv", index=False)
    pd.DataFrame(distributions).to_csv(output_root / "task_a_prediction_distribution.csv", index=False)
    json_dump(detail_rows, output_root / "task_a_epoch_metric_details.json")
    json_dump(alignment(epoch_rows), output_root / "task_a_best_epoch_alignment.json")
    json_dump(diagnostics(source_root), output_root / "task_a_training_diagnostics.json")
    trace_rows = score_trace_audit(source_root, output_root, args.device)
    pd.DataFrame(trace_rows).to_csv(output_root / "task_a_selection_score_summary.csv", index=False)
    protocol = []
    for model in MODELS:
        cfg = yaml.safe_load((source_root / "configs/experiments/bracs_conch_v15" / f"bracs_config_{model}.yaml").read_text(encoding="utf-8"))
        for seed in SEEDS:
            meta_path = source_root / "outputs/formal/bracs_conch_v15" / model / f"seed{seed}" / "run_metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            protocol.append({"model": model, "seed": seed, "input_dim": cfg["model"]["input_dim"], "n_classes": cfg["model"]["n_classes"], "optimizer": cfg["training"]["optimizer"], "learning_rate": cfg["training"]["learning_rate"], "weight_decay": cfg["training"].get("weight_decay"), "epochs": cfg["training"]["epochs"], "early_stopping": cfg["training"].get("early_stopping"), "patience": cfg["training"].get("early_stopping_patience"), "budget": cfg["model"].get("budget"), "manifest_sha256": meta.get("manifest_sha256"), "code_commit": meta.get("code_commit"), "initialization": meta.get("initialization", "not_recorded"), "test_hdf5_access": meta.get("test_hdf5_access")})
    json_dump(protocol, output_root / "task_a_protocol_audit.json")
    print(json.dumps({"output_root": str(output_root), "epoch_rows": len(epoch_rows), "distribution_rows": len(distributions), "trace_rows": len(trace_rows)}, indent=2))


if __name__ == "__main__":
    main()
