#!/usr/bin/env python3
"""Validation-only fixed-checkpoint intervention audit for BRACS ReSA V0."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.bracs_conch_v15.max_bag_gate import model_for
from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h


RANDOM_SEEDS = [7, 17, 29]


def set_indices(scores: torch.Tensor, budget: float, mode: str, random_seed: int, wsi_index: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, patches = scores.shape
    selected = min(patches, max(1, math.ceil(patches * budget)))
    if mode.startswith("uniform_random"):
        indices = torch.empty(batch, heads, selected, dtype=torch.long, device=scores.device)
        for b in range(batch):
            for head in range(heads):
                generator = torch.Generator(device="cpu").manual_seed(int(random_seed + 1009 * wsi_index + 101 * layer + 17 * head + 10007 * b))
                indices[b, head] = torch.randperm(patches, generator=generator)[:selected].to(scores.device)
        effective_scores = torch.zeros_like(scores)
    else:
        indices = scores.topk(selected, dim=-1, largest=True, sorted=False).indices.sort(dim=-1).values
        effective_scores = scores
    return indices, effective_scores


def selection_metrics(indices: list[torch.Tensor]) -> dict:
    per_layer_jaccard, per_layer_diversity, per_layer_new = [], [], []
    for layer, current in enumerate(indices):
        current = current[0]
        pair = []
        for left in range(current.shape[0]):
            for right in range(left + 1, current.shape[0]):
                a, b = set(current[left].tolist()), set(current[right].tolist())
                pair.append(len(a & b) / max(1, len(a | b)))
        per_layer_jaccard.append(float(np.mean(pair)) if pair else 1.0)
        per_layer_diversity.append(float(1.0 - per_layer_jaccard[-1]))
        if layer > 0:
            previous = indices[layer - 1][0]
            per_head = []
            for head in range(current.shape[0]):
                per_head.append(1.0 - len(set(previous[head].tolist()) & set(current[head].tolist())) / max(1, current.shape[1]))
            per_layer_new.append(float(np.mean(per_head)))
    return {
        "topk_jaccard_mean": float(np.mean(per_layer_jaccard)),
        "cross_head_diversity_mean": float(np.mean(per_layer_diversity)),
        "newly_selected_patch_ratio_mean": float(np.mean(per_layer_new)) if per_layer_new else 0.0,
        "layer_topk_jaccard": per_layer_jaccard,
        "layer_cross_head_diversity": per_layer_diversity,
        "layer_newly_selected_patch_ratio": per_layer_new,
    }


def forward_v0(model, x: torch.Tensor, mask: torch.Tensor, mode: str, random_seed: int, wsi_index: int):
    h = model._prepare(x, mask)
    base_scoring = model.blocks[0].norm1(h).detach()
    static_indices = None
    traces = []
    for layer, block in enumerate(model.blocks):
        attn = block.attn
        current = block.norm1(h)
        if mode == "original_dynamic" or mode.startswith("uniform_random"):
            scoring = current
        else:
            scoring = base_scoring
        scores = attn.scorer(scoring[:, 1:]).transpose(1, 2)
        if mode == "static_selection" and static_indices is not None:
            indices = static_indices
            effective_scores = scores
        else:
            indices, effective_scores = set_indices(scores, float(attn.budget), mode, random_seed, wsi_index, layer)
            if mode == "static_selection" and static_indices is None:
                static_indices = indices.detach().clone()
        cls = torch.zeros(indices.shape[0], indices.shape[1], 1, dtype=torch.long, device=x.device)
        indices_with_cls = torch.cat([cls, indices + 1], dim=-1)
        q, k, v = attn._split(current)
        expanded = indices_with_cls.unsqueeze(-1).expand(-1, -1, -1, attn.head_dim)
        selected_q = torch.gather(q, 2, expanded)
        selected_k = torch.gather(k, 2, expanded)
        selected_v = torch.gather(v, 2, expanded)
        selected_out = F.scaled_dot_product_attention(selected_q, selected_k, selected_v, dropout_p=0.0)
        full_out = torch.zeros_like(q).scatter_(2, expanded, selected_out)
        attn_out = attn._merge(full_out)
        h = h + attn_out
        h = h + block.mlp(block.norm2(h))
        traces.append(indices.detach().cpu())
    logits = model.classifier(model.norm(h[:, 0]))
    return logits, traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("reports/mechanism_audit"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    prediction_rows, protocol_rows = [], []
    for seed in [42, 123]:
        cfg_path = source_root / "configs/experiments/bracs_conch_v15/bracs_config_resa_v0.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        checkpoint_path = source_root / "outputs/formal/bracs_conch_v15/resa_v0" / f"seed{seed}" / "checkpoint_best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        data = cfg["data"]
        dataset = Uni2HHDF5Bags(source_root / data["manifest"], source_root / data["data_root"], split="val", task=str(data["task"]), expected_feature_dim=int(cfg["model"]["input_dim"]))
        modes = [("original_dynamic", None), ("static_selection", None), ("frozen_input_scoring", None)] + [(f"uniform_random_{value}", value) for value in RANDOM_SEEDS]
        models = {}
        for mode, _ in modes:
            model = model_for(cfg, "resa_v0").to(device)
            model.load_state_dict(checkpoint["model"], strict=True)
            model.eval()
            models[mode] = model
        protocol_rows.append({"model": "resa_v0", "seed": seed, "checkpoint": str(checkpoint_path), "split": "val_only", "budget": cfg["model"]["budget"], "modes": [mode for mode, _ in modes], "random_seeds": RANDOM_SEEDS, "test_features_access": False, "paired_wsi": True, "note": "fixed checkpoint intervention; not a retrained strategy comparison"})
        for index in range(len(dataset)):
            sample = collate_uni2h([dataset[index]])
            x = sample["features"].to(device)
            mask = sample["mask"].to(device)
            y = int(sample["label"][0])
            for mode, random_seed in modes:
                with torch.no_grad():
                    logits, trace_indices = forward_v0(models[mode], x, mask, mode, int(random_seed or 0), index)
                probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
                selected_stats = selection_metrics(trace_indices)
                prediction_rows.append({"model": "resa_v0", "seed": seed, "slide_id": sample["slide_id"][0], "patient_id": sample["patient_id"][0], "wsi_index": index, "label": y, "mode": mode, "random_seed": random_seed, "predicted_label": int(np.argmax(probabilities)), "probability_0": float(probabilities[0]), "probability_1": float(probabilities[1]), "probability_2": float(probabilities[2]), **selected_stats})
        print(json.dumps({"seed": seed, "processed_validation_wsis": len(dataset)}), flush=True)
    frame = pd.DataFrame(prediction_rows)
    frame.to_csv(output_root / "task_b_v0_paired_wsi.csv", index=False)
    summary_rows = []
    for (model, seed, mode, random_seed), group in frame.groupby(["model", "seed", "mode", "random_seed"], dropna=False):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group[["probability_0", "probability_1", "probability_2"]].to_numpy(dtype=float)
        metrics = classification_metrics(labels, probabilities, 3)
        summary_rows.append({"model": model, "seed": seed, "mode": mode, "random_seed": random_seed, **{metric: metrics.get(metric) for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]}, "topk_jaccard_mean": float(group["topk_jaccard_mean"].mean()), "newly_selected_patch_ratio_mean": float(group["newly_selected_patch_ratio_mean"].mean()), "cross_head_diversity_mean": float(group["cross_head_diversity_mean"].mean()), "n_val_wsi": len(group)})
    summary = pd.DataFrame(summary_rows)
    original = summary[summary["mode"] == "original_dynamic"].rename(columns={metric: f"original_{metric}" for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]})
    summary = summary.merge(original[["seed"] + [f"original_{metric}" for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]]], on="seed", how="left")
    for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]:
        summary[f"delta_vs_original_{metric}"] = summary[metric] - summary[f"original_{metric}"]
    summary.to_csv(output_root / "task_b_v0_summary.csv", index=False)
    paired = frame.merge(frame[frame["mode"] == "original_dynamic"][["seed", "slide_id", "probability_0", "probability_1", "probability_2", "predicted_label"]].rename(columns={"probability_0": "original_probability_0", "probability_1": "original_probability_1", "probability_2": "original_probability_2", "predicted_label": "original_predicted_label"}), on=["seed", "slide_id"], how="left")
    for class_id in range(3):
        paired[f"delta_probability_{class_id}"] = paired[f"probability_{class_id}"] - paired[f"original_probability_{class_id}"]
    paired["prediction_changed_vs_original"] = paired["predicted_label"] != paired["original_predicted_label"]
    paired.to_csv(output_root / "task_b_v0_paired_deltas.csv", index=False)
    (output_root / "task_b_v0_protocol.json").write_text(json.dumps(protocol_rows, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(output_root / "task_b_v0_summary.csv"), "paired_wsi": len(frame)}, indent=2))


if __name__ == "__main__":
    main()
