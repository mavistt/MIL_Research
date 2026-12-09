#!/usr/bin/env python3
"""BRACS ReSA V0 low-budget fixed-checkpoint inference audit.

This is an independent inference-only extension of the historical V0 audit.
It changes only the inference budget and writes all results under the low-budget
report directory. No training or Test-feature access is performed.
"""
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


def selection_metrics(indices: list[torch.Tensor], patches: int) -> dict:
    per_layer_cross_head_jaccard, per_layer_diversity, per_layer_new = [], [], []
    for layer, current in enumerate(indices):
        current = current[0]
        pair = []
        for left in range(current.shape[0]):
            for right in range(left + 1, current.shape[0]):
                a, b = set(current[left].tolist()), set(current[right].tolist())
                pair.append(len(a & b) / max(1, len(a | b)))
        per_layer_cross_head_jaccard.append(float(np.mean(pair)) if pair else 1.0)
        per_layer_diversity.append(float(1.0 - per_layer_cross_head_jaccard[-1]))
        if layer > 0:
            previous = indices[layer - 1][0]
            per_head = []
            for head in range(current.shape[0]):
                per_head.append(1.0 - len(set(previous[head].tolist()) & set(current[head].tolist())) / max(1, current.shape[1]))
            per_layer_new.append(float(np.mean(per_head)))
    cross_layer = []
    if len(indices) > 1:
        left, right = indices[0][0], indices[1][0]
        for head in range(min(left.shape[0], right.shape[0])):
            a, b = set(left[head].tolist()), set(right[head].tolist())
            cross_layer.append(len(a & b) / max(1, len(a | b)))
    union = set()
    for layer_indices in indices:
        for head_indices in layer_indices[0]:
            union.update(head_indices.tolist())
    return {
        "cross_layer_jaccard_mean": float(np.mean(cross_layer)) if cross_layer else 1.0,
        "cross_head_jaccard_mean": float(np.mean(per_layer_cross_head_jaccard)),
        "cross_head_diversity_mean": float(np.mean(per_layer_diversity)),
        "newly_selected_patch_ratio_mean": float(np.mean(per_layer_new)) if per_layer_new else 0.0,
        "global_cumulative_patch_coverage": float(len(union) / max(1, patches)),
        "layer_cross_head_jaccard": per_layer_cross_head_jaccard,
        "layer_topk_jaccard": per_layer_cross_head_jaccard,
        "layer_cross_head_diversity": per_layer_diversity,
        "layer_newly_selected_patch_ratio": per_layer_new,
    }


def forward_v0(model, x: torch.Tensor, mask: torch.Tensor, mode: str, random_seed: int, wsi_index: int):
    h = model._prepare(x, mask)
    initial_h = h.detach()
    frozen_scoring = [block.norm1(initial_h).detach() for block in model.blocks]
    static_indices = None
    traces = []
    for layer, block in enumerate(model.blocks):
        attn = block.attn
        current = block.norm1(h)
        if mode == "original_dynamic" or mode.startswith("uniform_random"):
            scoring = current
        else:
            scoring = frozen_scoring[layer]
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


def metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    metrics = classification_metrics(labels, probabilities, 3)
    return {metric: metrics.get(metric) for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]}


def patient_cluster_bootstrap(frame: pd.DataFrame, repetitions: int = 2000, seed: int = 20261209) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    metric_names = ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]
    for (model_seed, mode, random_seed), group in frame.groupby(["seed", "mode", "random_seed"], dropna=False):
        if mode == "original_dynamic":
            continue
        original = frame[(frame["seed"] == model_seed) & (frame["mode"] == "original_dynamic")].set_index("slide_id")
        candidate = group.set_index("slide_id")
        common = candidate.index.intersection(original.index)
        candidate, original = candidate.loc[common], original.loc[common]
        patients = candidate["patient_id"].astype(str).unique()
        deltas = {metric: [] for metric in metric_names}
        for _ in range(repetitions):
            sampled_patients = rng.choice(patients, size=len(patients), replace=True)
            selected = np.concatenate([np.flatnonzero(candidate["patient_id"].astype(str).to_numpy() == patient) for patient in sampled_patients])
            labels = candidate.iloc[selected]["label"].to_numpy(dtype=int)
            cand_prob = candidate.iloc[selected][["probability_0", "probability_1", "probability_2"]].to_numpy(dtype=float)
            orig_prob = original.iloc[selected][["probability_0", "probability_1", "probability_2"]].to_numpy(dtype=float)
            cand_metrics = metric_values(labels, cand_prob)
            orig_metrics = metric_values(labels, orig_prob)
            for metric in metric_names:
                cand_value, orig_value = cand_metrics.get(metric), orig_metrics.get(metric)
                if cand_value is None or orig_value is None or pd.isna(cand_value) or pd.isna(orig_value):
                    continue
                delta = cand_value - orig_value
                if math.isfinite(float(delta)):
                    deltas[metric].append(float(delta))
        for metric, values in deltas.items():
            array = np.asarray(values, dtype=float)
            rows.append({"seed": int(model_seed), "mode": mode, "random_seed": None if pd.isna(random_seed) else int(random_seed), "metric": metric, "estimate_delta": float(np.nanmean(array)) if len(array) else None, "ci_low": float(np.nanquantile(array, 0.025)) if len(array) else None, "ci_high": float(np.nanquantile(array, 0.975)) if len(array) else None, "n_bootstrap_valid": int(len(array)), "n_patient_clusters": int(len(patients)), "bootstrap_unit": "patient_id"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("reports/revisitable_sparse_attention/low_budget_inference"))
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if not (0.0 < args.budget <= 1.0):
        raise ValueError("--budget must be in (0, 1]")
    prediction_rows, selection_rows, protocol_rows, parity_rows = [], [], [], []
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
            for block in model.blocks:
                block.attn.budget = args.budget
            models[mode] = model
        protocol_rows.append({"model": "resa_v0", "seed": seed, "checkpoint": str(checkpoint_path), "split": "val_only", "training_budget": cfg["model"]["budget"], "inference_budget": args.budget, "modes": [mode for mode, _ in modes], "random_seeds": RANDOM_SEEDS, "test_features_access": False, "paired_wsi": True, "cls_always_retained": True, "full_bag_no_truncation": True, "frozen_input_layernorm": "each_layer_norm1_on_initial_representation", "note": "25% trained checkpoint under 5% fixed-checkpoint inference; not a retrained strategy comparison"})
        for index in range(len(dataset)):
            sample = collate_uni2h([dataset[index]])
            x = sample["features"].to(device)
            mask = sample["mask"].to(device)
            y = int(sample["label"][0])
            for mode, random_seed in modes:
                with torch.no_grad():
                    logits, trace_indices = forward_v0(models[mode], x, mask, mode, int(random_seed or 0), index)
                probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
                patches = int(x.shape[1] - 1)
                selected_stats = selection_metrics(trace_indices, patches)
                prediction_rows.append({"model": "resa_v0", "seed": seed, "slide_id": sample["slide_id"][0], "patient_id": sample["patient_id"][0], "wsi_index": index, "label": y, "mode": mode, "random_seed": random_seed, "predicted_label": int(np.argmax(probabilities)), "probability_0": float(probabilities[0]), "probability_1": float(probabilities[1]), "probability_2": float(probabilities[2]), **selected_stats})
                selection_rows.append({"model": "resa_v0", "seed": seed, "slide_id": sample["slide_id"][0], "patient_id": sample["patient_id"][0], "wsi_index": index, "mode": mode, "random_seed": random_seed, "patch_count": patches, "selected_per_head": int(trace_indices[0].shape[-1]), **selected_stats})
                if mode == "original_dynamic":
                    with torch.no_grad():
                        reference_logits, reference_trace = models[mode](x, mask, return_trace=True)
                    max_logit_diff = float(torch.max(torch.abs(reference_logits - logits)).item())
                    set_mismatch = 0
                    order_mismatch = 0
                    for ours, reference in zip(trace_indices, reference_trace):
                        ref_indices = reference.indices[:, :, 1:].detach().cpu() - 1
                        set_mismatch += int(not torch.equal(torch.sort(ours, dim=-1).values, torch.sort(ref_indices, dim=-1).values))
                        order_mismatch += int(not torch.equal(ours, ref_indices))
                    parity_rows.append({"seed": seed, "slide_id": sample["slide_id"][0], "wsi_index": index, "max_abs_logit_diff": max_logit_diff, "layers_with_topk_set_mismatch": set_mismatch, "layers_with_topk_order_mismatch": order_mismatch, "n_layers": len(trace_indices), "budget": args.budget})
        print(json.dumps({"seed": seed, "processed_validation_wsis": len(dataset)}), flush=True)
    frame = pd.DataFrame(prediction_rows)
    frame.to_csv(output_root / "paired_wsi_predictions.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(output_root / "selection_statistics.csv", index=False)
    summary_rows = []
    for (model, seed, mode, random_seed), group in frame.groupby(["model", "seed", "mode", "random_seed"], dropna=False):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group[["probability_0", "probability_1", "probability_2"]].to_numpy(dtype=float)
        metrics = classification_metrics(labels, probabilities, 3)
        summary_rows.append({"model": model, "seed": seed, "mode": mode, "random_seed": random_seed, **metric_values(labels, probabilities), "atypical_recall": float(((labels == 1) & (group["predicted_label"].to_numpy(dtype=int) == 1)).sum() / max(1, (labels == 1).sum())), "cross_layer_jaccard_mean": float(group["cross_layer_jaccard_mean"].mean()), "cross_head_jaccard_mean": float(group["cross_head_jaccard_mean"].mean()), "newly_selected_patch_ratio_mean": float(group["newly_selected_patch_ratio_mean"].mean()), "global_cumulative_patch_coverage_mean": float(group["global_cumulative_patch_coverage"].mean()), "cross_head_diversity_mean": float(group["cross_head_diversity_mean"].mean()), "n_val_wsi": len(group)})
    summary = pd.DataFrame(summary_rows)
    original = summary[summary["mode"] == "original_dynamic"].rename(columns={metric: f"original_{metric}" for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]})
    summary = summary.merge(original[["seed"] + [f"original_{metric}" for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]]], on="seed", how="left")
    for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]:
        summary[f"delta_vs_original_{metric}"] = summary[metric] - summary[f"original_{metric}"]
    summary.to_csv(output_root / "per_seed_metrics.csv", index=False)
    paired = frame.merge(frame[frame["mode"] == "original_dynamic"][["seed", "slide_id", "probability_0", "probability_1", "probability_2", "predicted_label"]].rename(columns={"probability_0": "original_probability_0", "probability_1": "original_probability_1", "probability_2": "original_probability_2", "predicted_label": "original_predicted_label"}), on=["seed", "slide_id"], how="left")
    for class_id in range(3):
        paired[f"delta_probability_{class_id}"] = paired[f"probability_{class_id}"] - paired[f"original_probability_{class_id}"]
    paired["prediction_changed_vs_original"] = paired["predicted_label"] != paired["original_predicted_label"]
    paired.to_csv(output_root / "paired_wsi_predictions.csv", index=False)
    bootstrap = patient_cluster_bootstrap(frame, repetitions=args.bootstrap_reps)
    bootstrap.to_csv(output_root / "bootstrap_results.csv", index=False)
    pd.DataFrame(parity_rows).to_csv(output_root / "dynamic_forward_parity.csv", index=False)
    (output_root / "protocol.json").write_text(json.dumps(protocol_rows, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(output_root / "per_seed_metrics.csv"), "paired_wsi": len(frame), "bootstrap_rows": len(bootstrap), "parity_rows": len(parity_rows)}, indent=2))


if __name__ == "__main__":
    main()
