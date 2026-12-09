#!/usr/bin/env python3
"""Validation-only minimal V1/V2 mechanism interventions on fixed checkpoints."""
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
from src.models.revisitable_sparse_attention.v2.attention import SelectionHistory


def topk(scores: torch.Tensor, budget: float) -> torch.Tensor:
    selected = min(scores.shape[-1], max(1, math.ceil(scores.shape[-1] * budget)))
    return scores.topk(selected, dim=-1, largest=True, sorted=False).indices.sort(dim=-1).values


def attention_step(attn, current: torch.Tensor, patch_indices: torch.Tensor):
    cls_indices = torch.zeros(patch_indices.shape[0], patch_indices.shape[1], 1, dtype=torch.long, device=current.device)
    indices = torch.cat([cls_indices, patch_indices + 1], dim=-1)
    q, k, v = attn._split(current)
    expanded = indices.unsqueeze(-1).expand(-1, -1, -1, attn.head_dim)
    out = F.scaled_dot_product_attention(torch.gather(q, 2, expanded), torch.gather(k, 2, expanded), torch.gather(v, 2, expanded), dropout_p=0.0)
    return attn._merge(torch.zeros_like(q).scatter_(2, expanded, out)), indices


def v1_scores(attn, state: torch.Tensor, swapped_cls: torch.Tensor | None = None, disable: bool = False):
    patch_state = state[:, 1:]
    local = attn.scorer(patch_state).transpose(1, 2)
    if disable:
        return local, torch.zeros_like(local)
    cls_state = state[:, 0] if swapped_cls is None else swapped_cls
    patch_factor = attn.patch_interaction(patch_state).transpose(1, 2)
    global_factor = attn.global_interaction(cls_state).unsqueeze(-1)
    condition = attn.interaction_scale.view(1, -1, 1) * patch_factor * global_factor
    return local + condition, condition


def forward_v1(model, x, mask, mode: str, swapped_cls: torch.Tensor | None = None):
    h = model._prepare(x, mask)
    condition_abs = []
    selections = []
    for layer, block in enumerate(model.blocks):
        current = block.norm1(h)
        attn = block.attn
        disable = mode == "disable_layer2_cls" and layer == 1
        swap = swapped_cls if mode == "cross_wsi_cls_swap" and layer == 1 else None
        scores, condition = v1_scores(attn, current, swapped_cls=swap, disable=disable)
        indices = topk(scores, float(attn.budget))
        attn_out, full_indices = attention_step(attn, current, indices)
        h = h + attn_out
        h = h + block.mlp(block.norm2(h))
        condition_abs.append(float(condition.abs().mean()))
        selections.append(full_indices[:, :, 1:].detach().cpu())
    logits = model.classifier(model.norm(h[:, 0]))
    return logits, selections, float(np.mean(condition_abs))


def forward_v2(model, x, mask, mode: str):
    h = model._prepare(x, mask)
    history = None
    condition_abs = []
    selections = []
    for layer, block in enumerate(model.blocks):
        current = block.norm1(h)
        attn = block.attn
        if history is None:
            scores = attn.scorer(current[:, 1:]).transpose(1, 2)
            history_term = torch.zeros_like(scores)
        elif mode == "disable_alpha_beta":
            scores = attn.scorer(current[:, 1:]).transpose(1, 2)
            history_term = torch.zeros_like(scores)
        else:
            scores = attn.scorer(current[:, 1:]).transpose(1, 2)
            normalized = model.blocks[layer].attn._effective_scores(current, history, None)[0] - scores
            scores = scores + normalized
            history_term = normalized
        indices = topk(scores, float(attn.budget))
        attn_out, full_indices = attention_step(attn, current, indices)
        h = h + attn_out
        h = h + block.mlp(block.norm2(h))
        selection_mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(2, indices, True)
        history = SelectionHistory(scores=scores.detach(), selection_mask=selection_mask.detach(), layer_index=layer)
        condition_abs.append(float(history_term.abs().mean()))
        selections.append(full_indices[:, :, 1:].detach().cpu())
    logits = model.classifier(model.norm(h[:, 0]))
    return logits, selections, float(np.mean(condition_abs))


def selection_summary(selections):
    jaccards, diversity, new_ratio = [], [], []
    for layer, current in enumerate(selections):
        pair = []
        for left in range(current.shape[1]):
            for right in range(left + 1, current.shape[1]):
                a, b = set(current[0, left].tolist()), set(current[0, right].tolist())
                pair.append(len(a & b) / max(1, len(a | b)))
        j = float(np.mean(pair)) if pair else 1.0
        jaccards.append(j)
        diversity.append(1.0 - j)
        if layer > 0:
            previous = selections[layer - 1]
            new_ratio.append(float(np.mean([1.0 - len(set(previous[0, head].tolist()) & set(current[0, head].tolist())) / max(1, current.shape[-1]) for head in range(current.shape[1])])) )
    return float(np.mean(jaccards)), float(np.mean(diversity)), float(np.mean(new_ratio)) if new_ratio else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("reports/mechanism_audit"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    all_rows, protocols = [], []
    for model_name, modes in [("resa_v1", ["original_cls", "disable_layer2_cls", "cross_wsi_cls_swap"]), ("resa_v2", ["original_history", "disable_alpha_beta"])]:
        cfg = yaml.safe_load((source_root / "configs/experiments/bracs_conch_v15" / f"bracs_config_{model_name}.yaml").read_text(encoding="utf-8"))
        data = cfg["data"]
        for seed in [42, 123]:
            checkpoint_path = source_root / "outputs/formal/bracs_conch_v15" / model_name / f"seed{seed}" / "checkpoint_best.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model = model_for(cfg, model_name).to(device)
            model.load_state_dict(checkpoint["model"], strict=True)
            model.eval()
            dataset = Uni2HHDF5Bags(source_root / data["manifest"], source_root / data.get("data_root", data.get("feature_root")), split="val", task=str(data["task"]), expected_feature_dim=int(cfg["model"]["input_dim"]))
            swap_cls = {}
            if model_name == "resa_v1":
                with torch.no_grad():
                    for index in range(len(dataset)):
                        sample = collate_uni2h([dataset[index]])
                        x, mask = sample["features"].to(device), sample["mask"].to(device)
                        h = model._prepare(x, mask)
                        block = model.blocks[0]
                        current = block.norm1(h)
                        scores, _ = v1_scores(block.attn, current)
                        indices = topk(scores, float(block.attn.budget))
                        attn_out, _ = attention_step(block.attn, current, indices)
                        h = h + attn_out
                        h = h + block.mlp(block.norm2(h))
                        swap_cls[index] = model.blocks[1].norm1(h)[:, 0].detach()
            for index in range(len(dataset)):
                sample = collate_uni2h([dataset[index]])
                x, mask = sample["features"].to(device), sample["mask"].to(device)
                y = int(sample["label"][0])
                for mode in modes:
                    with torch.no_grad():
                        if model_name == "resa_v1":
                            swapped = swap_cls[(index + 1) % len(dataset)] if mode == "cross_wsi_cls_swap" else None
                            logits, selections, condition_abs = forward_v1(model, x, mask, mode, swapped_cls=swapped)
                        else:
                            logits, selections, condition_abs = forward_v2(model, x, mask, mode)
                    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    j, d, n = selection_summary(selections)
                    all_rows.append({"model": model_name, "seed": seed, "slide_id": sample["slide_id"][0], "patient_id": sample["patient_id"][0], "wsi_index": index, "label": y, "mode": mode, "predicted_label": int(np.argmax(probabilities)), "probability_0": float(probabilities[0]), "probability_1": float(probabilities[1]), "probability_2": float(probabilities[2]), "condition_term_abs_mean": condition_abs, "topk_jaccard_mean": j, "cross_head_diversity_mean": d, "newly_selected_patch_ratio_mean": n})
            protocols.append({"model": model_name, "seed": seed, "split": "val_only", "checkpoint": str(checkpoint_path), "modes": modes, "test_features_access": False, "paired_wsi": True, "note": "fixed checkpoint intervention; not a retrained strategy comparison"})
    frame = pd.DataFrame(all_rows)
    frame.to_csv(output_root / "task_c_paired_wsi.csv", index=False)
    summary_rows = []
    for (model, seed, mode), group in frame.groupby(["model", "seed", "mode"]):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group[["probability_0", "probability_1", "probability_2"]].to_numpy(dtype=float)
        metrics = classification_metrics(labels, probabilities, 3)
        summary_rows.append({"model": model, "seed": seed, "mode": mode, **{metric: metrics.get(metric) for metric in ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]}, "condition_term_abs_mean": float(group["condition_term_abs_mean"].mean()), "topk_jaccard_mean": float(group["topk_jaccard_mean"].mean()), "cross_head_diversity_mean": float(group["cross_head_diversity_mean"].mean()), "newly_selected_patch_ratio_mean": float(group["newly_selected_patch_ratio_mean"].mean()), "n_val_wsi": len(group)})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_root / "task_c_summary.csv", index=False)
    (output_root / "task_c_protocol.json").write_text(json.dumps(protocols, indent=2), encoding="utf-8")
    print({"summary": str(output_root / "task_c_summary.csv"), "paired_wsi": len(frame)})


if __name__ == "__main__":
    main()
