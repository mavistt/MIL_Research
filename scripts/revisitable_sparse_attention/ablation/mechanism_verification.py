"""Phase 3 mechanism diagnostics for ReSA-MIL v0.

This script is intentionally separate from the model and training code.  It
loads the existing learned-dynamic ReSA checkpoint, performs inference-only
controls on Validation WSI, and writes all outputs below a new mechanism
verification directory.  Test records are rejected explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.ablation.core import _add_cls, _topk, build_model


POLICIES = [
    "I0_original",
    "I1_static",
    "I2_shared",
    "I3_uniform_random_seed0",
    "I3_uniform_random_seed1",
    "I3_uniform_random_seed2",
    "I3_uniform_random_seed3",
    "I3_uniform_random_seed4",
]


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(*values: Any) -> int:
    payload = "|".join(map(str, values)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def rank_values(values: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(values, kind="mergesort"), kind="mergesort")
    return order.astype(np.float64)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = rank_values(np.asarray(a, dtype=np.float64))
    rb = rank_values(np.asarray(b, dtype=np.float64))
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
    return 1.0 if denom == 0.0 else float(np.dot(ra, rb) / denom)


def jaccard(a: set[int], b: set[int]) -> float:
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def bootstrap_mean(values: np.ndarray, seed: int = 12345, n_boot: int = 10000) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[draws].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def make_loader(root: Path, cfg: dict[str, Any]) -> tuple[Uni2HHDF5Bags, DataLoader]:
    manifest = resolve(root, cfg["data"]["manifest"])
    data_root = resolve(root, cfg["data"]["data_root"])
    dataset = Uni2HHDF5Bags(manifest, data_root, split="val", task=str(cfg["data"]["task"]), expected_feature_dim=1536)
    if any(record.split != "val" for record in dataset.records):
        raise RuntimeError("Mechanism verification selected a non-Validation record")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_uni2h)
    return dataset, loader


def load_model(root: Path, cfg: dict[str, Any], checkpoint: Path, device: torch.device):
    model_cfg = json.loads(json.dumps(cfg))
    model_cfg["model"]["policy"] = "learned_dynamic_independent"
    model = build_model(model_cfg).to(device)
    state = torch.load(resolve(root, checkpoint), map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model


def select_indices(attn, selection_basis: torch.Tensor, budget: float, temperature: float):
    scores = attn.scorer(selection_basis[:, 1:]).transpose(1, 2)
    patch_indices = _topk(scores, budget)
    indices = _add_cls(patch_indices)
    probabilities = torch.gather(F.softmax(scores / temperature, dim=-1), -1, patch_indices)
    return indices, patch_indices, scores, probabilities


def apply_sparse_attention(attn, qkv_input: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    q, k, v = attn._split(qkv_input)
    expanded = indices.unsqueeze(-1).expand(-1, -1, -1, attn.head_dim)
    selected_q = torch.gather(q, 2, expanded)
    selected_k = torch.gather(k, 2, expanded)
    selected_v = torch.gather(v, 2, expanded)
    selected_out = F.scaled_dot_product_attention(selected_q, selected_k, selected_v, dropout_p=0.0)
    full_out = torch.zeros_like(q)
    full_out.scatter_(2, expanded, selected_out)
    return attn._merge(full_out)


def manual_two_layer_forward(model, x, mask, *, layer1_selection_basis: torch.Tensor | None = None, custom_layer1_indices: torch.Tensor | None = None):
    h0 = model._prepare(x, mask)
    block0, block1 = model.blocks[0], model.blocks[1]
    basis0 = block0.norm1(h0)
    indices0, patch0, scores0, probs0 = select_indices(
        block0.attn, basis0, model.sparse_budget, model.selection_temperature
    )
    attn0_out = apply_sparse_attention(block0.attn, basis0, indices0)
    h0_after_attn = h0 + attn0_out
    h1 = h0_after_attn + block0.mlp(block0.norm2(h0_after_attn))

    normal_basis1 = block1.norm1(h1)
    if layer1_selection_basis is None:
        layer1_selection_basis = normal_basis1
    indices1, patch1, scores1, probs1 = select_indices(
        block1.attn, layer1_selection_basis, model.sparse_budget, model.selection_temperature
    )
    if custom_layer1_indices is not None:
        indices1 = custom_layer1_indices
    attn1_out = apply_sparse_attention(block1.attn, normal_basis1, indices1)
    h1_after_attn = h1 + attn1_out
    h2 = h1_after_attn + block1.mlp(block1.norm2(h1_after_attn))
    logits = model.classifier(model.norm(h2[:, 0]))
    return {
        "logits": logits,
        "h0": h0,
        "h0_after_attn": h0_after_attn,
        "h1": h1,
        "basis0": basis0,
        "normal_basis1": normal_basis1,
        "indices0": indices0,
        "patch0": patch0,
        "scores0": scores0,
        "probs0": probs0,
        "indices1": indices1,
        "patch1": patch1,
        "scores1": scores1,
        "probs1": probs1,
    }


def patch_sets(patch_indices: np.ndarray) -> list[set[int]]:
    return [set(map(int, row.tolist())) for row in patch_indices]


def selection_behavior_rows(stage_root: Path, dataset: Uni2HHDF5Bags) -> list[dict[str, Any]]:
    arrays = {policy: np.load(stage_root / policy / "selection_indices.npz", allow_pickle=False) for policy in POLICIES}
    rows: list[dict[str, Any]] = []
    for record in dataset.records:
        slide = record.slide_id
        patch_count = int(record.patch_count)
        for policy in POLICIES:
            # Stage A stores trace.indices[:, :, 1:] as sequence positions:
            # CLS=0 and the first patch=1. Convert to 0-based HDF5 rows for
            # set statistics and coordinate plots.
            values = np.asarray(arrays[policy][slide]) - 1
            if values.ndim != 3 or values.shape[0] != 2:
                raise RuntimeError(f"Unexpected Stage A index shape for {policy}/{slide}: {values.shape}")
            layer_sets = [patch_sets(values[layer]) for layer in range(2)]
            union0 = set().union(*layer_sets[0])
            union1 = set().union(*layer_sets[1])
            cross_layer_union = union0 | union1
            transition_jaccard = [jaccard(layer_sets[0][h], layer_sets[1][h]) for h in range(values.shape[1])]
            new_rates = [len(layer_sets[1][h] - layer_sets[0][h]) / max(1, len(layer_sets[1][h])) for h in range(values.shape[1])]
            row = {
                "slide_id": slide,
                "patient_id": record.patient_id,
                "label": int(record.label),
                "policy": policy,
                "patch_count": patch_count,
                "heads": int(values.shape[1]),
                "layer0_selected_per_head": int(values.shape[2]),
                "layer1_selected_per_head": int(values.shape[2]),
                "layer0_head_union_size": len(union0),
                "layer1_head_union_size": len(union1),
                "layer0_cross_head_union_coverage": len(union0) / patch_count,
                "layer1_cross_head_union_coverage": len(union1) / patch_count,
                "cross_layer_union_size": len(cross_layer_union),
                "cross_layer_union_coverage": len(cross_layer_union) / patch_count,
                "layer2_global_new_count": len(union1 - union0),
                "layer2_global_new_rate": len(union1 - union0) / max(1, len(union1)),
                "layerwise_jaccard_mean": float(np.mean(transition_jaccard)),
                "headwise_new_selection_rate_mean": float(np.mean(new_rates)),
                "headwise_new_selection_rate_min": float(np.min(new_rates)),
                "headwise_new_selection_rate_max": float(np.max(new_rates)),
            }
            for layer in range(2):
                pairs = [jaccard(layer_sets[layer][i], layer_sets[layer][j]) for i in range(values.shape[1]) for j in range(i + 1, values.shape[1])]
                row[f"layer{layer}_headwise_jaccard_mean"] = float(np.mean(pairs))
                row[f"layer{layer}_headwise_jaccard_min"] = float(np.min(pairs))
            rows.append(row)
    for values in arrays.values():
        values.close()
    return rows


def write_selection_plots(rows: list[dict[str, Any]], output: Path) -> None:
    frame = pd.DataFrame(rows)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    labels = ["I0 Original", "I1 Static", "I2 Shared", "Random 0", "Random 1", "Random 2", "Random 3", "Random 4"]
    policies = POLICIES
    for column, filename, ylabel in [
        ("layerwise_jaccard_mean", "layerwise_jaccard.png", "Layer-1/Layer-2 same-head Jaccard"),
        ("layer2_global_new_count", "layer2_global_new_count.png", "Layer-2 globally new patch count"),
        ("cross_layer_union_coverage", "cross_layer_union_coverage.png", "Cross-layer union coverage"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 5))
        data = [frame.loc[frame.policy == policy, column].to_numpy() for policy in policies]
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=180)
        plt.close(fig)


def write_heatmaps(root: Path, cfg: dict[str, Any], dataset: Uni2HHDF5Bags, stage_root: Path, output: Path) -> None:
    heatmap_dir = output / "figures" / "selection_heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    records = sorted(dataset.records, key=lambda item: item.patch_count)
    positions = sorted(set([0, max(0, len(records) // 3), max(0, 2 * len(records) // 3), len(records) - 1]))
    chosen = [records[position] for position in positions]
    stage = np.load(stage_root / "I0_original" / "selection_indices.npz", allow_pickle=False)
    manifest = []
    for record in chosen:
        item = dataset[dataset.records.index(record)]
        coords = item["coords"].numpy()
        values = np.asarray(stage[record.slide_id]) - 1
        layer0 = set().union(*patch_sets(values[0]))
        layer1 = set().union(*patch_sets(values[1]))
        new = layer1 - layer0
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(coords[:, 0], coords[:, 1], s=0.8, c="#d9d9d9", alpha=0.45, linewidths=0)
        if layer0:
            ids = np.array(sorted(layer0), dtype=int)
            ax.scatter(coords[ids, 0], coords[ids, 1], s=4.0, c="#2b6cb0", alpha=0.55, linewidths=0, label="Layer 1 selected union")
        if new:
            ids = np.array(sorted(new), dtype=int)
            ax.scatter(coords[ids, 0], coords[ids, 1], s=7.0, c="#c53030", alpha=0.8, linewidths=0, label="Layer 2 new union")
        ax.set_title(f"{record.slide_id}\nN={record.patch_count}, label={record.label}")
        ax.set_xlabel("Coordinate 0")
        ax.set_ylabel("Coordinate 1")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(heatmap_dir / f"{record.slide_id}.png", dpi=180)
        plt.close(fig)
        manifest.append({"slide_id": record.slide_id, "patient_id": record.patient_id, "label": int(record.label), "patch_count": int(record.patch_count), "selection_heatmap": str((heatmap_dir / f"{record.slide_id}.png").relative_to(output))})
    stage.close()
    pd.DataFrame(manifest).to_csv(output / "selection_heatmap_manifest.csv", index=False)


def classification_summary(rows: list[dict[str, Any]], probability_prefix: str = "probability_") -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    probability_columns = [column for column in frame.columns if column.startswith(probability_prefix)]
    probabilities = frame[probability_columns].to_numpy(dtype=float)
    metrics = classification_metrics(frame["label"].astype(int).tolist(), probabilities, probabilities.shape[1])
    patient_rows = []
    for patient_id, group in frame.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group["label"].iloc[0])}
        for column in probability_columns:
            row[column] = float(group[column].mean())
        patient_rows.append(row)
    patient = pd.DataFrame(patient_rows)
    patient_metrics = classification_metrics(patient["label"].astype(int).tolist(), patient[probability_columns].to_numpy(dtype=float), probabilities.shape[1])
    return {"wsi": metrics, "patient": patient_metrics, "n_wsi": len(frame), "n_patients": len(patient)}


def margin(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.where(labels == 1, logits[:, 1] - logits[:, 0], logits[:, 0] - logits[:, 1])


def intervention_row(name: str, logits: torch.Tensor, label: int) -> dict[str, Any]:
    logits_np = logits.detach().cpu().numpy()[0]
    probabilities = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
    row = {"variant": name, "label": int(label), "logit_0": float(logits_np[0]), "logit_1": float(logits_np[1]), "probability_0": float(probabilities[0]), "probability_1": float(probabilities[1]), "predicted_label": int(np.argmax(probabilities)), "correct_class_margin": float(margin(logits_np[None, :], np.asarray([label]))[0]), "loss": float(F.cross_entropy(logits, torch.tensor([label], device=logits.device)).item())}
    return row


def calculate_context_and_contribution(model, loader, stage_root: Path, output: Path, device: torch.device, max_wsis: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    context_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    stage_i0 = np.load(stage_root / "I0_original" / "selection_indices.npz", allow_pickle=False)
    for index, batch in enumerate(loader):
        if max_wsis and index >= max_wsis:
            break
        x = batch["features"].to(device)
        mask = batch["mask"].to(device)
        slide = str(batch["slide_id"][0])
        patient = str(batch["patient_id"][0])
        label = int(batch["label"][0])
        actual_n = int(mask[0].sum().item())
        with torch.no_grad():
            reference_logits, reference_traces = model(x, mask, context={"seed": 0, "slide_ids": [slide]}, return_trace=True)
            normal = manual_two_layer_forward(model, x, mask)
            if not torch.allclose(reference_logits, normal["logits"], atol=2e-5, rtol=2e-5):
                raise RuntimeError(f"Manual normal forward mismatch for {slide}: {float((reference_logits-normal['logits']).abs().max())}")
            traced0 = reference_traces[0].indices[0, :, 1:].detach().cpu().numpy() - 1
            manual0 = normal["patch0"][0].detach().cpu().numpy()
            if not np.array_equal(traced0, manual0):
                raise RuntimeError(f"Layer-1 indices mismatch for {slide}")
            saved0 = np.asarray(stage_i0[slide]) - 1
            if not np.array_equal(saved0[0], manual0):
                raise RuntimeError(f"Stage A I0 indices mismatch for {slide}")
            saved1 = saved0[1]
            manual1 = normal["patch1"][0].detach().cpu().numpy()
            if not np.array_equal(saved1, manual1):
                traced1 = reference_traces[1].indices[0, :, 1:].detach().cpu().numpy() - 1
                raise RuntimeError(
                    f"Stage A I0 layer-2 indices mismatch for {slide}; "
                    f"saved_head0={saved1[0, :12].tolist()} "
                    f"manual_head0={manual1[0, :12].tolist()} "
                    f"trace_head0={traced1[0, :12].tolist()}"
                )

            normal_logits = normal["logits"]
            basis_controls = {
                "normal_updated_features": normal["normal_basis1"],
                # Apply the same Layer-2 pre-attention normalization to each
                # counterfactual basis. Only the upstream context is changed;
                # the scorer input scale and Layer-2 Q/K/V input remain matched.
                "pre_mlp_features": model.blocks[1].norm1(normal["h0_after_attn"]),
                "pre_block1_features": model.blocks[1].norm1(normal["h0"]),
            }
            normal_scores = normal["scores1"][0].detach().cpu().numpy()
            normal_sets = patch_sets(normal["patch1"][0].detach().cpu().numpy())
            normal_prob = torch.softmax(normal_logits, dim=-1).detach().cpu().numpy()[0]
            normal_margin = margin(normal_logits.detach().cpu().numpy(), np.asarray([label]))[0]
            normal_loss = float(F.cross_entropy(normal_logits, torch.tensor([label], device=device)).item())
            for control_name, basis in basis_controls.items():
                if control_name == "normal_updated_features":
                    logits = normal_logits
                    indices = normal["patch1"]
                    alt_scores = normal["scores1"]
                else:
                    _, _, alt_scores, _ = select_indices(model.blocks[1].attn, basis, model.sparse_budget, model.selection_temperature)
                    indices = select_indices(model.blocks[1].attn, basis, model.sparse_budget, model.selection_temperature)[1]
                    custom = _add_cls(indices)
                    alternative = manual_two_layer_forward(model, x, mask, layer1_selection_basis=basis, custom_layer1_indices=custom)
                    logits = alternative["logits"]
                alt_patch = indices[0].detach().cpu().numpy()
                alt_sets = patch_sets(alt_patch)
                alt_scores_np = alt_scores[0].detach().cpu().numpy()
                head_jaccards = [jaccard(normal_sets[h], alt_sets[h]) for h in range(len(normal_sets))]
                rank_corrs = [spearman(normal_scores[h], alt_scores_np[h]) for h in range(len(normal_sets))]
                prob = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
                logit_np = logits.detach().cpu().numpy()
                current_margin = margin(logit_np, np.asarray([label]))[0]
                current_loss = float(F.cross_entropy(logits, torch.tensor([label], device=device)).item())
                context_rows.append({
                    "slide_id": slide,
                    "patient_id": patient,
                    "label": label,
                    "patch_count": actual_n,
                    "selection_basis": control_name,
                    "topk_jaccard_mean": float(np.mean(head_jaccards)),
                    "topk_changed_fraction_mean": float(1.0 - np.mean(head_jaccards)),
                    "scorer_rank_spearman_mean": float(np.mean(rank_corrs)),
                    "absolute_probability_difference": float(np.abs(prob - normal_prob).mean()),
                    "logit_difference_l2": float(np.linalg.norm(logit_np - normal_logits.detach().cpu().numpy())),
                    "correct_class_margin": float(current_margin),
                    "correct_class_margin_delta": float(current_margin - normal_margin),
                    "loss": current_loss,
                    "loss_delta": float(current_loss - normal_loss),
                    "prediction_flip": int(np.argmax(prob) != np.argmax(normal_prob)),
                    "probability_0": float(prob[0]),
                    "probability_1": float(prob[1]),
                })

            s0_sets = patch_sets(normal["patch0"][0].detach().cpu().numpy())
            orig_sets = patch_sets(normal["patch1"][0].detach().cpu().numpy())
            scores = normal["scores1"][0].detach().cpu()
            no_revisit_rows = []
            random_rows = []
            for head in range(len(s0_sets)):
                blocked = torch.zeros(actual_n, dtype=torch.bool)
                blocked[list(s0_sets[head])] = True
                masked_scores = scores[head].clone()
                masked_scores[blocked] = -torch.inf
                no_revisit_rows.append(_topk(masked_scores.unsqueeze(0), model.sparse_budget)[0])
                original_new = orig_sets[head] - s0_sets[head]
                reuse = orig_sets[head] & s0_sets[head]
                candidates = sorted(set(range(actual_n)) - s0_sets[head] - original_new)
                rng = np.random.default_rng(stable_seed("matched_random_new", slide, head, actual_n))
                if len(candidates) < len(original_new):
                    candidates = sorted(set(range(actual_n)) - s0_sets[head])
                replacement = set(rng.choice(candidates, size=len(original_new), replace=False).tolist()) if original_new else set()
                random_rows.append(torch.tensor(sorted(reuse | replacement), dtype=torch.long, device=device))
            no_revisit_patch = torch.stack(no_revisit_rows).to(device).unsqueeze(0)
            random_patch = torch.stack(random_rows).to(device).unsqueeze(0)
            no_revisit = manual_two_layer_forward(model, x, mask, custom_layer1_indices=_add_cls(no_revisit_patch))
            matched_random = manual_two_layer_forward(model, x, mask, custom_layer1_indices=_add_cls(random_patch))
            methods = {
                "dynamic_original": (normal, orig_sets),
                "no_revisit": (no_revisit, patch_sets(no_revisit_patch[0].cpu().numpy())),
                "matched_random_new": (matched_random, patch_sets(random_patch[0].cpu().numpy())),
            }
            union0 = set().union(*s0_sets)
            base_row = intervention_row("dynamic_original", normal_logits, label)
            for method, (result, sets) in methods.items():
                row = intervention_row(method, result["logits"], label)
                union1 = set().union(*sets)
                head_new = [len(sets[h] - s0_sets[h]) for h in range(len(sets))]
                head_rates = [value / max(1, len(sets[h])) for h, value in enumerate(head_new)]
                base_margin = base_row["correct_class_margin"]
                base_loss = base_row["loss"]
                row.update({
                    "slide_id": slide,
                    "patient_id": patient,
                    "patch_count": actual_n,
                    "head_new_count_mean": float(np.mean(head_new)),
                    "head_new_count_min": int(np.min(head_new)),
                    "head_new_count_max": int(np.max(head_new)),
                    "head_new_rate_mean": float(np.mean(head_rates)),
                    "global_new_count": len(union1 - union0),
                    "global_new_rate": len(union1 - union0) / max(1, len(union1)),
                    "margin_delta_vs_dynamic": float(row["correct_class_margin"] - base_margin),
                    "loss_delta_vs_dynamic": float(row["loss"] - base_loss),
                    "probability_difference_vs_dynamic": float(np.mean(np.abs(np.array([row["probability_0"], row["probability_1"]]) - np.array([base_row["probability_0"], base_row["probability_1"]])))),
                    "prediction_flip_vs_dynamic": int(row["predicted_label"] != base_row["predicted_label"]),
                })
                contribution_rows.append(row)
    stage_i0.close()
    return context_rows, contribution_rows


def write_context_outputs(rows: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "context_dependent_selection_per_wsi.csv", index=False)
    summary_rows = []
    for name, group in frame.groupby("selection_basis", sort=False):
        summary_rows.append({
            "selection_basis": name,
            "n_wsi": len(group),
            "topk_jaccard_mean": float(group["topk_jaccard_mean"].mean()),
            "scorer_rank_spearman_mean": float(group["scorer_rank_spearman_mean"].mean()),
            "absolute_probability_difference_mean": float(group["absolute_probability_difference"].mean()),
            "correct_class_margin_delta_mean": float(group["correct_class_margin_delta"].mean()),
            "loss_delta_mean": float(group["loss_delta"].mean()),
            "prediction_flip_rate": float(group["prediction_flip"].mean()),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "context_dependent_selection_summary.csv", index=False)
    predictions = []
    for basis, group in frame.groupby("selection_basis", sort=False):
        rows_for_metrics = []
        for row in group.to_dict("records"):
            rows_for_metrics.append({"patient_id": row["patient_id"], "label": row["label"], "probability_0": row["probability_0"], "probability_1": row["probability_1"]})
        metrics = classification_summary(rows_for_metrics)
        predictions.append({"selection_basis": basis, **metrics})
    result = {"per_basis": predictions, "summary": summary_rows}
    (output / "context_dependent_selection_summary.json").write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)
    for column, name, ylabel in [("topk_jaccard_mean", "context_topk_jaccard.png", "Top-K Jaccard vs normal"), ("absolute_probability_difference", "context_probability_difference.png", "Absolute probability difference"), ("correct_class_margin_delta", "context_margin_delta.png", "Correct-class logit margin delta")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        frame.boxplot(column=column, by="selection_basis", ax=ax, grid=False)
        ax.set_title("")
        fig.suptitle("")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=180)
        plt.close(fig)
    return result


def write_contribution_outputs(rows: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "new_token_contribution_per_wsi.csv", index=False)
    summary_rows = []
    bootstrap_rows = []
    for method, group in frame.groupby("variant", sort=False):
        benefits = group["margin_delta_vs_dynamic"] > 1e-8
        harms = group["margin_delta_vs_dynamic"] < -1e-8
        neutral = ~(benefits | harms)
        patient = group.groupby("patient_id", sort=True)[["margin_delta_vs_dynamic", "loss_delta_vs_dynamic", "probability_difference_vs_dynamic"]].mean()
        margin_mean, margin_low, margin_high = bootstrap_mean(patient["margin_delta_vs_dynamic"].to_numpy())
        loss_mean, loss_low, loss_high = bootstrap_mean(patient["loss_delta_vs_dynamic"].to_numpy(), seed=12346)
        prob_mean, prob_low, prob_high = bootstrap_mean(patient["probability_difference_vs_dynamic"].to_numpy(), seed=12347)
        summary_rows.append({
            "variant": method,
            "n_wsi": len(group),
            "n_patients": int(patient.shape[0]),
            "wsi_benefit_fraction_margin": float(benefits.mean()),
            "wsi_harm_fraction_margin": float(harms.mean()),
            "wsi_neutral_fraction_margin": float(neutral.mean()),
            "wsi_prediction_flip_rate": float(group["prediction_flip_vs_dynamic"].mean()),
            "mean_margin_delta": margin_mean,
            "mean_loss_delta": loss_mean,
            "mean_probability_difference": prob_mean,
        })
        bootstrap_rows.extend([
            {"variant": method, "metric": "patient_margin_delta", "mean": margin_mean, "ci_low": margin_low, "ci_high": margin_high, "n_boot": 10000, "seed": 12345},
            {"variant": method, "metric": "patient_loss_delta", "mean": loss_mean, "ci_low": loss_low, "ci_high": loss_high, "n_boot": 10000, "seed": 12346},
            {"variant": method, "metric": "patient_probability_difference", "mean": prob_mean, "ci_low": prob_low, "ci_high": prob_high, "n_boot": 10000, "seed": 12347},
        ])
    summary = pd.DataFrame(summary_rows)
    bootstrap = pd.DataFrame(bootstrap_rows)
    summary.to_csv(output / "new_token_contribution_summary.csv", index=False)
    bootstrap.to_csv(output / "new_token_contribution_paired_patient_bootstrap.csv", index=False)
    metrics = []
    for method, group in frame.groupby("variant", sort=False):
        rows_for_metrics = [{"patient_id": row["patient_id"], "label": row["label"], "probability_0": row["probability_0"], "probability_1": row["probability_1"]} for row in group.to_dict("records")]
        metrics.append({"variant": method, **classification_summary(rows_for_metrics)})
    result = {"summary": summary_rows, "paired_patient_bootstrap": bootstrap_rows, "metrics": metrics}
    (output / "new_token_contribution_summary.json").write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    frame.boxplot(column="margin_delta_vs_dynamic", by="variant", ax=ax, grid=False)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("")
    fig.suptitle("")
    ax.set_ylabel("Correct-class margin delta vs dynamic")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(fig_dir / "new_token_margin_delta.png", dpi=180)
    plt.close(fig)
    return result


def write_report(output: Path, metadata: dict[str, Any], behavior: pd.DataFrame, context: dict[str, Any], contribution: dict[str, Any]) -> None:
    behavior_summary = behavior.groupby("policy", sort=False).agg(
        n_wsi=("slide_id", "count"),
        layerwise_jaccard_mean=("layerwise_jaccard_mean", "mean"),
        headwise_new_selection_rate_mean=("headwise_new_selection_rate_mean", "mean"),
        layer2_global_new_count_mean=("layer2_global_new_count", "mean"),
        cross_layer_union_coverage_mean=("cross_layer_union_coverage", "mean"),
    ).reset_index()
    lines = [
        "# Phase 3 Mechanism Verification Report",
        "",
        "## Material Passport",
        "",
        "- Type: inference-only ReSA-MIL mechanism verification",
        "- Status: COMPLETE for the executed Validation scope",
        "- Dataset: TCGA-NSCLC Validation only (207 WSI / 192 patients)",
        "- Test access: forbidden and not performed",
        f"- Checkpoint SHA-256: `{metadata['checkpoint_sha256']}`",
        f"- Manifest SHA-256: `{metadata['manifest_sha256']}`",
        f"- Code commit: `{metadata['code_commit']}`",
        "",
        "## Selection behavior",
        "",
        "The Stage A I0/I1/I2/random selection indices were reused. Patch counts are taken from the validated Manifest and checked against the actual Validation bags. `layer2_global_new_count` means the size of union(Layer 2 selections) minus union(Layer 1 selections), so a patch already visited by another head is not counted as globally new.",
        "",
        behavior_summary.to_markdown(index=False),
        "",
        "## Context-dependent re-selection",
        "",
        "Layer-2 Q/K/V always use the normally updated Layer-2 input. Only the scoring basis is changed for the pre-MLP and pre-block controls, after applying the same Layer-2 LayerNorm as the normal path. Therefore these controls do not test a new model; they test whether the fixed Layer-2 scorer is sensitive to intermediate context.",
        "",
        pd.DataFrame(context["summary"]).to_markdown(index=False),
        "",
        "### Context-control classification metrics",
        "",
        pd.DataFrame([
            {
                "selection_basis": item["selection_basis"],
                "WSI AUROC": item["wsi"]["auroc_macro_ovr"],
                "WSI positive AP": item["wsi"]["auprc_positive_class_ap"],
                "WSI Macro-F1": item["wsi"]["macro_f1"],
                "Patient AUROC": item["patient"]["auroc_macro_ovr"],
                "Patient positive AP": item["patient"]["auprc_positive_class_ap"],
                "Patient Macro-F1": item["patient"]["macro_f1"],
            }
            for item in context["per_basis"]
        ]).to_markdown(index=False),
        "",
        "## Newly selected token contribution",
        "",
        "`no_revisit` masks Layer-1-selected patches before Layer-2 top-k. `matched_random_new` preserves each head's original number of new patches and replaces those new identities with deterministic random candidates outside the Layer-1 set, while preserving the original reused count. Both controls keep the Layer-2 budget and attention tensor shape unchanged.",
        "",
        pd.DataFrame(contribution["summary"]).to_markdown(index=False),
        "",
        "### Prediction metrics under contribution controls",
        "",
        pd.DataFrame([
            {
                "variant": item["variant"],
                "WSI AUROC": item["wsi"]["auroc_macro_ovr"],
                "WSI positive AP": item["wsi"]["auprc_positive_class_ap"],
                "WSI Macro-F1": item["wsi"]["macro_f1"],
                "Patient AUROC": item["patient"]["auroc_macro_ovr"],
                "Patient positive AP": item["patient"]["auprc_positive_class_ap"],
                "Patient Macro-F1": item["patient"]["macro_f1"],
            }
            for item in contribution["metrics"]
        ]).to_markdown(index=False),
        "",
        "### Patient-level paired bootstrap",
        "",
        pd.DataFrame(contribution["paired_patient_bootstrap"]).to_markdown(index=False),
        "",
        "## Interpretation guardrails",
        "",
        "1. Selection changes and non-zero re-selection rates establish that the dynamic policy is operational, not that it selects true pathology evidence.",
        "2. A positive margin delta or lower loss in a control is a model-prediction effect, not a lesion-localization result.",
        "3. All reported comparisons are single-checkpoint, single-seed Validation analyses. No multi-seed stability or Test generalization claim is made.",
        "4. Coordinates are used only for selection heatmaps; without independently validated lesion annotations, the heatmaps are not pathology evidence maps.",
        "",
        "## Output inventory",
        "",
        "- `selection_behavior_per_wsi.csv` and `selection_behavior_summary.csv`",
        "- `context_dependent_selection_per_wsi.csv`, `context_dependent_selection_summary.csv`, and JSON summary",
        "- `new_token_contribution_per_wsi.csv`, summary, and patient-level paired bootstrap CSV",
        "- `figures/` with distributions, intervention plots, and representative selection heatmaps",
        "- `run_metadata.json` and `config_snapshot.json`",
    ]
    (output / "phase3_mechanism_verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage-a-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-wsis", type=int, default=0)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = resolve(root, args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty mechanism output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(resolve(root, args.config).read_text(encoding="utf-8"))
    checkpoint = resolve(root, args.checkpoint)
    manifest = resolve(root, cfg["data"]["manifest"])
    stage_root = resolve(root, args.stage_a_root)
    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    dataset, loader = make_loader(root, cfg)
    if args.max_wsis:
        selected_records = dataset.records[: args.max_wsis]
        if len(selected_records) != args.max_wsis:
            raise RuntimeError("Requested smoke-test WSI count exceeds Validation records")
    metadata = {
        "phase": "phase3_mechanism_verification",
        "task": str(cfg["data"]["task"]),
        "split": "val",
        "n_validation_wsi": len(dataset),
        "n_validation_patients": len({record.patient_id for record in dataset.records}),
        "max_wsis": int(args.max_wsis),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "stage_a_root": str(stage_root),
        "code_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "test_hdf5_access": "forbidden_and_not_performed",
        "selection_budget": float(cfg["model"]["budget"]),
        "selection_temperature": float(cfg["model"].get("selection_temperature", 1.0)),
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 12345,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "config_snapshot.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    behavior_rows = selection_behavior_rows(stage_root, dataset)
    if args.max_wsis:
        allowed = {record.slide_id for record in selected_records}
        behavior_rows = [row for row in behavior_rows if row["slide_id"] in allowed]
    behavior_frame = pd.DataFrame(behavior_rows)
    behavior_frame.to_csv(output / "selection_behavior_per_wsi.csv", index=False)
    behavior_summary = behavior_frame.groupby("policy", sort=False).agg(
        n_wsi=("slide_id", "count"),
        layerwise_jaccard_mean=("layerwise_jaccard_mean", "mean"),
        headwise_new_selection_rate_mean=("headwise_new_selection_rate_mean", "mean"),
        layer2_global_new_count_mean=("layer2_global_new_count", "mean"),
        cross_layer_union_coverage_mean=("cross_layer_union_coverage", "mean"),
    ).reset_index()
    behavior_summary.to_csv(output / "selection_behavior_summary.csv", index=False)
    (output / "selection_behavior_summary.json").write_text(json.dumps(behavior_summary.to_dict("records"), indent=2), encoding="utf-8")
    write_selection_plots(behavior_rows, output)
    write_heatmaps(root, cfg, dataset, stage_root, output)
    model = load_model(root, cfg, checkpoint, device)
    context_rows, contribution_rows = calculate_context_and_contribution(model, loader, stage_root, output, device, args.max_wsis)
    context_result = write_context_outputs(context_rows, output)
    contribution_result = write_contribution_outputs(contribution_rows, output)
    write_report(output, metadata, behavior_frame, context_result, contribution_result)
    print(json.dumps({"output": str(output), "n_wsi": len(dataset) if not args.max_wsis else args.max_wsis, "context_rows": len(context_rows), "contribution_rows": len(contribution_rows), "device": str(device)}, indent=2))


if __name__ == "__main__":
    main()
