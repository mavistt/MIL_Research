"""Phase 3B inference-only benefit verification.

This module is deliberately separate from the Phase 3 v2 script.  It keeps
the existing ReSA checkpoint frozen and evaluates corrected contribution
controls plus a fixed Budget stress test on Validation WSI only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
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

from scripts.revisitable_sparse_attention.ablation import mechanism_verification as mv
from src.models.revisitable_sparse_attention.ablation.core import _add_cls, _topk


BUDGETS = (0.01, 0.05, 0.10, 0.25)
RANDOM_SEEDS = (0, 1, 2, 3, 4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def policy_seed(*values: Any) -> int:
    payload = "|".join(map(str, values)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def select_topk(scores: torch.Tensor, budget: float) -> torch.Tensor:
    return _topk(scores, budget)


def random_indices(batch_size: int, heads: int, patch_count: int, budget: float, seed: int, device: torch.device) -> torch.Tensor:
    k = max(1, math.ceil(patch_count * budget))
    rows = []
    for head in range(heads):
        rng = np.random.default_rng(seed + head)
        rows.append(np.sort(rng.choice(patch_count, size=min(k, patch_count), replace=False)))
    values = torch.as_tensor(np.stack(rows), dtype=torch.long, device=device).unsqueeze(0)
    return values.expand(batch_size, -1, -1).clone()


def restricted_topk(scores: torch.Tensor, budget: float, allowed: list[set[int]]) -> torch.Tensor:
    masked = scores.clone()
    for head, allowed_head in enumerate(allowed):
        forbidden = sorted(set(range(scores.shape[-1])) - allowed_head)
        if forbidden:
            masked[:, head, forbidden] = -torch.inf
    result = select_topk(masked, budget)
    for head, allowed_head in enumerate(allowed):
        if not set(result[0, head].detach().cpu().tolist()).issubset(allowed_head):
            raise AssertionError("Restricted selection escaped its allowed set")
    return result


def patch_sets(indices: torch.Tensor) -> list[set[int]]:
    return [set(map(int, row.tolist())) for row in indices[0].detach().cpu()]


def shared_topk(scores: torch.Tensor, budget: float) -> torch.Tensor:
    shared = select_topk(scores.mean(dim=1, keepdim=True), budget)
    return shared.expand(-1, scores.shape[1], -1).clone()


def matched_random_new(
    original: list[set[int]],
    layer0: list[set[int]],
    patch_count: int,
    slide: str,
    budget: float,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    rows = []
    for head, (orig, first) in enumerate(zip(original, layer0)):
        reuse = orig & first
        new = orig - first
        candidate_pool = sorted(set(range(patch_count)) - first - new)
        if len(candidate_pool) < len(new):
            raise AssertionError("Insufficient candidates for matched random replacement")
        rng = np.random.default_rng(policy_seed("matched_random_new", seed, slide, budget, head, patch_count))
        replacement = set(rng.choice(candidate_pool, size=len(new), replace=False).tolist()) if new else set()
        selected = reuse | replacement
        if len(selected) != len(orig) or len(selected & first) != len(reuse) or len(selected - first) != len(new):
            raise AssertionError("Matched Random did not preserve original reuse/new counts")
        rows.append(torch.as_tensor(sorted(selected), dtype=torch.long, device=device))
    return torch.stack(rows).unsqueeze(0)


def manual_forward(
    model,
    x: torch.Tensor,
    mask: torch.Tensor,
    budget: float,
    policy: str,
    slide: str,
    random_seed: int,
):
    h0 = model._prepare(x, mask)
    block0, block1 = model.blocks[0], model.blocks[1]
    basis0 = block0.norm1(h0)
    scores0 = block0.attn.scorer(basis0[:, 1:]).transpose(1, 2)
    heads = scores0.shape[1]
    patch_count = scores0.shape[-1]
    if policy.startswith("uniform_random"):
        first = random_indices(x.shape[0], heads, patch_count, budget, policy_seed("layer0", random_seed, slide, budget), x.device)
    elif policy == "shared_dynamic":
        first = shared_topk(scores0, budget)
    else:
        first = select_topk(scores0, budget)
    first_sets = patch_sets(first)
    first_with_cls = _add_cls(first)
    attn0_out = mv.apply_sparse_attention(block0.attn, basis0, first_with_cls)
    h0_after_attn = h0 + attn0_out
    h1 = h0_after_attn + block0.mlp(block0.norm2(h0_after_attn))

    basis1 = block1.norm1(h1)
    scores1 = block1.attn.scorer(basis1[:, 1:]).transpose(1, 2)
    if policy == "learned_dynamic":
        second = select_topk(scores1, budget)
    elif policy in {"learned_static", "no_revisit"}:
        second = first.clone()
    elif policy == "forced_new":
        second = restricted_topk(scores1, budget, [set(range(patch_count)) - values for values in first_sets])
        for head, values in enumerate(patch_sets(second)):
            if values & first_sets[head]:
                raise AssertionError("Forced-New selected a Layer-1 patch")
    elif policy == "matched_random_new":
        original = patch_sets(select_topk(scores1, budget))
        second = matched_random_new(original, first_sets, patch_count, slide, budget, random_seed, x.device)
    elif policy == "shared_dynamic":
        second = shared_topk(scores1, budget)
    elif policy.startswith("uniform_random"):
        second = random_indices(x.shape[0], heads, patch_count, budget, policy_seed("layer1", random_seed, slide, budget), x.device)
    else:
        raise ValueError(f"Unknown policy: {policy}")
    second_sets = patch_sets(second)
    if policy == "no_revisit":
        if any(second_sets[h] - first_sets[h] for h in range(heads)):
            raise AssertionError("No-Revisit selected a new patch")
    attn1_out = mv.apply_sparse_attention(block1.attn, basis1, _add_cls(second))
    h1_after_attn = h1 + attn1_out
    h2 = h1_after_attn + block1.mlp(block1.norm2(h1_after_attn))
    logits = model.classifier(model.norm(h2[:, 0]))
    return {
        "logits": logits,
        "first": first,
        "second": second,
        "first_sets": first_sets,
        "second_sets": second_sets,
        "scores0": scores0,
        "scores1": scores1,
    }


def result_row(
    result: dict[str, Any],
    label: int,
    slide: str,
    patient: str,
    patch_count: int,
    budget: float,
    policy: str,
    random_seed: int | None,
) -> dict[str, Any]:
    logits = result["logits"]
    base = mv.intervention_row(policy, logits, label)
    first_sets = result["first_sets"]
    second_sets = result["second_sets"]
    heads = len(first_sets)
    new_counts = [len(second_sets[h] - first_sets[h]) for h in range(heads)]
    first_union = set().union(*first_sets)
    second_union = set().union(*second_sets)
    k = len(second_sets[0])
    selected_tokens = 2 * heads * (k + 1)
    attention_score_elements = 2 * heads * (k + 1) ** 2
    return {
        **base,
        "slide_id": slide,
        "patient_id": patient,
        "patch_count": patch_count,
        "budget": budget,
        "policy": policy,
        "random_seed": random_seed if random_seed is not None else -1,
        "selection_k_per_head": k,
        "head_new_count_mean": float(np.mean(new_counts)),
        "head_new_rate_mean": float(np.mean(np.asarray(new_counts) / max(1, k))),
        "head_new_count_min": int(np.min(new_counts)),
        "head_new_count_max": int(np.max(new_counts)),
        "global_new_count": int(len(second_union - first_union)),
        "layer1_union_coverage": float(len(first_union) / max(1, patch_count)),
        "layer2_union_coverage": float(len(second_union) / max(1, patch_count)),
        "cumulative_union_coverage": float(len(first_union | second_union) / max(1, patch_count)),
        "selected_tokens_total": selected_tokens,
        "attention_score_elements": attention_score_elements,
    }


def metric_rows(frame: pd.DataFrame) -> dict[str, Any]:
    records = frame.to_dict("records")
    probabilities = mv.classification_summary(records)
    patient_rows = []
    for patient_id, group in frame.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group["label"].iloc[0])}
        for column in ["probability_0", "probability_1"]:
            row[column] = float(group[column].mean())
        row["loss"] = float(group["loss"].mean())
        row["correct_class_margin"] = float(group["correct_class_margin"].mean())
        patient_rows.append(row)
    patient = pd.DataFrame(patient_rows)
    return {
        "n_wsi": len(frame),
        "n_patients": len(patient),
        "wsi_auroc": probabilities["wsi"]["auroc_macro_ovr"],
        "wsi_auprc_positive_class_ap": probabilities["wsi"]["auprc_positive_class_ap"],
        "wsi_macro_f1": probabilities["wsi"]["macro_f1"],
        "wsi_balanced_accuracy": probabilities["wsi"]["balanced_accuracy"],
        "wsi_loss": float(frame["loss"].mean()),
        "wsi_margin": float(frame["correct_class_margin"].mean()),
        "patient_auroc": probabilities["patient"]["auroc_macro_ovr"],
        "patient_auprc_positive_class_ap": probabilities["patient"]["auprc_positive_class_ap"],
        "patient_macro_f1": probabilities["patient"]["macro_f1"],
        "patient_balanced_accuracy": probabilities["patient"]["balanced_accuracy"],
        "patient_loss": float(patient["loss"].mean()),
        "patient_margin": float(patient["correct_class_margin"].mean()),
        "head_new_rate_mean": float(frame["head_new_rate_mean"].mean()),
        "global_new_count_mean": float(frame["global_new_count"].mean()),
        "cumulative_union_coverage_mean": float(frame["cumulative_union_coverage"].mean()),
        "attention_score_elements_mean": float(frame["attention_score_elements"].mean()),
        "selected_tokens_total_mean": float(frame["selected_tokens_total"].mean()),
        "patch_count_mean": float(frame["patch_count"].mean()),
    }


def patient_bootstrap(frame: pd.DataFrame, seed: int, n_boot: int = 10000) -> list[dict[str, Any]]:
    rows = []
    for budget, budget_frame in frame.groupby("budget", sort=True):
        dynamic = budget_frame[budget_frame["policy"] == "learned_dynamic"].groupby("patient_id", sort=True)[["correct_class_margin", "loss", "probability_0", "probability_1"]].mean()
        for policy, group in budget_frame.groupby("policy", sort=False):
            if policy == "learned_dynamic":
                continue
            if policy.startswith("uniform_random"):
                label = policy
            else:
                label = policy
            current = group.groupby("patient_id", sort=True)[["correct_class_margin", "loss", "probability_0", "probability_1"]].mean()
            common = dynamic.index.intersection(current.index)
            delta_margin = (current.loc[common, "correct_class_margin"] - dynamic.loc[common, "correct_class_margin"]).to_numpy()
            delta_loss = (current.loc[common, "loss"] - dynamic.loc[common, "loss"]).to_numpy()
            delta_prob = np.abs(current.loc[common, ["probability_0", "probability_1"]].to_numpy() - dynamic.loc[common, ["probability_0", "probability_1"]].to_numpy()).mean(axis=1)
            for metric_name, values, offset in [("margin_delta", delta_margin, 0), ("loss_delta", delta_loss, 1), ("probability_difference", delta_prob, 2)]:
                mean, low, high = mv.bootstrap_mean(values, seed=seed + offset, n_boot=n_boot)
                rows.append({"budget": budget, "policy": label, "metric": metric_name, "mean": mean, "ci_low": low, "ci_high": high, "n_patients": len(values), "n_boot": n_boot, "seed": seed + offset})
    return rows


def add_bag_bin(frame: pd.DataFrame) -> pd.DataFrame:
    reference = frame[frame["policy"] == "learned_dynamic"].drop_duplicates("slide_id")
    q1, q2 = np.quantile(reference["patch_count"], [1 / 3, 2 / 3])
    result = frame.copy()
    result["bag_size_bin"] = np.where(result["patch_count"] <= q1, "short", np.where(result["patch_count"] <= q2, "medium", "long"))
    return result


def write_plots(summary: pd.DataFrame, bag_summary: pd.DataFrame, output: Path) -> None:
    fig_dir = output / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for y, filename, ylabel in [
        ("patient_auroc", "budget_performance_auroc.png", "Patient AUROC"),
        ("patient_margin", "budget_performance_margin.png", "Patient correct-class margin"),
        ("cumulative_union_coverage_mean", "budget_coverage.png", "Cumulative union coverage"),
        ("attention_score_elements_mean", "budget_compute.png", "Attention score elements"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for policy, group in summary.groupby("policy", sort=False):
            if policy.startswith("uniform_random"):
                continue
            group = group.sort_values("budget")
            ax.plot(group["budget"] * 100, group[y], marker="o", label=policy)
        ax.set_xlabel("Per-head budget (%)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=180)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for (policy, bag_bin), group in bag_summary.groupby(["policy", "bag_size_bin"], sort=False):
        if policy.startswith("uniform_random"):
            continue
        group = group.sort_values("budget")
        ax.plot(group["budget"] * 100, group["patient_auroc"], marker="o", label=f"{policy}/{bag_bin}")
    ax.set_xlabel("Per-head budget (%)")
    ax.set_ylabel("Patient AUROC")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "budget_bag_size_auroc.png", dpi=180)
    plt.close(fig)


def write_report(output: Path, metadata: dict[str, Any], summary: pd.DataFrame, contribution_summary: pd.DataFrame, bootstrap: pd.DataFrame) -> None:
    lines = [
        "# Phase 3B Mechanism Benefit Verification",
        "",
        "## Scope and controls",
        "",
        "- Inference-only, frozen ReSA v0 checkpoint; no training or architecture changes.",
        "- TCGA-NSCLC Validation only: 207 WSI / 192 patients; Test access was forbidden and not performed.",
        "- All reported deltas are Intervention minus Original Dynamic at the same budget.",
        "- The old Phase 3 `no_revisit` output is preserved; this report uses corrected `no_revisit` and explicitly labels the old mask-out behavior as `forced_new`.",
        f"- Checkpoint SHA-256: `{metadata['checkpoint_sha256']}`",
        f"- Manifest SHA-256: `{metadata['manifest_sha256']}`",
        f"- Code commit: `{metadata['code_commit']}`",
        "",
        "## Budget stress-test summary",
        "",
        "Attention score elements are the exact two-layer sum `2 * heads * (k + 1)^2`; all policies at a given budget use the same k and therefore the same tensor shape.",
        "",
        summary.to_markdown(index=False),
        "",
        "## Corrected 25% contribution analysis",
        "",
        "`no_revisit` restricts each Layer-2 head to its own Layer-1 selected set, so its head-wise new-selection rate is exactly zero. `forced_new` restricts Layer 2 to the complement of that head's Layer-1 set, so its rate is exactly one at this budget. `matched_random_new` preserves the original per-head reused/new counts.",
        "",
        contribution_summary.to_markdown(index=False),
        "",
        "### Patient-level paired bootstrap (25% controls)",
        "",
        bootstrap.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "1. Dynamic selection remains operational at every tested budget; lower budgets reduce cumulative coverage as expected.",
        "2. At equal attention tensor size, dynamic, static/no-revisit, forced-new, shared, and random policies are directly comparable as frozen-checkpoint interventions.",
        "3. Selection changes and prediction changes are model effects, not pathology evidence. No lesion-localization claim is made.",
        "4. Because the checkpoint was trained at 25%, budgets below 25% are inference stress tests, not separately trained budget models.",
        "5. A positive margin change and a lower loss need not agree; both are reported and no favorable metric is selected post hoc.",
        "",
        "## Output inventory",
        "",
        "- `budget_per_wsi.csv`, `budget_metrics_summary.csv`, `budget_patient_bootstrap.csv`",
        "- `budget_bag_size_summary.csv`",
        "- `contribution_25_per_wsi.csv`, `contribution_25_summary.csv`, `contribution_25_paired_patient_bootstrap.csv`",
        "- `figures/` with Budget-performance, coverage, compute, and bag-size plots",
        "- `run_metadata.json` and `config_snapshot.json`",
    ]
    (output / "phase3b_mechanism_benefit_verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    root = args.project_root.resolve()
    output = mv.resolve(root, args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(mv.resolve(root, args.config).read_text(encoding="utf-8"))
    cfg["model"]["policy"] = "learned_dynamic_independent"
    checkpoint = mv.resolve(root, args.checkpoint)
    manifest = mv.resolve(root, cfg["data"]["manifest"])
    dataset, loader = mv.make_loader(root, cfg)
    if any(record.split != "val" for record in dataset.records):
        raise RuntimeError("Non-validation record detected")
    if args.max_wsis and args.max_wsis > len(dataset):
        raise RuntimeError("Smoke-test WSI count exceeds Validation records")
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    model = mv.load_model(root, cfg, checkpoint, device)
    metadata = {
        "phase": "phase3b_mechanism_benefit_verification",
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
        "budgets": list(BUDGETS),
        "random_seeds": list(RANDOM_SEEDS),
        "test_hdf5_access": "forbidden_and_not_performed",
        "code_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 12345,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (output / "config_snapshot.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    rows: list[dict[str, Any]] = []
    limit = args.max_wsis if args.max_wsis else len(dataset)
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= limit:
                break
            x = batch["features"].to(device)
            mask = batch["mask"].to(device)
            slide = str(batch["slide_id"][0])
            patient = str(batch["patient_id"][0])
            label = int(batch["label"][0])
            patch_count = int(mask[0].sum().item())
            for budget in BUDGETS:
                model.sparse_budget = budget
                policies = ["learned_dynamic", "learned_static", "no_revisit", "forced_new", "matched_random_new", "shared_dynamic"]
                for policy in policies:
                    result = manual_forward(model, x, mask, budget, policy, slide, 0)
                    row = result_row(result, label, slide, patient, patch_count, budget, policy, None)
                    if policy == "no_revisit" and row["head_new_rate_mean"] != 0.0:
                        raise AssertionError("No-Revisit head-wise new rate is not zero")
                    if policy == "forced_new" and row["head_new_rate_mean"] != 1.0:
                        raise AssertionError("Forced-New head-wise new rate is not one")
                    rows.append(row)
                for random_seed in RANDOM_SEEDS:
                    policy = f"uniform_random_seed{random_seed}"
                    result = manual_forward(model, x, mask, budget, policy, slide, random_seed)
                    rows.append(result_row(result, label, slide, patient, patch_count, budget, policy, random_seed))
    frame = add_bag_bin(pd.DataFrame(rows))
    frame.to_csv(output / "budget_per_wsi.csv", index=False)
    summary_rows = []
    for (budget, policy), group in frame.groupby(["budget", "policy"], sort=True):
        summary_rows.append({"budget": budget, "policy": policy, **metric_rows(group)})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "budget_metrics_summary.csv", index=False)
    bag_rows = []
    for (budget, policy, bag_bin), group in frame.groupby(["budget", "policy", "bag_size_bin"], sort=True):
        bag_rows.append({"budget": budget, "policy": policy, "bag_size_bin": bag_bin, **metric_rows(group)})
    bag_summary = pd.DataFrame(bag_rows)
    bag_summary.to_csv(output / "budget_bag_size_summary.csv", index=False)
    bootstrap = pd.DataFrame(patient_bootstrap(frame, 12345, 10000))
    bootstrap.to_csv(output / "budget_patient_bootstrap.csv", index=False)
    contribution = frame[frame["budget"] == 0.25].copy()
    base = contribution[contribution["policy"] == "learned_dynamic"].set_index("slide_id")
    contribution_rows = []
    for _, row in contribution.iterrows():
        base_row = base.loc[row["slide_id"]]
        row = row.to_dict()
        row["intervention_minus_original_margin"] = float(row["correct_class_margin"] - base_row["correct_class_margin"])
        row["intervention_minus_original_loss"] = float(row["loss"] - base_row["loss"])
        row["intervention_minus_original_probability_difference"] = float(np.mean(np.abs(np.asarray([row["probability_0"], row["probability_1"]]) - np.asarray([base_row["probability_0"], base_row["probability_1"]]))))
        row["prediction_flip_vs_original"] = int(row["predicted_label"] != base_row["predicted_label"])
        contribution_rows.append(row)
    contribution_frame = pd.DataFrame(contribution_rows)
    contribution_frame.to_csv(output / "contribution_25_per_wsi.csv", index=False)
    contribution_summary = []
    for policy, group in contribution_frame.groupby("policy", sort=False):
        if policy == "learned_dynamic":
            continue
        contribution_summary.append({
            "policy": policy,
            "n_wsi": len(group),
            "n_patients": group["patient_id"].nunique(),
            "wsi_benefit_fraction_margin": float((group["intervention_minus_original_margin"] > 1e-8).mean()),
            "wsi_harm_fraction_margin": float((group["intervention_minus_original_margin"] < -1e-8).mean()),
            "mean_margin_delta": float(group["intervention_minus_original_margin"].mean()),
            "mean_loss_delta": float(group["intervention_minus_original_loss"].mean()),
            "mean_probability_difference": float(group["intervention_minus_original_probability_difference"].mean()),
            "prediction_flip_rate": float(group["prediction_flip_vs_original"].mean()),
            "head_new_rate_mean": float(group["head_new_rate_mean"].mean()),
            "global_new_count_mean": float(group["global_new_count"].mean()),
        })
    contribution_summary_frame = pd.DataFrame(contribution_summary)
    contribution_summary_frame.to_csv(output / "contribution_25_summary.csv", index=False)
    contribution_bootstrap = []
    for policy, group in contribution_frame.groupby("policy", sort=False):
        if policy == "learned_dynamic":
            continue
        patient_group = group.groupby("patient_id", sort=True)[["intervention_minus_original_margin", "intervention_minus_original_loss", "intervention_minus_original_probability_difference"]].mean()
        for metric, seed_offset in [("intervention_minus_original_margin", 0), ("intervention_minus_original_loss", 1), ("intervention_minus_original_probability_difference", 2)]:
            mean, low, high = mv.bootstrap_mean(patient_group[metric].to_numpy(), seed=12345 + seed_offset, n_boot=10000)
            contribution_bootstrap.append({"policy": policy, "metric": metric, "mean": mean, "ci_low": low, "ci_high": high, "n_patients": len(patient_group), "n_boot": 10000, "seed": 12345 + seed_offset})
    contribution_bootstrap_frame = pd.DataFrame(contribution_bootstrap)
    contribution_bootstrap_frame.to_csv(output / "contribution_25_paired_patient_bootstrap.csv", index=False)
    write_plots(summary, bag_summary, output)
    write_report(output, metadata, summary, contribution_summary_frame, contribution_bootstrap_frame)
    print(json.dumps({"output": str(output), "n_wsi": limit, "rows": len(frame), "device": str(device)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=2)
    parser.add_argument("--max-wsis", type=int, default=0)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
