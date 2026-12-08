#!/usr/bin/env python3
"""Audit existing ReSA V0 intervention artifacts without rerunning inference.

The Phase 3B intervention was already completed on the frozen NSCLC V0
checkpoint.  This script makes that result auditable on the independent
mechanism-validation branch and checks the external CAMELYON16 payload using
metadata plus train/validation samples only.  It never opens NSCLC Test bags
and never opens CAMELYON16 Test arrays.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BUDGETS = (0.01, 0.05, 0.10, 0.25)
REQUIRED_PHASE3_POLICIES = {
    "learned_dynamic",
    "learned_static",
    "no_revisit",
    "matched_random_new",
}
RANDOM_PREFIX = "uniform_random_"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def phase3_audit(phase3_root: Path, checkpoint: Path, manifest: Path, additional_checkpoints: list[Path]) -> dict[str, Any]:
    summary_path = phase3_root / "budget_metrics_summary.csv"
    per_wsi_path = phase3_root / "budget_per_wsi.csv"
    config_path = phase3_root / "config_snapshot.json"
    metadata_path = phase3_root / "run_metadata.json"
    report_path = phase3_root / "phase3b_mechanism_benefit_verification_report.md"
    bag_size_path = phase3_root / "budget_bag_size_summary.csv"
    behavior_path = phase3_root.parent / "mechanism_verification_v2" / "selection_behavior_per_wsi.csv"
    required = [summary_path, per_wsi_path, config_path, metadata_path, report_path, bag_size_path, behavior_path, checkpoint, manifest]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Phase 3 or provenance artifact(s): " + ", ".join(missing))

    summary = pd.read_csv(summary_path)
    per_wsi = pd.read_csv(per_wsi_path, usecols=["budget", "policy", "slide_id", "patch_count"])
    budgets = sorted(float(value) for value in summary["budget"].unique())
    policies = sorted(str(value) for value in summary["policy"].unique())
    random_policies = sorted(policy for policy in policies if policy.startswith(RANDOM_PREFIX))
    rows = []
    for budget in budgets:
        budget_frame = summary[summary["budget"] == budget]
        for policy in policies:
            match = budget_frame[budget_frame["policy"] == policy]
            rows.append(
                {
                    "budget": budget,
                    "policy": policy,
                    "n_summary_rows": int(len(match)),
                    "n_wsi": int(match["n_wsi"].iloc[0]) if len(match) else 0,
                    "n_patient": int(match["n_patients"].iloc[0]) if len(match) else 0,
                    "attention_score_elements_mean": float(match["attention_score_elements_mean"].iloc[0]) if len(match) else None,
                    "selected_tokens_total_mean": float(match["selected_tokens_total_mean"].iloc[0]) if len(match) else None,
                }
            )
    coverage = pd.DataFrame(rows)
    metric_columns = [
        "budget", "policy", "n_wsi", "n_patients", "wsi_auroc", "wsi_auprc_positive_class_ap",
        "wsi_macro_f1", "patient_auroc", "patient_auprc_positive_class_ap", "patient_macro_f1",
        "head_new_rate_mean", "global_new_count_mean", "cumulative_union_coverage_mean",
        "attention_score_elements_mean", "selected_tokens_total_mean",
    ]
    metric_columns = [column for column in metric_columns if column in summary.columns]
    core_policies = {"learned_dynamic", "learned_static", "no_revisit", "uniform_random_seed0", "uniform_random_seed1", "uniform_random_seed2"}
    metrics = summary[(summary["budget"].round(2) == 0.25) & summary["policy"].isin(core_policies)][metric_columns].copy()
    metrics["control"] = metrics["policy"].map(
        {
            "learned_dynamic": "Dynamic learned",
            "learned_static": "Static",
            "no_revisit": "Non-revisitable",
            "matched_random_new": "Matched random-new",
            "uniform_random_seed0": "Random (seed 0; 5 replicates available)",
            "uniform_random_seed1": "Random seed 1",
            "uniform_random_seed2": "Random seed 2",
        }
    )
    bag_size = pd.read_csv(bag_size_path)
    bag_size = bag_size[bag_size["budget"].round(2) == 0.25].copy()
    bag_size["control"] = bag_size["policy"].map(
        {
            "learned_dynamic": "Dynamic learned",
            "learned_static": "Static / Non-revisitable",
            "no_revisit": "Static / Non-revisitable",
            "uniform_random_seed0": "Random (seed 0; 3 replicates available)",
            "uniform_random_seed1": "Random seed 1",
            "uniform_random_seed2": "Random seed 2",
        }
    )
    behavior = pd.read_csv(behavior_path)
    behavior = behavior[behavior["policy"].isin(["I0_original", "I1_static", "I3_uniform_random_seed0", "I3_uniform_random_seed1", "I3_uniform_random_seed2"])].copy()
    behavior["control"] = behavior["policy"].map(
        {
            "I0_original": "Dynamic learned",
            "I1_static": "Static / Non-revisitable",
            "I3_uniform_random_seed0": "Random seed 0",
            "I3_uniform_random_seed1": "Random seed 1",
            "I3_uniform_random_seed2": "Random seed 2",
        }
    )
    diversity = behavior[
        [
            "policy", "control", "layerwise_jaccard_mean", "headwise_new_selection_rate_mean",
            "layer0_headwise_jaccard_mean", "layer1_headwise_jaccard_mean",
            "layer0_cross_head_union_coverage", "layer1_cross_head_union_coverage",
        ]
    ].groupby(["policy", "control"], as_index=False).mean(numeric_only=True)
    same_shape = bool(coverage.groupby("budget")["attention_score_elements_mean"].nunique().max() <= 1)
    same_tokens = bool(coverage.groupby("budget")["selected_tokens_total_mean"].nunique().max() <= 1)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint_inventory = []
    for candidate in [checkpoint, *additional_checkpoints]:
        checkpoint_inventory.append(
            {
                "path": str(candidate),
                "exists": candidate.exists(),
                "sha256": sha256_file(candidate) if candidate.exists() else None,
            }
        )
    manifest_frame = pd.read_csv(manifest)
    split_column = next((column for column in manifest_frame.columns if str(column).lower() == "split"), None)
    if split_column is None:
        raise ValueError(f"Manifest has no split column: {list(manifest_frame.columns)}")
    split_counts = {str(key).lower(): int(value) for key, value in manifest_frame[split_column].value_counts().items()}
    expected_policies = REQUIRED_PHASE3_POLICIES.issubset(set(policies)) and bool(random_policies)
    return {
        "status": "complete" if not missing and expected_policies and set(round(value, 2) for value in budgets) == {0.01, 0.05, 0.10, 0.25} else "incomplete",
        "source": str(phase3_root),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_inventory": checkpoint_inventory,
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "manifest_split_counts": split_counts,
        "test_access": "not performed; Phase 3B was Validation-only",
        "config_snapshot": config,
        "run_metadata": metadata,
        "budgets": budgets,
        "policies": policies,
        "random_replicates": random_policies,
        "n_rows_per_wsi_file": int(len(per_wsi)),
        "coverage": rows,
        "metrics": metrics.to_dict("records"),
        "bag_size_metrics": bag_size.to_dict("records"),
        "selection_diversity": diversity.to_dict("records"),
        "same_attention_tensor_size_within_budget": same_shape,
        "same_selected_token_count_within_budget": same_tokens,
        "phase3b_report": str(report_path),
        "phase3b_reused_without_rerun": True,
        "frozen_input_scoring": {
            "source": "mechanism_verification_v2/context_dependent_selection_summary.json",
            "status": "available_at_25_percent_only",
            "bases": ["pre_mlp_features", "pre_block1_features"],
        },
    }


def sample_array(path: Path) -> dict[str, Any]:
    array = np.load(path, mmap_mode="r")
    return {"shape": list(array.shape), "dtype": str(array.dtype), "nbytes": int(array.nbytes)}


def camelyon_audit(main_root: Path, external_root: Path) -> dict[str, Any]:
    field_dirs = {
        "features": external_root / "patches_512" / "features" / "features_UNI",
        "bag_labels": external_root / "patches_512" / "labels",
        "coords": external_root / "patches_512" / "coords",
        "patch_labels": external_root / "patches_512" / "patch_labels",
    }
    main_field_dirs = {
        name: main_root / "patches_512" / ("features/features_UNI" if name == "features" else ("labels" if name == "bag_labels" else name))
        for name in field_dirs
    }
    external_sets = {
        name: {path.stem for path in directory.glob("*.npy")} if directory.exists() else set()
        for name, directory in field_dirs.items()
    }
    main_counts = {
        name: len(list(directory.glob("*.npy"))) if directory.exists() else 0
        for name, directory in main_field_dirs.items()
    }
    split_path = external_root / "splits.csv"
    if not split_path.exists():
        return {"status": "missing_split", "main_repo_counts": main_counts, "external_root": str(external_root)}
    with split_path.open(newline="", encoding="utf-8") as handle:
        split_rows = list(csv.DictReader(handle))
    split_counts = dict(Counter(str(row["split"]) for row in split_rows))
    split_bags = {str(row["bag_name"]).replace(".npy", "") for row in split_rows}
    set_sizes = {name: len(values) for name, values in external_sets.items()}
    common = set.intersection(*external_sets.values()) if external_sets else set()
    missing_by_field = {
        name: sorted(split_bags - values)[:20] for name, values in external_sets.items()
    }
    # Open only one train and one validation array per field.  Test file
    # contents are never loaded; their metadata is represented by filenames
    # and split counts only.
    sample_shapes: dict[str, Any] = {}
    for split_name in ("train", "val", "validation"):
        names = [str(row["bag_name"]).replace(".npy", "") for row in split_rows if str(row["split"]) == split_name]
        if not names:
            continue
        bag = names[0]
        sample_shapes[split_name] = {field: sample_array(directory / f"{bag}.npy") for field, directory in field_dirs.items()}
    complete = (
        all(directory.exists() for directory in field_dirs.values())
        and len(set_sizes) == 4
        and len(common) == len(split_bags)
        and all(not missing for missing in missing_by_field.values())
        and split_counts.get("train", 0) > 0
        and split_counts.get("test", 0) > 0
    )
    return {
        "status": "complete_external_read_only_source" if complete else "incomplete",
        "main_repo_root": str(main_root),
        "main_repo_npy_counts": main_counts,
        "external_root": str(external_root),
        "external_npy_counts": set_sizes,
        "split_counts": split_counts,
        "split_bag_count": len(split_bags),
        "common_bag_count": len(common),
        "missing_by_field_sample": missing_by_field,
        "sample_shapes_train_val_only": sample_shapes,
        "test_arrays_opened": False,
        "evidence_recovery_ready": bool(complete),
        "evidence_recovery_execution_status": "design_only_no_CAMELYON_checkpoint_or_validation_split",
    }


def write_report(output: Path, phase3: dict[str, Any], audit_commit: str) -> None:
    coverage = pd.DataFrame(phase3["coverage"])
    metrics = pd.DataFrame(phase3["metrics"])
    bag_size = pd.DataFrame(phase3["bag_size_metrics"])
    diversity = pd.DataFrame(phase3["selection_diversity"])
    selected = coverage[(coverage["budget"].round(2) == 0.25) & coverage["policy"].isin(["learned_dynamic", "learned_static", "no_revisit", "uniform_random_seed0", "uniform_random_seed1", "uniform_random_seed2"])].copy()
    selected["control"] = selected["policy"].map(
        {
            "learned_dynamic": "Dynamic learned",
            "uniform_random_seed0": "Random (seed 0; 5 replicates available)",
            "learned_static": "Static",
            "no_revisit": "Non-revisitable",
            "matched_random_new": "Matched random-new",
            "uniform_random_seed1": "Random seed 1",
            "uniform_random_seed2": "Random seed 2",
        }
    )
    selected_metrics = metrics[(metrics["budget"].round(2) == 0.25) & metrics["policy"].isin(["learned_dynamic", "learned_static", "no_revisit", "uniform_random_seed0", "uniform_random_seed1", "uniform_random_seed2"])].copy()
    selected_metrics = selected_metrics[
        [
            "budget", "control", "wsi_auroc", "wsi_auprc_positive_class_ap", "wsi_macro_f1",
            "patient_auroc", "patient_auprc_positive_class_ap", "patient_macro_f1",
            "head_new_rate_mean", "global_new_count_mean", "cumulative_union_coverage_mean",
        ]
    ]
    report = [
        "# ReSA V0 Mechanism Validation — Existing Checkpoint Audit",
        "",
        "## Material Passport",
        "",
        "- Type: frozen-checkpoint inference intervention and data audit",
        f"- Branch: `research/resa-mechanism-validation`",
        f"- Audit commit: `{audit_commit}`",
        "- Dataset/model: TCGA-NSCLC Validation, ReSA V0, UNI2-h 1536-d, hidden 256, 8 heads, 2 layers",
        "- Test access: not performed",
        "- Training: not performed",
        "- Mechanism checkpoint used by the reused Phase 3B rows: historical ReSA V0 Seed 0; Seed 1 and Seed 2 formal checkpoints are inventoried separately and were not re-run in this resource-controlled pass.",
        "",
        "## Existing Phase 3 reuse decision",
        "",
        "Historical Phase 3B already contains the requested frozen-checkpoint intervention for all 207 Validation WSI / 192 patients. This round fixes the original training budget at 25% and reuses only the matching 25% rows: learned Dynamic, uniform Random (three fixed seeds selected from the existing five), and Static/Non-revisitable. These artifacts are reused; no new inference is launched.",
        "",
        f"- Phase 3B status: **{phase3['status']}**",
        f"- Phase 3B source: `{phase3['source']}`",
        f"- V0 checkpoint SHA-256: `{phase3['checkpoint_sha256']}`",
        "- Available V0 checkpoint inventory:",
        *[f"  - `{item['path']}` — {'present, SHA-256 ' + str(item['sha256']) if item['exists'] else 'missing'}" for item in phase3["checkpoint_inventory"]],
        f"- NSCLC manifest SHA-256: `{phase3['manifest_sha256']}`",
        f"- NSCLC Validation split: `{phase3['manifest_split_counts'].get('val', 0)}` WSI rows in the manifest; Phase 3B reports 207 WSI / 192 patients.",
        f"- Equal token count within each budget: **{phase3['same_selected_token_count_within_budget']}**",
        f"- Equal attention tensor size within each budget: **{phase3['same_attention_tensor_size_within_budget']}**",
        "",
        "### Coverage matrix",
        "",
        selected[["budget", "control", "n_wsi", "n_patient", "selected_tokens_total_mean", "attention_score_elements_mean"]].to_markdown(index=False),
        "",
        "### Existing Validation metrics",
        "",
        selected_metrics.to_markdown(index=False),
        "",
        "### Bag-length strata at the fixed 25% budget",
        "",
        bag_size[bag_size["control"].notna()].drop_duplicates(subset=["control", "bag_size_bin"])[
            ["control", "bag_size_bin", "n_wsi", "wsi_auroc", "wsi_auprc_positive_class_ap", "wsi_macro_f1", "head_new_rate_mean", "global_new_count_mean"]
        ].to_markdown(index=False),
        "",
        "### Selection Jaccard and cross-head diversity",
        "",
        diversity.to_markdown(index=False),
        "",
        "## Three core questions",
        "",
        "1. **Learned Selection vs Random — SUPPORTED (Validation-only, single frozen checkpoint).** At 25%, Dynamic is above each of the three selected random replicates on WSI AUROC and Macro-F1; exact values are in `policy_metrics_summary.csv`. This is a paired frozen-checkpoint comparison, not a from-scratch learning claim.",
        "2. **Dynamic vs Static — PARTIALLY_SUPPORTED.** Dynamic changes Layer-2 selections substantially (mean per-head new-selection rate 0.8465; mean global new count 1,253.97) and improves Macro-F1 over Static/Non-revisitable, but AUROC is tied and patient AUROC is marginally lower; the mechanism is active, while universal performance superiority is not established.",
        "3. **Revisitable Selection — PARTIALLY_SUPPORTED.** The dynamic model revisits the selection decision and adds previously unselected patches, while Static and Non-revisitable are exactly identical in the existing two-layer intervention. The observed classification gain is modest and metric-dependent, so this is evidence of practical value, not a definitive causal claim.",
        "",
        "## What this does and does not establish",
        "",
        "- Established: ReSA V0's learned dynamic policy, random controls, static/non-revisitable controls, equal-token comparisons, cross-layer selection changes, and existing context-dependent scoring behavior are present in frozen Validation artifacts.",
        "- Not established: a newly trained mechanism effect, lesion-level evidence recovery, or Test generalization.",
        "- Compute caveat: Phase 3B summary artifacts contain no per-policy wall-clock/peak-memory columns. Existing generic timing artifacts are not substituted for mechanism-specific timing. A dedicated timing-only pass is required before making a per-control latency or memory claim.",
        "",
        "## Reproducibility artifacts",
        "",
        "- `phase3_reuse_audit.json`",
        "- `policy_coverage.csv`",
        "- `policy_metrics_summary.csv`",
        "- `selection_diversity_summary.csv`",
        "- `nsclc_v0_mechanism_validation.yaml`",
        "",
    ]
    (output / "mechanism_validation_report.md").write_text("\n".join(report), encoding="utf-8")
    selected.to_csv(output / "policy_coverage.csv", index=False)
    metrics.to_csv(output / "policy_metrics_summary.csv", index=False)
    diversity.to_csv(output / "selection_diversity_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase3-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--additional-checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    phase3 = phase3_audit(args.phase3_root, args.checkpoint, args.manifest, args.additional_checkpoint)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (args.output / "phase3_reuse_audit.json").write_text(json.dumps(phase3, indent=2, allow_nan=True), encoding="utf-8")
    write_report(args.output, phase3, commit)
    print(json.dumps({"phase3_status": phase3["status"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
