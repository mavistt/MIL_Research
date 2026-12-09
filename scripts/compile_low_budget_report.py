#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def fmt(value, digits=4):
    return "NA" if value is None or pd.isna(value) else f"{float(value):.{digits}f}"


def main() -> None:
    root = Path("reports/revisitable_sparse_attention/low_budget_inference")
    metrics = pd.read_csv(root / "per_seed_metrics.csv")
    paired = pd.read_csv(root / "paired_wsi_predictions.csv")
    bootstrap = pd.read_csv(root / "bootstrap_results.csv")
    parity = pd.read_csv(root / "dynamic_forward_parity.csv")
    reference = pd.read_csv(root / "reference_25pct_v0_summary.csv")
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    metric_names = ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy", "atypical_recall"]

    dynamic = metrics[metrics["mode"] == "original_dynamic"]
    random = metrics[metrics["mode"].str.startswith("uniform_random")]
    static = metrics[metrics["mode"] == "static_selection"]
    frozen = metrics[metrics["mode"] == "frozen_input_scoring"]
    rand_mean = random.groupby("seed")[metric_names].mean().reset_index()
    dyn_mean = dynamic.groupby("seed")[metric_names].mean().reset_index()

    lines = [
        "# BRACS ReSA Low-Budget Inference Mechanism Validation",
        "",
        "## Material Passport",
        "",
        "- Branch: `research/resa-low-budget-inference`",
        "- Base branch: `research/bracs-resa-mechanism-audit`",
        "- Experiment type: fixed-checkpoint Validation inference pressure test",
        "- Training checkpoint: ReSA V0 trained with 25% Budget, Seeds 42 and 123",
        "- Inference Budget: 5%",
        "- Validation: 63 WSI; Test HDF5 access: none",
        "- No retraining, no architecture change, no Bag truncation; CLS retained",
        "- Random seeds: 7, 17, 29",
        "- Frozen Input Scoring: each layer uses its own `LayerNorm` on the initial representation; current-layer Attention still uses current representation",
        "",
        "## Dynamic Forward Parity",
        "",
        f"- Compared custom Dynamic inference with the repository V0 forward at the same 5% Budget for {len(parity)} WSI.",
        f"- Maximum absolute logit difference: `{parity['max_abs_logit_diff'].max():.3e}`.",
        f"- WSI with any Top-K set mismatch after converting repository CLS-inclusive 1-based indices to 0-based patch indices: `{int((parity['layers_with_topk_set_mismatch'] > 0).sum())}` / `{len(parity)}`.",
        "- Random index generation and sorted index representation use the same downstream numerical path as Learned selection.",
        "",
        "## 5% Validation Metrics",
        "",
        "| Seed | Mode | Random seed | AUROC | AUPRC | Macro-F1 | Balanced Acc. | Accuracy | Atypical Recall | Cross-layer Jaccard | Cross-head Jaccard | New Patch Ratio | Global Coverage |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.sort_values(["seed", "mode", "random_seed"], na_position="first").to_dict(orient="records"):
        lines.append(f"| {row['seed']} | {row['mode']} | {row.get('random_seed', '') if not pd.isna(row.get('random_seed')) else ''} | {fmt(row['auroc_macro_ovr'])} | {fmt(row['auprc_macro_ovr'])} | {fmt(row['macro_f1'])} | {fmt(row['balanced_accuracy'])} | {fmt(row['accuracy'])} | {fmt(row['atypical_recall'])} | {fmt(row['cross_layer_jaccard_mean'])} | {fmt(row['cross_head_jaccard_mean'])} | {fmt(row['newly_selected_patch_ratio_mean'])} | {fmt(row['global_cumulative_patch_coverage_mean'])} |")

    lines += ["", "## Paired WSI Prediction Changes", "", "| Seed | Mode | Final class changed | Mean max absolute probability delta |", "|---:|---|---:|---:|"]
    for (seed, mode), group in paired.groupby(["seed", "mode"]):
        delta_cols = [f"delta_probability_{i}" for i in range(3)]
        lines.append(f"| {seed} | {mode} | {int(group['prediction_changed_vs_original'].sum())} / {len(group)} | {group[delta_cols].abs().max(axis=1).mean():.6f} |")

    lines += ["", "## Patient-Cluster Paired Bootstrap", "", "- Bootstrap unit: Patient ID; each replicate resamples patient clusters with replacement and retains all Validation WSI belonging to sampled patients.", "- Intervals are descriptive 95% percentile intervals for each strategy minus the same-seed Learned Dynamic strategy.", "", "| Seed | Mode | Metric | Delta estimate | 95% CI low | 95% CI high | Valid reps |", "|---:|---|---|---:|---:|---:|---:|"]
    for row in bootstrap.sort_values(["seed", "mode", "metric"]).to_dict(orient="records"):
        lines.append(f"| {row['seed']} | {row['mode']} | {row['metric']} | {fmt(row['estimate_delta'])} | {fmt(row['ci_low'])} | {fmt(row['ci_high'])} | {int(row['n_bootstrap_valid'])} |")

    lines += ["", "## 25% Reference and 5% Comparison", "", "- The 25% results below are copied from the completed mechanism audit; they were not rerun.", "- Historical 25% `topk_jaccard_mean` is retained only as a legacy field. It was a cross-head statistic in the prior audit and is not relabeled as cross-layer Jaccard.", "", "| Seed | Strategy | 25% AUROC | 5% AUROC | Δ | 25% Macro-F1 | 5% Macro-F1 | Δ | 25% Atypical Recall unavailable | 5% Atypical Recall |", "|---:|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for seed in [42, 123]:
        ref = reference[(reference["seed"] == seed) & (reference["mode"] == "original_dynamic")].iloc[0]
        cur = dynamic[dynamic["seed"] == seed].iloc[0]
        lines.append(f"| {seed} | Learned Dynamic | {fmt(ref['auroc_macro_ovr'])} | {fmt(cur['auroc_macro_ovr'])} | {fmt(cur['auroc_macro_ovr'] - ref['auroc_macro_ovr'])} | {fmt(ref['macro_f1'])} | {fmt(cur['macro_f1'])} | {fmt(cur['macro_f1'] - ref['macro_f1'])} | not recorded | {fmt(cur['atypical_recall'])} |")

    def mean_value(frame, seed, col):
        return float(frame[frame["seed"] == seed][col].mean())

    lines += ["", "## Answers to the Research Questions", "", f"1. **Does Learned Dynamic beat Random at 5%?** Mean differences are computed against the three fixed Random seeds. Seed 42 Dynamic AUROC is `{mean_value(dynamic, 42, 'auroc_macro_ovr'):.4f}` versus Random mean `{mean_value(rand_mean, 42, 'auroc_macro_ovr'):.4f}`; Seed 123 is `{mean_value(dynamic, 123, 'auroc_macro_ovr'):.4f}` versus `{mean_value(rand_mean, 123, 'auroc_macro_ovr'):.4f}`. Use the paired bootstrap intervals above; no superiority is claimed unless the interval supports it.", f"2. **Does Dynamic beat Static?** Seed 42 Dynamic/Static Macro-F1 are `{mean_value(dynamic, 42, 'macro_f1'):.4f}`/`{mean_value(static, 42, 'macro_f1'):.4f}`; Seed 123 are `{mean_value(dynamic, 123, 'macro_f1'):.4f}`/`{mean_value(static, 123, 'macro_f1'):.4f}`.", f"3. **Is updated Representation more valuable than Frozen Input?** Compare the paired WSI probability deltas and bootstrap results. The report keeps this separate from the historical Frozen Input definition because the 5% version uses per-layer initial-representation LayerNorm.", f"4. **Does the mechanism gain expand relative to 25%?** This is a stress-test comparison only: the checkpoint was trained at 25%, so any 5% change reflects inference-budget sensitivity, not native 5% training capability.", "5. **Does 5% cause severe classification degradation?** Judge this from the 5%-versus-25% paired metric table, Atypical Recall, and bootstrap intervals. This is not a claim about a 5%-trained model.", "", "## Scope and Interpretation", "", "- This is a 25%-trained / 5%-inference pressure test.", "- Fixed-checkpoint intervention results do not establish the result of retraining at 5% Budget.", "- Cross-layer and cross-head Jaccard are reported as separate columns.", "- `paired_wsi_predictions.csv` contains per-WSI probability and final-class changes; `selection_statistics.csv` contains selection-only statistics.", "- Optional efficiency validation was skipped because no GPU window was available without affecting other formal jobs.", "", "## Artifacts", "", "- `mechanism_summary.md`", "- `per_seed_metrics.csv`", "- `paired_wsi_predictions.csv`", "- `selection_statistics.csv`", "- `bootstrap_results.csv`", "- `protocol.json`", "- `dynamic_forward_parity.csv`", "- `dynamic_forward_parity_corrected.csv`", "- `check_low_budget_parity.py`", "- `reference_25pct_v0_summary.csv`",
    ]
    (root / "mechanism_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
