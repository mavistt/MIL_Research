"""Create compact Phase 1B summaries and preservation plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize_timing(output: Path) -> pd.DataFrame:
    timing = pd.read_csv(output / "timing.csv")
    timing["total_seconds"] = timing["selection_seconds"] + timing["subset_inference_seconds"]
    return (
        timing.groupby("method", as_index=False)
        .agg(
            rows=("method", "size"),
            mean_selection_seconds=("selection_seconds", "mean"),
            median_selection_seconds=("selection_seconds", "median"),
            mean_subset_inference_seconds=("subset_inference_seconds", "mean"),
            median_subset_inference_seconds=("subset_inference_seconds", "median"),
            mean_total_seconds=("total_seconds", "mean"),
            median_total_seconds=("total_seconds", "median"),
        )
        .sort_values("method")
    )


def summarize_ranking(output: Path) -> pd.DataFrame:
    diagnostics = pd.read_csv(output / "selection_diagnostics.csv")
    return (
        diagnostics.groupby("budget", as_index=False)
        .agg(
            wsi_count=("wsi_id", "nunique"),
            mean_spearman=("rank_spearman_static_vs_final_dynamic", "mean"),
            std_spearman=("rank_spearman_static_vs_final_dynamic", "std"),
            mean_kendall=("rank_kendall_static_vs_final_dynamic", "mean"),
            std_kendall=("rank_kendall_static_vs_final_dynamic", "std"),
            mean_topk_overlap=("topk_overlap_fraction", "mean"),
            std_topk_overlap=("topk_overlap_fraction", "std"),
        )
        .sort_values("budget")
    )


def plot_preservation(output: Path) -> None:
    frame = pd.read_csv(output / "prediction_preservation/prediction_preservation_per_wsi.csv")
    summary = (
        frame.groupby(["method", "budget"], as_index=False)
        .agg(
            mean_abs_probability_difference=("absolute_probability_difference", "mean"),
            std_abs_probability_difference=("absolute_probability_difference", "std"),
            prediction_flip_rate=("prediction_flip", "mean"),
        )
        .sort_values("budget")
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method in ("M1_random_top_k", "M2_attention_top_k", "M4_static_removal_sensitivity", "M5_dynamic_conditional_removal"):
        subset = summary[summary["method"] == method]
        if subset.empty:
            continue
        label = method.replace("_", " ")
        axes[0].plot(subset["budget"] * 100, subset["mean_abs_probability_difference"], marker="o", label=label)
        axes[1].plot(subset["budget"] * 100, subset["prediction_flip_rate"], marker="o", label=label)
    axes[0].set_title("Teacher prediction drift")
    axes[0].set_xlabel("Retained patch budget (%)")
    axes[0].set_ylabel("Mean absolute probability difference")
    axes[1].set_title("Teacher prediction flips")
    axes[1].set_xlabel("Retained patch budget (%)")
    axes[1].set_ylabel("Flip rate")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "prediction_preservation_curves.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    timing = summarize_timing(args.output)
    ranking = summarize_ranking(args.output)
    timing.to_csv(args.output / "timing_summary.csv", index=False)
    ranking.to_csv(args.output / "ranking_summary.csv", index=False)
    predictions = pd.read_csv(args.output / "predictions.csv")
    bags = predictions[predictions["method"] == "M0_full_bag"]["budget_count"]
    pd.DataFrame(
        [{
            "wsi_count": int(predictions["wsi_id"].nunique()),
            "min_bag_size": int(bags.min()),
            "median_bag_size": float(bags.median()),
            "mean_bag_size": float(bags.mean()),
            "max_bag_size": int(bags.max()),
            "loo_all_passed": bool(pd.read_csv(args.output / "loo_consistency.csv")["passed"].all()),
        }]
    ).to_csv(args.output / "bag_and_validation_summary.csv", index=False)
    plot_preservation(args.output)
    print(f"timing_rows={len(timing)} ranking_rows={len(ranking)} output={args.output}")


if __name__ == "__main__":
    main()
