"""Build reproducible Seed 0/1 comparison tables from completed outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def seed_from_path(path: Path) -> int:
    return int(path.name.split("_")[1])


def read_table(paths: list[Path], filename: str, add_seed: bool = True) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path / filename)
        if add_seed:
            frame.insert(0, "seed", seed_from_path(path))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-output", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = read_table(args.seed_output, "metrics.csv")
    ranking = read_table(args.seed_output, "ranking_summary.csv")
    preservation = read_table(
        args.seed_output,
        "prediction_preservation/prediction_preservation_summary.csv",
    )
    paired = read_table(args.seed_output, "m5_vs_m4_paired_effects_bootstrap.csv")
    timing = read_table(args.seed_output, "timing_summary.csv")
    metrics.to_csv(args.output_dir / "cross_seed_metrics.csv", index=False)
    ranking.to_csv(args.output_dir / "cross_seed_ranking.csv", index=False)
    preservation.to_csv(args.output_dir / "cross_seed_prediction_preservation.csv", index=False)
    paired.to_csv(args.output_dir / "cross_seed_paired_effects_bootstrap.csv", index=False)
    timing.to_csv(args.output_dir / "cross_seed_timing.csv", index=False)

    preservation_columns = [
        "mean_absolute_probability_difference",
        "mean_signed_probability_drift",
        "prediction_flip_rate",
        "mean_absolute_logit_difference",
    ]
    preservation_summary = preservation.groupby(["method", "budget"])[preservation_columns].agg(["mean", "std"]).reset_index()
    preservation_summary.columns = [
        "method", "budget",
        *[f"{column}_{stat}" for column in preservation_columns for stat in ("mean", "std")],
    ]
    preservation_summary.to_csv(args.output_dir / "cross_seed_prediction_preservation_mean_std.csv", index=False)

    paired_columns = ["mean_delta_m5_minus_m4", "bootstrap_ci95_low", "bootstrap_ci95_high"]
    paired_summary = paired.groupby(["metric", "budget"])[paired_columns].agg(["mean", "std"]).reset_index()
    paired_summary.columns = [
        "metric", "budget",
        *[f"{column}_{stat}" for column in paired_columns for stat in ("mean", "std")],
    ]
    paired_summary.to_csv(args.output_dir / "cross_seed_paired_effects_mean_std.csv", index=False)

    timing_columns = ["mean_selection_seconds", "mean_subset_inference_seconds", "mean_total_seconds"]
    timing_summary = timing.groupby("method")[timing_columns].agg(["mean", "std"]).reset_index()
    timing_summary.columns = [
        "method",
        *[f"{column}_{stat}" for column in timing_columns for stat in ("mean", "std")],
    ]
    timing_summary.to_csv(args.output_dir / "cross_seed_timing_mean_std.csv", index=False)

    keep_metrics = ["auroc", "auprc", "accuracy", "f1", "sensitivity_at_95_specificity"]
    metric_summary = metrics.groupby(["method", "budget"])[keep_metrics].agg(["mean", "std"]).reset_index()
    metric_summary.columns = [
        "method", "budget", *[f"{metric}_{stat}" for metric in keep_metrics for stat in ("mean", "std")]
    ]
    metric_summary.to_csv(args.output_dir / "cross_seed_metric_summary.csv", index=False)

    ranking_summary = ranking.groupby("budget")[
        ["mean_spearman", "mean_kendall", "mean_topk_overlap"]
    ].agg(["mean", "std"]).reset_index()
    ranking_summary.columns = [
        "budget",
        "spearman_mean", "spearman_std",
        "kendall_mean", "kendall_std",
        "topk_overlap_mean", "topk_overlap_std",
    ]
    ranking_summary.to_csv(args.output_dir / "cross_seed_ranking_summary.csv", index=False)
    print(f"seeds={len(args.seed_output)} output={args.output_dir}")


if __name__ == "__main__":
    main()
