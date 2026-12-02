"""Combine the three pre-specified removal-batch sensitivity runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows: list[pd.DataFrame] = []
    for fraction in ("0p01", "0p025", "0p05"):
        run = args.root / f"frac_{fraction}"
        metrics = pd.read_csv(run / "metrics.csv")
        metrics = metrics[metrics["method"] == "M5_dynamic_conditional_removal"].copy()
        diagnostics = pd.read_csv(run / "selection_diagnostics.csv")
        diagnostics = diagnostics.groupby("budget", as_index=False).agg(
            mean_spearman=("rank_spearman_static_vs_final_dynamic", "mean"),
            mean_kendall=("rank_kendall_static_vs_final_dynamic", "mean"),
            mean_topk_overlap=("topk_overlap_fraction", "mean"),
        )
        preservation = pd.read_csv(run / "prediction_preservation/prediction_preservation_summary.csv")
        preservation = preservation[preservation["method"] == "M5_dynamic_conditional_removal"]
        merged = metrics.merge(diagnostics, on="budget", validate="one_to_one").merge(
            preservation[["budget", "mean_absolute_probability_difference", "prediction_flip_rate"]],
            on="budget",
            validate="one_to_one",
        )
        merged.insert(0, "removal_batch_fraction", float(fraction.replace("p", ".")))
        rows.append(merged)
    result = pd.concat(rows, ignore_index=True).sort_values(["budget", "removal_batch_fraction"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"rows={len(result)} output={args.output}")


if __name__ == "__main__":
    main()
