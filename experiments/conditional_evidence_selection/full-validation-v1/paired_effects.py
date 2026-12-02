"""WSI-level paired M5-vs-M4 effects with bootstrap confidence intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


M4 = "M4_static_removal_sensitivity"
M5 = "M5_dynamic_conditional_removal"


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    sample_indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[sample_indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def load_effects(output: Path) -> pd.DataFrame:
    frame = pd.read_csv(output / "prediction_preservation/prediction_preservation_per_wsi.csv")
    selected = frame[frame["method"].isin([M4, M5])].copy()
    keys = ["wsi_id", "label", "budget"]
    m4 = selected[selected["method"] == M4].set_index(keys)
    m5 = selected[selected["method"] == M5].set_index(keys)
    common = m4.index.intersection(m5.index)
    if len(common) != selected["wsi_id"].nunique() * selected["budget"].nunique():
        raise ValueError("M4/M5 WSI-budget pairs are incomplete or mismatched")
    effects = pd.DataFrame(index=common).reset_index()
    for column, suffix in [
        ("absolute_probability_difference", "abs_probability_drift"),
        ("logit_difference", "logit_drift"),
        ("prediction_flip", "prediction_flip"),
        ("probability", "selected_probability"),
    ]:
        effects[f"m4_{suffix}"] = m4.loc[common, column].to_numpy()
        effects[f"m5_{suffix}"] = m5.loc[common, column].to_numpy()
        effects[f"delta_m5_minus_m4_{suffix}"] = effects[f"m5_{suffix}"] - effects[f"m4_{suffix}"]
    return effects.sort_values(["budget", "wsi_id"])


def summarize(effects: pd.DataFrame, seed: int, n_boot: int = 10000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    metrics = ["abs_probability_drift", "logit_drift", "prediction_flip", "selected_probability"]
    for budget, frame in effects.groupby("budget", sort=True):
        for metric in metrics:
            values = frame[f"delta_m5_minus_m4_{metric}"].to_numpy(dtype=float)
            low, high = bootstrap_mean(values, rng, n_boot=n_boot)
            rows.append({
                "budget": float(budget),
                "metric": metric,
                "wsi_count": int(len(values)),
                "mean_delta_m5_minus_m4": float(values.mean()),
                "std_delta_m5_minus_m4": float(values.std(ddof=1)),
                "bootstrap_ci95_low": low,
                "bootstrap_ci95_high": high,
                "bootstrap_replicates": int(n_boot),
                "bootstrap_seed": int(seed),
            })
    return pd.DataFrame(rows).sort_values(["metric", "budget"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()
    effects = load_effects(args.output)
    summary = summarize(effects, args.seed, args.bootstrap_replicates)
    effects.to_csv(args.output / "m5_vs_m4_paired_effects_per_wsi.csv", index=False)
    summary.to_csv(args.output / "m5_vs_m4_paired_effects_bootstrap.csv", index=False)
    print(f"paired_rows={len(effects)} summary_rows={len(summary)} output={args.output}")


if __name__ == "__main__":
    main()
