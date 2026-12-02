"""Compute WSI-level Teacher Prediction Preservation from diagnostic outputs.

Selection is already complete in diagnostic.py. This post-processing step uses
only the recorded Full Bag and selected-bag probabilities, never labels for
selection. Labels are retained only for optional classification stratification.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = {
    "M1_random_top_k",
    "M2_attention_top_k",
    "M4_static_removal_sensitivity",
    "M5_dynamic_conditional_removal",
}


def logit(probability: pd.Series, eps: float = 1e-7) -> pd.Series:
    p = probability.clip(eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def compute(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"wsi_id", "label", "budget", "method", "probability"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    full = predictions[predictions["method"] == "M0_full_bag"][
        ["wsi_id", "label", "budget", "probability"]
    ].rename(columns={"probability": "full_probability"})
    selected = predictions[predictions["method"].isin(METHODS)].copy()
    frame = selected.merge(full, on=["wsi_id", "label", "budget"], how="left", validate="many_to_one")
    if frame["full_probability"].isna().any():
        raise ValueError("Every selected row must have a matching full-bag probability")
    frame["absolute_probability_difference"] = (frame["probability"] - frame["full_probability"]).abs()
    frame["signed_probability_drift"] = frame["probability"] - frame["full_probability"]
    frame["prediction_flip"] = ((frame["probability"] >= 0.5) != (frame["full_probability"] >= 0.5)).astype(int)
    frame["full_logit"] = logit(frame["full_probability"])
    frame["selected_logit"] = logit(frame["probability"])
    frame["logit_difference"] = frame["selected_logit"] - frame["full_logit"]
    per_wsi = frame[
        [
            "wsi_id", "label", "budget", "method", "full_probability", "probability",
            "absolute_probability_difference", "signed_probability_drift", "prediction_flip",
            "full_logit", "selected_logit", "logit_difference",
        ]
    ].sort_values(["method", "budget", "wsi_id"])
    summary = (
        per_wsi.groupby(["method", "budget"], as_index=False)
        .agg(
            wsi_count=("wsi_id", "nunique"),
            mean_absolute_probability_difference=("absolute_probability_difference", "mean"),
            std_absolute_probability_difference=("absolute_probability_difference", "std"),
            mean_signed_probability_drift=("signed_probability_drift", "mean"),
            std_signed_probability_drift=("signed_probability_drift", "std"),
            prediction_flip_rate=("prediction_flip", "mean"),
            mean_absolute_logit_difference=("logit_difference", lambda x: np.abs(x).mean()),
            mean_logit_difference=("logit_difference", "mean"),
            std_logit_difference=("logit_difference", "std"),
        )
        .sort_values(["method", "budget"])
    )
    return per_wsi, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_wsi, summary = compute(pd.read_csv(args.predictions))
    per_wsi.to_csv(args.output_dir / "prediction_preservation_per_wsi.csv", index=False)
    summary.to_csv(args.output_dir / "prediction_preservation_summary.csv", index=False)
    print(f"wsi_rows={len(per_wsi)} summary_rows={len(summary)} output={args.output_dir}")


if __name__ == "__main__":
    main()
