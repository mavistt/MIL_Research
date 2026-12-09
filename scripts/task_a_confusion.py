#!/usr/bin/env python3
"""Build confusion-matrix records from existing BRACS validation predictions only."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


MODELS = ["abmil", "clam_sb", "dense_transformer", "resa_v0", "resa_v1", "resa_v2"]
SEEDS = [42, 123]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("reports/mechanism_audit"))
    args = parser.parse_args()
    root = args.source_root.resolve()
    out = args.output_root.resolve()
    rows = []
    for model in MODELS:
        for seed in SEEDS:
            model_dir = root / "outputs/formal/bracs_conch_v15" / model / f"seed{seed}"
            paths = sorted(model_dir.glob("predictions_val_epoch_*.csv"))
            paths += [p for p in [model_dir / "predictions_val_wsi_best.csv", model_dir / "predictions_val_wsi_final.csv"] if p.exists()]
            seen = set()
            for path in paths:
                if path in seen:
                    continue
                seen.add(path)
                frame = pd.read_csv(path)
                matrix = pd.crosstab(frame["label"], frame["predicted_label"], dropna=False).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
                for true_label in range(3):
                    for predicted_label in range(3):
                        rows.append({"model": model, "seed": seed, "prediction_file": path.name, "true_label": true_label, "predicted_label": predicted_label, "count": int(matrix.loc[true_label, predicted_label])})
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "task_a_confusion_matrices.csv", index=False)
    print({"rows": len(rows), "output": str(out / "task_a_confusion_matrices.csv")})


if __name__ == "__main__":
    main()
