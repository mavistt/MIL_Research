"""Aggregate WSI- and patient-level validation results for the v0 matrix."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score


MODELS = ("abmil", "clam_sb", "dense_transformer", "resa_v0")
SEEDS = (0, 1, 2)
HISTORICAL = {
    ("NSCLC", "abmil", 0): "phase2c_seed0_baselines/abmil_seed0",
    ("NSCLC", "clam_sb", 0): "phase2c_seed0_partial/clam_sb_seed0",
    ("NSCLC", "dense_transformer", 0): "phase2c_seed0_baselines/dense_seed0",
    ("NSCLC", "resa_v0", 0): "phase2c_seed0_partial/resa25_seed0",
}


def metric_row(frame: pd.DataFrame, n_classes: int) -> dict:
    probability_columns = [column for column in frame.columns if column.startswith("probability_")]
    probability_columns = sorted(probability_columns, key=lambda value: int(value.split("_")[-1]))
    y = frame["label"].to_numpy(dtype=int)
    p = frame[probability_columns].to_numpy(dtype=float)
    pred = p.argmax(axis=1)
    one_hot = np.eye(n_classes, dtype=float)[y]
    try:
        auroc = float(roc_auc_score(y, p[:, 1])) if n_classes == 2 else float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError:
        auroc = float("nan")
    try:
        auprc = float(average_precision_score(one_hot, p, average="macro"))
    except ValueError:
        auprc = float("nan")
    return {
        "n": int(len(y)),
        "auroc": auroc,
        "auprc": auprc,
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
    }


def locate(root: Path, dataset: str, model: str, seed: int, level: str) -> tuple[Path | None, Path | None, bool]:
    historical = (dataset, model, seed) in HISTORICAL
    if historical:
        directory = root / "reports/revisitable_sparse_attention" / HISTORICAL[(dataset, model, seed)]
        candidates = [directory / ("predictions_val_wsi_final.csv" if level == "wsi" else "predictions_val_patient_final.csv"), directory / ("predictions_val_wsi_best.csv" if level == "wsi" else "predictions_val_patient_best.csv")]
    else:
        directory = root / "outputs/revisitable_sparse_attention/v0_multiseed_crossdataset" / dataset.lower() / f"{model}_seed{seed}"
        candidates = [directory / ("predictions_val_wsi_final.csv" if level == "wsi" else "predictions_val_patient_final.csv"), directory / ("predictions_val_wsi_best.csv" if level == "wsi" else "predictions_val_patient_best.csv")]
    prediction = next((path for path in candidates if path.is_file()), None)
    metadata = directory / "run_metadata.json"
    return prediction, metadata if metadata.is_file() else None, historical


def finite_summary(values: list[float]) -> tuple[float | None, float | None]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return None, None
    return float(statistics.mean(clean)), float(statistics.stdev(clean)) if len(clean) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = (root / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in ("NSCLC", "RCC"):
        n_classes = 2 if dataset == "NSCLC" else 3
        for model in MODELS:
            for seed in SEEDS:
                for level in ("wsi", "patient"):
                    prediction, metadata_path, historical = locate(root, dataset, model, seed, level)
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path else {}
                    row = {"dataset": dataset, "model": model, "seed": seed, "level": level, "status": "missing", "historical": historical, "source": str(prediction) if prediction else "", "code_commit": metadata.get("code_commit"), "config_sha256": metadata.get("config_sha256"), "manifest_sha256": metadata.get("manifest_sha256"), "peak_gpu_memory_mb": metadata.get("peak_gpu_memory_mb"), "best_epoch": metadata.get("best_epoch")}
                    if prediction is not None:
                        metrics = metric_row(pd.read_csv(prediction), n_classes)
                        row.update(metrics)
                        row["status"] = "complete"
                    rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "per_seed.csv", index=False)

    summary_rows = []
    for (dataset, model, level), group in frame.groupby(["dataset", "model", "level"], sort=True):
        complete = group[group["status"] == "complete"]
        summary = {"dataset": dataset, "model": model, "level": level, "complete_seeds": ",".join(str(int(v)) for v in complete["seed"].tolist()), "n_complete": int(len(complete))}
        for metric in ("auroc", "auprc", "macro_f1", "balanced_accuracy", "peak_gpu_memory_mb"):
            mean, std = finite_summary(complete[metric].tolist()) if metric in complete else (None, None)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        summary_rows.append(summary)
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output / "summary.csv", index=False)

    delta_rows = []
    gap_rows = []
    for dataset in ("NSCLC", "RCC"):
        for seed in SEEDS:
            for level in ("wsi", "patient"):
                subset = frame[(frame.dataset == dataset) & (frame.seed == seed) & (frame.level == level)].set_index("model")
                for metric in ("auroc", "auprc", "macro_f1", "balanced_accuracy"):
                    if all(model in subset.index and subset.loc[model, "status"] == "complete" for model in ("dense_transformer", "resa_v0")):
                        delta_rows.append({"dataset": dataset, "seed": seed, "level": level, "metric": metric, "resa_minus_dense": float(subset.loc["resa_v0", metric] - subset.loc["dense_transformer", metric])})
                    for baseline in ("abmil", "clam_sb"):
                        if all(model in subset.index and subset.loc[model, "status"] == "complete" for model in ("resa_v0", baseline)):
                            gap_rows.append({"dataset": dataset, "seed": seed, "level": level, "metric": metric, "baseline": baseline, "resa_minus_baseline": float(subset.loc["resa_v0", metric] - subset.loc[baseline, metric])})
    pd.DataFrame(delta_rows).to_csv(output / "paired_deltas.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(output / "baseline_gaps.csv", index=False)

    lines = ["# ReSA-MIL v0 Multi-seed Cross-dataset Summary", "", "All entries are validation-only; Test HDF5 was not opened or used for selection.", "", "## Completion", ""]
    for dataset in ("NSCLC", "RCC"):
        lines.append(f"- {dataset}: {int(((frame.dataset == dataset) & (frame.status == 'complete')).sum() / 2)}/12 model-seed runs have both WSI and patient predictions.")
    lines.extend(["", "## Mean ± Std", "", "| Dataset | Model | Level | AUROC | Macro AUPRC | Macro-F1 | Balanced Accuracy | GPU memory MiB |", "|---|---|---|---:|---:|---:|---:|---:|"])
    for row in summary_rows:
        fmt = lambda name: "NA" if row.get(f"{name}_mean") is None else f"{row[f'{name}_mean']:.6f} ± {row[f'{name}_std']:.6f}"
        lines.append(f"| {row['dataset']} | {row['model']} | {row['level']} | {fmt('auroc')} | {fmt('auprc')} | {fmt('macro_f1')} | {fmt('balanced_accuracy')} | {fmt('peak_gpu_memory_mb')} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(output / "summary.csv"), "per_seed": str(output / "per_seed.csv"), "complete_rows": int((frame.status == "complete").sum())}, indent=2))


if __name__ == "__main__":
    main()
