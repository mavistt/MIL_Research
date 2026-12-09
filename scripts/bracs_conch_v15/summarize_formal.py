#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

import torch
import yaml


ROOT = Path(".").resolve()
OUT_ROOT = ROOT / "outputs/formal/bracs_conch_v15"
REPORT_ROOT = ROOT / "reports/datasets/bracs_conch_v15"
MODELS = ["abmil", "clam_sb", "dense_transformer", "resa_v0", "resa_v1", "resa_v2"]
SEEDS = [42, 123]
METRICS = ["auroc_macro_ovr", "auprc_macro_ovr", "macro_f1", "balanced_accuracy", "accuracy"]
CONFIGS = {m: ROOT / "configs/experiments/bracs_conch_v15" / f"bracs_config_{m}.yaml" for m in MODELS}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def parameter_count(checkpoint: Path) -> int:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return int(sum(int(t.numel()) for t in payload["model"].values() if torch.is_tensor(t)))


def fmt(value: float, digits: int = 4) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"


def main() -> None:
    rows = []
    for model in MODELS:
        config = read_json(CONFIGS[model]) if CONFIGS[model].suffix == ".json" else yaml.safe_load(CONFIGS[model].read_text(encoding="utf-8"))
        for seed in SEEDS:
            run = OUT_ROOT / model / f"seed{seed}"
            train_meta = read_json(run / "run_metadata.json")
            test_meta = read_json(run / "test_eval/run_metadata.json")
            metrics = read_json(run / "test_eval/metrics_test.json")
            checkpoint = run / "checkpoint_best.pt"
            row = {
                "model": model,
                "seed": seed,
                "input_dim": int(config["model"]["input_dim"]),
                "n_classes": int(config["model"]["n_classes"]),
                "optimizer": config["training"]["optimizer"],
                "learning_rate": float(config["training"]["learning_rate"]),
                "weight_decay": float(config["training"].get("weight_decay", 0.0)),
                "configured_epochs": int(config["training"]["epochs"]),
                "early_stopping": bool(config["training"].get("early_stopping", True)),
                "early_stopping_patience": int(config["training"].get("early_stopping_patience", 0)),
                "batch_size": int(config["training"].get("batch_size", 1)),
                "budget": config["model"].get("budget"),
                "parameters": parameter_count(checkpoint),
                "best_epoch": train_meta.get("best_epoch", test_meta.get("checkpoint_epoch")),
                "actual_epochs": train_meta.get("actual_epochs", train_meta.get("epochs_completed", train_meta.get("epochs"))),
                "training_seconds": train_meta.get("total_training_seconds", train_meta.get("total_seconds")),
                "peak_gpu_memory_mb": train_meta.get("peak_gpu_memory_mb"),
                "test_checkpoint_epoch": test_meta.get("checkpoint_epoch"),
                "n_test_wsi": test_meta.get("n_test_wsi"),
                "manifest_sha256": test_meta.get("manifest_sha256"),
                "config_sha256": test_meta.get("config_sha256"),
            }
            row.update({metric: metrics.get(metric) for metric in METRICS})
            rows.append(row)

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with (REPORT_ROOT / "formal_per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for model in MODELS:
        model_rows = [row for row in rows if row["model"] == model]
        summary = {"model": model, "n_seeds": len(model_rows)}
        for metric in METRICS:
            values = [float(row[metric]) for row in model_rows]
            summary[f"{metric}_mean"] = statistics.mean(values)
            summary[f"{metric}_sample_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        for metric in ["parameters", "training_seconds", "peak_gpu_memory_mb"]:
            values = [float(row[metric]) for row in model_rows if row[metric] is not None]
            summary[f"{metric}_mean"] = statistics.mean(values) if values else None
        summary_rows.append(summary)
    summary_fields = list(summary_rows[0].keys())
    with (REPORT_ROOT / "formal_summary_mean_sample_std.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    audit = read_json(REPORT_ROOT / "audit_summary.json")
    payload = {
        "branch": subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip(),
        "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip(),
        "dataset_audit": audit,
        "metric_level": "WSI",
        "patient_level_metrics": "not_reported_due_to_mixed_BRACS_labels_per_patient",
        "test_checkpoint_policy": "best_validation_checkpoint_only; test_not_used_for_selection_or_threshold",
        "per_seed": rows,
        "mean_sample_std": summary_rows,
    }
    (REPORT_ROOT / "formal_summary.json").write_text(json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8")

    lines = [
        "# BRACS CONCH v1.5 Formal Experiment Summary",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Code commit at summary time: `{payload['code_commit']}`",
        f"- Feature revision: `{audit['hf_revision']}`",
        f"- HDF5: {audit['hdf5_count']}; input dimension: 768; classes: 3",
        f"- Effective split: train {audit['effective_split_counts']['train']}, val {audit['effective_split_counts']['val']}, test {audit['effective_split_counts']['test']}",
        f"- Bag length: min {audit['bag_length']['min']}, median {audit['bag_length']['median']}, mean {audit['bag_length']['mean']:.1f}, P95 {audit['bag_length']['p95']:.1f}, max {audit['bag_length']['max']}",
        "- Primary metrics are WSI-level. Patient-level metrics are not reported because BRACS patients can contain mixed labels.",
        "- Test evaluation used the best validation checkpoint; test was not used for model selection, tuning, or thresholding.",
        "",
        "## Mean ± Sample Std",
        "",
        "| Model | AUROC OVR | AUPRC | Macro-F1 | Balanced Acc. | Accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append("| {model} | {a} ± {as_} | {p} ± {ps} | {f} ± {fs} | {b} ± {bs} | {c} ± {cs} |".format(
            model=row["model"],
            a=fmt(row["auroc_macro_ovr_mean"]), as_=fmt(row["auroc_macro_ovr_sample_std"]),
            p=fmt(row["auprc_macro_ovr_mean"]), ps=fmt(row["auprc_macro_ovr_sample_std"]),
            f=fmt(row["macro_f1_mean"]), fs=fmt(row["macro_f1_sample_std"]),
            b=fmt(row["balanced_accuracy_mean"]), bs=fmt(row["balanced_accuracy_sample_std"]),
            c=fmt(row["accuracy_mean"]), cs=fmt(row["accuracy_sample_std"]),
        ))
    lines += [
        "",
        "## Interpretation Notes",
        "",
        "- These results are descriptive rather than a prespecified claim that ReSA must outperform baselines.",
        "- Compare both seeds and all metrics; AUROC alone does not capture the atypical-class behavior.",
        "- The BRACS bags are much longer than the existing BCNB CONCH v1 bags, so runtime and memory should be reported alongside accuracy metrics.",
    ]
    (REPORT_ROOT / "formal_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"per_seed": str(REPORT_ROOT / "formal_per_seed.csv"), "summary": str(REPORT_ROOT / "formal_summary_mean_sample_std.csv"), "markdown": str(REPORT_ROOT / "formal_summary.md")}, indent=2))


if __name__ == "__main__":
    main()
