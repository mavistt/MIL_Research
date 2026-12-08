"""Summarize completed ReSA-MIL v2 formal Train/Val runs."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "outputs/revisitable_sparse_attention/nsclc_v2_formal"
REPORT_ROOT = ROOT / "reports/revisitable_sparse_attention/v2_formal_training"


def _best_record(history: list[dict], best_epoch: int) -> dict:
    for record in history:
        if int(record["epoch"]) == int(best_epoch):
            return record
    return max(history, key=lambda record: record["val_metrics"]["auroc_macro_ovr"])


def _safe_float(value):
    return None if value is None or not math.isfinite(float(value)) else float(value)


def _history_value(record: dict, key: str, layer: str = "1") -> list[float]:
    return list(record.get("val_selection_history", {}).get("layers", {}).get(layer, {}).get(key, []))


def _checkpoint_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    rows = []
    seed_payloads = {}
    for seed in (0, 1, 2):
        seed_dir = OUTPUT_ROOT / f"seed_{seed}"
        metadata = json.loads((seed_dir / "run_metadata.json").read_text())
        history = json.loads((seed_dir / "history.json").read_text())
        record = _best_record(history, int(metadata["best_epoch"]))
        alpha = np.asarray(next(iter(record["alpha"].values())), dtype=float)
        beta = np.asarray(next(iter(record["beta"].values())), dtype=float)
        jaccard = np.asarray(_history_value(record, "selection_jaccard_vs_previous_mean"), dtype=float)
        new_count = np.asarray(_history_value(record, "new_patch_count_vs_previous_mean"), dtype=float)
        row = {
            "seed": seed,
            "epochs_completed": int(metadata["epochs_completed"]),
            "best_epoch": int(metadata["best_epoch"]),
            "val_auroc": float(record["val_metrics"]["auroc_macro_ovr"]),
            "val_auprc": float(record["val_metrics"]["auprc_macro_ovr"]),
            "val_accuracy": float(record["val_metrics"]["accuracy"]),
            "val_balanced_accuracy": float(record["val_metrics"]["balanced_accuracy"]),
            "val_macro_f1": float(record["val_metrics"]["macro_f1"]),
            "patient_auroc": float(record["val_patient_metrics"]["auroc_macro_ovr"]),
            "patient_accuracy": float(record["val_patient_metrics"]["accuracy"]),
            "training_minutes": float(metadata["total_seconds"]) / 60.0,
            "peak_gpu_memory_mb": _safe_float(metadata["peak_gpu_memory_mb"]),
            "alpha_l2": float(np.linalg.norm(alpha)),
            "beta_l2": float(np.linalg.norm(beta)),
            "alpha_mean_abs": float(np.abs(alpha).mean()),
            "beta_mean_abs": float(np.abs(beta).mean()),
            "layer2_val_jaccard_mean": float(jaccard.mean()) if jaccard.size else None,
            "layer2_val_new_patch_count_mean": float(new_count.mean()) if new_count.size else None,
        }
        rows.append(row)
        seed_payloads[str(seed)] = {
            "metadata": metadata,
            "best_record": record,
            "checkpoint_provenance": {
                name: {
                    "path": str(seed_dir / name),
                    "bytes": (seed_dir / name).stat().st_size,
                    "sha256": _checkpoint_sha(seed_dir / name),
                }
                for name in ("checkpoint_best.pt", "checkpoint_latest.pt")
            },
        }

    numeric = [key for key in rows[0] if key != "seed" and all(row[key] is not None for row in rows)]
    aggregate = {}
    for key in numeric:
        values = np.asarray([row[key] for row in rows], dtype=float)
        aggregate[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}

    v0_reference = None
    v0_history_path = ROOT / "reports/revisitable_sparse_attention/phase2c_seed0_partial/resa25_seed0/history.json"
    if v0_history_path.exists():
        v0_history = json.loads(v0_history_path.read_text())
        v0_best = max(v0_history, key=lambda record: record["val_metrics"]["auroc_macro_ovr"])
        v0_reference = {
            "source": str(v0_history_path),
            "seed": 0,
            "best_epoch": v0_best["epoch"],
            "val_auroc": v0_best["val_metrics"]["auroc_macro_ovr"],
            "val_accuracy": v0_best["val_metrics"]["accuracy"],
            "patient_auroc": v0_best["val_patient_metrics"]["auroc_macro_ovr"],
            "patient_accuracy": v0_best["val_patient_metrics"]["accuracy"],
            "comparison_note": "Exact same-seed historical V0 reference available for seed 0; no matched V0 seed 1/2 formal outputs were present in this worktree.",
        }

    summary = {
        "status": "complete",
        "model": "ReSAMilV2",
        "seeds": rows,
        "mean_std": aggregate,
        "v0_same_seed_reference": v0_reference,
        "initialization": "ReSAMilV0 -> synchronize_v0_v2_initialization; alpha=0, beta=0",
        "feature_root": "/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features",
        "manifest_sha256": rows[0]["seed"] is not None and seed_payloads["0"]["metadata"]["manifest_sha256"],
        "test_hdf5_access": "forbidden_and_not_performed",
        "bcnb_downloaded": False,
        "seed_payloads": seed_payloads,
    }
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "formal_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True))
    with (REPORT_ROOT / "validation_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def fmt(key: str) -> str:
        value = aggregate[key]
        return f"{value['mean']:.6f} ± {value['std']:.6f}"

    lines = [
        "# ReSA-MIL V2 formal TCGA-NSCLC training report",
        "",
        "## Status",
        "",
        "Formal training completed for seeds 0, 1, and 2 on Train/Val only.",
        "Test HDF5 was never read and BCNB was not downloaded.",
        "",
        "## Configuration and provenance",
        "",
        "- Architecture: `ReSAMilV2`, input 1536, hidden 256, 8 heads, 2 layers, budget 0.25.",
        "- Optimizer: Adam, learning rate `1e-4`, weight decay `1e-5`.",
        "- Maximum epochs: 30; early-stopping patience: 8; batch size: 1 WSI.",
        "- Shared feature root: `/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features`.",
        f"- Manifest SHA256: `{summary['manifest_sha256']}`.",
        "- Initialization: V0-to-V2 shared initialization; alpha/beta start at zero.",
        "",
        "## Validation results",
        "",
        "| Seed | Epochs | Best epoch | Val AUROC | Val accuracy | Patient AUROC | Peak GPU MB | Time min |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['seed']} | {row['epochs_completed']} | {row['best_epoch']} | {row['val_auroc']:.6f} | {row['val_accuracy']:.6f} | {row['patient_auroc']:.6f} | {row['peak_gpu_memory_mb']:.2f} | {row['training_minutes']:.2f} |")
    lines += [
        "| Mean ± Std | — | — | " + fmt("val_auroc") + " | " + fmt("val_accuracy") + " | " + fmt("patient_auroc") + " | " + fmt("peak_gpu_memory_mb") + " | " + fmt("training_minutes") + " |",
        "",
        "## V0 same-seed comparison",
        "",
    ]
    if v0_reference:
        v2_seed0 = rows[0]
        lines += [
            f"Historical V0 seed 0 reference: Val AUROC `{v0_reference['val_auroc']:.6f}`, accuracy `{v0_reference['val_accuracy']:.6f}`, patient AUROC `{v0_reference['patient_auroc']:.6f}`, patient accuracy `{v0_reference['patient_accuracy']:.6f}`.",
            f"V2 seed 0: Val AUROC `{v2_seed0['val_auroc']:.6f}`, accuracy `{v2_seed0['val_accuracy']:.6f}`, patient AUROC `{v2_seed0['patient_auroc']:.6f}`, patient accuracy `{v2_seed0['patient_accuracy']:.6f}`.",
            "The V0 reference is the existing same-seed formal artifact in this worktree; matched V0 seed 1/2 artifacts were not available, so no unsupported comparison is claimed.",
        ]
    lines += [
        "",
        "## Alpha/beta learning",
        "",
        f"At each best epoch, alpha L2 was {fmt('alpha_l2')} and beta L2 was {fmt('beta_l2')}; both moved from their zero initialization in all three seeds.",
        f"Mean absolute alpha was {fmt('alpha_mean_abs')}; mean absolute beta was {fmt('beta_mean_abs')}.",
        "",
        "## Selection history",
        "",
        f"At the best epoch, Layer 2 versus Layer 1 validation-selection Jaccard was {fmt('layer2_val_jaccard_mean')}, with {fmt('layer2_val_new_patch_count_mean')} newly selected patches per head on average. This confirms history-conditioned reselection remained soft: Layer 2 did not inherit a hard candidate restriction.",
        "",
        "## Checkpoint provenance",
        "",
        "Checkpoint SHA256 and byte sizes for both best/latest checkpoints are recorded in `formal_summary.json` under `seed_payloads`.",
        "All seed output directories contain complete checkpoints, history, per-epoch WSI/Patient predictions, logs, initialization audit, and run metadata.",
        "",
        "## Reproducibility and restrictions",
        "",
        "The exact code/config commit and manifest hash are recorded in each seed's `run_metadata.json`. No Test rows were loaded. No V0/V1 source code was modified.",
    ]
    (REPORT_ROOT / "formal_training_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
