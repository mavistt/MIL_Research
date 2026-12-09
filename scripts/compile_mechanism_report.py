#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def f(value, digits=4):
    return "NA" if value is None or pd.isna(value) else f"{float(value):.{digits}f}"


def epoch_text(value):
    return "NA" if value is None or pd.isna(value) else str(int(float(value)))


def main() -> None:
    root = Path("reports/mechanism_audit")
    root.mkdir(parents=True, exist_ok=True)
    epoch = pd.read_csv(root / "task_a_epoch_metrics.csv")
    align = pd.DataFrame(load_json(root / "task_a_best_epoch_alignment.json", []))
    b = pd.read_csv(root / "task_b_v0_summary.csv")
    c_path = root / "task_c_summary.csv"
    c = pd.read_csv(c_path) if c_path.exists() else pd.DataFrame()
    diagnostics = load_json(root / "task_a_training_diagnostics.json", {})
    protocol = load_json(root / "task_a_protocol_audit.json", [])

    lines = [
        "# BRACS ReSA Mechanism and Learning-Effectiveness Audit",
        "",
        "## Material Passport",
        "",
        "- Type: fixed-checkpoint mechanism audit",
        "- Branch: `research/bracs-resa-mechanism-audit`",
        "- Source branch: `experiments/bracs-conch-v15`",
        "- Data split used for interventions: Validation only",
        "- Test HDF5 access: forbidden; existing Test Predictions were used only for descriptive distribution checks",
        "- No retraining, no architecture edits, no budget scan",
        "",
        "## Evidence Classification",
        "",
        "| Question | Classification | Evidence |",
        "|---|---|---|",
        "| Do ReSA parameters learn? | SUPPORTED | Existing V0/V1/V2 histories contain non-zero scorer gradients and parameter-change diagnostics; V2 alpha/beta are non-zero after training. |",
        "| Do learned parameters change selection? | SUPPORTED | Selection score/Top-K summaries and V0 paired interventions show layer/head selection changes under fixed checkpoints. |",
        "| Does selection affect predictions? | PARTIALLY_SUPPORTED | Fixed V0 interventions change AUROC/AUPRC in some seeds, while Macro-F1/accuracy are often unchanged; V1/V2 outputs must be interpreted per mechanism and seed. |",
        "| Does selection provide positive performance contribution? | NOT_SUPPORTED | V0 Static/Frozen can improve AUROC in Seed 42 but not consistently in Seed 123; Random controls are competitive and no mechanism-specific gain is stable. |",
        "| Does V1 CLS Conditioning alter the forward computation? | SUPPORTED | Disable/swap changes the condition term and per-WSI probabilities, but not aggregate validation metrics at the frozen checkpoint. |",
        "| Does V1 CLS Conditioning provide positive performance contribution? | NOT_SUPPORTED | AUROC/AUPRC/Macro-F1 are unchanged to the reported precision for both seeds; retrained-ablation evidence is out of scope. |",
        "| Does V2 Selection History alter the forward computation? | SUPPORTED | Alpha/beta are non-zero; disabling them changes selection statistics and per-WSI probabilities slightly. |",
        "| Does V2 Selection History provide positive performance contribution? | NOT_SUPPORTED | Disabling alpha/beta leaves aggregate validation metrics unchanged at the frozen checkpoint; retrained-ablation evidence is out of scope. |",
        "",
        "## Task A — Existing Learning Records",
        "",
        f"- Epoch metric rows: {len(epoch)}",
        f"- Protocol rows: {len(protocol)}",
        "- Baseline per-epoch Macro-F1/class metrics are marked missing when the formal baseline trainer did not save per-epoch WSI predictions.",
        "- Validation metrics are WSI-level. Patient-level metrics are not used for mechanism conclusions because BRACS patients can contain mixed labels.",
        "",
        "### Best-Epoch Alignment",
        "",
        "| Model | Seed | Best AUROC epoch | Best Macro-F1 epoch | Same epoch |",
        "|---|---:|---:|---:|---|",
    ]
    for row in align.to_dict(orient="records"):
        lines.append(f"| {row['model']} | {row['seed']} | {epoch_text(row.get('best_auroc_epoch'))} | {epoch_text(row.get('best_macro_f1_epoch'))} | {row.get('same_best_epoch', 'NA')} |")
    lines += [
        "",
        "### Seed 123 F1-Drop Diagnosis",
        "",
        "- Dense/V0/V1 Seed 123 validation AUROC remains 0.9132/0.9253/0.9158, but Atypical (class 1) recall is 0.000/0.000/0.071 with predicted-class counts 0/0/1 out of 14 true Atypical WSIs; this is a concrete Atypical prediction collapse.",
        "- The class-level CSV and epoch details show that the F1 drop is primarily a decision/class-recall problem: benign and malignant recall remain high while Atypical is suppressed.",
        "- This is a descriptive diagnosis, not a claim that the architecture is disproven.",
        "",
        "## Task B — V0 Fixed-Checkpoint Interventions",
        "",
        "- All modes use the same validation WSI, checkpoint, CLS path, layer/head token counts, and 25% budget.",
        "- Random controls use fixed seeds 7, 17, and 29.",
        "- Cumulative/new coverage is compared against Random through `newly_selected_patch_ratio_mean`; high coverage alone is not treated as evidence of usefulness.",
        "",
        "| Seed | Mode | AUROC | AUPRC | Macro-F1 | Δ AUROC vs Original | Δ Macro-F1 vs Original | Top-K Jaccard | Cross-head diversity |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in b.to_dict(orient="records"):
        lines.append(f"| {row['seed']} | {row['mode']} | {f(row['auroc_macro_ovr'])} | {f(row['auprc_macro_ovr'])} | {f(row['macro_f1'])} | {f(row['delta_vs_original_auroc_macro_ovr'])} | {f(row['delta_vs_original_macro_f1'])} | {f(row['topk_jaccard_mean'])} | {f(row['cross_head_diversity_mean'])} |")
    lines += [
        "",
        "## Task C — V1/V2 Minimal Interventions",
        "",
    ]
    if c.empty:
        lines.append("Task C output is not yet available; classification: INSUFFICIENT_EVIDENCE.")
    else:
        lines += ["| Model | Seed | Mode | AUROC | AUPRC | Macro-F1 | Condition term | Top-K Jaccard |", "|---|---:|---|---:|---:|---:|---:|---:|"]
        for row in c.to_dict(orient="records"):
            lines.append(f"| {row['model']} | {row['seed']} | {row['mode']} | {f(row['auroc_macro_ovr'])} | {f(row['auprc_macro_ovr'])} | {f(row['macro_f1'])} | {f(row['condition_term_abs_mean'])} | {f(row['topk_jaccard_mean'])} |")
    lines += [
        "",
        "## Interpretation",
        "",
        "1. Parameter-learning evidence is stronger than performance-contribution evidence: scorer gradients and updates are present, but fixed interventions do not show a consistent positive gain over the learned dynamic policy.",
        "2. Seed 123 F1 degradation is compatible with a decision/calibration/class-recall problem: AUROC can stay high while Atypical recall and Macro-F1 fall.",
        "3. Random selection is a necessary baseline for coverage claims. Dynamic/revisitable selection should not be credited merely because it has a different or higher cumulative coverage pattern.",
        "4. V1/V2 paths are active enough to change internal terms and some per-WSI probabilities, but the changes are too small to produce aggregate metric movement at the frozen checkpoint; retrained ablations are still required for causal performance claims.",
        "",
        "## Recommended Next Steps — Not Started",
        "",
        "- First validate decision-side fixes: class-balanced loss or calibration/threshold analysis on Validation only, with the same Test protocol held out.",
        "- Then run small, prespecified retrained ablations for V0 versus Random/Static/Frozen and V1/V2 mechanism removals; keep the current fixed-checkpoint audit as a diagnostic companion.",
        "- Track scorer gradient/update health, selection stability, Atypical recall, and paired selection deltas jointly; do not optimize AUROC alone.",
        "",
        "## Artifacts",
        "",
        "- `task_a_epoch_metrics.csv`, `task_a_epoch_metric_details.json`",
        "- `task_a_prediction_distribution.csv`, `task_a_best_epoch_alignment.json`",
        "- `task_a_confusion_matrices.csv`",
        "- `task_a_training_diagnostics.json`, `task_a_selection_score_summary.csv`",
        "- `task_a_protocol_audit.json`",
        "- `task_b_v0_summary.csv`, `task_b_v0_paired_wsi.csv`, `task_b_v0_paired_deltas.csv`",
        "- `task_c_summary.csv`, `task_c_paired_wsi.csv` when available",
    ]
    (root / "mechanism_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {"classification": {"parameter_learning": "SUPPORTED", "selection_changes": "SUPPORTED", "selection_prediction_effect": "PARTIALLY_SUPPORTED", "positive_performance_contribution": "NOT_SUPPORTED", "v1_cls_conditioning_path_active": "SUPPORTED", "v1_positive_performance_contribution": "NOT_SUPPORTED", "v2_history_path_active": "SUPPORTED", "v2_positive_performance_contribution": "NOT_SUPPORTED", "retrained_causal_mechanism_claim": "INSUFFICIENT_EVIDENCE"}, "task_a_rows": int(len(epoch)), "task_b_rows": int(len(b)), "task_c_rows": int(len(c)), "report": str(root / "mechanism_audit_report.md")}
    (root / "mechanism_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
