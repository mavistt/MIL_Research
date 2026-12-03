from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_metrics(labels, probabilities, n_classes: int) -> dict:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    pred = p.argmax(axis=1)
    one_hot = np.eye(n_classes, dtype=float)[y]
    auprc_positive = None
    try:
        if n_classes == 2:
            auroc = float(roc_auc_score(y, p[:, 1]))
        else:
            auroc = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError:
        auroc = float("nan")
    try:
        auprc_positive = float(average_precision_score(y, p[:, 1])) if n_classes == 2 else None
        auprc = float(average_precision_score(one_hot, p, average="macro"))
    except ValueError:
        auprc = float("nan")
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=list(range(n_classes)), zero_division=0)
    return {
        "n": int(len(y)),
        "n_classes": int(n_classes),
        "auroc_macro_ovr": auroc,
        "auprc_macro_ovr": auprc,
        "auprc_positive_class_ap": auprc_positive,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "per_class": {
            str(index): {"precision": float(precision[index]), "recall": float(recall[index]), "f1": float(f1[index]), "support": int(support[index])}
            for index in range(n_classes)
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
    }


def save_json(value: dict, path: Path) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf-8")
