from __future__ import annotations

import numpy as np

from scripts.revisitable_sparse_attention.baselines.metrics import classification_metrics


def test_binary_metrics_use_positive_class_probability():
    result = classification_metrics(
        [0, 1, 0, 1],
        np.asarray([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]]),
        2,
    )
    assert np.isfinite(result["auroc_macro_ovr"])
    assert np.isfinite(result["auprc_macro_ovr"])
    assert np.isfinite(result["auprc_positive_class_ap"])
    assert result["auroc_macro_ovr"] == 1.0
