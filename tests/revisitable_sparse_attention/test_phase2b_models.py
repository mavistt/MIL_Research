from __future__ import annotations

import pytest
import torch

from src.models.revisitable_sparse_attention.baselines import build_baseline


def _config(name: str, n_classes: int) -> dict:
    return {"model": {"name": name, "input_dim": 1536, "n_classes": n_classes, "att_dim": 32, "dropout": 0.0, "model_size": "small", "gated": True, "k_sample": 4, "bag_weight": 0.7, "nonlinear": True, "passing_v": False}}


@pytest.mark.parametrize("name", ["mean_pooling", "abmil", "gated_abmil", "clam_sb", "dsmil", "transmil"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_phase2b_forward_and_training_loss(name: str, n_classes: int):
    torch.manual_seed(7)
    model = build_baseline(_config(name, n_classes))
    model.train()
    x = torch.randn(1, 12, 1536)
    mask = torch.ones(1, 12, dtype=torch.bool)
    y = torch.tensor([1 if n_classes == 2 else 2])
    logits, loss, details = model.compute_training_loss(y, x, mask)
    assert tuple(logits.shape) == (1, n_classes)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert all(torch.isfinite(value).all() for value in details.values() if isinstance(value, torch.Tensor))
    loss.backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.requires_grad)
