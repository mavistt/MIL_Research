"""Audit ReSA scorer gradients and one-step parameter changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.models.revisitable_sparse_attention.v0 import ReSAMilV0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(20261203)
    model = ReSAMilV0(input_dim=32, n_classes=2, hidden_dim=32, heads=4, layers=3, budget=0.25)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    before = [block.attn.scorer.weight.detach().clone() for block in model.blocks]
    x = torch.randn(1, 41, 32)
    y = torch.tensor([1])
    logits, loss, _ = model.compute_training_loss(y, x, torch.ones(1, 41, dtype=torch.bool))
    loss.backward()
    layers = []
    for layer, block in enumerate(model.blocks):
        weight_grad = block.attn.scorer.weight.grad
        bias_grad = block.attn.scorer.bias.grad
        layers.append(
            {
                "layer": layer,
                "weight_grad_is_none": weight_grad is None,
                "bias_grad_is_none": bias_grad is None,
                "weight_grad_finite": bool(torch.isfinite(weight_grad).all()),
                "bias_grad_finite": bool(torch.isfinite(bias_grad).all()),
                "weight_grad_norm": float(torch.linalg.vector_norm(weight_grad)),
                "bias_grad_norm": float(torch.linalg.vector_norm(bias_grad)),
                "head_weight_grad_norms": [float(torch.linalg.vector_norm(row)) for row in weight_grad],
            }
        )
    optimizer.step()
    for layer, block in enumerate(model.blocks):
        layers[layer]["weight_parameter_change_norm"] = float(torch.linalg.vector_norm(block.attn.scorer.weight.detach() - before[layer]))
        layers[layer]["weight_parameter_changed"] = bool(not torch.equal(block.attn.scorer.weight.detach(), before[layer]))
    result = {
        "model_config": model.parameter_config(),
        "input_shape": list(x.shape),
        "loss": float(loss.detach()),
        "logits_finite": bool(torch.isfinite(logits).all()),
        "layers": layers,
        "selection_forward": "hard_topk_deterministic",
        "selection_backward": "straight_through_softmax_surrogate",
        "interpretation": "The hard selected set is discrete; scorer gradients use a straight-through surrogate and therefore train the score function without changing the hard forward selection rule.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

