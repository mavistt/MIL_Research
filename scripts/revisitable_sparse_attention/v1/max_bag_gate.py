"""Run a real maximum Train-bag forward/backward/step gate for v0.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from scripts.revisitable_sparse_attention.v0.train_pilot import _seed
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from .train import _device, _make_model, _resolve, _selector_parameters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = args.project_root.resolve()
    cfg = yaml.safe_load(_resolve(root, args.config).read_text(encoding="utf-8"))
    _seed(args.seed)
    device = _device(args.device)
    data = cfg["data"]
    dataset = Uni2HHDF5Bags(
        _resolve(root, data["manifest"]),
        _resolve(root, data["data_root"]),
        split="train",
        task=str(data["task"]),
        expected_feature_dim=int(cfg["model"]["input_dim"]),
    )
    max_index = max(range(len(dataset)), key=lambda index: dataset.records[index].patch_count)
    sample = collate_uni2h([dataset[max_index]])
    model = _make_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"].get("weight_decay", 0.0)))
    x = sample["features"].to(device)
    mask = sample["mask"].to(device)
    y = sample["label"].to(device)
    before = {name: parameter.detach().clone() for name, parameter in _selector_parameters(model)}
    optimizer.zero_grad(set_to_none=True)
    logits, loss, _ = model.compute_training_loss(y, x, mask)
    if not torch.isfinite(loss):
        raise FloatingPointError("maximum-bag loss is not finite")
    loss.backward()
    bad = [name for name, parameter in model.named_parameters() if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())]
    if bad:
        raise FloatingPointError(f"maximum-bag non-finite gradients: {bad[:8]}")
    selector_gradients = {
        name: None if parameter.grad is None else float(torch.linalg.vector_norm(parameter.grad.detach()))
        for name, parameter in _selector_parameters(model)
    }
    optimizer.step()
    changes = {
        name: float(torch.linalg.vector_norm(parameter.detach() - before[name]))
        for name, parameter in _selector_parameters(model)
    }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result = {
        "slide_id": sample["slide_id"][0],
        "patches": int(x.shape[1]),
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "all_finite": True,
        "selector_gradient_norms": selector_gradients,
        "selector_parameter_change_norms": changes,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None,
        "split": "train",
        "test_hdf5_access": "forbidden_and_not_performed",
    }
    output = _resolve(root, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

