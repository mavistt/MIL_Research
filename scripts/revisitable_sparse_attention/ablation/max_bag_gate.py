from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags
from src.models.revisitable_sparse_attention.ablation.core import build_model


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = args.project_root.resolve()
    device = torch.device(args.device)
    cfg_dir = resolve(root, args.config_dir)
    configs = sorted(cfg_dir.glob("nsclc_m*.yaml"))
    base = yaml.safe_load((cfg_dir / "nsclc_m2_frozen_scorer.yaml").read_text())
    dataset = Uni2HHDF5Bags(resolve(root, base["data"]["manifest"]), resolve(root, base["data"]["data_root"]), split="train", task="NSCLC", expected_feature_dim=1536)
    index = max(range(len(dataset)), key=lambda i: dataset.records[i].patch_count)
    batch = dataset[index]
    x = batch["features"].unsqueeze(0).to(device)
    mask = torch.ones(1, x.shape[1], dtype=torch.bool, device=device)
    y = batch["label"].reshape(1).to(device)
    results = {}
    for config_path in configs:
        cfg = yaml.safe_load(config_path.read_text())
        model = build_model(cfg).to(device)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-5)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        logits, loss, _ = model.compute_training_loss(y, x, mask, context={"seed": 0, "slide_ids": [batch["slide_id"]]})
        loss.backward()
        finite_gradients = all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        optimizer.step()
        updates = {name: float(torch.linalg.vector_norm(parameter.detach() - before[name])) for name, parameter in model.named_parameters() if parameter.requires_grad}
        scorer = []
        for layer, block in enumerate(model.blocks):
            grad = block.attn.scorer.weight.grad
            scorer.append({"layer": layer, "requires_grad": bool(block.attn.scorer.weight.requires_grad), "grad_is_none": grad is None, "grad_norm": None if grad is None else float(torch.linalg.vector_norm(grad)), "parameter_update_norm": updates.get(f"blocks.{layer}.attn.scorer.weight")})
        results[config_path.name] = {"slide_id": batch["slide_id"], "patch_count": int(x.shape[1]), "logits_shape": list(logits.shape), "loss": float(loss.detach().cpu()), "finite_loss": bool(torch.isfinite(loss)), "finite_gradients": bool(finite_gradients), "parameter_updates": {k: v for k, v in updates.items() if v > 0}, "scorer": scorer, "peak_gpu_memory_mb": None if device.type != "cuda" else round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)}
        del model, optimizer, logits, loss
    output = resolve(root, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"device": str(device), "n_models": len(results), "results": results}, indent=2, allow_nan=True), encoding="utf-8")


if __name__ == "__main__":
    main()
