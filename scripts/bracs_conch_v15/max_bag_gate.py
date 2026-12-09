"""Run one full maximum-bag forward/backward/checkpoint gate for BRACS."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from scripts.revisitable_sparse_attention.baselines.train import _loader as baseline_loader
from src.models.revisitable_sparse_attention.baselines.models import build_baseline
from scripts.revisitable_sparse_attention.v0.train_pilot import _make_model as make_v0
from scripts.revisitable_sparse_attention.v1.train import _make_model as make_v1
from scripts.revisitable_sparse_attention.v2.train import _make_model as make_v2
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def model_for(cfg: dict, name: str):
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    cfg["model"]["name"] = {"resa_v1": "resa_v01_global_conditioned"}.get(name, name)
    if name in {"abmil", "clam_sb"}:
        return build_baseline(cfg)
    if name in {"dense_transformer", "resa_v0"}:
        return make_v0(cfg)
    if name == "resa_v1":
        return make_v1(cfg)
    if name == "resa_v2":
        return make_v2(cfg)[0]
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.project_root.resolve()
    config_path = resolve(root, args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = cfg["data"]
    feature_root = data.get("data_root", data.get("feature_root"))
    dataset = Uni2HHDF5Bags(resolve(root, data["manifest"]), resolve(root, feature_root), split="train", task=str(data["task"]), expected_feature_dim=int(cfg["model"]["input_dim"]))
    index = max(range(len(dataset)), key=lambda i: dataset.records[i].patch_count)
    sample = collate_uni2h([dataset[index]])
    model = model_for(cfg, args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"].get("weight_decay", 0.0)))
    x, mask, y = sample["features"].to(device), sample["mask"].to(device), sample["label"].to(device)
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    logits, loss, _ = model.compute_training_loss(y, x, mask)
    if not torch.isfinite(loss):
        raise FloatingPointError("maximum-bag loss is not finite")
    loss.backward()
    bad = [name for name, parameter in model.named_parameters() if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())]
    if bad:
        raise FloatingPointError(f"maximum-bag non-finite gradients: {bad[:8]}")
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    args.output = resolve(root, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg, "model_name": args.model, "seed": args.seed}, args.output.with_suffix(".pt"))
    restored = model_for(cfg, args.model).to(device)
    checkpoint = torch.load(args.output.with_suffix(".pt"), map_location=device, weights_only=False)
    restored.load_state_dict(checkpoint["model"], strict=True)
    restored.eval()
    with torch.no_grad():
        restored_logits = restored(x, mask)
    if not torch.isfinite(restored_logits).all():
        raise FloatingPointError("restored checkpoint logits are not finite")
    result = {"model": args.model, "slide_id": sample["slide_id"][0], "patches": int(x.shape[1]), "input_dim": int(x.shape[2]), "n_classes": int(cfg["model"]["n_classes"]), "logits_shape": list(logits.shape), "loss": float(loss.detach().cpu()), "all_finite": True, "checkpoint_smoke": "passed", "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None, "elapsed_seconds": time.perf_counter() - started, "split": "train", "test_hdf5_access": "forbidden_and_not_performed"}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
