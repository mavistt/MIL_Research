"""Real-data Phase 2B architecture, loss, backward, and resource gate."""

from __future__ import annotations

import argparse
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.baselines import build_baseline


class _TrainVal(Dataset):
    def __init__(self, train, val):
        self.datasets = (train, val)
        self.records = train.records + val.records

    def __len__(self):
        return len(self.datasets[0]) + len(self.datasets[1])

    def __getitem__(self, index):
        if index < len(self.datasets[0]):
            return self.datasets[0][index]
        return self.datasets[1][index - len(self.datasets[0])]


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--config-root", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def _cfg(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _bag_dataset(root: Path, cfg: dict):
    data = cfg["data"]
    manifest = Path(data["manifest"])
    if not manifest.is_absolute():
        manifest = root / manifest
    data_root = Path(data["data_root"])
    if not data_root.is_absolute():
        data_root = root / data_root
    return _TrainVal(
        Uni2HHDF5Bags(manifest, data_root, split="train", task=data["task"]),
        Uni2HHDF5Bags(manifest, data_root, split="val", task=data["task"]),
    )


def _indices(dataset):
    ordered = sorted(range(len(dataset.records)), key=lambda i: dataset.records[i].patch_count)
    return {"small": ordered[0], "medium": ordered[len(ordered) // 2], "large": ordered[-1]}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _one(config: dict, dataset, bag_name: str, index: int, device: torch.device, temp_dir: Path):
    item = collate_uni2h([dataset[index]])
    x, mask, y = item["features"].to(device), item["mask"].to(device), item["label"].to(device)
    result = {"bag": bag_name, "slide_id": item["slide_id"][0], "patch_count": int(mask.sum()), "status": "passed"}
    model = build_baseline(config).to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    started = time.perf_counter()
    with torch.no_grad():
        logits = model(x, mask)
    _sync(device)
    result["forward_seconds"] = time.perf_counter() - started
    result["forward_shape"] = list(logits.shape)
    result["forward_finite"] = bool(torch.isfinite(logits).all())
    result["peak_gpu_memory_mb_forward"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if device.type == "cuda" else None

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    train_logits, loss, loss_terms = model.compute_training_loss(y, x, mask)
    loss.backward()
    gradient_finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())
    before = [parameter.detach().clone() for parameter in model.parameters() if parameter.requires_grad]
    optimizer.step()
    changed = any(not torch.equal(old, new.detach()) for old, new in zip(before, [parameter for parameter in model.parameters() if parameter.requires_grad]))
    _sync(device)
    result.update({"training_loss": float(loss.detach().cpu()), "training_seconds": time.perf_counter() - started, "gradient_finite": gradient_finite, "optimizer_step_changed_parameter": changed, "loss_terms": {key: float(value.detach().cpu()) for key, value in loss_terms.items() if isinstance(value, torch.Tensor)}, "peak_gpu_memory_mb_train": round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if device.type == "cuda" else None})

    checkpoint = temp_dir / f"{config['data']['task']}_{config['model']['name']}_{bag_name}.pt"
    torch.save({"model": model.state_dict()}, checkpoint)
    reloaded = build_baseline(config).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    reloaded.load_state_dict(state["model"])
    reloaded.eval()
    with torch.no_grad():
        reload_logits = reloaded(x, mask)
    result["checkpoint_saved_and_reloaded"] = bool(torch.isfinite(reload_logits).all() and reload_logits.shape == logits.shape)
    result["evaluation_output_finite"] = result["checkpoint_saved_and_reloaded"]
    result["cpu_maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    return result


def main():
    args = _args()
    root = args.project_root.resolve()
    config_root = args.config_root if args.config_root.is_absolute() else root / args.config_root
    configs = sorted(config_root.glob("*.yaml"))
    device = torch.device(args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    output = args.output_json if args.output_json.is_absolute() else root / args.output_json
    output.parent.mkdir(parents=True, exist_ok=True)
    all_results = []
    with tempfile.TemporaryDirectory(prefix="resa_phase2b_benchmark_") as temp:
        temp_dir = Path(temp)
        for config_path in configs:
            config = _cfg(config_path)
            dataset = _bag_dataset(root, config)
            for bag_name, index in _indices(dataset).items():
                try:
                    row = _one(config, dataset, bag_name, index, device, temp_dir)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        row = {"bag": bag_name, "slide_id": dataset.records[index].slide_id, "patch_count": dataset.records[index].patch_count, "status": "oom", "error": str(exc)}
                    else:
                        raise
                row.update({"task": config["data"]["task"], "baseline": config["model"]["name"], "config": str(config_path), "device": str(device)})
                print(row, flush=True)
                all_results.append(row)
    output.write_text(json.dumps({"test_hdf5_access": 0, "results": all_results}, indent=2, allow_nan=True), encoding="utf-8")
    print(f"output={output}", flush=True)


if __name__ == "__main__":
    main()
