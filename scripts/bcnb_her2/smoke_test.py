"""Real BCNB forward/backward/optimizer smoke test, including max bag."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from src.datasets.bcnb_her2 import BCNBConchCSVBags, collate_bcnb
from src.models.revisitable_sparse_attention.baselines import build_baseline
from scripts.bcnb_her2.train_resav0 import _make_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = args.project_root.resolve(); device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    manifest = root / "reports/datasets/bcnb_her2/bcnb_her2_conch_v1_manifest.csv"
    data_root = root / "data/bcnb_her2_conch_v1/loc_path_data"
    dataset = BCNBConchCSVBags(manifest, data_root, split="train")
    max_index = max(range(len(dataset)), key=lambda index: dataset.records[index].patch_count)
    sample = collate_bcnb([dataset[max_index]])
    result = {"device": str(device), "slide_id": sample["slide_id"][0], "patch_count": int(sample["mask"].sum()), "models": {}}
    configs = {
        "resa_v0": root / "configs/experiments/bcnb_her2/resa_v0.yaml",
        "abmil": root / "configs/experiments/bcnb_her2/abmil.yaml",
        "clam_sb": root / "configs/experiments/bcnb_her2/clam_sb.yaml",
    }
    x = sample["features"].to(device); mask = sample["mask"].to(device); y = sample["label"].to(device)
    for name, config_path in configs.items():
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        model = _make_model(cfg) if name == "resa_v0" else build_baseline(cfg)
        model = model.to(device); model.train(); optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model.compute_training_loss(y, x, mask)
        if not torch.isfinite(loss): raise FloatingPointError(f"Non-finite loss for {name}")
        loss.backward()
        bad_grad = any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        if bad_grad: raise FloatingPointError(f"Non-finite gradient for {name}")
        optimizer.step()
        result["models"][name] = {"loss": float(loss.detach().cpu()), "finite_gradient": True, "optimizer_step": True}
        del model, optimizer
        if device.type == "cuda": torch.cuda.empty_cache()
    if device.type == "cuda": result["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated(device) / 1024**2, 2)
    out = root / "reports/datasets/bcnb_her2/smoke_test.json"; out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
