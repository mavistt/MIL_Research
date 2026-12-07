"""CPU-first ReSA v0.1 integration smoke test.

The test intentionally reads only one Train and one Val WSI from the existing
NSCLC manifest. Test records are never instantiated or inspected.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.v1 import ReSAMilV01
from scripts.revisitable_sparse_attention.v1.train import _make_model, _resolve


def _finite_tensor(value: torch.Tensor) -> bool:
    return bool(torch.isfinite(value).all())


def _selector_gradients(model: torch.nn.Module) -> dict[str, dict[str, float | bool | None]]:
    rows: dict[str, dict[str, float | bool | None]] = {}
    for name, parameter in model.named_parameters():
        if not any(key in name for key in ("patch_interaction", "global_interaction", "interaction_scale")):
            continue
        gradient = parameter.grad
        rows[name] = {
            "grad_is_none": gradient is None,
            "grad_is_finite": gradient is not None and _finite_tensor(gradient),
            "grad_norm": None if gradient is None else float(torch.linalg.vector_norm(gradient.detach())),
            "grad_nonzero": gradient is not None and bool(torch.any(gradient.detach() != 0)),
        }
    return rows


def _record_forward(model: ReSAMilV01, sample: dict, device: torch.device, optimizer: torch.optim.Optimizer | None, do_step: bool) -> dict:
    x = sample["features"].to(device)
    mask = sample["mask"].to(device)
    y = sample["label"].to(device)
    model.train()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    logits, loss, _ = model.compute_training_loss(y, x, mask)
    if not (_finite_tensor(logits) and _finite_tensor(loss)):
        raise FloatingPointError("non-finite logits or loss")
    loss.backward()
    gradients = _selector_gradients(model)
    if not gradients or not all(row["grad_is_finite"] and row["grad_nonzero"] for row in gradients.values()):
        raise FloatingPointError(f"invalid V1 selector gradients: {gradients}")
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if any(key in name for key in ("patch_interaction", "global_interaction", "interaction_scale"))
    }
    if optimizer is not None and do_step:
        optimizer.step()
    changed = {
        name: float(torch.linalg.vector_norm(parameter.detach() - before[name]))
        for name, parameter in model.named_parameters()
        if name in before
    }
    model.eval()
    with torch.no_grad():
        eval_logits, traces = model(x, mask, return_trace=True)
    if not _finite_tensor(eval_logits):
        raise FloatingPointError("non-finite logits after optimizer/eval forward")
    layer_contract = []
    for trace in traces:
        indices = trace.indices
        layer_contract.append(
            {
                "indices_shape": list(indices.shape),
                "selected_per_head_including_cls": int(indices.shape[-1]),
                "cls_always_index_zero": bool(torch.all(indices[:, :, 0] == 0)),
                "indices_in_range": bool(int(indices.min()) >= 0 and int(indices.max()) < x.shape[1] + 1),
            }
        )
    return {
        "slide_id": sample["slide_id"][0],
        "patient_id": sample["patient_id"][0],
        "label": int(y[0]),
        "patches_used": int(x.shape[1]),
        "feature_dim": int(x.shape[2]),
        "coords_shape": list(sample["coords"].shape),
        "logits": [float(value) for value in eval_logits[0].cpu()],
        "loss_before_step": float(loss.detach().cpu()),
        "selector_gradients": gradients,
        "selector_parameter_change_norms": changed,
        "selector_parameters_changed": any(value > 0.0 for value in changed.values()),
        "layer_contract": layer_contract,
        "elapsed_seconds": time.perf_counter() - started,
    }


def _checkpoint_round_trip(model: ReSAMilV01, sample: dict, device: torch.device) -> dict:
    x = sample["features"].to(device)
    mask = sample["mask"].to(device)
    model.eval()
    with torch.no_grad():
        expected = model(x, mask)
    with tempfile.TemporaryDirectory(prefix="resa_v01_smoke_") as directory:
        checkpoint = Path(directory) / "checkpoint.pt"
        torch.save({"model": model.state_dict()}, checkpoint)
        clone = ReSAMilV01(
            input_dim=model.input_dim,
            n_classes=model.n_classes,
            hidden_dim=model.hidden_dim,
            heads=model.heads,
            layers=model.layers,
            budget=model.sparse_budget,
            selection_temperature=model.selection_temperature,
            interaction_init=model.interaction_init,
        ).to(device)
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        clone.load_state_dict(payload["model"], strict=True)
        clone.eval()
        with torch.no_grad():
            actual = clone(x, mask)
    error = float((expected - actual).abs().max().cpu())
    return {"strict_load": True, "max_logit_error": error, "logits_match": bool(torch.allclose(expected, actual, atol=1e-7, rtol=1e-7))}


def _make_sample(dataset: Uni2HHDF5Bags, index: int, max_patches: int) -> dict:
    item = dataset[index]
    item["features"] = item["features"][:max_patches].contiguous()
    item["coords"] = item["coords"][:max_patches].contiguous()
    return collate_uni2h([item])


def _run_real(root: Path, cfg: dict, max_patches: int, device: torch.device, seed: int) -> dict:
    data = cfg["data"]
    manifest = _resolve(root, data["manifest"])
    data_root = _resolve(root, data["data_root"])
    train = Uni2HHDF5Bags(manifest, data_root, split="train", task=str(data["task"]), expected_feature_dim=1536)
    val = Uni2HHDF5Bags(manifest, data_root, split="val", task=str(data["task"]), expected_feature_dim=1536)
    if not train.records or not val.records:
        raise ValueError("Train or Val selection is empty")
    train_sample = _make_sample(train, 0, max_patches)
    val_sample = _make_sample(val, 0, max_patches)
    torch.manual_seed(seed)
    model = _make_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
    train_result = _record_forward(model, train_sample, device, optimizer, do_step=True)
    val_result = _record_forward(model, val_sample, device, optimizer, do_step=False)
    checkpoint_result = _checkpoint_round_trip(model, val_sample, device)
    return {
        "mode": "real_nsclc",
        "manifest": str(manifest),
        "data_root": str(data_root),
        "train_manifest_records": len(train),
        "val_manifest_records": len(val),
        "train": train_result,
        "val": val_result,
        "checkpoint": checkpoint_result,
        "test_hdf5_access": "forbidden_and_not_performed",
    }


def _run_synthetic(cfg: dict, device: torch.device, seed: int) -> dict:
    torch.manual_seed(seed)
    model = ReSAMilV01(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, budget=0.25).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    sample = collate_uni2h([{
        "features": torch.randn(64, 1536),
        "coords": torch.zeros(64, 2, dtype=torch.int64),
        "label": torch.tensor(1),
        "task": "NSCLC",
        "cohort": "synthetic",
        "slide_id": "synthetic_train",
        "patient_id": "synthetic_patient",
        "split": "train",
    }])
    result = _record_forward(model, sample, device, optimizer, do_step=True)
    checkpoint_result = _checkpoint_round_trip(model, sample, device)
    return {"mode": "synthetic", "synthetic_config": {"input_dim": 1536, "hidden_dim": 256, "heads": 8, "layers": 2, "budget": 0.25}, "train": result, "checkpoint": checkpoint_result, "test_hdf5_access": "forbidden_and_not_performed"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-patches", type=int, default=512)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    root = args.project_root.resolve()
    cfg = yaml.safe_load(_resolve(root, args.config).read_text(encoding="utf-8"))
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cpu")
    try:
        result = _run_real(root, cfg, args.max_patches, device, args.seed)
    except Exception as error:
        result = {
            "real_nsclc_attempted": True,
            "real_nsclc_error": f"{type(error).__name__}: {error}",
            "fallback_reason": "Real NSCLC HDF5 integration smoke could not complete",
            "fallback": _run_synthetic(cfg, device, args.seed),
            "test_hdf5_access": "train_and_val_only; test_forbidden_and_not_performed",
        }
    output = _resolve(root, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
