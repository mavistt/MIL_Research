"""Run the isolated ReSA-MIL v0 synthetic and real-bag resource smoke test."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags
from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL, ReSAMilV0


def _pick_indices(datasets: list[Uni2HHDF5Bags]) -> list[tuple[Uni2HHDF5Bags, int]]:
    order = sorted(
        ((dataset.records[i].patch_count, dataset, i) for dataset in datasets for i in range(len(dataset))),
        key=lambda item: item[0],
    )
    by_split = {
        split: sorted((item for item in order if item[1].records[item[2]].split == split), key=lambda item: item[0])
        for split in ("train", "val")
    }
    candidates = [by_split["train"][0], order[len(order) // 2], by_split["val"][-1]]
    return list(dict.fromkeys((dataset, index) for _, dataset, index in candidates))


def _measure(model, features: torch.Tensor, device: torch.device, *, trace: bool) -> dict:
    model = model.to(device)
    model.train()
    x = features.to(device).unsqueeze(0).requires_grad_(True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    logits, traces = model(x, return_trace=True)
    loss = logits.square().mean()
    loss.backward()
    elapsed = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_allocated(device))
    else:
        peak = None
    trace_rows = []
    for layer, item in enumerate(traces):
        trace_rows.append(
            {
                "layer": layer,
                "qkv_projection_seconds": item.qkv_projection_seconds,
                "selection_seconds": item.selection_seconds,
                "attention_seconds": item.attention_seconds,
                "scatter_output_projection_seconds": item.scatter_output_projection_seconds,
                "selected_tokens_per_head": int(item.indices.shape[-1]),
            }
        )
    return {
        "status": "ok",
        "logits_shape": list(logits.shape),
        "total_forward_backward_seconds": elapsed,
        "peak_gpu_memory_bytes": peak,
        "trace": trace_rows,
        "gradients_finite": all(
            p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
        if args.device != "auto" else "cpu"
    )
    manifest = args.project_root / "reports/revisitable_sparse_attention/tcga_nsclc_patient_manifest.csv"
    data_root = args.project_root / "data/external/uni2h_features"
    datasets = [
        Uni2HHDF5Bags(manifest, data_root, split="train", task="NSCLC"),
        Uni2HHDF5Bags(manifest, data_root, split="val", task="NSCLC"),
    ]
    rows = []
    for dataset, index in _pick_indices(datasets):
        item = dataset[index]
        features = item["features"]
        row = {
            "slide_id": item["slide_id"],
            "split": item["split"],
            "patch_count": int(features.shape[0]),
            "device": str(device),
        }
        for name, model in [
            ("dense", DenseTransformerMIL()),
            ("resa_budget_0.10", ReSAMilV0(budget=0.10)),
            ("resa_budget_0.25", ReSAMilV0(budget=0.25)),
        ]:
            try:
                row[name] = _measure(model, features, device, trace=True)
            except RuntimeError as exc:
                row[name] = {"status": "runtime_error", "error": repr(exc)}
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"device": str(device), "bags": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

