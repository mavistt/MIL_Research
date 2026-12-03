"""Measure ReSA-MIL v0 on deterministic synthetic bags only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL, ReSAMilV0


def measure(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> dict:
    model = model.to(device).train()
    x = x.to(device).requires_grad_(True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    logits, traces = model(x, return_trace=True)
    loss = logits.square().mean()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total = time.perf_counter() - started
    result = {
        "status": "ok",
        "logits_shape": list(logits.shape),
        "total_forward_backward_seconds": total,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "gradients_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
        "layers": [
            {
                "selection_seconds": trace.selection_seconds,
                "attention_seconds": trace.attention_seconds,
                "scatter_seconds": trace.scatter_seconds,
                "selected_tokens_per_head": int(trace.indices.shape[-1]),
            }
            for trace in traces
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(1234)
    rows = []
    for patch_count in (32, 128, 512):
        x = torch.randn(1, patch_count, 1536)
        for name, model in [
            ("dense", DenseTransformerMIL()),
            ("resa_budget_0.10", ReSAMilV0(budget=0.10)),
            ("resa_budget_0.25", ReSAMilV0(budget=0.25)),
            ("resa_budget_1.00", ReSAMilV0(budget=1.00)),
        ]:
            rows.append({"patch_count": patch_count, "model": name, **measure(model, x, device)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"device": str(device), "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

