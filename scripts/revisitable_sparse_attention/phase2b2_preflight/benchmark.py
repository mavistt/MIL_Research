"""Head-to-head Dense/ReSA benchmark on the complete largest Train bag.

Forward and forward+backward measurements intentionally do not request a
trace. Trace profiling is a separate single-run diagnostic at the end.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL, ReSAMilV0, synchronize_dense_resa_initialization


def _time_cuda(device, fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1000.0


def _stats(values):
    return {"median_seconds": statistics.median(values), "p90_seconds": float(np.percentile(values, 90)), "runs": values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    manifest = (root / args.manifest).resolve()
    data_root = (root / args.data_root).resolve()
    output = (root / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    records = pd.read_csv(manifest, usecols=["Slide ID", "Source path", "Split", "Patch count"])
    row = records.loc[records["Split"].eq("train")].loc[records.loc[records["Split"].eq("train"), "Patch count"].idxmax()]
    path = data_root / str(row["Source path"])
    with h5py.File(path, "r") as handle:
        features = np.asarray(handle["features"], dtype=np.float32)
    x = torch.from_numpy(features).unsqueeze(0)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    x = x.to(device)
    mask = torch.ones((1, x.shape[1]), dtype=torch.bool, device=device)
    label = torch.zeros((1,), dtype=torch.long, device=device)
    torch.manual_seed(0)
    dense = DenseTransformerMIL()
    models = {}
    for name, budget in (("dense", None), ("resa10", 0.10), ("resa25", 0.25)):
        if budget is None:
            models[name] = dense
        else:
            model = ReSAMilV0(budget=budget)
            synchronize_dense_resa_initialization(dense, model)
            models[name] = model
    results = {}
    for name, model in models.items():
        model.to(device).eval()
        if device.type != "cuda":
            raise RuntimeError("Phase 2B.2 benchmark requires CUDA for synchronized GPU timing")
        with torch.no_grad():
            for _ in range(args.warmup):
                model(x, mask)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            forward_times = [_time_cuda(device, lambda: model(x, mask)) for _ in range(args.runs)]
            peak_forward = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
        for _ in range(args.warmup):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask)
            F.cross_entropy(logits, label).backward()
            optimizer.step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        fb_times = []
        for _ in range(args.runs):
            optimizer.zero_grad(set_to_none=True)
            def step():
                logits = model(x, mask)
                F.cross_entropy(logits, label).backward()
                optimizer.step()
            fb_times.append(_time_cuda(device, step))
        torch.cuda.synchronize(device)
        peak_fb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        model.eval()
        with torch.no_grad():
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            traced_logits, traces = model(x, mask, return_trace=True)
            torch.cuda.synchronize(device)
            trace_elapsed = time.perf_counter() - started
        stage = {}
        if traces:
            stage = {"qkv_projection_seconds": sum(t.qkv_projection_seconds for t in traces), "selection_seconds": sum(t.selection_seconds for t in traces), "attention_seconds": sum(t.attention_seconds for t in traces), "scatter_output_projection_seconds": sum(t.scatter_output_projection_seconds for t in traces), "selected_token_counts": [[int(index.shape[-1]) for index in trace.indices] for trace in traces]}
        results[name] = {"forward": _stats(forward_times), "forward_backward": _stats(fb_times), "peak_forward_memory_mb": peak_forward, "peak_forward_backward_memory_mb": peak_fb, "trace_profile": {"wall_seconds": trace_elapsed, **stage}, "logits_shape": list(traced_logits.shape)}
        del optimizer
        torch.cuda.empty_cache()
    payload = {"status": "PASS", "device": str(device), "gpu_name": torch.cuda.get_device_name(device), "input_slide_id": row["Slide ID"], "patch_count": int(row["Patch count"]), "warmup_runs": args.warmup, "measurement_runs": args.runs, "same_input": True, "matched_backbone_initialization": True, "trace_separate_from_end_to_end": True, "test_hdf5_access": False, "results": results}
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
