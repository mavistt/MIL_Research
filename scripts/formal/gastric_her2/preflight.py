#!/usr/bin/env python3
"""Process-isolated real-bag GPU preflight for the formal Gastric HER2 run."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.revisitable_sparse_attention.hybrid import HybridRevisitableMIL
from src.models.revisitable_sparse_attention.v0.models import DenseTransformerMIL, ReSAMilV0

VARIANTS = ("a1_linear_hybrid", "a2_cls_attention_topk", "a3_cls_attention_hybrid", "a4_random", "dense", "v0_reference")


def _variant_model(name: str):
    common = dict(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, budget=0.25, dropout=0.0, selection_seed=20261210)
    if name == "dense":
        return DenseTransformerMIL(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, dropout=0.0)
    if name == "v0_reference":
        return ReSAMilV0(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, dropout=0.0, budget=0.25)
    if name == "a1_linear_hybrid":
        return HybridRevisitableMIL(**common, scorer_mode="linear", selection_mode="hybrid", hybrid_learned_fraction=0.5)
    if name == "a2_cls_attention_topk":
        return HybridRevisitableMIL(**common, scorer_mode="cls_attention", selection_mode="topk")
    if name == "a3_cls_attention_hybrid":
        return HybridRevisitableMIL(**common, scorer_mode="cls_attention", selection_mode="hybrid", hybrid_learned_fraction=0.5)
    if name == "a4_random":
        return HybridRevisitableMIL(**common, scorer_mode="random", selection_mode="random")
    raise ValueError(name)


def _is_hybrid(model) -> bool:
    return isinstance(model, HybridRevisitableMIL)


def _forward(model, x, mask, slide_id: str, return_trace: bool):
    if _is_hybrid(model):
        return model(x, mask, return_trace=return_trace, profile=False, slide_ids=slide_id)
    return model(x, mask, return_trace=return_trace)


def _trace_summary(name: str, result, sequence_length: int) -> dict[str, object]:
    traces = result[1] if isinstance(result, tuple) else []
    if not isinstance(traces, list):
        traces = [traces]
    attention_shapes = []
    q_shapes = []
    k_shapes = []
    v_shapes = []
    selected = []
    for trace in traces:
        if hasattr(trace, "attention_shape"):
            attention_shapes.append(list(trace.attention_shape))
            q_shapes.append(list(trace.selected_q_shape))
            k_shapes.append(list(trace.selected_k_shape))
            v_shapes.append(list(trace.selected_v_shape))
            selected.append(int(trace.selected_patch_count))
        elif hasattr(trace, "indices"):
            count = int(trace.indices.shape[-1])
            attention_shapes.append([int(trace.indices.shape[0]), int(trace.indices.shape[1]), count, count])
            q_shapes.append([int(trace.indices.shape[0]), int(trace.indices.shape[1]), sequence_length if name == "dense" else count, 32])
            k_shapes.append(q_shapes[-1])
            v_shapes.append(q_shapes[-1])
            selected.append(sequence_length - 1 if name == "dense" else count - 1)
    return {"attention_shapes": attention_shapes, "q_shapes": q_shapes, "k_shapes": k_shapes, "v_shapes": v_shapes, "selected_patch_counts": selected, "trace_profile_enabled": any(getattr(t, "profiling_enabled", False) for t in traces)}


def _worker(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device(args.device)
    torch.manual_seed(20261210)
    torch.cuda.set_device(device)
    feature = torch.load(args.feature, map_location="cpu", weights_only=True)
    if isinstance(feature, dict):
        feature = next(value for value in feature.values() if isinstance(value, torch.Tensor))
    if feature.ndim != 2 or feature.shape[1] != 1536:
        raise ValueError(f"unexpected feature shape={tuple(feature.shape)}")
    x = feature.float().unsqueeze(0).to(device)
    mask = torch.ones(1, x.shape[1], dtype=torch.bool, device=device)
    model = _variant_model(args.variant).to(device)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for _ in range(args.warmup):
            with torch.no_grad():
                _forward(model, x, mask, args.slide_id, return_trace=False)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        forward_times = []
        trace_result = None
        for _ in range(args.runs):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.no_grad():
                _forward(model, x, mask, args.slide_id, return_trace=False)
            torch.cuda.synchronize(device)
            forward_times.append((time.perf_counter() - started) * 1000.0)
        with torch.no_grad():
            trace_result = _forward(model, x, mask, args.slide_id, return_trace=True)
        summary = _trace_summary(args.variant, trace_result, x.shape[1])
        del trace_result
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        output = _forward(model, x, mask, args.slide_id, return_trace=False)
        logits = output[0] if isinstance(output, tuple) else output
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([int(args.label)], device=device))
        loss.backward()
        torch.cuda.synchronize(device)
        training_ms = (time.perf_counter() - started) * 1000.0
        allocated = round(torch.cuda.max_memory_allocated(device) / 2**20, 3)
        reserved = round(torch.cuda.max_memory_reserved(device) / 2**20, 3)
        summary.update({"variant": args.variant, "slide_id": args.slide_id, "patch_count": int(feature.shape[0]), "device": str(device), "gpu_model": torch.cuda.get_device_name(device), "forward_mean_ms": statistics.mean(forward_times), "forward_p95_ms": sorted(forward_times)[max(0, int(len(forward_times) * 0.95) - 1)], "training_forward_backward_ms": training_ms, "peak_allocated_mb_training": allocated, "peak_reserved_mb_training": reserved, "status": "ok"})
        return summary
    except RuntimeError as exc:
        return {"variant": args.variant, "slide_id": args.slide_id, "patch_count": int(feature.shape[0]), "device": str(device), "gpu_model": torch.cuda.get_device_name(device), "status": "oom" if "out of memory" in str(exc).lower() else "runtime_error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        del model, x, feature
        gc.collect()
        torch.cuda.empty_cache()


def _parent(args: argparse.Namespace) -> None:
    manifest_rows = list(csv.DictReader(args.manifest.open(encoding="utf-8")))
    by_patch = {}
    for row in manifest_rows:
        by_patch[int(row["Patch Count"])] = row
    counts = sorted(by_patch)
    p95_count = counts[max(0, int(len(counts) * 0.95) - 1)]
    chosen = [by_patch[p95_count], by_patch[counts[-1]]]
    variants = args.variants.split(",")
    rows = []
    for variant in variants:
        for row in chosen:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--variant", variant, "--feature", str(args.data_root / row["Feature Relative Path"]), "--slide-id", row["Slide ID"], "--label", row["Numeric label"], "--device", args.device, "--warmup", str(args.warmup), "--runs", str(args.runs)]
            completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")})
            if completed.returncode != 0:
                rows.append({"variant": variant, "slide_id": row["Slide ID"], "patch_count": row["Patch Count"], "status": "worker_failed", "error": completed.stderr[-2000:]})
            else:
                rows.append(json.loads(completed.stdout.strip().splitlines()[-1]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"p95_patch_count": p95_count, "max_patch_count": counts[-1], "rows": rows, "no_truncation": True, "budget": 0.25, "layers": 2, "heads": 8}, indent=2), encoding="utf-8")
    print(json.dumps({"p95_patch_count": p95_count, "max_patch_count": counts[-1], "rows": len(rows), "output": str(args.output)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant")
    # Parent mode needs these paths; worker mode receives only one feature.
    # Keep them optional at argparse level so process-isolated workers can run.
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variants", default="a1_linear_hybrid,a2_cls_attention_topk,a3_cls_attention_hybrid,a4_random")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--feature", type=Path)
    parser.add_argument("--slide-id", default="")
    parser.add_argument("--label", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(_worker(args)))
    else:
        if args.manifest is None or args.data_root is None or args.output is None:
            parser.error("parent mode requires --manifest, --data-root, and --output")
        _parent(args)


if __name__ == "__main__":
    main()
