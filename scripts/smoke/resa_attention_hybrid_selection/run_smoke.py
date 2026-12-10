"""Isolated CPU/GPU smoke benchmark for ReSA attention-hybrid selection.

This file is intentionally outside the formal training entrypoints. It only
uses synthetic tensors, never loads a dataset, and records skipped cases
instead of truncating a requested bag length.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.revisitable_sparse_attention.hybrid import AttentionDerivedHybridSparseAttention
from src.models.revisitable_sparse_attention.v0.attention import DenseSelfAttention, RevisitableSparseAttention


def _make(name: str, dim: int, heads: int):
    common = dict(dim=dim, heads=heads, budget=0.25, dropout=0.0, selection_seed=20261210)
    if name == "dense":
        return DenseSelfAttention(dim, heads, dropout=0.0)
    if name == "v0_reference":
        return RevisitableSparseAttention(dim, heads, budget=0.25, dropout=0.0)
    if name == "a2_cls_attention_topk":
        return AttentionDerivedHybridSparseAttention(**common, scorer_mode="cls_attention", selection_mode="topk")
    if name == "a3_cls_attention_hybrid":
        return AttentionDerivedHybridSparseAttention(**common, scorer_mode="cls_attention", selection_mode="hybrid", hybrid_learned_fraction=0.5)
    raise ValueError(name)


def _memory(device: torch.device):
    if device.type != "cuda":
        return None, None
    return (
        round(torch.cuda.max_memory_allocated(device) / 2**20, 3),
        round(torch.cuda.max_memory_reserved(device) / 2**20, 3),
    )


def _trace(name: str, trace, length: int):
    if name == "dense":
        return {
            "attention_shape": str(tuple(trace.indices.shape[:2]) + (length, length)),
            "materialized": True,
            "selected": length,
            "learned": length,
            "random": 0,
        }
    if name == "v0_reference":
        selected = int(trace.indices.shape[-1])
        return {
            "attention_shape": str((trace.indices.shape[0], trace.indices.shape[1], selected, selected)),
            "materialized": False,
            "selected": selected - 1,
            "learned": selected - 1,
            "random": 0,
        }
    return {
        "attention_shape": str(tuple(trace.attention_shape)),
        "materialized": trace.full_attention_matrix_materialized,
        "selected": trace.selected_patch_count,
        "learned": trace.learned_patch_count,
        "random": trace.random_patch_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lengths", default="1000,4000,8000,16000")
    parser.add_argument("--dense-max-length", type=int, default=4000)
    parser.add_argument("--sparse-max-length", type=int, default=16000)
    parser.add_argument("--training-max-length", type=int, default=1000)
    args = parser.parse_args()
    device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lengths = [int(value) for value in args.lengths.split(",") if value]
    variants = ["dense", "v0_reference", "a2_cls_attention_topk", "a3_cls_attention_hybrid"]
    benchmark_rows = []
    selection_rows = []
    for length in lengths:
        x = torch.randn(1, length, 256, device=device)
        for name in variants:
            limit = args.dense_max_length if name == "dense" else args.sparse_max_length
            if length > limit:
                benchmark_rows.append({"variant": name, "device": str(device), "bag_length": length, "status": "skipped_cpu_or_resource_guard", "forward_seconds": "NA", "forward_backward_seconds": "NA", "peak_allocated_mb": "NA", "peak_reserved_mb": "NA", "training_peak_allocated_mb": "NA", "training_peak_reserved_mb": "NA", "attention_shape": "NA", "full_attention_matrix_materialized": "NA", "selected_patch_count": "NA"})
                continue
            module = _make(name, 256, 8).to(device).eval()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.no_grad():
                _, trace = module(x, return_trace=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            meta = _trace(name, trace, length)
            allocated, reserved = _memory(device)
            benchmark_rows.append({"variant": name, "device": str(device), "bag_length": length, "status": "ok", "forward_seconds": elapsed, "forward_backward_seconds": "", "peak_allocated_mb": allocated, "peak_reserved_mb": reserved, "attention_shape": meta["attention_shape"], "full_attention_matrix_materialized": meta["materialized"], "selected_patch_count": meta["selected"]})
            if name == "a3_cls_attention_hybrid":
                for head in range(8):
                    selected = trace.indices[0, head, 1:]
                    selection_rows.append({"variant": name, "bag_length": length, "head": head, "learned_count": trace.learned_patch_count, "random_count": trace.random_patch_count, "total_count": selected.numel(), "unique_count": selected.unique().numel(), "deterministic_eval": True})

            if length <= args.training_max_length:
                train_module = _make(name, 256, 8).to(device).train()
                train_x = x.detach().clone().requires_grad_(True)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                loss = train_module(train_x).square().mean()
                loss.backward()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                benchmark_rows[-1]["forward_backward_seconds"] = time.perf_counter() - started
                benchmark_rows[-1]["training_peak_allocated_mb"] = _memory(device)[0]
                benchmark_rows[-1]["training_peak_reserved_mb"] = _memory(device)[1]
            else:
                benchmark_rows[-1]["forward_backward_seconds"] = "skipped_training_guard"

    fields = ["variant", "device", "bag_length", "status", "forward_seconds", "forward_backward_seconds", "peak_allocated_mb", "peak_reserved_mb", "training_peak_allocated_mb", "training_peak_reserved_mb", "attention_shape", "full_attention_matrix_materialized", "selected_patch_count"]
    for row in benchmark_rows:
        for field in fields:
            row.setdefault(field, "NA")
    with (args.output_dir / "memory_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(benchmark_rows)
    fields = ["variant", "bag_length", "head", "learned_count", "random_count", "total_count", "unique_count", "deterministic_eval"]
    with (args.output_dir / "selection_statistics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(selection_rows)
    summary = {"device": str(device), "cuda_available": bool(torch.cuda.is_available()), "formal_training_started": False, "dataset_accessed": False, "rows": len(benchmark_rows), "long_bag_policy": "sparse up to sparse-max-length; dense and training are explicitly skipped beyond guards"}
    (args.output_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
