"""CPU-first smoke test and shape benchmark for the isolated hybrid module.

This script deliberately does not load HDF5 or launch formal training.  It
records skipped long-bag cases instead of silently truncating them.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from src.models.revisitable_sparse_attention.hybrid import (
    AttentionDerivedHybridSparseAttention,
    HybridRevisitableMIL,
)
from src.models.revisitable_sparse_attention.v0.attention import (
    DenseSelfAttention,
    RevisitableSparseAttention,
)


def _csv_writer(path: Path, fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    return handle, writer


def _memory(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    return (
        float(torch.cuda.max_memory_allocated(device) / 1024**2),
        float(torch.cuda.max_memory_reserved(device) / 1024**2),
    )


def _make_attention(name: str, dim: int, heads: int):
    if name == "dense":
        return DenseSelfAttention(dim, heads, dropout=0.0)
    if name == "v0_reference":
        return RevisitableSparseAttention(dim, heads, budget=0.25, dropout=0.0)
    if name == "a1_linear_hybrid":
        return AttentionDerivedHybridSparseAttention(dim, heads, 0.25, scorer_mode="linear", selection_mode="hybrid", hybrid_learned_fraction=0.5, selection_seed=20261210)
    if name == "a2_cls_attention_topk":
        return AttentionDerivedHybridSparseAttention(dim, heads, 0.25, scorer_mode="cls_attention", selection_mode="topk", selection_seed=20261210)
    if name == "a3_cls_attention_hybrid":
        return AttentionDerivedHybridSparseAttention(dim, heads, 0.25, scorer_mode="cls_attention", selection_mode="hybrid", hybrid_learned_fraction=0.5, selection_seed=20261210)
    if name == "a4_random":
        return AttentionDerivedHybridSparseAttention(dim, heads, 0.25, scorer_mode="random", selection_mode="random", selection_seed=20261210)
    raise ValueError(name)


def _trace_fields(name: str, trace, length: int, heads: int) -> dict[str, object]:
    if hasattr(trace, "selected_patch_count"):
        selected = trace.selected_patch_count
        learned = trace.learned_patch_count
        random = trace.random_patch_count
        attention_shape = trace.attention_shape
        materialized = trace.full_attention_matrix_materialized
    else:
        selected = length if name == "dense" else int(trace.indices.shape[-1] - 1)
        learned = selected if name == "v0_reference" else 0
        random = 0
        attention_shape = (1, heads, length, length) if name == "dense" else (1, heads, selected + 1, selected + 1)
        materialized = name == "dense"
    return {
        "selected_patch_count": selected,
        "learned_patch_count": learned,
        "random_patch_count": random,
        "attention_shape": str(tuple(attention_shape)),
        "full_attention_matrix_materialized": materialized,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lengths", default="1000,4000,8000,16000")
    parser.add_argument("--max-length", type=int, default=4000)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lengths = [int(value) for value in args.lengths.split(",") if value]
    benchmark_path = args.output_dir / "memory_benchmark.csv"
    stat_path = args.output_dir / "selection_statistics.csv"
    benchmark_handle, benchmark = _csv_writer(
        benchmark_path,
        [
            "variant", "device", "bag_length", "status", "forward_seconds",
            "forward_backward_seconds", "peak_allocated_mb", "peak_reserved_mb",
            "attention_shape", "full_attention_matrix_materialized", "selected_patch_count",
        ],
    )
    stat_handle, stats = _csv_writer(
        stat_path,
        [
            "variant", "bag_length", "head", "learned_count", "random_count",
            "total_count", "unique_count", "deterministic_eval",
        ],
    )
    summary: dict[str, object] = {
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_profiling": "not_run_cpu_resource_guard" if device.type == "cpu" else "executed",
        "variants": {},
        "long_lengths_skipped_without_truncation": [],
    }

    benchmark_variants = ["dense", "v0_reference", "a2_cls_attention_topk", "a3_cls_attention_hybrid"]
    dim, heads = 256, 8
    for length in lengths:
        if length > args.max_length:
            summary["long_lengths_skipped_without_truncation"].append(length)
            for name in benchmark_variants:
                benchmark.writerow({"variant": name, "device": str(device), "bag_length": length, "status": "skipped_cpu_guard_no_truncation"})
            continue
        x = torch.randn(1, length, dim, device=device)
        for name in benchmark_variants:
            module = _make_attention(name, dim, heads).to(device).eval()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.no_grad():
                result = module(x, return_trace=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            _, trace = result
            allocated, reserved = _memory(device)
            fields = _trace_fields(name, trace, length, heads)
            benchmark.writerow({
                "variant": name, "device": str(device), "bag_length": length,
                "status": "ok", "forward_seconds": elapsed,
                "forward_backward_seconds": "", "peak_allocated_mb": allocated,
                "peak_reserved_mb": reserved,
                "attention_shape": fields["attention_shape"],
                "full_attention_matrix_materialized": fields["full_attention_matrix_materialized"],
                "selected_patch_count": fields["selected_patch_count"],
            })
            summary["variants"].setdefault(name, []).append({"length": length, **fields, "forward_seconds": elapsed})
            if hasattr(trace, "learned_patch_indices"):
                for head in range(heads):
                    selected = trace.indices[0, head, 1:]
                    stats.writerow({
                        "variant": name, "bag_length": length, "head": head,
                        "learned_count": trace.learned_patch_indices.shape[-1],
                        "random_count": trace.random_patch_indices.shape[-1],
                        "total_count": selected.numel(),
                        "unique_count": selected.unique().numel(),
                        "deterministic_eval": True,
                    })
    # Small end-to-end gradient smoke, including the 1536-d input projection.
    model = HybridRevisitableMIL(
        input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2,
        budget=0.25, scorer_mode="cls_attention", selection_mode="hybrid",
        hybrid_learned_fraction=0.5, selection_seed=20261210,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    inputs = torch.randn(1, 64, 1536, device=device)
    target = torch.tensor([1], device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    logits, loss, _ = model.compute_training_loss(target, inputs)
    loss.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    summary["end_to_end_gradient_smoke"] = {
        "status": "ok" if torch.isfinite(loss).item() and torch.isfinite(logits).all().item() else "failed",
        "loss": float(loss.detach().cpu()),
        "logits_shape": list(logits.shape),
        "seconds": time.perf_counter() - started,
        "peak_allocated_mb": _memory(device)[0],
        "peak_reserved_mb": _memory(device)[1],
        "test_hdf5_accessed": False,
    }
    benchmark_handle.close()
    stat_handle.close()
    (args.output_dir / "smoke_test.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
