"""Process-isolated efficiency benchmark for the attention-hybrid branch.

This is separate from the functional smoke runner. Each variant/mode/length
is executed in a child process so model parameters, autograd graphs and CUDA
allocations cannot leak into the next measurement. The parent only aggregates
JSON rows into ``memory_benchmark.csv``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
from src.models.revisitable_sparse_attention.hybrid import AttentionDerivedHybridSparseAttention
from src.models.revisitable_sparse_attention.v0.attention import DenseSelfAttention, RevisitableSparseAttention
from src.models.revisitable_sparse_attention.v0.models import DenseTransformerMIL, ReSAMilV0


VARIANTS = ("dense", "v0_reference", "a2_cls_attention_topk", "a3_cls_attention_hybrid")
KINDS = ("attention", "mil")
MODES = ("inference", "training")


def _dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


def _memory(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    return round(torch.cuda.max_memory_allocated(device) / 2**20, 3), round(torch.cuda.max_memory_reserved(device) / 2**20, 3)


def _make_attention(variant: str, dtype: torch.dtype, device: torch.device):
    if variant == "dense":
        module = DenseSelfAttention(256, 8, dropout=0.0)
    elif variant == "v0_reference":
        module = RevisitableSparseAttention(256, 8, budget=0.25, dropout=0.0)
    elif variant == "a2_cls_attention_topk":
        module = AttentionDerivedHybridSparseAttention(256, 8, 0.25, scorer_mode="cls_attention", selection_mode="topk", selection_seed=20261210)
    elif variant == "a3_cls_attention_hybrid":
        module = AttentionDerivedHybridSparseAttention(256, 8, 0.25, scorer_mode="cls_attention", selection_mode="hybrid", hybrid_learned_fraction=0.5, selection_seed=20261210)
    else:
        raise ValueError(variant)
    return module.to(device=device, dtype=dtype)


def _make_model(variant: str, dtype: torch.dtype, device: torch.device):
    if variant == "dense":
        module = DenseTransformerMIL(input_dim=1536, hidden_dim=256, heads=8, layers=2)
    elif variant == "v0_reference":
        module = ReSAMilV0(input_dim=1536, hidden_dim=256, heads=8, layers=2, budget=0.25)
    elif variant == "a2_cls_attention_topk":
        module = HybridRevisitableMIL(input_dim=1536, hidden_dim=256, heads=8, layers=2, budget=0.25, scorer_mode="cls_attention", selection_mode="topk", selection_seed=20261210)
    elif variant == "a3_cls_attention_hybrid":
        module = HybridRevisitableMIL(input_dim=1536, hidden_dim=256, heads=8, layers=2, budget=0.25, scorer_mode="cls_attention", selection_mode="hybrid", hybrid_learned_fraction=0.5, selection_seed=20261210)
    else:
        raise ValueError(variant)
    return module.to(device=device, dtype=dtype)


def _call(module, kind: str, x: torch.Tensor, *, return_trace: bool, training: bool):
    if kind == "attention":
        return module(x, return_trace=return_trace, profile=False, slide_ids="benchmark-slide") if isinstance(module, AttentionDerivedHybridSparseAttention) else module(x, return_trace=return_trace)
    return module(x, return_trace=return_trace, profile=False, slide_ids="benchmark-slide") if isinstance(module, HybridRevisitableMIL) else module(x, return_trace=return_trace)


def _trace_metadata(variant: str, kind: str, trace, length: int) -> tuple[str, str, str]:
    traces = trace if isinstance(trace, list) else [trace]
    shapes = []
    selected = []
    for item in traces:
        if hasattr(item, "attention_shape") and hasattr(item, "selected_patch_count"):
            shapes.append(str(tuple(item.attention_shape)))
            selected.append(str(item.selected_patch_count))
        elif hasattr(item, "indices"):
            count = int(item.indices.shape[-1])
            shapes.append(str((item.indices.shape[0], item.indices.shape[1], count, count)))
            selected.append(str(max(0, count - 1)))
    if not shapes:
        shapes = [str((1, 8, length, length))]
        selected = [str(length)]
    logical = "|".join(shapes)
    # This is a logical sequence-shape property, not a claim that an N×N
    # matrix was materialized by the backend.
    return logical, "|".join(selected), "True" if variant == "dense" else "False"


class HybridAttentionTraceLike:
    """Structural marker used without importing a dataclass implementation."""

    attention_shape: tuple[int, ...]
    selected_patch_count: int


def _profile_sdpa(module, kind: str, x: torch.Tensor, device: torch.device) -> tuple[str, str]:
    """Inspect profiler operator names without claiming logical shape is materialized."""

    try:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
            with torch.no_grad():
                _call(module, kind, x, return_trace=False, training=False)
        keys = [item.key for item in prof.key_averages()]
        sdpa = [key for key in keys if "scaled_dot_product" in key or "attention" in key.lower() and "aten" in key]
        backend = "|".join(sdpa) if sdpa else "not_detected"
        if any("math" in key.lower() for key in sdpa):
            evidence = "profiler_math_backend_may_materialize_matrix"
        elif any("flash" in key.lower() or "efficient" in key.lower() for key in sdpa):
            evidence = "profiler_fused_backend_no_explicit_matrix_op"
        else:
            evidence = "profiler_inconclusive"
        return backend, evidence
    except Exception as exc:  # profiling is diagnostic; the benchmark result remains usable
        return "profiler_error", f"{type(exc).__name__}:{exc}"


def _worker(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device(args.device)
    dtype = _dtype(args.dtype)
    torch.manual_seed(20261210)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    length = int(args.length)
    module = _make_attention(args.variant, dtype, device) if args.kind == "attention" else _make_model(args.variant, dtype, device)
    module.train(args.mode == "training")
    if args.kind == "attention":
        x = torch.randn(1, length, 256, device=device, dtype=dtype)
    else:
        x = torch.randn(1, max(1, length - 1), 1536, device=device, dtype=dtype)
    logical_shape = "NA"
    selected_count = "NA"
    materialized = "not_established"
    sdpa_backend = "not_profiled"
    profiler_evidence = "not_profiled"
    try:
        with torch.no_grad():
            shape_result = _call(module, args.kind, x, return_trace=True, training=False)
        trace = shape_result[1] if isinstance(shape_result, tuple) else []
        logical_shape, selected_count, logical_full_sequence = _trace_metadata(args.variant, args.kind, trace, length if args.kind == "attention" else length)
        if args.profile and length <= args.profile_max_length:
            sdpa_backend, profiler_evidence = _profile_sdpa(module, args.kind, x, device)
        del shape_result, trace
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        for _ in range(args.warmup):
            if args.mode == "inference":
                with torch.no_grad():
                    _call(module, args.kind, x, return_trace=False, training=False)
            else:
                module.zero_grad(set_to_none=True)
                output = _call(module, args.kind, x, return_trace=False, training=True)
                logits = output[0] if isinstance(output, tuple) else output
                logits.square().mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        timings = []
        for _ in range(args.runs):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            if args.mode == "inference":
                with torch.no_grad():
                    _call(module, args.kind, x, return_trace=False, training=False)
            else:
                module.zero_grad(set_to_none=True)
                output = _call(module, args.kind, x, return_trace=False, training=True)
                logits = output[0] if isinstance(output, tuple) else output
                logits.square().mean().backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - started) * 1000.0)
        allocated, reserved = _memory(device)
        return {
            "benchmark_kind": args.kind,
            "variant": args.variant,
            "mode": args.mode,
            "device": str(device),
            "gpu_model": _device_name(device),
            "dtype": args.dtype,
            "bag_length": length,
            "warmup_runs": args.warmup,
            "measurement_runs": args.runs,
            "status": "ok",
            "latency_mean_ms": statistics.mean(timings),
            "latency_std_ms": statistics.pstdev(timings) if len(timings) > 1 else 0.0,
            "peak_allocated_mb": allocated,
            "peak_reserved_mb": reserved,
            "logical_attention_shape": logical_shape,
            "logical_full_sequence_attention": logical_full_sequence,
            "full_attention_matrix_materialized": "not_established; see profiler_attention_evidence",
            "selected_patch_count": selected_count,
            "sdpa_backend": sdpa_backend,
            "profiler_attention_evidence": profiler_evidence,
            "trace_profile_enabled": False,
            "process_isolated": True,
        }
    except RuntimeError as exc:
        status = "oom" if "out of memory" in str(exc).lower() else "runtime_error"
        return {"benchmark_kind": args.kind, "variant": args.variant, "mode": args.mode, "device": str(device), "gpu_model": _device_name(device), "dtype": args.dtype, "bag_length": length, "status": status, "error": f"{type(exc).__name__}: {exc}", "process_isolated": True}


def _run_parent(args: argparse.Namespace) -> None:
    rows: list[dict[str, object]] = []
    for kind in args.kinds.split(","):
        for mode in args.modes.split(","):
            for variant in VARIANTS:
                for length in [int(value) for value in args.lengths.split(",") if value]:
                    if args.device == "cpu" and length > args.cpu_max_length:
                        rows.append({"benchmark_kind": kind, "variant": variant, "mode": mode, "device": args.device, "gpu_model": "cpu", "dtype": args.dtype, "bag_length": length, "status": "skipped_cpu_resource_guard", "process_isolated": True})
                        continue
                    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--kind", kind, "--mode", mode, "--variant", variant, "--length", str(length), "--device", args.device, "--dtype", args.dtype, "--warmup", str(args.warmup), "--runs", str(args.runs), "--profile-max-length", str(args.profile_max_length)]
                    if args.profile:
                        command.append("--profile")
                    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
                    if completed.returncode != 0:
                        rows.append({"benchmark_kind": kind, "variant": variant, "mode": mode, "device": args.device, "gpu_model": "unknown", "dtype": args.dtype, "bag_length": length, "status": "worker_failed", "error": completed.stderr[-2000:], "process_isolated": True})
                    else:
                        rows.append(json.loads(completed.stdout.strip().splitlines()[-1]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["benchmark_kind", "variant", "mode", "device", "gpu_model", "dtype", "bag_length", "warmup_runs", "measurement_runs", "status", "latency_mean_ms", "latency_std_ms", "peak_allocated_mb", "peak_reserved_mb", "logical_attention_shape", "logical_full_sequence_attention", "full_attention_matrix_materialized", "selected_patch_count", "sdpa_backend", "profiler_attention_evidence", "trace_profile_enabled", "process_isolated", "error"]
    import csv

    with (args.output_dir / "memory_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "NA") for field in fields})
    (args.output_dir / "benchmark_metadata.json").write_text(json.dumps({"device": args.device, "dtype": args.dtype, "lengths": args.lengths, "variants": VARIANTS, "kinds": args.kinds, "modes": args.modes, "process_isolated": True, "formal_training_started": False}, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(args.output_dir / "memory_benchmark.csv"), "device": args.device}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--kind", choices=KINDS, default="attention")
    parser.add_argument("--mode", choices=MODES, default="inference")
    parser.add_argument("--variant", choices=VARIANTS, default="a3_cls_attention_hybrid")
    parser.add_argument("--length", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/resa_attention_hybrid_selection")
    parser.add_argument("--lengths", default="1000,4000,8000,16000,32000")
    parser.add_argument("--kinds", default="attention,mil")
    parser.add_argument("--modes", default="inference,training")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-max-length", type=int, default=4000)
    parser.add_argument("--cpu-max-length", type=int, default=1000)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(_worker(args)))
    else:
        _run_parent(args)


if __name__ == "__main__":
    main()
