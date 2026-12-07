"""Run ReSA-MIL v2 unit-chain and optional NSCLC resource smoke tests."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

# Keep direct ``python scripts/.../smoke.py`` invocation reproducible from any
# working directory, matching the repository's script-oriented smoke workflow.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.revisitable_sparse_attention.v0 import ReSAMilV0
from src.models.revisitable_sparse_attention.v2 import ReSAMilV2, synchronize_v0_v2_initialization


def _parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _jaccard(first: torch.Tensor, second: torch.Tensor) -> list[list[float]]:
    intersection = (first & second).sum(dim=-1).float()
    union = (first | second).sum(dim=-1).float().clamp_min(1.0)
    return (intersection / union).detach().cpu().tolist()


def _trace_rows(traces) -> list[dict[str, Any]]:
    rows = []
    for fallback_layer, trace in enumerate(traces):
        selection_mask = getattr(trace, "selection_mask", None)
        scores = getattr(trace, "scores", None)
        rows.append(
            {
                "layer": getattr(trace, "layer_index", fallback_layer),
                "qkv_projection_seconds": trace.qkv_projection_seconds,
                "selection_seconds": trace.selection_seconds,
                "attention_seconds": trace.attention_seconds,
                "scatter_output_projection_seconds": trace.scatter_output_projection_seconds,
                "selected_tokens_per_head_including_cls": int(trace.indices.shape[-1]),
                "selected_patches_per_head": int(selection_mask.sum(dim=-1).min().item()) if selection_mask is not None else int(trace.indices.shape[-1] - 1),
                "scores_shape": list(scores.shape) if scores is not None else None,
                "history_consumed": getattr(trace, "history_scores", None) is not None,
            }
        )
    return rows


def _run_v2_step(model: ReSAMilV2, features: torch.Tensor, label: torch.Tensor, device: torch.device) -> dict[str, Any]:
    model = model.to(device).train()
    features = features.to(device)
    label = label.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before_alpha = model.blocks[1].attn.alpha.detach().cpu().tolist()
    before_beta = model.blocks[1].attn.beta.detach().cpu().tolist()
    started = time.perf_counter()
    logits, traces = model(features.unsqueeze(0), return_trace=True)
    forward_seconds = time.perf_counter() - started
    loss = torch.nn.functional.cross_entropy(logits, label.reshape(-1).long())
    backward_started = time.perf_counter()
    loss.backward()
    backward_seconds = time.perf_counter() - backward_started
    gradients_finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())
    gradient_rows = {
        "alpha": model.blocks[1].attn.alpha.grad.detach().cpu().tolist(),
        "beta": model.blocks[1].attn.beta.grad.detach().cpu().tolist(),
        "layer1_scorer_finite": bool(torch.isfinite(model.blocks[0].attn.scorer.weight.grad).all()),
        "layer2_scorer_finite": bool(torch.isfinite(model.blocks[1].attn.scorer.weight.grad).all()),
    }
    optimizer.step()
    after_alpha = model.blocks[1].attn.alpha.detach().cpu().tolist()
    after_beta = model.blocks[1].attn.beta.detach().cpu().tolist()
    first_mask, second_mask = traces[0].selection_mask, traces[1].selection_mask
    new_patch_count = (second_mask & ~first_mask).sum(dim=-1).detach().cpu().tolist()
    return {
        "status": "ok",
        "logits": logits.detach().cpu().tolist(),
        "loss": float(loss.detach().cpu()),
        "forward_seconds": forward_seconds,
        "forward_backward_seconds": forward_seconds + backward_seconds,
        "backward_seconds": backward_seconds,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "gradients_finite": gradients_finite,
        "gradient_audit": gradient_rows,
        "alpha_before": before_alpha,
        "beta_before": before_beta,
        "alpha_after": after_alpha,
        "beta_after": after_beta,
        "alpha_updated": before_alpha != after_alpha,
        "beta_updated": before_beta != after_beta,
        "trace": _trace_rows(traces),
        "layer_selection_jaccard": _jaccard(first_mask, second_mask),
        "layer2_new_patch_count": new_patch_count,
    }


def _run_synthetic(device: torch.device, patches: int) -> dict[str, Any]:
    torch.manual_seed(20261207)
    features = torch.randn(patches, 32)
    label = torch.tensor([1])
    v0 = ReSAMilV0(input_dim=32, n_classes=2, hidden_dim=32, heads=4, layers=2, budget=0.25).to(device).eval()
    v2 = ReSAMilV2(input_dim=32, n_classes=2, hidden_dim=32, heads=4, layers=2, budget=0.25)
    synchronize_v0_v2_initialization(v0, v2)
    v0.eval()
    with torch.no_grad():
        started = time.perf_counter()
        v0_logits, v0_traces = v0(features.to(device).unsqueeze(0), return_trace=True)
        v0_forward_seconds = time.perf_counter() - started
    result = _run_v2_step(v2, features, label, device)
    result["v0"] = {
        "parameter_count": _parameter_count(v0),
        "forward_seconds": v0_forward_seconds,
        "logits": v0_logits.detach().cpu().tolist(),
        "trace": _trace_rows(v0_traces),
    }
    result["v2_parameter_count"] = _parameter_count(v2)
    result["input_dim"] = 32
    result["patch_count"] = patches
    return result


def _run_real(project_root: Path, feature_root: Path, device: torch.device, max_patches: int) -> dict[str, Any]:
    manifest = project_root / "reports/revisitable_sparse_attention/tcga_nsclc_patient_manifest.csv"
    data_root = feature_root
    if not manifest.is_file():
        return {"status": "skipped", "reason": f"manifest_missing:{manifest}"}
    if not data_root.is_dir():
        return {"status": "skipped", "reason": f"feature_root_missing:{data_root}"}
    from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags

    try:
        train = Uni2HHDF5Bags(manifest, data_root, split="train", task="NSCLC")
        val = Uni2HHDF5Bags(manifest, data_root, split="val", task="NSCLC")
        train_item = train[0]
        val_item = val[0]
        train_features = train_item["features"][:max_patches]
        val_features = val_item["features"][:max_patches]
        model = ReSAMilV2().to(device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        before_alpha = model.blocks[1].attn.alpha.detach().cpu().clone()
        before_beta = model.blocks[1].attn.beta.detach().cpu().clone()
        started = time.perf_counter()
        logits, traces = model(train_features.unsqueeze(0).to(device), return_trace=True)
        loss = torch.nn.functional.cross_entropy(logits, train_item["label"].reshape(-1).to(device))
        loss.backward()
        gradients_finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())
        alpha_gradient = model.blocks[1].attn.alpha.grad.detach().cpu().tolist()
        beta_gradient = model.blocks[1].attn.beta.grad.detach().cpu().tolist()
        optimizer.step()
        alpha_after = model.blocks[1].attn.alpha.detach().cpu().clone()
        beta_after = model.blocks[1].attn.beta.detach().cpu().clone()
        elapsed = time.perf_counter() - started
        checkpoint_path = project_root / "reports/revisitable_sparse_attention/v2_smoke_test/real_smoke_checkpoint.pt"
        torch.save({"model": model.state_dict(), "config": model.parameter_config()}, checkpoint_path)
        restored = ReSAMilV2().to(device).eval()
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        restored.load_state_dict(checkpoint["model"], strict=True)
        restored_output = restored(train_features.unsqueeze(0).to(device))
        checkpoint_output_match = bool(torch.allclose(model.eval()(train_features.unsqueeze(0).to(device)), restored_output, atol=1e-7, rtol=1e-6))
        checkpoint_path.unlink(missing_ok=True)
        model.eval()
        with torch.no_grad():
            val_logits, val_traces = model(val_features.unsqueeze(0).to(device), return_trace=True)
        return {
            "status": "ok",
            "train_wsi": train_item["slide_id"],
            "validation_wsi": val_item["slide_id"],
            "train_patch_count_used": int(train_features.shape[0]),
            "validation_patch_count_used": int(val_features.shape[0]),
            "test_read": False,
            "loss": float(loss.detach().cpu()),
            "forward_backward_optimizer_step_seconds": elapsed,
            "gradients_finite": gradients_finite,
            "alpha_gradient": alpha_gradient,
            "beta_gradient": beta_gradient,
            "alpha_before": before_alpha.tolist(),
            "beta_before": before_beta.tolist(),
            "alpha_after": alpha_after.tolist(),
            "beta_after": beta_after.tolist(),
            "alpha_updated": not torch.equal(before_alpha, alpha_after),
            "beta_updated": not torch.equal(before_beta, beta_after),
            "checkpoint_strict_reload": True,
            "checkpoint_output_match": checkpoint_output_match,
            "train_trace": _trace_rows(traces),
            "validation_trace": _trace_rows(val_traces),
        }
    except Exception as exc:  # resource smoke should report, not hide, missing HDF5 state
        return {"status": "error", "error": repr(exc), "test_read": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--feature-root", type=Path, default=Path("/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features"))
    parser.add_argument("--max-patches", type=int, default=512)
    parser.add_argument("--synthetic-patches", type=int, default=128)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    synthetic = _run_synthetic(device, min(args.synthetic_patches, args.max_patches))
    real = _run_real(args.project_root, args.feature_root, device, args.max_patches)
    payload = {
        "status": "ok" if synthetic.get("status") == "ok" else "error",
        "device": str(device),
        "seed": 20261207,
        "max_patches": args.max_patches,
        "feature_root": str(args.feature_root),
        "synthetic": synthetic,
        "real_nsclc": real,
        "formal_training": "not_run",
        "test_split_read": False,
        "bcnb_downloaded": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
