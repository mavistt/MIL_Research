"""Full maximum Train-bag preflight for ReSA-MIL v2.

This gate deliberately has no truncation option. It loads the largest Train
WSI named by the manifest and fails loudly on OOM or non-finite gradients.
Test rows are never selected or loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags
from src.models.revisitable_sparse_attention.v2 import ReSAMilV2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--feature-root", type=Path, default=Path("/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    manifest = args.manifest or root / "reports/revisitable_sparse_attention/tcga_nsclc_patient_manifest.csv"
    dataset = Uni2HHDF5Bags(manifest, args.feature_root, split="train", task="NSCLC", expected_feature_dim=1536)
    index = max(range(len(dataset)), key=lambda item: dataset.records[item].patch_count)
    record = dataset.records[index]
    item = dataset[index]  # Full bag: no slicing, no truncation.
    features = item["features"].unsqueeze(0)
    mask = torch.ones(1, features.shape[1], dtype=torch.bool)
    device = torch.device(args.device)
    model = ReSAMilV2().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    result = {
        "status": "ok",
        "device": str(device),
        "slide_id": record.slide_id,
        "patch_count": int(features.shape[1]),
        "test_read": False,
    }
    try:
        optimizer.zero_grad(set_to_none=True)
        logits, traces = model(features.to(device), mask.to(device), return_trace=True)
        loss = torch.nn.functional.cross_entropy(logits, item["label"].reshape(-1).to(device))
        loss.backward()
        bad = [name for name, parameter in model.named_parameters() if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())]
        if bad:
            raise FloatingPointError(f"non_finite_gradients:{bad[:8]}")
        optimizer.step()
        result.update(
            {
                "loss": float(loss.detach().cpu()),
                "logits_shape": list(logits.shape),
                "gradients_finite": True,
                "alpha_gradients": model.blocks[1].attn.alpha.grad.detach().cpu().tolist(),
                "beta_gradients": model.blocks[1].attn.beta.grad.detach().cpu().tolist(),
                "scorer_gradient_norms": {
                    str(layer): float(torch.linalg.vector_norm(block.attn.scorer.weight.grad.detach()))
                    for layer, block in enumerate(model.blocks)
                },
                "trace": [
                    {
                        "layer": trace.layer_index,
                        "selected_patches_per_head": trace.selection_mask.sum(dim=-1).detach().cpu().tolist(),
                        "history_consumed": trace.history_scores is not None,
                    }
                    for trace in traces
                ],
                "elapsed_seconds": time.perf_counter() - started,
                "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
            }
        )
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            result.update({"status": "oom", "error": repr(exc), "elapsed_seconds": time.perf_counter() - started})
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            result.update({"status": "error", "error": repr(exc), "elapsed_seconds": time.perf_counter() - started})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "ok":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
