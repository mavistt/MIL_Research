"""Measure the effect of disabling the learned Patch--CLS interaction on Val only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .train import _device, _loader, _make_model, _resolve


def _jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    left = set(a.detach().cpu().tolist())
    right = set(b.detach().cpu().tolist())
    return float(len(left & right) / max(1, len(left | right)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = args.project_root.resolve()
    cfg = yaml.safe_load(_resolve(root, args.config).read_text(encoding="utf-8"))
    device = _device(args.device)
    model = _make_model(cfg).to(device)
    checkpoint = torch.load(_resolve(root, args.checkpoint), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    loader = _loader(root, cfg, "val", max_wsis=0, seed=int(checkpoint.get("seed", 0)))
    output = _resolve(root, args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    with torch.no_grad():
        for batch in loader:
            x = batch["features"].to(device)
            mask = batch["mask"].to(device)
            normal_logits, normal_traces = model(x, mask, return_trace=True)
            normal_prob = torch.softmax(normal_logits, dim=1)
            scales = [block.attn.interaction_scale.detach().clone() for block in model.blocks]
            for block in model.blocks:
                block.attn.interaction_scale.zero_()
            disabled_logits, disabled_traces = model(x, mask, return_trace=True)
            disabled_prob = torch.softmax(disabled_logits, dim=1)
            for block, scale in zip(model.blocks, scales):
                block.attn.interaction_scale.copy_(scale)
            row = {
                "slide_id": batch["slide_id"][0],
                "patient_id": batch["patient_id"][0],
                "label": int(batch["label"][0]),
                "bag_patches": int(x.shape[1]),
                "probability_abs_difference": float((normal_prob - disabled_prob).abs().mean().cpu()),
                "predicted_label_normal": int(normal_prob.argmax(dim=1)[0].cpu()),
                "predicted_label_cls_disabled": int(disabled_prob.argmax(dim=1)[0].cpu()),
            }
            for layer, (normal_trace, disabled_trace) in enumerate(zip(normal_traces, disabled_traces)):
                jaccards = []
                changed = 0
                for head in range(normal_trace.indices.shape[1]):
                    normal_idx = normal_trace.indices[0, head, 1:]
                    disabled_idx = disabled_trace.indices[0, head, 1:]
                    jaccards.append(_jaccard(normal_idx, disabled_idx))
                    changed += int(not torch.equal(normal_idx, disabled_idx))
                row[f"layer_{layer}_head_mean_jaccard"] = float(np.mean(jaccards))
                row[f"layer_{layer}_heads_changed"] = changed
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "cls_condition_intervention_per_wsi.csv", index=False)
    summary = {
        "n_val_wsi": len(frame),
        "mean_probability_abs_difference": float(frame["probability_abs_difference"].mean()),
        "prediction_flip_rate": float((frame["predicted_label_normal"] != frame["predicted_label_cls_disabled"]).mean()),
        "layer_head_jaccard_means": {
            column: float(frame[column].mean())
            for column in frame.columns
            if column.endswith("head_mean_jaccard")
        },
        "condition": "v1 checkpoint with interaction_scale set to zero during inference; all other weights and inputs unchanged",
        "test_hdf5_access": "forbidden_and_not_performed",
    }
    (output / "cls_condition_intervention_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

