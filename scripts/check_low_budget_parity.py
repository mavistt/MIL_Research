#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml

from scripts.bracs_conch_v15.max_bag_gate import model_for
from scripts.task_b_v0_low_budget import forward_v0
from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=0.05)
    args = parser.parse_args()
    root = args.source_root.resolve()
    cfg = yaml.safe_load((root / "configs/experiments/bracs_conch_v15/bracs_config_resa_v0.yaml").read_text(encoding="utf-8"))
    rows = []
    for seed in [42, 123]:
        checkpoint = torch.load(root / "outputs/formal/bracs_conch_v15/resa_v0" / f"seed{seed}" / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        model = model_for(cfg, "resa_v0")
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        for block in model.blocks:
            block.attn.budget = args.budget
        data = cfg["data"]
        dataset = Uni2HHDF5Bags(root / data["manifest"], root / data["data_root"], split="val", task=str(data["task"]), expected_feature_dim=768)
        for index in range(len(dataset)):
            sample = collate_uni2h([dataset[index]])
            with torch.no_grad():
                custom_logits, custom_indices = forward_v0(model, sample["features"], sample["mask"], "original_dynamic", 0, index)
                reference_logits, reference_traces = model(sample["features"], sample["mask"], return_trace=True)
            mismatched_layers = 0
            order_mismatched_layers = 0
            for ours, reference in zip(custom_indices, reference_traces):
                # The repository trace stores patch indices in the CLS-inclusive 1-based space.
                ref = reference.indices[:, :, 1:].detach().cpu() - 1
                if not torch.equal(torch.sort(ours, dim=-1).values, torch.sort(ref, dim=-1).values):
                    mismatched_layers += 1
                if not torch.equal(ours, ref):
                    order_mismatched_layers += 1
            rows.append({"seed": seed, "slide_id": sample["slide_id"][0], "wsi_index": index, "max_abs_logit_diff": float(torch.max(torch.abs(custom_logits - reference_logits)).item()), "layers_with_topk_set_mismatch": mismatched_layers, "layers_with_topk_order_mismatch": order_mismatched_layers, "n_layers": len(custom_indices), "budget": args.budget})
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print({"rows": len(rows), "set_mismatch": int(sum(row["layers_with_topk_set_mismatch"] > 0 for row in rows)), "max_logit_diff": max(row["max_abs_logit_diff"] for row in rows)})


if __name__ == "__main__":
    main()
