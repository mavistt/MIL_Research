from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
from src.models.revisitable_sparse_attention.ablation.core import build_model
from src.models.revisitable_sparse_attention.v0.models import ReSAMilV0


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def finite_model_grads(model: torch.nn.Module) -> bool:
    return all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())


def parameter_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if ".scorer." in name:
            continue
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    cfg = yaml.safe_load((args.config if args.config.is_absolute() else root / args.config).read_text())
    device = torch.device(args.device)
    seed_all(args.seed)
    model = build_model(cfg).to(device)
    model.eval()
    model._run_seed = args.seed
    x = torch.randn(1, 97, int(cfg["model"]["input_dim"]), device=device)
    mask = torch.ones(1, 97, dtype=torch.bool, device=device)

    # Learned ablation must preserve the original v0 forward contract when the
    # scorer weights are shared. The independent policy only adds context and
    # uses the same per-head Top-K/ST-gate implementation.
    v0 = ReSAMilV0(
        input_dim=768, n_classes=3, hidden_dim=256, heads=8, layers=2,
        mlp_ratio=4.0, dropout=0.0, budget=0.05, selection_temperature=1.0,
    ).to(device).eval()
    v0.load_state_dict(model.state_dict(), strict=False)
    with torch.no_grad():
        v2_logits, v2_trace = model(x, mask, context={"seed": args.seed, "slide_ids": ["synthetic"]}, return_trace=True)
        v0_logits, v0_trace = v0(x, mask, return_trace=True)
    equiv = {
        "logits_max_abs": float((v2_logits - v0_logits).abs().max().cpu()),
        "indices_equal": all(torch.equal(a.indices, b.indices) for a, b in zip(v2_trace, v0_trace)),
    }
    equiv["pass"] = equiv["logits_max_abs"] < 1e-5 and equiv["indices_equal"]
    if not equiv["pass"]:
        raise AssertionError(f"learned-v0 equivalence failed: {equiv}")

    dataset = Uni2HHDF5Bags(
        cfg["data"]["manifest"], cfg["data"]["data_root"], split="train",
        task=cfg["data"]["task"], expected_feature_dim=int(cfg["model"]["input_dim"]),
    )
    record = dataset.records[0]
    batch = collate_uni2h([dataset[0]])
    real_x = batch["features"].to(device)
    real_mask = batch["mask"].to(device)
    y = batch["label"].to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    before = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
    logits, loss, _ = model.compute_training_loss(y, real_x, real_mask, context={"seed": args.seed, "slide_ids": [record.slide_id]})
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite real-bag loss")
    loss.backward()
    if not finite_model_grads(model):
        raise FloatingPointError("non-finite real-bag gradient")
    scorer_gradients = {name: float(value.grad.detach().norm().cpu()) for name, value in model.named_parameters() if ".scorer." in name and value.grad is not None}
    optimizer.step()
    changed = any(not torch.equal(before[name], value.detach()) for name, value in model.named_parameters() if name in before)

    with tempfile.TemporaryDirectory(prefix="resa_preflight_") as temp:
        path = Path(temp) / "checkpoint.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
        restored = build_model(cfg).to(device)
        restored.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"], strict=True)
        restored.eval()
        with torch.no_grad():
            restored_logits = restored(real_x, real_mask, context={"seed": args.seed, "slide_ids": [record.slide_id]})
        checkpoint_max_abs = float((restored_logits - model.eval()(real_x, real_mask, context={"seed": args.seed, "slide_ids": [record.slide_id]})).abs().max().cpu())

    result = {
        "status": "PASS",
        "seed": args.seed,
        "device": str(device),
        "learned_v0_equivalence": equiv,
        "real_bag": {"slide_id": record.slide_id, "patches": int(real_x.shape[1]), "label": int(y.item()), "loss": float(loss.detach().cpu()), "logits_shape": list(logits.shape)},
        "gradient_finite": True,
        "scorer_gradients": scorer_gradients,
        "parameters_changed_after_step": changed,
        "checkpoint_strict_reload_max_abs": checkpoint_max_abs,
        "shared_initialization_hash": parameter_hash(build_model(cfg)),
        "test_access": "forbidden_and_not_performed",
        "notes": "Real train bag only; no truncation. Validation and Test bags were not opened by preflight.",
    }
    if not changed or checkpoint_max_abs > 1e-6:
        raise AssertionError(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
