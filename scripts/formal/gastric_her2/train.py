#!/usr/bin/env python3
"""Formal patient-level Gastric HER2 training for the isolated experiment branch.

One process trains one model/seed.  Test labels are intentionally not loaded by
this script; checkpoint and threshold selection use validation only.  A separate
evaluation script consumes the completed checkpoints after all 16 runs finish.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.revisitable_sparse_attention.baselines.models import build_baseline
from src.models.revisitable_sparse_attention.hybrid import HybridRevisitableMIL
from src.models.revisitable_sparse_attention.v0.models import DenseTransformerMIL, ReSAMilV0


MODEL_NAMES = ("abmil", "clam_sb", "dense", "v0_reference", "a1", "a2", "a3", "a4")
HYBRID_NAMES = {"a1", "a2", "a3", "a4"}


class FormalABMIL(nn.Module):
    """Ilse-style ABMIL fallback for the installed torch version.

    The vendored torchmil wrapper is unavailable here because this environment
    predates ``torch.nn.attention``.  This keeps the standard gated attention
    pooling equation and the same 1536-D input / 2-class head in the isolated
    formal run without changing the historical adapter.
    """

    def __init__(self, input_dim: int = 1536, att_dim: int = 128, n_classes: int = 2, gated: bool = False, dropout: float = 0.25):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(input_dim, att_dim), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(input_dim, att_dim), nn.Sigmoid()) if gated else None
        self.w = nn.Linear(att_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(input_dim, n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = x[0]
        a = self.v(h)
        if self.u is not None:
            a = a * self.u(h)
        scores = self.w(a).squeeze(-1)
        scores = scores.masked_fill(~mask[0], torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=0)
        pooled = (weights.unsqueeze(-1) * h).sum(dim=0)
        return self.classifier(self.dropout(pooled)).unsqueeze(0)

    def compute_training_loss(self, y, x, mask):
        logits = self(x, mask)
        loss = nn.functional.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}

    def compute_validation_loss(self, y, x, mask):
        return self.compute_training_loss(y, x, mask)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class GastricBags(Dataset):
    def __init__(self, rows: list[dict[str, str]], data_root: Path):
        self.rows = rows
        self.data_root = data_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.data_root / row["Feature Relative Path"]
        x = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(x, dict):
            x = next(v for v in x.values() if isinstance(v, torch.Tensor))
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != 1536:
            raise ValueError(f"bad feature {path}: {type(x)} {getattr(x, 'shape', None)}")
        return x.float(), int(row["Numeric label"]), row["Slide ID"], row


def collate_one(batch):
    if len(batch) != 1:
        raise ValueError("formal MIL loader requires batch_size=1 to avoid bag padding")
    x, y, slide_id, row = batch[0]
    return x.unsqueeze(0), torch.tensor([y], dtype=torch.long), torch.ones(1, x.shape[0], dtype=torch.bool), slide_id, row


def make_model(name: str) -> nn.Module:
    common = dict(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, dropout=0.0, budget=0.25, selection_seed=20261210)
    if name == "dense":
        return DenseTransformerMIL(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, dropout=0.0)
    if name == "v0_reference":
        return ReSAMilV0(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, dropout=0.0, budget=0.25)
    if name == "a1":
        return HybridRevisitableMIL(**common, scorer_mode="linear", selection_mode="hybrid", hybrid_learned_fraction=0.5)
    if name == "a2":
        return HybridRevisitableMIL(**common, scorer_mode="cls_attention", selection_mode="topk")
    if name == "a3":
        return HybridRevisitableMIL(**common, scorer_mode="cls_attention", selection_mode="hybrid", hybrid_learned_fraction=0.5)
    if name == "a4":
        return HybridRevisitableMIL(**common, scorer_mode="random", selection_mode="random")
    if name in {"abmil", "clam_sb"}:
        if name == "abmil":
            return FormalABMIL(input_dim=1536, att_dim=128, n_classes=2, gated=False, dropout=0.25)
        return build_baseline({"model": {"name": name, "input_dim": 1536, "n_classes": 2, "dropout": 0.25, "att_dim": 128, "model_size": "small", "gated": True, "k_sample": 8, "bag_weight": 0.7}})
    raise ValueError(f"unknown model {name}; choices={MODEL_NAMES}")


def forward_loss(model: nn.Module, name: str, x: torch.Tensor, mask: torch.Tensor, y: torch.Tensor, slide_id: str):
    if name in HYBRID_NAMES:
        logits, loss, details = model.compute_training_loss(y, x, mask, slide_ids=slide_id)
    elif name in {"dense", "v0_reference"}:
        logits, loss, details = model.compute_training_loss(y, x, mask)
    else:
        logits, loss, details = model.compute_training_loss(y, x, mask)
    return logits, loss, details


@torch.no_grad()
def evaluate(model: nn.Module, name: str, loader: DataLoader, device: torch.device) -> tuple[float, float, list[dict]]:
    model.eval()
    losses: list[float] = []
    labels: list[int] = []
    probs: list[float] = []
    records: list[dict] = []
    for x, y, mask, slide_id, row in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        if name in HYBRID_NAMES:
            logits = model(x, mask, profile=False, slide_ids=slide_id)
        else:
            logits = model(x, mask)
        loss = nn.functional.cross_entropy(logits, y)
        probability = torch.softmax(logits, dim=1)[0, 1].item()
        label = int(y.item())
        losses.append(float(loss.item()))
        labels.append(label)
        probs.append(probability)
        records.append({"Slide ID": slide_id, "Patient ID": row["Patient ID"], "label": label, "prob_1": probability})
    try:
        auroc = float(roc_auc_score(labels, probs))
    except ValueError:
        auroc = float("nan")
    return float(np.mean(losses)) if losses else float("nan"), auroc, records


def choose_threshold(records: list[dict]) -> float:
    if not records or len({r["label"] for r in records}) < 2:
        return 0.5
    y = np.asarray([r["label"] for r in records], dtype=int)
    p = np.asarray([r["prob_1"] for r in records], dtype=float)
    candidates = np.linspace(0.05, 0.95, 181)
    scores = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--model", choices=MODEL_NAMES, required=True)
    ap.add_argument("--seed", type=int, choices=(42, 123), required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true", help="run one train/val batch without saving a formal checkpoint")
    args = ap.parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows = read_rows(args.manifest)
    train_rows = [r for r in rows if r["Split"] == "train"]
    val_rows = [r for r in rows if r["Split"] == "val"]
    if args.smoke:
        train_rows, val_rows = train_rows[:1], val_rows[:1]
    train_loader = DataLoader(GastricBags(train_rows, args.data_root), batch_size=1, shuffle=True, num_workers=0, collate_fn=collate_one, pin_memory=device.type == "cuda")
    val_loader = DataLoader(GastricBags(val_rows, args.data_root), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_one, pin_memory=device.type == "cuda")
    model = make_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    run_dir = args.output_root / args.model / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_auroc = -math.inf
    best_epoch = -1
    stale = 0
    best_val_records: list[dict] = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for x, y, mask, slide_id, _ in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss, _ = forward_loss(model, args.model, x, mask, y, slide_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
            if args.smoke:
                break
        val_loss, val_auroc, val_records = evaluate(model, args.model, val_loader, device)
        record = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss, "val_auroc": val_auroc}
        history.append(record)
        score = val_auroc if math.isfinite(val_auroc) else -math.inf
        if score > best_auroc:
            best_auroc, best_epoch, stale = score, epoch, 0
            best_val_records = val_records
            if not args.smoke:
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "model_name": args.model, "seed": args.seed, "epoch": epoch, "val_auroc": val_auroc}, run_dir / "best.pt")
                (run_dir / "val_predictions_best.json").write_text(json.dumps(val_records, indent=2), encoding="utf-8")
        else:
            stale += 1
        if args.smoke or stale >= args.patience:
            break
    if args.smoke:
        print(json.dumps({"status": "smoke_ok", "model": args.model, "seed": args.seed, "epochs": len(history), "device": str(device)}))
        return
    threshold = choose_threshold(best_val_records)
    (run_dir / "epoch_metrics.json").write_text(json.dumps(history, indent=2, allow_nan=True), encoding="utf-8")
    summary = {"model": args.model, "seed": args.seed, "best_epoch": best_epoch, "best_val_auroc": best_auroc, "val_threshold": threshold, "train_n": len(train_rows), "val_n": len(val_rows), "elapsed_seconds": time.time() - started, "device": str(device), "status": "complete"}
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    print(json.dumps(summary, allow_nan=True))


if __name__ == "__main__":
    main()
