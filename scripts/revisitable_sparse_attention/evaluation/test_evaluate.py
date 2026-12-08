#!/usr/bin/env python3
"""Independent frozen-checkpoint Test evaluation for ReSA-MIL experiments.

The parent process only orchestrates entries.  Each single evaluation runs with
the original worktree on PYTHONPATH so that no model code is copied or changed.
Validation labels are used only to select the binary threshold; Test labels are
used after that solely for the reported final metrics.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset


def _finite(value):
    return None if value is None or not np.isfinite(value) else float(value)


def metrics(labels, probabilities, threshold=None):
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    n_classes = p.shape[1]
    pred = p.argmax(1)
    if threshold is not None and n_classes == 2:
        pred = (p[:, 1] >= float(threshold)).astype(int)
    try:
        auc = roc_auc_score(y, p[:, 1]) if n_classes == 2 else roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(n_classes)))
    except ValueError:
        auc = float("nan")
    try:
        ap = average_precision_score(y, p[:, 1]) if n_classes == 2 else average_precision_score(np.eye(n_classes)[y], p, average="macro")
    except ValueError:
        ap = float("nan")
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=list(range(n_classes)), zero_division=0)
    out = {
        "n": int(len(y)), "n_classes": int(n_classes),
        "auroc": _finite(auc), "macro_auprc": _finite(ap),
        "positive_class_auprc": _finite(average_precision_score(y, p[:, 1])) if n_classes == 2 else None,
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "per_class": {str(i): {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i in range(n_classes)},
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
    }
    if n_classes == 2:
        out["brier_score"] = float(brier_score_loss(y, p[:, 1]))
        out["positive_probability_mean"] = float(p[y == 1, 1].mean()) if np.any(y == 1) else None
        out["negative_probability_mean"] = float(p[y == 0, 1].mean()) if np.any(y == 0) else None
    return out


def best_threshold(labels, probabilities):
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)[:, 1]
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], p)))
    scores = [f1_score(y, p >= t, average="macro", zero_division=0) for t in candidates]
    best = int(np.argmax(scores))
    return float(candidates[best]), float(scores[best])


def _resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def _load_config(root, checkpoint):
    if isinstance(checkpoint.get("config"), dict):
        return copy.deepcopy(checkpoint["config"])
    raise ValueError("Frozen checkpoint does not contain its training config")


def _make_model(family, cfg):
    m = cfg["model"]
    common = dict(input_dim=int(m["input_dim"]), n_classes=int(m["n_classes"]), hidden_dim=int(m.get("hidden_dim", 256)), heads=int(m.get("heads", 8)), layers=int(m.get("layers", 2)), mlp_ratio=float(m.get("mlp_ratio", 4.0)), dropout=float(m.get("dropout", 0.0)))
    name = str(m["name"]).lower()
    if family == "baseline":
        from src.models.revisitable_sparse_attention.baselines import build_baseline
        return build_baseline(cfg)
    if family == "v0":
        from src.models.revisitable_sparse_attention.v0 import DenseTransformerMIL, ReSAMilV0
        if name == "dense_transformer":
            return DenseTransformerMIL(**common)
        return ReSAMilV0(**common, budget=float(m["budget"]), selection_temperature=float(m.get("selection_temperature", 1.0)))
    if family == "v1":
        from src.models.revisitable_sparse_attention.v1 import ReSAMilV01
        return ReSAMilV01(**common, budget=float(m["budget"]), selection_temperature=float(m.get("selection_temperature", 1.0)), interaction_init=float(m.get("interaction_init", 0.1)))
    if family == "v2":
        from src.models.revisitable_sparse_attention.v2 import ReSAMilV2
        return ReSAMilV2(**common, budget=float(m["budget"]), selection_temperature=float(m.get("selection_temperature", 1.0)))
    raise ValueError(f"unknown family {family}")


class _FastUni2HDataset(Dataset):
    """Sequentially read one shared HDF5 bag into memory, without persistence.

    The source files use one-row HDF5 chunks.  Reading the file bytes
    sequentially avoids millions of random network reads while preserving the
    exact shared read-only source and releasing the bytes after each item.
    """

    def __init__(self, manifest, data_root, split, task, expected_feature_dim):
        from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags
        self.base = Uni2HHDF5Bags(manifest, data_root, split=split, task=task, expected_feature_dim=expected_feature_dim)

    @property
    def records(self):
        return self.base.records

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        record = self.base.records[index]
        path = self.base._path(record)
        chunks = []
        with path.open('rb', buffering=0) as handle:
            while True:
                chunk = handle.read(16 * 1024 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
        raw = b''.join(chunks)
        with h5py.File(io.BytesIO(raw), 'r') as handle:
            features = np.asarray(handle['features'], dtype=np.float32)
            coords = np.asarray(handle['coords'])
        return {
            'features': torch.from_numpy(features), 'coords': torch.from_numpy(coords.copy()),
            'label': torch.tensor(record.label, dtype=torch.long), 'task': record.task,
            'cohort': record.cohort, 'slide_id': record.slide_id, 'patient_id': record.patient_id,
            'split': record.split,
        }


def _make_loader(root, cfg, split):
    data = cfg["data"]
    task = str(data["task"])
    if task == "HER2_binary":
        from src.datasets.bcnb_her2 import BCNBConchCSVBags, collate_bcnb
        dataset = BCNBConchCSVBags(_resolve(root, data["manifest"]), _resolve(root, data["data_root"]), split=split, task=task, expected_feature_dim=int(cfg["model"]["input_dim"]))
        collate = collate_bcnb
    else:
        from src.datasets.revisitable_sparse_attention import Uni2HHDF5Bags, collate_uni2h
        dataset = _FastUni2HDataset(_resolve(root, data["manifest"]), _resolve(root, data.get("data_root", data.get("feature_root"))), split=split, task=task, expected_feature_dim=int(cfg["model"]["input_dim"]))
        collate = collate_uni2h
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)


@torch.no_grad()
def _predict(model, loader, device, n_classes):
    model.eval()
    rows = []
    losses = []
    for batch in loader:
        x, mask, y = batch["features"].to(device), batch["mask"].to(device), batch["label"].to(device)
        logits, loss, _ = model.compute_validation_loss(y, x, mask)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        losses.append(float(loss.cpu()))
        for i in range(len(probs)):
            row = {"slide_id": batch["slide_id"][i], "patient_id": batch["patient_id"][i], "label": int(y[i].cpu()), "loss": float(loss.cpu())}
            row.update({f"probability_{j}": float(probs[i, j]) for j in range(n_classes)})
            rows.append(row)
    wsi = pd.DataFrame(rows)
    patient_rows = []
    for patient_id, group in wsi.groupby("patient_id", sort=True):
        row = {"patient_id": patient_id, "label": int(group["label"].iloc[0]), "wsi_count": int(len(group))}
        for j in range(n_classes):
            row[f"probability_{j}"] = float(group[f"probability_{j}"].mean())
        patient_rows.append(row)
    return wsi, pd.DataFrame(patient_rows), float(np.mean(losses))


def _trace_stats(trace_batches, heads):
    layer_rows = {}
    pair_jaccards = []
    new_ratios = []
    for traces in trace_batches:
        for trace in traces:
            layer = str(trace.layer_index)
            sets = [set((trace.indices[0, h, 1:] - 1).cpu().tolist()) for h in range(heads)]
            layer_rows.setdefault(layer, {"counts": [], "head_jaccard": []})["counts"].extend([len(s) for s in sets])
            for i in range(heads):
                for j in range(i + 1, heads):
                    union = len(sets[i] | sets[j])
                    layer_rows[layer]["head_jaccard"].append(0.0 if union == 0 else len(sets[i] & sets[j]) / union)
        if len(traces) >= 2:
            a, b = traces[-2], traces[-1]
            a_sets = [set((a.indices[0, h, 1:] - 1).cpu().tolist()) for h in range(heads)]
            b_sets = [set((b.indices[0, h, 1:] - 1).cpu().tolist()) for h in range(heads)]
            for sa, sb in zip(a_sets, b_sets):
                union = len(sa | sb)
                pair_jaccards.append(0.0 if union == 0 else len(sa & sb) / union)
                new_ratios.append(len(sb - sa) / max(len(sb), 1))
    result = {"layers": {k: {"selected_patches_mean": float(np.mean(v["counts"])) if v["counts"] else None, "head_pairwise_jaccard_mean": float(np.mean(v["head_jaccard"])) if v["head_jaccard"] else None} for k, v in layer_rows.items()}, "layer2_vs_layer1_jaccard_mean": float(np.mean(pair_jaccards)) if pair_jaccards else None, "layer2_new_patch_ratio_mean": float(np.mean(new_ratios)) if new_ratios else None}
    return result


@torch.no_grad()
def _mechanism_diagnostics(model, loader, family, heads):
    if family not in {"v0", "v1", "v2"}:
        return {"available": False, "reason": "baseline has no ReSA selection trace"}
    normal, disabled = [], []
    for batch in loader:
        x, mask = batch["features"], batch["mask"]
        logits, traces = model(x, mask, return_trace=True)
        normal.append(traces)
        if family == "v2":
            originals = []
            for block in model.blocks:
                if hasattr(block.attn, "alpha"):
                    originals.append((block.attn.alpha.detach().clone(), block.attn.beta.detach().clone()))
                    block.attn.alpha.zero_(); block.attn.beta.zero_()
            _, traces_disabled = model(x, mask, return_trace=True)
            disabled.append(traces_disabled)
            offset = 0
            for block in model.blocks:
                if hasattr(block.attn, "alpha"):
                    block.attn.alpha.copy_(originals[offset][0]); block.attn.beta.copy_(originals[offset][1]); offset += 1
        elif family == "v1":
            old = model.cls_token.detach().clone()
            model.cls_token.zero_()
            _, traces_disabled = model(x, mask, return_trace=True)
            disabled.append(traces_disabled)
            model.cls_token.copy_(old)
    out = {"available": True, "normal": _trace_stats(normal, heads)}
    if disabled:
        changed, total = 0, 0
        for a, b in zip(normal, disabled):
            if len(a) >= 2 and len(b) >= 2:
                for h in range(heads):
                    changed += int(not torch.equal(a[-1].indices[0, h], b[-1].indices[0, h]))
                    total += 1
        out["intervention"] = {"type": "disable_history" if family == "v2" else "zero_cls_token_with_fixed_raw_patch_input", "layer2_topk_changed_fraction": float(changed / max(total, 1))}
    return out


def single(args):
    root = Path(args.model_root).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = _load_config(root, checkpoint)
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = _make_model(args.family, cfg).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    n_classes = int(cfg["model"]["n_classes"])
    val_loader, test_loader = _make_loader(root, cfg, "val"), _make_loader(root, cfg, "test")
    started = time.perf_counter()
    val_wsi, val_patient, val_loss = _predict(model, val_loader, device, n_classes)
    test_wsi, test_patient, test_loss = _predict(model, test_loader, device, n_classes)
    pcols = [f"probability_{i}" for i in range(n_classes)]
    threshold = None
    threshold_f1 = None
    if n_classes == 2:
        threshold, threshold_f1 = best_threshold(val_wsi.label, val_wsi[pcols].to_numpy())
    result = {"dataset": cfg["data"]["task"], "model": args.model_name, "family": args.family, "seed": int(args.seed), "status": args.status, "checkpoint": str(checkpoint_path), "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(), "model_root": str(root), "config": cfg, "best_epoch": checkpoint.get("best_epoch"), "val_loss": val_loss, "test_loss": test_loss, "threshold_from_validation": threshold, "threshold_val_macro_f1": threshold_f1, "val_wsi": metrics(val_wsi.label, val_wsi[pcols].to_numpy()), "val_patient": metrics(val_patient.label, val_patient[pcols].to_numpy()), "test_wsi_default_0_5": metrics(test_wsi.label, test_wsi[pcols].to_numpy(), 0.5 if n_classes == 2 else None), "test_patient_default_0_5": metrics(test_patient.label, test_patient[pcols].to_numpy(), 0.5 if n_classes == 2 else None), "test_wsi_val_threshold": metrics(test_wsi.label, test_wsi[pcols].to_numpy(), threshold), "test_patient_val_threshold": metrics(test_patient.label, test_patient[pcols].to_numpy(), threshold), "forward_seconds": time.perf_counter() - started}
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    val_wsi["predicted_default_0_5"] = (val_wsi[pcols[1]] >= 0.5).astype(int) if n_classes == 2 else val_wsi[pcols].to_numpy().argmax(1)
    test_wsi["predicted_default_0_5"] = (test_wsi[pcols[1]] >= 0.5).astype(int) if n_classes == 2 else test_wsi[pcols].to_numpy().argmax(1)
    if n_classes == 2:
        val_wsi["predicted_val_threshold"] = (val_wsi[pcols[1]] >= threshold).astype(int); test_wsi["predicted_val_threshold"] = (test_wsi[pcols[1]] >= threshold).astype(int)
    val_patient.to_csv(out / "predictions_val_patient.csv", index=False); val_wsi.to_csv(out / "predictions_val_wsi.csv", index=False); test_patient.to_csv(out / "predictions_test_patient.csv", index=False); test_wsi.to_csv(out / "predictions_test_wsi.csv", index=False)
    history_path = checkpoint_path.parent / "history.json"
    if not history_path.exists(): history_path = checkpoint_path.parent / "training_history.csv"
    result["learning_history_path"] = str(history_path) if history_path.exists() else None
    if history_path.exists() and history_path.suffix == ".json": result["learning_history"] = json.loads(history_path.read_text())
    if args.family in {"v0", "v1", "v2"}:
        result["mechanism"] = _mechanism_diagnostics(model, _make_loader(root, cfg, "val"), args.family, int(cfg["model"].get("heads", 8)))
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    print(json.dumps({"model": args.model_name, "seed": args.seed, "status": args.status, "test_wsi_auroc": result["test_wsi_default_0_5"]["auroc"], "test_patient_auroc": result["test_patient_default_0_5"]["auroc"]}), flush=True)


def group(args):
    """Evaluate frozen checkpoints using saved Validation predictions and Test-only forward."""
    entries = json.loads(Path(args.entries_json).read_text())
    device = torch.device('cuda:0' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    infos = []
    for entry in entries:
        checkpoint_path = Path(entry['checkpoint'])
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        cfg = _load_config(Path(args.model_root), checkpoint)
        model = _make_model(entry['family'], cfg).to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        model.eval()
        original = checkpoint_path.parent
        wsi_path = next((original / name for name in ('predictions_val_wsi_best.csv', 'predictions_val_wsi_final.csv', 'predictions_val_wsi.csv') if (original / name).exists()), None)
        patient_path = next((original / name for name in ('predictions_val_patient_best.csv', 'predictions_val_patient_final.csv', 'predictions_val_patient.csv') if (original / name).exists()), None)
        if wsi_path is None:
            raise FileNotFoundError(f'No saved Validation predictions for {checkpoint_path}')
        val_wsi = pd.read_csv(wsi_path)
        val_patient = pd.read_csv(patient_path) if patient_path is not None else None
        infos.append({'entry': entry, 'checkpoint': checkpoint, 'cfg': cfg, 'model': model, 'val_wsi': val_wsi, 'val_patient': val_patient, 'test_rows': [], 'test_losses': []})
    cfg0 = infos[0]['cfg']
    n_classes = int(cfg0['model']['n_classes'])
    test_loader = _make_loader(Path(args.model_root), cfg0, 'test')
    with torch.inference_mode():
        for batch in test_loader:
            x, mask, y = batch['features'].to(device), batch['mask'].to(device), batch['label'].to(device)
            for info in infos:
                logits, loss, _ = info['model'].compute_validation_loss(y, x, mask)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                info['test_losses'].append(float(loss.cpu()))
                for i in range(len(probs)):
                    row = {'slide_id': batch['slide_id'][i], 'patient_id': batch['patient_id'][i], 'label': int(y[i].cpu())}
                    row.update({f'probability_{j}': float(probs[i, j]) for j in range(n_classes)})
                    info['test_rows'].append(row)
    for info in infos:
        entry, cfg, checkpoint = info['entry'], info['cfg'], info['checkpoint']
        pcols = [f'probability_{i}' for i in range(n_classes)]
        val_wsi, test_wsi = info['val_wsi'], pd.DataFrame(info['test_rows'])
        def patients(frame):
            rows = []
            for patient_id, group_frame in frame.groupby('patient_id', sort=True):
                row = {'patient_id': patient_id, 'label': int(group_frame['label'].iloc[0]), 'wsi_count': int(len(group_frame))}
                for j in range(n_classes): row[f'probability_{j}'] = float(group_frame[f'probability_{j}'].mean())
                rows.append(row)
            return pd.DataFrame(rows)
        val_patient = info['val_patient'] if info['val_patient'] is not None else patients(val_wsi)
        test_patient = patients(test_wsi)
        threshold = best_threshold(val_wsi.label, val_wsi[pcols].to_numpy())[0] if n_classes == 2 else None
        history_path = Path(entry['checkpoint']).parent / 'history.json'
        result = {'dataset': cfg['data']['task'], 'model': entry['model_name'], 'family': entry['family'], 'seed': int(entry['seed']), 'status': entry['status'], 'checkpoint': entry['checkpoint'], 'checkpoint_sha256': hashlib.sha256(Path(entry['checkpoint']).read_bytes()).hexdigest(), 'model_root': entry['model_root'], 'config': cfg, 'best_epoch': checkpoint.get('best_epoch'), 'val_loss': None, 'test_loss': float(np.mean(info['test_losses'])), 'threshold_from_validation': threshold, 'val_wsi': metrics(val_wsi.label, val_wsi[pcols].to_numpy()), 'val_patient': metrics(val_patient.label, val_patient[pcols].to_numpy()), 'test_wsi_default_0_5': metrics(test_wsi.label, test_wsi[pcols].to_numpy(), 0.5 if n_classes == 2 else None), 'test_patient_default_0_5': metrics(test_patient.label, test_patient[pcols].to_numpy(), 0.5 if n_classes == 2 else None), 'test_wsi_val_threshold': metrics(test_wsi.label, test_wsi[pcols].to_numpy(), threshold), 'test_patient_val_threshold': metrics(test_patient.label, test_patient[pcols].to_numpy(), threshold), 'learning_history_path': str(history_path) if history_path.exists() else None}
        if history_path.exists(): result['learning_history'] = json.loads(history_path.read_text())
        result['mechanism'] = {'available': entry['family'] in {'v0', 'v1', 'v2'}, 'source': 'saved_training_history', 'test_intervention_performed': False, 'note': 'No Validation HDF5 reread during Test evaluation; existing Validation predictions and training diagnostics are preserved.'}
        out = Path(entry['output']); out.mkdir(parents=True, exist_ok=True)
        val_wsi.to_csv(out / 'predictions_val_wsi.csv', index=False); val_patient.to_csv(out / 'predictions_val_patient.csv', index=False); test_wsi.to_csv(out / 'predictions_test_wsi.csv', index=False); test_patient.to_csv(out / 'predictions_test_patient.csv', index=False)
        (out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=True), encoding='utf-8')
        print(json.dumps({'model': entry['model_name'], 'seed': entry['seed'], 'test_wsi_auroc': result['test_wsi_default_0_5']['auroc']}), flush=True)


def _entry(model_name, seed, family, root, ckpt, output, status="formal_complete", dataset=None):
    return {"model_name": model_name, "seed": seed, "family": family, "model_root": root, "checkpoint": ckpt, "output": output, "status": status, "dataset": dataset}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--single", action="store_true"); ap.add_argument("--group", action="store_true"); ap.add_argument("--entries-json"); ap.add_argument("--entry"); ap.add_argument("--model-root"); ap.add_argument("--checkpoint"); ap.add_argument("--output-dir"); ap.add_argument("--family"); ap.add_argument("--model-name"); ap.add_argument("--seed", type=int); ap.add_argument("--status", default="formal_complete"); ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.single:
        single(args); return
    if args.group:
        group(args); return
    eval_root = Path(__file__).resolve().parents[3]
    report_root = eval_root / "reports/revisitable_sparse_attention/test_evaluation"
    report_root.mkdir(parents=True, exist_ok=True)
    v0 = "/data2/lyt/WSI-MIL-ReSA-MIL-v0-multiseed-crossdataset"; v1 = "/data2/lyt/WSI-MIL-ReSA-MIL/v1-smoke-validation"; v2 = "/data2/lyt/WSI-MIL-ReSA-MIL-v2-history"; bcnb = "/data2/lyt/WSI-MIL-ReSA-MIL-bcnb-her2-conch-v1"
    entries = []
    for model in ["abmil", "clam_sb", "dense_transformer", "resa_v0"]:
        for seed in [0, 1, 2]:
            path = Path(v0) / "outputs/revisitable_sparse_attention/v0_multiseed_crossdataset/nsclc" / f"{model}_seed{seed}" / "checkpoint_best.pt"
            if path.exists(): entries.append(_entry(model, seed, "baseline" if model in {"abmil", "clam_sb"} else "v0", v0, str(path), str(report_root / "nsclc" / f"{model}_seed{seed}"), dataset="NSCLC"))
            else: entries.append(_entry(model, seed, "missing", v0, str(path), str(report_root / "nsclc" / f"{model}_seed{seed}"), status="missing_checkpoint", dataset="NSCLC"))
    for seed in [0, 1, 2]:
        path = Path(v1) / "outputs/revisitable_sparse_attention/nsclc_v1_formal" / f"seed_{seed}" / "checkpoint_best.pt"
        if path.exists(): entries.append(_entry("resa_v1", seed, "v1", v1, str(path), str(report_root / "nsclc" / f"resa_v1_seed{seed}"), status="formal_complete" if seed < 2 else "partial_existing_checkpoint", dataset="NSCLC"))
    for seed in [0, 1, 2]:
        path = Path(v2) / "outputs/revisitable_sparse_attention/nsclc_v2_formal" / f"seed_{seed}" / "checkpoint_best.pt"
        entries.append(_entry("resa_v2", seed, "v2", v2, str(path), str(report_root / "nsclc" / f"resa_v2_seed{seed}"), dataset="NSCLC"))
    for model in ["abmil", "clam_sb", "resa_v0"]:
        for seed in [42, 123]:
            sub = "resa_v0" if model == "resa_v0" else model
            path = Path(bcnb) / "outputs/bcnb_her2_conch_v1" / sub / f"seed{seed}" / "checkpoint_best.pt"
            entries.append(_entry(model, seed, "baseline" if model != "resa_v0" else "v0", bcnb, str(path), str(report_root / "bcnb_her2" / f"{model}_seed{seed}"), dataset="HER2_binary"))
    for model in ["abmil", "clam_sb", "dense_transformer", "resa_v0"]:
        for seed in [0, 1, 2]:
            path = Path(v0) / "outputs/revisitable_sparse_attention/v0_multiseed_crossdataset/rcc" / f"{model}_seed{seed}" / "checkpoint_best.pt"
            if path.exists(): entries.append(_entry(model, seed, "baseline" if model in {"abmil", "clam_sb"} else "v0", v0, str(path), str(report_root / "rcc" / f"{model}_seed{seed}"), dataset="RCC"))
    (report_root / "evaluation_manifest.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    groups = {}
    for entry in entries:
        if entry["status"] == "missing_checkpoint": continue
        groups.setdefault((entry["model_root"], entry["dataset"]), []).append(entry)
    for index, ((model_root, dataset), group_entries) in enumerate(groups.items()):
        group_path = report_root / f"group_{index}.json"
        group_path.write_text(json.dumps(group_entries, indent=2), encoding="utf-8")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--group", "--model-root", model_root, "--entries-json", str(group_path), "--device", os.environ.get("EVAL_DEVICE", "auto")]
        env = os.environ.copy(); env["PYTHONPATH"] = model_root + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(cmd, cwd=model_root, env=env, check=True)
    results = []
    for e in entries:
        p = Path(e["output"]) / "metrics.json"
        if p.exists(): results.append(json.loads(p.read_text()))
    (report_root / "metrics_all.json").write_text(json.dumps(results, indent=2, allow_nan=True), encoding="utf-8")
    rows = []
    for r in results:
        for level in ["wsi", "patient"]:
            for regime in ["default_0_5", "val_threshold"]:
                m = r[f"test_{level}_{regime}"]
                rows.append({"dataset": r["dataset"], "model": r["model"], "seed": r["seed"], "status": r["status"], "level": level, "threshold_regime": regime, "threshold": r["threshold_from_validation"], **{k: m.get(k) for k in ["auroc", "macro_auprc", "positive_class_auprc", "accuracy", "macro_f1", "balanced_accuracy", "brier_score"]}})
    frame = pd.DataFrame(rows); frame.to_csv(report_root / "test_metrics_by_seed.csv", index=False)
    complete = frame[frame.status == "formal_complete"]
    if not complete.empty:
        summary = complete.groupby(["dataset", "model", "level", "threshold_regime"], dropna=False)[["auroc", "macro_auprc", "positive_class_auprc", "accuracy", "macro_f1", "balanced_accuracy", "brier_score"]].agg(["mean", "std"]).reset_index()
        summary.to_csv(report_root / "test_metrics_mean_std.csv", index=False)
    print(f"evaluation_report={report_root}")


if __name__ == "__main__":
    main()
