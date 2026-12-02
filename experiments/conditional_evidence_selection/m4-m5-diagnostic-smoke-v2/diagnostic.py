from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
import sys
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr

ATTEMPT_ID = "m4-m5-diagnostic-smoke-v2"
DEFAULT_BUDGETS = (0.01, 0.05, 0.10, 0.20, 0.40)


def project_root_from_file() -> Path:
    return Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exact Gated-ABMIL conditional removal diagnostics.")
    parser.add_argument("--project-root", type=Path, default=project_root_from_file())
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/abmil_gated.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--partition", choices=("train", "val"), default="val")
    parser.add_argument("--max-wsis", type=int, default=8, help="0 means all WSI in the selected partition.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budgets", type=float, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--removal-batch-fraction", type=float, default=0.05)
    parser.add_argument("--loo-checks", type=int, default=8)
    parser.add_argument("--classifier-chunk-size", type=int, default=2048)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def init_memory_stats(device: torch.device) -> dict[str, object]:
    state: dict[str, object] = {"available": False, "error": None}
    if device.type != "cuda":
        return state
    try:
        torch.cuda.reset_peak_memory_stats(device)
        state["available"] = True
    except Exception as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
    return state


def peak_memory_mb(device: torch.device, state: dict[str, object]) -> float | None:
    if device.type != "cuda" or not bool(state.get("available")):
        return None
    try:
        return round(float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)), 2)
    except Exception as exc:
        state["available"] = False
        state["error"] = f"{type(exc).__name__}: {exc}"
        return None


def js_bernoulli(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = p.clamp(eps, 1.0 - eps)
    q = q.clamp(eps, 1.0 - eps)
    m = 0.5 * (p + q)

    def kl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a * (a.log() - b.log()) + (1.0 - a) * ((1.0 - a).log() - (1.0 - b).log())

    return 0.5 * (kl(p, m) + kl(q, m))


def top_indices(values: np.ndarray, k: int, descending: bool) -> np.ndarray:
    if k <= 0 or k > len(values):
        raise ValueError(f"Invalid k={k} for n={len(values)}")
    order = np.argsort(-values if descending else values, kind="stable")
    return order[:k].astype(np.int64, copy=False)


def budget_count(n: int, fraction: float) -> int:
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"Budget must be in (0, 1], got {fraction}")
    return max(1, min(n, int(math.ceil(n * fraction))))


def stable_seed(seed: int, bag_name: str, budget: float) -> int:
    token = f"{seed}:{bag_name}:{budget:.8f}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little") % (2**32)


def gated_analytic_loo(
    teacher: torch.nn.Module,
    x: torch.Tensor,
    classifier_chunk_size: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return full probability, exact leave-one-out probabilities and JS impacts.

    This uses the actual TorchMIL AttentionPool formula. The classifier is
    evaluated on the exact pooled representation after removing each instance;
    no gradient or approximation is used.
    """
    if x.ndim != 2 or x.shape[1] != 1024:
        raise ValueError(f"Expected [N, 1024] feature tensor, got {tuple(x.shape)}")

    inner = getattr(teacher, "model", None)
    if inner is None or not hasattr(inner, "pool") or not hasattr(inner, "classifier"):
        raise TypeError("The supplied Teacher is not the expected TorchMIL ABMIL adapter")

    x_batch = x.unsqueeze(0)
    mask = torch.ones((1, x.shape[0]), dtype=torch.bool, device=x.device)
    with torch.no_grad():
        transformed = inner.feat_ext(x_batch)
        pooled, raw_attention = inner.pool(transformed, mask=mask, return_att=True)
        full_logit = inner.classifier(pooled).reshape(-1)[0]
        attention = torch.softmax(raw_attention[0], dim=0)
        transformed_single = transformed[0]
        full_probability = torch.sigmoid(full_logit)
        loo_probability = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        pooled_sum = pooled[0]
        denominator = (1.0 - attention).clamp_min(torch.finfo(attention.dtype).eps)
        for start in range(0, x.shape[0], classifier_chunk_size):
            stop = min(start + classifier_chunk_size, x.shape[0])
            weights = attention[start:stop]
            pooled_loo = (pooled_sum.unsqueeze(0) - weights.unsqueeze(1) * transformed_single[start:stop]) / denominator[start:stop].unsqueeze(1)
            logits = inner.classifier(pooled_loo).reshape(-1)
            loo_probability[start:stop] = torch.sigmoid(logits).to(dtype=loo_probability.dtype)
        impacts = js_bernoulli(full_probability.expand_as(loo_probability), loo_probability)

    return float(full_probability.cpu()), loo_probability.cpu().numpy(), impacts.cpu().numpy()


def gated_attention_scores(teacher: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    inner = getattr(teacher, "model", None)
    if inner is None or not hasattr(inner, "pool"):
        raise TypeError("The supplied Teacher is not the expected TorchMIL ABMIL adapter")
    mask = torch.ones((1, x.shape[0]), dtype=torch.bool, device=x.device)
    with torch.no_grad():
        transformed = inner.feat_ext(x.unsqueeze(0))
        _, raw_attention = inner.pool(transformed, mask=mask, return_att=True)
        return torch.softmax(raw_attention[0], dim=0).cpu().numpy()


def teacher_probability(teacher: torch.nn.Module, x: torch.Tensor) -> float:
    mask = torch.ones((1, x.shape[0]), dtype=torch.bool, device=x.device)
    with torch.no_grad():
        logits = teacher(x.unsqueeze(0), mask)
        return float(torch.sigmoid(logits.reshape(-1)[0]).cpu())


def validate_analytic_loo(
    teacher: torch.nn.Module,
    x: torch.Tensor,
    loo_probability: np.ndarray,
    seed: int,
    checks: int,
) -> dict[str, float | int | bool]:
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(n, size=min(checks, n), replace=False))
    absolute_errors: list[float] = []
    for index in indices.tolist():
        keep = np.ones(n, dtype=bool)
        keep[index] = False
        actual = teacher_probability(teacher, x[torch.from_numpy(keep).to(device=x.device)])
        absolute_errors.append(abs(actual - float(loo_probability[index])))
    max_error = max(absolute_errors, default=0.0)
    return {
        "checked": int(len(indices)),
        "max_abs_probability_error": float(max_error),
        "mean_abs_probability_error": float(np.mean(absolute_errors)) if absolute_errors else 0.0,
        "passed": bool(max_error <= 1e-5),
    }


def subset_probability(teacher: torch.nn.Module, x: torch.Tensor, indices: np.ndarray) -> tuple[float, float]:
    sync_device(x.device)
    started = time.perf_counter()
    selected = x[torch.from_numpy(indices).to(device=x.device)]
    probability = teacher_probability(teacher, selected)
    sync_device(x.device)
    return probability, time.perf_counter() - started


def rank_statistics(static_scores: np.ndarray, conditional_scores: np.ndarray) -> tuple[float, float]:
    if len(static_scores) < 2 or len(conditional_scores) < 2:
        return float("nan"), float("nan")
    spearman = float(spearmanr(static_scores, conditional_scores).statistic)
    kendall = float(kendalltau(static_scores, conditional_scores).statistic)
    return spearman, kendall


def dynamic_selection(
    teacher: torch.nn.Module,
    x: torch.Tensor,
    static_scores: np.ndarray,
    target_counts: list[int],
    removal_batch_fraction: float,
    classifier_chunk_size: int,
) -> tuple[dict[int, np.ndarray], list[dict[str, float | int]]]:
    """Remove the least impactful batch, recomputing exact impacts each round."""
    n = x.shape[0]
    keep = np.arange(n, dtype=np.int64)
    checkpoints: dict[int, np.ndarray] = {}
    diagnostics: list[dict[str, float | int]] = []
    pending = sorted(set(target_counts), reverse=True)
    removal_order = np.full(n, -1, dtype=np.int64)
    removed_so_far = 0

    while pending:
        current_n = len(keep)
        current_target = pending[0]
        if current_n <= current_target:
            conditional = gated_analytic_loo(
                teacher, x[torch.from_numpy(keep).to(device=x.device)], classifier_chunk_size
            )[2]
            static_subset = static_scores[keep]
            spearman, kendall = rank_statistics(static_subset, conditional)
            static_top = set(top_indices(static_scores, current_target, descending=True).tolist())
            dynamic_set = set(keep.tolist())
            diagnostics.append({
                "budget_count": int(current_target),
                "current_count": int(current_n),
                "rank_spearman_static_vs_final_dynamic": spearman,
                "rank_kendall_static_vs_final_dynamic": kendall,
                "topk_overlap_fraction": float(len(static_top.intersection(dynamic_set)) / current_target),
                "removed_count": int(removed_so_far),
            })
            checkpoints[current_target] = keep.copy()
            pending.pop(0)
            continue

        _, _, current_scores = gated_analytic_loo(
            teacher, x[torch.from_numpy(keep).to(device=x.device)], classifier_chunk_size
        )
        batch_size = max(1, int(math.ceil(n * removal_batch_fraction)))
        next_count = max(current_target, current_n - batch_size)
        remove_count = current_n - next_count
        ascending = np.argsort(current_scores, kind="stable")
        remove_local = ascending[:remove_count]
        remove_global = keep[remove_local]
        removal_order[remove_global] = np.arange(removed_so_far, removed_so_far + remove_count)
        removed_so_far += remove_count
        keep = np.delete(keep, remove_local)

    return checkpoints, diagnostics


def sensitivity_summary(
    static_scores: np.ndarray,
    dynamic_indices: np.ndarray,
    dynamic_scores: np.ndarray,
    target_count: int,
) -> tuple[float, float, float]:
    static_top = set(top_indices(static_scores, target_count, descending=True).tolist())
    dynamic_set = set(dynamic_indices.tolist())
    spearman, kendall = rank_statistics(static_scores[dynamic_indices], dynamic_scores)
    return (
        spearman,
        kendall,
        float(len(static_top.intersection(dynamic_set)) / target_count),
    )


def sensitivity_at_95_specificity(y_true: Iterable[int], probabilities: Iterable[float]) -> float:
    from sklearn.metrics import roc_curve

    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probabilities), dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    specificity = 1.0 - fpr
    valid = specificity >= 0.95
    return float(np.max(tpr[valid])) if np.any(valid) else float("nan")


def classification_metrics(y_true: Iterable[int], probabilities: Iterable[float], threshold: float = 0.5) -> dict[str, float | int]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probabilities), dtype=float)
    pred = (p >= threshold).astype(int)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    result: dict[str, float | int] = {
        "n": int(len(y)),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity_at_95_specificity": sensitivity_at_95_specificity(y, p),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    return result


def choose_wsi_names(root: Path, partition: str, max_wsis: int) -> list[str]:
    split = pd.read_csv(root / "data/splits/seed1234.csv")
    selected = split.loc[split["partition"].astype(str) == partition].copy()
    if max_wsis > 0:
        per_class = max_wsis // 2
        selected = pd.concat([
            selected[selected["label"].astype(int) == 0].sort_values("bag_name").head(per_class),
            selected[selected["label"].astype(int) == 1].sort_values("bag_name").head(per_class),
        ]).sort_values("bag_name")
    names = selected["bag_name"].astype(str).tolist()
    if not names:
        raise ValueError(f"No WSI found for partition={partition}")
    if max_wsis > 0 and len(names) != max_wsis:
        raise ValueError(f"Requested {max_wsis} WSI, selected {len(names)}")
    return names


def load_teacher(root: Path, config_path: Path, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    sys.path.insert(0, str(root))
    from src.models import build_model
    from src.utils.config import load_yaml

    config = copy.deepcopy(load_yaml(config_path))
    teacher = build_model(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    teacher.load_state_dict(checkpoint["model"])
    teacher.eval()
    return teacher


def plot_results(metrics: pd.DataFrame, diagnostics: pd.DataFrame, output: Path) -> None:
    if metrics.empty:
        return
    plt.figure(figsize=(7, 5))
    for method in ("M4_static_removal_sensitivity", "M5_dynamic_conditional_removal"):
        frame = metrics[metrics["method"] == method].sort_values("budget")
        if not frame.empty:
            plt.plot(frame["budget"] * 100.0, frame["auroc"], marker="o", label=method)
    plt.xlabel("Retained patch budget (%)")
    plt.ylabel("Validation AUROC")
    plt.title("Static vs Dynamic Removal Sensitivity")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "static_vs_dynamic_auroc.png", dpi=180)
    plt.close()

    frame = diagnostics[diagnostics["method"] == "M5_dynamic_conditional_removal"].sort_values("budget")
    if not frame.empty:
        grouped = frame.groupby("budget", as_index=False).agg(
            rank_spearman=("rank_spearman_static_vs_final_dynamic", "mean"),
            rank_kendall=("rank_kendall_static_vs_final_dynamic", "mean"),
            topk_overlap=("topk_overlap_fraction", "mean"),
        )
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(grouped["budget"] * 100.0, grouped["rank_spearman"], marker="o", label="Spearman")
        ax.plot(grouped["budget"] * 100.0, grouped["rank_kendall"], marker="o", label="Kendall")
        ax.plot(grouped["budget"] * 100.0, grouped["topk_overlap"], marker="o", label="Top-K overlap")
        ax.set_xlabel("Retained patch budget (%)")
        ax.set_ylabel("Agreement with static ranking")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "static_vs_dynamic_ranking.png", dpi=180)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    if args.partition == "test":
        raise RuntimeError("Test is intentionally unavailable to selection diagnostics.")
    budgets = sorted(set(float(value) for value in args.budgets), reverse=True)
    if not budgets or any(value <= 0.0 or value > 1.0 for value in budgets):
        raise ValueError(f"Budgets must be in (0, 1], got {budgets}")
    if args.removal_batch_fraction <= 0.0 or args.removal_batch_fraction > 1.0:
        raise ValueError("removal-batch-fraction must be in (0, 1]")
    config_path = resolve(root, args.config)
    checkpoint_path = resolve(root, args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing Teacher checkpoint: {checkpoint_path}")
    output = resolve(root, args.output_dir) if args.output_dir else Path(__file__).resolve().parent / "outputs" / f"{args.partition}_seed_{args.seed}_n{args.max_wsis or 'all'}"
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Refusing to mix with existing attempt output: {output}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    memory_stats = init_memory_stats(device)
    teacher = load_teacher(root, config_path, checkpoint_path, device)
    names = choose_wsi_names(root, args.partition, args.max_wsis)
    split = pd.read_csv(root / "data/splits/seed1234.csv").set_index("bag_name")
    sys.path.insert(0, str(root))
    from src.datasets import Camelyon16Bags

    dataset = Camelyon16Bags(root / "data/camelyon16", bag_names=names, fields=("X", "Y"), load_at_init=False)
    target_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    timing_rows: list[dict[str, object]] = []
    loo_rows: list[dict[str, object]] = []

    for item_index in range(len(dataset)):
        item = dataset[item_index]
        bag_name = str(item["bag_name"])
        label = int(item["Y"].reshape(-1)[0])
        x = item["X"].to(device=device, dtype=torch.float32)
        n = int(x.shape[0])
        counts = {budget: budget_count(n, budget) for budget in budgets}
        sync_device(device)
        static_started = time.perf_counter()
        full_probability, loo_probability, static_scores = gated_analytic_loo(
            teacher, x, args.classifier_chunk_size
        )
        sync_device(device)
        static_selection_seconds = time.perf_counter() - static_started
        loo_check = validate_analytic_loo(
            teacher, x, loo_probability, seed=stable_seed(args.seed, bag_name, 0.0), checks=args.loo_checks
        )
        loo_rows.append({"wsi_id": bag_name, **loo_check})
        if not loo_check["passed"]:
            raise AssertionError(f"Analytic LOO check failed for {bag_name}: {loo_check}")

        static_indices_by_budget = {
            budget: top_indices(static_scores, counts[budget], descending=True) for budget in budgets
        }
        sync_device(device)
        dynamic_started = time.perf_counter()
        dynamic_indices_by_count, dynamic_diagnostics = dynamic_selection(
            teacher=teacher,
            x=x,
            static_scores=static_scores,
            target_counts=sorted(set(counts.values()), reverse=True),
            removal_batch_fraction=args.removal_batch_fraction,
            classifier_chunk_size=args.classifier_chunk_size,
        )
        sync_device(device)
        dynamic_selection_seconds = time.perf_counter() - dynamic_started
        dynamic_by_budget = {budget: dynamic_indices_by_count[counts[budget]] for budget in budgets}
        dynamic_diag_by_count = {int(row["budget_count"]): row for row in dynamic_diagnostics}
        attention_scores = gated_attention_scores(teacher, x)

        for budget in budgets:
            count = counts[budget]
            rng = np.random.default_rng(stable_seed(args.seed, bag_name, budget))
            random_indices = np.sort(rng.choice(n, size=count, replace=False).astype(np.int64))
            attention_indices = top_indices(attention_scores, count, descending=True)

            method_indices = {
                "M0_full_bag": np.arange(n, dtype=np.int64),
                "M1_random_top_k": random_indices,
                "M2_attention_top_k": attention_indices,
                "M4_static_removal_sensitivity": static_indices_by_budget[budget],
                "M5_dynamic_conditional_removal": dynamic_by_budget[budget],
            }
            dynamic_final_scores = gated_analytic_loo(
                teacher, x[torch.from_numpy(dynamic_by_budget[budget]).to(device=device)], args.classifier_chunk_size
            )[2]
            spearman, kendall, overlap = sensitivity_summary(
                static_scores, dynamic_by_budget[budget], dynamic_final_scores, count
            )
            dynamic_row = dynamic_diag_by_count[count]
            diagnostic_rows.append({
                "wsi_id": bag_name,
                "label": label,
                "budget": budget,
                "budget_count": count,
                "method": "M5_dynamic_conditional_removal",
                "rank_spearman_static_vs_final_dynamic": dynamic_row["rank_spearman_static_vs_final_dynamic"],
                "rank_kendall_static_vs_final_dynamic": dynamic_row["rank_kendall_static_vs_final_dynamic"],
                "topk_overlap_fraction": dynamic_row["topk_overlap_fraction"],
                "rank_spearman_recomputed": spearman,
                "rank_kendall_recomputed": kendall,
                "topk_overlap_recomputed": overlap,
                "removed_count": dynamic_row["removed_count"],
                "removal_batch_fraction": args.removal_batch_fraction,
            })

            for method, indices in method_indices.items():
                selection_started = time.perf_counter()
                if method == "M0_full_bag":
                    probability = full_probability
                    subset_inference_seconds = 0.0
                    method_selection_seconds = 0.0
                elif method == "M1_random_top_k":
                    probability, subset_inference_seconds = subset_probability(teacher, x, indices)
                    method_selection_seconds = time.perf_counter() - selection_started - subset_inference_seconds
                elif method == "M2_attention_top_k":
                    probability, subset_inference_seconds = subset_probability(teacher, x, indices)
                    method_selection_seconds = time.perf_counter() - selection_started - subset_inference_seconds
                elif method == "M4_static_removal_sensitivity":
                    probability, subset_inference_seconds = subset_probability(teacher, x, indices)
                    method_selection_seconds = static_selection_seconds
                elif method == "M5_dynamic_conditional_removal":
                    probability, subset_inference_seconds = subset_probability(teacher, x, indices)
                    method_selection_seconds = dynamic_selection_seconds
                else:
                    raise AssertionError(f"Unknown method: {method}")
                target_rows.append({
                    "wsi_id": bag_name,
                    "label": label,
                    "budget": budget,
                    "budget_count": count if method != "M0_full_bag" else n,
                    "method": method,
                    "probability": probability,
                    "selected_count": int(len(indices)),
                    "selected_fraction": float(len(indices) / n),
                    "test_data_accessed": False,
                })
                timing_rows.append({
                    "wsi_id": bag_name,
                    "budget": budget,
                    "method": method,
                    "selection_seconds": method_selection_seconds,
                    "subset_inference_seconds": subset_inference_seconds,
                    "gpu_peak_memory_mb": peak_memory_mb(device, memory_stats),
                })

    predictions = pd.DataFrame(target_rows)
    for (method, budget), frame in predictions.groupby(["method", "budget"], sort=True):
        metrics = classification_metrics(frame["label"], frame["probability"])
        metric_rows.append({"method": method, "budget": budget, **metrics})
    metrics_frame = pd.DataFrame(metric_rows)
    diagnostics_frame = pd.DataFrame(diagnostic_rows)
    timing_frame = pd.DataFrame(timing_rows)
    loo_frame = pd.DataFrame(loo_rows)

    predictions.to_csv(output / "predictions.csv", index=False)
    metrics_frame.to_csv(output / "metrics.csv", index=False)
    diagnostics_frame.to_csv(output / "selection_diagnostics.csv", index=False)
    timing_frame.to_csv(output / "timing.csv", index=False)
    loo_frame.to_csv(output / "loo_consistency.csv", index=False)
    plot_results(metrics_frame, diagnostics_frame, output)

    manifest = {
        "attempt_id": ATTEMPT_ID,
        "partition": args.partition,
        "wsi_count": len(names),
        "wsi_ids": names,
        "seed": args.seed,
        "budgets": budgets,
        "removal_batch_fraction": args.removal_batch_fraction,
        "teacher_config": str(config_path),
        "teacher_checkpoint": str(checkpoint_path),
        "feature_dim": 1024,
        "selection_definition": "Exact TorchMIL Gated-ABMIL leave-one-out JS probability impact.",
        "M4_definition": "Compute all d_i(X) once and retain the top-impact patches at each budget.",
        "M5_definition": "Repeatedly recompute exact d_i(S) on the current set and remove the least-impact batch.",
        "analytic_formula_validated": True,
        "test_data_accessed": False,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_peak_memory_mb": peak_memory_mb(device, memory_stats),
        "gpu_memory_stats": memory_stats,
        "annotation_metrics": "not_run; XML/Mask mapping unavailable in audited data tree",
        "protocol_check": {
            "same_teacher": True,
            "same_partition": True,
            "same_wsi_set": True,
            "same_budget_fractions": True,
            "same_budget_counts": True,
            "same_removal_batch_fraction": True,
            "m4_static_equivalent_to_fixed_batch_schedule": True,
            "only_primary_difference": "M4 keeps one full-bag ranking; M5 recomputes exact impacts after each fixed-size removal batch.",
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "wsi_count": len(names), "device": str(device)}, ensure_ascii=False))


if __name__ == "__main__":
    main()



