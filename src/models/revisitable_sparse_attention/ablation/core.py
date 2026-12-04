from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.revisitable_sparse_attention.v0.attention import AttentionTrace, _QKVAttention, _timed
from src.models.revisitable_sparse_attention.v0.models import DenseTransformerMIL, synchronize_dense_resa_initialization


def _st_gate(indices: torch.Tensor, selected_probabilities: torch.Tensor) -> torch.Tensor:
    cls = torch.ones((*indices.shape[:-1], 1), dtype=selected_probabilities.dtype, device=indices.device)
    soft = torch.cat([cls, selected_probabilities], dim=-1)
    hard = torch.ones_like(soft)
    return hard + soft - soft.detach()


def _topk(scores: torch.Tensor, budget: float) -> torch.Tensor:
    patch_count = scores.shape[-1]
    k = min(patch_count, max(1, math.ceil(patch_count * budget)))
    return scores.topk(k, dim=-1, largest=True, sorted=False).indices.sort(dim=-1).values


def _add_cls(patch_indices: torch.Tensor) -> torch.Tensor:
    cls = torch.zeros((*patch_indices.shape[:-1], 1), dtype=torch.long, device=patch_indices.device)
    return torch.cat([cls, patch_indices + 1], dim=-1)


def _stable_seed(seed: int, slide: str, layer: int, head: int, patch_count: int) -> int:
    payload = f"{seed}|{slide}|{layer}|{head}|{patch_count}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


@dataclass
class SelectionResult:
    indices: torch.Tensor
    gate: torch.Tensor


class SelectionPolicy:
    name = "base"
    uses_scorer = False
    scorer_trainable = False

    def reset(self) -> None:
        pass

    def select(self, x, scorer, *, layer: int, budget: float, temperature: float, context: dict[str, Any] | None):
        raise NotImplementedError


class LearnedDynamicIndependent(SelectionPolicy):
    name = "learned_dynamic_independent"
    uses_scorer = True
    scorer_trainable = True

    def select(self, x, scorer, *, layer, budget, temperature, context):
        scores = scorer(x[:, 1:]).transpose(1, 2)
        patch_indices = _topk(scores, budget)
        probabilities = torch.gather(F.softmax(scores / temperature, dim=-1), -1, patch_indices)
        return SelectionResult(_add_cls(patch_indices), _st_gate(_add_cls(patch_indices), probabilities))


class FrozenScorer(LearnedDynamicIndependent):
    name = "frozen_scorer"
    scorer_trainable = False


class StaticSelection(LearnedDynamicIndependent):
    name = "static"

    def __init__(self):
        self._cached: SelectionResult | None = None

    def reset(self):
        self._cached = None

    def select(self, x, scorer, *, layer, budget, temperature, context):
        if self._cached is None:
            self._cached = super().select(x, scorer, layer=layer, budget=budget, temperature=temperature, context=context)
        return self._cached


class SharedSelection(SelectionPolicy):
    name = "shared"
    uses_scorer = True
    scorer_trainable = True

    def select(self, x, scorer, *, layer, budget, temperature, context):
        per_head = scorer(x[:, 1:]).transpose(1, 2)
        shared = per_head.mean(dim=1)
        patch_indices = _topk(shared, budget)
        shared_prob = torch.gather(F.softmax(shared / temperature, dim=-1), -1, patch_indices)
        indices = _add_cls(patch_indices.unsqueeze(1).expand(-1, per_head.shape[1], -1))
        gate = _st_gate(indices, shared_prob.unsqueeze(1).expand(-1, per_head.shape[1], -1))
        return SelectionResult(indices, gate)


class UniformRandom(SelectionPolicy):
    name = "uniform_random"

    def select(self, x, scorer, *, layer, budget, temperature, context):
        batch, _, _ = x.shape
        patch_count = x.shape[1] - 1
        k = min(patch_count, max(1, math.ceil(patch_count * budget)))
        heads = scorer.out_features
        seed = int((context or {}).get("seed", 0))
        slides = (context or {}).get("slide_ids", ["synthetic"] * batch)
        rows = []
        for b in range(batch):
            head_rows = []
            for head in range(heads):
                generator = torch.Generator(device="cpu")
                generator.manual_seed(_stable_seed(seed, str(slides[b]), layer, head, patch_count))
                patch = torch.randperm(patch_count, generator=generator)[:k].sort().values.to(x.device)
                head_rows.append(torch.cat([torch.zeros(1, dtype=torch.long, device=x.device), patch + 1]))
            rows.append(torch.stack(head_rows))
        indices = torch.stack(rows)
        return SelectionResult(indices, torch.ones_like(indices, dtype=x.dtype))


def make_policy(name: str) -> SelectionPolicy:
    key = name.lower().replace("-", "_")
    mapping = {
        "learned_dynamic_independent": LearnedDynamicIndependent,
        "learned": LearnedDynamicIndependent,
        "frozen_scorer": FrozenScorer,
        "frozen_random": FrozenScorer,
        "static": StaticSelection,
        "shared": SharedSelection,
        "uniform_random": UniformRandom,
        "random": UniformRandom,
    }
    if key not in mapping:
        raise ValueError(f"Unknown selection policy: {name}")
    return mapping[key]()


class AblationSparseAttention(_QKVAttention):
    def __init__(self, dim, heads, budget, policy, dropout=0.0, selection_temperature=1.0):
        super().__init__(dim, heads, dropout)
        self.budget = float(budget)
        self.selection_temperature = float(selection_temperature)
        self.policy = policy
        self.scorer = nn.Linear(dim, heads, bias=False)
        if not policy.scorer_trainable:
            for parameter in self.scorer.parameters():
                parameter.requires_grad_(False)

    def forward(self, x, *, layer, context=None, return_trace=False):
        if layer == 0:
            self.policy.reset()
        if return_trace:
            (q, k, v), qkv_seconds = _timed(x.device, lambda: self._split(x))
            result, selection_seconds = _timed(
                x.device,
                lambda: self.policy.select(x, self.scorer, layer=layer, budget=self.budget, temperature=self.selection_temperature, context=context),
            )
        else:
            q, k, v = self._split(x)
            result = self.policy.select(x, self.scorer, layer=layer, budget=self.budget, temperature=self.selection_temperature, context=context)
            selection_seconds = 0.0
        indices, gate = result.indices, result.gate
        expanded = indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        selected_q = torch.gather(q, 2, expanded) * gate.unsqueeze(-1)
        selected_k = torch.gather(k, 2, expanded) * gate.unsqueeze(-1)
        selected_v = torch.gather(v, 2, expanded) * gate.unsqueeze(-1)
        if return_trace:
            selected_out, attention_seconds = _timed(
                x.device,
                lambda: F.scaled_dot_product_attention(selected_q, selected_k, selected_v, dropout_p=self.dropout if self.training else 0.0),
            )
            output, scatter_seconds = _timed(
                x.device,
                lambda: self._merge(torch.zeros_like(q).scatter_(2, expanded, selected_out)),
            )
            return output, AttentionTrace(indices, qkv_seconds, selection_seconds, attention_seconds, scatter_seconds)
        selected_out = F.scaled_dot_product_attention(selected_q, selected_k, selected_v, dropout_p=self.dropout if self.training else 0.0)
        full_out = torch.zeros_like(q)
        full_out.scatter_(2, expanded, selected_out)
        return self._merge(full_out)


class _MLP(nn.Module):
    def __init__(self, dim, ratio, dropout):
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class _Block(nn.Module):
    def __init__(self, dim, heads, ratio, dropout, budget, policy, temperature):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = AblationSparseAttention(dim, heads, budget, policy, dropout, temperature)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, ratio, dropout)

    def forward(self, x, *, layer, context, return_trace=False):
        if return_trace:
            attn_out, trace = self.attn(self.norm1(x), layer=layer, context=context, return_trace=True)
        else:
            attn_out = self.attn(self.norm1(x), layer=layer, context=context)
            trace = None
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return (x, trace) if return_trace else x


class AblationReSAMilV0(nn.Module):
    def __init__(self, input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, mlp_ratio=4.0, dropout=0.0, budget=0.25, selection_temperature=1.0, policy_name="learned_dynamic_independent"):
        super().__init__()
        self.input_dim, self.n_classes, self.hidden_dim = input_dim, n_classes, hidden_dim
        self.heads, self.layers = heads, layers
        self.sparse_budget, self.selection_temperature = budget, selection_temperature
        self.policy_name = policy_name
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        shared_policy = make_policy(policy_name)
        self.blocks = nn.ModuleList([
            _Block(hidden_dim, heads, mlp_ratio, dropout, budget, shared_policy, selection_temperature)
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def _prepare(self, x, mask):
        if x.ndim != 3:
            raise ValueError(f"Expected x [B,N,D], got {tuple(x.shape)}")
        if mask is not None and (mask.shape != x.shape[:2] or not bool(mask.all())):
            raise ValueError("Ablation v0 requires batch_size=1 or an unpadded common sequence")
        h = self.proj(x)
        return torch.cat([self.cls_token.expand(x.shape[0], -1, -1), h], dim=1)

    def forward(self, x, mask=None, *, context=None, return_trace=False):
        h = self._prepare(x, mask)
        traces = []
        for layer, block in enumerate(self.blocks):
            if return_trace:
                h, trace = block(h, layer=layer, context=context, return_trace=True)
                traces.append(trace)
            else:
                h = block(h, layer=layer, context=context)
        logits = self.classifier(self.norm(h[:, 0]))
        return (logits, traces) if return_trace else logits

    def compute_training_loss(self, y, x, mask, *, context=None):
        logits = self(x, mask, context=context)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}


def build_model(cfg: dict) -> AblationReSAMilV0:
    model = cfg["model"]
    common = dict(
        input_dim=int(model["input_dim"]), n_classes=int(model["n_classes"]),
        hidden_dim=int(model["hidden_dim"]), heads=int(model["heads"]),
        layers=int(model["layers"]), mlp_ratio=float(model.get("mlp_ratio", 4.0)),
        dropout=float(model.get("dropout", 0.0)),
    )
    # Match v0/train_pilot.py exactly: Dense is constructed first, then ReSA,
    # and only shared backbone parameters are copied. This preserves the
    # original scorer initialization stream and excludes scorer weights from
    # synchronization.
    dense_control = DenseTransformerMIL(**common)
    resa = AblationReSAMilV0(
        **common,
        budget=float(model.get("budget", 0.25)),
        selection_temperature=float(model.get("selection_temperature", 1.0)),
        policy_name=str(model.get("policy", "learned_dynamic_independent")),
    )
    synchronize_dense_resa_initialization(dense_control, resa)
    return resa
