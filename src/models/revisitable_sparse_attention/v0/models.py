"""Minimal matched Dense Transformer and ReSA-MIL v0 models."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import AttentionTrace, DenseSelfAttention, RevisitableSparseAttention


def synchronize_dense_resa_initialization(dense: nn.Module, resa: nn.Module) -> list[str]:
    """Copy only shared Dense/ReSA backbone parameters into ReSA.

    The scorer is intentionally excluded. This makes the matched control and
    sparse model start from identical projection, CLS, Transformer, norm, and
    classifier weights without coupling the selector parameters.
    """
    dense_state = dense.state_dict()
    resa_state = resa.state_dict()
    shared = {key: value for key, value in dense_state.items() if key in resa_state and resa_state[key].shape == value.shape}
    result = resa.load_state_dict(shared, strict=False)
    unexpected_missing = [key for key in result.missing_keys if ".scorer." not in key]
    if result.unexpected_keys or unexpected_missing:
        raise RuntimeError(f"Dense/ReSA shared initialization mismatch: missing={unexpected_missing}, unexpected={result.unexpected_keys}")
    return sorted(shared)


class _MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _EncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float, sparse_budget: float | None, selection_temperature: float = 1.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = DenseSelfAttention(dim, heads, dropout) if sparse_budget is None else RevisitableSparseAttention(dim, heads, sparse_budget, dropout, selection_temperature)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor, *, return_trace: bool = False):
        if return_trace:
            attn_out, trace = self.attn(self.norm1(x), return_trace=True)
        else:
            attn_out = self.attn(self.norm1(x))
            trace = None
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return (x, trace) if return_trace else x


class _TransformerMIL(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, hidden_dim: int, heads: int, layers: int, mlp_ratio: float, dropout: float, sparse_budget: float | None, selection_temperature: float = 1.0) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.layers = layers
        self.sparse_budget = sparse_budget
        self.selection_temperature = selection_temperature
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList([_EncoderBlock(hidden_dim, heads, mlp_ratio, dropout, sparse_budget, selection_temperature) for _ in range(layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def _prepare(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x [B,N,D], got {tuple(x.shape)}")
        if mask is not None:
            if mask.shape != x.shape[:2]:
                raise ValueError("mask must match x batch and token dimensions")
            if not bool(mask.all()):
                raise ValueError("Phase 2B v0 requires batch_size=1 or an unpadded common sequence")
        h = self.proj(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        return torch.cat([cls, h], dim=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, *, return_trace: bool = False):
        h = self._prepare(x, mask)
        traces: list[AttentionTrace] = []
        for block in self.blocks:
            if return_trace:
                h, trace = block(h, return_trace=True)
                traces.append(trace)
            else:
                h = block(h)
        logits = self.classifier(self.norm(h[:, 0]))
        return (logits, traces) if return_trace else logits

    def compute_training_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}

    def compute_validation_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}

    def parameter_config(self) -> dict[str, Any]:
        return {"input_dim": self.input_dim, "n_classes": self.n_classes, "hidden_dim": self.hidden_dim, "heads": self.heads, "layers": self.layers, "sparse_budget": self.sparse_budget, "selection_temperature": self.selection_temperature}


class DenseTransformerMIL(_TransformerMIL):
    """Dense control with exactly the same backbone dimensions as ReSA v0."""

    def __init__(self, input_dim: int = 1536, n_classes: int = 2, hidden_dim: int = 256, heads: int = 8, layers: int = 2, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__(input_dim, n_classes, hidden_dim, heads, layers, mlp_ratio, dropout, sparse_budget=None)


class ReSAMilV0(_TransformerMIL):
    """Revisitable sparse attention with per-layer, per-head token selection."""

    def __init__(self, input_dim: int = 1536, n_classes: int = 2, hidden_dim: int = 256, heads: int = 8, layers: int = 2, mlp_ratio: float = 4.0, dropout: float = 0.0, budget: float = 0.25, selection_temperature: float = 1.0) -> None:
        super().__init__(input_dim, n_classes, hidden_dim, heads, layers, mlp_ratio, dropout, sparse_budget=budget, selection_temperature=selection_temperature)
