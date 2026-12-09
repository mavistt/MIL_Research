"""Independent ReSA-MIL v0.1 model wrapper with matched v0 backbone names."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..v0.attention import AttentionTrace, DenseSelfAttention
from ..v0.models import _MLP
from .attention import GlobalConditionedRevisitableSparseAttention


def synchronize_dense_v01_initialization(dense: nn.Module, resa: nn.Module) -> list[str]:
    """Copy matched Dense backbone weights while leaving all v0.1 scorers independent."""
    dense_state = dense.state_dict()
    resa_state = resa.state_dict()
    selector_fragments = (".scorer.", ".patch_interaction.", ".global_interaction.", ".interaction_scale")
    shared = {
        key: value
        for key, value in dense_state.items()
        if key in resa_state and resa_state[key].shape == value.shape and not any(fragment in key for fragment in selector_fragments)
    }
    result = resa.load_state_dict(shared, strict=False)
    allowed_missing = [key for key in result.missing_keys if any(fragment in key for fragment in selector_fragments)]
    unexpected_missing = [key for key in result.missing_keys if key not in allowed_missing]
    if result.unexpected_keys or unexpected_missing:
        raise RuntimeError(
            f"Dense/ReSA v0.1 shared initialization mismatch: missing={unexpected_missing}, unexpected={result.unexpected_keys}"
        )
    return sorted(shared)


class _EncoderBlockV01(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float, budget: float, selection_temperature: float, interaction_init: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = GlobalConditionedRevisitableSparseAttention(
            dim, heads, budget, dropout, selection_temperature, interaction_init
        )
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


class ReSAMilV01(nn.Module):
    """ReSA v0.1 with only the Patch--CLS scorer interaction changed."""

    def __init__(
        self,
        input_dim: int = 1536,
        n_classes: int = 2,
        hidden_dim: int = 256,
        heads: int = 8,
        layers: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        budget: float = 0.25,
        selection_temperature: float = 1.0,
        interaction_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.layers = layers
        self.sparse_budget = budget
        self.selection_temperature = selection_temperature
        self.interaction_init = interaction_init
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _EncoderBlockV01(
                    hidden_dim,
                    heads,
                    mlp_ratio,
                    dropout,
                    budget,
                    selection_temperature,
                    interaction_init,
                )
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def _prepare(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x [B,N,D], got {tuple(x.shape)}")
        if mask is not None:
            if mask.shape != x.shape[:2]:
                raise ValueError("mask must match x batch and token dimensions")
            if not bool(mask.all()):
                raise ValueError("ReSA v0.1 requires batch_size=1 or an unpadded common sequence")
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
        return {
            "input_dim": self.input_dim,
            "n_classes": self.n_classes,
            "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "layers": self.layers,
            "sparse_budget": self.sparse_budget,
            "selection_temperature": self.selection_temperature,
            "interaction_init": self.interaction_init,
        }

