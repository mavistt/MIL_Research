"""ReSA-MIL v2 models with explicit adjacent-layer selection history."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..v0.attention import DenseSelfAttention
from ..v0.models import ReSAMilV0
from .attention import AttentionTrace, DenseSelfAttentionV2, RevisitableSparseAttentionV2, SelectionHistory


class _MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _EncoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
        sparse_budget: float | None,
        selection_temperature: float,
        layer_index: int,
    ) -> None:
        super().__init__()
        self.layer_index = int(layer_index)
        self.norm1 = nn.LayerNorm(dim)
        if sparse_budget is None:
            self.attn = DenseSelfAttentionV2(dim, heads, dropout)
        else:
            self.attn = RevisitableSparseAttentionV2(
                dim,
                heads,
                sparse_budget,
                dropout,
                selection_temperature,
                layer_index=layer_index,
            )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor, history: SelectionHistory | None = None, *, return_trace: bool = False):
        if isinstance(self.attn, RevisitableSparseAttentionV2):
            if return_trace:
                attn_out, trace = self.attn(self.norm1(x), history, return_trace=True)
            else:
                attn_out = self.attn(self.norm1(x), history)
                trace = None
        elif return_trace:
            attn_out, trace = self.attn(self.norm1(x), return_trace=True)
        else:
            attn_out = self.attn(self.norm1(x))
            trace = None
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return (x, trace) if return_trace else x


class _TransformerMILV2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dim: int,
        heads: int,
        layers: int,
        mlp_ratio: float,
        dropout: float,
        sparse_budget: float | None,
        selection_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be positive")
        self.input_dim = int(input_dim)
        self.n_classes = int(n_classes)
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.layers = int(layers)
        self.sparse_budget = sparse_budget
        self.selection_temperature = float(selection_temperature)
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _EncoderBlock(
                    hidden_dim,
                    heads,
                    mlp_ratio,
                    dropout,
                    sparse_budget,
                    selection_temperature,
                    layer_index=index,
                )
                for index in range(layers)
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
                raise ValueError("ReSA v2 requires batch_size=1 or an unpadded common sequence")
        h = self.proj(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        return torch.cat([cls, h], dim=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, *, return_trace: bool = False):
        h = self._prepare(x, mask)
        traces: list[AttentionTrace] = []
        previous_history: SelectionHistory | None = None
        for block in self.blocks:
            # Sparse blocks must expose their current selection metadata even
            # when the caller only asks for logits: the next block consumes
            # that exact metadata. There is no second scorer pass.
            collect_trace = return_trace or isinstance(block.attn, RevisitableSparseAttentionV2)
            if collect_trace:
                h, trace = block(h, previous_history, return_trace=True)
                if return_trace:
                    traces.append(trace)
                if isinstance(block.attn, RevisitableSparseAttentionV2):
                    previous_history = SelectionHistory(
                        scores=trace.scores,
                        selection_mask=trace.selection_mask,
                        layer_index=trace.layer_index,
                    )
            else:
                h = block(h, previous_history)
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
            "history": "adjacent_layer_scores_and_masks",
        }


class DenseTransformerMILV2(_TransformerMILV2):
    """Dense matched control with the same CLS/MLP/classifier contract."""

    def __init__(self, input_dim: int = 1536, n_classes: int = 2, hidden_dim: int = 256, heads: int = 8, layers: int = 2, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__(input_dim, n_classes, hidden_dim, heads, layers, mlp_ratio, dropout, sparse_budget=None)


class ReSAMilV2(_TransformerMILV2):
    """Revisitable sparse attention with adjacent-layer selection history."""

    def __init__(self, input_dim: int = 1536, n_classes: int = 2, hidden_dim: int = 256, heads: int = 8, layers: int = 2, mlp_ratio: float = 4.0, dropout: float = 0.0, budget: float = 0.25, selection_temperature: float = 1.0) -> None:
        super().__init__(input_dim, n_classes, hidden_dim, heads, layers, mlp_ratio, dropout, sparse_budget=budget, selection_temperature=selection_temperature)


def synchronize_v0_v2_initialization(v0: ReSAMilV0, v2: ReSAMilV2) -> list[str]:
    """Copy all shape-compatible V0 weights into V2, leaving history zeros."""

    source = v0.state_dict()
    target = v2.state_dict()
    shared = {key: value for key, value in source.items() if key in target and target[key].shape == value.shape}
    result = v2.load_state_dict(shared, strict=False)
    allowed_missing = {key for key in target if key.endswith(".alpha") or key.endswith(".beta")}
    unexpected_missing = [key for key in result.missing_keys if key not in allowed_missing]
    if result.unexpected_keys or unexpected_missing:
        raise RuntimeError(
            f"V0/V2 shared initialization mismatch: missing={unexpected_missing}, unexpected={result.unexpected_keys}"
        )
    return sorted(shared)
