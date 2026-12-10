"""Transformer MIL model for the isolated attention-hybrid experiment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import AttentionDerivedHybridSparseAttention, HybridAttentionTrace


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


class _HybridBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float, **attention_kwargs: Any) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = AttentionDerivedHybridSparseAttention(dim, heads, dropout=dropout, **attention_kwargs)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, mlp_ratio, dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_trace: bool = False,
        profile: bool = False,
        slide_ids: Sequence[str] | str | None = None,
    ):
        if return_trace:
            attn_out, trace = self.attn(self.norm1(x), return_trace=True, profile=profile, slide_ids=slide_ids)
        else:
            attn_out = self.attn(self.norm1(x), profile=profile, slide_ids=slide_ids)
            trace = None
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return (x, trace) if return_trace else x


class HybridRevisitableMIL(nn.Module):
    """Matched 2-layer ReSA-style MIL model with hybrid attention selection."""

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
        scorer_mode: str = "cls_attention",
        selection_mode: str = "topk",
        hybrid_learned_fraction: float = 0.5,
        selection_seed: int = 0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.layers = layers
        self.budget = budget
        self.scorer_mode = scorer_mode
        self.selection_mode = selection_mode
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _HybridBlock(
                    hidden_dim,
                    heads,
                    mlp_ratio,
                    dropout,
                    budget=budget,
                    selection_temperature=selection_temperature,
                    scorer_mode=scorer_mode,
                    selection_mode=selection_mode,
                    hybrid_learned_fraction=hybrid_learned_fraction,
                    selection_seed=selection_seed,
                    layer_index=layer,
                )
                for layer in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def _prepare(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected x [B,N,{self.input_dim}], got {tuple(x.shape)}")
        if mask is not None and mask.shape != x.shape[:2]:
            raise ValueError("mask must match x batch and token dimensions")
        if mask is not None and not bool(mask.all()):
            raise ValueError("Hybrid v0 smoke model requires batch_size=1 or unpadded sequences")
        h = self.proj(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        return torch.cat([cls, h], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        return_trace: bool = False,
        profile: bool = False,
        slide_ids: Sequence[str] | str | None = None,
    ):
        h = self._prepare(x, mask)
        traces: list[HybridAttentionTrace] = []
        for block in self.blocks:
            if return_trace:
                h, trace = block(h, return_trace=True, profile=profile, slide_ids=slide_ids)
                traces.append(trace)
            else:
                h = block(h, profile=profile, slide_ids=slide_ids)
        logits = self.classifier(self.norm(h[:, 0]))
        return (logits, traces) if return_trace else logits

    def compute_training_loss(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        slide_ids: Sequence[str] | str | None = None,
    ):
        logits = self(x, mask, slide_ids=slide_ids)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}

    def parameter_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "n_classes": self.n_classes,
            "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "layers": self.layers,
            "budget": self.budget,
            "scorer_mode": self.scorer_mode,
            "selection_mode": self.selection_mode,
        }
