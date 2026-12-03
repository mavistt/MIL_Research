"""Dense and revisitable sparse self-attention primitives for ReSA-MIL v0."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AttentionTrace:
    indices: torch.Tensor
    selection_seconds: float
    attention_seconds: float
    scatter_seconds: float


class _QKVAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = float(dropout)

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        return (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, length, _ = x.shape
        return self.out_proj(x.transpose(1, 2).reshape(batch, length, self.dim))


class DenseSelfAttention(_QKVAttention):
    """Full attention used by the matched Dense Transformer."""

    def forward(self, x: torch.Tensor, *, return_trace: bool = False):
        q, k, v = self._split(x)
        started = time.perf_counter()
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        attention_seconds = time.perf_counter() - started
        output = self._merge(out)
        if not return_trace:
            return output
        trace = AttentionTrace(
            indices=torch.arange(x.shape[1], device=x.device).view(1, 1, -1).expand(x.shape[0], self.heads, -1),
            selection_seconds=0.0,
            attention_seconds=attention_seconds,
            scatter_seconds=0.0,
        )
        return output, trace


class RevisitableSparseAttention(_QKVAttention):
    """Per-head Q/K/V selection with reversible scatter and residual support.

    The caller adds the returned full-length attention output to the block
    residual. Unselected tokens therefore receive zero attention contribution
    at this layer but remain present for the next layer's fresh scoring pass.
    """

    def __init__(self, dim: int, heads: int, budget: float, dropout: float = 0.0) -> None:
        super().__init__(dim, heads, dropout)
        if not 0.0 < budget <= 1.0:
            raise ValueError("budget must be in (0, 1]")
        self.budget = float(budget)
        self.scorer = nn.Linear(dim, heads)

    def select_indices(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        started = time.perf_counter()
        batch, length, _ = x.shape
        if length < 2:
            raise ValueError("ReSA requires a CLS token plus at least one patch token")
        patch_count = length - 1
        selected_patch_count = min(patch_count, max(1, math.ceil(patch_count * self.budget)))
        scores = self.scorer(x[:, 1:]).transpose(1, 2)  # [B,H,N-1]
        patch_indices = scores.topk(selected_patch_count, dim=-1, largest=True, sorted=False).indices + 1
        cls_indices = torch.zeros(batch, self.heads, 1, dtype=torch.long, device=x.device)
        indices = torch.cat([cls_indices, patch_indices], dim=-1).sort(dim=-1).values
        return indices, time.perf_counter() - started

    def forward(self, x: torch.Tensor, *, return_trace: bool = False):
        q, k, v = self._split(x)
        indices, selection_seconds = self.select_indices(x)
        expanded = indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        selected_q = torch.gather(q, dim=2, index=expanded)
        selected_k = torch.gather(k, dim=2, index=expanded)
        selected_v = torch.gather(v, dim=2, index=expanded)

        started = time.perf_counter()
        selected_out = F.scaled_dot_product_attention(
            selected_q,
            selected_k,
            selected_v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attention_seconds = time.perf_counter() - started

        started = time.perf_counter()
        full_out = torch.zeros_like(q)
        full_out.scatter_(2, expanded, selected_out)
        output = self._merge(full_out)
        scatter_seconds = time.perf_counter() - started
        if not return_trace:
            return output
        return output, AttentionTrace(indices, selection_seconds, attention_seconds, scatter_seconds)
