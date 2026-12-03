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
    qkv_projection_seconds: float
    selection_seconds: float
    attention_seconds: float
    scatter_output_projection_seconds: float

    @property
    def scatter_seconds(self) -> float:
        """Backward-compatible alias for the scatter/output-projection stage."""
        return self.scatter_output_projection_seconds


def _timed(device: torch.device, function):
    """Time a region with CUDA events on GPU and perf_counter on CPU."""
    if device.type == "cuda":
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record()
        value = function()
        finished.record()
        finished.synchronize()
        return value, started.elapsed_time(finished) / 1000.0
    started = time.perf_counter()
    value = function()
    return value, time.perf_counter() - started


class _QKVAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        # No bias: a zero scattered attention tensor must remain a strict zero
        # contribution for tokens omitted by every head.
        self.out_proj = nn.Linear(dim, dim, bias=False)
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
        if return_trace:
            (q, k, v), qkv_seconds = _timed(x.device, lambda: self._split(x))
            out, attention_seconds = _timed(
                x.device,
                lambda: F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0),
            )
            output, scatter_seconds = _timed(x.device, lambda: self._merge(out))
        else:
            q, k, v = self._split(x)
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
            output = self._merge(out)
        if not return_trace:
            return output
        trace = AttentionTrace(
            indices=torch.arange(x.shape[1], device=x.device).view(1, 1, -1).expand(x.shape[0], self.heads, -1),
            qkv_projection_seconds=qkv_seconds,
            selection_seconds=0.0,
            attention_seconds=attention_seconds,
            scatter_output_projection_seconds=scatter_seconds,
        )
        return output, trace


class RevisitableSparseAttention(_QKVAttention):
    """Per-head Q/K/V selection with reversible scatter and residual support.

    The caller adds the returned full-length attention output to the block
    residual. Unselected tokens therefore receive zero attention contribution
    at this layer but remain present for the next layer's fresh scoring pass.
    """

    def __init__(self, dim: int, heads: int, budget: float, dropout: float = 0.0, selection_temperature: float = 1.0) -> None:
        super().__init__(dim, heads, dropout)
        if not 0.0 < budget <= 1.0:
            raise ValueError("budget must be in (0, 1]")
        if selection_temperature <= 0.0:
            raise ValueError("selection_temperature must be positive")
        self.budget = float(budget)
        self.selection_temperature = float(selection_temperature)
        # A shared bias shifts every patch score in a head equally. It cancels
        # in the softmax and cannot affect Top-K, so it is not a meaningful
        # selection parameter.
        self.scorer = nn.Linear(dim, heads, bias=False)

    def select_indices(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        started = time.perf_counter()
        batch, length, _ = x.shape
        if length < 2:
            raise ValueError("ReSA requires a CLS token plus at least one patch token")
        patch_count = length - 1
        selected_patch_count = min(patch_count, max(1, math.ceil(patch_count * self.budget)))
        scores = self.scorer(x[:, 1:]).transpose(1, 2)  # [B,H,N-1]
        patch_indices = scores.topk(selected_patch_count, dim=-1, largest=True, sorted=False).indices
        patch_indices = patch_indices.sort(dim=-1).values + 1
        cls_indices = torch.zeros(batch, self.heads, 1, dtype=torch.long, device=x.device)
        indices = torch.cat([cls_indices, patch_indices], dim=-1)
        return indices, time.perf_counter() - started

    def _select_with_straight_through_gate(self, x: torch.Tensor) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
        """Return hard indices plus a forward-one/backward-soft gate.

        Top-k indices remain discrete and deterministic in the forward pass.
        The gate is exactly one in the forward pass, while its backward path
        follows the scorer softmax. Because each selected probability depends on
        all patch scores, selected-token attention produces a surrogate gradient
        for every patch score without changing the hard selected set at
        inference.
        """
        started = time.perf_counter()
        batch, length, _ = x.shape
        if length < 2:
            raise ValueError("ReSA requires a CLS token plus at least one patch token")
        patch_count = length - 1
        selected_patch_count = min(patch_count, max(1, math.ceil(patch_count * self.budget)))
        scores = self.scorer(x[:, 1:]).transpose(1, 2)
        patch_indices = scores.topk(selected_patch_count, dim=-1, largest=True, sorted=False).indices
        patch_indices = patch_indices.sort(dim=-1).values
        cls_indices = torch.zeros(batch, self.heads, 1, dtype=torch.long, device=x.device)
        sorted_patch_indices = patch_indices + 1
        indices = torch.cat([cls_indices, sorted_patch_indices], dim=-1)
        probabilities = F.softmax(scores / self.selection_temperature, dim=-1)
        selected_probabilities = torch.gather(probabilities, dim=-1, index=patch_indices)
        cls_gate = torch.ones(batch, self.heads, 1, dtype=selected_probabilities.dtype, device=x.device)
        soft_gate = torch.cat([cls_gate, selected_probabilities], dim=-1)
        hard_gate = torch.ones_like(soft_gate)
        straight_through_gate = hard_gate + soft_gate - soft_gate.detach()
        return indices, time.perf_counter() - started, straight_through_gate, soft_gate

    def forward(self, x: torch.Tensor, *, return_trace: bool = False):
        if return_trace:
            (q, k, v), qkv_seconds = _timed(x.device, lambda: self._split(x))
            (indices, selection_seconds, straight_through_gate, _), selection_seconds = _timed(
                x.device, lambda: self._select_with_straight_through_gate(x)
            )
        else:
            q, k, v = self._split(x)
            indices, selection_seconds, straight_through_gate, _ = self._select_with_straight_through_gate(x)
        expanded = indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        gate = straight_through_gate.unsqueeze(-1)
        selected_q = torch.gather(q, dim=2, index=expanded) * gate
        selected_k = torch.gather(k, dim=2, index=expanded) * gate
        selected_v = torch.gather(v, dim=2, index=expanded) * gate

        if return_trace:
            selected_out, attention_seconds = _timed(
                x.device,
                lambda: F.scaled_dot_product_attention(
                    selected_q,
                    selected_k,
                    selected_v,
                    dropout_p=self.dropout if self.training else 0.0,
                ),
            )
            output, scatter_seconds = _timed(
                x.device,
                lambda: self._merge(torch.zeros_like(q).scatter_(2, expanded, selected_out)),
            )
        else:
            selected_out = F.scaled_dot_product_attention(
                selected_q,
                selected_k,
                selected_v,
                dropout_p=self.dropout if self.training else 0.0,
            )
            full_out = torch.zeros_like(q)
            full_out.scatter_(2, expanded, selected_out)
            output = self._merge(full_out)
        if not return_trace:
            return output
        return output, AttentionTrace(indices, qkv_seconds, selection_seconds, attention_seconds, scatter_seconds)
