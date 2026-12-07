"""Sparse attention primitives for ReSA-MIL v2.

The v2 selector keeps the v0 hard per-head Top-K behaviour, but records the
patch-only score and mask selected at each layer.  A later layer consumes the
immediately preceding record as an additive scorer feature; it never uses the
record to remove candidates from the next Top-K operation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SelectionHistory:
    """Patch-only selection state for one layer.

    ``scores`` and ``selection_mask`` use the same patch coordinate system:
    ``[..., i]`` is patch ``i`` in the original input sequence, excluding CLS.
    Keeping CLS out of this structure makes accidental CLS/history mixing
    impossible at the scorer boundary.
    """

    scores: torch.Tensor
    selection_mask: torch.Tensor
    layer_index: int

    def validate(self, batch: int, heads: int, patches: int) -> None:
        expected = (batch, heads, patches)
        if tuple(self.scores.shape) != expected:
            raise ValueError(f"history scores must have shape {expected}, got {tuple(self.scores.shape)}")
        if tuple(self.selection_mask.shape) != expected:
            raise ValueError(
                f"history selection_mask must have shape {expected}, got {tuple(self.selection_mask.shape)}"
            )
        if self.selection_mask.dtype != torch.bool:
            raise TypeError("history selection_mask must be boolean")


def normalize_history_scores(
    scores: torch.Tensor,
    valid_patch_mask: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Standardize scores independently for every WSI and head.

    The reduction is over the patch axis only.  A zero-variance WSI/head is
    mapped to zero rather than producing NaN.  ``valid_patch_mask`` is useful
    for padded batches, although the model's normal smoke path uses one bag at
    a time and therefore has no padding.
    """

    if scores.ndim != 3:
        raise ValueError(f"scores must be [B,H,P], got {tuple(scores.shape)}")
    if valid_patch_mask is None:
        valid = torch.ones(scores.shape[0], scores.shape[-1], dtype=torch.bool, device=scores.device)
    else:
        if valid_patch_mask.shape != (scores.shape[0], scores.shape[-1]):
            raise ValueError("valid_patch_mask must be [B,P]")
        valid = valid_patch_mask.to(device=scores.device, dtype=torch.bool)
    valid_f = valid[:, None, :].to(dtype=scores.dtype)
    count = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    masked_scores = scores * valid_f
    mean = masked_scores.sum(dim=-1, keepdim=True) / count
    centered = (scores - mean) * valid_f
    variance = (centered.square().sum(dim=-1, keepdim=True) / count)
    std = variance.sqrt()
    normalized = torch.where(std > eps, centered / std.clamp_min(eps), torch.zeros_like(centered))
    return normalized * valid_f


@dataclass
class AttentionTrace:
    indices: torch.Tensor
    scores: torch.Tensor
    selection_mask: torch.Tensor
    layer_index: int
    history_scores: torch.Tensor | None
    history_mask: torch.Tensor | None
    normalized_history_scores: torch.Tensor | None
    qkv_projection_seconds: float
    selection_seconds: float
    attention_seconds: float
    scatter_output_projection_seconds: float

    @property
    def scatter_seconds(self) -> float:
        return self.scatter_output_projection_seconds


def _timed(device: torch.device, function):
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
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = float(dropout)

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, length, _ = x.shape
        return self.out_proj(x.transpose(1, 2).reshape(batch, length, self.dim))


class DenseSelfAttentionV2(_QKVAttention):
    """Matched dense control used for the parameter/time audit."""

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
            scores=torch.empty(x.shape[0], self.heads, max(x.shape[1] - 1, 0), device=x.device),
            selection_mask=torch.ones(
                x.shape[0], self.heads, max(x.shape[1] - 1, 0), dtype=torch.bool, device=x.device
            ),
            layer_index=-1,
            history_scores=None,
            history_mask=None,
            normalized_history_scores=None,
            qkv_projection_seconds=qkv_seconds,
            selection_seconds=0.0,
            attention_seconds=attention_seconds,
            scatter_output_projection_seconds=scatter_seconds,
        )
        return output, trace


class RevisitableSparseAttentionV2(_QKVAttention):
    """Per-head sparse attention with explicit previous-layer history."""

    def __init__(
        self,
        dim: int,
        heads: int,
        budget: float,
        dropout: float = 0.0,
        selection_temperature: float = 1.0,
        layer_index: int = 0,
    ) -> None:
        super().__init__(dim, heads, dropout)
        if not 0.0 < budget <= 1.0:
            raise ValueError("budget must be in (0, 1]")
        if selection_temperature <= 0.0:
            raise ValueError("selection_temperature must be positive")
        if layer_index < 0:
            raise ValueError("layer_index must be non-negative")
        self.budget = float(budget)
        self.selection_temperature = float(selection_temperature)
        self.layer_index = int(layer_index)
        self.history_enabled = self.layer_index > 0
        self.scorer = nn.Linear(dim, heads, bias=False)
        if self.history_enabled:
            self.alpha = nn.Parameter(torch.zeros(heads))
            self.beta = nn.Parameter(torch.zeros(heads))

    def _effective_scores(
        self,
        x: torch.Tensor,
        history: SelectionHistory | None,
        valid_patch_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        scores = self.scorer(x[:, 1:]).transpose(1, 2)
        if history is None:
            if self.history_enabled:
                raise ValueError(f"layer {self.layer_index} requires previous-layer selection history")
            return scores, None
        if not self.history_enabled:
            raise ValueError("layer 0 cannot consume selection history")
        history.validate(x.shape[0], self.heads, x.shape[1] - 1)
        if history.scores.device != x.device:
            raise ValueError("history must be on the same device as the current representation")
        normalized = normalize_history_scores(history.scores, valid_patch_mask)
        effective = (
            scores
            + self.alpha.view(1, -1, 1) * normalized
            + self.beta.view(1, -1, 1) * history.selection_mask.to(dtype=scores.dtype)
        )
        return effective, normalized

    def _select_with_straight_through_gate(
        self,
        x: torch.Tensor,
        history: SelectionHistory | None = None,
        valid_patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        started = time.perf_counter()
        batch, length, _ = x.shape
        if length < 2:
            raise ValueError("ReSA requires a CLS token plus at least one patch token")
        patches = length - 1
        if valid_patch_mask is None:
            valid_patch_mask = torch.ones(batch, patches, dtype=torch.bool, device=x.device)
        if valid_patch_mask.shape != (batch, patches):
            raise ValueError("valid_patch_mask must be [B,P]")
        if not bool(valid_patch_mask.all()):
            raise ValueError("V2 attention requires an unpadded common sequence; pass one bag at a time")
        selected_patch_count = min(patches, max(1, math.ceil(patches * self.budget)))
        scores, normalized_history = self._effective_scores(x, history, valid_patch_mask)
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
        selection_mask = torch.zeros(batch, self.heads, patches, dtype=torch.bool, device=x.device)
        selection_mask.scatter_(2, patch_indices, True)
        return (
            indices,
            time.perf_counter() - started,
            straight_through_gate,
            soft_gate,
            scores,
            normalized_history,
        )

    def select_indices(
        self,
        x: torch.Tensor,
        history: SelectionHistory | None = None,
        valid_patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        result = self._select_with_straight_through_gate(x, history, valid_patch_mask)
        return result[0], result[1]

    def forward(
        self,
        x: torch.Tensor,
        history: SelectionHistory | None = None,
        *,
        return_trace: bool = False,
    ):
        if return_trace:
            (q, k, v), qkv_seconds = _timed(x.device, lambda: self._split(x))
            (
                indices,
                selection_seconds,
                straight_through_gate,
                _,
                scores,
                normalized_history,
            ), _ = _timed(
                x.device,
                lambda: self._select_with_straight_through_gate(x, history),
            )
        else:
            q, k, v = self._split(x)
            (
                indices,
                selection_seconds,
                straight_through_gate,
                _,
                scores,
                normalized_history,
            ) = self._select_with_straight_through_gate(x, history)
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
        current_mask = torch.zeros(x.shape[0], self.heads, x.shape[1] - 1, dtype=torch.bool, device=x.device)
        current_mask.scatter_(2, indices[..., 1:] - 1, True)
        trace = AttentionTrace(
            indices=indices,
            scores=scores,
            selection_mask=current_mask,
            layer_index=self.layer_index,
            history_scores=None if history is None else history.scores,
            history_mask=None if history is None else history.selection_mask,
            normalized_history_scores=normalized_history,
            qkv_projection_seconds=qkv_seconds,
            selection_seconds=selection_seconds,
            attention_seconds=attention_seconds,
            scatter_output_projection_seconds=scatter_seconds,
        )
        return output, trace
