"""Attention-derived scoring with a learned/random hybrid selector.

This module is intentionally isolated from the historical V0/V1 modules.  It
implements the sparse execution contract used by the new architecture
experiment:

* all patch keys are computed for CLS-query scoring;
* patch queries and values are computed only for selected patches;
* selected Q/K/V are gathered synchronously per head;
* the sparse output is scattered back to the full sequence; and
* unselected tokens remain available through the caller's residual path.

The implementation does not construct a dense ``[B, H, N, N]`` attention
matrix.  ``scaled_dot_product_attention`` only receives the selected token
sequence.
"""

from __future__ import annotations

import math
import hashlib
import time
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HybridAttentionTrace:
    """Inspectable execution and selection metadata."""

    indices: torch.Tensor
    learned_patch_indices: torch.Tensor
    random_patch_indices: torch.Tensor
    qkv_projection_seconds: float
    selection_seconds: float
    attention_seconds: float
    scatter_output_projection_seconds: float
    k_all_shape: tuple[int, ...]
    selected_q_shape: tuple[int, ...]
    selected_k_shape: tuple[int, ...]
    selected_v_shape: tuple[int, ...]
    attention_shape: tuple[int, ...]
    full_attention_matrix_materialized: bool
    key_projection_scope: str
    profiling_enabled: bool

    @property
    def scatter_seconds(self) -> float:
        return self.scatter_output_projection_seconds

    @property
    def selected_patch_count(self) -> int:
        return int(self.indices.shape[-1] - 1)

    @property
    def learned_patch_count(self) -> int:
        return int(self.learned_patch_indices.shape[-1])

    @property
    def random_patch_count(self) -> int:
        return int(self.random_patch_indices.shape[-1])


def _timed(device: torch.device, function, *, enabled: bool = False):
    """Run normally by default; synchronize only in explicit profiling mode."""

    if not enabled:
        return function(), 0.0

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


class AttentionDerivedHybridSparseAttention(nn.Module):
    """Per-head sparse attention with configurable scoring and selection.

    ``scorer_mode`` is one of ``linear``, ``cls_attention`` or ``random``.
    ``selection_mode`` is one of ``topk``, ``hybrid`` or ``random``.  The
    hybrid mode takes ``ceil(total_budget * hybrid_learned_fraction)`` learned
    patches and samples the remainder without replacement from its complement.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        budget: float,
        dropout: float = 0.0,
        selection_temperature: float = 1.0,
        scorer_mode: str = "cls_attention",
        selection_mode: str = "topk",
        hybrid_learned_fraction: float = 0.5,
        selection_seed: int = 0,
        layer_index: int = 0,
        selection_gradient: str = "ste",
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        if not 0.0 < budget <= 1.0:
            raise ValueError("budget must be in (0, 1]")
        if selection_temperature <= 0.0:
            raise ValueError("selection_temperature must be positive")
        if scorer_mode not in {"linear", "cls_attention", "random"}:
            raise ValueError(f"unknown scorer_mode={scorer_mode}")
        if selection_mode not in {"topk", "hybrid", "random"}:
            raise ValueError(f"unknown selection_mode={selection_mode}")
        if not 0.0 < hybrid_learned_fraction <= 1.0:
            raise ValueError("hybrid_learned_fraction must be in (0, 1]")
        if selection_gradient not in {"ste", "detached"}:
            raise ValueError("selection_gradient must be 'ste' or 'detached'")

        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.budget = float(budget)
        self.dropout = float(dropout)
        self.selection_temperature = float(selection_temperature)
        self.scorer_mode = scorer_mode
        self.selection_mode = selection_mode
        self.hybrid_learned_fraction = float(hybrid_learned_fraction)
        self.selection_seed = int(selection_seed)
        self.layer_index = int(layer_index)
        self.selection_gradient = selection_gradient

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        if scorer_mode == "linear":
            self.linear_scorer = nn.Linear(dim, heads, bias=False)
        else:
            self.linear_scorer = None

    def _project_heads(self, projected: torch.Tensor) -> torch.Tensor:
        batch, length, _ = projected.shape
        return projected.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def _score(self, x: torch.Tensor) -> torch.Tensor:
        """Return patch scores with shape ``[B, H, N_patch]``."""

        patches = x[:, 1:]
        if self.scorer_mode == "linear":
            assert self.linear_scorer is not None
            return self.linear_scorer(patches).transpose(1, 2)
        if self.scorer_mode == "random":
            return torch.rand(
                x.shape[0], self.heads, patches.shape[1], device=x.device, dtype=x.dtype
            )
        cls_q = self._headwise_project_tokens(x[:, :1], self.q_proj).squeeze(2)
        patch_k = self._headwise_project_tokens(patches, self.k_proj)
        return torch.einsum("bhd,bhnd->bhn", cls_q, patch_k) / math.sqrt(self.head_dim)

    def _evaluation_seed(self, slide_id: str | None, head: int) -> int:
        """Derive a stable stream from seed, slide, layer and head."""

        token = f"{self.selection_seed}|{slide_id or '__unspecified__'}|{self.layer_index}|{head}"
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % (2**63 - 1)

    def _evaluation_generator(self, device: torch.device, slide_id: str | None, head: int) -> torch.Generator:
        generator = torch.Generator(device=device)
        generator.manual_seed(self._evaluation_seed(slide_id, head))
        return generator

    @staticmethod
    def _normalize_slide_ids(slide_ids: Sequence[str] | str | None, batch: int) -> list[str | None]:
        if slide_ids is None:
            return [None] * batch
        if isinstance(slide_ids, str):
            if batch != 1:
                raise ValueError("a scalar slide_id is valid only for batch_size=1")
            return [slide_ids]
        values = [str(value) for value in slide_ids]
        if len(values) != batch:
            raise ValueError(f"slide_ids must have {batch} values, got {len(values)}")
        return values

    def _random_complement(
        self,
        scores: torch.Tensor,
        learned_indices: torch.Tensor,
        random_count: int,
        slide_ids: list[str | None],
    ) -> torch.Tensor:
        if random_count == 0:
            return torch.empty(
                scores.shape[0], self.heads, 0, dtype=torch.long, device=scores.device
            )
        batch, heads, patch_count = scores.shape
        result = torch.empty(batch, heads, random_count, dtype=torch.long, device=scores.device)
        for b in range(batch):
            for head in range(heads):
                allowed = torch.ones(patch_count, dtype=torch.bool, device=scores.device)
                allowed[learned_indices[b, head]] = False
                candidates = torch.nonzero(allowed, as_tuple=False).flatten()
                if candidates.numel() < random_count:
                    raise RuntimeError("hybrid random branch has too few complement patches")
                if self.training:
                    permutation = torch.randperm(candidates.numel(), device=scores.device)
                else:
                    generator = self._evaluation_generator(scores.device, slide_ids[b], head)
                    permutation = torch.randperm(candidates.numel(), generator=generator, device=scores.device)
                result[b, head] = candidates[permutation[:random_count]]
        return result

    def select_indices(
        self,
        x: torch.Tensor,
        scores: torch.Tensor | None = None,
        slide_ids: Sequence[str] | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return full indices, STE gate, learned indices and random indices."""

        batch, length, _ = x.shape
        if length < 2:
            raise ValueError("hybrid ReSA requires CLS plus at least one patch")
        patch_count = length - 1
        total = min(patch_count, max(1, math.ceil(patch_count * self.budget)))
        normalized_slide_ids = self._normalize_slide_ids(slide_ids, batch)
        if scores is None:
            scores = self._score(x)

        if self.selection_mode == "random":
            learned_count = 0
            random_count = total
            learned = torch.empty(batch, self.heads, 0, dtype=torch.long, device=x.device)
            random = torch.empty(batch, self.heads, total, dtype=torch.long, device=x.device)
            for b in range(batch):
                for head in range(self.heads):
                    if self.training:
                        permutation = torch.randperm(patch_count, device=x.device)
                    else:
                        generator = self._evaluation_generator(x.device, normalized_slide_ids[b], head)
                        permutation = torch.randperm(patch_count, generator=generator, device=x.device)
                    random[b, head] = permutation[:total]
        else:
            learned_count = total if self.selection_mode == "topk" else min(total, max(1, math.ceil(total * self.hybrid_learned_fraction)))
            random_count = total - learned_count
            learned = scores.topk(learned_count, dim=-1, largest=True, sorted=False).indices
            random = self._random_complement(scores, learned, random_count, normalized_slide_ids)

        patch_indices = torch.cat([learned, random], dim=-1)
        if patch_indices.shape[-1] > 1:
            patch_indices = patch_indices.sort(dim=-1).values
        sorted_learned = learned.sort(dim=-1).values if learned.shape[-1] > 1 else learned
        sorted_random = random.sort(dim=-1).values if random.shape[-1] > 1 else random
        patch_indices = patch_indices + 1
        sorted_learned = sorted_learned + 1
        sorted_random = sorted_random + 1
        cls_indices = torch.zeros(batch, self.heads, 1, dtype=torch.long, device=x.device)
        indices = torch.cat([cls_indices, patch_indices], dim=-1)

        if self.selection_mode == "random" or self.scorer_mode == "random":
            soft_patch = torch.ones(batch, self.heads, total, dtype=x.dtype, device=x.device)
        else:
            probabilities = F.softmax(scores / self.selection_temperature, dim=-1)
            gathered = torch.gather(probabilities, -1, patch_indices - 1)
            soft_patch = gathered if self.selection_gradient == "ste" else gathered.detach()
        cls_gate = torch.ones(batch, self.heads, 1, dtype=x.dtype, device=x.device)
        soft_gate = torch.cat([cls_gate, soft_patch], dim=-1)
        hard_gate = torch.ones_like(soft_gate)
        straight_through_gate = hard_gate + soft_gate - soft_gate.detach()
        return indices, straight_through_gate, sorted_learned, sorted_random

    def _headwise_projection(self, states: torch.Tensor, projection: nn.Linear) -> torch.Tensor:
        """Project ``[B,H,T,D]`` using only each head's ``D -> d_head`` rows."""

        if states.ndim != 4 or states.shape[1] != self.heads or states.shape[-1] != self.dim:
            raise ValueError(f"Expected selected states [B,{self.heads},T,{self.dim}], got {tuple(states.shape)}")
        weight = projection.weight.reshape(self.heads, self.head_dim, self.dim)
        projected = torch.einsum("bhtd,hkd->bhtk", states, weight)
        if projection.bias is not None:
            projected = projected + projection.bias.reshape(1, self.heads, 1, self.head_dim)
        return projected

    def _headwise_project_tokens(self, states: torch.Tensor, projection: nn.Linear) -> torch.Tensor:
        """Project ``[B,T,D]`` to per-head ``[B,H,T,d_head]`` without D output."""

        if states.ndim != 3 or states.shape[-1] != self.dim:
            raise ValueError(f"Expected tokens [B,T,{self.dim}], got {tuple(states.shape)}")
        weight = projection.weight.reshape(self.heads, self.head_dim, self.dim)
        projected = torch.einsum("btd,hkd->bhtk", states, weight)
        if projection.bias is not None:
            projected = projected + projection.bias.reshape(1, self.heads, 1, self.head_dim)
        return projected

    def _selected_projection(self, states: torch.Tensor, projection: nn.Linear) -> torch.Tensor:
        """Head-wise projection with the original Linear weight/bias semantics."""

        return self._headwise_projection(states, projection)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_trace: bool = False,
        profile: bool = False,
        slide_ids: Sequence[str] | str | None = None,
    ):
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected x [B,N,{self.dim}], got {tuple(x.shape)}")
        device = x.device
        batch, length, _ = x.shape

        # CLS-derived scoring is the only variant that needs all patch keys
        # before selection. Linear/random scoring can select first and project
        # K only for the selected tokens, which is the real sparse-QKV path.
        k_all = None
        q_cls = None
        key_projection_scope = "selected_only"
        if self.scorer_mode == "cls_attention":
            k_all, key_seconds = _timed(device, lambda: self._headwise_project_tokens(x, self.k_proj), enabled=profile)
            key_projection_scope = "all_tokens_for_cls_scoring"
        else:
            key_seconds = 0.0
        (scores, q_cls), selection_seconds = _timed(device, lambda: self._score_from_k(x, k_all), enabled=profile)
        (indices, gate, learned, random), selection_extra = _timed(
            device, lambda: self.select_indices(x, scores, slide_ids=slide_ids), enabled=profile
        )
        selection_seconds += selection_extra

        batch_indices = torch.arange(batch, device=device).view(batch, 1, 1).expand_as(indices)
        selected_states = x[batch_indices, indices]
        gate_full = gate.unsqueeze(-1)
        selected_states = selected_states * gate_full
        if k_all is None:
            selected_k, selected_k_seconds = _timed(
                device, lambda: self._selected_projection(selected_states, self.k_proj), enabled=profile
            )
        else:
            selected_k, selected_k_seconds = _timed(
                device,
                lambda: torch.gather(
                    k_all,
                    2,
                    indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim),
                ) * gate.unsqueeze(-1),
                enabled=profile,
            )
        if q_cls is None:
            selected_q_cls = self._selected_projection(selected_states[:, :, :1], self.q_proj)
        else:
            selected_q_cls = q_cls.unsqueeze(2)
        selected_q_patches, selected_qv_seconds = _timed(
            device, lambda: self._selected_projection(selected_states[:, :, 1:], self.q_proj), enabled=profile
        )
        selected_q = torch.cat([selected_q_cls, selected_q_patches], dim=2)
        selected_v, selected_v_seconds = _timed(
            device, lambda: self._selected_projection(selected_states, self.v_proj), enabled=profile
        )
        qkv_seconds = key_seconds + selected_k_seconds + selected_qv_seconds + selected_v_seconds

        def do_attention():
            return F.scaled_dot_product_attention(
                selected_q,
                selected_k,
                selected_v,
                dropout_p=self.dropout if self.training else 0.0,
            )

        selected_out, attention_seconds = _timed(device, do_attention, enabled=profile)
        def scatter_and_project():
            full_out = torch.zeros(batch, self.heads, length, self.head_dim, dtype=x.dtype, device=device)
            full_out.scatter_(2, indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim), selected_out)
            merged = full_out.transpose(1, 2).reshape(batch, length, self.dim)
            return self.out_proj(merged)

        output, scatter_seconds = _timed(device, scatter_and_project, enabled=profile)
        if not return_trace:
            return output
        trace = HybridAttentionTrace(
            indices=indices,
            learned_patch_indices=learned,
            random_patch_indices=random,
            qkv_projection_seconds=qkv_seconds,
            selection_seconds=selection_seconds,
            attention_seconds=attention_seconds,
            scatter_output_projection_seconds=scatter_seconds,
            k_all_shape=tuple(k_all.shape) if k_all is not None else tuple(),
            selected_q_shape=tuple(selected_q.shape),
            selected_k_shape=tuple(selected_k.shape),
            selected_v_shape=tuple(selected_v.shape),
            attention_shape=(batch, self.heads, indices.shape[-1], indices.shape[-1]),
            full_attention_matrix_materialized=False,
            key_projection_scope=key_projection_scope,
            profiling_enabled=profile,
        )
        return output, trace

    def _score_from_k(self, x: torch.Tensor, k_all: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return scores and a reusable CLS query when attention scoring is active."""
        if self.scorer_mode == "linear":
            assert self.linear_scorer is not None
            return self.linear_scorer(x[:, 1:]).transpose(1, 2), None
        if self.scorer_mode == "random":
            return torch.zeros(x.shape[0], self.heads, x.shape[1] - 1, device=x.device, dtype=x.dtype), None
        if k_all is None:
            raise RuntimeError("CLS attention scoring requires all patch keys")
        q_cls = self._headwise_project_tokens(x[:, :1], self.q_proj).squeeze(2)
        scores = torch.einsum("bhd,bhnd->bhn", q_cls, k_all[:, :, 1:]) / math.sqrt(self.head_dim)
        return scores, q_cls


def copy_dense_attention_weights(dense_attention: nn.Module, hybrid_attention: AttentionDerivedHybridSparseAttention) -> None:
    """Copy a V0 fused-QKV attention state into split Q/K/V projections."""

    if not hasattr(dense_attention, "qkv") or not hasattr(dense_attention, "out_proj"):
        raise TypeError("dense_attention must expose qkv and out_proj")
    with torch.no_grad():
        q_weight, k_weight, v_weight = dense_attention.qkv.weight.chunk(3, dim=0)
        q_bias, k_bias, v_bias = dense_attention.qkv.bias.chunk(3, dim=0)
        hybrid_attention.q_proj.weight.copy_(q_weight)
        hybrid_attention.k_proj.weight.copy_(k_weight)
        hybrid_attention.v_proj.weight.copy_(v_weight)
        hybrid_attention.q_proj.bias.copy_(q_bias)
        hybrid_attention.k_proj.bias.copy_(k_bias)
        hybrid_attention.v_proj.bias.copy_(v_bias)
        hybrid_attention.out_proj.weight.copy_(dense_attention.out_proj.weight)

