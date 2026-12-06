"""ReSA-MIL v0.1 scorer refinement.

The sparse Q/K/V gather, attention, scatter, residual semantics, and hard
Top-K ordering are inherited from v0. Only the selection score is changed to
include an explicit Patch--CLS interaction.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..v0.attention import RevisitableSparseAttention


class GlobalConditionedRevisitableSparseAttention(RevisitableSparseAttention):
    """v0 sparse attention with a Patch--global-CLS conditioned scorer.

    For head h and patch i, the score is

        local(z_i) + gamma_h * patch_factor(z_i) * global_factor(CLS).

    The interaction varies across patches and therefore can change Top-K. A
    patch-independent CLS bias is intentionally not used.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        budget: float,
        dropout: float = 0.0,
        selection_temperature: float = 1.0,
        interaction_init: float = 0.1,
    ) -> None:
        super().__init__(dim, heads, budget, dropout, selection_temperature)
        self.patch_interaction = nn.Linear(dim, heads, bias=False)
        self.global_interaction = nn.Linear(dim, heads, bias=False)
        self.interaction_scale = nn.Parameter(torch.full((heads,), float(interaction_init)))

    def _scores(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] < 2:
            raise ValueError("Expected [B, CLS+patches, D] with at least one patch")
        patch_state = x[:, 1:]
        cls_state = x[:, 0]
        local = self.scorer(patch_state).transpose(1, 2)
        patch_factor = self.patch_interaction(patch_state).transpose(1, 2)
        global_factor = self.global_interaction(cls_state).unsqueeze(-1)
        scale = self.interaction_scale.view(1, -1, 1)
        return local + scale * patch_factor * global_factor

    def select_indices(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        started = time.perf_counter()
        batch, length, _ = x.shape
        if length < 2:
            raise ValueError("ReSA requires a CLS token plus at least one patch token")
        patch_count = length - 1
        selected_patch_count = min(patch_count, max(1, math.ceil(patch_count * self.budget)))
        scores = self._scores(x)
        patch_indices = scores.topk(selected_patch_count, dim=-1, largest=True, sorted=False).indices
        patch_indices = patch_indices.sort(dim=-1).values + 1
        cls_indices = torch.zeros(batch, self.heads, 1, dtype=torch.long, device=x.device)
        return torch.cat([cls_indices, patch_indices], dim=-1), time.perf_counter() - started

    def _select_with_straight_through_gate(self, x: torch.Tensor):
        started = time.perf_counter()
        batch, length, _ = x.shape
        if length < 2:
            raise ValueError("ReSA requires a CLS token plus at least one patch token")
        patch_count = length - 1
        selected_patch_count = min(patch_count, max(1, math.ceil(patch_count * self.budget)))
        scores = self._scores(x)
        patch_indices = scores.topk(selected_patch_count, dim=-1, largest=True, sorted=False).indices
        patch_indices = patch_indices.sort(dim=-1).values
        sorted_patch_indices = patch_indices + 1
        cls_indices = torch.zeros(batch, self.heads, 1, dtype=torch.long, device=x.device)
        indices = torch.cat([cls_indices, sorted_patch_indices], dim=-1)
        probabilities = F.softmax(scores / self.selection_temperature, dim=-1)
        selected_probabilities = torch.gather(probabilities, dim=-1, index=patch_indices)
        cls_gate = torch.ones(batch, self.heads, 1, dtype=selected_probabilities.dtype, device=x.device)
        soft_gate = torch.cat([cls_gate, selected_probabilities], dim=-1)
        hard_gate = torch.ones_like(soft_gate)
        straight_through_gate = hard_gate + soft_gate - soft_gate.detach()
        return indices, time.perf_counter() - started, straight_through_gate, soft_gate

