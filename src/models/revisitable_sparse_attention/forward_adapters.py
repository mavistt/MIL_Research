"""Non-training multiclass forward adapters for the existing MIL models.

The repository's historical Mean Pooling and TorchMIL ABMIL wrappers expose a
single binary logit.  Phase 2A needs only a forward-compatibility check for the
2-class NSCLC and 3-class RCC tasks, not a new baseline implementation.  These
adapters reuse the existing pooling/attention modules and replace only the
classifier head for an untrained shape smoke test.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..abmil.model import TorchMILABMIL
from ..mean_pooling.model import MeanPoolingMIL


class MulticlassMeanPoolingSmoke(nn.Module):
    """Existing MeanPoolingMIL pooling with an untrained multiclass head."""

    def __init__(self, input_dim: int, n_classes: int) -> None:
        super().__init__()
        if n_classes < 2:
            raise ValueError("n_classes must be at least 2 for the smoke adapter")
        self.base = MeanPoolingMIL(input_dim=input_dim)
        self.base.classifier = nn.Linear(input_dim, n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1).to(dtype=x.dtype)
        pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.base.classifier(self.base.dropout(pooled))


class MulticlassABMILSmoke(nn.Module):
    """Existing TorchMIL ABMIL attention with an untrained multiclass head."""

    def __init__(self, input_dim: int, att_dim: int, gated: bool, n_classes: int) -> None:
        super().__init__()
        if n_classes < 2:
            raise ValueError("n_classes must be at least 2 for the smoke adapter")
        self.base = TorchMILABMIL(
            input_dim=input_dim,
            att_dim=att_dim,
            gated=gated,
            dropout=0.0,
        )
        # TorchMIL's ABMIL classifier is a LazyLinear(…, 1).  The attention
        # pooling remains the installed implementation; only this untrained
        # smoke-test head is widened to the requested number of classes.
        self.base.model.classifier = nn.Linear(input_dim, n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.base.model(x, mask=mask)
