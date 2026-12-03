"""Multiclass adapters around the repository's vendored/verified MIL cores.

These adapters are deliberately separate from the historical CAMELYON16
wrappers. They preserve the official attention/instance/Transformer modules and
adapt only input width, class count, padded-bag handling, and loss plumbing for
the frozen UNI2-h Phase 2B tasks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...clam_sb.official_model_clam import CLAM_SB
from ...dsmil.official_dsmil import BClassifier, FCLayer, MILNet
from ...mean_pooling.model import MeanPoolingMIL
from ...transmil.official_transmil import TransMIL
from ...abmil.model import TorchMILABMIL
from ...common import unpad_single_bag


BASELINE_NAMES = ("mean_pooling", "abmil", "gated_abmil", "clam_sb", "dsmil", "transmil")


def baseline_names() -> tuple[str, ...]:
    return BASELINE_NAMES


def _one_hot(y: torch.Tensor, n_classes: int) -> torch.Tensor:
    return F.one_hot(y.reshape(-1).long(), num_classes=n_classes).float()


class MeanPoolingBaseline(nn.Module):
    """Masked mean control with a K-class linear classifier."""

    def __init__(self, input_dim: int, n_classes: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = MeanPoolingMIL(input_dim=input_dim, dropout=dropout)
        self.base.classifier = nn.Linear(input_dim, n_classes)
        self.n_classes = n_classes

    def _logits(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1).to(dtype=x.dtype)
        pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.base.classifier(self.base.dropout(pooled))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self._logits(x, mask)

    def compute_training_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}

    def compute_validation_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}


class ABMILBaseline(nn.Module):
    """TorchMIL ABMIL attention with a K-class untrained-to-start head."""

    def __init__(self, input_dim: int, n_classes: int, att_dim: int, gated: bool, dropout: float) -> None:
        super().__init__()
        # TorchMIL 1.0.2 implements the Ilse attention pool but exposes a
        # one-logit classifier. Replacing only that head preserves the official
        # attention formula and permits NSCLC/RCC class counts.
        self.base = TorchMILABMIL(input_dim, att_dim, gated, dropout)
        self.base.model.classifier = nn.Linear(input_dim, n_classes)
        self.n_classes = n_classes

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.base.model(x, mask=mask)

    def compute_training_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}

    def compute_validation_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}


class CLAMSBaseline(nn.Module):
    """Vendored official CLAM_SB with subtyping and K-class output."""

    def __init__(self, input_dim: int, n_classes: int, model_size: str, gated: bool, dropout: float, k_sample: int, bag_weight: float) -> None:
        super().__init__()
        self.model = CLAM_SB(
            gate=gated,
            size_arg=model_size,
            dropout=dropout,
            k_sample=k_sample,
            n_classes=n_classes,
            instance_loss_fn=nn.CrossEntropyLoss(),
            subtyping=True,
            embed_dim=input_dim,
        )
        self.bag_weight = float(bag_weight)

    def _forward(self, x: torch.Tensor, mask: torch.Tensor, instance_eval: bool, y: torch.Tensor | None = None):
        label = None if y is None else y.reshape(-1).long()[0]
        return self.model(unpad_single_bag(x, mask), label=label, instance_eval=instance_eval)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self._forward(x, mask, instance_eval=False)[0]

    def compute_training_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits, _, _, _, results = self._forward(x, mask, instance_eval=True, y=y)
        bag_loss = F.cross_entropy(logits, y.reshape(-1).long())
        instance_loss = results.get("instance_loss", torch.zeros((), device=logits.device))
        if not isinstance(instance_loss, torch.Tensor):
            instance_loss = torch.tensor(float(instance_loss), device=logits.device)
        instance_loss = instance_loss.reshape(())
        total = self.bag_weight * bag_loss + (1.0 - self.bag_weight) * instance_loss
        return logits, total, {"bag_loss": bag_loss, "instance_loss": instance_loss, "total_loss": total}

    def compute_validation_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}


def _dsmil_init(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.orthogonal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


class DSMILBaseline(nn.Module):
    """Vendored official DSMIL with one-vs-rest BCE and official bag branch."""

    def __init__(self, input_dim: int, n_classes: int, dropout_node: float, nonlinear: bool, passing_v: bool) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.model = MILNet(
            FCLayer(input_dim, n_classes),
            BClassifier(input_dim, n_classes, dropout_v=dropout_node, nonlinear=nonlinear, passing_v=passing_v),
        )
        self.model.apply(_dsmil_init)

    def _forward(self, x: torch.Tensor, mask: torch.Tensor):
        return self.model(unpad_single_bag(x, mask))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _, bag_logits, _, _ = self._forward(x, mask)
        return bag_logits

    def _loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        instance_logits, bag_logits, _, _ = self._forward(x, mask)
        target = _one_hot(y, self.n_classes)
        bag_loss = F.binary_cross_entropy_with_logits(bag_logits, target)
        max_logits = instance_logits.max(dim=0, keepdim=True).values
        max_loss = F.binary_cross_entropy_with_logits(max_logits, target)
        total = 0.5 * bag_loss + 0.5 * max_loss
        return bag_logits, total, {"bag_loss": bag_loss, "max_loss": max_loss, "total_loss": total}

    def compute_training_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        return self._loss(y, x, mask)

    def compute_validation_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.binary_cross_entropy_with_logits(logits, _one_hot(y, self.n_classes))
        return logits, loss, {"bag_loss": loss}


class TransMILBaseline(nn.Module):
    """Vendored official TransMIL with only the 1536-D input projection adapted."""

    def __init__(self, input_dim: int, n_classes: int) -> None:
        super().__init__()
        self.model = TransMIL(n_classes=n_classes)
        self.model._fc1 = nn.Sequential(nn.Linear(input_dim, 512), nn.ReLU())

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        results = self.model(data=unpad_single_bag(x, mask).unsqueeze(0))
        return results["logits"]

    def compute_training_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}

    def compute_validation_loss(self, y: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        logits = self(x, mask)
        loss = F.cross_entropy(logits, y.reshape(-1).long())
        return logits, loss, {"bag_loss": loss}


def build_baseline(config: dict) -> nn.Module:
    model = config["model"]
    name = str(model["name"]).lower()
    input_dim = int(model["input_dim"])
    n_classes = int(model["n_classes"])
    if name in {"mean", "mean_pooling"}:
        return MeanPoolingBaseline(input_dim, n_classes, float(model.get("dropout", 0.0)))
    if name in {"abmil", "gated_abmil"}:
        return ABMILBaseline(input_dim, n_classes, int(model.get("att_dim", 128)), name == "gated_abmil", float(model.get("dropout", 0.0)))
    if name == "clam_sb":
        return CLAMSBaseline(input_dim, n_classes, str(model.get("model_size", "small")), bool(model.get("gated", True)), float(model.get("dropout", 0.25)), int(model.get("k_sample", 8)), float(model.get("bag_weight", 0.7)))
    if name == "dsmil":
        return DSMILBaseline(input_dim, n_classes, float(model.get("dropout_node", 0.0)), bool(model.get("nonlinear", True)), bool(model.get("passing_v", False)))
    if name == "transmil":
        return TransMILBaseline(input_dim, n_classes)
    raise ValueError(f"Unsupported ReSA-MIL baseline: {name}")
