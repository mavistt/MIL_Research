"""ReSA-MIL v2 with explicit cross-layer selection history."""

from .attention import (
    AttentionTrace,
    RevisitableSparseAttentionV2,
    SelectionHistory,
    normalize_history_scores,
)
from .models import (
    DenseTransformerMILV2,
    ReSAMilV2,
    synchronize_v0_v2_initialization,
)

__all__ = [
    "AttentionTrace",
    "DenseTransformerMILV2",
    "ReSAMilV2",
    "RevisitableSparseAttentionV2",
    "SelectionHistory",
    "normalize_history_scores",
    "synchronize_v0_v2_initialization",
]
