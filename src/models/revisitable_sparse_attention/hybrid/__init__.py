"""Attention-derived scoring and learned/random hybrid ReSA experiments."""

from .attention import (
    AttentionDerivedHybridSparseAttention,
    HybridAttentionTrace,
    copy_dense_attention_weights,
)
from .models import HybridRevisitableMIL

__all__ = [
    "AttentionDerivedHybridSparseAttention",
    "HybridAttentionTrace",
    "HybridRevisitableMIL",
    "copy_dense_attention_weights",
]
