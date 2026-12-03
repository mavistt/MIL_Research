"""Smoke-only adapters for the isolated ReSA-MIL data pipeline."""

from .forward_adapters import MulticlassABMILSmoke, MulticlassMeanPoolingSmoke

__all__ = ["MulticlassABMILSmoke", "MulticlassMeanPoolingSmoke"]
