"""Backwards-compatible model facade re-exporting `HybridMoEModel`, `HybridMoEBlock`, and `NativeMTPWeights`."""

from __future__ import annotations

from zeromoe.models.loader import load_hybrid_moe_from_zmoe
from zeromoe.models.model import HybridMoEBlock, HybridMoEModel, NativeMTPWeights

__all__ = [
    "HybridMoEBlock",
    "HybridMoEModel",
    "NativeMTPWeights",
    "load_hybrid_moe_from_zmoe",
]
