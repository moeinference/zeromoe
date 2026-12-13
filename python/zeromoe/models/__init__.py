"""Composable Model Registry & `.zmoe` Loader."""

from zeromoe.models.loader import resolve_effective_mix_hbm_ratio, resolve_use_entropy_budgets
from zeromoe.models.registry import HybridMoEBlock, HybridMoEModel, NativeMTPWeights
from zeromoe.models.specs import (
    ALL_SPECS,
    MIMO_MOE_SPEC,
    OLMOE_SPEC,
    QWEN3_8_MOE_SPEC,
    QWEN3_MOE_SPEC,
    QWEN3_NEXT_SPEC,
    QWEN4_MOE_SPEC,
    SPEC_BY_FAMILY,
    ModelAdapterSpec,
    resolve_model_spec,
)

__all__ = [
    "ALL_SPECS",
    "HybridMoEBlock",
    "HybridMoEModel",
    "MIMO_MOE_SPEC",
    "ModelAdapterSpec",
    "NativeMTPWeights",
    "OLMOE_SPEC",
    "QWEN3_8_MOE_SPEC",
    "QWEN3_MOE_SPEC",
    "QWEN3_NEXT_SPEC",
    "QWEN4_MOE_SPEC",
    "SPEC_BY_FAMILY",
    "resolve_effective_mix_hbm_ratio",
    "resolve_model_spec",
    "resolve_use_entropy_budgets",
]
