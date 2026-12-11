"""Backwards-compatible sequence mixer facade re-exporting `linear_norm`, `gdn`, `attention`, and `qsa`."""

from __future__ import annotations

from zeromoe.blocks.attention import StandardGQAMixer, _sdpa_gqa, _sdpa_prefill
from zeromoe.blocks.gdn import GatedDeltaNetMixer
from zeromoe.blocks.linear_norm import (
    MLXDenseLinear,
    RMSNorm,
    SequenceMixer,
    TorchDenseLinear,
    _apply_rope_1d_mlx,
    _apply_rope_1d_torch,
    preferred_torch_dtype,
)
from zeromoe.blocks.qsa import QwenSparseAttentionMixer

__all__ = [
    "GatedDeltaNetMixer",
    "MLXDenseLinear",
    "QwenSparseAttentionMixer",
    "RMSNorm",
    "SequenceMixer",
    "StandardGQAMixer",
    "TorchDenseLinear",
    "_apply_rope_1d_mlx",
    "_apply_rope_1d_torch",
    "_sdpa_gqa",
    "_sdpa_prefill",
    "preferred_torch_dtype",
]
