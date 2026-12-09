"""ZeroMoE: Zero-bloat hierarchical MoE inference engine (Rust + CUDA Triton + Apple Metal)."""

from __future__ import annotations

from zeromoe._rs import (
    PyAlignedArena,
    PyHybridRadixIndex,
    PyNvmeSlabReader,
    PyOnlineLfuTracker,
    PyPleMmapTable,
    PySuffixAutomaton,
    py_dequant_cold_hi2_g64,
    py_dequant_int4_g64,
    py_merge_hi_lo_to_int4,
    py_pack_2plus2_g64,
)
from zeromoe.cache import HybridStateCache
from zeromoe.models import HybridMoEModel, resolve_model_spec
from zeromoe.runtime.expert_pool import TieredExpertPool
from zeromoe.slab_format import convert_hf_checkpoint_to_zmoe, pull_and_build_hf_slab
from zeromoe.speculate import CascadedSpecEngine

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CascadedSpecEngine",
    "HybridMoEModel",
    "HybridStateCache",
    "PyAlignedArena",
    "PyHybridRadixIndex",
    "PyNvmeSlabReader",
    "PyOnlineLfuTracker",
    "PyPleMmapTable",
    "PySuffixAutomaton",
    "TieredExpertPool",
    "convert_hf_checkpoint_to_zmoe",
    "pull_and_build_hf_slab",
    "py_dequant_cold_hi2_g64",
    "py_dequant_int4_g64",
    "py_merge_hi_lo_to_int4",
    "py_pack_2plus2_g64",
    "resolve_model_spec",
]
