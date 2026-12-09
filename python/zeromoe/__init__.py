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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PyAlignedArena",
    "PyHybridRadixIndex",
    "PyNvmeSlabReader",
    "PyOnlineLfuTracker",
    "PyPleMmapTable",
    "PySuffixAutomaton",
    "py_dequant_cold_hi2_g64",
    "py_dequant_int4_g64",
    "py_merge_hi_lo_to_int4",
    "py_pack_2plus2_g64",
]
