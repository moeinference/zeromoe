"""ZeroMoE: Zero-bloat hierarchical MoE inference engine (Rust + CUDA Triton + Apple Metal)."""

from __future__ import annotations

from zeromoe._rs import (
    DoorbellCpuMoePool,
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
    py_pack_hi_mid_g64,
)
from zeromoe.cache import HybridStateCache
from zeromoe.checkpoints import (
    ZMoeManifest,
    calibrate_slab_zipf,
    convert_hf_checkpoint_to_zmoe,
    pull_and_build_hf_slab,
)
from zeromoe.models import HybridMoEModel, resolve_model_spec
from zeromoe.runtime.expert_pool import TieredExpertPool
from zeromoe.speculate import (
    CascadedSpecEngine,
    ExpertTreeBuilder,
    MoESpecEngine,
    ResidentSubnetSpecEngine,
    RooflineSurvivalPolicy,
    RoutingMemoTable,
)

__version__ = "1.0.0"

__all__ = [
    "CascadedSpecEngine",
    "DoorbellCpuMoePool",
    "ExpertTreeBuilder",
    "HybridMoEModel",
    "HybridStateCache",
    "MoESpecEngine",
    "PyAlignedArena",
    "PyHybridRadixIndex",
    "PyNvmeSlabReader",
    "PyOnlineLfuTracker",
    "PyPleMmapTable",
    "PySuffixAutomaton",
    "ResidentSubnetSpecEngine",
    "RooflineSurvivalPolicy",
    "RoutingMemoTable",
    "TieredExpertPool",
    "ZMoeManifest",
    "__version__",
    "calibrate_slab_zipf",
    "convert_hf_checkpoint_to_zmoe",
    "pull_and_build_hf_slab",
    "py_dequant_cold_hi2_g64",
    "py_dequant_int4_g64",
    "py_merge_hi_lo_to_int4",
    "py_pack_2plus2_g64",
    "py_pack_hi_mid_g64",
    "resolve_model_spec",
]
