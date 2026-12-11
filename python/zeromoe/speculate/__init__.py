"""MoE-Native Speculative Decoding (`MoESpecEngine`, `RooflineSurvivalPolicy`, `NativeMTP`, `RSS`)."""

from __future__ import annotations

from zeromoe.speculate.dflash_runner import DFlashRunner
from zeromoe.speculate.eco_gate import EcoTruncationGate
from zeromoe.speculate.engine import (
    MoESpecEngine,
    RooflineSurvivalPolicy,
    SpecGenerationResult,
    derive_roofline_survival_policy,
)
from zeromoe.speculate.mtp_dflash import FRVocabHead, NativeMTPRunner, StaircaseConfidenceGate
from zeromoe.speculate.rss_engine import ResidentSubnetSpecEngine, RSSGenerationResult

CascadedSpecEngine = MoESpecEngine

__all__ = [
    "CascadedSpecEngine",
    "DFlashRunner",
    "EcoTruncationGate",
    "FRVocabHead",
    "MoESpecEngine",
    "NativeMTPRunner",
    "RSSGenerationResult",
    "ResidentSubnetSpecEngine",
    "RooflineSurvivalPolicy",
    "SpecGenerationResult",
    "StaircaseConfidenceGate",
    "derive_roofline_survival_policy",
]
