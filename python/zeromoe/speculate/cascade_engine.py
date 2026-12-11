"""Backwards-compatible facade aliasing `CascadedSpecEngine = MoESpecEngine`."""

from __future__ import annotations

from zeromoe.speculate.engine import (
    MoESpecEngine,
    RooflineSurvivalPolicy,
    SpecGenerationResult,
    derive_roofline_survival_policy,
)

CascadedSpecEngine = MoESpecEngine

__all__ = [
    "CascadedSpecEngine",
    "MoESpecEngine",
    "RooflineSurvivalPolicy",
    "SpecGenerationResult",
    "derive_roofline_survival_policy",
]
