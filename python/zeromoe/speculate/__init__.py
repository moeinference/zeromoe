"""MoE-Native Speculative Decoding (`MoESpecEngine`, `RooflineSurvivalPolicy`, `NativeMTP`, `RSS`)."""

from __future__ import annotations

from zeromoe.speculate.dflash_runner import (
    DFlash2CandidateSelector,
    DFlashProposal,
    DFlashRunner,
    GroupedDynamicCausalConv,
)
from zeromoe.speculate.eco_gate import EcoTruncationGate
from zeromoe.speculate.engine import (
    CascadedSpecEngine,
    MoESpecEngine,
    ResidentSubnetSpecEngine,
    RooflineSurvivalPolicy,
    RSSGenerationResult,
    SpecGenerationResult,
    derive_roofline_survival_policy,
)
from zeromoe.speculate.expert_budget import apply_expert_budget_torch, score_draft_overlap_torch
from zeromoe.speculate.expert_tree import (
    AllLayerSketchOracle,
    ExpertTreeBuilder,
    KFlashExpertTreeBuilder,
    Layer0ExpertOracle,
    SpecTreePlan,
    TierCostWeights,
    compile_tree_metadata,
    default_tier_costs,
    make_linear_tree_plan,
    verify_tree_greedy,
)
from zeromoe.speculate.json_pda_mask import JsonPdaDraftMasker, PdaState, advance_pda_text
from zeromoe.speculate.mtp_dflash import FRVocabHead, NativeMTPRunner, StaircaseConfidenceGate
from zeromoe.speculate.routing_memo import RoutingMemoTable, compute_routing_jaccard
from zeromoe.speculate.zmoe_draft import (
    ZMOE_DRAFT_CONFIG_FILENAME,
    ZMOE_DRAFT_WEIGHTS_FILENAME,
    ZeroMoEDraftConfig,
    ZeroMoEDraftRunner,
    default_target_layer_ids,
)

__all__ = [
    "AllLayerSketchOracle",
    "CascadedSpecEngine",
    "DFlash2CandidateSelector",
    "DFlashProposal",
    "DFlashRunner",
    "EcoTruncationGate",
    "ExpertTreeBuilder",
    "FRVocabHead",
    "GroupedDynamicCausalConv",
    "JsonPdaDraftMasker",
    "KFlashExpertTreeBuilder",
    "Layer0ExpertOracle",
    "MoESpecEngine",
    "NativeMTPRunner",
    "PdaState",
    "RSSGenerationResult",
    "ResidentSubnetSpecEngine",
    "RooflineSurvivalPolicy",
    "RoutingMemoTable",
    "SpecGenerationResult",
    "SpecTreePlan",
    "StaircaseConfidenceGate",
    "TierCostWeights",
    "ZMOE_DRAFT_CONFIG_FILENAME",
    "ZMOE_DRAFT_WEIGHTS_FILENAME",
    "ZeroMoEDraftConfig",
    "ZeroMoEDraftRunner",
    "advance_pda_text",
    "apply_expert_budget_torch",
    "compile_tree_metadata",
    "compute_routing_jaccard",
    "default_target_layer_ids",
    "default_tier_costs",
    "derive_roofline_survival_policy",
    "make_linear_tree_plan",
    "score_draft_overlap_torch",
    "verify_tree_greedy",
]
