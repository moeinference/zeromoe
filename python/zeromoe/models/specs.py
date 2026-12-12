"""Declarative `ModelAdapterSpec` Registry (~20 lines per MoE family, zero per-model boilerplate)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelAdapterSpec:
    """Declarative structural recipe mapping a checkpoint family onto `ZeroMoE`'s composable blocks."""

    family_id: str
    hf_model_types: tuple[str, ...]
    mixer_cycle: tuple[str, ...]  # e.g. ("gdn", "gdn", "gdn", "qsa") or ("gqa",)
    router_scoring: str = "softmax"
    renormalize_topk: bool = True
    unit_offset_rmsnorm: bool = False
    force_unit_offset_rmsnorm: bool = False
    has_shared_expert: bool = False
    has_shared_expert_gate: bool = False
    has_attn_output_gate: bool = False
    has_qk_norm: bool = True
    has_ple_memory: bool = False
    has_native_mtp: bool = False
    has_hyper_residual: bool = False
    sliding_window: int | None = None

    def mixer_kind_for_layer(self, layer_idx: int, explicit_layer_types: list[str] | None = None) -> str:
        if explicit_layer_types and layer_idx < len(explicit_layer_types):
            lt = explicit_layer_types[layer_idx].lower()
            if "linear" in lt or "delta" in lt or lt == "gdn":
                return "gdn"
            if "sparse" in lt or lt == "qsa":
                return "qsa"
            if "sliding" in lt or lt == "gqa_sw":
                return "gqa_sw"
            return "gqa"
        return self.mixer_cycle[layer_idx % len(self.mixer_cycle)]


QWEN4_MOE_SPEC = ModelAdapterSpec(
    family_id="qwen4_moe",
    hf_model_types=("qwen4_moe", "qwen4_moe_text", "qwen4"),
    mixer_cycle=("gdn", "gdn", "gdn", "qsa"),
    router_scoring="softmax",
    renormalize_topk=True,
    unit_offset_rmsnorm=True,
    force_unit_offset_rmsnorm=True,
    has_shared_expert=True,
    has_shared_expert_gate=True,
    has_attn_output_gate=True,
    has_qk_norm=True,
    has_ple_memory=True,
    has_native_mtp=True,
    has_hyper_residual=True,
)

QWEN3_8_MOE_SPEC = ModelAdapterSpec(
    family_id="qwen3_8_moe",
    hf_model_types=("qwen3_8_moe", "qwen3_8_flash_next", "qwen38_moe", "qwen4_exp", "qwen4_exp_text"),
    mixer_cycle=("gdn", "gdn", "gdn", "qsa"),
    router_scoring="softmax",
    renormalize_topk=True,
    unit_offset_rmsnorm=True,
    force_unit_offset_rmsnorm=True,
    has_shared_expert=True,
    has_shared_expert_gate=True,
    has_attn_output_gate=True,
    has_qk_norm=True,
    has_ple_memory=True,
    has_native_mtp=True,
    has_hyper_residual=True,
)

QWEN3_NEXT_SPEC = ModelAdapterSpec(
    family_id="qwen3_next",
    hf_model_types=("qwen3_next", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_6_moe"),
    mixer_cycle=("gdn", "gdn", "gdn", "gqa"),
    router_scoring="softmax",
    renormalize_topk=True,
    unit_offset_rmsnorm=True,
    has_shared_expert=True,
    has_shared_expert_gate=True,
    has_attn_output_gate=True,
    has_qk_norm=True,
    has_ple_memory=False,
    has_native_mtp=True,
    has_hyper_residual=False,
)

QWEN3_MOE_SPEC = ModelAdapterSpec(
    family_id="qwen3_moe",
    hf_model_types=("qwen3_moe", "qwen2_moe"),
    mixer_cycle=("gqa",),
    router_scoring="softmax",
    renormalize_topk=True,
    unit_offset_rmsnorm=False,
    has_shared_expert=False,
    has_shared_expert_gate=False,
    has_attn_output_gate=False,
    has_qk_norm=True,
    has_ple_memory=False,
    has_native_mtp=False,
    has_hyper_residual=False,
)

MIMO_MOE_SPEC = ModelAdapterSpec(
    family_id="mimo_moe",
    hf_model_types=("mimo_v2_flash", "mimo_moe"),
    mixer_cycle=("gqa_sw", "gqa_sw", "gqa_sw", "gqa"),
    router_scoring="sigmoid",
    renormalize_topk=True,
    unit_offset_rmsnorm=False,
    has_shared_expert=True,
    has_shared_expert_gate=False,
    has_attn_output_gate=False,
    has_qk_norm=True,
    has_ple_memory=False,
    has_native_mtp=True,
    has_hyper_residual=False,
    sliding_window=512,
)

GLM4_MOE_SPEC = ModelAdapterSpec(
    family_id="glm4_moe",
    hf_model_types=("glm4_moe", "glm4_5_air", "glm4_5"),
    mixer_cycle=("gqa",),
    router_scoring="sigmoid",
    renormalize_topk=True,
    unit_offset_rmsnorm=False,
    has_shared_expert=True,
    has_shared_expert_gate=False,
    has_attn_output_gate=False,
    has_qk_norm=True,
    has_ple_memory=False,
    has_native_mtp=True,
    has_hyper_residual=False,
)

DEEPSEEK_V3_SPEC = ModelAdapterSpec(
    family_id="deepseek_v3",
    hf_model_types=("deepseek_v3", "deepseek_v32", "deepseek_v2"),
    mixer_cycle=("gqa",),
    router_scoring="sigmoid",
    renormalize_topk=True,
    unit_offset_rmsnorm=False,
    has_shared_expert=True,
    has_shared_expert_gate=False,
    has_attn_output_gate=False,
    has_qk_norm=False,
    has_ple_memory=False,
    has_native_mtp=True,
    has_hyper_residual=False,
)

OLMOE_SPEC = ModelAdapterSpec(
    family_id="olmoe",
    hf_model_types=("olmoe",),
    mixer_cycle=("gqa",),
    router_scoring="softmax",
    renormalize_topk=False,
    unit_offset_rmsnorm=False,
    has_shared_expert=False,
    has_shared_expert_gate=False,
    has_attn_output_gate=False,
    has_qk_norm=True,
    has_ple_memory=False,
    has_native_mtp=False,
    has_hyper_residual=False,
)

ALL_SPECS: tuple[ModelAdapterSpec, ...] = (
    QWEN4_MOE_SPEC,
    QWEN3_8_MOE_SPEC,
    QWEN3_NEXT_SPEC,
    QWEN3_MOE_SPEC,
    GLM4_MOE_SPEC,
    DEEPSEEK_V3_SPEC,
    MIMO_MOE_SPEC,
    OLMOE_SPEC,
)

SPEC_BY_FAMILY: dict[str, ModelAdapterSpec] = {s.family_id: s for s in ALL_SPECS}
SPEC_BY_HF_TYPE: dict[str, ModelAdapterSpec] = {hf_t: s for s in ALL_SPECS for hf_t in (s.family_id, *s.hf_model_types)}


def resolve_model_spec(config_or_type: str | dict[str, Any]) -> ModelAdapterSpec:
    """Resolve a `ModelAdapterSpec` from an explicit `family_id`, HF `model_type`, or `config.json` dict."""
    if isinstance(config_or_type, str):
        key = config_or_type.lower().strip()
        if key in SPEC_BY_HF_TYPE:
            return SPEC_BY_HF_TYPE[key]
        for k, spec in SPEC_BY_HF_TYPE.items():
            if k in key:
                return spec
        raise KeyError(f"Unsupported MoE model_type={config_or_type!r}; registered={list(SPEC_BY_FAMILY)}")

    cfg = config_or_type.get("text_config", config_or_type)
    mtype = str(cfg.get("model_type", config_or_type.get("model_type", ""))).lower()
    if mtype in SPEC_BY_HF_TYPE:
        return SPEC_BY_HF_TYPE[mtype]
    # Heuristic fallback from structural config keys
    if cfg.get("ple_vocab_size") or cfg.get("engram_vocab_size"):
        return QWEN4_MOE_SPEC
    if cfg.get("linear_num_value_heads") or "linear_attention" in cfg.get("layer_types", []):
        return QWEN3_NEXT_SPEC
    if mtype:
        return resolve_model_spec(mtype)
    raise KeyError("Cannot infer ModelAdapterSpec from config without model_type")
