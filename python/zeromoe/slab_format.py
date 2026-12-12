"""Backwards-compatible re-export facade for `zeromoe.checkpoints` (`.zmoe` `L`/`M`/`S` slab format)."""

from __future__ import annotations

from zeromoe.checkpoints import (
    DEFAULT_CALIBRATION_TEXT,
    GROUP_SIZE,
    PAGE_ALIGN,
    SKIP_PREFIXES,
    VALID_PROFILES,
    ExpertRecordLayout,
    PrepackedInt4Weight,
    UnpackedHiExpert,
    UnpackedHot4Expert,
    UnpackedLoExpert,
    ZMoeManifest,
    align_up,
    build_zmoe_slab_from_experts,
    calibrate_slab_zipf,
    canonicalize_dense_key,
    convert_hf_checkpoint_to_zmoe,
    dequantize_block_fp8,
    dequantize_mlx_packed_u32,
    fast_copy_slab_dir,
    flatten_dense_for_safetensors,
    graft_mtp_from_hf_repo,
    infer_default_mtp_repo,
    is_skipped_multimodal_tensor,
    load_dense_trunk,
    normalize_checkpoint_profile,
    pack_matrix_int4_g64,
    pack_single_expert_record,
    parse_hi_record,
    parse_lo_record,
    physically_reorder_slab_experts,
    profile_to_runtime_policy,
    promote_hi_and_lo_to_hot4,
    pull_and_build_hf_slab,
    read_safetensor_as_f32,
    should_quantize_dense_int4,
    split_q4_u32_to_hi_lo,
    tensor_to_f32,
    unflatten_dense_safetensors,
    write_mtp_expert_minislab,
)

# Backwards-compatible private aliases
_fast_copy_slab_dir = fast_copy_slab_dir
_dequantize_mlx_packed_u32 = dequantize_mlx_packed_u32
_split_q4_u32_to_hi_lo = split_q4_u32_to_hi_lo
_canonicalize_dense_key = canonicalize_dense_key
_read_safetensor_as_f32 = read_safetensor_as_f32
_tensor_to_f32 = tensor_to_f32
_infer_default_mtp_repo = infer_default_mtp_repo
_write_mtp_expert_minislab = write_mtp_expert_minislab

__all__ = [
    "DEFAULT_CALIBRATION_TEXT",
    "GROUP_SIZE",
    "PAGE_ALIGN",
    "SKIP_PREFIXES",
    "VALID_PROFILES",
    "ExpertRecordLayout",
    "PrepackedInt4Weight",
    "UnpackedHiExpert",
    "UnpackedHot4Expert",
    "UnpackedLoExpert",
    "ZMoeManifest",
    "_canonicalize_dense_key",
    "_dequantize_mlx_packed_u32",
    "_fast_copy_slab_dir",
    "_infer_default_mtp_repo",
    "_read_safetensor_as_f32",
    "_split_q4_u32_to_hi_lo",
    "_tensor_to_f32",
    "_write_mtp_expert_minislab",
    "align_up",
    "build_zmoe_slab_from_experts",
    "calibrate_slab_zipf",
    "convert_hf_checkpoint_to_zmoe",
    "dequantize_block_fp8",
    "fast_copy_slab_dir",
    "flatten_dense_for_safetensors",
    "graft_mtp_from_hf_repo",
    "is_skipped_multimodal_tensor",
    "load_dense_trunk",
    "normalize_checkpoint_profile",
    "pack_matrix_int4_g64",
    "pack_single_expert_record",
    "parse_hi_record",
    "parse_lo_record",
    "physically_reorder_slab_experts",
    "profile_to_runtime_policy",
    "promote_hi_and_lo_to_hot4",
    "pull_and_build_hf_slab",
    "should_quantize_dense_int4",
    "unflatten_dense_safetensors",
]
