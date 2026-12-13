"""Stream-pull and INT4/INT8 pack Hugging Face `DFlash` & `DFlash2` block-diffusion drafters into `.zmoe`."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from zeromoe.checkpoints.manifest import pack_matrix_int4_g64

DFLASH_CONFIG_FILENAME = "dflash_config.json"
DFLASH_WEIGHTS_FILENAME = "dflash.safetensors"


def _load_bf16_or_fp_tensor(sf: Any, key: str) -> np.ndarray:
    """Read a safetensors weight as float32/int numpy array (handles BF16 via torch fallback if needed)."""
    try:
        arr = sf.get_tensor(key)
        if np.issubdtype(arr.dtype, np.integer):
            return np.asarray(arr)
        return np.asarray(arr, dtype=np.float32)
    except (TypeError, AttributeError):
        import torch

        with safe_open(sf.filename, framework="pt", device="cpu") as sf_pt:
            t = sf_pt.get_tensor(key)
            if t.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
                return t.numpy()
            return t.to(torch.float32).numpy()


def _detect_is_dflash2(raw_cfg: dict[str, Any], df_cfg: dict[str, Any]) -> bool:
    archs = [str(a) for a in raw_cfg.get("architectures", [])]
    if any("dflash2" in a.lower() for a in archs):
        return True
    if "dflash2" in str(raw_cfg.get("model_type", "")).lower():
        return True
    if int(df_cfg.get("conv_kernel_size", 0) or 0) >= 2:
        return True
    if int(df_cfg.get("selector_rank", 0) or 0) > 0:
        return True
    return False


def pack_dflash_checkpoint_to_zmoe(
    dflash_repo_or_dir: str | Path,
    slab_dir: str | Path,
    *,
    quantize_int4: bool = True,
    group_size: int = 64,
    delete_hf_cache: bool = True,
) -> dict[str, Any]:
    """Download/pack a `DFlashDraftModel` or `DFlash2DraftModel` checkpoint into `<slab_dir>/dflash.*`.

    - Shares `embed_tokens` and `lm_head` zero-copy from the target `HybridMoEModel` at runtime (stripping any
      redundant `embed_tokens.*` / `lm_head.*` tensors so `~1 GB` of duplicate vocabulary weights are never stored).
    - Large 2D transformer linear projections (`fc`, `q/k/v/o_proj`, `gate/up/down_proj`) are quantized to ZeroMoE's
      asymmetric INT4 group-64 format (`*.qweight`, `*.scales`, `*.biases`), while sensitive `DFlash 2` dynamic conv
      parameters (`attention_conv`, `mlp_conv`) and `candidate_selector.hidden_projection` stay in exact FP16/FP32
      and large `248K x 256` selector codebooks pack to per-row symmetric INT8 (`~270 MiB` total VRAM).
    """
    sdir = Path(slab_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    src = Path(dflash_repo_or_dir)

    downloaded_files: list[Path] = []
    if src.exists() and src.is_dir():
        cfg_path = src / "config.json"
        st_paths = sorted(src.glob("*.safetensors"))
    else:
        from huggingface_hub import hf_hub_download, list_repo_files

        repo_id = str(dflash_repo_or_dir)
        files = list_repo_files(repo_id)
        cfg_path = Path(hf_hub_download(repo_id, "config.json"))
        downloaded_files.append(cfg_path)
        st_names = sorted(f for f in files if f.endswith(".safetensors"))
        if not st_names:
            raise FileNotFoundError(f"No .safetensors files found in DFlash repo {repo_id!r}")
        st_paths = [Path(hf_hub_download(repo_id, fn)) for fn in st_names]
        downloaded_files.extend(st_paths)

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    df_cfg = raw_cfg.get("dflash_config") or {}
    rope_p = raw_cfg.get("rope_parameters") or {}
    is_dflash2 = _detect_is_dflash2(raw_cfg, df_cfg)
    archs = [str(a) for a in raw_cfg.get("architectures", [])]
    if not archs:
        archs = ["DFlash2DraftModel"] if is_dflash2 else ["DFlashDraftModel"]

    layer_types = [str(lt) for lt in raw_cfg.get("layer_types", [])]
    raw_sw = int(raw_cfg.get("sliding_window") or 0)
    has_sw_layers = any("sliding" in lt.lower() for lt in layer_types)
    use_sw_flag = raw_cfg.get("use_sliding_window")
    if use_sw_flag is True:
        eff_sw = raw_sw if raw_sw > 0 else 4096
    elif use_sw_flag is False:
        eff_sw = 0
    elif raw_sw > 0 and (has_sw_layers or is_dflash2):
        eff_sw = raw_sw
    else:
        eff_sw = 0

    raw_is_causal = raw_cfg.get("is_causal", df_cfg.get("is_causal"))
    if raw_is_causal is None:
        eff_is_causal = bool(is_dflash2 or int(df_cfg.get("conv_kernel_size", 0) or 0) > 0)
    else:
        eff_is_causal = bool(raw_is_causal)

    dflash_meta: dict[str, Any] = {
        "repo_id": str(dflash_repo_or_dir),
        "architectures": archs,
        "is_dflash2": bool(is_dflash2),
        "is_causal": bool(eff_is_causal),
        "vocab_size": int(raw_cfg.get("vocab_size", 0) or 0),
        "block_size": int(df_cfg.get("block_size", 8 if is_dflash2 else 16)),
        "mask_token_id": int(df_cfg.get("mask_token_id", 0)),
        "target_layer_ids": [int(i) for i in df_cfg.get("target_layer_ids", [])],
        "num_hidden_layers": int(raw_cfg.get("num_hidden_layers", 5 if is_dflash2 else 6)),
        "hidden_size": int(raw_cfg.get("hidden_size", 2048)),
        "intermediate_size": int(raw_cfg.get("intermediate_size", 6144)),
        "num_attention_heads": int(raw_cfg.get("num_attention_heads", 16 if is_dflash2 else 32)),
        "num_key_value_heads": int(raw_cfg.get("num_key_value_heads", 2 if is_dflash2 else 8)),
        "head_dim": int(raw_cfg.get("head_dim", 128)),
        "rms_norm_eps": float(raw_cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(raw_cfg.get("rope_theta", rope_p.get("rope_theta", 10000000.0))),
        "sliding_window": int(eff_sw),
        "layer_types": layer_types,
        "conv_kernel_size": int(df_cfg.get("conv_kernel_size", 2 if is_dflash2 else 0)),
        "conv_group_size": int(df_cfg.get("conv_group_size", 16 if is_dflash2 else 0)),
        "selector_rank": int(df_cfg.get("selector_rank", 256 if is_dflash2 else 0)),
        "selector_top_k": int(df_cfg.get("selector_top_k", 16 if is_dflash2 else 0)),
        "quantized_int4": bool(quantize_int4),
        "group_size": int(group_size),
    }

    packed_tensors: dict[str, np.ndarray] = {}
    for st_p in st_paths:
        try:
            import torch

            with safe_open(str(st_p), framework="pt", device="cpu") as sf_pt:
                keys = list(sf_pt.keys())
                for k in keys:
                    t = sf_pt.get_tensor(k)
                    if t.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
                        arr = t.numpy()
                    else:
                        arr = t.to(torch.float32).numpy()
                    _pack_one_dflash_tensor(packed_tensors, k, arr, quantize_int4=quantize_int4, group_size=group_size)
        except ImportError:
            with safe_open(str(st_p), framework="numpy") as sf_np:
                for k in sf_np.keys():
                    raw_arr = sf_np.get_tensor(k)
                    arr = (
                        np.asarray(raw_arr)
                        if np.issubdtype(raw_arr.dtype, np.integer)
                        else np.asarray(raw_arr, dtype=np.float32)
                    )
                    _pack_one_dflash_tensor(packed_tensors, k, arr, quantize_int4=quantize_int4, group_size=group_size)

    # Auto-upgrade metadata if DFlash2 tensors were present even in minimal config.json
    if not dflash_meta["is_dflash2"] and any(
        "attention_conv." in k or "candidate_selector." in k for k in packed_tensors
    ):
        dflash_meta["is_dflash2"] = True
        if "DFlash2DraftModel" not in dflash_meta["architectures"]:
            dflash_meta["architectures"] = ["DFlash2DraftModel"]

    out_st = sdir / DFLASH_WEIGHTS_FILENAME
    out_cfg = sdir / DFLASH_CONFIG_FILENAME
    save_file(packed_tensors, str(out_st))
    out_cfg.write_text(json.dumps(dflash_meta, indent=2) + "\n", encoding="utf-8")

    if delete_hf_cache and downloaded_files:
        for p in downloaded_files:
            try:
                real = p.resolve()
                if p.exists() or p.is_symlink():
                    os.unlink(p)
                if real != p and real.exists():
                    os.unlink(real)
            except OSError:
                pass

    return dflash_meta


def _normalize_dflash_key(key: str) -> str:
    clean_k = key
    for pfx in ("draft_model.model.", "draft_model.", "dflash.model.", "dflash.", "model."):
        if clean_k.startswith(pfx):
            clean_k = clean_k[len(pfx) :]
            break
    if clean_k in (
        "candidate_selector.predecessor_codebook.weight",
        "candidate_selector.successor_codebook.weight",
    ):
        clean_k = clean_k[:-7]
    return clean_k


def _pack_one_dflash_tensor(
    out: dict[str, np.ndarray],
    key: str,
    arr: np.ndarray,
    *,
    quantize_int4: bool,
    group_size: int,
) -> None:
    clean_k = _normalize_dflash_key(key)
    # Never duplicate target model's 248K x 2048 token embeddings or lm_head inside DFlash/DFlash2
    if clean_k.startswith(("embed_tokens.", "lm_head.")) or clean_k in ("embed_tokens", "lm_head"):
        return

    # Pass through pre-quantized integer tensors (INT4 qweight or INT8 weights) intact
    if np.issubdtype(arr.dtype, np.integer):
        out[clean_k] = arr
        return

    # Keep DFlash 2 dynamic causal conv base_kernel in exact FP32 (only 8K floats = 32 KB per conv)
    if clean_k.endswith(".base_kernel"):
        out[clean_k] = arr.astype(np.float32, copy=False)
        return

    # Keep small sensitive DFlash 2 dynamic conv & selector projections in FP16 (no INT4 distortion)
    is_sensitive_dflash2_proj = (
        ".attention_conv." in clean_k
        or ".mlp_conv." in clean_k
        or clean_k.startswith("candidate_selector.hidden_projection.")
    )
    if is_sensitive_dflash2_proj:
        out[clean_k] = arr.astype(np.float16, copy=False)
        return

    # Compress large [vocab_size, rank] selector codebooks to per-row symmetric INT8 when quantizing
    if clean_k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
        if quantize_int4 and arr.ndim == 2 and arr.shape[0] >= 32768:
            f32 = arr.astype(np.float32, copy=False)
            max_abs = np.max(np.abs(f32), axis=-1)
            scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            q8 = np.clip(np.rint(f32 / scales[:, None]), -127, 127).astype(np.int8)
            out[clean_k] = q8
            out[f"{clean_k}.scale"] = scales.astype(np.float16)
        else:
            out[clean_k] = arr.astype(np.float16, copy=False)
        return

    if quantize_int4 and arr.ndim == 2 and (arr.shape[1] % group_size == 0) and clean_k.endswith(".weight"):
        stem = clean_k[:-7]
        pw = pack_matrix_int4_g64(arr)
        out[f"{stem}.qweight"] = pw.qweight.astype(np.uint32, copy=False)
        out[f"{stem}.scales"] = pw.scales.astype(np.float16, copy=False)
        out[f"{stem}.biases"] = pw.biases.astype(np.float16, copy=False)
    else:
        out[clean_k] = arr.astype(np.float16, copy=False)
