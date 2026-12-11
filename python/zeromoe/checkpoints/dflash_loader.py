"""Stream-pull and INT4 group-64 pack Hugging Face `DFlash` / `DFlash2` block-diffusion drafters into `.zmoe`."""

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
    """Read a safetensors weight as float32 numpy array (handles BF16 via torch fallback if needed)."""
    try:
        arr = sf.get_tensor(key)
        return np.asarray(arr, dtype=np.float32)
    except (TypeError, AttributeError):
        import torch

        with safe_open(sf.filename, framework="pt", device="cpu") as sf_pt:
            return sf_pt.get_tensor(key).to(torch.float32).numpy()


def pack_dflash_checkpoint_to_zmoe(
    dflash_repo_or_dir: str | Path,
    slab_dir: str | Path,
    *,
    quantize_int4: bool = True,
    group_size: int = 64,
    delete_hf_cache: bool = True,
) -> dict[str, Any]:
    """Download/pack a `DFlashDraftModel` checkpoint into `<slab_dir>/dflash.safetensors` + `dflash_config.json`.

    2D linear projections (`*.weight` with `ndim == 2` and `K % 64 == 0`) are quantized to ZeroMoE's native
    asymmetric INT4 group-64 format (`*.qweight`, `*.scales`, `*.biases`), shrinking a 6-layer 385M DFlash
    checkpoint from ~770 MB BF16 down to ~215 MB (~1 ms/block on L4 / M5).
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
    dflash_meta: dict[str, Any] = {
        "repo_id": str(dflash_repo_or_dir),
        "block_size": int(df_cfg.get("block_size", 16)),
        "mask_token_id": int(df_cfg.get("mask_token_id", 0)),
        "target_layer_ids": [int(i) for i in df_cfg.get("target_layer_ids", [])],
        "num_hidden_layers": int(raw_cfg.get("num_hidden_layers", 6)),
        "hidden_size": int(raw_cfg.get("hidden_size", 2048)),
        "intermediate_size": int(raw_cfg.get("intermediate_size", 6144)),
        "num_attention_heads": int(raw_cfg.get("num_attention_heads", 32)),
        "num_key_value_heads": int(raw_cfg.get("num_key_value_heads", 8)),
        "head_dim": int(raw_cfg.get("head_dim", 128)),
        "rms_norm_eps": float(raw_cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(raw_cfg.get("rope_theta", rope_p.get("rope_theta", 10000000.0))),
        "sliding_window": int(raw_cfg.get("sliding_window", 4096)) if raw_cfg.get("use_sliding_window", False) else 0,
        "layer_types": list(raw_cfg.get("layer_types", [])),
        "quantized_int4": bool(quantize_int4),
        "group_size": int(group_size),
    }

    packed_tensors: dict[str, np.ndarray] = {}
    for st_p in st_paths:
        # Try torch reader directly if available for zero-friction BF16 handling
        try:
            import torch

            with safe_open(str(st_p), framework="pt", device="cpu") as sf_pt:
                keys = list(sf_pt.keys())
                for k in keys:
                    arr = sf_pt.get_tensor(k).to(torch.float32).numpy()
                    _pack_one_dflash_tensor(packed_tensors, k, arr, quantize_int4=quantize_int4, group_size=group_size)
        except ImportError:
            with safe_open(str(st_p), framework="numpy") as sf_np:
                for k in sf_np.keys():
                    arr = np.asarray(sf_np.get_tensor(k), dtype=np.float32)
                    _pack_one_dflash_tensor(packed_tensors, k, arr, quantize_int4=quantize_int4, group_size=group_size)

    out_st = sdir / DFLASH_WEIGHTS_FILENAME
    out_cfg = sdir / DFLASH_CONFIG_FILENAME
    save_file(packed_tensors, str(out_st))
    out_cfg.write_text(json.dumps(dflash_meta, indent=2) + "\n", encoding="utf-8")

    # Clean up downloaded HF blobs if requested to save disk space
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


def _pack_one_dflash_tensor(
    out: dict[str, np.ndarray],
    key: str,
    arr: np.ndarray,
    *,
    quantize_int4: bool,
    group_size: int,
) -> None:
    clean_k = key[6:] if key.startswith("model.") else key
    if quantize_int4 and arr.ndim == 2 and (arr.shape[1] % group_size == 0) and clean_k.endswith(".weight"):
        stem = clean_k[:-7]
        pw = pack_matrix_int4_g64(arr)
        out[f"{stem}.qweight"] = pw.qweight.astype(np.uint32, copy=False)
        out[f"{stem}.scales"] = pw.scales.astype(np.float16, copy=False)
        out[f"{stem}.biases"] = pw.biases.astype(np.float16, copy=False)
    else:
        out[clean_k] = arr.astype(np.float16, copy=False)
