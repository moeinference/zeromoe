"""HTTP-Range NativeMTP Grafting (`0` extra shard downloads when converting stripped MLX checkpoints)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from zeromoe.checkpoints.manifest import (
    GROUP_SIZE,
    ExpertRecordLayout,
    ZMoeManifest,
    dequantize_block_fp8,
    pack_single_expert_record,
)


def infer_default_mtp_repo(repo_id: str | None) -> str | None:
    """Infer upstream HF checkpoint carrying `mtp.*` weights when an MLX 4-bit repo omits them."""
    if not repo_id:
        return None
    low = repo_id.lower()
    if "mlx-community/" not in low and "lmstudio-community/" not in low:
        return None
    if "qwen4-35b-a3b" in low:
        return "Qwen/Qwen4-35B-A3B"
    if "qwen3.6-35b-a3b" in low:
        return "Qwen/Qwen3.6-35B-A3B"
    if "qwen3.8-flash-next" in low:
        return "Qwen/Qwen3.8-Flash-Next"
    return None


def decode_raw_safetensor_bytes(raw_bytes: bytes, dtype_str: str, shape: list[int]) -> np.ndarray:
    """Decode raw safetensors byte slice (`BF16`, `F16`, `F32`, `I64`, `U32`, `F8_E4M3`) into numpy float32/int."""
    dt = dtype_str.upper()
    if dt == "BF16":
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(shape).copy()
    if dt == "F16":
        return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shape)
    if dt == "F32":
        return np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape).copy()
    if dt == "I64":
        return np.frombuffer(raw_bytes, dtype=np.int64).reshape(shape).copy()
    if dt == "U32":
        return np.frombuffer(raw_bytes, dtype=np.uint32).reshape(shape).copy()
    if dt in ("F8_E4M3", "U8"):
        return np.frombuffer(raw_bytes, dtype=np.uint8).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors raw dtype={dtype_str!r}")


def write_mtp_expert_minislab(
    slab_dir: Path,
    *,
    model_id: str,
    model_type: str,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    moe_inter_dim: int,
    gu_3d: np.ndarray,
    dn_3d: np.ndarray,
    hi_only: bool,
) -> None:
    """Write `mtp.layers.0`'s routed MoE experts into `<slab_dir>/mtp_slab/` (`1`-layer `.zmoe` slab)."""
    mtp_dir = slab_dir / "mtp_slab"
    mtp_dir.mkdir(parents=True, exist_ok=True)
    lay = ExpertRecordLayout.from_dims(hidden_dim, moe_inter_dim)
    with open(mtp_dir / "experts_hi.bin", "wb") as fh, open(mtp_dir / "experts_lo.bin", "wb") as fl:
        fh.truncate(num_experts * lay.hi_stride_bytes)
        fl.truncate(0 if hi_only else num_experts * lay.lo_stride_bytes)
        for e_i in range(num_experts):
            w13 = gu_3d[e_i].astype(np.float32)
            w2 = dn_3d[e_i].astype(np.float32)
            if hidden_dim != 2 * moe_inter_dim and w13.shape == (hidden_dim, 2 * moe_inter_dim):
                w13 = w13.T
            if moe_inter_dim != hidden_dim and w2.shape == (moe_inter_dim, hidden_dim):
                w2 = w2.T
            hi_rec, lo_rec = pack_single_expert_record(w13, w2, lay)
            fh.seek(e_i * lay.hi_stride_bytes)
            fh.write(hi_rec)
            if not hi_only:
                fl.seek(e_i * lay.lo_stride_bytes)
                fl.write(lo_rec)
        fh.flush()
        fl.flush()
    save_file({"_placeholder": np.zeros((1,), dtype=np.float32)}, str(mtp_dir / "dense.safetensors"))
    ZMoeManifest(
        format_version="zmoe-2plus2-v1",
        model_id=f"{model_id}#mtp",
        model_type=model_type,
        num_layers=1,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        moe_inter_dim=moe_inter_dim,
        group_size=GROUP_SIZE,
        layout=asdict(lay),
        skipped_multimodal_tensors=0,
        classified_tensor_count=num_experts * 2,
        hi_only=hi_only,
        profile="S" if hi_only else "L",
    ).save(mtp_dir)


def graft_mtp_from_hf_repo(
    mtp_repo_id: str,
    slab_dir: Path,
    dense_tensors: dict[str, Any],
    *,
    model_type: str,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    moe_inter_dim: int,
    hi_only: bool = False,
) -> int:
    """Selectively fetch ONLY `mtp.*` byte ranges from `mtp_repo_id` via HTTP `Range` (`0` wasted shard downloads)."""
    import struct
    import urllib.request

    base_url = f"https://huggingface.co/{mtp_repo_id.strip('/')}/resolve/main"
    idx_data = json.loads(urllib.request.urlopen(f"{base_url}/model.safetensors.index.json", timeout=30).read())
    weight_map: dict[str, str] = idx_data.get("weight_map", {})
    mtp_by_shard: dict[str, list[str]] = {}
    for k_name, shard_fn in weight_map.items():
        if k_name.startswith("mtp."):
            mtp_by_shard.setdefault(shard_fn, []).append(k_name)
    if not mtp_by_shard:
        return 0

    try:
        from huggingface_hub import get_token

        hf_tok = get_token()
    except Exception:
        hf_tok = None

    def _http_range(url: str, start: int, end_inclusive: int) -> bytes:
        hdrs = {"Range": f"bytes={start}-{end_inclusive}"}
        if hf_tok:
            hdrs["Authorization"] = f"Bearer {hf_tok}"
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()

    raw_mtp: dict[str, np.ndarray] = {}
    mtp_gu: np.ndarray | None = None
    mtp_dn: np.ndarray | None = None
    grafted = 0

    print(
        f"[zmoe mtp] Grafting NativeMTP via HTTP Range from {mtp_repo_id} ({len(mtp_by_shard)} shard headers)...",
        flush=True,
    )
    for shard_fn in sorted(mtp_by_shard):
        s_url = f"{base_url}/{shard_fn}"
        probe = _http_range(s_url, 0, 65535)
        hlen = struct.unpack("<Q", probe[:8])[0]
        if 8 + hlen > len(probe):
            probe = _http_range(s_url, 0, 8 + hlen - 1)
        hdr = json.loads(probe[8 : 8 + hlen])
        data_base = 8 + hlen

        needed_keys = list(mtp_by_shard[shard_fn])
        for k in list(needed_keys):
            if f"{k}_scale_inv" in hdr and f"{k}_scale_inv" not in needed_keys:
                needed_keys.append(f"{k}_scale_inv")

        for k_name in sorted(needed_keys):
            meta = hdr[k_name]
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            payload = _http_range(s_url, data_base + off0, data_base + off1 - 1)
            raw_mtp[k_name] = decode_raw_safetensor_bytes(payload, meta["dtype"], list(meta["shape"]))

        for k_name in sorted(mtp_by_shard[shard_fn]):
            if k_name.endswith("_scale_inv") or k_name not in raw_mtp:
                continue
            arr = raw_mtp.pop(k_name)
            sc_k = f"{k_name}_scale_inv"
            if sc_k in raw_mtp:
                sc_inv = raw_mtp.pop(sc_k)
                if arr.ndim == 2:
                    arr = dequantize_block_fp8(arr, sc_inv)
                elif arr.ndim == 3:
                    arr = np.stack([dequantize_block_fp8(arr[e], sc_inv[e]) for e in range(arr.shape[0])], axis=0)

            if k_name.endswith("mlp.experts.gate_up_proj") or k_name.endswith("mlp.experts.gate_up_proj.weight"):
                mtp_gu = arr.astype(np.float16)
                grafted += 1
            elif k_name.endswith("mlp.experts.down_proj") or k_name.endswith("mlp.experts.down_proj.weight"):
                mtp_dn = arr.astype(np.float16)
                grafted += 1
            else:
                dense_tensors[k_name] = arr.astype(np.float16)
                grafted += 1

            if mtp_gu is not None and mtp_dn is not None:
                write_mtp_expert_minislab(
                    slab_dir,
                    model_id=mtp_repo_id,
                    model_type=model_type,
                    num_experts=num_experts,
                    top_k=top_k,
                    hidden_dim=hidden_dim,
                    moe_inter_dim=moe_inter_dim,
                    gu_3d=mtp_gu,
                    dn_3d=mtp_dn,
                    hi_only=hi_only,
                )
                mtp_gu = None
                mtp_dn = None

    g_sh = dense_tensors.pop("mtp.layers.0.mlp.shared_expert.gate_proj.weight", None)
    u_sh = dense_tensors.pop("mtp.layers.0.mlp.shared_expert.up_proj.weight", None)
    if g_sh is not None and u_sh is not None:
        dense_tensors["mtp.layers.0.moe.shared_w13.weight"] = np.concatenate([g_sh, u_sh], axis=0).astype(np.float16)
    d_sh = dense_tensors.pop("mtp.layers.0.mlp.shared_expert.down_proj.weight", None)
    if d_sh is not None:
        dense_tensors["mtp.layers.0.moe.shared_w2.weight"] = d_sh.astype(np.float16)

    return grafted
