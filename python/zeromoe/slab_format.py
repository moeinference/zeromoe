"""Progressive `2+2` Bit-Plane `.zmoe` Slab Format & Streaming Shard-Delete Converter.

Directory layout of `<model>.zmoe/`:
- `manifest.json`: geometry, layer types, byte offsets, 100% tensor accounting ledger.
- `dense.safetensors`: non-routed trunk weights (norms, routers, QSA/GQA/DeltaNet, shared experts,
  embeddings, `lm_head`, optional `mtp` layer).
- `experts_hi.bin`: 4096-byte aligned `[L, E]` records of `[w13_q_hi | w13_s | w13_z | w2_q_hi | w2_s | w2_z]`.
- `experts_lo.bin`: 4096-byte aligned `[L, E]` records of `[w13_q_lo | w2_q_lo]`.
- `ple_ngram.bin` (optional): raw `FP8`/`INT8` memory-mapped N-gram table (`0` VRAM).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

from zeromoe._rs import py_merge_hi_lo_to_int4, py_pack_2plus2_g64

PAGE_ALIGN = 4096
GROUP_SIZE = 64


def align_up(n: int, align: int = PAGE_ALIGN) -> int:
    return ((n + align - 1) // align) * align


@dataclass(frozen=True)
class ExpertRecordLayout:
    hidden_dim: int  # K
    inter_dim: int  # N
    w13_hi_bytes: int
    w13_scale_bytes: int
    w13_zero_bytes: int
    w2_hi_bytes: int
    w2_scale_bytes: int
    w2_zero_bytes: int
    hi_record_bytes: int
    hi_stride_bytes: int
    w13_lo_bytes: int
    w2_lo_bytes: int
    lo_record_bytes: int
    lo_stride_bytes: int
    hot_4bit_expert_bytes: int

    @classmethod
    def from_dims(cls, hidden_dim: int, inter_dim: int) -> ExpertRecordLayout:
        if hidden_dim % GROUP_SIZE != 0 or inter_dim % GROUP_SIZE != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) and inter_dim ({inter_dim}) must be multiples of 64")
        k, n = hidden_dim, inter_dim
        # 2-bit: 16 weights per uint32 (4 bytes) -> 0.25 bytes/weight
        w13_hi = (2 * n * k) // 4
        w13_sc = ((2 * n * k) // GROUP_SIZE) * 2
        w13_zr = w13_sc
        w2_hi = (k * n) // 4
        w2_sc = ((k * n) // GROUP_SIZE) * 2
        w2_zr = w2_sc
        hi_rec = w13_hi + w13_sc + w13_zr + w2_hi + w2_sc + w2_zr
        lo_rec = w13_hi + w2_hi
        # Hot 4-bit in memory: w13_q4 (0.5 B/w) + w2_q4 (0.5 B/w) + scales + zeros
        hot4_bytes = (2 * n * k) // 2 + (k * n) // 2 + w13_sc + w13_zr + w2_sc + w2_zr
        return cls(
            hidden_dim=k,
            inter_dim=n,
            w13_hi_bytes=w13_hi,
            w13_scale_bytes=w13_sc,
            w13_zero_bytes=w13_zr,
            w2_hi_bytes=w2_hi,
            w2_scale_bytes=w2_sc,
            w2_zero_bytes=w2_zr,
            hi_record_bytes=hi_rec,
            hi_stride_bytes=align_up(hi_rec),
            w13_lo_bytes=w13_hi,
            w2_lo_bytes=w2_hi,
            lo_record_bytes=lo_rec,
            lo_stride_bytes=align_up(lo_rec),
            hot_4bit_expert_bytes=hot4_bytes,
        )


@dataclass
class ZMoeManifest:
    format_version: str
    model_id: str
    model_type: str
    num_layers: int
    num_experts: int
    top_k: int
    hidden_dim: int
    moe_inter_dim: int
    group_size: int
    layout: dict[str, int]
    skipped_multimodal_tensors: int
    classified_tensor_count: int
    has_ple_table: bool = False
    ple_row_bytes: int = 0
    has_native_mtp: bool = False
    layer_types: list[str] | None = None

    def save(self, slab_dir: Path) -> None:
        (slab_dir / "manifest.json").write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, slab_dir: Path) -> ZMoeManifest:
        data = json.loads((slab_dir / "manifest.json").read_text(encoding="utf-8"))
        return cls(**data)


@dataclass
class UnpackedHiExpert:
    w13_q_hi: np.ndarray  # uint32 [2*N, K // 16]
    w13_scale: np.ndarray  # float16 [2*N, K // 64]
    w13_zero: np.ndarray  # float16 [2*N, K // 64]
    w2_q_hi: np.ndarray  # uint32 [K, N // 16]
    w2_scale: np.ndarray  # float16 [K, N // 64]
    w2_zero: np.ndarray  # float16 [K, N // 64]


@dataclass
class UnpackedHot4Expert:
    w13_q4: np.ndarray  # uint32 [2*N, K // 8]
    w13_scale: np.ndarray  # float16 [2*N, K // 64]
    w13_zero: np.ndarray  # float16 [2*N, K // 64]
    w2_q4: np.ndarray  # uint32 [K, N // 8]
    w2_scale: np.ndarray  # float16 [K, N // 64]
    w2_zero: np.ndarray  # float16 [K, N // 64]


def pack_single_expert_record(
    w13_f32: np.ndarray,
    w2_f32: np.ndarray,
    layout: ExpertRecordLayout,
) -> tuple[bytes, bytes]:
    """Pack `w13` (`[2*N, K]`) and `w2` (`[K, N]`) float32 arrays into padded `(hi_record, lo_record)`."""
    k, n = layout.hidden_dim, layout.inter_dim
    w13_c = np.ascontiguousarray(w13_f32, dtype=np.float32)
    w2_c = np.ascontiguousarray(w2_f32, dtype=np.float32)
    if w13_c.shape != (2 * n, k) or w2_c.shape != (k, n):
        raise ValueError(f"Expected w13={(2 * n, k)}, w2={(k, n)}; got {w13_c.shape}, {w2_c.shape}")

    hi13, lo13, sc13, zr13 = py_pack_2plus2_g64(w13_c.tobytes(), 2 * n, k)
    hi2, lo2, sc2, zr2 = py_pack_2plus2_g64(w2_c.tobytes(), k, n)

    hi_payload = b"".join([hi13, sc13, zr13, hi2, sc2, zr2])
    lo_payload = b"".join([lo13, lo2])
    assert len(hi_payload) == layout.hi_record_bytes
    assert len(lo_payload) == layout.lo_record_bytes

    hi_padded = hi_payload + b"\x00" * (layout.hi_stride_bytes - layout.hi_record_bytes)
    lo_padded = lo_payload + b"\x00" * (layout.lo_stride_bytes - layout.lo_record_bytes)
    return hi_padded, lo_padded


def parse_hi_record(raw_hi: bytes, layout: ExpertRecordLayout) -> UnpackedHiExpert:
    """Zero-copy view slice of a raw `hi_record` byte buffer into structured numpy views."""
    k, n = layout.hidden_dim, layout.inter_dim
    off = 0
    b_w13_hi = raw_hi[off : off + layout.w13_hi_bytes]
    off += layout.w13_hi_bytes
    b_w13_sc = raw_hi[off : off + layout.w13_scale_bytes]
    off += layout.w13_scale_bytes
    b_w13_zr = raw_hi[off : off + layout.w13_zero_bytes]
    off += layout.w13_zero_bytes
    b_w2_hi = raw_hi[off : off + layout.w2_hi_bytes]
    off += layout.w2_hi_bytes
    b_w2_sc = raw_hi[off : off + layout.w2_scale_bytes]
    off += layout.w2_scale_bytes
    b_w2_zr = raw_hi[off : off + layout.w2_zero_bytes]

    return UnpackedHiExpert(
        w13_q_hi=np.frombuffer(b_w13_hi, dtype=np.uint32).reshape(2 * n, k // 16).copy(),
        w13_scale=np.frombuffer(b_w13_sc, dtype=np.float16).reshape(2 * n, k // GROUP_SIZE).copy(),
        w13_zero=np.frombuffer(b_w13_zr, dtype=np.float16).reshape(2 * n, k // GROUP_SIZE).copy(),
        w2_q_hi=np.frombuffer(b_w2_hi, dtype=np.uint32).reshape(k, n // 16).copy(),
        w2_scale=np.frombuffer(b_w2_sc, dtype=np.float16).reshape(k, n // GROUP_SIZE).copy(),
        w2_zero=np.frombuffer(b_w2_zr, dtype=np.float16).reshape(k, n // GROUP_SIZE).copy(),
    )


def promote_hi_and_lo_to_hot4(
    hi_exp: UnpackedHiExpert,
    raw_lo: bytes,
    layout: ExpertRecordLayout,
) -> UnpackedHot4Expert:
    """Upgrade a `2-bit` `UnpackedHiExpert` + raw `experts_lo.bin` record into exact `4-bit` via Rust SIMD."""
    k, n = layout.hidden_dim, layout.inter_dim
    b_w13_lo = raw_lo[: layout.w13_lo_bytes]
    b_w2_lo = raw_lo[layout.w13_lo_bytes : layout.w13_lo_bytes + layout.w2_lo_bytes]

    q4_13 = py_merge_hi_lo_to_int4(hi_exp.w13_q_hi.tobytes(), b_w13_lo)
    q4_2 = py_merge_hi_lo_to_int4(hi_exp.w2_q_hi.tobytes(), b_w2_lo)
    return UnpackedHot4Expert(
        w13_q4=np.frombuffer(q4_13, dtype=np.uint32).reshape(2 * n, k // 8).copy(),
        w13_scale=hi_exp.w13_scale,
        w13_zero=hi_exp.w13_zero,
        w2_q4=np.frombuffer(q4_2, dtype=np.uint32).reshape(k, n // 8).copy(),
        w2_scale=hi_exp.w2_scale,
        w2_zero=hi_exp.w2_zero,
    )


def dequantize_block_fp8(weight_fp8_u8: np.ndarray, scale_inv: np.ndarray, block: int = 128) -> np.ndarray:
    """Dequantize E4M3 (`uint8` raw bits or float8) `[Out, In]` with `[ceil(Out/B), ceil(In/B)]` `weight_scale_inv`."""
    if weight_fp8_u8.dtype != np.uint8:
        w_f32 = weight_fp8_u8.astype(np.float32)
    else:
        # Vectorized IEEE E4M3FN decode (`1 sign | 4 exp (bias 7) | 3 mantissa`)
        u = weight_fp8_u8.astype(np.uint32)
        sign = np.where((u >> 7) != 0, -1.0, 1.0).astype(np.float32)
        exp = ((u >> 3) & 0xF).astype(np.int32)
        mant = (u & 0x7).astype(np.float32)
        val = np.where(
            exp == 0,
            (mant / 8.0) * (2.0**-6),
            np.where((exp == 15) & (mant == 7), 0.0, (1.0 + mant / 8.0) * (2.0 ** (exp - 7))),
        ).astype(np.float32)
        w_f32 = sign * val

    out_d, in_d = w_f32.shape
    s_rep = np.repeat(np.repeat(scale_inv.astype(np.float32), block, axis=0)[:out_d, :], block, axis=1)[:, :in_d]
    return w_f32 * s_rep


SKIP_PREFIXES = ("visual.", "model.visual.", "vision_tower.", "audio_tokenizer.", "audio.")


def is_skipped_multimodal_tensor(name: str) -> bool:
    return name.startswith(SKIP_PREFIXES)


def build_zmoe_slab_from_experts(
    out_dir: str | Path,
    *,
    model_id: str,
    model_type: str,
    num_layers: int,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    moe_inter_dim: int,
    expert_weights_iter: Any,
    dense_tensors: dict[str, np.ndarray],
    skipped_multimodal_count: int = 0,
) -> ZMoeManifest:
    """Stream-build a `.zmoe` directory from an iterator yielding `(layer_idx, expert_id, w13_f32, w2_f32)`."""
    slab_path = Path(out_dir)
    slab_path.mkdir(parents=True, exist_ok=True)
    layout = ExpertRecordLayout.from_dims(hidden_dim, moe_inter_dim)

    hi_path = slab_path / "experts_hi.bin"
    lo_path = slab_path / "experts_lo.bin"
    total_hi = num_layers * num_experts * layout.hi_stride_bytes
    total_lo = num_layers * num_experts * layout.lo_stride_bytes

    seen: set[tuple[int, int]] = set()
    with open(hi_path, "wb") as f_hi, open(lo_path, "wb") as f_lo:
        f_hi.truncate(total_hi)
        f_lo.truncate(total_lo)
        for l_idx, e_idx, w13, w2 in expert_weights_iter:
            hi_rec, lo_rec = pack_single_expert_record(w13, w2, layout)
            slot = l_idx * num_experts + e_idx
            f_hi.seek(slot * layout.hi_stride_bytes)
            f_hi.write(hi_rec)
            f_lo.seek(slot * layout.lo_stride_bytes)
            f_lo.write(lo_rec)
            seen.add((int(l_idx), int(e_idx)))
        f_hi.flush()
        f_lo.flush()

    expected_total = num_layers * num_experts
    if len(seen) != expected_total:
        raise RuntimeError(f"Incomplete expert coverage: wrote {len(seen)} of {expected_total} experts")

    clean_dense: dict[str, np.ndarray] = {}
    skipped = skipped_multimodal_count
    for k_name, arr in dense_tensors.items():
        if is_skipped_multimodal_tensor(k_name):
            skipped += 1
            continue
        clean_dense[k_name] = np.ascontiguousarray(arr)

    if clean_dense:
        save_file(clean_dense, str(slab_path / "dense.safetensors"))
    else:
        save_file({"_placeholder": np.zeros((1,), dtype=np.float32)}, str(slab_path / "dense.safetensors"))

    has_mtp = any("mtp" in k_name.lower() for k_name in clean_dense)
    manifest = ZMoeManifest(
        format_version="zmoe-2plus2-v1",
        model_id=model_id,
        model_type=model_type,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        moe_inter_dim=moe_inter_dim,
        group_size=GROUP_SIZE,
        layout=asdict(layout),
        skipped_multimodal_tensors=skipped,
        classified_tensor_count=len(clean_dense) + expected_total * 2,
        has_native_mtp=has_mtp,
    )
    manifest.save(slab_path)
    return manifest


def load_dense_trunk(slab_dir: str | Path) -> dict[str, np.ndarray]:
    tensors = load_file(str(Path(slab_dir) / "dense.safetensors"))
    tensors.pop("_placeholder", None)
    return tensors


def _read_safetensor_as_f32(st_handle: Any, shard_path: Path, key: str, all_keys: set[str]) -> np.ndarray:
    """Read a safetensor slice as float32, transparently handling BF16 (`uint16` raw), Block-FP8, and MLX 4-bit."""
    scale_inv_key = f"{key}_scale_inv"
    if key.endswith(".weight"):
        stem = key[: -len(".weight")]
        mlx_scales = f"{stem}.scales"
        mlx_biases = f"{stem}.biases"
        if mlx_scales in all_keys and mlx_biases in all_keys:
            q_u32 = st_handle.get_tensor(key)
            sc = _tensor_to_f32(st_handle, shard_path, mlx_scales)
            bi = _tensor_to_f32(st_handle, shard_path, mlx_biases)
            return _dequantize_mlx_packed_u32(q_u32, sc, bi)
    arr = _tensor_to_f32(st_handle, shard_path, key)
    if scale_inv_key in all_keys:
        sc_inv = _tensor_to_f32(st_handle, shard_path, scale_inv_key)
        if arr.ndim == 2:
            return dequantize_block_fp8(arr, sc_inv)
        if arr.ndim == 3:
            return np.stack([dequantize_block_fp8(arr[e], sc_inv[e]) for e in range(arr.shape[0])], axis=0)
    return arr


def _tensor_to_f32(st_handle: Any, shard_path: Path, key: str) -> np.ndarray:
    """Load any safetensors dtype (including BF16/FP8 on numpy without float8/bfloat16) into float32 numpy."""
    try:
        t = st_handle.get_tensor(key)
        return t.astype(np.float32)
    except TypeError:
        # Fallback via PyTorch safetensors loader for bfloat16 / float8_e4m3fn
        from safetensors import safe_open as torch_safe_open

        with torch_safe_open(str(shard_path), framework="pt", device="cpu") as pt_f:
            pt_t = pt_f.get_tensor(key)
            return pt_t.to(dtype=pt_t.dtype).float().numpy()


def _dequantize_mlx_packed_u32(q_u32: np.ndarray, scales: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """Dequantize MLX affine packed `uint32` (`4-bit` -> 8/u32 or `8-bit` -> 4/u32) `[..., Out, In_packed]`."""
    in_groups = scales.shape[-1]
    packed_words = q_u32.shape[-1]
    # Infer bits & group_size from shapes: total_weights = packed_words * (32 // bits) == in_groups * gs
    # Common MLX pairs: (bits=4, 8/word) or (bits=8, 4/word)
    if (packed_words * 8) % in_groups == 0 and (packed_words * 8) // in_groups in (32, 64, 128):
        bits, per_word = 4, 8
    elif (packed_words * 4) % in_groups == 0:
        bits, per_word = 8, 4
    else:
        bits, per_word = 4, 8
    mask = (1 << bits) - 1
    shifts = np.arange(0, 32, bits, dtype=np.uint32)[:per_word]
    unpacked = ((q_u32[..., None].astype(np.uint32) >> shifts) & mask).astype(np.float32)
    flat = unpacked.reshape(*q_u32.shape[:-1], packed_words * per_word)
    gs = flat.shape[-1] // in_groups
    sc_rep = np.repeat(scales, gs, axis=-1)
    bi_rep = np.repeat(biases, gs, axis=-1)
    return flat * sc_rep + bi_rep


def _canonicalize_dense_key(raw_key: str) -> str | None:
    """Map HF / MLX dense trunk tensor names onto ZeroMoE's canonical `dense.safetensors` schema."""
    k = raw_key
    for pfx in ("language_model.model.", "language_model.", "model."):
        if k.startswith(pfx):
            k = k[len(pfx) :]
            break

    if k in ("embed_tokens.weight", "norm.weight", "lm_head.weight"):
        return k
    if k.startswith("layers."):
        parts = k.split(".")
        l_idx = parts[1]
        rest = ".".join(parts[2:])
        direct_map = {
            "input_layernorm.weight": "input_layernorm.weight",
            "post_attention_layernorm.weight": "post_attention_layernorm.weight",
            "self_attn.q_proj.weight": "attn.q_proj.weight",
            "self_attn.k_proj.weight": "attn.k_proj.weight",
            "self_attn.v_proj.weight": "attn.v_proj.weight",
            "self_attn.o_proj.weight": "attn.o_proj.weight",
            "self_attn.q_norm.weight": "attn.q_norm.weight",
            "self_attn.k_norm.weight": "attn.k_norm.weight",
            "self_attn.idx_q.weight": "attn.idx_q.weight",
            "self_attn.idx_k.weight": "attn.idx_k.weight",
            "linear_attn.in_proj.weight": "mixer.in_proj.weight",
            "linear_attn.conv1d.weight": "mixer.conv1d.weight",
            "linear_attn.norm.weight": "mixer.norm.weight",
            "linear_attn.out_proj.weight": "mixer.out_proj.weight",
            "linear_attn.dt_bias": "mixer.dt_bias",
            "linear_attn.A_log": "mixer.A_log",
            "mlp.gate.weight": "moe.router.weight",
            "mlp.gate.e_score_correction_bias": "moe.router.score_bias",
            "mlp.shared_expert_gate.weight": "moe.shared_gate.weight",
            "mlp.shared_expert.down_proj.weight": "moe.shared_w2.weight",
            "mlp.shared_experts.down_proj.weight": "moe.shared_w2.weight",
        }
        if rest in direct_map:
            return f"layers.{l_idx}.{direct_map[rest]}"
    if k.startswith("mtp."):
        return k
    return None


def convert_hf_checkpoint_to_zmoe(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    model_id: str | None = None,
    delete_shards_after_pack: bool = False,
) -> ZMoeManifest:
    """Convert a local HuggingFace / MLX MoE checkpoint directory into a `.zmoe` `2+2` bit-plane slab.

    Enforces the 100% Tensor Accounting Ledger: every tensor in every shard must be accounted for as
    either `ROUTED_EXPERT`, `AUX_QUANT_META`, `DENSE_TRUNK`, or `SKIP_MULTIMODAL`.
    """
    import re
    import shutil

    from safetensors import safe_open

    sdir = Path(src_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    cfg = raw_cfg.get("text_config", raw_cfg)
    mtype = str(cfg.get("model_type", raw_cfg.get("model_type", "qwen3_moe")))
    num_layers = int(cfg["num_hidden_layers"])
    num_experts = int(cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts"))
    top_k = int(cfg.get("num_experts_per_tok", 8))
    hidden_dim = int(cfg["hidden_size"])
    moe_inter_dim = int(cfg.get("moe_intermediate_size") or cfg.get("intermediate_size"))
    layer_types = cfg.get("layer_types")

    layout = ExpertRecordLayout.from_dims(hidden_dim, moe_inter_dim)
    hi_path = odir / "experts_hi.bin"
    lo_path = odir / "experts_lo.bin"

    shard_paths = sorted(sdir.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {sdir}")

    # Regex patterns for 3D fused experts and 2D per-expert weights
    re_3d_gu = re.compile(r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.mlp\.experts\.gate_up_proj(?:\.weight)?$")
    re_3d_dn = re.compile(r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.mlp\.experts\.down_proj(?:\.weight)?$")
    re_sw_g = re.compile(r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.mlp\.switch_mlp\.gate_proj\.weight$")
    re_sw_u = re.compile(r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.mlp\.switch_mlp\.up_proj\.weight$")
    re_sw_d = re.compile(r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.mlp\.switch_mlp\.down_proj\.weight$")
    re_2d = re.compile(
        r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
    )
    re_shared_gu = re.compile(
        r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.mlp\.shared_experts?\.(gate_proj|up_proj)\.weight$"
    )

    pending_experts: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    pending_3d: dict[int, dict[str, np.ndarray]] = {}
    pending_shared: dict[int, dict[str, np.ndarray]] = {}
    dense_tensors: dict[str, np.ndarray] = {}
    written_experts: set[tuple[int, int]] = set()
    skipped_mm = 0
    classified_count = 0

    with open(hi_path, "wb") as f_hi, open(lo_path, "wb") as f_lo:
        f_hi.truncate(num_layers * num_experts * layout.hi_stride_bytes)
        f_lo.truncate(num_layers * num_experts * layout.lo_stride_bytes)

        def _flush_expert(l_i: int, e_i: int, w13_arr: np.ndarray, w2_arr: np.ndarray) -> None:
            # Handle transposed HF 3D convention (e.g. [K, 2*N] instead of [2*N, K])
            if w13_arr.shape == (hidden_dim, 2 * moe_inter_dim):
                w13_arr = w13_arr.T
            if w2_arr.shape == (moe_inter_dim, hidden_dim):
                w2_arr = w2_arr.T
            hi_rec, lo_rec = pack_single_expert_record(w13_arr, w2_arr, layout)
            slot = l_i * num_experts + e_i
            f_hi.seek(slot * layout.hi_stride_bytes)
            f_hi.write(hi_rec)
            f_lo.seek(slot * layout.lo_stride_bytes)
            f_lo.write(lo_rec)
            written_experts.add((l_i, e_i))

        for sp in shard_paths:
            with safe_open(str(sp), framework="numpy") as st:
                keys = set(st.keys())
                for k_name in sorted(keys):
                    if is_skipped_multimodal_tensor(k_name) or ".visual." in k_name:
                        skipped_mm += 1
                        continue
                    if k_name.endswith(("_scale_inv", ".scales", ".biases")):
                        classified_count += 1
                        continue

                    m_3gu = re_3d_gu.match(k_name)
                    if m_3gu:
                        l_i = int(m_3gu.group(1))
                        pending_3d.setdefault(l_i, {})["gu"] = _read_safetensor_as_f32(st, sp, k_name, keys)
                        classified_count += 1
                        if "dn" in pending_3d[l_i]:
                            gu_3d = pending_3d[l_i].pop("gu")
                            dn_3d = pending_3d[l_i].pop("dn")
                            for e_i in range(num_experts):
                                _flush_expert(l_i, e_i, gu_3d[e_i], dn_3d[e_i])
                        continue

                    m_3dn = re_3d_dn.match(k_name)
                    if m_3dn:
                        l_i = int(m_3dn.group(1))
                        pending_3d.setdefault(l_i, {})["dn"] = _read_safetensor_as_f32(st, sp, k_name, keys)
                        classified_count += 1
                        if "gu" in pending_3d[l_i]:
                            gu_3d = pending_3d[l_i].pop("gu")
                            dn_3d = pending_3d[l_i].pop("dn")
                            for e_i in range(num_experts):
                                _flush_expert(l_i, e_i, gu_3d[e_i], dn_3d[e_i])
                        continue

                    for rx, tag in ((re_sw_g, "g"), (re_sw_u, "u"), (re_sw_d, "d")):
                        msw = rx.match(k_name)
                        if msw:
                            l_i = int(msw.group(1))
                            pending_3d.setdefault(l_i, {})[tag] = _read_safetensor_as_f32(st, sp, k_name, keys)
                            classified_count += 1
                            d3 = pending_3d[l_i]
                            if "g" in d3 and "u" in d3 and "d" in d3:
                                g3, u3, dn3 = d3.pop("g"), d3.pop("u"), d3.pop("d")
                                for e_i in range(num_experts):
                                    _flush_expert(l_i, e_i, np.concatenate([g3[e_i], u3[e_i]], axis=0), dn3[e_i])
                            break
                    else:
                        m2 = re_2d.match(k_name)
                        if m2:
                            l_i, e_i, proj_kind = int(m2.group(1)), int(m2.group(2)), m2.group(3)
                            pe = pending_experts.setdefault((l_i, e_i), {})
                            pe[proj_kind] = _read_safetensor_as_f32(st, sp, k_name, keys)
                            classified_count += 1
                            if len(pe) == 3:
                                w13 = np.concatenate([pe.pop("gate_proj"), pe.pop("up_proj")], axis=0)
                                w2 = pe.pop("down_proj")
                                pending_experts.pop((l_i, e_i), None)
                                _flush_expert(l_i, e_i, w13, w2)
                            continue

                        m_sh = re_shared_gu.match(k_name)
                        if m_sh:
                            l_i, p_kind = int(m_sh.group(1)), m_sh.group(2)
                            ps = pending_shared.setdefault(l_i, {})
                            ps[p_kind] = _read_safetensor_as_f32(st, sp, k_name, keys)
                            classified_count += 1
                            if "gate_proj" in ps and "up_proj" in ps:
                                w13_s = np.concatenate([ps.pop("gate_proj"), ps.pop("up_proj")], axis=0)
                                dense_tensors[f"layers.{l_i}.moe.shared_w13.weight"] = w13_s.astype(np.float16)
                            continue

                        canon = _canonicalize_dense_key(k_name)
                        if canon is None:
                            raise ValueError(f"100% Tensor Accounting Ledger failure: unclassified tensor {k_name!r}")
                        arr_f32 = _read_safetensor_as_f32(st, sp, k_name, keys)
                        dt_save = np.float32 if canon.endswith(("dt_bias", "A_log", "score_bias")) else np.float16
                        dense_tensors[canon] = np.ascontiguousarray(arr_f32.astype(dt_save))
                        classified_count += 1

            if delete_shards_after_pack:
                sp.unlink(missing_ok=True)

        f_hi.flush()
        f_lo.flush()

    expected_e = num_layers * num_experts
    if len(written_experts) != expected_e:
        raise RuntimeError(f"Expected {expected_e} routed experts, wrote {len(written_experts)}")

    save_file(dense_tensors, str(odir / "dense.safetensors"))

    # Copy tokenizer & chat_template metadata files verbatim (Zero Commodity Parsing!)
    meta_names = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    )
    for meta_file in meta_names:
        src_m = sdir / meta_file
        if src_m.exists():
            shutil.copy2(src_m, odir / meta_file)

    manifest = ZMoeManifest(
        format_version="zmoe-2plus2-v1",
        model_id=model_id or sdir.name,
        model_type=mtype,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        moe_inter_dim=moe_inter_dim,
        group_size=GROUP_SIZE,
        layout=asdict(layout),
        skipped_multimodal_tensors=skipped_mm,
        classified_tensor_count=classified_count,
        has_native_mtp=any(k.startswith("mtp.") for k in dense_tensors),
        layer_types=layer_types,
    )
    manifest.save(odir)
    return manifest


def pull_and_build_hf_slab(
    repo_id: str,
    out_dir: str | Path,
    *,
    delete_shards_after_pack: bool = True,
) -> ZMoeManifest:
    """Download a HuggingFace MoE repository into a staging folder and stream-convert to `.zmoe`."""
    from huggingface_hub import snapshot_download

    odir = Path(out_dir)
    stage_dir = odir.parent / f".stage_{odir.name}"
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(stage_dir),
        ignore_patterns=["*.msgpack", "*.h5", "original/*", "*visual*"],
    )
    manifest = convert_hf_checkpoint_to_zmoe(
        stage_dir,
        odir,
        model_id=repo_id,
        delete_shards_after_pack=delete_shards_after_pack,
    )
    if delete_shards_after_pack:
        import shutil

        shutil.rmtree(stage_dir, ignore_errors=True)
    return manifest
