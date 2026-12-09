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
