"""`.zmoe` Checkpoint Manifest, `L`/`M`/`S` Profiles, and Progressive `2+2` Bit-Plane Record Layout."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file

from zeromoe._rs import (
    py_dequant_int4_g64,
    py_merge_hi_lo_to_int4,
    py_pack_2plus2_g64,
    py_pack_int4_g64,
)

PAGE_ALIGN = 4096
GROUP_SIZE = 64
VALID_PROFILES = ("L", "N", "M", "S")


def normalize_checkpoint_profile(profile: str | None, *, hi_only: bool = False) -> str:
    """Normalize user checkpoint tier (`L` full 4-bit, `N` nested 2+2 exact-4bit, `M` mixed 4/2-bit, `S` 2.5-bit)."""
    if hi_only:
        return "S"
    if not profile:
        return "M"
    p = profile.strip().upper()
    if p in ("L", "LOSSLESS", "STRICT-INT4", "INT4"):
        return "L"
    if p in ("N", "NESTED", "NESTED-4BIT", "BITPLANE"):
        return "N"
    if p in ("M", "MEDIUM", "2+2", "AUTO"):
        return "M"
    if p in ("S", "SMALL", "HI-ONLY", "2BIT"):
        return "S"
    raise ValueError(f"Unsupported checkpoint profile {profile!r}; expected one of {VALID_PROFILES}")


def profile_to_runtime_policy(profile: str | None, *, fallback_manifest_profile: str = "M") -> str:
    """Map `L` / `N` / `M` / `S` profile onto `TieredExpertPool` execution policy."""
    eff = normalize_checkpoint_profile(profile or fallback_manifest_profile)
    if eff == "L":
        return "strict-int4"
    if eff == "N":
        return "nested-4bit"
    return "auto"


@dataclass(frozen=True)
class PrepackedInt4Weight:
    """Pre-quantized Group-64 INT4 linear weight (`w = biases + scales * q4`, 8 nibbles per `uint32`)."""

    qweight: np.ndarray  # uint32 [Out, In // 8]
    scales: np.ndarray  # float16 [Out, In // 64]
    biases: np.ndarray  # float16 [Out, In // 64]

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.qweight.shape[0]), int(self.qweight.shape[1]) * 8)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def nbytes(self) -> int:
        return int(self.qweight.nbytes + self.scales.nbytes + self.biases.nbytes)

    def dequantize_f32(self) -> np.ndarray:
        out_d, in_d = self.shape
        raw = py_dequant_int4_g64(
            np.ascontiguousarray(self.qweight, dtype=np.uint32).tobytes(),
            np.ascontiguousarray(self.scales, dtype=np.float16).tobytes(),
            np.ascontiguousarray(self.biases, dtype=np.float16).tobytes(),
            out_d,
            in_d,
        )
        return np.frombuffer(raw, dtype=np.float32).reshape(out_d, in_d).copy()


def pack_matrix_int4_g64(arr: np.ndarray) -> PrepackedInt4Weight:
    """Quantize a 2D `[Out, In]` float matrix (`In % 64 == 0`) into `PrepackedInt4Weight` via Rust `rayon` SIMD."""
    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
    out_d, in_d = arr_c.shape
    q_b, s_b, z_b = py_pack_int4_g64(arr_c.tobytes(), out_d, in_d)
    return PrepackedInt4Weight(
        qweight=np.frombuffer(q_b, dtype=np.uint32).reshape(out_d, in_d // 8).copy(),
        scales=np.frombuffer(s_b, dtype=np.float16).reshape(out_d, in_d // 64).copy(),
        biases=np.frombuffer(z_b, dtype=np.float16).reshape(out_d, in_d // 64).copy(),
    )


def should_quantize_dense_int4(canon_key: str, out_d: int, in_d: int) -> bool:
    """Return True if `canon_key` (`[out_d, in_d]`) should be stored as 4-bit Group-64 in `dense.safetensors`."""
    if not canon_key.endswith(".weight"):
        return False
    if out_d < 64 or in_d < 512 or (in_d % GROUP_SIZE) != 0:
        return False
    skip_tokens = (
        "router.",
        "shared_gate.",
        "hyper_connection",
        "hc_norm",
        "layernorm",
        "norm.",
        "conv1d",
        "idx_q.",
        "idx_k.",
        "index_qk",
    )
    return not any(tok in canon_key for tok in skip_tokens)


def flatten_dense_for_safetensors(dense_map: dict[str, Any]) -> dict[str, np.ndarray]:
    """Expand any `PrepackedInt4Weight` entries (or quantizable large 2D float matrices) for `save_file`."""
    flat: dict[str, np.ndarray] = {}
    for k_name, val in dense_map.items():
        if isinstance(val, PrepackedInt4Weight):
            stem = k_name[: -len(".weight")] if k_name.endswith(".weight") else k_name
            flat[f"{stem}.qweight"] = np.ascontiguousarray(val.qweight, dtype=np.uint32)
            flat[f"{stem}.scales"] = np.ascontiguousarray(val.scales, dtype=np.float16)
            flat[f"{stem}.biases"] = np.ascontiguousarray(val.biases, dtype=np.float16)
        elif (
            isinstance(val, np.ndarray)
            and val.ndim == 2
            and np.issubdtype(val.dtype, np.floating)
            and should_quantize_dense_int4(k_name, int(val.shape[0]), int(val.shape[1]))
        ):
            packed = pack_matrix_int4_g64(val)
            stem = k_name[: -len(".weight")]
            flat[f"{stem}.qweight"] = packed.qweight
            flat[f"{stem}.scales"] = packed.scales
            flat[f"{stem}.biases"] = packed.biases
        else:
            flat[k_name] = np.ascontiguousarray(val)
    return flat


def unflatten_dense_safetensors(raw_tensors: dict[str, np.ndarray]) -> dict[str, Any]:
    """Reassemble `{stem}.qweight / .scales / .biases` triplets back into `{stem}.weight: PrepackedInt4Weight`."""
    out: dict[str, Any] = {}
    consumed: set[str] = set()
    for k_name in list(raw_tensors.keys()):
        if k_name == "_placeholder" or k_name in consumed:
            continue
        if k_name.endswith(".qweight"):
            stem = k_name[: -len(".qweight")]
            sk, bk = f"{stem}.scales", f"{stem}.biases"
            if sk in raw_tensors and bk in raw_tensors:
                out[f"{stem}.weight"] = PrepackedInt4Weight(
                    qweight=raw_tensors[k_name],
                    scales=raw_tensors[sk],
                    biases=raw_tensors[bk],
                )
                consumed.update((k_name, sk, bk))
                continue
        if k_name.endswith((".scales", ".biases")):
            stem = k_name.rsplit(".", 1)[0]
            if f"{stem}.qweight" in raw_tensors:
                continue
        out[k_name] = raw_tensors[k_name]
    return out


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
        w13_hi = (2 * n * k) // 4
        w13_sc = ((2 * n * k) // GROUP_SIZE) * 2
        w13_zr = w13_sc
        w2_hi = (k * n) // 4
        w2_sc = ((k * n) // GROUP_SIZE) * 2
        w2_zr = w2_sc
        hi_rec = w13_hi + w13_sc + w13_zr + w2_hi + w2_sc + w2_zr
        lo_rec = w13_hi + w2_hi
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
    hi_only: bool = False
    ple_layer_idx: int = -1
    ple_format: str = "int8"
    profile: str = "M"  # "L" (Lossless 4-bit), "M" (Progressive 2+2), "S" (Compact 2-bit hi_only)
    zipf_order: list[list[int]] | None = None  # [L][E] expert IDs ranked hottest -> coldest
    physically_zipf_sorted: bool = False
    has_zmoe_draft: bool = False
    zmoe_draft_version: int = 0
    layer_entropies: list[float] | None = None  # [L] empirical Shannon entropies H_l (nats, MoE-CORE)
    layer_hot_budgets: list[int] | None = None  # [L] entropy-allocated hot slots summing to default 25% budget
    gemq_hot_mask: list[list[bool]] | None = None  # [L][E] optional GEMQ LP 4-bit assignment mask
    entropy_calibration_tokens: int = 0  # calibration token count backing layer_entropies (>=32768 auto-enables)

    def layer_expert_order(self, layer_idx: int) -> list[int]:
        """Return expert IDs for `layer_idx` ordered from highest to lowest expected activation frequency."""
        if (
            self.zipf_order is not None
            and 0 <= layer_idx < len(self.zipf_order)
            and len(self.zipf_order[layer_idx]) == self.num_experts
        ):
            return [int(e) for e in self.zipf_order[layer_idx]]
        return list(range(self.num_experts))

    def save(self, slab_dir: Path) -> None:
        (slab_dir / "manifest.json").write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, slab_dir: Path) -> ZMoeManifest:
        data = json.loads((slab_dir / "manifest.json").read_text(encoding="utf-8"))
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "profile" not in filtered:
            filtered["profile"] = "S" if filtered.get("hi_only") else "M"
        if filtered.get("entropy_calibration_tokens") is None:
            filtered["entropy_calibration_tokens"] = 0
        else:
            filtered["entropy_calibration_tokens"] = max(0, int(filtered["entropy_calibration_tokens"]))
        return cls(**filtered)


@dataclass
class UnpackedHiExpert:
    w13_q_hi: np.ndarray  # uint32 [2*N, K // 16]
    w13_scale: np.ndarray  # float16 [2*N, K // 64]
    w13_zero: np.ndarray  # float16 [2*N, K // 64]
    w2_q_hi: np.ndarray  # uint32 [K, N // 16]
    w2_scale: np.ndarray  # float16 [K, N // 64]
    w2_zero: np.ndarray  # float16 [K, N // 64]


@dataclass
class UnpackedLoExpert:
    w13_q_lo: np.ndarray  # uint32 [2*N, K // 16]
    w2_q_lo: np.ndarray  # uint32 [K, N // 16]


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


def parse_hi_record(raw_hi: bytes, layout: ExpertRecordLayout, *, copy: bool = True) -> UnpackedHiExpert:
    """Slice a raw `hi_record` byte buffer into structured numpy arrays (`copy=False` for zero-copy staging)."""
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

    def _arr(buf: bytes, dt: Any, shape: tuple[int, int]) -> np.ndarray:
        view = np.frombuffer(buf, dtype=dt).reshape(shape)
        return view.copy() if copy else view

    return UnpackedHiExpert(
        w13_q_hi=_arr(b_w13_hi, np.uint32, (2 * n, k // 16)),
        w13_scale=_arr(b_w13_sc, np.float16, (2 * n, k // GROUP_SIZE)),
        w13_zero=_arr(b_w13_zr, np.float16, (2 * n, k // GROUP_SIZE)),
        w2_q_hi=_arr(b_w2_hi, np.uint32, (k, n // 16)),
        w2_scale=_arr(b_w2_sc, np.float16, (k, n // GROUP_SIZE)),
        w2_zero=_arr(b_w2_zr, np.float16, (k, n // GROUP_SIZE)),
    )


def parse_lo_record(raw_lo: bytes, layout: ExpertRecordLayout, *, copy: bool = True) -> UnpackedLoExpert:
    """Slice a raw `lo_record` (`2.00 b/w`) byte buffer into `(w13_q_lo, w2_q_lo)` `uint32` arrays."""
    k, n = layout.hidden_dim, layout.inter_dim
    b_w13_lo = raw_lo[: layout.w13_lo_bytes]
    b_w2_lo = raw_lo[layout.w13_lo_bytes : layout.w13_lo_bytes + layout.w2_lo_bytes]
    v13 = np.frombuffer(b_w13_lo, dtype=np.uint32).reshape(2 * n, k // 16)
    v2 = np.frombuffer(b_w2_lo, dtype=np.uint32).reshape(k, n // 16)
    if copy:
        return UnpackedLoExpert(w13_q_lo=v13.copy(), w2_q_lo=v2.copy())
    return UnpackedLoExpert(w13_q_lo=v13, w2_q_lo=v2)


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
    return name.startswith(SKIP_PREFIXES) or ".visual." in name or ".vision_tower." in name


def load_dense_trunk(slab_dir: str | Path) -> dict[str, Any]:
    tensors = load_file(str(Path(slab_dir) / "dense.safetensors"))
    return unflatten_dense_safetensors(tensors)
