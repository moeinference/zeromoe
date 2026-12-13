"""`HybridStateCache`: radix prefix cache for joint attention KV + GatedDeltaNet recurrent state.

Designed for single-session agentic coding with long contexts (batch 1, append-mostly conversations):

- Prefill runs in large chunks (`prefill_chunk`, default 2048) instead of tiny blocks, so long tool
  results are processed at full GEMM efficiency.
- Snapshots are sparse: one at the last block boundary of every prompt (the turn boundary an agent comes
  back to) plus optional checkpoints every `snapshot_every` tokens for branch points.
- Attention KV is snapshotted by cursor (O(1)) in RAM-only mode, or materialized and spilled to a
  `4096 B`-aligned `F_NOCACHE` / `O_DIRECT` L2 NVMe SSD slab (`PagedStateSpillStore`) when
  `ssd_spill_dir` is configured, compressing GatedDeltaNet recurrent states via `int8_rowwise` / `bf16`
  with zero OS unified page-cache pollution.
- The number of live RAM snapshots (`max_snapshots` / `max_ram_entries`) and L2 disk bytes
  (`max_ssd_bytes`) are strictly bounded.
"""

from __future__ import annotations

import struct
import types
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from zeromoe._rs import (
    PagedStateSpillStore,
    PyHybridRadixIndex,
    py_compress_f32_to_bf16,
    py_decompress_bf16_to_f32,
    py_dequantize_int8_rowwise_f32,
    py_hash_token_prefix,
    py_quantize_int8_rowwise_f32,
)
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.registry import HybridMoEModel

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch

DEFAULT_MAX_SSD_BYTES: int = 4 * 1024**3  # 4 GiB
VALID_GDN_SPILL_DTYPES: tuple[str, ...] = ("int8_rowwise", "bf16", "fp32")

_SNAPSHOT_WIRE_MAGIC = b"ZMSNP001"
_GDN_FIELD_NAMES = frozenset({"gdn_state", "gdn_states", "recurrent_state", "recurrent_states"})

_TAG_NONE = 0
_TAG_BOOL = 1
_TAG_INT64 = 2
_TAG_FLOAT64 = 3
_TAG_STR = 4
_TAG_BYTES = 5
_TAG_LIST = 6
_TAG_TUPLE = 7
_TAG_DICT = 8
_TAG_HYBRID_SNAPSHOT = 9
_TAG_SIMPLE_NAMESPACE = 10
_TAG_TENSOR_RAW = 11
_TAG_TENSOR_GDN_INT8_ROWWISE = 12
_TAG_TENSOR_GDN_BF16 = 13
_TAG_CUSTOM_OBJ = 14
_TAG_BIGINT = 15

_BACKEND_NUMPY = 0
_BACKEND_TORCH = 1
_BACKEND_MLX = 2

_BACKEND_CODE_TO_NAME = {
    _BACKEND_NUMPY: "numpy",
    _BACKEND_TORCH: "torch",
    _BACKEND_MLX: "mlx",
}

_DTYPE_NAMES: tuple[str, ...] = (
    "float32",
    "float16",
    "bfloat16",
    "float64",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "bool",
)
_DTYPE_TO_CODE: dict[str, int] = {name: idx for idx, name in enumerate(_DTYPE_NAMES)}
_CODE_TO_DTYPE: dict[int, str] = {idx: name for idx, name in enumerate(_DTYPE_NAMES)}
_FLOATING_DTYPE_NAMES = frozenset({"float32", "float16", "bfloat16", "float64"})

_NP_DTYPE_MAP: dict[str, Any] = {
    "float32": np.float32,
    "float16": np.float16,
    "float64": np.float64,
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
    "int64": np.int64,
    "uint64": np.uint64,
    "bool": np.bool_,
}

_CUSTOM_TYPE_TO_ID: dict[type, int] = {}
_CUSTOM_ID_TO_TYPE: dict[int, type] = {}


def _register_custom_type(cls: type) -> int:
    tid = _CUSTOM_TYPE_TO_ID.get(cls)
    if tid is None:
        tid = len(_CUSTOM_TYPE_TO_ID) + 1
        _CUSTOM_TYPE_TO_ID[cls] = tid
        _CUSTOM_ID_TO_TYPE[tid] = cls
    return tid


@dataclass
class RadixTelemetry:
    queries: int = 0
    matched_tokens: int = 0
    computed_tokens: int = 0
    saved_snapshots: int = 0
    invalidated_snapshots: int = 0
    ssd_spills: int = 0
    ssd_hits: int = 0
    ssd_bytes_written: int = 0
    ssd_bytes_read: int = 0


@dataclass
class HybridPrefixSnapshot:
    """Structured prefix state bundle for GQA/QSA KV + GatedDeltaNet recurrent state + PLE/MTP/DFlash."""

    kv_caches: list[Any] = field(default_factory=list)
    gdn_states: list[Any] = field(default_factory=list)
    gdn_conv_bufs: list[Any] = field(default_factory=list)
    qsa_index_caches: list[Any] = field(default_factory=list)
    ple_state: Any = None
    mtp_state: Any = None
    dflash_state: Any = None
    token_history: list[int] = field(default_factory=list)
    extra: Any = None


@dataclass
class _CacheEntry:
    length: int
    tokens: tuple[int, ...]
    prefix_hash: int
    state: Any
    logits: Any = None
    hidden: Any = None
    synced_to_l2: bool = False


def _is_tensor(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return True
    if HAS_TORCH and isinstance(obj, torch.Tensor):
        return True
    if HAS_MLX and isinstance(obj, mx.array):
        return True
    return False


def _tensor_ndim(obj: Any) -> int:
    return int(len(obj.shape))


def _is_gdn_mixer_layer_tuple(obj: tuple[Any, ...]) -> bool:
    """Detect `GatedDeltaNetMixer.export_state()` 3-tuple `(state [H, Dv, Dk], conv_buf [K-1, QKV], pos)`."""
    if len(obj) != 3 or type(obj[2]) is not int:
        return False
    s_t, c_t = obj[0], obj[1]
    if not (_is_tensor(s_t) and _is_tensor(c_t)):
        return False
    return _tensor_ndim(s_t) == 3 and _tensor_ndim(c_t) == 2


def _inspect_tensor_meta(t: Any) -> tuple[int, str, tuple[int, ...], str]:
    shape = tuple(int(d) for d in t.shape)
    if isinstance(t, np.ndarray):
        dt_name = "bool" if t.dtype == np.bool_ else str(t.dtype)
        if dt_name not in _DTYPE_TO_CODE:
            raise TypeError(f"Unsupported numpy dtype for spill: {t.dtype}")
        return _BACKEND_NUMPY, dt_name, shape, ""
    if HAS_TORCH and isinstance(t, torch.Tensor):
        dt_name = str(t.dtype).replace("torch.", "")
        if dt_name not in _DTYPE_TO_CODE:
            raise TypeError(f"Unsupported torch dtype for spill: {t.dtype}")
        return _BACKEND_TORCH, dt_name, shape, str(t.device)
    if HAS_MLX and isinstance(t, mx.array):
        dt_name = str(t.dtype).replace("mlx.core.", "")
        if dt_name == "bool_":
            dt_name = "bool"
        if dt_name not in _DTYPE_TO_CODE:
            raise TypeError(f"Unsupported mlx dtype for spill: {t.dtype}")
        return _BACKEND_MLX, dt_name, shape, ""
    raise TypeError(f"Unsupported tensor object: {type(t)!r}")


def _tensor_to_raw_bytes(t: Any, backend_code: int, dtype_name: str, num_elems: int) -> bytes:
    if num_elems == 0:
        return b""
    if backend_code == _BACKEND_NUMPY:
        return np.ascontiguousarray(t).tobytes()
    if backend_code == _BACKEND_TORCH:
        tc = t.detach().contiguous().cpu()
        if dtype_name == "bfloat16":
            return tc.view(torch.uint16).numpy().tobytes()
        return tc.numpy().tobytes()
    # MLX unified-memory array
    mc = mx.contiguous(t)
    if dtype_name == "bfloat16":
        mv = mc.view(mx.uint16)
        mx.eval(mv)
        return bytes(memoryview(mv))
    mx.eval(mc)
    return bytes(memoryview(mc))


def _tensor_to_f32_bytes(t: Any, backend_code: int, num_elems: int) -> bytes:
    if num_elems == 0:
        return b""
    if backend_code == _BACKEND_NUMPY:
        return np.ascontiguousarray(t, dtype=np.float32).tobytes()
    if backend_code == _BACKEND_TORCH:
        return t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
    mc = mx.contiguous(t.astype(mx.float32))
    mx.eval(mc)
    return bytes(memoryview(mc))


def _reconstruct_from_raw_bytes(
    raw: bytes,
    dtype_name: str,
    shape: tuple[int, ...],
    eff_backend: str,
    device_str: str,
) -> Any:
    num_elems = 1
    for d in shape:
        num_elems *= d

    if eff_backend == "numpy":
        if dtype_name == "bfloat16":
            if num_elems == 0:
                return np.empty(shape, dtype=np.float32)
            f32_b = py_decompress_bf16_to_f32(raw)
            return np.frombuffer(f32_b, dtype=np.float32).copy().reshape(shape)
        np_dt = _NP_DTYPE_MAP[dtype_name]
        if num_elems == 0:
            return np.empty(shape, dtype=np_dt)
        return np.frombuffer(raw, dtype=np_dt).copy().reshape(shape)

    if eff_backend == "torch":
        if not HAS_TORCH:
            return _reconstruct_from_raw_bytes(raw, dtype_name, shape, "numpy", "")
        th_dt = getattr(torch, dtype_name)
        dev = device_str or "cpu"
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        if num_elems == 0:
            return torch.empty(shape, dtype=th_dt, device=dev)
        if dtype_name == "bfloat16":
            u16 = np.frombuffer(raw, dtype=np.uint16).copy()
            return torch.from_numpy(u16).view(torch.bfloat16).reshape(shape).to(device=dev)
        np_arr = np.frombuffer(raw, dtype=_NP_DTYPE_MAP[dtype_name]).copy().reshape(shape)
        return torch.from_numpy(np_arr).to(dtype=th_dt, device=dev)

    if eff_backend == "mlx":
        if not HAS_MLX:
            return _reconstruct_from_raw_bytes(raw, dtype_name, shape, "numpy", "")
        mx_dt = mx.bool_ if dtype_name == "bool" else getattr(mx, dtype_name)
        if num_elems == 0:
            return mx.zeros(shape, dtype=mx_dt)
        if dtype_name == "bfloat16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return mx.array(u16).view(mx.bfloat16).reshape(shape)
        np_arr = np.frombuffer(raw, dtype=_NP_DTYPE_MAP[dtype_name]).reshape(shape)
        return mx.array(np_arr).astype(mx_dt)

    raise ValueError(f"Unknown target backend: {eff_backend!r}")


def _reconstruct_from_f32_bytes(
    f32_raw: bytes,
    orig_dtype_name: str,
    shape: tuple[int, ...],
    eff_backend: str,
    device_str: str,
) -> Any:
    if orig_dtype_name == "float32":
        return _reconstruct_from_raw_bytes(f32_raw, "float32", shape, eff_backend, device_str)
    arr_f32 = _reconstruct_from_raw_bytes(f32_raw, "float32", shape, eff_backend, device_str)
    if eff_backend == "numpy":
        if orig_dtype_name == "bfloat16":
            return arr_f32
        return arr_f32.astype(_NP_DTYPE_MAP[orig_dtype_name])
    if eff_backend == "torch" and HAS_TORCH:
        return arr_f32.to(dtype=getattr(torch, orig_dtype_name))
    if eff_backend == "mlx" and HAS_MLX:
        mx_dt = mx.bool_ if orig_dtype_name == "bool" else getattr(mx, orig_dtype_name)
        return arr_f32.astype(mx_dt)
    return arr_f32


class _SnapshotSerializer:
    """Zero-pickle binary encoder/decoder for `HybridStateCache` snapshots."""

    @staticmethod
    def encode(bundle: Any, gdn_spill_dtype: str) -> bytes:
        chunks: list[bytes] = [_SNAPSHOT_WIRE_MAGIC]
        _SnapshotSerializer._write_obj(chunks, bundle, gdn_spill_dtype, gdn_context=False)
        return b"".join(chunks)

    @staticmethod
    def decode(payload: bytes, *, target_backend: str | None = None) -> Any:
        mv = memoryview(payload)
        if len(mv) < 8 or bytes(mv[:8]) != _SNAPSHOT_WIRE_MAGIC:
            raise ValueError("Invalid HybridStateCache L2 snapshot wire header")
        val, off = _SnapshotSerializer._read_obj(mv, 8, target_backend)
        if off != len(mv):
            raise ValueError("Trailing bytes in HybridStateCache L2 snapshot payload")
        return val

    @staticmethod
    def _write_str(chunks: list[bytes], s: str) -> None:
        b = s.encode("utf-8")
        chunks.append(struct.pack("<I", len(b)))
        if b:
            chunks.append(b)

    @staticmethod
    def _read_str(mv: memoryview, off: int) -> tuple[str, int]:
        (n,) = struct.unpack_from("<I", mv, off)
        off += 4
        s = bytes(mv[off : off + n]).decode("utf-8")
        return s, off + n

    @staticmethod
    def _write_tensor_header(
        chunks: list[bytes],
        tag: int,
        backend_code: int,
        dtype_code: int,
        shape: tuple[int, ...],
        device_str: str,
    ) -> None:
        chunks.append(struct.pack("<BBBB", tag, backend_code, dtype_code, len(shape)))
        if shape:
            chunks.append(struct.pack(f"<{len(shape)}Q", *shape))
        _SnapshotSerializer._write_str(chunks, device_str)

    @staticmethod
    def _read_tensor_header(mv: memoryview, off: int) -> tuple[int, str, tuple[int, ...], str, int]:
        backend_code, dtype_code, ndim = struct.unpack_from("<BBB", mv, off)
        off += 3
        if ndim > 0:
            shape = struct.unpack_from(f"<{ndim}Q", mv, off)
            off += 8 * ndim
        else:
            shape = ()
        dev_str, off = _SnapshotSerializer._read_str(mv, off)
        return backend_code, _CODE_TO_DTYPE[dtype_code], tuple(int(d) for d in shape), dev_str, off

    @staticmethod
    def _write_tensor(chunks: list[bytes], t: Any, gdn_spill_dtype: str, gdn_context: bool) -> None:
        backend_code, dtype_name, shape, dev_str = _inspect_tensor_meta(t)
        dtype_code = _DTYPE_TO_CODE[dtype_name]
        num_elems = 1
        for d in shape:
            num_elems *= d

        if gdn_context and num_elems > 0 and dtype_name in _FLOATING_DTYPE_NAMES and gdn_spill_dtype != "fp32":
            f32_bytes = _tensor_to_f32_bytes(t, backend_code, num_elems)
            if gdn_spill_dtype == "int8_rowwise":
                row_dim = shape[-1] if len(shape) >= 1 and shape[-1] > 0 else 1
                num_rows = num_elems // row_dim
                q_b, sc_b = py_quantize_int8_rowwise_f32(f32_bytes, num_rows, row_dim)
                _SnapshotSerializer._write_tensor_header(
                    chunks, _TAG_TENSOR_GDN_INT8_ROWWISE, backend_code, dtype_code, shape, dev_str
                )
                chunks.append(struct.pack("<QQQQ", num_rows, row_dim, len(q_b), len(sc_b)))
                chunks.append(q_b)
                chunks.append(sc_b)
                return
            if gdn_spill_dtype == "bf16":
                bf16_b = py_compress_f32_to_bf16(f32_bytes)
                _SnapshotSerializer._write_tensor_header(
                    chunks, _TAG_TENSOR_GDN_BF16, backend_code, dtype_code, shape, dev_str
                )
                chunks.append(struct.pack("<Q", len(bf16_b)))
                chunks.append(bf16_b)
                return

        raw = _tensor_to_raw_bytes(t, backend_code, dtype_name, num_elems)
        _SnapshotSerializer._write_tensor_header(chunks, _TAG_TENSOR_RAW, backend_code, dtype_code, shape, dev_str)
        chunks.append(struct.pack("<Q", len(raw)))
        if raw:
            chunks.append(raw)

    @staticmethod
    def _write_obj(chunks: list[bytes], obj: Any, gdn_spill_dtype: str, *, gdn_context: bool) -> None:
        if obj is None:
            chunks.append(struct.pack("<B", _TAG_NONE))
            return
        if obj is True or obj is False:
            chunks.append(struct.pack("<BB", _TAG_BOOL, 1 if obj else 0))
            return
        if type(obj) is int or isinstance(obj, np.integer):
            ival = int(obj)
            if -(1 << 63) <= ival < (1 << 63):
                chunks.append(struct.pack("<Bq", _TAG_INT64, ival))
            else:
                chunks.append(struct.pack("<B", _TAG_BIGINT))
                _SnapshotSerializer._write_str(chunks, str(ival))
            return
        if type(obj) is float or isinstance(obj, np.floating):
            chunks.append(struct.pack("<Bd", _TAG_FLOAT64, float(obj)))
            return
        if isinstance(obj, str):
            chunks.append(struct.pack("<B", _TAG_STR))
            _SnapshotSerializer._write_str(chunks, obj)
            return
        if isinstance(obj, bytes | bytearray):
            b = bytes(obj)
            chunks.append(struct.pack("<BQ", _TAG_BYTES, len(b)))
            if b:
                chunks.append(b)
            return
        if _is_tensor(obj):
            _SnapshotSerializer._write_tensor(chunks, obj, gdn_spill_dtype, gdn_context)
            return
        if isinstance(obj, list):
            chunks.append(struct.pack("<BI", _TAG_LIST, len(obj)))
            for item in obj:
                _SnapshotSerializer._write_obj(chunks, item, gdn_spill_dtype, gdn_context=gdn_context)
            return
        if type(obj) is tuple:
            chunks.append(struct.pack("<BI", _TAG_TUPLE, len(obj)))
            is_gdn_tuple = (not gdn_context) and _is_gdn_mixer_layer_tuple(obj)
            for idx, item in enumerate(obj):
                child_gdn = gdn_context or (is_gdn_tuple and idx == 0)
                _SnapshotSerializer._write_obj(chunks, item, gdn_spill_dtype, gdn_context=child_gdn)
            return
        if type(obj) is dict:
            chunks.append(struct.pack("<BI", _TAG_DICT, len(obj)))
            for k, v in obj.items():
                _SnapshotSerializer._write_obj(chunks, k, gdn_spill_dtype, gdn_context=False)
                child_gdn = gdn_context or (isinstance(k, str) and k in _GDN_FIELD_NAMES)
                _SnapshotSerializer._write_obj(chunks, v, gdn_spill_dtype, gdn_context=child_gdn)
            return
        if isinstance(obj, HybridPrefixSnapshot):
            chunks.append(struct.pack("<B", _TAG_HYBRID_SNAPSHOT))
            _SnapshotSerializer._write_obj(chunks, obj.kv_caches, gdn_spill_dtype, gdn_context=False)
            _SnapshotSerializer._write_obj(chunks, obj.gdn_states, gdn_spill_dtype, gdn_context=True)
            _SnapshotSerializer._write_obj(chunks, obj.gdn_conv_bufs, gdn_spill_dtype, gdn_context=False)
            _SnapshotSerializer._write_obj(chunks, obj.qsa_index_caches, gdn_spill_dtype, gdn_context=False)
            _SnapshotSerializer._write_obj(chunks, obj.ple_state, gdn_spill_dtype, gdn_context=False)
            _SnapshotSerializer._write_obj(chunks, obj.mtp_state, gdn_spill_dtype, gdn_context=False)
            _SnapshotSerializer._write_obj(chunks, obj.dflash_state, gdn_spill_dtype, gdn_context=False)
            _SnapshotSerializer._write_obj(chunks, obj.token_history, gdn_spill_dtype, gdn_context=False)
            _SnapshotSerializer._write_obj(chunks, obj.extra, gdn_spill_dtype, gdn_context=False)
            return
        if type(obj) is types.SimpleNamespace:
            chunks.append(struct.pack("<B", _TAG_SIMPLE_NAMESPACE))
            _SnapshotSerializer._write_obj(chunks, dict(vars(obj)), gdn_spill_dtype, gdn_context=gdn_context)
            return
        if hasattr(obj, "__dict__"):
            tid = _register_custom_type(type(obj))
            chunks.append(struct.pack("<BI", _TAG_CUSTOM_OBJ, tid))
            _SnapshotSerializer._write_obj(chunks, dict(vars(obj)), gdn_spill_dtype, gdn_context=gdn_context)
            return
        raise TypeError(f"Unsupported object type in HybridStateCache snapshot: {type(obj)!r}")

    @staticmethod
    def _read_obj(mv: memoryview, off: int, target_backend: str | None) -> tuple[Any, int]:
        (tag,) = struct.unpack_from("<B", mv, off)
        off += 1
        if tag == _TAG_NONE:
            return None, off
        if tag == _TAG_BOOL:
            (b,) = struct.unpack_from("<B", mv, off)
            return bool(b), off + 1
        if tag == _TAG_INT64:
            (v,) = struct.unpack_from("<q", mv, off)
            return int(v), off + 8
        if tag == _TAG_BIGINT:
            s, off = _SnapshotSerializer._read_str(mv, off)
            return int(s), off
        if tag == _TAG_FLOAT64:
            (v,) = struct.unpack_from("<d", mv, off)
            return float(v), off + 8
        if tag == _TAG_STR:
            return _SnapshotSerializer._read_str(mv, off)
        if tag == _TAG_BYTES:
            (n,) = struct.unpack_from("<Q", mv, off)
            off += 8
            return bytes(mv[off : off + n]), off + n
        if tag == _TAG_LIST:
            (cnt,) = struct.unpack_from("<I", mv, off)
            off += 4
            out_l: list[Any] = []
            for _ in range(cnt):
                item, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
                out_l.append(item)
            return out_l, off
        if tag == _TAG_TUPLE:
            (cnt,) = struct.unpack_from("<I", mv, off)
            off += 4
            out_t: list[Any] = []
            for _ in range(cnt):
                item, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
                out_t.append(item)
            return tuple(out_t), off
        if tag == _TAG_DICT:
            (cnt,) = struct.unpack_from("<I", mv, off)
            off += 4
            out_d: dict[Any, Any] = {}
            for _ in range(cnt):
                k, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
                v, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
                out_d[k] = v
            return out_d, off
        if tag == _TAG_HYBRID_SNAPSHOT:
            kv, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            gdn_s, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            gdn_c, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            qsa, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            ple, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            mtp, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            df, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            hist, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            extra, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            return (
                HybridPrefixSnapshot(
                    kv_caches=kv,
                    gdn_states=gdn_s,
                    gdn_conv_bufs=gdn_c,
                    qsa_index_caches=qsa,
                    ple_state=ple,
                    mtp_state=mtp,
                    dflash_state=df,
                    token_history=hist,
                    extra=extra,
                ),
                off,
            )
        if tag == _TAG_SIMPLE_NAMESPACE:
            attrs, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            return types.SimpleNamespace(**attrs), off
        if tag == _TAG_CUSTOM_OBJ:
            (tid,) = struct.unpack_from("<I", mv, off)
            off += 4
            attrs, off = _SnapshotSerializer._read_obj(mv, off, target_backend)
            cls = _CUSTOM_ID_TO_TYPE.get(tid)
            if cls is None:
                return types.SimpleNamespace(**attrs), off
            try:
                return cls(**attrs), off
            except Exception:
                inst = cls.__new__(cls)
                inst.__dict__.update(attrs)
                return inst, off
        if tag == _TAG_TENSOR_RAW:
            b_code, dt_name, shape, dev_str, off = _SnapshotSerializer._read_tensor_header(mv, off)
            (blen,) = struct.unpack_from("<Q", mv, off)
            off += 8
            raw = bytes(mv[off : off + blen])
            off += blen
            eff_b = _BACKEND_CODE_TO_NAME[b_code] if target_backend is None else target_backend
            return _reconstruct_from_raw_bytes(raw, dt_name, shape, eff_b, dev_str), off
        if tag == _TAG_TENSOR_GDN_INT8_ROWWISE:
            b_code, dt_name, shape, dev_str, off = _SnapshotSerializer._read_tensor_header(mv, off)
            num_rows, row_dim, q_len, sc_len = struct.unpack_from("<QQQQ", mv, off)
            off += 32
            q_b = bytes(mv[off : off + q_len])
            off += q_len
            sc_b = bytes(mv[off : off + sc_len])
            off += sc_len
            f32_raw = py_dequantize_int8_rowwise_f32(q_b, sc_b, int(num_rows), int(row_dim))
            eff_b = _BACKEND_CODE_TO_NAME[b_code] if target_backend is None else target_backend
            return _reconstruct_from_f32_bytes(f32_raw, dt_name, shape, eff_b, dev_str), off
        if tag == _TAG_TENSOR_GDN_BF16:
            b_code, dt_name, shape, dev_str, off = _SnapshotSerializer._read_tensor_header(mv, off)
            (bf_len,) = struct.unpack_from("<Q", mv, off)
            off += 8
            bf_b = bytes(mv[off : off + bf_len])
            off += bf_len
            f32_raw = py_decompress_bf16_to_f32(bf_b)
            eff_b = _BACKEND_CODE_TO_NAME[b_code] if target_backend is None else target_backend
            return _reconstruct_from_f32_bytes(f32_raw, dt_name, shape, eff_b, dev_str), off
        raise ValueError(f"Unknown HybridStateCache snapshot tag: {tag}")


class HybridStateCache:
    def __init__(
        self,
        *,
        block_size: int = 64,
        max_slots: int = 16384,
        prefill_chunk: int = 2048,
        snapshot_every: int = 8192,
        max_snapshots: int = 12,
        max_ram_entries: int | None = None,
        cursor_kv: bool = True,
        ssd_spill_dir: str | Path | None = None,
        max_ssd_bytes: int = DEFAULT_MAX_SSD_BYTES,
        gdn_spill_dtype: str = "int8_rowwise",
        nocache_ssd: bool = True,
        backend: str | None = None,
    ) -> None:
        if gdn_spill_dtype not in VALID_GDN_SPILL_DTYPES:
            raise ValueError(
                f"Unsupported gdn_spill_dtype={gdn_spill_dtype!r}; expected one of {VALID_GDN_SPILL_DTYPES}"
            )
        self.block_size = int(block_size)
        self.max_slots = int(max_slots)
        self.prefill_chunk = max(self.block_size, (int(prefill_chunk) // self.block_size) * self.block_size)
        self.snapshot_every = max(self.block_size, (int(snapshot_every) // self.block_size) * self.block_size)
        if max_ram_entries is not None:
            ram_cap = int(max_ram_entries)
            self.max_snapshots = max(0, ram_cap) if ssd_spill_dir is not None else max(1, ram_cap)
        else:
            self.max_snapshots = max(1, int(max_snapshots))
        self.gdn_spill_dtype = str(gdn_spill_dtype)
        self.max_ssd_bytes = int(max_ssd_bytes)
        self.nocache_ssd = bool(nocache_ssd)
        self.backend = backend

        if ssd_spill_dir is not None:
            self.ssd_spill_dir: Path | None = Path(ssd_spill_dir)
            self.spill_store: PagedStateSpillStore | None = PagedStateSpillStore(
                str(self.ssd_spill_dir),
                self.max_ssd_bytes,
                self.nocache_ssd,
            )
            # Materialize independent KV tensors so L1->L2 SSD spills survive branch switches & buffer resets.
            self.cursor_kv = False
        else:
            self.ssd_spill_dir = None
            self.spill_store = None
            self.cursor_kv = bool(cursor_kv)

        self.radix = PyHybridRadixIndex(block_size=self.block_size, max_slots=self.max_slots)
        # prefix_hash_u64 -> _CacheEntry; insertion order == L1 RAM LRU order
        self._snapshots: OrderedDict[int, _CacheEntry] = OrderedDict()
        self.telemetry = RadixTelemetry()

    @property
    def max_ram_entries(self) -> int:
        return self.max_snapshots

    def clear(self) -> None:
        self.radix = PyHybridRadixIndex(block_size=self.block_size, max_slots=self.max_slots)
        self._snapshots.clear()
        if self.spill_store is not None:
            self.spill_store.clear()

    def _invalidate_deeper_than(self, length: int) -> None:
        """Drop snapshots whose cursor-KV tail is about to be overwritten (abandoned branch in RAM-cursor mode)."""
        if not self.cursor_kv:
            return
        dead = [key for key, entry in self._snapshots.items() if entry.length > length]
        for key in dead:
            del self._snapshots[key]
        self.telemetry.invalidated_snapshots += len(dead)

    def _spill_entry_to_l2(self, entry: _CacheEntry) -> None:
        if self.spill_store is None:
            return
        if entry.synced_to_l2 and self.spill_store.touch(entry.prefix_hash):
            return
        payload = _SnapshotSerializer.encode(
            (entry.state, entry.logits, entry.hidden),
            self.gdn_spill_dtype,
        )
        prev_written = int(self.spill_store.total_bytes_written())
        ok, _ = self.spill_store.put_prefix(list(entry.tokens), payload)
        if ok:
            entry.synced_to_l2 = True
            self.telemetry.ssd_spills += 1
            self.telemetry.ssd_bytes_written += int(self.spill_store.total_bytes_written()) - prev_written

    def _evict_l1_overflow(self) -> None:
        while len(self._snapshots) > self.max_snapshots:
            _, victim = self._snapshots.popitem(last=False)
            self._spill_entry_to_l2(victim)

    def put(
        self,
        tokens: list[int],
        state: Any,
        *,
        logits: Any = None,
        hidden: Any = None,
    ) -> int:
        """Insert a prefix snapshot at `tokens` into L1 RAM, spilling evicted L1 LRU entries to L2 SSD."""
        toks = [int(t) for t in tokens]
        if not toks:
            raise ValueError("tokens must be non-empty")
        length = len(toks)
        aligned_len = (length // self.block_size) * self.block_size
        if aligned_len > 0:
            self.radix.insert_prefix(toks[:aligned_len], pin=False)

        p_hash = int(py_hash_token_prefix(toks))
        if self.spill_store is not None:
            self.spill_store.remove(p_hash)
        self._snapshots.pop(p_hash, None)
        entry = _CacheEntry(
            length=length,
            tokens=tuple(toks),
            prefix_hash=p_hash,
            state=state,
            logits=logits,
            hidden=hidden,
            synced_to_l2=False,
        )
        self._snapshots[p_hash] = entry
        self.telemetry.saved_snapshots += 1
        self._evict_l1_overflow()
        return p_hash

    def _match_longest_entry(
        self,
        toks: list[int],
        *,
        target_backend: str | None = None,
        require_outputs_at_exact_end: bool = False,
    ) -> tuple[int, _CacheEntry | None]:
        total = len(toks)
        eff_backend = self.backend if target_backend is None else target_backend

        # 1. Best L1 RAM prefix match
        best_l1_key: int | None = None
        best_l1_entry: _CacheEntry | None = None
        best_l1_len = 0
        for key, entry in self._snapshots.items():
            if best_l1_len < entry.length <= total:
                if require_outputs_at_exact_end and entry.length == total and (
                    entry.logits is None or entry.hidden is None
                ):
                    continue
                if tuple(toks[: entry.length]) == entry.tokens:
                    best_l1_len = entry.length
                    best_l1_key = key
                    best_l1_entry = entry

        # 2. Best L2 SSD prefix match (only supersedes L1 when strictly deeper!)
        l2_match: tuple[int, int] | None = None
        if self.spill_store is not None:
            query_for_l2 = toks
            l2_cand = self.spill_store.match_longest_prefix(query_for_l2)
            if l2_cand is not None and int(l2_cand[0]) > best_l1_len:
                l2_match = (int(l2_cand[0]), int(l2_cand[1]))

        if l2_match is not None and self.spill_store is not None:
            l2_len, l2_hash = l2_match
            prev_read = int(self.spill_store.total_bytes_read())
            raw = self.spill_store.get(l2_hash)
            if raw is not None:
                restored_state, restored_logits, restored_hidden = _SnapshotSerializer.decode(
                    raw, target_backend=eff_backend
                )
                if not (
                    require_outputs_at_exact_end
                    and l2_len == total
                    and (restored_logits is None or restored_hidden is None)
                ):
                    self.telemetry.ssd_hits += 1
                    self.telemetry.ssd_bytes_read += int(self.spill_store.total_bytes_read()) - prev_read
                    promoted = _CacheEntry(
                        length=l2_len,
                        tokens=tuple(toks[:l2_len]),
                        prefix_hash=l2_hash,
                        state=restored_state,
                        logits=restored_logits,
                        hidden=restored_hidden,
                        synced_to_l2=True,
                    )
                    if self.max_snapshots > 0:
                        self._snapshots.pop(l2_hash, None)
                        self._snapshots[l2_hash] = promoted
                        self._evict_l1_overflow()
                    return l2_len, promoted

        if best_l1_entry is not None and best_l1_key is not None:
            self._snapshots.move_to_end(best_l1_key)
            return best_l1_len, best_l1_entry

        return 0, None

    def match_longest_prefix(
        self,
        tokens: list[int],
        *,
        backend: str | None = None,
    ) -> tuple[int, Any]:
        """Find longest cached prefix across L1 RAM + L2 SSD, transparently promoting L2 hits to L1 RAM."""
        if not tokens:
            return 0, None
        toks = [int(t) for t in tokens]
        hit_len, entry = self._match_longest_entry(toks, target_backend=backend)
        if entry is None:
            return 0, None
        return hit_len, entry.state

    def lookup(
        self,
        tokens: list[int],
        *,
        backend: str | None = None,
    ) -> tuple[int, Any]:
        """Lookup best prefix snapshot across L1 RAM + L2 SSD, promoting L2 hits back into L1 RAM."""
        return self.match_longest_prefix(tokens, backend=backend)

    def _save(self, model: HybridMoEModel, tokens: list[int], length: int, logits: Any, hidden: Any) -> None:
        if length < self.block_size:
            return
        self.put(
            tokens[:length],
            model.export_prefix_state(cursor_kv=self.cursor_kv),
            logits=logits,
            hidden=hidden,
        )

    def prefill(self, model: HybridMoEModel, prompt_tokens: list[int]) -> tuple[Any, Any, int]:
        """Bring `model` to the end of `prompt_tokens`, reusing the deepest valid L1 RAM or L2 SSD snapshot.

        Returns `(last_token_logits [1, V], last_token_hidden [1, H], matched_prefix_tokens)`.
        """
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        self.telemetry.queries += 1
        toks = [int(t) for t in prompt_tokens]
        total = len(toks)

        matched_len, restored = self._match_longest_entry(
            toks,
            target_backend=model.backend,
            require_outputs_at_exact_end=True,
        )

        if restored is not None:
            try:
                model.import_prefix_state(restored.state)
                self.telemetry.matched_tokens += matched_len
                self._invalidate_deeper_than(matched_len)
                if matched_len == total:
                    return restored.logits, restored.hidden, matched_len
            except RuntimeError:
                matched_len = 0
                model.reset_cache()
                self._invalidate_deeper_than(0)
        else:
            model.reset_cache()
            self._invalidate_deeper_than(0)

        # Snapshot targets: periodic checkpoints and the last block boundary of this prompt (turn boundary).
        targets = set(
            range(((matched_len // self.snapshot_every) + 1) * self.snapshot_every, total + 1, self.snapshot_every)
        )
        last_boundary = (total // self.block_size) * self.block_size
        if last_boundary > matched_len:
            targets.add(last_boundary)

        cur = matched_len
        last_logits: Any = None
        last_hidden: Any = None
        while cur < total:
            end = min(total, cur + self.prefill_chunk)
            nxt = [t for t in targets if cur < t <= end]
            if nxt:
                end = min(nxt)
            logits_chunk, hidden_chunk = model.forward_with_hidden(toks[cur:end], last_logits_only=True)
            if getattr(model, "_dflash_observer", None) is not None:
                model._dflash_observer.ingest_target_features(model._dflash_captured_layers)
            self.telemetry.computed_tokens += end - cur
            last_logits = logits_chunk[-1:]
            last_hidden = hidden_chunk[-1:]
            cur = end
            if cur in targets:
                self._save(model, toks, cur, last_logits, last_hidden)

        assert last_logits is not None and last_hidden is not None
        return last_logits, last_hidden, matched_len
