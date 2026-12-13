"""CUDA Zero-Copy UVA Views, Double-Buffered `ColdBankStager`, `Cuda2Plus2LayerBank`, and PyTorch Reference."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Any

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

_CUDART_LIB: ctypes.CDLL | None = None
_CAI_TYPESTR = {
    "uint8": "|u1",
    "int32": "<i4",
    "uint32": "<u4",
    "float16": "<f2",
    "float32": "<f4",
}


def _get_cudart() -> ctypes.CDLL:
    global _CUDART_LIB
    if _CUDART_LIB is not None:
        return _CUDART_LIB
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            lib = ctypes.CDLL(name)
            lib.cudaHostGetDevicePointer.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_uint,
            ]
            lib.cudaHostGetDevicePointer.restype = ctypes.c_int
            _CUDART_LIB = lib
            return lib
        except OSError:
            continue
    raise RuntimeError("libcudart.so not found for zero-copy UVA view")


class _UVAArrayView:
    def __init__(self, cpu_pinned: Any, dev_ptr: int, typestr: str) -> None:
        self._cpu_pinned = cpu_pinned
        es = cpu_pinned.element_size()
        self.__cuda_array_interface__ = {
            "shape": tuple(cpu_pinned.shape),
            "strides": tuple(s * es for s in cpu_pinned.stride()),
            "typestr": typestr,
            "data": (int(dev_ptr), False),
            "version": 3,
        }


def get_uva_tensor_view(cpu_tensor: Any, device: Any = "cuda") -> Any:
    """Create a zero-copy CUDA UVA device view backed by page-locked host RAM."""
    if cpu_tensor.is_cuda:
        return cpu_tensor
    if not cpu_tensor.is_pinned():
        cpu_tensor = cpu_tensor.pin_memory()
    lib = _get_cudart()
    dev_ptr = ctypes.c_void_p()
    rc = lib.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), ctypes.c_void_p(cpu_tensor.data_ptr()), ctypes.c_uint(0))
    if rc != 0 or not dev_ptr.value:
        raise RuntimeError(f"cudaHostGetDevicePointer failed: {rc}")
    dt_name = str(cpu_tensor.dtype).replace("torch.", "")
    view = _UVAArrayView(cpu_tensor, int(dev_ptr.value), _CAI_TYPESTR[dt_name])
    t = torch.as_tensor(view, device=torch.device(device))
    t._zmoe_host = cpu_tensor
    return t


class ColdBankStager:
    """Double-buffered bulk DMA of a layer's cold (pinned-host) expert bank into device memory during prefill."""

    _FIELDS = ("cold_w13", "cold_s13", "cold_z13", "cold_w2", "cold_s2", "cold_z2")
    _LO_FIELDS = ("cold_lo_w13", "cold_lo_w2")

    def __init__(self, device: Any) -> None:
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.bufs: list[dict[str, Any] | None] = [None, None]
        self.owner: list[int] = [-1, -1]
        self.events = [torch.cuda.Event(), torch.cuda.Event()]
        self._next = 0

    @classmethod
    def _active_fields(cls, bank: Any) -> tuple[str, ...]:
        if (
            bool(getattr(bank, "has_nested_lo", False))
            and not bool(getattr(bank, "skip_lo_plane", False))
            and getattr(bank, "cold_lo_w13", None) is not None
            and hasattr(bank.cold_lo_w13, "_zmoe_host")
        ):
            return cls._LO_FIELDS
        if bool(getattr(bank, "has_cold", False)) and hasattr(bank.cold_w13, "_zmoe_host"):
            return cls._FIELDS
        return ()

    @classmethod
    def is_host_backed(cls, bank: Any) -> bool:
        return bool(cls._active_fields(bank))

    def reset(self) -> None:
        self.owner = [-1, -1]

    def prefetch(self, bank: Any) -> None:
        fields = self._active_fields(bank)
        if not fields or id(bank) in self.owner:
            return
        i = self._next
        self._next ^= 1
        buf = self.bufs[i]
        first_f = fields[0]
        if buf is None or first_f not in buf or buf[first_f].shape != getattr(bank, first_f).shape:
            buf = {
                f: torch.empty(getattr(bank, f).shape, device=self.device, dtype=getattr(bank, f).dtype)
                for f in fields
            }
            self.bufs[i] = buf
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for f in fields:
                buf[f].copy_(getattr(bank, f)._zmoe_host, non_blocking=True)
            self.events[i].record(self.stream)
        self.owner[i] = id(bank)

    def get(self, bank: Any) -> dict[str, Any] | None:
        if not self.is_host_backed(bank):
            return None
        if id(bank) not in self.owner:
            self.prefetch(bank)
        i = self.owner.index(id(bank))
        torch.cuda.current_stream(self.device).wait_event(self.events[i])
        return self.bufs[i]


@dataclass
class Cuda2Plus2LayerBank:
    """Dual-tier CUDA bank: `Hot 4-bit` in HBM + `Cold Hi-2bit` in HBM or Zero-Copy Pinned UVA."""

    tier_map: Any
    hot_w13: Any
    hot_s13: Any
    hot_z13: Any
    hot_w2: Any
    hot_s2: Any
    hot_z2: Any
    cold_w13: Any
    cold_s13: Any
    cold_z13: Any
    cold_w2: Any
    cold_s2: Any
    cold_z2: Any
    hidden_dim: int
    inter_dim: int
    has_hot: bool = True
    has_cold: bool = True
    has_nested_lo: bool = False
    skip_lo_plane: bool = False
    top_lo_k: int | None = None
    cold_lo_w13: Any = None
    cold_lo_w2: Any = None
    _pinned_refs: tuple[Any, ...] = field(default=(), repr=False)
    cache_map: Any = None
    cache_w13: Any = None
    cache_s13: Any = None
    cache_z13: Any = None
    cache_w2: Any = None
    cache_s2: Any = None
    cache_z2: Any = None
    cache_lo_w13: Any = None
    cache_lo_w2: Any = None
    # `.zmoe v2` progressive `2+1+1` (`M3` `Mid`-plane + `Gaussian LUT` + `FP16` outlier columns)
    is_v2: bool = False
    v2_profile: str = "M"
    cold_mid_w13: Any = None
    cold_mid_w2: Any = None
    out13_idx: Any = None
    out13_w: Any = None
    out13_cnt: Any = None
    out2_idx: Any = None
    out2_w: Any = None
    out2_cnt: Any = None

    def enable_cold_cache(self, cache_cap: int = 24) -> bool:
        """Allocate a static HBM cold-expert cache (`cache_cap` slots) for draft-overlapped PCIe bulk DMA."""
        if not HAS_TORCH or not self.has_cold:
            return False
        if self.has_nested_lo and self.cold_lo_w13 is not None and hasattr(self.cold_lo_w13, "_zmoe_host"):
            n_cold = int(self.cold_lo_w13.shape[0])
            cap = min(max(1, int(cache_cap)), n_cold)
            dev = self.tier_map.device
            self.cache_map = torch.full((n_cold,), -1, device=dev, dtype=torch.int32)
            self.cache_lo_w13 = torch.empty(
                (cap, *self.cold_lo_w13.shape[1:]), device=dev, dtype=self.cold_lo_w13.dtype
            )
            self.cache_lo_w2 = torch.empty((cap, *self.cold_lo_w2.shape[1:]), device=dev, dtype=self.cold_lo_w2.dtype)
            return True
        if not hasattr(self.cold_w13, "_zmoe_host"):
            return False
        n_cold = int(self.cold_w13.shape[0])
        cap = min(max(1, int(cache_cap)), n_cold)
        dev = self.tier_map.device
        self.cache_map = torch.full((n_cold,), -1, device=dev, dtype=torch.int32)
        self.cache_w13 = torch.empty((cap, *self.cold_w13.shape[1:]), device=dev, dtype=self.cold_w13.dtype)
        self.cache_s13 = torch.empty((cap, *self.cold_s13.shape[1:]), device=dev, dtype=self.cold_s13.dtype)
        self.cache_z13 = torch.empty((cap, *self.cold_z13.shape[1:]), device=dev, dtype=self.cold_z13.dtype)
        self.cache_w2 = torch.empty((cap, *self.cold_w2.shape[1:]), device=dev, dtype=self.cold_w2.dtype)
        self.cache_s2 = torch.empty((cap, *self.cold_s2.shape[1:]), device=dev, dtype=self.cold_s2.dtype)
        self.cache_z2 = torch.empty((cap, *self.cold_z2.shape[1:]), device=dev, dtype=self.cold_z2.dtype)
        return True


def reference_2plus2_moe_pytorch(
    x: Any,
    expert_ids: Any,
    scores: Any,
    bank: Cuda2Plus2LayerBank,
    *,
    return_slots: bool = False,
) -> Any:
    """Exact FP32 PyTorch reference for `2+2` Bit-Plane MoE (`Hot 4-bit` + `Cold Hi-2bit` unbiased midpoint)."""
    dev = x.device
    m_tok, k_dim = x.shape
    inter = bank.inter_dim
    top_k = expert_ids.shape[1]
    slot_out = torch.zeros((m_tok * top_k, k_dim), device=dev, dtype=torch.float32)

    shifts4 = (torch.arange(8, device=dev, dtype=torch.int32) * 4).view(1, 1, 8)
    shifts2 = (torch.arange(16, device=dev, dtype=torch.int32) * 2).view(1, 1, 16)
    shifts1 = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32)
    gauss_lut = torch.tensor([2.45, 5.85, 9.15, 12.55], device=dev, dtype=torch.float32)

    def _deq_hot(qw: Any, sc: Any, zr: Any, out_r: int, in_c: int) -> Any:
        q = ((qw.to(dev).unsqueeze(-1) >> shifts4) & 0xF).reshape(out_r, in_c // 64, 64).to(torch.float32)
        w = zr.to(dev, torch.float32).unsqueeze(-1) + sc.to(dev, torch.float32).unsqueeze(-1) * q
        return w.reshape(out_r, in_c)

    def _deq_cold(qw: Any, sc: Any, zr: Any, out_r: int, in_c: int) -> Any:
        q = ((qw.to(dev).unsqueeze(-1) >> shifts2) & 0x3).reshape(out_r, in_c // 64, 64)
        s4 = sc.to(dev, torch.float32).unsqueeze(-1)
        z4 = zr.to(dev, torch.float32).unsqueeze(-1)
        if bank.is_v2:
            w = z4 + s4 * gauss_lut[q.to(torch.int64)]
        else:
            w = (z4 + 1.5 * s4) + (4.0 * s4) * q.to(torch.float32)
        return w.reshape(out_r, in_c)

    def _deq_cold_m3(q_hi: Any, q_mid: Any, sc: Any, zr: Any, out_r: int, in_c: int) -> Any:
        qh = ((q_hi.to(dev).unsqueeze(-1) >> shifts2) & 0x3).reshape(out_r, in_c // 64, 64)
        qm = ((q_mid.to(dev).unsqueeze(-1) >> shifts1) & 0x1).reshape(out_r, in_c // 64, 64)
        code3 = (2.0 * (2 * qh + qm).to(torch.float32)) + 0.5
        s4 = sc.to(dev, torch.float32).unsqueeze(-1)
        z4 = zr.to(dev, torch.float32).unsqueeze(-1)
        return (z4 + s4 * code3).reshape(out_r, in_c)

    def _deq_nested(q_hi: Any, q_lo: Any, sc: Any, zr: Any, out_r: int, in_c: int) -> Any:
        qh = (q_hi.to(dev).unsqueeze(-1) >> shifts2) & 0x3
        ql = (q_lo.to(dev).unsqueeze(-1) >> shifts2) & 0x3
        q4 = ((qh << 2) | ql).reshape(out_r, in_c // 64, 64).to(torch.float32)
        w = zr.to(dev, torch.float32).unsqueeze(-1) + sc.to(dev, torch.float32).unsqueeze(-1) * q4
        return w.reshape(out_r, in_c)

    raw_top_lo = getattr(bank, "top_lo_k", None)
    eff_top_lo = top_k if raw_top_lo is None else max(0, min(top_k, int(raw_top_lo)))
    use_nested = bool(
        bank.has_nested_lo and (not bank.skip_lo_plane) and bank.cold_lo_w13 is not None and eff_top_lo > 0
    )
    use_m3 = bool(bank.cold_mid_w13 is not None and bank.cold_mid_w2 is not None)
    has_out13 = bank.out13_cnt is not None and bank.out13_idx is not None and bank.out13_w is not None
    has_out2 = bank.out2_cnt is not None and bank.out2_idx is not None and bank.out2_w is not None

    for m in range(m_tok):
        xm = x[m].to(torch.float32)
        if use_nested and eff_top_lo < top_k:
            ord_m = torch.argsort(scores[m].to(torch.float32), descending=True, stable=True)
            top_j_slots: set[int] | None = {int(v) for v in ord_m[:eff_top_lo].tolist()}
        else:
            top_j_slots = None
        for s in range(top_k):
            eid = int(expert_ids[m, s].item())
            sc_v = float(scores[m, s].item())
            if eid < 0 or eid >= bank.tier_map.shape[0] or sc_v == 0.0:
                continue
            code = int(bank.tier_map[eid].item())
            if code >= 0:
                w13 = _deq_hot(bank.hot_w13[code], bank.hot_s13[code], bank.hot_z13[code], 2 * inter, k_dim)
                w2 = _deq_hot(bank.hot_w2[code], bank.hot_s2[code], bank.hot_z2[code], k_dim, inter)
            elif code <= -2:
                c_slot = -(code + 2)
                if use_nested and (top_j_slots is None or s in top_j_slots):
                    w13 = _deq_nested(
                        bank.cold_w13[c_slot],
                        bank.cold_lo_w13[c_slot],
                        bank.cold_s13[c_slot],
                        bank.cold_z13[c_slot],
                        2 * inter,
                        k_dim,
                    )
                    w2 = _deq_nested(
                        bank.cold_w2[c_slot],
                        bank.cold_lo_w2[c_slot],
                        bank.cold_s2[c_slot],
                        bank.cold_z2[c_slot],
                        k_dim,
                        inter,
                    )
                elif use_m3:
                    w13 = _deq_cold_m3(
                        bank.cold_w13[c_slot],
                        bank.cold_mid_w13[c_slot],
                        bank.cold_s13[c_slot],
                        bank.cold_z13[c_slot],
                        2 * inter,
                        k_dim,
                    )
                    w2 = _deq_cold_m3(
                        bank.cold_w2[c_slot],
                        bank.cold_mid_w2[c_slot],
                        bank.cold_s2[c_slot],
                        bank.cold_z2[c_slot],
                        k_dim,
                        inter,
                    )
                else:
                    w13 = _deq_cold(
                        bank.cold_w13[c_slot], bank.cold_s13[c_slot], bank.cold_z13[c_slot], 2 * inter, k_dim
                    )
                    w2 = _deq_cold(bank.cold_w2[c_slot], bank.cold_s2[c_slot], bank.cold_z2[c_slot], k_dim, inter)
            else:
                continue
            gu = torch.matmul(w13, xm)
            if has_out13:
                c13 = int(bank.out13_cnt[eid].item())
                if c13 > 0:
                    idx13 = bank.out13_idx[eid, :c13].to(torch.int64)
                    ow13 = bank.out13_w[eid, :, :c13].to(torch.float32)
                    gu = gu + torch.matmul(ow13, xm.index_select(0, idx13))
            act = torch.nn.functional.silu(gu[:inter]) * gu[inter:]
            y = torch.matmul(w2, act)
            if has_out2:
                c2 = int(bank.out2_cnt[eid].item())
                if c2 > 0:
                    idx2 = bank.out2_idx[eid, :c2].to(torch.int64)
                    ow2 = bank.out2_w[eid, :, :c2].to(torch.float32)
                    y = y + torch.matmul(ow2, act.index_select(0, idx2))
            slot_out[m * top_k + s] = y * sc_v

    if return_slots:
        return slot_out
    return slot_out.view(m_tok, top_k, k_dim).sum(dim=1).to(x.dtype)


def select_cold_gstep(num_groups: int) -> int:
    """Choose groups/step for Cold Hi-2bit (`16 B/group` at `G=64`) so each row load spans 128 B (`8` groups)."""
    for cand in (8, 4, 2):
        if num_groups % cand == 0:
            return cand
    return 1
