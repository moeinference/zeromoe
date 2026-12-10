"""CUDA Triton Zero-Permutation Bitmask-Coalesced `2+2` Bit-Plane MoE Kernels (`G=64`).

Unites all three CUDA breakthroughs into one zero-sync, `FULL CUDA Graph`-safe module:
1. 1-CTA Tier-Aware Bitmask Compaction (`_build_tier_bitmask_kernel` for `B_active * M <= 16`):
   builds separate compact unique-expert queues for `Hot 4-bit HBM` and `Cold 2-bit Pinned UVA / SSD`
   with 16-bit `tok_mask[u]` — `0` token permutation, `0` tile padding waste, `0` host syncs.
2. Stream 0 (`Hot 4-bit HBM`): FP16 Tensor-Core `[16, 64] x [64, BLOCK_N]` `tl.dot` reading each
   unique hot expert strictly ONCE from HBM.
3. Stream 1 (`Cold 2-bit Pinned UVA / SSD Stage`): 128-byte PCIe-TLP-coalesced (`GSTEP`) unique-expert
   reader reconstructing the unbiased `2+2` midpoint `(z + 1.5*s4) + (4*s4)*q_hi` in registers,
   overlapped concurrently with Stream 0 via `cudaEvent` fork/join inside `FULL CUDA Graph`!
4. Optional `deterministic=True` mode replacing `tl.atomic_add` with fixed-order slot reduction.
"""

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

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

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
    return torch.as_tensor(view, device=torch.device(device))


@dataclass
class Cuda2Plus2LayerBank:
    """Dual-tier CUDA bank: `Hot 4-bit` in HBM + `Cold Hi-2bit` in HBM or Zero-Copy Pinned UVA."""

    tier_map: Any  # int32 [E]: >=0 -> hot_slot, <=-2 -> cold_slot = -(val + 2), -1 -> skip/unmapped
    hot_w13: Any  # int32 [N_hot, 2*N, K // 8] (HBM)
    hot_s13: Any  # float16 [N_hot, 2*N, K // 64]
    hot_z13: Any  # float16 [N_hot, 2*N, K // 64]
    hot_w2: Any  # int32 [N_hot, K, N // 8]
    hot_s2: Any  # float16 [N_hot, K, N // 64]
    hot_z2: Any  # float16 [N_hot, K, N // 64]
    cold_w13: Any  # int32 [N_cold, 2*N, K // 16] (Pinned UVA view or HBM)
    cold_s13: Any  # float16 [N_cold, 2*N, K // 64]
    cold_z13: Any  # float16 [N_cold, 2*N, K // 64]
    cold_w2: Any  # int32 [N_cold, K, N // 16]
    cold_s2: Any  # float16 [N_cold, K, N // 64]
    cold_z2: Any  # float16 [N_cold, K, N // 64]
    hidden_dim: int
    inter_dim: int
    has_hot: bool = True
    has_cold: bool = True
    _pinned_refs: tuple[Any, ...] = field(default=(), repr=False)


def reference_2plus2_moe_pytorch(
    x: Any,
    expert_ids: Any,
    scores: Any,
    bank: Cuda2Plus2LayerBank,
) -> Any:
    """Exact FP32 PyTorch reference for `2+2` Bit-Plane MoE (`Hot 4-bit` + `Cold Hi-2bit` unbiased midpoint)."""
    dev = x.device
    m_tok, k_dim = x.shape
    inter = bank.inter_dim
    top_k = expert_ids.shape[1]
    out = torch.zeros((m_tok, k_dim), device=dev, dtype=torch.float32)

    shifts4 = (torch.arange(8, device=dev, dtype=torch.int32) * 4).view(1, 1, 8)
    shifts2 = (torch.arange(16, device=dev, dtype=torch.int32) * 2).view(1, 1, 16)

    def _deq_hot(qw: Any, sc: Any, zr: Any, out_r: int, in_c: int) -> Any:
        q = ((qw.to(dev).unsqueeze(-1) >> shifts4) & 0xF).reshape(out_r, in_c // 64, 64).to(torch.float32)
        w = zr.to(dev, torch.float32).unsqueeze(-1) + sc.to(dev, torch.float32).unsqueeze(-1) * q
        return w.reshape(out_r, in_c)

    def _deq_cold(qw: Any, sc: Any, zr: Any, out_r: int, in_c: int) -> Any:
        q = ((qw.to(dev).unsqueeze(-1) >> shifts2) & 0x3).reshape(out_r, in_c // 64, 64).to(torch.float32)
        s4 = sc.to(dev, torch.float32).unsqueeze(-1)
        z4 = zr.to(dev, torch.float32).unsqueeze(-1)
        w = (z4 + 1.5 * s4) + (4.0 * s4) * q
        return w.reshape(out_r, in_c)

    for m in range(m_tok):
        xm = x[m].to(torch.float32)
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
                w13 = _deq_cold(bank.cold_w13[c_slot], bank.cold_s13[c_slot], bank.cold_z13[c_slot], 2 * inter, k_dim)
                w2 = _deq_cold(bank.cold_w2[c_slot], bank.cold_s2[c_slot], bank.cold_z2[c_slot], k_dim, inter)
            else:
                continue
            gu = torch.matmul(w13, xm)
            act = torch.nn.functional.silu(gu[:inter]) * gu[inter:]
            out[m] += torch.matmul(w2, act) * sc_v

    return out.to(x.dtype)


def _select_cold_gstep(num_groups: int) -> int:
    """Choose groups/step for Cold Hi-2bit (`16 B/group` at `G=64`) so each row load spans 128 B (`8` groups)."""
    for cand in (8, 4, 2):
        if num_groups % cand == 0:
            return cand
    return 1


if HAS_TRITON:

    @triton.jit
    def _build_tier_bitmask_kernel(
        expert_ids_ptr,
        scores_ptr,
        tier_map_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        num_slots,
        M_actual,
        num_e,
        u_max,
        top_k,
        SELECT_HOT: tl.constexpr,
        MAX_SLOTS: tl.constexpr,
    ) -> None:
        """1-CTA zero-sync bitmask compaction for either Hot (`tier >= 0`) or Cold (`tier <= -2`) experts."""
        offs_s = tl.arange(0, MAX_SLOTS)
        valid_s = offs_s < num_slots
        eids = tl.load(expert_ids_ptr + offs_s, mask=valid_s, other=-1).to(tl.int32)
        scs = tl.load(scores_ptr + offs_s, mask=valid_s, other=0.0).to(tl.float32)

        in_range = valid_s & (eids >= 0) & (eids < num_e) & (scs != 0.0)
        safe_eids = tl.where(in_range, eids, 0)
        t_code = tl.where(in_range, tl.load(tier_map_ptr + safe_eids), -1)

        if SELECT_HOT:
            active = in_range & (t_code >= 0)
            local_s = tl.where(active, t_code, -1)
        else:
            active = in_range & (t_code <= -2)
            local_s = tl.where(active, -(t_code + 2), -1)

        eids_clean = tl.where(active, eids, -1)
        same = (eids_clean[:, None] == eids_clean[None, :]) & active[:, None] & active[None, :]
        earlier = offs_s[None, :] < offs_s[:, None]
        has_earlier = tl.max(tl.where(same & earlier, 1, 0), axis=1) != 0
        is_first = active & (~has_earlier)

        u_rank = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
        u_total = tl.sum(is_first.to(tl.int32), axis=0)
        write_u = is_first & (u_rank < u_max)

        tok_j = offs_s // top_k
        mask_acc = tl.zeros((MAX_SLOTS,), dtype=tl.int32)

        for m in range(0, M_actual):
            in_m = same & (tok_j[None, :] == m)
            has_m = tl.max(tl.where(in_m, 1, 0), axis=1) != 0
            sc_m = tl.sum(tl.where(in_m, scs[None, :], 0.0), axis=1)
            raw_slot = tl.min(tl.where(in_m, offs_s[None, :], MAX_SLOTS), axis=1)
            slot_m = tl.where(has_m, raw_slot, 0)
            mask_acc = mask_acc | tl.where(has_m, 1 << m, 0)
            tl.store(u_slots_ptr + u_rank * 16 + m, slot_m, mask=write_u)
            tl.store(u_scores_ptr + u_rank * 16 + m, sc_m, mask=write_u)

        tl.store(unique_slot_ptr + u_rank, local_s, mask=write_u)
        tl.store(tok_mask_ptr + u_rank, mask_acc, mask=write_u)

        tail_mask = (offs_s >= u_total) & (offs_s < u_max)
        tl.store(unique_slot_ptr + offs_s, -1, mask=tail_mask)
        tl.store(tok_mask_ptr + offs_s, 0, mask=tail_mask)

    @triton.jit
    def _hot4_tc_w13_swiglu_kernel(
        x_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_m = tl.arange(0, 16)
        tok_active = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        safe_m = tl.where(tok_active, offs_m, 0)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        offs_k = tl.arange(0, 64)
        offs_w4 = tl.arange(0, 8)
        shifts4 = tl.arange(0, 8) * 4

        w_base = local_slot * (n2 * k_words)
        s_base = local_slot * (n2 * n_groups)

        acc_g = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for g in range(0, n_groups):
            x_tile = tl.load(
                x_ptr + safe_m[:, None] * K + (g * 64 + offs_k)[None, :],
                mask=tok_active[:, None],
                other=0.0,
            ).to(COMPUTE_DT)
            x_sum = tl.sum(x_tile.to(tl.float32), axis=1)

            col_w = (g * 8 + offs_w4)[None, :]
            pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
            pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)

            qg_t = tl.trans(
                tl.reshape(((pg[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
            )
            qu_t = tl.trans(
                tl.reshape(((pu[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
            )

            dg = tl.dot(x_tile, qg_t)
            du = tl.dot(x_tile, qu_t)

            sg = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            zg = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            su = tl.load(hot_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            zu = tl.load(hot_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

            acc_g += dg * sg[None, :] + x_sum[:, None] * zg[None, :]
            acc_u += du * su[None, :] + x_sum[:, None] * zu[None, :]

        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_tile = act_f32.to(tl.bfloat16)
        else:
            act_tile = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        slot_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0)
        tl.store(
            inter_out_ptr + slot_m[:, None] * INTER + offs_n[None, :],
            act_tile,
            mask=tok_active[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _hot4_tc_w2_reduce_kernel(
        act_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_m = tl.arange(0, 16)
        tok_active = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        slot_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0)
        sc_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0.0).to(tl.float32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        offs_k = tl.arange(0, 64)
        offs_w4 = tl.arange(0, 8)
        shifts4 = tl.arange(0, 8) * 4

        w_base = local_slot * (N * k_words)
        s_base = local_slot * (N * n_groups)
        acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for g in range(0, n_groups):
            a_tile = tl.load(
                act_ptr + slot_m[:, None] * K + (g * 64 + offs_k)[None, :],
                mask=tok_active[:, None],
                other=0.0,
            ).to(COMPUTE_DT)
            a_sum = tl.sum(a_tile.to(tl.float32), axis=1)

            packed = tl.load(
                hot_w_ptr + w_base + offs_n[:, None] * k_words + (g * 8 + offs_w4)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            q_t = tl.trans(
                tl.reshape(((packed[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
            )
            dot_q = tl.dot(a_tile, q_t)

            sc = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            zp = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            acc += dot_q * sc[None, :] + a_sum[:, None] * zp[None, :]

        weighted = acc * sc_m[:, None]
        if DETERMINISTIC:
            tl.store(
                out_ptr + slot_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=tok_active[:, None] & mask_n[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=tok_active[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _cold2_128b_uva_w13_swiglu_kernel(
        x_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """128-byte PCIe-TLP-coalesced unique-expert Cold `Hi-2bit` SwiGLU (`w_cold = (z + 1.5*s4) + 4*s4*q_hi`)."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_m = tl.arange(0, 16)
        tok_active = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        safe_m = tl.where(tok_active, offs_m, 0)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        k_words2: tl.constexpr = K // 16
        words_per_step: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        w_base = local_slot * (n2 * k_words2)
        s_base = local_slot * (n2 * n_groups)
        offs_w = tl.arange(0, words_per_step)
        shifts2 = tl.arange(0, 16) * 2
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc_g = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            # 128-byte coalesced PCIe TLP load of GSTEP groups at once!
            col_w = (g0 * 4 + offs_w)[None, :]
            pg = tl.load(cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
            pu = tl.load(cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)

            x_step = tl.load(
                x_ptr + safe_m[:, None] * K + (g0 * 64 + offs_x)[None, :],
                mask=tok_active[:, None],
                other=0.0,
            ).to(COMPUTE_DT)

            qg_all = tl.reshape(
                ((pg[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, GSTEP * 64)
            )
            qu_all = tl.reshape(
                ((pu[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, GSTEP * 64)
            )

            sg_raw = tl.load(
                cold_s_ptr + s_base + offs_n[:, None] * n_groups + (g0 + offs_gs)[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            zg_raw = tl.load(
                cold_z_ptr + s_base + offs_n[:, None] * n_groups + (g0 + offs_gs)[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            su_raw = tl.load(
                cold_s_ptr + s_base + offs_u[:, None] * n_groups + (g0 + offs_gs)[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            zu_raw = tl.load(
                cold_z_ptr + s_base + offs_u[:, None] * n_groups + (g0 + offs_gs)[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)

            # Expand per-group effective scale (4*s4) and unbiased midpoint zero (z + 1.5*s4) across 64 cols
            sg_b = tl.broadcast_to((4.0 * sg_raw)[:, :, None], (BLOCK_N, GSTEP, 64))
            su_b = tl.broadcast_to((4.0 * su_raw)[:, :, None], (BLOCK_N, GSTEP, 64))
            zg_b = tl.broadcast_to((zg_raw + 1.5 * sg_raw)[:, :, None], (BLOCK_N, GSTEP, 64))
            zu_b = tl.broadcast_to((zu_raw + 1.5 * su_raw)[:, :, None], (BLOCK_N, GSTEP, 64))
            sg_exp = tl.reshape(sg_b, (BLOCK_N, GSTEP * 64))
            su_exp = tl.reshape(su_b, (BLOCK_N, GSTEP * 64))
            zg_exp = tl.reshape(zg_b, (BLOCK_N, GSTEP * 64))
            zu_exp = tl.reshape(zu_b, (BLOCK_N, GSTEP * 64))

            wg_deq_t = tl.trans((qg_all.to(tl.float32) * sg_exp + zg_exp).to(COMPUTE_DT))
            wu_deq_t = tl.trans((qu_all.to(tl.float32) * su_exp + zu_exp).to(COMPUTE_DT))

            acc_g += tl.dot(x_step, wg_deq_t)
            acc_u += tl.dot(x_step, wu_deq_t)

        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_tile = act_f32.to(tl.bfloat16)
        else:
            act_tile = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        slot_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0)
        tl.store(
            inter_out_ptr + slot_m[:, None] * INTER + offs_n[None, :],
            act_tile,
            mask=tok_active[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _cold2_128b_uva_w2_reduce_kernel(
        act_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_m = tl.arange(0, 16)
        tok_active = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        slot_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0)
        sc_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0.0).to(tl.float32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        k_words2: tl.constexpr = K // 16
        words_per_step: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        w_base = local_slot * (N * k_words2)
        s_base = local_slot * (N * n_groups)
        offs_w = tl.arange(0, words_per_step)
        shifts2 = tl.arange(0, 16) * 2
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            packed = tl.load(
                cold_w_ptr + w_base + offs_n[:, None] * k_words2 + (g0 * 4 + offs_w)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            a_step = tl.load(
                act_ptr + slot_m[:, None] * K + (g0 * 64 + offs_x)[None, :],
                mask=tok_active[:, None],
                other=0.0,
            ).to(COMPUTE_DT)

            q_all = tl.reshape(
                ((packed[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, GSTEP * 64)
            )
            s_raw = tl.load(
                cold_s_ptr + s_base + offs_n[:, None] * n_groups + (g0 + offs_gs)[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            z_raw = tl.load(
                cold_z_ptr + s_base + offs_n[:, None] * n_groups + (g0 + offs_gs)[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)

            s_b = tl.broadcast_to((4.0 * s_raw)[:, :, None], (BLOCK_N, GSTEP, 64))
            z_b = tl.broadcast_to((z_raw + 1.5 * s_raw)[:, :, None], (BLOCK_N, GSTEP, 64))
            s_exp = tl.reshape(s_b, (BLOCK_N, GSTEP * 64))
            z_exp = tl.reshape(z_b, (BLOCK_N, GSTEP * 64))
            w_deq_t = tl.trans((q_all.to(tl.float32) * s_exp + z_exp).to(COMPUTE_DT))

            acc += tl.dot(a_step, w_deq_t)

        weighted = acc * sc_m[:, None]
        if DETERMINISTIC:
            tl.store(
                out_ptr + slot_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=tok_active[:, None] & mask_n[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=tok_active[:, None] & mask_n[None, :],
            )


class CudaTwoStreamMoERunner:
    """CUDA-Graph-capturable 2-stream `Hot-4bit Tensor-Core || Cold-2bit 128B-UVA` Zero-Permutation runner."""

    def __init__(self, device: Any = "cuda", max_slots: int = 160, deterministic: bool = False) -> None:
        self.device = torch.device(device)
        self.max_slots = max_slots
        self.deterministic = deterministic
        self.cold_stream = torch.cuda.Stream(device=self.device) if (HAS_TORCH and torch.cuda.is_available()) else None
        self.fork_ev = torch.cuda.Event(enable_timing=False) if self.cold_stream is not None else None
        self.join_ev = torch.cuda.Event(enable_timing=False) if self.cold_stream is not None else None

        if HAS_TORCH and self.device.type == "cuda":
            self.hot_u_slot = torch.empty((max_slots,), device=self.device, dtype=torch.int32)
            self.hot_tmask = torch.empty((max_slots,), device=self.device, dtype=torch.int32)
            self.hot_uslots = torch.empty((max_slots * 16,), device=self.device, dtype=torch.int32)
            self.hot_uscores = torch.empty((max_slots * 16,), device=self.device, dtype=torch.float32)

            self.cold_u_slot = torch.empty((max_slots,), device=self.device, dtype=torch.int32)
            self.cold_tmask = torch.empty((max_slots,), device=self.device, dtype=torch.int32)
            self.cold_uslots = torch.empty((max_slots * 16,), device=self.device, dtype=torch.int32)
            self.cold_uscores = torch.empty((max_slots * 16,), device=self.device, dtype=torch.float32)
            self._scratch_inter: Any = None
            self._scratch_hot_out: Any = None
            self._scratch_cold_out: Any = None
            self._scratch_slot_out: Any = None

    def forward(
        self,
        x: Any,
        expert_ids: Any,
        scores: Any,
        bank: Cuda2Plus2LayerBank,
        *,
        deterministic: bool | None = None,
        two_stream_overlap: bool = True,
        block_n: int = 32,
    ) -> Any:
        if not (HAS_TORCH and HAS_TRITON and x.is_cuda):
            return reference_2plus2_moe_pytorch(x, expert_ids, scores, bank)

        use_det = self.deterministic if deterministic is None else deterministic
        m_tok, k_dim = x.shape
        if m_tok > 16:
            # Tile prefill chunks (`M > 16`) into 16-token Tensor-Core micro-batches
            outs = [
                self.forward(
                    x[s : s + 16],
                    expert_ids[s : s + 16],
                    scores[s : s + 16],
                    bank,
                    deterministic=use_det,
                    two_stream_overlap=two_stream_overlap,
                    block_n=block_n,
                )
                for s in range(0, m_tok, 16)
            ]
            return torch.cat(outs, dim=0)

        deterministic = use_det
        top_k = expert_ids.shape[1]
        num_slots = m_tok * top_k
        max_pow2 = 128 if num_slots <= 128 else 256
        u_max = min(num_slots, self.max_slots)
        inter = bank.inter_dim
        num_e = bank.tier_map.shape[0]
        gstep_13 = _select_cold_gstep(k_dim // 64)
        gstep_2 = _select_cold_gstep(inter // 64)

        run_hot = bank.has_hot
        run_cold = bank.has_cold
        if not run_hot and not run_cold:
            return torch.zeros((m_tok, k_dim), device=x.device, dtype=x.dtype)

        use_bf16 = x.dtype == torch.bfloat16
        e_flat = expert_ids.to(torch.int32).contiguous().view(-1)
        sc_flat = scores.contiguous().view(-1)

        if (
            self._scratch_inter is None
            or self._scratch_inter.shape[0] < num_slots
            or self._scratch_inter.shape[1] != inter
            or self._scratch_inter.dtype != x.dtype
        ):
            self._scratch_inter = torch.empty(
                (max(num_slots, self.max_slots), inter), device=x.device, dtype=x.dtype
            )
        inter_buf = self._scratch_inter[:num_slots]

        if deterministic:
            if (
                self._scratch_slot_out is None
                or self._scratch_slot_out.shape[0] < num_slots
                or self._scratch_slot_out.shape[1] != k_dim
            ):
                self._scratch_slot_out = torch.empty(
                    (max(num_slots, self.max_slots), k_dim), device=x.device, dtype=torch.float32
                )
            slot_out = self._scratch_slot_out[:num_slots]
            slot_out.zero_()
            hot_out = slot_out
            cold_out = slot_out
        else:
            if run_hot:
                if self._scratch_hot_out is None or self._scratch_hot_out.shape[1] != k_dim:
                    self._scratch_hot_out = torch.empty((16, k_dim), device=x.device, dtype=torch.float32)
                hot_out = self._scratch_hot_out[:m_tok]
                hot_out.zero_()
            else:
                hot_out = None
            if run_cold:
                if self._scratch_cold_out is None or self._scratch_cold_out.shape[1] != k_dim:
                    self._scratch_cold_out = torch.empty((16, k_dim), device=x.device, dtype=torch.float32)
                cold_out = self._scratch_cold_out[:m_tok]
                cold_out.zero_()
            else:
                cold_out = None

        use_2s = two_stream_overlap and run_hot and run_cold and (self.cold_stream is not None)
        main_stream = torch.cuda.current_stream(x.device)

        if run_cold:
            if use_2s:
                self.fork_ev.record(main_stream)
                with torch.cuda.stream(self.cold_stream):
                    self.cold_stream.wait_event(self.fork_ev)
                    _build_tier_bitmask_kernel[(1,)](
                        e_flat,
                        sc_flat,
                        bank.tier_map,
                        self.cold_u_slot,
                        self.cold_tmask,
                        self.cold_uslots,
                        self.cold_uscores,
                        num_slots,
                        m_tok,
                        num_e,
                        u_max,
                        top_k,
                        SELECT_HOT=False,
                        MAX_SLOTS=max_pow2,
                    )
                    _cold2_128b_uva_w13_swiglu_kernel[(u_max, triton.cdiv(inter, block_n))](
                        x,
                        self.cold_u_slot,
                        self.cold_tmask,
                        self.cold_uslots,
                        bank.cold_w13,
                        bank.cold_s13,
                        bank.cold_z13,
                        inter_buf,
                        m_tok,
                        INTER=inter,
                        K=k_dim,
                        BLOCK_N=block_n,
                        GSTEP=gstep_13,
                        USE_BF16=use_bf16,
                    )
                    _cold2_128b_uva_w2_reduce_kernel[(u_max, triton.cdiv(k_dim, block_n))](
                        inter_buf,
                        self.cold_u_slot,
                        self.cold_tmask,
                        self.cold_uslots,
                        self.cold_uscores,
                        bank.cold_w2,
                        bank.cold_s2,
                        bank.cold_z2,
                        cold_out,
                        m_tok,
                        N=k_dim,
                        K=inter,
                        BLOCK_N=block_n,
                        GSTEP=gstep_2,
                        DETERMINISTIC=deterministic,
                        USE_BF16=use_bf16,
                    )
                    self.join_ev.record(self.cold_stream)
            else:
                _build_tier_bitmask_kernel[(1,)](
                    e_flat,
                    sc_flat,
                    bank.tier_map,
                    self.cold_u_slot,
                    self.cold_tmask,
                    self.cold_uslots,
                    self.cold_uscores,
                    num_slots,
                    m_tok,
                    num_e,
                    u_max,
                    top_k,
                    SELECT_HOT=False,
                    MAX_SLOTS=max_pow2,
                )
                _cold2_128b_uva_w13_swiglu_kernel[(u_max, triton.cdiv(inter, block_n))](
                    x,
                    self.cold_u_slot,
                    self.cold_tmask,
                    self.cold_uslots,
                    bank.cold_w13,
                    bank.cold_s13,
                    bank.cold_z13,
                    inter_buf,
                    m_tok,
                    INTER=inter,
                    K=k_dim,
                    BLOCK_N=block_n,
                    GSTEP=gstep_13,
                    USE_BF16=use_bf16,
                )
                _cold2_128b_uva_w2_reduce_kernel[(u_max, triton.cdiv(k_dim, block_n))](
                    inter_buf,
                    self.cold_u_slot,
                    self.cold_tmask,
                    self.cold_uslots,
                    self.cold_uscores,
                    bank.cold_w2,
                    bank.cold_s2,
                    bank.cold_z2,
                    cold_out,
                    m_tok,
                    N=k_dim,
                    K=inter,
                    BLOCK_N=block_n,
                    GSTEP=gstep_2,
                    DETERMINISTIC=deterministic,
                    USE_BF16=use_bf16,
                )

        if run_hot:
            _build_tier_bitmask_kernel[(1,)](
                e_flat,
                sc_flat,
                bank.tier_map,
                self.hot_u_slot,
                self.hot_tmask,
                self.hot_uslots,
                self.hot_uscores,
                num_slots,
                m_tok,
                num_e,
                u_max,
                top_k,
                SELECT_HOT=True,
                MAX_SLOTS=max_pow2,
            )
            _hot4_tc_w13_swiglu_kernel[(u_max, triton.cdiv(inter, block_n))](
                x,
                self.hot_u_slot,
                self.hot_tmask,
                self.hot_uslots,
                bank.hot_w13,
                bank.hot_s13,
                bank.hot_z13,
                inter_buf,
                m_tok,
                INTER=inter,
                K=k_dim,
                BLOCK_N=block_n,
                USE_BF16=use_bf16,
            )
            _hot4_tc_w2_reduce_kernel[(u_max, triton.cdiv(k_dim, block_n))](
                inter_buf,
                self.hot_u_slot,
                self.hot_tmask,
                self.hot_uslots,
                self.hot_uscores,
                bank.hot_w2,
                bank.hot_s2,
                bank.hot_z2,
                hot_out,
                m_tok,
                N=k_dim,
                K=inter,
                BLOCK_N=block_n,
                DETERMINISTIC=deterministic,
                USE_BF16=use_bf16,
            )

        if use_2s:
            main_stream.wait_event(self.join_ev)

        if deterministic:
            return slot_out.view(m_tok, top_k, k_dim).sum(dim=1).to(x.dtype)
        if run_hot and run_cold:
            assert hot_out is not None and cold_out is not None
            return (hot_out + cold_out).to(x.dtype)
        if run_hot:
            assert hot_out is not None
            return hot_out.to(x.dtype)
        assert cold_out is not None
        return cold_out.to(x.dtype)


if HAS_TRITON:

    @triton.jit
    def _gdn_recurrent_scan_triton_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        alphas_ptr,
        betas_ptr,
        state_in_ptr,
        y_out_ptr,
        state_out_ptr,
        ring_out_ptr,
        T_len,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SAVE_RING: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_k = tl.arange(0, BLOCK_K)
        mask_v = offs_v < DV
        mask_k = offs_k < DK
        mask_vk = mask_v[:, None] & mask_k[None, :]

        st_base = (pid_h * DV + offs_v[:, None]) * DK + offs_k[None, :]
        st = tl.load(state_in_ptr + st_base, mask=mask_vk, other=0.0).to(tl.float32)

        for t in range(T_len):
            th = t * H + pid_h
            alpha = tl.load(alphas_ptr + th).to(tl.float32)
            beta = tl.load(betas_ptr + th).to(tl.float32)
            kt = tl.load(k_ptr + th * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            qt = tl.load(q_ptr + th * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            vt = tl.load(v_ptr + th * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)

            st = st * alpha
            pred = tl.sum(st * kt[None, :], axis=1)
            delta = beta * (vt - pred)
            st = st + delta[:, None] * kt[None, :]
            ot = tl.sum(st * qt[None, :], axis=1)

            tl.store(y_out_ptr + th * DV + offs_v, ot, mask=mask_v)
            if SAVE_RING:
                ring_off = ((th * DV + offs_v[:, None]) * DK) + offs_k[None, :]
                tl.store(ring_out_ptr + ring_off, st, mask=mask_vk)

        tl.store(state_out_ptr + st_base, st, mask=mask_vk)


def triton_gdn_recurrent_scan(
    q_norm: Any,
    k_norm: Any,
    v_all: Any,
    alphas: Any,
    betas: Any,
    state_in: Any,
    *,
    save_ring: bool = False,
) -> tuple[Any, Any, Any | None]:
    """Single-launch SRAM-resident CUDA Triton `GatedDeltaNet` scan (100% CUDA-Graph safe)."""
    t_len, num_h, dk = int(q_norm.shape[0]), int(q_norm.shape[1]), int(q_norm.shape[2])
    dv = int(v_all.shape[2])
    q_c = q_norm.contiguous()
    k_c = k_norm.contiguous()
    v_c = v_all.contiguous()
    a_c = alphas.reshape(t_len, num_h).contiguous()
    b_c = betas.reshape(t_len, num_h).contiguous()
    st_c = state_in.contiguous()

    y_out = torch.empty((t_len, num_h, dv), device=q_c.device, dtype=torch.float32)
    st_out = torch.empty_like(st_c)
    ring_out = torch.empty((t_len, num_h, dv, dk), device=q_c.device, dtype=torch.float32) if save_ring else st_out

    block_v = min(32, triton.next_power_of_2(dv))
    block_k = triton.next_power_of_2(dk)
    grid = (triton.cdiv(dv, block_v), num_h)
    _gdn_recurrent_scan_triton_kernel[grid](
        q_c,
        k_c,
        v_c,
        a_c,
        b_c,
        st_c,
        y_out,
        st_out,
        ring_out,
        t_len,
        H=num_h,
        DK=dk,
        DV=dv,
        BLOCK_V=block_v,
        BLOCK_K=block_k,
        SAVE_RING=save_ring,
    )
    return y_out, st_out, (ring_out if save_ring else None)
