"""Expert-grouped MoE prefill (M > 16 tokens): every expert's weights are read once per chunk.

The decode path (`M <= 16`) is a zero-permutation bitmask kernel. Prefill used to tile a 2048-token chunk
into 128 micro-batches of 16 tokens, so every expert touched by the chunk was re-read from HBM (or, in
RAM-offload mode, re-fetched over PCIe) up to 128 times. Here slots are sorted by expert and each expert
runs one Tensor-Core GEMM over all of its tokens:

    sort (token, slot) by expert -> tiles of BM rows per expert -> W13 GEMM + SwiGLU -> W2 GEMM * score
    -> scatter-add back to token rows.

Works for both tiers: hot 4-bit experts in HBM and cold 2-bit experts (UVA-pinned host memory or HBM).
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _grouped_w13_swiglu_kernel(
        x_ptr,
        tok_ptr,
        t_slot_ptr,
        t_r0_ptr,
        t_r1_ptr,
        w_ptr,
        lo_w_ptr,
        s_ptr,
        z_ptr,
        inter_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        BITS: tl.constexpr,
        HAS_LO: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        slot = tl.load(t_slot_ptr + pid_t).to(tl.int64)
        r0 = tl.load(t_r0_ptr + pid_t)
        r1 = tl.load(t_r1_ptr + pid_t)
        offs_m = r0 + tl.arange(0, BM)
        mm = offs_m < r1
        tok = tl.load(tok_ptr + offs_m, mask=mm, other=0).to(tl.int64)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mn = offs_n < N
        offs_u = offs_n + N

        VPW: tl.constexpr = 32 // BITS
        WPG: tl.constexpr = 64 // VPW
        KW: tl.constexpr = K // VPW
        NG: tl.constexpr = K // 64
        MASKV: tl.constexpr = (1 << BITS) - 1
        w_base = slot * (2 * N * KW)
        s_base = slot * (2 * N * NG)
        shifts = tl.arange(0, VPW) * BITS
        offs_k = tl.arange(0, 64)
        offs_w = tl.arange(0, WPG)

        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(NG):
            xt = tl.load(x_ptr + tok[:, None] * K + (g * 64 + offs_k)[None, :], mask=mm[:, None], other=0.0).to(DT)
            xs = tl.sum(xt.to(tl.float32), axis=1)
            pg = tl.load(w_ptr + w_base + offs_n[:, None] * KW + (g * WPG + offs_w)[None, :], mask=mn[:, None], other=0)
            pu = tl.load(w_ptr + w_base + offs_u[:, None] * KW + (g * WPG + offs_w)[None, :], mask=mn[:, None], other=0)
            if BITS == 2 and HAS_LO:
                lg = tl.load(
                    lo_w_ptr + w_base + offs_n[:, None] * KW + (g * WPG + offs_w)[None, :], mask=mn[:, None], other=0
                )
                lu = tl.load(
                    lo_w_ptr + w_base + offs_u[:, None] * KW + (g * WPG + offs_w)[None, :], mask=mn[:, None], other=0
                )
                qg_raw = (((pg[:, :, None] >> shifts[None, None, :]) & 0x3) << 2) | (
                    (lg[:, :, None] >> shifts[None, None, :]) & 0x3
                )
                qu_raw = (((pu[:, :, None] >> shifts[None, None, :]) & 0x3) << 2) | (
                    (lu[:, :, None] >> shifts[None, None, :]) & 0x3
                )
                qg = tl.trans(tl.reshape(qg_raw.to(DT), (BN, 64)))
                qu = tl.trans(tl.reshape(qu_raw.to(DT), (BN, 64)))
            else:
                qg = tl.trans(tl.reshape(((pg[:, :, None] >> shifts[None, None, :]) & MASKV).to(DT), (BN, 64)))
                qu = tl.trans(tl.reshape(((pu[:, :, None] >> shifts[None, None, :]) & MASKV).to(DT), (BN, 64)))
            dg = tl.dot(xt, qg)
            du = tl.dot(xt, qu)
            sg = tl.load(s_ptr + s_base + offs_n * NG + g, mask=mn, other=0.0).to(tl.float32)
            zg = tl.load(z_ptr + s_base + offs_n * NG + g, mask=mn, other=0.0).to(tl.float32)
            su = tl.load(s_ptr + s_base + offs_u * NG + g, mask=mn, other=0.0).to(tl.float32)
            zu = tl.load(z_ptr + s_base + offs_u * NG + g, mask=mn, other=0.0).to(tl.float32)
            if BITS == 2 and not HAS_LO:
                zg = zg + 1.5 * sg
                sg = 4.0 * sg
                zu = zu + 1.5 * su
                su = 4.0 * su
            acc_g += dg * sg[None, :] + xs[:, None] * zg[None, :]
            acc_u += du * su[None, :] + xs[:, None] * zu[None, :]
        act = acc_g * tl.sigmoid(acc_g) * acc_u
        out_mask = mm[:, None] & mn[None, :]
        tl.store(inter_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :], act.to(DT), mask=out_mask)

    @triton.jit
    def _grouped_w2_kernel(
        inter_ptr,
        sc_ptr,
        t_slot_ptr,
        t_r0_ptr,
        t_r1_ptr,
        w_ptr,
        lo_w_ptr,
        s_ptr,
        z_ptr,
        out_ptr,  # f32 [rows, H]
        H: tl.constexpr,
        N: tl.constexpr,
        BITS: tl.constexpr,
        HAS_LO: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        slot = tl.load(t_slot_ptr + pid_t).to(tl.int64)
        r0 = tl.load(t_r0_ptr + pid_t)
        r1 = tl.load(t_r1_ptr + pid_t)
        offs_m = r0 + tl.arange(0, BM)
        mm = offs_m < r1
        offs_h = pid_n * BN + tl.arange(0, BN)
        mh = offs_h < H

        VPW: tl.constexpr = 32 // BITS
        WPG: tl.constexpr = 64 // VPW
        NW: tl.constexpr = N // VPW
        NG: tl.constexpr = N // 64
        MASKV: tl.constexpr = (1 << BITS) - 1
        w_base = slot * (H * NW)
        s_base = slot * (H * NG)
        shifts = tl.arange(0, VPW) * BITS
        offs_k = tl.arange(0, 64)
        offs_w = tl.arange(0, WPG)

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(NG):
            at = tl.load(
                inter_ptr + offs_m[:, None].to(tl.int64) * N + (g * 64 + offs_k)[None, :], mask=mm[:, None], other=0.0
            ).to(DT)
            asum = tl.sum(at.to(tl.float32), axis=1)
            pk = tl.load(w_ptr + w_base + offs_h[:, None] * NW + (g * WPG + offs_w)[None, :], mask=mh[:, None], other=0)
            if BITS == 2 and HAS_LO:
                lk = tl.load(
                    lo_w_ptr + w_base + offs_h[:, None] * NW + (g * WPG + offs_w)[None, :], mask=mh[:, None], other=0
                )
                q_raw = (((pk[:, :, None] >> shifts[None, None, :]) & 0x3) << 2) | (
                    (lk[:, :, None] >> shifts[None, None, :]) & 0x3
                )
                q = tl.trans(tl.reshape(q_raw.to(DT), (BN, 64)))
            else:
                q = tl.trans(tl.reshape(((pk[:, :, None] >> shifts[None, None, :]) & MASKV).to(DT), (BN, 64)))
            d = tl.dot(at, q)
            s = tl.load(s_ptr + s_base + offs_h * NG + g, mask=mh, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + s_base + offs_h * NG + g, mask=mh, other=0.0).to(tl.float32)
            if BITS == 2 and not HAS_LO:
                z = z + 1.5 * s
                s = 4.0 * s
            acc += d * s[None, :] + asum[:, None] * z[None, :]
        scv = tl.load(sc_ptr + offs_m, mask=mm, other=0.0)
        acc = acc * scv[:, None]
        tl.store(out_ptr + offs_m[:, None].to(tl.int64) * H + offs_h[None, :], acc, mask=mm[:, None] & mh[None, :])


def _build_tiles(counts: np.ndarray, offsets: np.ndarray, slots: np.ndarray, bm: int) -> tuple[list, list, list]:
    t_slot, t_r0, t_r1 = [], [], []
    for e in np.nonzero(counts)[0]:
        c = int(counts[e])
        o = int(offsets[e])
        for r in range(0, c, bm):
            t_slot.append(int(slots[e]))
            t_r0.append(o + r)
            t_r1.append(o + min(c, r + bm))
    return t_slot, t_r0, t_r1


def grouped_moe_prefill(
    x: Any,
    expert_ids: Any,
    scores: Any,
    bank: Any,
    *,
    bm: int = 64,
    bn: int = 64,
    cold_override: dict[str, Any] | None = None,
    force_disable_lo: bool = False,
) -> Any:
    """Routed-expert output [M, H] for a prefill chunk; experts must be resident (hot HBM or cold UVA/HBM).

    `cold_override` supplies device-staged copies of the cold bank (bulk DMA) instead of UVA views."""
    m_tok, h = int(x.shape[0]), int(x.shape[1])
    top_k = int(expert_ids.shape[1])
    raw_top_lo = getattr(bank, "top_lo_k", None)
    eff_top_lo = 0 if force_disable_lo else (top_k if raw_top_lo is None else max(0, min(top_k, int(raw_top_lo))))
    has_nested_bank = bool(
        (not force_disable_lo)
        and getattr(bank, "has_nested_lo", False)
        and (not getattr(bank, "skip_lo_plane", False))
        and getattr(bank, "cold_lo_w13", None) is not None
    )
    if has_nested_bank and 0 < eff_top_lo < top_k:
        sc_desc, ord_idx = torch.sort(scores, dim=-1, descending=True, stable=True)
        e_desc = torch.gather(expert_ids, -1, ord_idx)
        out_hi_lo = grouped_moe_prefill(
            x, e_desc[:, :eff_top_lo], sc_desc[:, :eff_top_lo], bank, bm=bm, bn=bn, cold_override=cold_override
        )
        out_hi_only = grouped_moe_prefill(
            x,
            e_desc[:, eff_top_lo:],
            sc_desc[:, eff_top_lo:],
            bank,
            bm=bm,
            bn=bn,
            cold_override=cold_override,
            force_disable_lo=True,
        )
        return out_hi_lo + out_hi_only
    n = int(bank.inter_dim)
    num_e = int(bank.tier_map.shape[0])
    dev = x.device

    e_flat = expert_ids.reshape(-1).to(torch.int64)
    s_flat = scores.reshape(-1).to(torch.float32)
    valid = (s_flat != 0) & (e_flat >= 0) & (e_flat < num_e)
    key = torch.where(valid, e_flat, torch.full_like(e_flat, num_e))
    order = torch.argsort(key, stable=True)
    n_valid = int(valid.sum().item())
    order = order[:n_valid]
    tok_sorted = (order // top_k).to(torch.int32).contiguous()
    sc_sorted = s_flat[order].contiguous()
    counts = torch.bincount(e_flat[valid], minlength=num_e).cpu().numpy()
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tmap = bank.tier_map.detach().cpu().numpy()

    if np.any((counts > 0) & (tmap == -999)):
        raise RuntimeError("grouped_moe_prefill requires resident experts (no SSD tier)")
    hot_mask = tmap >= 0
    cold_mask = tmap <= -2
    hot_slots = np.where(hot_mask, tmap, 0)
    cold_slots = np.where(cold_mask, -(tmap + 2), 0)

    use_bf16 = x.dtype == torch.bfloat16
    xc = x.contiguous()
    inter = torch.empty((max(1, n_valid), n), device=dev, dtype=x.dtype)
    slot_out = torch.empty((max(1, n_valid), h), device=dev, dtype=torch.float32)

    use_nested = bool(has_nested_bank and eff_top_lo > 0)
    ov = cold_override or {}
    cb_w13 = ov.get("cold_w13", bank.cold_w13)
    cb_s13 = ov.get("cold_s13", bank.cold_s13)
    cb_z13 = ov.get("cold_z13", bank.cold_z13)
    cb_w2 = ov.get("cold_w2", bank.cold_w2)
    cb_s2 = ov.get("cold_s2", bank.cold_s2)
    cb_z2 = ov.get("cold_z2", bank.cold_z2)
    cb_lo_w13 = ov.get("cold_lo_w13", getattr(bank, "cold_lo_w13", None)) if use_nested else cb_w13
    cb_lo_w2 = ov.get("cold_lo_w2", getattr(bank, "cold_lo_w2", None)) if use_nested else cb_w2

    for tier_mask, slots, bits, has_lo, w13, lo_w13, s13, z13, w2, lo_w2, s2, z2 in (
        (
            hot_mask,
            hot_slots,
            4,
            False,
            bank.hot_w13,
            bank.hot_w13,
            bank.hot_s13,
            bank.hot_z13,
            bank.hot_w2,
            bank.hot_w2,
            bank.hot_s2,
            bank.hot_z2,
        ),
        (
            cold_mask,
            cold_slots,
            2,
            use_nested,
            cb_w13,
            cb_lo_w13,
            cb_s13,
            cb_z13,
            cb_w2,
            cb_lo_w2,
            cb_s2,
            cb_z2,
        ),
    ):
        tc = np.where(tier_mask, counts, 0)
        if tc.sum() == 0:
            continue
        ts, t0, t1 = _build_tiles(tc, offsets, slots, bm)
        t_slot = torch.as_tensor(ts, device=dev, dtype=torch.int32)
        t_r0 = torch.as_tensor(t0, device=dev, dtype=torch.int32)
        t_r1 = torch.as_tensor(t1, device=dev, dtype=torch.int32)
        n_tiles = len(ts)
        _grouped_w13_swiglu_kernel[(n_tiles, triton.cdiv(n, bn))](
            xc,
            tok_sorted,
            t_slot,
            t_r0,
            t_r1,
            w13,
            lo_w13,
            s13,
            z13,
            inter,
            N=n,
            K=h,
            BITS=bits,
            HAS_LO=has_lo,
            BM=bm,
            BN=bn,
            USE_BF16=use_bf16,
            num_warps=4,
        )
        _grouped_w2_kernel[(n_tiles, triton.cdiv(h, bn))](
            inter,
            sc_sorted,
            t_slot,
            t_r0,
            t_r1,
            w2,
            lo_w2,
            s2,
            z2,
            slot_out,
            H=h,
            N=n,
            BITS=bits,
            HAS_LO=has_lo,
            BM=bm,
            BN=bn,
            USE_BF16=use_bf16,
            num_warps=4,
        )

    out = torch.zeros((m_tok, h), device=dev, dtype=torch.float32)
    if n_valid:
        out.index_add_(0, tok_sorted.to(torch.int64), slot_out[:n_valid])
    return out.to(x.dtype)
