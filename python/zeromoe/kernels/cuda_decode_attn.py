"""Length-aware, CUDA-Graph-safe GQA decode attention (flash-decoding split-KV) for `T <= 16` query tokens.

Why: a static-capacity KV cache is required for whole-model CUDA Graph replay, but attending over the full
capacity every step (and `repeat_interleave`-ing K/V to all query heads) moves `cap * Hq/Hkv` times more
bytes than needed. At 32k capacity that alone is ~GBs per decoded token. This kernel:

- reads the live KV length from device memory (`kv_len_ptr`), so a captured graph stays valid while the
  context grows, and splits beyond the live length exit immediately;
- is GQA-native: all `rep = Hq / Hkv` query heads of a KV head share one pass over K/V (no expansion);
- handles causal masking for speculative verification windows (`T` new tokens at the tail) and an optional
  sliding window.
"""

from __future__ import annotations

from typing import Any

try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _decode_attn_split_kernel(
        q_ptr,  # [T, Hq, D]
        k_ptr,  # [CAP, Hkv, D]
        v_ptr,  # [CAP, Hkv, D]
        kv_len_ptr,  # int64 [1]: live length INCLUDING the T new tokens
        part_acc_ptr,  # f32 [NS, Hkv * NRB * BLOCK_R, D]
        part_ml_ptr,  # f32 [NS, Hkv * NRB * BLOCK_R, 2]
        tree_anc_mask_ptr,  # int32 [T] (optional, used if HAS_TREE_MASK)
        scale,
        T: tl.constexpr,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        D: tl.constexpr,
        CAP: tl.constexpr,
        SPLIT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_R: tl.constexpr,
        NRB: tl.constexpr,
        WINDOW: tl.constexpr,
        HAS_TREE_MASK: tl.constexpr,
    ) -> None:
        sid = tl.program_id(0)
        pid = tl.program_id(1)
        hkv = pid // NRB
        rb = pid % NRB
        REP: tl.constexpr = HQ // HKV
        rows_total: tl.constexpr = REP * T

        kv_len = tl.load(kv_len_ptr).to(tl.int32)
        s_begin = sid * SPLIT

        offs_r = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        row_ok = offs_r < rows_total
        h_local = offs_r // T
        t_idx = offs_r % T
        hq = hkv * REP + h_local
        q_pos = kv_len - T + t_idx  # absolute position of each query row
        kv_base = kv_len - T
        anc_m = (
            tl.load(tree_anc_mask_ptr + t_idx, mask=row_ok, other=0)
            if HAS_TREE_MASK
            else tl.zeros((BLOCK_R,), dtype=tl.int32)
        )
        offs_d = tl.arange(0, D)

        part_row = (sid * (HKV * NRB) + pid) * BLOCK_R + tl.arange(0, BLOCK_R)
        if s_begin >= kv_len:
            tl.store(part_ml_ptr + part_row * 2, tl.full((BLOCK_R,), float("-inf"), tl.float32))
            tl.store(part_ml_ptr + part_row * 2 + 1, tl.zeros((BLOCK_R,), tl.float32))
            return

        q = tl.load(
            q_ptr + (t_idx[:, None] * HQ + hq[:, None]) * D + offs_d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        m_i = tl.full((BLOCK_R,), float("-inf"), tl.float32)
        l_i = tl.zeros((BLOCK_R,), tl.float32)
        acc = tl.zeros((BLOCK_R, D), tl.float32)

        for s0 in range(s_begin, s_begin + SPLIT, BLOCK_S):
            if s0 < kv_len:
                offs_s = s0 + tl.arange(0, BLOCK_S)
                s_ok = (offs_s < kv_len) & (offs_s < CAP)
                k = tl.load(k_ptr + (offs_s[:, None] * HKV + hkv) * D + offs_d[None, :], mask=s_ok[:, None], other=0.0)
                v = tl.load(v_ptr + (offs_s[:, None] * HKV + hkv) * D + offs_d[None, :], mask=s_ok[:, None], other=0.0)
                sc = tl.dot(q, tl.trans(k)).to(tl.float32) * scale  # [BLOCK_R, BLOCK_S]
                if HAS_TREE_MASK:
                    is_prefix = offs_s[None, :] < kv_base
                    s_local = tl.maximum(offs_s[None, :] - kv_base, 0)
                    in_tree = (offs_s[None, :] >= kv_base) & (offs_s[None, :] < kv_len)
                    tree_ok = (((anc_m[:, None] >> s_local) & 1) != 0) & in_tree
                    valid = s_ok[None, :] & (is_prefix | tree_ok) & row_ok[:, None]
                else:
                    valid = s_ok[None, :] & (offs_s[None, :] <= q_pos[:, None]) & row_ok[:, None]
                if WINDOW > 0:
                    valid = valid & ((q_pos[:, None] - offs_s[None, :]) < WINDOW)
                sc = tl.where(valid, sc, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(sc, axis=1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.exp(m_i - m_safe)
                p = tl.exp(sc - m_safe[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
                m_i = m_new

        tl.store(part_acc_ptr + part_row[:, None] * D + offs_d[None, :], acc)
        tl.store(part_ml_ptr + part_row * 2, m_i)
        tl.store(part_ml_ptr + part_row * 2 + 1, l_i)

    @triton.jit
    def _decode_attn_combine_kernel(
        part_acc_ptr,
        part_ml_ptr,
        out_ptr,  # [T, Hq, D]
        T: tl.constexpr,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        D: tl.constexpr,
        NS: tl.constexpr,
        NS_PAD: tl.constexpr,
        BLOCK_R: tl.constexpr,
        NRB: tl.constexpr,
    ) -> None:
        t_idx = tl.program_id(0)
        hq = tl.program_id(1)
        REP: tl.constexpr = HQ // HKV
        hkv = hq // REP
        r = (hq % REP) * T + t_idx
        rb = r // BLOCK_R
        rr = r % BLOCK_R
        stride_split: tl.constexpr = HKV * NRB * BLOCK_R
        base_row = (hkv * NRB + rb) * BLOCK_R + rr

        offs_s = tl.arange(0, NS_PAD)
        s_ok = offs_s < NS
        rows = offs_s * stride_split + base_row
        m = tl.load(part_ml_ptr + rows * 2, mask=s_ok, other=float("-inf"))
        lsum = tl.load(part_ml_ptr + rows * 2 + 1, mask=s_ok, other=0.0)
        m_max = tl.max(m, axis=0)
        w = tl.where(lsum > 0, tl.exp(m - m_max), 0.0)
        denom = tl.sum(w * lsum, axis=0)
        offs_d = tl.arange(0, D)
        if NS_PAD * D <= 32768:
            tile = tl.load(
                part_acc_ptr + (offs_s[:, None] * stride_split + base_row) * D + offs_d[None, :],
                mask=(s_ok & (lsum > 0))[:, None],
                other=0.0,
            )
            acc = tl.sum(tile * w[:, None], axis=0)
        else:
            acc = tl.zeros((D,), tl.float32)
            for s in range(0, NS):
                ws = tl.sum(tl.where(offs_s == s, w, 0.0), axis=0)
                if ws > 0:
                    acc += ws * tl.load(part_acc_ptr + (s * stride_split + base_row) * D + offs_d)
        out = acc / denom
        tl.store(out_ptr + (t_idx * HQ + hq) * D + offs_d, out.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _prefill_attn_kernel(
        q_ptr,  # [T, Hq, D]
        k_ptr,  # [S, Hkv, D]
        v_ptr,  # [S, Hkv, D]
        o_ptr,  # [T, Hq, D]
        start,  # absolute position of q row 0
        T,
        S,
        scale,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        WINDOW: tl.constexpr,
    ) -> None:
        """Causal flash-attention forward (online softmax, FlashAttention-2 schedule) for a prefill chunk that
        continues a cached prefix: queries sit at positions [start, start+T). GQA-native, no mask tensor."""
        pid_m = tl.program_id(0)
        hq = tl.program_id(1)
        REP: tl.constexpr = HQ // HKV
        hkv = hq // REP
        offs_m = pid_m * BM + tl.arange(0, BM)
        m_ok = offs_m < T
        q_pos = start + offs_m
        offs_d = tl.arange(0, D)
        q_rows = offs_m[:, None].to(tl.int64) * HQ + hq
        q = tl.load(q_ptr + q_rows * D + offs_d[None, :], mask=m_ok[:, None], other=0.0)

        m_i = tl.full((BM,), float("-inf"), tl.float32)
        l_i = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)

        hi = tl.minimum(S, start + pid_m * BM + BM)
        lo = 0
        if WINDOW > 0:
            lo = tl.maximum(0, start + pid_m * BM - WINDOW + 1)
            lo = (lo // BN) * BN
        for s0 in range(lo, hi, BN):
            offs_s = s0 + tl.arange(0, BN)
            s_ok = offs_s < S
            k = tl.load(
                k_ptr + (offs_s[:, None].to(tl.int64) * HKV + hkv) * D + offs_d[None, :], mask=s_ok[:, None], other=0.0
            )
            v = tl.load(
                v_ptr + (offs_s[:, None].to(tl.int64) * HKV + hkv) * D + offs_d[None, :], mask=s_ok[:, None], other=0.0
            )
            sc = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
            valid = s_ok[None, :] & (offs_s[None, :] <= q_pos[:, None])
            if WINDOW > 0:
                valid = valid & ((q_pos[:, None] - offs_s[None, :]) < WINDOW)
            sc = tl.where(valid, sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(sc - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_new
        out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
        tl.store(
            o_ptr + (offs_m[:, None].to(tl.int64) * HQ + hq) * D + offs_d[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=m_ok[:, None],
        )


def triton_gqa_prefill_attention(q: Any, k: Any, v: Any, start: int, *, scale: float, window: int = 0) -> Any:
    """q [T,Hq,D] at positions [start, start+T); k/v [S,Hkv,D] with S >= start+T (live prefix incl. chunk)."""
    t_len, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    s_len, hkv = int(k.shape[0]), int(k.shape[1])
    q_c = q.contiguous()
    out = torch.empty_like(q_c)
    bm = 64
    bn = 32 if d >= 256 else 64
    _prefill_attn_kernel[(triton.cdiv(t_len, bm), hq)](
        q_c,
        k,
        v,
        out,
        int(start),
        t_len,
        s_len,
        float(scale),
        HQ=hq,
        HKV=hkv,
        D=d,
        BM=bm,
        BN=bn,
        WINDOW=int(window),
        num_warps=8,
        num_stages=2,
    )
    return out


class DecodeAttnWorkspace:
    """Static scratch buffers (fixed addresses -> CUDA Graph safe) for one attention layer shape."""

    def __init__(self, *, cap: int, hq: int, hkv: int, d: int, max_t: int, device: Any, split: int = 512) -> None:
        self.cap, self.hq, self.hkv, self.d, self.split = cap, hq, hkv, d, split
        self.ns = triton.cdiv(cap, split)
        self.block_r = 16 if (hq // hkv) * max_t <= 16 else 32
        self.max_rows = (hq // hkv) * max_t
        self.nrb_max = triton.cdiv(self.max_rows, self.block_r)
        rows = hkv * self.nrb_max * self.block_r
        self.part_acc = torch.empty((self.ns, rows, d), device=device, dtype=torch.float32)
        self.part_ml = torch.empty((self.ns, rows, 2), device=device, dtype=torch.float32)


def triton_gqa_decode_attention(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    kv_len_dev: Any,
    ws: DecodeAttnWorkspace,
    *,
    scale: float,
    window: int = 0,
    tree_anc_mask: Any | None = None,
    num_splits: int | None = None,
) -> Any:
    """`q` [T, Hq, D] (T <= ws.max_t), caches [CAP, Hkv, D]; `kv_len_dev` int64 [1] includes the T new tokens."""
    t_len, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    rep = hq // ws.hkv
    nrb = triton.cdiv(rep * t_len, ws.block_r)
    q_c = q.contiguous()
    out = torch.empty_like(q_c)
    block_s = 32 if d >= 256 else 64
    has_tree = tree_anc_mask is not None
    anc_arg = tree_anc_mask if has_tree else kv_len_dev
    eff_ns = 1 if (num_splits is not None and int(num_splits) <= 1) else ws.ns
    eff_split = ws.cap if eff_ns == 1 else ws.split
    _decode_attn_split_kernel[(eff_ns, ws.hkv * nrb)](
        q_c,
        k_cache,
        v_cache,
        kv_len_dev,
        ws.part_acc,
        ws.part_ml,
        anc_arg,
        float(scale),
        T=t_len,
        HQ=hq,
        HKV=ws.hkv,
        D=d,
        CAP=ws.cap,
        SPLIT=eff_split,
        BLOCK_S=block_s,
        BLOCK_R=ws.block_r,
        NRB=nrb,
        WINDOW=int(window),
        HAS_TREE_MASK=has_tree,
        num_warps=4,
        num_stages=3,
    )
    _decode_attn_combine_kernel[(t_len, hq)](
        ws.part_acc,
        ws.part_ml,
        out,
        T=t_len,
        HQ=hq,
        HKV=ws.hkv,
        D=d,
        NS=eff_ns,
        NS_PAD=triton.next_power_of_2(eff_ns),
        BLOCK_R=ws.block_r,
        NRB=nrb,
        num_warps=4,
    )
    return out
