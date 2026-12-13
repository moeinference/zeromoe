"""CUDA Triton INT4 Group-64 Dense Linear Kernels (`M=1` Warp GEMV, `M=2..16` Batched GEMV, `M>=64` cuBLAS GEMM)."""

from __future__ import annotations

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

_PREFILL_GEMM_MIN_M = 64
_DENSE_DETERMINISTIC_FP32 = False


def set_dense_deterministic_fp32(enabled: bool = True) -> bool:
    """Force exact FP32 scalar GEMV (`M=1..16`) matching `M=1` summation order when `deterministic=True`."""
    global _DENSE_DETERMINISTIC_FP32
    prev = _DENSE_DETERMINISTIC_FP32
    _DENSE_DETERMINISTIC_FP32 = bool(enabled)
    return prev != _DENSE_DETERMINISTIC_FP32


def set_dense_deterministic(enabled: bool = True) -> bool:
    """Backwards-compatible alias for `set_dense_deterministic_fp32`."""
    return set_dense_deterministic_fp32(enabled)


def select_hot_gstep(num_groups: int) -> int:
    """Choose groups/step for Hot/Dense INT4 (`32 B/group` at `G=64`) so each row load spans 128 B (`4` groups)."""
    for cand in (4, 2):
        if num_groups % cand == 0:
            return cand
    return 1


if HAS_TRITON:

    @triton.jit
    def _dense_int4_g64_gemv_m1_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        zr_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """128B warp-coalesced `M=1` INT4 Group-64 GEMV for dense trunk & `lm_head` (`3.56x` less HBM traffic)."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = n_groups // GSTEP

        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            x_vec = tl.load(x_ptr + g0 * 64 + offs_x).to(tl.float32)
            x_w = tl.reshape(x_vec, (words_step, 8))
            x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)

            packed = tl.load(
                qw_ptr + offs_n[:, None] * k_words + (g0 * 8 + offs_w)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            dot_w = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
            for j in tl.static_range(8):
                x_j = tl.sum(x_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                dot_w += ((packed >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
            dot_g = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 8)), axis=2)

            col_g = (g0 + offs_gs)[None, :]
            sc = tl.load(sc_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(tl.float32)
            zp = tl.load(zr_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(dot_g * sc + zp * x_sum[None, :], axis=1)

        out_val = acc.to(tl.bfloat16) if USE_BF16 else acc.to(tl.float16)
        tl.store(out_ptr + offs_n, out_val, mask=mask_n)

    @triton.jit
    def _dense_int4_g64_gemv_det_fp32_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        zr_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Batch-invariant `(N, M)` FP32 scalar GEMV (`M=1..16`) running exact `M=1` reduction order per row."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = n_groups // GSTEP

        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)
        x_row_ptr = x_ptr + pid_m * K
        out_row_ptr = out_ptr + pid_m * N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            x_vec = tl.load(x_row_ptr + g0 * 64 + offs_x).to(tl.float32)
            x_w = tl.reshape(x_vec, (words_step, 8))
            x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)

            packed = tl.load(
                qw_ptr + offs_n[:, None] * k_words + (g0 * 8 + offs_w)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            dot_w = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
            for j in tl.static_range(8):
                x_j = tl.sum(x_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                dot_w += ((packed >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
            dot_g = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 8)), axis=2)

            col_g = (g0 + offs_gs)[None, :]
            sc = tl.load(sc_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(tl.float32)
            zp = tl.load(zr_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(dot_g * sc + zp * x_sum[None, :], axis=1)

        out_val = acc.to(tl.bfloat16) if USE_BF16 else acc.to(tl.float16)
        tl.store(out_row_ptr + offs_n, out_val, mask=mask_n)

    @triton.jit
    def _dense_int4_g64_gemv_multirow_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        zr_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        M_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """128B coalesced multi-row (`2 <= M <= 8`) INT4 Group-64 GEMV (1x weight read, 0 shared mem)."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_m = tl.arange(0, M_PAD)
        mask_m = offs_m < M_actual

        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = n_groups // GSTEP

        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            packed = tl.load(
                qw_ptr + offs_n[:, None] * k_words + (g0 * 8 + offs_w)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            col_g = (g0 + offs_gs)[None, :]
            sc = tl.load(sc_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(tl.float32)
            zp = tl.load(zr_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(tl.float32)
            for m in range(0, M_actual):
                x_vec = tl.load(x_ptr + m * K + g0 * 64 + offs_x).to(tl.float32)
                x_w = tl.reshape(x_vec, (words_step, 8))
                x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)
                dot_w = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
                for j in tl.static_range(8):
                    x_j = tl.sum(x_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                    dot_w += ((packed >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
                dot_g = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 8)), axis=2)
                v = tl.sum(dot_g * sc + zp * x_sum[None, :], axis=1)
                acc = tl.where((offs_m == m)[:, None], acc + v[None, :], acc)

        out_val = acc.to(tl.bfloat16) if USE_BF16 else acc.to(tl.float16)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out_val, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _dense_int4_g64_gemv_mb_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        zr_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Zero-Transpose 128B (`GSTEP=4`) Tensor-Core `4 <= M <= 16` INT4 Group-64 GEMV (1.78x faster on L4)."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_m = tl.arange(0, 16)
        mask_m = offs_m < M_actual

        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        BK: tl.constexpr = GSTEP * 64
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = K // BK

        offs_w = tl.arange(0, words_step)
        shifts4 = (tl.arange(0, 8) * 4)[None, None, :]

        acc = tl.zeros((BLOCK_N, 16), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            packed = tl.load(
                qw_ptr + offs_n[:, None] * k_words + (g0 * 8 + offs_w)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            q_all = tl.reshape(((packed[:, :, None] >> shifts4) & 0xF).to(COMPUTE_DT), (BLOCK_N, GSTEP, 64))
            for gs in tl.static_range(GSTEP):
                k_sub = (g0 + gs) * 64 + tl.arange(0, 64)
                x_sub = tl.load(
                    x_ptr + offs_m[None, :] * K + k_sub[:, None],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(COMPUTE_DT)
                x_sum = tl.sum(x_sub.to(tl.float32), axis=0)
                q_sub = tl.reshape(
                    tl.sum(
                        tl.where(tl.arange(0, GSTEP)[None, :, None] == gs, q_all.to(tl.float32), 0.0),
                        axis=1,
                    ),
                    (BLOCK_N, 64),
                ).to(COMPUTE_DT)
                dg = tl.dot(q_sub, x_sub)
                sc = tl.load(sc_ptr + offs_n * n_groups + (g0 + gs), mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(zr_ptr + offs_n * n_groups + (g0 + gs), mask=mask_n, other=0.0).to(tl.float32)
                acc += dg * sc[:, None] + zp[:, None] * x_sum[None, :]

        out_mn = tl.trans(acc).to(COMPUTE_DT)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out_mn, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _dense_int4_g64_tc_gemm_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        zr_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Zero-Transpose 128B (`GSTEP=4`) Tensor-Core INT4 Group-64 GEMM for `17 <= M < 64` (e.g. DFlash fused KV)."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M_actual
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        BK: tl.constexpr = GSTEP * 64
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = K // BK

        offs_w = tl.arange(0, words_step)
        shifts4 = (tl.arange(0, 8) * 4)[None, None, :]

        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            packed = tl.load(
                qw_ptr + offs_n[:, None] * k_words + (g0 * 8 + offs_w)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            q_all = tl.reshape(((packed[:, :, None] >> shifts4) & 0xF).to(COMPUTE_DT), (BLOCK_N, GSTEP, 64))
            for gs in tl.static_range(GSTEP):
                k_sub = (g0 + gs) * 64 + tl.arange(0, 64)
                x_sub = tl.load(
                    x_ptr + offs_m[None, :] * K + k_sub[:, None],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(COMPUTE_DT)
                x_sum = tl.sum(x_sub.to(tl.float32), axis=0)
                q_sub = tl.reshape(
                    tl.sum(
                        tl.where(tl.arange(0, GSTEP)[None, :, None] == gs, q_all.to(tl.float32), 0.0),
                        axis=1,
                    ),
                    (BLOCK_N, 64),
                ).to(COMPUTE_DT)
                dg = tl.dot(q_sub, x_sub)
                sc = tl.load(sc_ptr + offs_n * n_groups + (g0 + gs), mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(zr_ptr + offs_n * n_groups + (g0 + gs), mask=mask_n, other=0.0).to(tl.float32)
                acc += dg * sc[:, None] + zp[:, None] * x_sum[None, :]

        out_tile = tl.trans(acc).to(COMPUTE_DT)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out_tile, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _dequant_int4_g64_kernel(
        qw_ptr, sc_ptr, zr_ptr, out_ptr, N, K: tl.constexpr, BLOCK_N: tl.constexpr, USE_BF16: tl.constexpr
    ) -> None:
        """INT4 g64 -> bf16/fp16 weight [N, K] (prefill path: dequantize once, then one cuBLAS GEMM)."""
        pid_n = tl.program_id(0)
        g = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        offs_w = tl.arange(0, 8)
        shifts4 = tl.arange(0, 8) * 4
        packed = tl.load(qw_ptr + offs_n[:, None] * k_words + (g * 8 + offs_w)[None, :], mask=mask_n[:, None], other=0)
        q = tl.reshape((packed[:, :, None] >> shifts4[None, None, :]) & 0xF, (BLOCK_N, 64)).to(tl.float32)
        sc = tl.load(sc_ptr + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
        zp = tl.load(zr_ptr + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
        w = q * sc[:, None] + zp[:, None]
        w = w.to(tl.bfloat16) if USE_BF16 else w.to(tl.float16)
        offs_k = g * 64 + tl.arange(0, 64)
        tl.store(out_ptr + offs_n[:, None].to(tl.int64) * K + offs_k[None, :], w, mask=mask_n[:, None])


def _dequant_int4_g64(qweight: Any, scales: Any, biases: Any, dtype: Any) -> Any:
    n_out = int(qweight.shape[0])
    k_dim = int(qweight.shape[1]) * 8
    w = torch.empty((n_out, k_dim), device=qweight.device, dtype=dtype)
    _dequant_int4_g64_kernel[(triton.cdiv(n_out, 64), k_dim // 64)](
        qweight, scales, biases, w, n_out, K=k_dim, BLOCK_N=64, USE_BF16=dtype == torch.bfloat16, num_warps=4
    )
    return w


def triton_int4_g64_matmul(
    x: Any,
    qweight: Any,
    scales: Any,
    biases: Any,
) -> Any:
    """Fast CUDA Triton INT4 Group-64 linear projection (`M=1` Warp-Coalesced GEMV + `M>=2` Tensor-Core GEMM)."""
    orig_shape = x.shape[:-1]
    k_dim = int(x.shape[-1])
    n_out = int(qweight.shape[0])
    x_2d = x.reshape(-1, k_dim).contiguous()
    m_tok = int(x_2d.shape[0])

    if not (HAS_TORCH and HAS_TRITON and x_2d.is_cuda):
        shifts = (torch.arange(8, device=x_2d.device, dtype=torch.int32) * 4).view(1, 1, 8)
        q_u = ((qweight.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF).reshape(n_out, k_dim // 64, 64)
        w = biases.to(torch.float32).unsqueeze(-1) + scales.to(torch.float32).unsqueeze(-1) * q_u.to(torch.float32)
        w_t = w.reshape(n_out, k_dim).T
        if 1 < m_tok <= 16 and _DENSE_DETERMINISTIC_FP32:
            out = torch.cat([x_2d[i : i + 1].to(torch.float32) @ w_t for i in range(m_tok)], dim=0)
        else:
            out = x_2d.to(torch.float32) @ w_t
        return out.to(x.dtype).reshape(*orig_shape, n_out)

    out = torch.empty((m_tok, n_out), device=x_2d.device, dtype=x_2d.dtype)
    use_bf16 = x_2d.dtype == torch.bfloat16

    if m_tok >= _PREFILL_GEMM_MIN_M:
        step_n = 32768
        if n_out > step_n:
            for n0 in range(0, n_out, step_n):
                n1 = min(n_out, n0 + step_n)
                w_chunk = _dequant_int4_g64(qweight[n0:n1], scales[n0:n1], biases[n0:n1], x_2d.dtype)
                out[:, n0:n1] = torch.matmul(x_2d, w_chunk.t())
                del w_chunk
        else:
            w = _dequant_int4_g64(qweight, scales, biases, x_2d.dtype)
            torch.matmul(x_2d, w.t(), out=out)
        return out.reshape(*orig_shape, n_out)

    if _DENSE_DETERMINISTIC_FP32 and 1 <= m_tok <= 16:
        gstep = select_hot_gstep(k_dim // 64)
        block_n = 8 if n_out <= 4096 else 16
        num_warps = 2 if block_n == 8 else 4
        _dense_int4_g64_gemv_det_fp32_kernel[(triton.cdiv(n_out, block_n), m_tok)](
            x_2d,
            qweight,
            scales,
            biases,
            out,
            N=n_out,
            K=k_dim,
            BLOCK_N=block_n,
            GSTEP=gstep,
            USE_BF16=use_bf16,
            num_warps=num_warps,
        )
        return out.reshape(*orig_shape, n_out)

    if m_tok == 1:
        gstep = select_hot_gstep(k_dim // 64)
        block_n = 8 if n_out <= 4096 else 16
        num_warps = 2 if block_n == 8 else 4
        _dense_int4_g64_gemv_m1_kernel[(triton.cdiv(n_out, block_n),)](
            x_2d,
            qweight,
            scales,
            biases,
            out,
            N=n_out,
            K=k_dim,
            BLOCK_N=block_n,
            GSTEP=gstep,
            USE_BF16=use_bf16,
            num_warps=num_warps,
        )
        return out.reshape(*orig_shape, n_out)

    if 2 <= m_tok <= 3:
        gstep = select_hot_gstep(k_dim // 64)
        m_pad = 2 if m_tok <= 2 else 4
        block_n = 8 if n_out <= 4096 else 16
        num_warps = 2 if block_n == 8 else 4
        _dense_int4_g64_gemv_multirow_kernel[(triton.cdiv(n_out, block_n),)](
            x_2d,
            qweight,
            scales,
            biases,
            out,
            m_tok,
            N=n_out,
            K=k_dim,
            M_PAD=m_pad,
            BLOCK_N=block_n,
            GSTEP=gstep,
            USE_BF16=use_bf16,
            num_warps=num_warps,
        )
        return out.reshape(*orig_shape, n_out)

    if 4 <= m_tok <= 16:
        gstep = select_hot_gstep(k_dim // 64)
        block_n = 32 if n_out >= 32 else 16
        _dense_int4_g64_gemv_mb_kernel[(triton.cdiv(n_out, block_n),)](
            x_2d,
            qweight,
            scales,
            biases,
            out,
            m_tok,
            N=n_out,
            K=k_dim,
            BLOCK_N=block_n,
            GSTEP=gstep,
            USE_BF16=use_bf16,
            num_warps=2,
        )
        return out.reshape(*orig_shape, n_out)

    gstep = select_hot_gstep(k_dim // 64)
    block_m = 16 if m_tok <= 16 else 32
    block_n = 32
    grid = (triton.cdiv(m_tok, block_m), triton.cdiv(n_out, block_n))
    _dense_int4_g64_tc_gemm_kernel[grid](
        x_2d,
        qweight,
        scales,
        biases,
        out,
        m_tok,
        N=n_out,
        K=k_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        GSTEP=gstep,
        USE_BF16=use_bf16,
        num_warps=4,
    )
    return out.reshape(*orig_shape, n_out)
