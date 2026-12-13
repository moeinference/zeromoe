"""Zero-dependency fused CUDA Triton decode/prefill operators for ZeroMoE.

Eliminates ~2,100 tiny PyTorch elementwise/reduction/copy kernel launches per decoded token on hybrid
GatedDeltaNet + GQA + MoE models (every op is 100% static-shape & CUDAGraph-safe):
1. `triton_rmsnorm` / `triton_residual_add_rmsnorm`
2. `triton_gdn_pre_scan` (fused depthwise conv1d + SiLU + Q/K L2-norm + KV-repeat + alpha/beta gates + conv_buf update)
3. `triton_gdn_out_norm_silu_gate` (fused per-head RMSNorm(y) * SiLU(z_gate))
4. `triton_gqa_qk_norm_rope_kv_write` (fused Q/K RMSNorm + partial RoPE + in-place static KV write)
5. `triton_gqa_sigmoid_gate` (fused out * sigmoid(gate))
6. `triton_router_softmax_topk` (single-CTA fused softmax + top-k + renormalize for E <= 512)
7. `triton_swiglu_mul` / `triton_shared_gate_add` (fused SharedExpert SwiGLU & sigmoid-gated residual add)
"""

from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    HAS_FUSED_TRITON = torch is not None
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False


if HAS_FUSED_TRITON:

    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        var = tl.sum(x * x, axis=0) / D
        inv = tl.rsqrt(var + eps)
        normed = (x * inv).to(tl.bfloat16) if USE_BF16 else (x * inv).to(tl.float16)
        tl.store(out_ptr + row * D + offs, normed * w, mask=mask)

    @triton.jit
    def _residual_add_rmsnorm_kernel(
        h_ptr,
        sub_ptr,
        w_ptr,
        h_out_ptr,
        norm_out_ptr,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        h = tl.load(h_ptr + row * D + offs, mask=mask, other=0.0)
        sub = tl.load(sub_ptr + row * D + offs, mask=mask, other=0.0)
        h_new = h + sub
        tl.store(h_out_ptr + row * D + offs, h_new, mask=mask)
        xf = h_new.to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        inv = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
        normed = (xf * inv).to(tl.bfloat16) if USE_BF16 else (xf * inv).to(tl.float16)
        tl.store(norm_out_ptr + row * D + offs, normed * w, mask=mask)

    @triton.jit
    def _gdn_pre_scan_kernel(
        proj_ptr,  # [T, PROJ_DIM]
        cb_ptr,  # [CONV_K - 1, QKV_DIM]
        cw_ptr,  # [CONV_K, QKV_DIM] (transposed conv_w contiguous)
        dt_bias_ptr,  # [H] f32
        neg_exp_a_ptr,  # [H] f32
        q_out_ptr,  # [T, H, DK] f32
        k_out_ptr,  # [T, H, DK] f32
        v_out_ptr,  # [T, H, DV] f32
        alpha_out_ptr,  # [T, H] f32
        beta_out_ptr,  # [T, H] f32
        tree_conv_src_ptr,  # int32 [T, CONV_K] (optional, used if IS_TREE)
        inv_sqrt_dk,
        PROJ_DIM: tl.constexpr,
        QKV_DIM: tl.constexpr,
        Z_DIM: tl.constexpr,
        K_TOTAL: tl.constexpr,
        H: tl.constexpr,
        KV_REP: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        CONV_K: tl.constexpr,
        IS_TREE: tl.constexpr,
    ) -> None:
        """Fuses conv1d + SiLU + Q/K L2-norm + KV-repeat + alpha/beta gates for one `(t, h)` in 1 CTA."""
        t = tl.program_id(0)
        h = tl.program_id(1)
        kh = h // KV_REP
        k_m1: tl.constexpr = CONV_K - 1

        offs_dk = tl.arange(0, DK)
        offs_dv = tl.arange(0, DV)
        q_col = kh * DK + offs_dk
        k_col = K_TOTAL + kh * DK + offs_dk
        v_col = 2 * K_TOTAL + h * DV + offs_dv

        q_acc = tl.zeros((DK,), dtype=tl.float32)
        k_acc = tl.zeros((DK,), dtype=tl.float32)
        v_acc = tl.zeros((DV,), dtype=tl.float32)

        for tap in tl.static_range(CONV_K):
            wq = tl.load(cw_ptr + tap * QKV_DIM + q_col).to(tl.float32)
            wk = tl.load(cw_ptr + tap * QKV_DIM + k_col).to(tl.float32)
            wv = tl.load(cw_ptr + tap * QKV_DIM + v_col).to(tl.float32)
            if IS_TREE:
                s_val = tl.load(tree_conv_src_ptr + t * CONV_K + tap)
                if s_val < 0:
                    cb_row = k_m1 + s_val
                    xq = tl.load(cb_ptr + cb_row * QKV_DIM + q_col).to(tl.float32)
                    xk = tl.load(cb_ptr + cb_row * QKV_DIM + k_col).to(tl.float32)
                    xv = tl.load(cb_ptr + cb_row * QKV_DIM + v_col).to(tl.float32)
                else:
                    xq = tl.load(proj_ptr + s_val * PROJ_DIM + q_col).to(tl.float32)
                    xk = tl.load(proj_ptr + s_val * PROJ_DIM + k_col).to(tl.float32)
                    xv = tl.load(proj_ptr + s_val * PROJ_DIM + v_col).to(tl.float32)
            else:
                src_idx = t + tap  # index into [conv_buf (0..k_m1-1); proj (k_m1..k_m1+T-1)]
                if src_idx < k_m1:
                    xq = tl.load(cb_ptr + src_idx * QKV_DIM + q_col).to(tl.float32)
                    xk = tl.load(cb_ptr + src_idx * QKV_DIM + k_col).to(tl.float32)
                    xv = tl.load(cb_ptr + src_idx * QKV_DIM + v_col).to(tl.float32)
                else:
                    pt = src_idx - k_m1
                    xq = tl.load(proj_ptr + pt * PROJ_DIM + q_col).to(tl.float32)
                    xk = tl.load(proj_ptr + pt * PROJ_DIM + k_col).to(tl.float32)
                    xv = tl.load(proj_ptr + pt * PROJ_DIM + v_col).to(tl.float32)
            q_acc += xq * wq
            k_acc += xk * wk
            v_acc += xv * wv

        q_act = q_acc * tl.sigmoid(q_acc)
        k_act = k_acc * tl.sigmoid(k_acc)
        v_act = v_acc * tl.sigmoid(v_acc)

        q_norm = q_act * tl.rsqrt(tl.sum(q_act * q_act, axis=0) + 1e-6) * inv_sqrt_dk
        k_norm = k_act * tl.rsqrt(tl.sum(k_act * k_act, axis=0) + 1e-6)

        tl.store(q_out_ptr + (t * H + h) * DK + offs_dk, q_norm)
        tl.store(k_out_ptr + (t * H + h) * DK + offs_dk, k_norm)
        tl.store(v_out_ptr + (t * H + h) * DV + offs_dv, v_act)

        a_raw = tl.load(proj_ptr + t * PROJ_DIM + QKV_DIM + Z_DIM + h).to(tl.float32)
        b_raw = tl.load(proj_ptr + t * PROJ_DIM + QKV_DIM + Z_DIM + H + h).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + h)
        neg_ea = tl.load(neg_exp_a_ptr + h)
        # Numerically stable softplus(x) = max(x, 0) + log(1 + exp(-|x|))
        x_sp = a_raw + dt_b
        sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
        alpha = tl.exp(neg_ea * sp)
        beta = tl.sigmoid(b_raw)
        tl.store(alpha_out_ptr + t * H + h, alpha)
        tl.store(beta_out_ptr + t * H + h, beta)

    @triton.jit
    def _gdn_conv_buf_update_kernel(
        proj_ptr,  # [T, PROJ_DIM]
        cb_ptr,  # [K_M1, QKV_DIM] (updated in-place!)
        ring_ptr,  # [CAP + 1, K_M1, QKV_DIM] (optional, used if SAVE_RING)
        tree_conv_src_ptr,  # int32 [T, K_M1 + 1] (optional, used if IS_TREE)
        T,
        PROJ_DIM: tl.constexpr,
        QKV_DIM: tl.constexpr,
        K_M1: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SAVE_RING: tl.constexpr,
        IS_TREE: tl.constexpr,
    ) -> None:
        """Shifts `conv_buf` in-place (and fills speculative `ring_conv[1..T]` if `SAVE_RING`) in 1 kernel."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < QKV_DIM

        # Load the K_M1 tail rows into registers before overwriting cb_ptr in-place!
        # Supports K_M1 == 3 (conv_kernel == 4, Qwen3.6/3.8/4 standard).
        old0 = tl.load(cb_ptr + 0 * QKV_DIM + offs, mask=mask, other=0.0)
        old1 = tl.load(cb_ptr + 1 * QKV_DIM + offs, mask=mask, other=0.0)
        old2 = tl.load(cb_ptr + 2 * QKV_DIM + offs, mask=mask, other=0.0)

        if SAVE_RING:
            for step in range(0, T):
                for r in tl.static_range(3):
                    if IS_TREE:
                        s_val = tl.load(tree_conv_src_ptr + step * 4 + (r + 1))
                        if s_val == -3:
                            v = old0
                        elif s_val == -2:
                            v = old1
                        elif s_val == -1:
                            v = old2
                        else:
                            v = tl.load(proj_ptr + s_val * PROJ_DIM + offs, mask=mask, other=0.0)
                    else:
                        src = step + 1 + r
                        if src == 1:
                            v = old1
                        elif src == 2:
                            v = old2
                        else:
                            v = tl.load(proj_ptr + (src - 3) * PROJ_DIM + offs, mask=mask, other=0.0)
                    tl.store(ring_ptr + ((step + 1) * 3 + r) * QKV_DIM + offs, v, mask=mask)

        # Final conv_buf holds last node's post-conv state (for linear: padded[T : T + 3])
        if not IS_TREE:
            for r in tl.static_range(3):
                src = T + r
                if src == 1:
                    v = old1
                elif src == 2:
                    v = old2
                else:
                    v = tl.load(proj_ptr + (src - 3) * PROJ_DIM + offs, mask=mask, other=0.0)
                tl.store(cb_ptr + r * QKV_DIM + offs, v, mask=mask)

    @triton.jit
    def _gdn_out_norm_silu_kernel(
        y_ptr,  # [T, H, DV] f32
        proj_ptr,  # [T, PROJ_DIM] (z_gate lives at offset QKV_DIM)
        w_ptr,  # [DV]
        out_ptr,  # [T, H * DV]
        eps,
        PROJ_DIM: tl.constexpr,
        QKV_DIM: tl.constexpr,
        H: tl.constexpr,
        DV: tl.constexpr,
        USE_BF16: tl.constexpr,
        USE_SIGMOID: tl.constexpr = False,
    ) -> None:
        t = tl.program_id(0)
        h = tl.program_id(1)
        offs = tl.arange(0, DV)
        y = tl.load(y_ptr + (t * H + h) * DV + offs).to(tl.float32)
        z = tl.load(proj_ptr + t * PROJ_DIM + QKV_DIM + h * DV + offs).to(tl.float32)
        w = tl.load(w_ptr + offs).to(tl.float32)
        inv = tl.rsqrt(tl.sum(y * y, axis=0) / DV + eps)
        y_norm = y * inv * w
        z_act = tl.sigmoid(z) if USE_SIGMOID else (z * tl.sigmoid(z))
        res = y_norm * z_act
        res_out = res.to(tl.bfloat16) if USE_BF16 else res.to(tl.float16)
        tl.store(out_ptr + t * (H * DV) + h * DV + offs, res_out)

    @triton.jit
    def _hc_rmsnorm_kernel(
        hyper_ptr,  # [S, C, H]
        w_ptr,  # [C, H]
        out_ptr,  # [S, C, H]
        eps,
        C: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        s = tl.program_id(0)
        c = tl.program_id(1)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        base = (s * C + c) * H
        x = tl.load(hyper_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c * H + offs, mask=mask, other=0.0)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        normed = (x * inv).to(tl.bfloat16) if USE_BF16 else (x * inv).to(tl.float16)
        tl.store(out_ptr + base + offs, normed * w, mask=mask)

    @triton.jit
    def _hc_silu_inj_kernel(
        di_ptr,  # [S, R + C]
        low_ptr,  # [S, R]
        inj_ptr,  # [S, C]
        R: tl.constexpr,
        C: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        s = tl.program_id(0)
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < R
        base = s * (R + C)
        x = tl.load(di_ptr + base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(x)
        y_out = y.to(tl.bfloat16) if USE_BF16 else y.to(tl.float16)
        tl.store(low_ptr + s * R + offs_r, y_out, mask=mask_r)

        offs_c = tl.arange(0, 8)
        mask_c = offs_c < C
        xc = tl.load(di_ptr + base + R + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        yc = 2.0 * tl.sigmoid(xc)
        yc_out = yc.to(tl.bfloat16) if USE_BF16 else yc.to(tl.float16)
        tl.store(inj_ptr + s * C + offs_c, yc_out, mask=mask_c)

    @triton.jit
    def _hc_mix_mean_kernel(
        mix_ptr,  # [S, C, H]
        norm_ptr,  # [S, C, H]
        out_ptr,  # [S, H]
        C: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        s = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for ci in tl.static_range(C):
            base = (s * C + ci) * H
            m = tl.load(mix_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            n = tl.load(norm_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sigmoid(m) * n
        res = acc * (1.0 / C)
        res_out = res.to(tl.bfloat16) if USE_BF16 else res.to(tl.float16)
        tl.store(out_ptr + s * H + offs, res_out, mask=mask)

    @triton.jit
    def _hc_apply_kernel(
        hyper_ptr,  # [S, C, H]
        blk_ptr,  # [S, H]
        inj_ptr,  # [S, C]
        out_ptr,  # [S, C, H]
        C: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        s = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        b = tl.load(blk_ptr + s * H + offs, mask=mask, other=0.0).to(tl.float32)
        for ci in tl.static_range(C):
            base = (s * C + ci) * H
            h = tl.load(hyper_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(inj_ptr + s * C + ci).to(tl.float32)
            y = h + g * b
            y_out = y.to(tl.bfloat16) if USE_BF16 else y.to(tl.float16)
            tl.store(out_ptr + base + offs, y_out, mask=mask)

    @triton.jit
    def _hc_apply_and_rmsnorm_kernel(
        hyper_ptr,  # [S, C, H]
        blk_ptr,  # [S, H]
        inj_ptr,  # [S, C]
        next_w_ptr,  # [C, H]
        hyper_out_ptr,  # [S, C, H]
        norm_out_ptr,  # [S, C, H]
        next_eps,
        C: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """mHC (arXiv:2512.24880): fuse `hc_apply` + `next_gr.hc_rmsnorm` in 1 kernel (`-50%` `[S, 4, H]` HBM I/O)."""
        s = tl.program_id(0)
        c = tl.program_id(1)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        base = (s * C + c) * H
        b = tl.load(blk_ptr + s * H + offs, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(hyper_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(inj_ptr + s * C + c).to(tl.float32)
        y_dt = (h + g * b).to(tl.bfloat16) if USE_BF16 else (h + g * b).to(tl.float16)
        tl.store(hyper_out_ptr + base + offs, y_dt, mask=mask)
        yf = y_dt.to(tl.float32)
        inv = tl.rsqrt(tl.sum(yf * yf, axis=0) / H + next_eps)
        nw = tl.load(next_w_ptr + c * H + offs, mask=mask, other=0.0)
        normed = (yf * inv).to(tl.bfloat16) if USE_BF16 else (yf * inv).to(tl.float16)
        tl.store(norm_out_ptr + base + offs, normed * nw, mask=mask)

    @triton.jit
    def _hc_slot_sum_apply_and_rmsnorm_kernel(
        hyper_ptr,  # [S, C, H]
        slot_ptr,  # [S * TOP_K, H] f32
        shared_ptr,  # [S, H] (used if HAS_SHARED)
        sh_gate_ptr,  # [S, 1] (used if HAS_SH_GATE)
        inj_ptr,  # [S, C]
        next_w_ptr,  # [C, H]
        hyper_out_ptr,  # [S, C, H]
        norm_out_ptr,  # [S, C, H]
        next_eps,
        C: tl.constexpr,
        H: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_SH_GATE: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Fuses `top_k` MoE slot-sum + gated SharedExpert + 4-stream `hc_apply` + `next_gr.hc_rmsnorm` in 1 kernel."""
        s = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        b_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        slot_base = s * TOP_K
        for k_i in tl.static_range(TOP_K):
            b_acc += tl.load(slot_ptr + (slot_base + k_i) * H + offs, mask=mask, other=0.0).to(tl.float32)
        b_cast = b_acc.to(tl.bfloat16) if USE_BF16 else b_acc.to(tl.float16)
        b = b_cast.to(tl.float32)
        if HAS_SHARED:
            sh = tl.load(shared_ptr + s * H + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SH_GATE:
                sg = tl.sigmoid(tl.load(sh_gate_ptr + s).to(tl.float32))
                sh = sh * sg
            b_tot = (b + sh).to(tl.bfloat16) if USE_BF16 else (b + sh).to(tl.float16)
            b = b_tot.to(tl.float32)
        for ci in tl.static_range(C):
            base = (s * C + ci) * H
            h = tl.load(hyper_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(inj_ptr + s * C + ci).to(tl.float32)
            y_dt = (h + g * b).to(tl.bfloat16) if USE_BF16 else (h + g * b).to(tl.float16)
            tl.store(hyper_out_ptr + base + offs, y_dt, mask=mask)
            yf = y_dt.to(tl.float32)
            inv = tl.rsqrt(tl.sum(yf * yf, axis=0) / H + next_eps)
            nw = tl.load(next_w_ptr + ci * H + offs, mask=mask, other=0.0)
            normed = (yf * inv).to(tl.bfloat16) if USE_BF16 else (yf * inv).to(tl.float16)
            tl.store(norm_out_ptr + base + offs, normed * nw, mask=mask)

    @triton.jit
    def _hc_slot_sum_apply_kernel(
        hyper_ptr,  # [S, C, H]
        slot_ptr,  # [S * TOP_K, H] f32
        shared_ptr,  # [S, H] (used if HAS_SHARED)
        sh_gate_ptr,  # [S, 1] (used if HAS_SH_GATE)
        inj_ptr,  # [S, C]
        out_ptr,  # [S, C, H]
        C: tl.constexpr,
        H: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_SH_GATE: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Fuses fixed-order `top_k` MoE slot-sum + gated SharedExpert + 4-stream `hc_apply` in 1 kernel."""
        s = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        b_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        slot_base = s * TOP_K
        for k_i in tl.static_range(TOP_K):
            b_acc += tl.load(slot_ptr + (slot_base + k_i) * H + offs, mask=mask, other=0.0).to(tl.float32)
        b_cast = b_acc.to(tl.bfloat16) if USE_BF16 else b_acc.to(tl.float16)
        b = b_cast.to(tl.float32)
        if HAS_SHARED:
            sh = tl.load(shared_ptr + s * H + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SH_GATE:
                sg = tl.sigmoid(tl.load(sh_gate_ptr + s).to(tl.float32))
                sh = sh * sg
            b_tot = (b + sh).to(tl.bfloat16) if USE_BF16 else (b + sh).to(tl.float16)
            b = b_tot.to(tl.float32)
        for ci in tl.static_range(C):
            base = (s * C + ci) * H
            h = tl.load(hyper_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(inj_ptr + s * C + ci).to(tl.float32)
            y = h + g * b
            y_out = y.to(tl.bfloat16) if USE_BF16 else y.to(tl.float16)
            tl.store(out_ptr + base + offs, y_out, mask=mask)

    @triton.jit
    def _residual_slot_sum_rmsnorm_kernel(
        h_ptr,  # [S, D]
        slot_ptr,  # [S * TOP_K, D] f32
        shared_ptr,  # [S, D] (used if HAS_SHARED)
        sh_gate_ptr,  # [S, 1] (used if HAS_SH_GATE)
        w_ptr,  # [D]
        h_out_ptr,  # [S, D]
        n_out_ptr,  # [S, D]
        eps,
        D: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_SH_GATE: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Fuses fixed-order `top_k` MoE slot-sum + gated SharedExpert + residual add + RMSNorm in 1 kernel."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        b_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        slot_base = row * TOP_K
        for k_i in tl.static_range(TOP_K):
            b_acc += tl.load(slot_ptr + (slot_base + k_i) * D + offs, mask=mask, other=0.0).to(tl.float32)
        b_cast = b_acc.to(tl.bfloat16) if USE_BF16 else b_acc.to(tl.float16)
        b = b_cast.to(tl.float32)
        if HAS_SHARED:
            sh = tl.load(shared_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SH_GATE:
                sg = tl.sigmoid(tl.load(sh_gate_ptr + row).to(tl.float32))
                sh = sh * sg
            b_tot = (b + sh).to(tl.bfloat16) if USE_BF16 else (b + sh).to(tl.float16)
            b = b_tot.to(tl.float32)
        hv = tl.load(h_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        y_dt = (hv + b).to(tl.bfloat16) if USE_BF16 else (hv + b).to(tl.float16)
        tl.store(h_out_ptr + row * D + offs, y_dt, mask=mask)
        yf = y_dt.to(tl.float32)
        inv = tl.rsqrt(tl.sum(yf * yf, axis=0) / D + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        normed = (yf * inv).to(tl.bfloat16) if USE_BF16 else (yf * inv).to(tl.float16)
        tl.store(n_out_ptr + row * D + offs, normed * w, mask=mask)

    @triton.jit
    def _batch_invariant_fp_gemv_kernel(
        x_ptr,  # [M_actual, K]
        w_nk_ptr,  # [N, K] row-major contiguous
        out_ptr,  # [M_actual, N]
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Batch-invariant 1-read FP16/BF16 linear (`1 <= M <= 16`, 0 cuBLAS split-K, 0.0 ULP M=1 vs M>1 drift)."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_k = tl.arange(0, BLOCK_K)
        offs_m = tl.arange(0, 16)

        acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            cols = k0 + offs_k
            mask_k = cols < K
            w_tile = tl.load(
                w_nk_ptr + offs_n[:, None] * K + cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            for m in range(0, M_actual):
                x_vec = tl.load(x_ptr + m * K + cols, mask=mask_k, other=0.0).to(tl.float32)
                v = tl.sum(w_tile * x_vec[None, :], axis=1)
                acc = tl.where((offs_m == m)[:, None], acc + v[None, :], acc)

        mask_m = offs_m < M_actual
        out_val = acc.to(tl.bfloat16) if USE_BF16 else acc.to(tl.float16)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out_val, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _gqa_qk_norm_rope_kv_write_kernel(
        q_raw_ptr,  # [T, Hq * (2*D if HAS_GATE else D)]
        k_raw_ptr,  # [T, Hkv * D]
        v_raw_ptr,  # [T, Hkv * D]
        q_norm_w_ptr,  # [D] (or dummy if not HAS_QNORM)
        k_norm_w_ptr,  # [D] (or dummy if not HAS_KNORM)
        inv_freq_ptr,  # [HALF] f32
        kv_pos_ptr,  # int64 [1] (start pos before adding T)
        q_out_ptr,  # [T, Hq, D]
        gate_out_ptr,  # [T, Hq, D] (optional if HAS_GATE)
        k_cache_ptr,  # [CAP, Hkv, D]
        v_cache_ptr,  # [CAP, Hkv, D]
        tree_depth_ptr,  # int32 [T] (optional, used if IS_TREE)
        eps,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        HAS_GATE: tl.constexpr,
        HAS_QNORM: tl.constexpr,
        HAS_KNORM: tl.constexpr,
        USE_BF16: tl.constexpr,
        IS_TREE: tl.constexpr,
    ) -> None:
        """Fuses Q/gate split + Q/K RMSNorm + partial RoPE + in-place static KV cache write."""
        t = tl.program_id(0)
        head = tl.program_id(1)
        base_pos = tl.load(kv_pos_ptr).to(tl.int64)
        kv_slot = base_pos + t
        rope_pos = (base_pos + tl.load(tree_depth_ptr + t).to(tl.int64)) if IS_TREE else kv_slot
        offs_h = tl.arange(0, HALF)
        angles = rope_pos.to(tl.float32) * tl.load(inv_freq_ptr + offs_h)
        cos = tl.cos(angles)
        sin = tl.sin(angles)

        offs_d = tl.arange(0, D)
        tail_mask = offs_d >= (2 * HALF)
        if head < HQ:
            stride_q = HQ * (2 * D if HAS_GATE else D)
            base_q = t * stride_q + head * (2 * D if HAS_GATE else D)
            qv = tl.load(q_raw_ptr + base_q + offs_d).to(tl.float32)
            if HAS_GATE:
                gv = tl.load(q_raw_ptr + base_q + D + offs_d)
                tl.store(gate_out_ptr + (t * HQ + head) * D + offs_d, gv)
            inv = 1.0
            if HAS_QNORM:
                qw = tl.load(q_norm_w_ptr + offs_d).to(tl.float32)
                inv = tl.rsqrt(tl.sum(qv * qv, axis=0) / D + eps)
                qv_tail = qv * inv * qw
            else:
                qv_tail = qv
            q_out_base = (t * HQ + head) * D
            if 2 * HALF < D:
                q_tail_c = qv_tail.to(tl.bfloat16) if USE_BF16 else qv_tail.to(tl.float16)
                tl.store(q_out_ptr + q_out_base + offs_d, q_tail_c, mask=tail_mask)
            q1 = tl.load(q_raw_ptr + base_q + offs_h).to(tl.float32)
            q2 = tl.load(q_raw_ptr + base_q + HALF + offs_h).to(tl.float32)
            if HAS_QNORM:
                qw1 = tl.load(q_norm_w_ptr + offs_h).to(tl.float32)
                qw2 = tl.load(q_norm_w_ptr + HALF + offs_h).to(tl.float32)
                q1 = q1 * inv * qw1
                q2 = q2 * inv * qw2
            r1 = q1 * cos - q2 * sin
            r2 = q2 * cos + q1 * sin
            tl.store(q_out_ptr + q_out_base + offs_h, r1.to(tl.bfloat16) if USE_BF16 else r1.to(tl.float16))
            tl.store(q_out_ptr + q_out_base + HALF + offs_h, r2.to(tl.bfloat16) if USE_BF16 else r2.to(tl.float16))
        else:
            hkv = head - HQ
            base_kv = (t * HKV + hkv) * D
            kv = tl.load(k_raw_ptr + base_kv + offs_d).to(tl.float32)
            vv = tl.load(v_raw_ptr + base_kv + offs_d)
            inv = 1.0
            if HAS_KNORM:
                kw = tl.load(k_norm_w_ptr + offs_d).to(tl.float32)
                inv = tl.rsqrt(tl.sum(kv * kv, axis=0) / D + eps)
                kv_tail = kv * inv * kw
            else:
                kv_tail = kv
            dst_base = (kv_slot * HKV + hkv) * D
            tl.store(v_cache_ptr + dst_base + offs_d, vv)
            if 2 * HALF < D:
                k_tail_c = kv_tail.to(tl.bfloat16) if USE_BF16 else kv_tail.to(tl.float16)
                tl.store(k_cache_ptr + dst_base + offs_d, k_tail_c, mask=tail_mask)
            k1 = tl.load(k_raw_ptr + base_kv + offs_h).to(tl.float32)
            k2 = tl.load(k_raw_ptr + base_kv + HALF + offs_h).to(tl.float32)
            if HAS_KNORM:
                kw1 = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
                kw2 = tl.load(k_norm_w_ptr + HALF + offs_h).to(tl.float32)
                k1 = k1 * inv * kw1
                k2 = k2 * inv * kw2
            rk1 = k1 * cos - k2 * sin
            rk2 = k2 * cos + k1 * sin
            tl.store(k_cache_ptr + dst_base + offs_h, rk1.to(tl.bfloat16) if USE_BF16 else rk1.to(tl.float16))
            tl.store(k_cache_ptr + dst_base + HALF + offs_h, rk2.to(tl.bfloat16) if USE_BF16 else rk2.to(tl.float16))

    @triton.jit
    def _gqa_sigmoid_gate_kernel(
        out_ptr,
        gate_ptr,
        res_ptr,
        N_TOTAL,
        BLOCK: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_TOTAL
        o = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = o * tl.sigmoid(g)
        tl.store(res_ptr + offs, y.to(tl.bfloat16) if USE_BF16 else y.to(tl.float16), mask=mask)

    @triton.jit
    def _swiglu_mul_kernel(
        gu_ptr,  # [M, 2 * INTER]
        act_ptr,  # [M, INTER]
        INTER: tl.constexpr,
        BLOCK: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs = pid_n * BLOCK + tl.arange(0, BLOCK)
        mask = offs < INTER
        base = row * (2 * INTER)
        g = tl.load(gu_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        act = g * tl.sigmoid(g) * u
        if not USE_BF16:
            act = tl.minimum(tl.maximum(act, -65000.0), 65000.0)
        tl.store(act_ptr + row * INTER + offs, act.to(tl.bfloat16) if USE_BF16 else act.to(tl.float16), mask=mask)

    @triton.jit
    def _shared_gate_add_kernel(
        routed_ptr,  # [M, H]
        shared_ptr,  # [M, H]
        gate_ptr,  # [M, 1]
        out_ptr,  # [M, H]
        H: tl.constexpr,
        BLOCK: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs = pid_n * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H
        r = tl.load(routed_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(shared_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.sigmoid(tl.load(gate_ptr + row).to(tl.float32))
        y = r + s * g
        tl.store(out_ptr + row * H + offs, y.to(tl.bfloat16) if USE_BF16 else y.to(tl.float16), mask=mask)

    @triton.jit
    def _router_softmax_topk_kernel(
        logits_ptr,  # [M, E]
        ids_out_ptr,  # [M, TOP_K] int32
        w_out_ptr,  # [M, TOP_K] dtype
        routed_scale,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
        TOP_K: tl.constexpr,
        RENORM: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Single-CTA fused softmax + top-k + optional renormalize for E <= 512 (~0.3 us vs 6 PyTorch kernels)."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        lg = tl.load(logits_ptr + row * E + offs, mask=mask, other=float("-inf")).to(tl.float32)
        lg = lg - tl.max(lg, axis=0)
        ex = tl.where(mask, tl.exp(lg), 0.0)
        probs = ex / tl.sum(ex, axis=0)

        work = tl.where(mask, probs, -1.0)
        w_sum = 0.0
        for k in tl.static_range(TOP_K):
            idx = tl.argmax(work, axis=0)
            val = tl.max(work, axis=0)
            tl.store(ids_out_ptr + row * TOP_K + k, idx.to(tl.int32))
            tl.store(w_out_ptr + row * TOP_K + k, val.to(tl.bfloat16) if USE_BF16 else val.to(tl.float16))
            w_sum += val
            work = tl.where(offs == idx, -1.0, work)

        if RENORM or (routed_scale != 1.0):
            tl.debug_barrier()
            inv = (routed_scale / (w_sum + 1e-9)) if RENORM else routed_scale
            offs_k = tl.arange(0, 16)
            mk = offs_k < TOP_K
            wk = tl.load(w_out_ptr + row * TOP_K + offs_k, mask=mk, other=0.0).to(tl.float32) * inv
            tl.store(w_out_ptr + row * TOP_K + offs_k, wk.to(tl.bfloat16) if USE_BF16 else wk.to(tl.float16), mask=mk)

    @triton.jit
    def _ple_gate_and_norm_kernel(
        keys_ptr,  # [S, C, H]
        hyper_ptr,  # [S, C, H]
        val_ptr,  # [S, H]
        nk_w_ptr,  # [C, H]
        nq_w_ptr,  # [C, H]
        nc_w_ptr,  # [C, H]
        gated_out_ptr,  # [S, C, H]
        norm_c_out_ptr,  # [S, C * H]
        eps,
        inv_sqrt_h,
        C: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Batch-invariant 1-launch PLE key/query RMSNorm + shaped-sqrt gate + conv RMSNorm (`0.0` M=1 vs M=5 diff)."""
        s_idx = tl.program_id(0)
        c_idx = tl.program_id(1)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        sc_base = (s_idx * C + c_idx) * H
        c_base = c_idx * H
        v_base = s_idx * H

        kf = tl.load(keys_ptr + sc_base + offs, mask=mask, other=0.0).to(tl.float32)
        qf = tl.load(hyper_ptr + sc_base + offs, mask=mask, other=0.0).to(tl.float32)
        vf = tl.load(val_ptr + v_base + offs, mask=mask, other=0.0).to(tl.float32)
        nkw = tl.load(nk_w_ptr + c_base + offs, mask=mask, other=0.0).to(tl.float32)
        nqw = tl.load(nq_w_ptr + c_base + offs, mask=mask, other=0.0).to(tl.float32)
        ncw = tl.load(nc_w_ptr + c_base + offs, mask=mask, other=0.0)

        kn = kf * tl.rsqrt(tl.sum(kf * kf, axis=0) / H + eps) * nkw
        qn = qf * tl.rsqrt(tl.sum(qf * qf, axis=0) / H + eps) * nqw
        dot = tl.sum(kn * qn, axis=0) * inv_sqrt_h
        mag = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
        shaped = tl.where(dot < 0.0, -mag, mag)
        g = tl.sigmoid(shaped)

        gated_raw = g * vf
        gated_cast = gated_raw.to(tl.bfloat16) if USE_BF16 else gated_raw.to(tl.float16)
        tl.store(gated_out_ptr + sc_base + offs, gated_cast, mask=mask)

        gf = gated_cast.to(tl.float32)
        gf_norm = gf * tl.rsqrt(tl.sum(gf * gf, axis=0) / H + eps)
        gf_cast = gf_norm.to(tl.bfloat16) if USE_BF16 else gf_norm.to(tl.float16)
        tl.store(norm_c_out_ptr + sc_base + offs, gf_cast * ncw, mask=mask)

    @triton.jit
    def _hc_stream_rmsnorm_kernel(
        hyper_ptr,  # [S, C, H]
        w_ptr,  # [C, H]
        norm_out_ptr,  # [S, C, H]
        eps,
        C: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DTYPE_MODE: tl.constexpr,
    ) -> None:
        s = tl.program_id(0)
        ci = tl.program_id(1)
        out_dt: tl.constexpr = tl.float32 if DTYPE_MODE == 2 else (tl.bfloat16 if DTYPE_MODE == 1 else tl.float16)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        sc_off = (s * C + ci) * H + offs
        hv = tl.load(hyper_ptr + sc_off, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + ci * H + offs, mask=mask, other=0.0).to(out_dt)
        inv_r = tl.rsqrt(tl.sum(hv * hv, axis=0) / H + eps)
        norm_dt = (hv * inv_r).to(out_dt) * wv
        tl.store(norm_out_ptr + sc_off, norm_dt, mask=mask)

    @triton.jit
    def _hc_down_silu_inj_kernel(
        norm_ptr,  # [S, K_TOT]
        down_nk_ptr,  # [OUT_ROWS, K_TOT]
        low_out_ptr,  # [S, R]
        inj_out_ptr,  # [S, C]
        K_TOT: tl.constexpr,
        R: tl.constexpr,
        C: tl.constexpr,
        OUT_ROWS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_INJ: tl.constexpr,
        DTYPE_MODE: tl.constexpr,
    ) -> None:
        """Multi-CTA batch-invariant HC down-projection + SiLU + post-inj gate (`0.0` M=1 vs M=16 diff)."""
        s = tl.program_id(0)
        pid_m = tl.program_id(1)
        out_dt: tl.constexpr = tl.float32 if DTYPE_MODE == 2 else (tl.bfloat16 if DTYPE_MODE == 1 else tl.float16)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < OUT_ROWS
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        x_base = s * K_TOT
        for k0 in range(0, K_TOT, BLOCK_K):
            cols = k0 + offs_k
            mk = cols < K_TOT
            xk = tl.load(norm_ptr + x_base + cols, mask=mk, other=0.0).to(tl.float32)
            wk = tl.load(
                down_nk_ptr + offs_m[:, None] * K_TOT + cols[None, :],
                mask=mask_m[:, None] & mk[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(wk * xk[None, :], axis=1)

        acc_q = acc.to(out_dt).to(tl.float32)
        is_r = offs_m < R
        low_v = (acc_q * tl.sigmoid(acc_q)).to(out_dt)
        tl.store(low_out_ptr + s * R + offs_m, low_v, mask=is_r & mask_m)
        if HAS_INJ:
            is_c = (offs_m >= R) & mask_m
            inj_v = (2.0 * tl.sigmoid(acc_q)).to(out_dt)
            tl.store(inj_out_ptr + s * C + (offs_m - R), inj_v, mask=is_c)

    @triton.jit
    def _hc_up_mix_mean_kernel(
        norm_ptr,  # [S, C, H]
        low_in_ptr,  # [S, R]
        up_nk_ptr,  # [C * H, R]
        mixed_out_ptr,  # [S, H]
        C: tl.constexpr,
        H: tl.constexpr,
        R: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_R: tl.constexpr,
        DTYPE_MODE: tl.constexpr,
    ) -> None:
        """Multi-CTA batch-invariant HC up-projection + sigmoid gate + stream mean (`0.0` M=1 vs M=16 diff)."""
        s = tl.program_id(0)
        pid_h = tl.program_id(1)
        out_dt: tl.constexpr = tl.float32 if DTYPE_MODE == 2 else (tl.bfloat16 if DTYPE_MODE == 1 else tl.float16)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < R

        low_q = tl.load(low_in_ptr + s * R + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        acc_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for ci in tl.static_range(C):
            norm_f = tl.load(norm_ptr + (s * C + ci) * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            ck = ci * H + offs_h
            up_tile = tl.load(
                up_nk_ptr + ck[:, None] * R + offs_r[None, :],
                mask=mask_h[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            mix_f = tl.sum(up_tile * low_q[None, :], axis=1)
            mix_q = mix_f.to(out_dt).to(tl.float32)
            acc_h += tl.sigmoid(mix_q) * norm_f
        mixed_f = acc_h * (1.0 / C)
        tl.store(mixed_out_ptr + s * H + offs_h, mixed_f.to(out_dt), mask=mask_h)

    @triton.jit
    def _hc_norm_read_fused_kernel(
        hyper_ptr,  # [S, C, H]
        w_ptr,  # [C, H]
        down_nk_ptr,  # [R + C if HAS_INJ else R, C * H]
        up_nk_ptr,  # [C * H, R]
        mixed_out_ptr,  # [S, H]
        inj_out_ptr,  # [S, C] (unused if not HAS_INJ)
        eps,
        C: tl.constexpr,
        H: tl.constexpr,
        K_TOT: tl.constexpr,
        R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_INJ: tl.constexpr,
        ALREADY_NORMED: tl.constexpr,
        DTYPE_MODE: tl.constexpr,  # 0=fp16, 1=bf16, 2=fp32
    ) -> None:
        """Fuses 4-stream RMSNorm + low-rank down/SiLU/up mix + post-inj gate + stream mean into 1 launch."""
        s = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < R
        offs_c = tl.arange(0, 8)
        mask_c = offs_c < C
        out_dt: tl.constexpr = tl.float32 if DTYPE_MODE == 2 else (tl.bfloat16 if DTYPE_MODE == 1 else tl.float16)

        inv_vec = tl.zeros((8,), dtype=tl.float32)
        if not ALREADY_NORMED:
            for ci in tl.static_range(C):
                sum_sq = 0.0
                for k0 in range(0, H, BLOCK_K):
                    cols = k0 + offs_k
                    mk = cols < H
                    hv = tl.load(hyper_ptr + (s * C + ci) * H + cols, mask=mk, other=0.0).to(tl.float32)
                    sum_sq += tl.sum(hv * hv, axis=0)
                inv_ci = tl.rsqrt(sum_sq / H + eps)
                inv_vec = tl.where(offs_c == ci, inv_ci, inv_vec)

        di_r = tl.zeros((BLOCK_R,), dtype=tl.float32)
        di_c = tl.zeros((8,), dtype=tl.float32)
        for ci in tl.static_range(C):
            inv_ci = tl.sum(tl.where(offs_c == ci, inv_vec, 0.0), axis=0)
            for k0 in range(0, H, BLOCK_K):
                cols = k0 + offs_k
                mk = cols < H
                sc_off = (s * C + ci) * H + cols
                if ALREADY_NORMED:
                    norm_f32 = tl.load(hyper_ptr + sc_off, mask=mk, other=0.0).to(tl.float32)
                else:
                    hv = tl.load(hyper_ptr + sc_off, mask=mk, other=0.0).to(tl.float32)
                    wv = tl.load(w_ptr + ci * H + cols, mask=mk, other=0.0)
                    norm_dt = (hv * inv_ci).to(out_dt) * wv.to(out_dt)
                    norm_f32 = norm_dt.to(tl.float32)
                ck = ci * H + cols
                w_r = tl.load(
                    down_nk_ptr + offs_r[:, None] * K_TOT + ck[None, :],
                    mask=mask_r[:, None] & mk[None, :],
                    other=0.0,
                ).to(tl.float32)
                di_r += tl.sum(w_r * norm_f32[None, :], axis=1)
                if HAS_INJ:
                    w_c = tl.load(
                        down_nk_ptr + (R + offs_c)[:, None] * K_TOT + ck[None, :],
                        mask=mask_c[:, None] & mk[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    di_c += tl.sum(w_c * norm_f32[None, :], axis=1)

        di_r_dt = di_r.to(out_dt)
        di_r_f = di_r_dt.to(tl.float32)
        low_f = di_r_f * tl.sigmoid(di_r_f)
        low_dt = low_f.to(out_dt)
        low_q = low_dt.to(tl.float32)
        if HAS_INJ:
            di_c_dt = di_c.to(out_dt)
            inj_f = 2.0 * tl.sigmoid(di_c_dt.to(tl.float32))
            tl.store(inj_out_ptr + s * C + offs_c, inj_f.to(out_dt), mask=mask_c)

        for k0 in range(0, H, BLOCK_K):
            cols = k0 + offs_k
            mk = cols < H
            acc_h = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for ci in tl.static_range(C):
                inv_ci = tl.sum(tl.where(offs_c == ci, inv_vec, 0.0), axis=0)
                sc_off = (s * C + ci) * H + cols
                if ALREADY_NORMED:
                    norm_f32 = tl.load(hyper_ptr + sc_off, mask=mk, other=0.0).to(tl.float32)
                else:
                    hv = tl.load(hyper_ptr + sc_off, mask=mk, other=0.0).to(tl.float32)
                    wv = tl.load(w_ptr + ci * H + cols, mask=mk, other=0.0)
                    norm_dt = (hv * inv_ci).to(out_dt) * wv.to(out_dt)
                    norm_f32 = norm_dt.to(tl.float32)
                ck = ci * H + cols
                up_tile = tl.load(
                    up_nk_ptr + ck[:, None] * R + offs_r[None, :],
                    mask=mk[:, None] & mask_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                mix_f = tl.sum(up_tile * low_q[None, :], axis=1)
                mix_dt = mix_f.to(out_dt)
                acc_h += tl.sigmoid(mix_dt.to(tl.float32)) * norm_f32
            mixed_f = acc_h * (1.0 / C)
            tl.store(mixed_out_ptr + s * H + cols, mixed_f.to(out_dt), mask=mk)


def triton_rmsnorm(x: Any, weight: Any, eps: float) -> Any:
    orig_shape = x.shape
    d = int(orig_shape[-1])
    x_2d = x.reshape(-1, d).contiguous()
    rows = int(x_2d.shape[0])
    out = torch.empty_like(x_2d)
    block_d = triton.next_power_of_2(d)
    nw = 2 if block_d <= 256 else (4 if block_d <= 2048 else 8)
    _rmsnorm_kernel[(rows,)](
        x_2d, weight, out, float(eps), D=d, BLOCK_D=block_d, USE_BF16=x.dtype == torch.bfloat16, num_warps=nw
    )
    return out.reshape(orig_shape)


def triton_residual_add_rmsnorm(h: Any, sub_out: Any, weight: Any, eps: float) -> tuple[Any, Any]:
    d = int(h.shape[-1])
    h_2d = h.reshape(-1, d).contiguous()
    s_2d = sub_out.reshape(-1, d).contiguous()
    rows = int(h_2d.shape[0])
    h_out = torch.empty_like(h_2d)
    n_out = torch.empty_like(h_2d)
    block_d = triton.next_power_of_2(d)
    nw = 4 if block_d <= 2048 else 8
    _residual_add_rmsnorm_kernel[(rows,)](
        h_2d,
        s_2d,
        weight,
        h_out,
        n_out,
        float(eps),
        D=d,
        BLOCK_D=block_d,
        USE_BF16=h.dtype == torch.bfloat16,
        num_warps=nw,
    )
    return h_out.reshape(h.shape), n_out.reshape(h.shape)


def triton_gdn_pre_scan(
    proj: Any,
    conv_buf: Any,
    conv_wt: Any,
    dt_bias: Any,
    neg_exp_a: Any,
    *,
    num_heads: int,
    num_k_heads: int,
    dk: int,
    dv: int,
    conv_kernel: int,
    ring_conv: Any | None = None,
    tree_conv_src: Any | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    t_len = int(proj.shape[0])
    proj_dim = int(proj.shape[1])
    k_total = num_k_heads * dk
    qkv_dim = 2 * k_total + num_heads * dv
    z_dim = num_heads * dv
    kv_rep = num_heads // num_k_heads
    dev = proj.device

    q_out = torch.empty((t_len, num_heads, dk), device=dev, dtype=torch.float32)
    k_out = torch.empty((t_len, num_heads, dk), device=dev, dtype=torch.float32)
    v_out = torch.empty((t_len, num_heads, dv), device=dev, dtype=torch.float32)
    a_out = torch.empty((t_len, num_heads), device=dev, dtype=torch.float32)
    b_out = torch.empty((t_len, num_heads), device=dev, dtype=torch.float32)

    is_tree = tree_conv_src is not None
    tcs_arg = tree_conv_src if is_tree else conv_buf
    _gdn_pre_scan_kernel[(t_len, num_heads)](
        proj,
        conv_buf,
        conv_wt,
        dt_bias,
        neg_exp_a,
        q_out,
        k_out,
        v_out,
        a_out,
        b_out,
        tcs_arg,
        float(dk**-0.5),
        PROJ_DIM=proj_dim,
        QKV_DIM=qkv_dim,
        Z_DIM=z_dim,
        K_TOTAL=k_total,
        H=num_heads,
        KV_REP=kv_rep,
        DK=dk,
        DV=dv,
        CONV_K=conv_kernel,
        IS_TREE=is_tree,
        num_warps=4,
    )
    save_ring = ring_conv is not None
    ring_arg = ring_conv if save_ring else conv_buf
    _gdn_conv_buf_update_kernel[(triton.cdiv(qkv_dim, 256),)](
        proj,
        conv_buf,
        ring_arg,
        tcs_arg,
        t_len,
        PROJ_DIM=proj_dim,
        QKV_DIM=qkv_dim,
        K_M1=conv_kernel - 1,
        BLOCK_C=256,
        SAVE_RING=save_ring,
        IS_TREE=is_tree,
        num_warps=4,
    )
    return q_out, k_out, v_out, a_out, b_out


def triton_gdn_out_norm_silu(
    y_f32: Any,
    proj: Any,
    out_norm_w: Any,
    eps: float,
    qkv_dim: int,
    num_heads: int,
    dv: int,
    *,
    output_gate_type: str = "silu",
) -> Any:
    t_len = int(y_f32.shape[0])
    out = torch.empty((t_len, num_heads * dv), device=y_f32.device, dtype=proj.dtype)
    _gdn_out_norm_silu_kernel[(t_len, num_heads)](
        y_f32,
        proj,
        out_norm_w,
        out,
        float(eps),
        PROJ_DIM=int(proj.shape[1]),
        QKV_DIM=qkv_dim,
        H=num_heads,
        DV=dv,
        USE_BF16=proj.dtype == torch.bfloat16,
        USE_SIGMOID=(output_gate_type == "sigmoid"),
        num_warps=4,
    )
    return out


def triton_gqa_qk_norm_rope_kv_write(
    q_raw: Any,
    k_raw: Any,
    v_raw: Any,
    q_norm_w: Any | None,
    k_norm_w: Any | None,
    inv_freq: Any,
    kv_pos_gpu: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    has_gate: bool,
    eps: float,
    tree_depth: Any | None = None,
) -> tuple[Any, Any | None]:
    t_len = int(q_raw.shape[0])
    dev = q_raw.device
    dt = q_raw.dtype
    q_out = torch.empty((t_len, num_q_heads, head_dim), device=dev, dtype=dt)
    gate_out = torch.empty((t_len, num_q_heads, head_dim), device=dev, dtype=dt) if has_gate else q_out
    qw_arg = q_norm_w if q_norm_w is not None else inv_freq
    kw_arg = k_norm_w if k_norm_w is not None else inv_freq
    is_tree = tree_depth is not None
    td_arg = tree_depth if is_tree else kv_pos_gpu
    _gqa_qk_norm_rope_kv_write_kernel[(t_len, num_q_heads + num_kv_heads)](
        q_raw.contiguous(),
        k_raw.contiguous(),
        v_raw.contiguous(),
        qw_arg,
        kw_arg,
        inv_freq,
        kv_pos_gpu,
        q_out,
        gate_out,
        k_cache,
        v_cache,
        td_arg,
        float(eps),
        HQ=num_q_heads,
        HKV=num_kv_heads,
        D=head_dim,
        HALF=int(inv_freq.shape[0]),
        HAS_GATE=has_gate,
        HAS_QNORM=q_norm_w is not None,
        HAS_KNORM=k_norm_w is not None,
        USE_BF16=dt == torch.bfloat16,
        IS_TREE=is_tree,
        num_warps=4,
    )
    return q_out, (gate_out if has_gate else None)


def triton_gqa_sigmoid_gate(out: Any, gate: Any) -> Any:
    n_tot = int(out.numel())
    res = torch.empty_like(out, memory_format=torch.contiguous_format)
    _gqa_sigmoid_gate_kernel[(triton.cdiv(n_tot, 512),)](
        out.contiguous(), gate.contiguous(), res, n_tot, BLOCK=512, USE_BF16=out.dtype == torch.bfloat16, num_warps=4
    )
    return res


def triton_swiglu_mul(gu: Any, inter_dim: int) -> Any:
    m = int(gu.shape[0])
    act = torch.empty((m, inter_dim), device=gu.device, dtype=gu.dtype)
    _swiglu_mul_kernel[(m, triton.cdiv(inter_dim, 256))](
        gu.contiguous(), act, INTER=inter_dim, BLOCK=256, USE_BF16=gu.dtype == torch.bfloat16, num_warps=4
    )
    return act


def triton_shared_gate_add(routed: Any, shared: Any, gate_logit: Any) -> Any:
    m, h = int(routed.shape[0]), int(routed.shape[1])
    out = torch.empty_like(routed, memory_format=torch.contiguous_format)
    _shared_gate_add_kernel[(m, triton.cdiv(h, 256))](
        routed.contiguous(),
        shared.contiguous(),
        gate_logit.contiguous(),
        out,
        H=h,
        BLOCK=256,
        USE_BF16=routed.dtype == torch.bfloat16,
        num_warps=4,
    )
    return out


def triton_router_softmax_topk(
    logits: Any, top_k: int, *, renormalize: bool, routed_scaling_factor: float
) -> tuple[Any, Any]:
    m, num_e = int(logits.shape[0]), int(logits.shape[1])
    ids = torch.empty((m, top_k), device=logits.device, dtype=torch.int32)
    weights = torch.empty((m, top_k), device=logits.device, dtype=logits.dtype)
    block_e = triton.next_power_of_2(num_e)
    _router_softmax_topk_kernel[(m,)](
        logits.contiguous(),
        ids,
        weights,
        float(routed_scaling_factor),
        E=num_e,
        BLOCK_E=block_e,
        TOP_K=top_k,
        RENORM=renormalize,
        USE_BF16=logits.dtype == torch.bfloat16,
        num_warps=4,
    )
    return ids, weights


def triton_hc_rmsnorm(hyper: Any, hc_norm_w: Any, eps: float) -> Any:
    s_len, c, h = int(hyper.shape[0]), int(hyper.shape[1]), int(hyper.shape[2])
    out = torch.empty_like(hyper, memory_format=torch.contiguous_format)
    block_h = triton.next_power_of_2(h)
    _hc_rmsnorm_kernel[(s_len, c)](
        hyper.contiguous(),
        hc_norm_w.contiguous(),
        out,
        float(eps),
        C=c,
        H=h,
        BLOCK_H=block_h,
        USE_BF16=hyper.dtype == torch.bfloat16,
        num_warps=4,
    )
    return out


def triton_hc_silu_inj(di: Any, c: int) -> tuple[Any, Any]:
    s_len, tot = int(di.shape[0]), int(di.shape[1])
    r_dim = tot - c
    low = torch.empty((s_len, r_dim), device=di.device, dtype=di.dtype)
    inj = torch.empty((s_len, c), device=di.device, dtype=di.dtype)
    _hc_silu_inj_kernel[(s_len,)](
        di.contiguous(),
        low,
        inj,
        R=r_dim,
        C=c,
        BLOCK_R=triton.next_power_of_2(r_dim),
        USE_BF16=di.dtype == torch.bfloat16,
        num_warps=2,
    )
    return low, inj


def triton_hc_mix_mean(mix: Any, norm: Any) -> Any:
    s_len, c, h = int(norm.shape[0]), int(norm.shape[1]), int(norm.shape[2])
    out = torch.empty((s_len, h), device=norm.device, dtype=norm.dtype)
    _hc_mix_mean_kernel[(s_len, triton.cdiv(h, 256))](
        mix.contiguous(),
        norm.contiguous(),
        out,
        C=c,
        H=h,
        BLOCK_H=256,
        USE_BF16=norm.dtype == torch.bfloat16,
        num_warps=4,
    )
    return out


def triton_hc_apply(hyper: Any, block_out: Any, inject: Any) -> Any:
    s_len, c, h = int(hyper.shape[0]), int(hyper.shape[1]), int(hyper.shape[2])
    out = torch.empty_like(hyper, memory_format=torch.contiguous_format)
    _hc_apply_kernel[(s_len, triton.cdiv(h, 256))](
        hyper.contiguous(),
        block_out.contiguous(),
        inject.contiguous(),
        out,
        C=c,
        H=h,
        BLOCK_H=256,
        USE_BF16=hyper.dtype == torch.bfloat16,
        num_warps=4,
    )
    return out


def triton_hc_apply_and_rmsnorm(
    hyper: Any,
    block_out: Any,
    inject: Any,
    next_hc_norm_w: Any,
    next_eps: float,
) -> tuple[Any, Any]:
    """Single-kernel `mHC` fusion of `hc_apply` + `next_gr.hc_rmsnorm` returning `(hyper_next, norm_next)`."""
    s_len, c, h = int(hyper.shape[0]), int(hyper.shape[1]), int(hyper.shape[2])
    if not (HAS_FUSED_TRITON and hyper.is_cuda):
        hyper_out = hyper + inject[:, :, None] * block_out[:, None, :]
        hf = hyper_out.to(torch.float32)
        r = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(next_eps))
        norm_out = (hf * r).to(hyper.dtype) * next_hc_norm_w.unsqueeze(0)
        return hyper_out, norm_out
    hyper_out = torch.empty_like(hyper, memory_format=torch.contiguous_format)
    norm_out = torch.empty_like(hyper, memory_format=torch.contiguous_format)
    block_h = triton.next_power_of_2(h)
    _hc_apply_and_rmsnorm_kernel[(s_len, c)](
        hyper.contiguous(),
        block_out.contiguous(),
        inject.contiguous(),
        next_hc_norm_w.contiguous(),
        hyper_out,
        norm_out,
        float(next_eps),
        C=c,
        H=h,
        BLOCK_H=block_h,
        USE_BF16=hyper.dtype == torch.bfloat16,
        num_warps=4 if block_h <= 2048 else 8,
    )
    return hyper_out, norm_out


def triton_batch_invariant_linear(x: Any, weight_nk: Any) -> Any:
    """Batch-invariant 1-read FP16/BF16 projection `x [..., K] @ weight_nk.T [K, N]` for `1 <= M <= 16`."""
    orig_shape = x.shape[:-1]
    k_dim = int(x.shape[-1])
    n_out = int(weight_nk.shape[0])
    x_2d = x.reshape(-1, k_dim).contiguous()
    m_tok = int(x_2d.shape[0])
    if m_tok == 0 or m_tok > 16:
        return (x_2d @ weight_nk.t()).reshape(*orig_shape, n_out)
    out = torch.empty((m_tok, n_out), device=x_2d.device, dtype=x_2d.dtype)
    block_n = 1 if n_out == 1 else (4 if n_out <= 16 else (8 if n_out <= 512 else 16))
    block_k = 256 if k_dim >= 2048 else 128
    nw = 2 if block_n <= 4 else 4
    _batch_invariant_fp_gemv_kernel[(triton.cdiv(n_out, block_n),)](
        x_2d,
        weight_nk,
        out,
        m_tok,
        N=n_out,
        K=k_dim,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        USE_BF16=x_2d.dtype == torch.bfloat16,
        num_warps=nw,
    )
    return out.reshape(*orig_shape, n_out)


def triton_ple_gate_and_norm(
    keys: Any,
    hyper: Any,
    val: Any,
    norm_key_w: Any,
    norm_query_w: Any,
    norm_conv_w: Any,
    *,
    eps: float,
    inv_sqrt_h: float,
) -> tuple[Any, Any]:
    """Fused batch-invariant PLE gating + conv RMSNorm (`keys, hyper [S, C, H]`, `val [S, H]` -> `gated, norm_c`)."""
    s_len, c, h = int(keys.shape[0]), int(keys.shape[1]), int(keys.shape[2])
    gated_out = torch.empty_like(hyper, memory_format=torch.contiguous_format)
    norm_c_out = torch.empty((s_len, c * h), device=hyper.device, dtype=hyper.dtype)
    block_h = triton.next_power_of_2(h)
    nw = 4 if block_h <= 2048 else 8
    _ple_gate_and_norm_kernel[(s_len, c)](
        keys.contiguous(),
        hyper.contiguous(),
        val.contiguous(),
        norm_key_w.contiguous(),
        norm_query_w.contiguous(),
        norm_conv_w.contiguous(),
        gated_out,
        norm_c_out,
        float(eps),
        float(inv_sqrt_h),
        C=c,
        H=h,
        BLOCK_H=block_h,
        USE_BF16=hyper.dtype == torch.bfloat16,
        num_warps=nw,
    )
    return gated_out, norm_c_out


def triton_slot_sum_hc_apply(
    hyper: Any,
    slot_out: Any,
    shared_out: Any | None,
    inject: Any,
    *,
    top_k: int,
    shared_gate_logit: Any | None = None,
) -> Any:
    """Fuse fixed-order `top_k` MoE slot summation + optional gated SharedExpert + 4-stream `hc_apply`."""
    s_len, c, h = int(hyper.shape[0]), int(hyper.shape[1]), int(hyper.shape[2])
    if not (HAS_FUSED_TRITON and hyper.is_cuda):
        routed = slot_out.view(s_len, top_k, h).sum(dim=1).to(hyper.dtype)
        if shared_out is not None:
            sh = shared_out
            if shared_gate_logit is not None:
                sh = (sh.to(torch.float32) * torch.sigmoid(shared_gate_logit.to(torch.float32))).to(hyper.dtype)
            routed = routed + sh
        return hyper + inject[:, :, None] * routed[:, None, :]

    out = torch.empty_like(hyper, memory_format=torch.contiguous_format)
    has_sh = shared_out is not None
    has_sg = has_sh and (shared_gate_logit is not None)
    sh_arg = shared_out.contiguous() if has_sh else hyper
    sg_arg = shared_gate_logit.contiguous() if has_sg else inject
    _hc_slot_sum_apply_kernel[(s_len, triton.cdiv(h, 256))](
        hyper.contiguous(),
        slot_out.contiguous(),
        sh_arg,
        sg_arg,
        inject.contiguous(),
        out,
        C=c,
        H=h,
        TOP_K=int(top_k),
        BLOCK_H=256,
        HAS_SHARED=has_sh,
        HAS_SH_GATE=has_sg,
        USE_BF16=hyper.dtype == torch.bfloat16,
        num_warps=4,
    )
    return out


def triton_slot_sum_hc_apply_and_rmsnorm(
    hyper: Any,
    slot_out: Any,
    shared_out: Any | None,
    inject: Any,
    next_hc_norm_w: Any,
    next_eps: float,
    *,
    top_k: int,
    shared_gate_logit: Any | None = None,
) -> tuple[Any, Any]:
    """Fuse `top_k` MoE slot-sum + gated SharedExpert + 4-stream `hc_apply` + `next_gr.hc_rmsnorm` in 1 kernel."""
    s_len, c, h = int(hyper.shape[0]), int(hyper.shape[1]), int(hyper.shape[2])
    if not (HAS_FUSED_TRITON and hyper.is_cuda):
        hyper_out = triton_slot_sum_hc_apply(
            hyper, slot_out, shared_out, inject, top_k=top_k, shared_gate_logit=shared_gate_logit
        )
        hf = hyper_out.to(torch.float32)
        r = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(next_eps))
        norm_out = (hf * r).to(hyper.dtype) * next_hc_norm_w.unsqueeze(0)
        return hyper_out, norm_out

    hyper_out = torch.empty_like(hyper, memory_format=torch.contiguous_format)
    norm_out = torch.empty_like(hyper, memory_format=torch.contiguous_format)
    block_h = triton.next_power_of_2(h)
    has_sh = shared_out is not None
    has_sg = has_sh and (shared_gate_logit is not None)
    sh_arg = shared_out.contiguous() if has_sh else hyper
    sg_arg = shared_gate_logit.contiguous() if has_sg else inject
    _hc_slot_sum_apply_and_rmsnorm_kernel[(s_len,)](
        hyper.contiguous(),
        slot_out.contiguous(),
        sh_arg,
        sg_arg,
        inject.contiguous(),
        next_hc_norm_w.contiguous(),
        hyper_out,
        norm_out,
        float(next_eps),
        C=c,
        H=h,
        TOP_K=int(top_k),
        BLOCK_H=block_h,
        HAS_SHARED=has_sh,
        HAS_SH_GATE=has_sg,
        USE_BF16=hyper.dtype == torch.bfloat16,
        num_warps=4 if block_h <= 2048 else 8,
    )
    return hyper_out, norm_out


def triton_slot_sum_residual_add_rmsnorm(
    h: Any,
    slot_out: Any,
    shared_out: Any | None,
    weight: Any,
    eps: float,
    *,
    top_k: int,
    shared_gate_logit: Any | None = None,
) -> tuple[Any, Any]:
    """Fuse fixed-order `top_k` MoE slot summation + optional gated SharedExpert + residual add + RMSNorm."""
    d = int(h.shape[-1])
    h_2d = h.reshape(-1, d).contiguous()
    rows = int(h_2d.shape[0])
    if not (HAS_FUSED_TRITON and h_2d.is_cuda):
        routed = slot_out.view(rows, top_k, d).sum(dim=1).to(h.dtype)
        if shared_out is not None:
            sh = shared_out.reshape(rows, d)
            if shared_gate_logit is not None:
                sh = (sh.to(torch.float32) * torch.sigmoid(shared_gate_logit.to(torch.float32))).to(h.dtype)
            routed = routed + sh
        h_out = h_2d + routed
        hf = h_out.to(torch.float32)
        n_out = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(h.dtype) * weight
        return h_out.reshape(h.shape), n_out.reshape(h.shape)

    h_out = torch.empty_like(h_2d)
    n_out = torch.empty_like(h_2d)
    block_d = triton.next_power_of_2(d)
    nw = 4 if block_d <= 2048 else 8
    has_sh = shared_out is not None
    has_sg = has_sh and (shared_gate_logit is not None)
    sh_arg = shared_out.reshape(rows, d).contiguous() if has_sh else h_2d
    sg_arg = shared_gate_logit.contiguous() if has_sg else h_2d
    _residual_slot_sum_rmsnorm_kernel[(rows,)](
        h_2d,
        slot_out.contiguous(),
        sh_arg,
        sg_arg,
        weight,
        h_out,
        n_out,
        float(eps),
        D=d,
        TOP_K=int(top_k),
        BLOCK_D=block_d,
        HAS_SHARED=has_sh,
        HAS_SH_GATE=has_sg,
        USE_BF16=h.dtype == torch.bfloat16,
        num_warps=nw,
    )
    return h_out.reshape(h.shape), n_out.reshape(h.shape)


def triton_hc_norm_read_fused(
    hyper: Any,
    hc_norm_w: Any,
    down_nk: Any,
    up_nk: Any,
    eps: float,
    *,
    has_inj: bool = True,
    already_normed: bool = False,
) -> tuple[Any, Any | None]:
    """Single-kernel 4-stream HC read: fuses per-stream RMSNorm + pre_mix + post_inj gate (`0.0` M=1 vs M=5 diff)."""
    s_len, c, h = int(hyper.shape[0]), int(hyper.shape[1]), int(hyper.shape[2])
    r_dim = int(up_nk.shape[1])
    if not (HAS_FUSED_TRITON and hyper.is_cuda and 1 <= s_len <= 16 and c <= 8 and r_dim <= 256):
        if already_normed:
            norm = hyper
        else:
            hf = hyper.to(torch.float32)
            r = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
            norm = (hf * r).to(hyper.dtype) * hc_norm_w.unsqueeze(0)
        norm_flat = norm.reshape(s_len, c * h)
        down_t = down_nk.t()
        up_t = up_nk.t()
        if 1 < s_len <= 16:
            di = torch.cat([norm_flat[i : i + 1] @ down_t for i in range(s_len)], dim=0)
        else:
            di = norm_flat @ down_t
        low = F.silu((di[:, :r_dim] if has_inj else di).to(torch.float32)).to(hyper.dtype)
        inj = (2.0 * torch.sigmoid(di[:, r_dim:].to(torch.float32))).to(hyper.dtype) if has_inj else None
        if 1 < s_len <= 16:
            mix_flat = torch.cat([low[i : i + 1] @ up_t for i in range(s_len)], dim=0)
        else:
            mix_flat = low @ up_t
        mix = mix_flat.reshape(s_len, c, h)
        mixed = (torch.sigmoid(mix.to(torch.float32)) * norm.to(torch.float32)).mean(dim=1).to(hyper.dtype)
        return mixed, inj

    mixed_out = torch.empty((s_len, h), device=hyper.device, dtype=hyper.dtype)
    inj_out = torch.empty((s_len, c), device=hyper.device, dtype=hyper.dtype) if has_inj else mixed_out
    low_buf = torch.empty((s_len, r_dim), device=hyper.device, dtype=hyper.dtype)
    dtype_mode = 2 if hyper.dtype == torch.float32 else (1 if hyper.dtype == torch.bfloat16 else 0)
    h_contig = hyper.contiguous()
    if already_normed:
        norm_buf = h_contig
    else:
        norm_buf = torch.empty_like(h_contig)
        block_h_n = triton.next_power_of_2(h)
        _hc_stream_rmsnorm_kernel[(s_len, c)](
            h_contig,
            hc_norm_w.contiguous(),
            norm_buf,
            float(eps),
            C=c,
            H=h,
            BLOCK_H=block_h_n,
            DTYPE_MODE=dtype_mode,
            num_warps=4 if block_h_n <= 2048 else 8,
        )

    out_rows = (r_dim + c) if has_inj else r_dim
    block_m = 8
    _hc_down_silu_inj_kernel[(s_len, triton.cdiv(out_rows, block_m))](
        norm_buf,
        down_nk.contiguous(),
        low_buf,
        inj_out,
        K_TOT=c * h,
        R=r_dim,
        C=c,
        OUT_ROWS=out_rows,
        BLOCK_M=block_m,
        BLOCK_K=256,
        HAS_INJ=has_inj,
        DTYPE_MODE=dtype_mode,
        num_warps=4,
    )
    block_h_u = 32
    block_r_u = max(16, triton.next_power_of_2(r_dim))
    _hc_up_mix_mean_kernel[(s_len, triton.cdiv(h, block_h_u))](
        norm_buf,
        low_buf,
        up_nk.contiguous(),
        mixed_out,
        C=c,
        H=h,
        R=r_dim,
        BLOCK_H=block_h_u,
        BLOCK_R=block_r_u,
        DTYPE_MODE=dtype_mode,
        num_warps=4,
    )
    return mixed_out, (inj_out if has_inj else None)
