"""Apple Silicon Metal Shaders for Progressive `2+2` Bit-Plane MoE (`4-bit Hot` / `2-bit Cold`, `G=64`).

Combines:
1. `zmoe_inline_quad_w13_swiglu_2plus2_gs64`: 12-cycle parallel `simd_sum` quad-leader coalescing
   (`occ_before & 3 == 0`) streaming 2 gate + 2 up rows (`128 B` cache-line aligned) ONCE for up to
   4 tokens sharing an expert (`0` extra kernel launches, `0` atomics, `<28` registers/lane).
2. `zmoe_w13_swiglu_per_slot_2plus2_gs64`: low-overhead `M = 1` / `M * top_k > 256` path.
3. `zmoe_fused_w2_reduce_4ch_2plus2_gs64`: 4-row-per-SIMD `w2` (`down_proj`) + weighted `top_k`
   reduction handling sentinel `expert_id == 0xFFFFFFFFu` (`-1` pruned slots) cleanly.

Progressive `2+2` Cold `Hi-2bit` reconstruction uses the exact 4-bit `(s4, z)` metadata directly:
    `w_cold = (z + 1.5 * s4) + (4.0 * s4) * q_hi`
with zero extra scale/zero arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:  # pragma: no cover
    mx = None  # type: ignore[assignment]
    HAS_MLX = False

_KERNEL_CACHE: dict[str, Any] = {}
_PARAMS_CACHE: dict[tuple[int, ...], Any] = {}


def _get_params(*vals: int) -> Any:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        mx.eval(arr)
        _PARAMS_CACHE[key] = arr
    return arr


_ZMOE_INLINE_QUAD_W13_SWIGLU_2PLUS2_SOURCE = r"""
    uint32_t slot_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;
    uint32_t tid = thread_index_in_threadgroup;

    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t num_slots = params[3];

    threadgroup uint32_t tg_e[256];
    {
        float s0 = (tid < num_slots) ? (float)scores[tid] : 0.0f;
        int32_t e0 = (tid < num_slots) ? expert_ids[tid] : -1;
        tg_e[tid] = (tid < num_slots && e0 >= 0 && s0 != 0.0f) ? (uint32_t)e0 : 0xFFFFFFFFu;
        uint32_t t2 = tid + 128u;
        float s2 = (t2 < num_slots) ? (float)scores[t2] : 0.0f;
        int32_t e2 = (t2 < num_slots) ? expert_ids[t2] : -1;
        tg_e[t2] = (t2 < num_slots && e2 >= 0 && s2 != 0.0f) ? (uint32_t)e2 : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t expert_id = tg_e[slot_idx];
    uint32_t n0 = (tg_n * 4u + simd_id) * 2u;
    bool has_n1 = (n0 + 1u) < inter_dim;

    if (expert_id == 0xFFFFFFFFu) {
        if (n0 < inter_dim && lane == 0u) {
            size_t ob = (size_t)slot_idx * (size_t)inter_dim + (size_t)n0;
            out[ob] = (T)0.0f;
            if (has_n1) out[ob + 1u] = (T)0.0f;
        }
        return;
    }

    uint32_t match_before = (tid < slot_idx && tg_e[tid] == expert_id) ? 1u : 0u;
    if ((tid + 128u) < slot_idx && tg_e[tid + 128u] == expert_id) {
        match_before += 1u;
    }
    uint32_t s_sum = simd_sum(match_before);
    threadgroup uint32_t tg_ss[4];
    if (lane == 0u) {
        tg_ss[simd_id] = s_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t occ_before = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3];
    if ((occ_before & 3u) != 0u) {
        return;
    }

    threadgroup uint16_t tg_qtok[4];
    threadgroup uint16_t tg_qslot[4];
    threadgroup uint32_t tg_qcnt;
    if (tid == 0u) {
        uint32_t c = 0u;
        for (uint32_t j = slot_idx; j < num_slots && c < 4u; ++j) {
            if (tg_e[j] == expert_id) {
                tg_qtok[c] = (uint16_t)(j / TOP_K);
                tg_qslot[c] = (uint16_t)j;
                c++;
            }
        }
        for (uint32_t r = c; r < 4u; ++r) {
            tg_qtok[r] = tg_qtok[0];
            tg_qslot[r] = tg_qslot[0];
        }
        tg_qcnt = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n0 >= inter_dim) return;
    uint32_t cnt = tg_qcnt;

    const device T* xr0 = x + (size_t)tg_qtok[0] * (size_t)K;
    const device T* xr1 = x + (size_t)tg_qtok[1] * (size_t)K;
    const device T* xr2 = x + (size_t)tg_qtok[2] * (size_t)K;
    const device T* xr3 = x + (size_t)tg_qtok[3] * (size_t)K;

    uint32_t N2 = inter_dim * 2u;
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];
    uint32_t n_groups = K >> 6;

    float g0_0 = 0.0f, g1_0 = 0.0f, u0_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, g1_1 = 0.0f, u0_1 = 0.0f, u1_1 = 0.0f;
    float g0_2 = 0.0f, g1_2 = 0.0f, u0_2 = 0.0f, u1_2 = 0.0f;
    float g0_3 = 0.0f, g1_3 = 0.0f, u0_3 = 0.0f, u1_3 = 0.0f;

    if (is_hot != 0u) {
        uint32_t kw = K >> 3;
        size_t be = (size_t)local_e * (size_t)N2;
        const device uint32_t* wg0 = hot_w13 + (be + (size_t)n0) * (size_t)kw;
        const device uint32_t* wg1 = has_n1 ? (wg0 + kw) : wg0;
        const device uint32_t* wu0 = hot_w13 + (be + (size_t)(n0 + inter_dim)) * (size_t)kw;
        const device uint32_t* wu1 = has_n1 ? (wu0 + kw) : wu0;
        const device S* sg0 = hot_s13 + (be + (size_t)n0) * (size_t)n_groups;
        const device S* bg0 = hot_z13 + (be + (size_t)n0) * (size_t)n_groups;
        const device S* sg1 = has_n1 ? (sg0 + n_groups) : sg0;
        const device S* bg1 = has_n1 ? (bg0 + n_groups) : bg0;
        const device S* su0 = hot_s13 + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* bu0 = hot_z13 + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* su1 = has_n1 ? (su0 + n_groups) : su0;
        const device S* bu1 = has_n1 ? (bu0 + n_groups) : bu0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pg0 = wg0[w_i], pg1 = wg1[w_i], pu0 = wu0[w_i], pu1 = wu1[w_i];
            uint32_t g = w_i >> 3, k0 = w_i << 3;
            float sgv0 = (float)sg0[g], bgv0 = (float)bg0[g];
            float sgv1 = (float)sg1[g], bgv1 = (float)bg1[g];
            float suv0 = (float)su0[g], buv0 = (float)bu0[g];
            float suv1 = (float)su1[g], buv1 = (float)bu1[g];

            #define ZMOE_DOT4(P) \
                fma((float)(P & 15u), x0, fma((float)((P >> 4u) & 15u), x1, \
                fma((float)((P >> 8u) & 15u), x2, fma((float)((P >> 12u) & 15u), x3, \
                fma((float)((P >> 16u) & 15u), x4, fma((float)((P >> 20u) & 15u), x5, \
                fma((float)((P >> 24u) & 15u), x6, (float)((P >> 28u) & 15u) * x7)))))))
            #define ZMOE_ACC4(XR, G0, G1, U0, U1) { \
                float x0 = (float)XR[k0 + 0u]; float x1 = (float)XR[k0 + 1u]; \
                float x2 = (float)XR[k0 + 2u]; float x3 = (float)XR[k0 + 3u]; \
                float x4 = (float)XR[k0 + 4u]; float x5 = (float)XR[k0 + 5u]; \
                float x6 = (float)XR[k0 + 6u]; float x7 = (float)XR[k0 + 7u]; \
                float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
                G0 = fma(ZMOE_DOT4(pg0), sgv0, fma(xs, bgv0, G0)); \
                G1 = fma(ZMOE_DOT4(pg1), sgv1, fma(xs, bgv1, G1)); \
                U0 = fma(ZMOE_DOT4(pu0), suv0, fma(xs, buv0, U0)); \
                U1 = fma(ZMOE_DOT4(pu1), suv1, fma(xs, buv1, U1)); \
            }
            ZMOE_ACC4(xr0, g0_0, g1_0, u0_0, u1_0)
            if (cnt > 1u) ZMOE_ACC4(xr1, g0_1, g1_1, u0_1, u1_1)
            if (cnt > 2u) ZMOE_ACC4(xr2, g0_2, g1_2, u0_2, u1_2)
            if (cnt > 3u) ZMOE_ACC4(xr3, g0_3, g1_3, u0_3, u1_3)
            #undef ZMOE_ACC4
            #undef ZMOE_DOT4
        }
    } else {
        uint32_t kw = K >> 4;
        size_t be = (size_t)local_e * (size_t)N2;
        const device uint32_t* wg0 = cold_w13 + (be + (size_t)n0) * (size_t)kw;
        const device uint32_t* wg1 = has_n1 ? (wg0 + kw) : wg0;
        const device uint32_t* wu0 = cold_w13 + (be + (size_t)(n0 + inter_dim)) * (size_t)kw;
        const device uint32_t* wu1 = has_n1 ? (wu0 + kw) : wu0;
        const device S* sg0 = cold_s13 + (be + (size_t)n0) * (size_t)n_groups;
        const device S* bg0 = cold_z13 + (be + (size_t)n0) * (size_t)n_groups;
        const device S* sg1 = has_n1 ? (sg0 + n_groups) : sg0;
        const device S* bg1 = has_n1 ? (bg0 + n_groups) : bg0;
        const device S* su0 = cold_s13 + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* bu0 = cold_z13 + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* su1 = has_n1 ? (su0 + n_groups) : su0;
        const device S* bu1 = has_n1 ? (bu0 + n_groups) : bu0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pg0 = wg0[w_i], pg1 = wg1[w_i], pu0 = wu0[w_i], pu1 = wu1[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            // Progressive 2+2 unbiased midpoint from 4-bit (s4, z): w_cold = (z + 1.5*s4) + (4*s4)*q_hi
            float raw_sg0 = (float)sg0[g], raw_sg1 = (float)sg1[g];
            float raw_su0 = (float)su0[g], raw_su1 = (float)su1[g];
            float sgv0 = 4.0f * raw_sg0, bgv0 = fma(1.5f, raw_sg0, (float)bg0[g]);
            float sgv1 = 4.0f * raw_sg1, bgv1 = fma(1.5f, raw_sg1, (float)bg1[g]);
            float suv0 = 4.0f * raw_su0, buv0 = fma(1.5f, raw_su0, (float)bu0[g]);
            float suv1 = 4.0f * raw_su1, buv1 = fma(1.5f, raw_su1, (float)bu1[g]);

            #define ZMOE_ACC2(XR, G0, G1, U0, U1) { \
                float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f, xs = 0.0f; \
                for (uint32_t j = 0u; j < 16u; ++j) { \
                    float xv = (float)XR[k0 + j]; \
                    uint32_t sh = j * 2u; \
                    dg0 = fma((float)((pg0 >> sh) & 3u), xv, dg0); \
                    dg1 = fma((float)((pg1 >> sh) & 3u), xv, dg1); \
                    du0 = fma((float)((pu0 >> sh) & 3u), xv, du0); \
                    du1 = fma((float)((pu1 >> sh) & 3u), xv, du1); \
                    xs += xv; \
                } \
                G0 = fma(dg0, sgv0, fma(xs, bgv0, G0)); \
                G1 = fma(dg1, sgv1, fma(xs, bgv1, G1)); \
                U0 = fma(du0, suv0, fma(xs, buv0, U0)); \
                U1 = fma(du1, suv1, fma(xs, buv1, U1)); \
            }
            ZMOE_ACC2(xr0, g0_0, g1_0, u0_0, u1_0)
            if (cnt > 1u) ZMOE_ACC2(xr1, g0_1, g1_1, u0_1, u1_1)
            if (cnt > 2u) ZMOE_ACC2(xr2, g0_2, g1_2, u0_2, u1_2)
            if (cnt > 3u) ZMOE_ACC2(xr3, g0_3, g1_3, u0_3, u1_3)
            #undef ZMOE_ACC2
        }
    }

    #define ZMOE_WRITE_SWIGLU(IDX, G0, G1, U0, U1) { \
        G0 = simd_sum(G0); G1 = simd_sum(G1); U0 = simd_sum(U0); U1 = simd_sum(U1); \
        if (lane == 0u) { \
            size_t ob = (size_t)tg_qslot[IDX] * (size_t)inter_dim + (size_t)n0; \
            out[ob] = (T)((G0 / (1.0f + exp(-G0))) * U0); \
            if (has_n1) out[ob + 1u] = (T)((G1 / (1.0f + exp(-G1))) * U1); \
        } \
    }
    ZMOE_WRITE_SWIGLU(0u, g0_0, g1_0, u0_0, u1_0)
    if (cnt > 1u) ZMOE_WRITE_SWIGLU(1u, g0_1, g1_1, u0_1, u1_1)
    if (cnt > 2u) ZMOE_WRITE_SWIGLU(2u, g0_2, g1_2, u0_2, u1_2)
    if (cnt > 3u) ZMOE_WRITE_SWIGLU(3u, g0_3, g1_3, u0_3, u1_3)
    #undef ZMOE_WRITE_SWIGLU
"""

_ZMOE_PER_SLOT_W13_SWIGLU_2PLUS2_SOURCE = r"""
    uint32_t slot_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t n = tg_n * 4u + simd_id;
    if (n >= inter_dim) return;

    int32_t raw_eid = expert_ids[slot_idx];
    if (raw_eid < 0 || (float)scores[slot_idx] == 0.0f) {
        if (lane == 0u) {
            out[(size_t)slot_idx * (size_t)inter_dim + (size_t)n] = (T)0.0f;
        }
        return;
    }

    uint32_t expert_id = (uint32_t)raw_eid;
    uint32_t N2 = inter_dim * 2u;
    uint32_t tok_idx = slot_idx / TOP_K;
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];
    uint32_t n_groups = K >> 6;
    const device T* x_row = x + (size_t)tok_idx * (size_t)K;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (is_hot != 0u) {
        uint32_t kw = K >> 3;
        size_t base_e = (size_t)local_e * (size_t)N2;
        const device uint32_t* wg = hot_w13 + (base_e + (size_t)n) * (size_t)kw;
        const device uint32_t* wu = hot_w13 + (base_e + (size_t)(n + inter_dim)) * (size_t)kw;
        const device S* sg = hot_s13 + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* bg = hot_z13 + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* su = hot_s13 + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;
        const device S* bu = hot_z13 + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pg = wg[w_i], pu = wu[w_i];
            uint32_t g = w_i >> 3, k0 = w_i << 3;
            float x0 = (float)x_row[k0 + 0u]; float x1 = (float)x_row[k0 + 1u];
            float x2 = (float)x_row[k0 + 2u]; float x3 = (float)x_row[k0 + 3u];
            float x4 = (float)x_row[k0 + 4u]; float x5 = (float)x_row[k0 + 5u];
            float x6 = (float)x_row[k0 + 6u]; float x7 = (float)x_row[k0 + 7u];
            float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            #define ZMOE_PS_D4(P) \
                fma((float)(P & 15u), x0, fma((float)((P >> 4u) & 15u), x1, \
                fma((float)((P >> 8u) & 15u), x2, fma((float)((P >> 12u) & 15u), x3, \
                fma((float)((P >> 16u) & 15u), x4, fma((float)((P >> 20u) & 15u), x5, \
                fma((float)((P >> 24u) & 15u), x6, (float)((P >> 28u) & 15u) * x7)))))))
            float dg = ZMOE_PS_D4(pg);
            float du = ZMOE_PS_D4(pu);
            #undef ZMOE_PS_D4
            acc_g = fma(dg, (float)sg[g], fma(xs, (float)bg[g], acc_g));
            acc_u = fma(du, (float)su[g], fma(xs, (float)bu[g], acc_u));
        }
    } else {
        uint32_t kw = K >> 4;
        size_t base_e = (size_t)local_e * (size_t)N2;
        const device uint32_t* wg = cold_w13 + (base_e + (size_t)n) * (size_t)kw;
        const device uint32_t* wu = cold_w13 + (base_e + (size_t)(n + inter_dim)) * (size_t)kw;
        const device S* sg = cold_s13 + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* bg = cold_z13 + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* su = cold_s13 + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;
        const device S* bu = cold_z13 + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pg = wg[w_i], pu = wu[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            float dg = 0.0f, du = 0.0f, xs = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                float xv = (float)x_row[k0 + j];
                uint32_t sh = j * 2u;
                dg = fma((float)((pg >> sh) & 3u), xv, dg);
                du = fma((float)((pu >> sh) & 3u), xv, du);
                xs += xv;
            }
            float raw_sg = (float)sg[g], raw_su = (float)su[g];
            acc_g = fma(dg, 4.0f * raw_sg, fma(xs, fma(1.5f, raw_sg, (float)bg[g]), acc_g));
            acc_u = fma(du, 4.0f * raw_su, fma(xs, fma(1.5f, raw_su, (float)bu[g]), acc_u));
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        out[(size_t)slot_idx * (size_t)inter_dim + (size_t)n] = (T)((acc_g / (1.0f + exp(-acc_g))) * acc_u);
    }
"""

_ZMOE_W2_REDUCE_4CH_2PLUS2_SOURCE = r"""
    uint32_t tok_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t n0 = (tg_n * 4u + simd_id) * 4u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    bool has2 = (n0 + 2u) < N;
    bool has3 = (n0 + 3u) < N;

    uint32_t n_groups = K >> 6;
    uint32_t kw4 = K >> 3;
    uint32_t kw2 = K >> 4;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    for (uint32_t s = 0u; s < TOP_K; ++s) {
        uint32_t slot_idx = tok_idx * TOP_K + s;
        int32_t raw_eid = expert_ids[slot_idx];
        float sc_w = (float)scores[slot_idx];
        if (raw_eid < 0 || sc_w == 0.0f) continue;

        uint32_t expert_id = (uint32_t)raw_eid;
        uint32_t is_hot = is_hot_lut[expert_id];
        uint32_t local_e = slot_lut[expert_id];
        const device T* xr = act + (size_t)slot_idx * (size_t)K;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        if (is_hot != 0u) {
            size_t be = (size_t)local_e * (size_t)N + (size_t)n0;
            const device uint32_t* w0 = hot_w2 + be * (size_t)kw4;
            const device uint32_t* w1 = has1 ? (w0 + kw4) : w0;
            const device uint32_t* w2 = has2 ? (w0 + 2u * kw4) : w0;
            const device uint32_t* w3 = has3 ? (w0 + 3u * kw4) : w0;
            const device S* s0 = hot_s2 + be * (size_t)n_groups;
            const device S* b0 = hot_z2 + be * (size_t)n_groups;
            const device S* s1 = has1 ? (s0 + n_groups) : s0;
            const device S* b1 = has1 ? (b0 + n_groups) : b0;
            const device S* s2 = has2 ? (s0 + 2u * n_groups) : s0;
            const device S* b2 = has2 ? (b0 + 2u * n_groups) : b0;
            const device S* s3 = has3 ? (s0 + 3u * n_groups) : s0;
            const device S* b3 = has3 ? (b0 + 3u * n_groups) : b0;

            for (uint32_t w_i = lane; w_i < kw4; w_i += 32u) {
                uint32_t p0 = w0[w_i], p1 = w1[w_i], p2 = w2[w_i], p3 = w3[w_i];
                uint32_t g = w_i >> 3, k0 = w_i << 3;
                float x0 = (float)xr[k0 + 0u]; float x1 = (float)xr[k0 + 1u];
                float x2 = (float)xr[k0 + 2u]; float x3 = (float)xr[k0 + 3u];
                float x4 = (float)xr[k0 + 4u]; float x5 = (float)xr[k0 + 5u];
                float x6 = (float)xr[k0 + 6u]; float x7 = (float)xr[k0 + 7u];
                float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
                #define ZMOE_D4(P) \
                    fma((float)(P & 15u), x0, fma((float)((P >> 4u) & 15u), x1, \
                    fma((float)((P >> 8u) & 15u), x2, fma((float)((P >> 12u) & 15u), x3, \
                    fma((float)((P >> 16u) & 15u), x4, fma((float)((P >> 20u) & 15u), x5, \
                    fma((float)((P >> 24u) & 15u), x6, (float)((P >> 28u) & 15u) * x7)))))))
                a0 = fma(ZMOE_D4(p0), (float)s0[g], fma(xs, (float)b0[g], a0));
                a1 = fma(ZMOE_D4(p1), (float)s1[g], fma(xs, (float)b1[g], a1));
                a2 = fma(ZMOE_D4(p2), (float)s2[g], fma(xs, (float)b2[g], a2));
                a3 = fma(ZMOE_D4(p3), (float)s3[g], fma(xs, (float)b3[g], a3));
                #undef ZMOE_D4
            }
        } else {
            size_t be = (size_t)local_e * (size_t)N + (size_t)n0;
            const device uint32_t* w0 = cold_w2 + be * (size_t)kw2;
            const device uint32_t* w1 = has1 ? (w0 + kw2) : w0;
            const device uint32_t* w2 = has2 ? (w0 + 2u * kw2) : w0;
            const device uint32_t* w3 = has3 ? (w0 + 3u * kw2) : w0;
            const device S* s0 = cold_s2 + be * (size_t)n_groups;
            const device S* b0 = cold_z2 + be * (size_t)n_groups;
            const device S* s1 = has1 ? (s0 + n_groups) : s0;
            const device S* b1 = has1 ? (b0 + n_groups) : b0;
            const device S* s2 = has2 ? (s0 + 2u * n_groups) : s0;
            const device S* b2 = has2 ? (b0 + 2u * n_groups) : b0;
            const device S* s3 = has3 ? (s0 + 3u * n_groups) : s0;
            const device S* b3 = has3 ? (b0 + 3u * n_groups) : b0;

            for (uint32_t w_i = lane; w_i < kw2; w_i += 32u) {
                uint32_t p0 = w0[w_i], p1 = w1[w_i], p2 = w2[w_i], p3 = w3[w_i];
                uint32_t g = w_i >> 2, k0 = w_i << 4;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, xs = 0.0f;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    float xv = (float)xr[k0 + j];
                    uint32_t sh = j * 2u;
                    d0 = fma((float)((p0 >> sh) & 3u), xv, d0);
                    d1 = fma((float)((p1 >> sh) & 3u), xv, d1);
                    d2 = fma((float)((p2 >> sh) & 3u), xv, d2);
                    d3 = fma((float)((p3 >> sh) & 3u), xv, d3);
                    xs += xv;
                }
                float rs0 = (float)s0[g], rs1 = (float)s1[g], rs2 = (float)s2[g], rs3 = (float)s3[g];
                a0 = fma(d0, 4.0f * rs0, fma(xs, fma(1.5f, rs0, (float)b0[g]), a0));
                a1 = fma(d1, 4.0f * rs1, fma(xs, fma(1.5f, rs1, (float)b1[g]), a1));
                a2 = fma(d2, 4.0f * rs2, fma(xs, fma(1.5f, rs2, (float)b2[g]), a2));
                a3 = fma(d3, 4.0f * rs3, fma(xs, fma(1.5f, rs3, (float)b3[g]), a3));
            }
        }
        t0 = fma(a0, sc_w, t0);
        t1 = fma(a1, sc_w, t1);
        t2 = fma(a2, sc_w, t2);
        t3 = fma(a3, sc_w, t3);
    }
    t0 = simd_sum(t0);
    t1 = simd_sum(t1);
    t2 = simd_sum(t2);
    t3 = simd_sum(t3);
    if (lane == 0u) {
        size_t ob = (size_t)tok_idx * (size_t)N + (size_t)n0;
        out[ob] = (T)t0;
        if (has1) out[ob + 1u] = (T)t1;
        if (has2) out[ob + 2u] = (T)t2;
        if (has3) out[ob + 3u] = (T)t3;
    }
"""


def _get_inline_quad_w13_kernel() -> Any:
    k = _KERNEL_CACHE.get("quad_w13")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_inline_quad_w13_swiglu_2plus2_gs64",
            input_names=[
                "x",
                "expert_ids",
                "scores",
                "is_hot_lut",
                "slot_lut",
                "hot_w13",
                "hot_s13",
                "hot_z13",
                "cold_w13",
                "cold_s13",
                "cold_z13",
                "params",
            ],
            output_names=["out"],
            source=_ZMOE_INLINE_QUAD_W13_SWIGLU_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["quad_w13"] = k
    return k


def _get_per_slot_w13_kernel() -> Any:
    k = _KERNEL_CACHE.get("slot_w13")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_per_slot_w13_swiglu_2plus2_gs64",
            input_names=[
                "x",
                "expert_ids",
                "scores",
                "is_hot_lut",
                "slot_lut",
                "hot_w13",
                "hot_s13",
                "hot_z13",
                "cold_w13",
                "cold_s13",
                "cold_z13",
                "params",
            ],
            output_names=["out"],
            source=_ZMOE_PER_SLOT_W13_SWIGLU_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["slot_w13"] = k
    return k


def _get_w2_4ch_kernel() -> Any:
    k = _KERNEL_CACHE.get("w2_4ch")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_fused_w2_reduce_4ch_2plus2_gs64",
            input_names=[
                "act",
                "expert_ids",
                "scores",
                "is_hot_lut",
                "slot_lut",
                "hot_w2",
                "hot_s2",
                "hot_z2",
                "cold_w2",
                "cold_s2",
                "cold_z2",
                "params",
            ],
            output_names=["out"],
            source=_ZMOE_W2_REDUCE_4CH_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["w2_4ch"] = k
    return k


@dataclass
class Metal2Plus2LayerBank:
    """Device-resident `mx.array` bank for one MoE layer (`Hot 4-bit` + `Cold/Warm Hi-2bit`)."""

    is_hot_lut: Any  # uint32 [E]
    slot_lut: Any  # uint32 [E]
    hot_w13: Any  # uint32 [N_hot, 2*N, K // 8]
    hot_s13: Any  # float16 [N_hot, 2*N, K // 64]
    hot_z13: Any  # float16 [N_hot, 2*N, K // 64]
    hot_w2: Any  # uint32 [N_hot, K, N // 8]
    hot_s2: Any  # float16 [N_hot, K, N // 64]
    hot_z2: Any  # float16 [N_hot, K, N // 64]
    cold_w13: Any  # uint32 [N_cold, 2*N, K // 16]
    cold_s13: Any  # float16 [N_cold, 2*N, K // 64]
    cold_z13: Any  # float16 [N_cold, 2*N, K // 64]
    cold_w2: Any  # uint32 [N_cold, K, N // 16]
    cold_s2: Any  # float16 [N_cold, K, N // 64]
    cold_z2: Any  # float16 [N_cold, K, N // 64]
    hidden_dim: int
    inter_dim: int


def metal_moe_2plus2_forward(
    x: Any,
    expert_ids: Any,
    scores: Any,
    bank: Metal2Plus2LayerBank,
    *,
    force_per_slot: bool = False,
) -> Any:
    """Execute 2-launch zero-atomic Progressive `2+2` MoE FFN on Apple Silicon Metal."""
    if not HAS_MLX:
        raise RuntimeError("MLX is required for metal_moe_2plus2_forward")

    orig_prefix = x.shape[:-1]
    k_dim = bank.hidden_dim
    inter_dim = bank.inter_dim
    top_k = int(expert_ids.shape[-1])

    x_2d = x.reshape(-1, k_dim)
    num_tok = int(x_2d.shape[0])
    num_slots = num_tok * top_k
    e_flat = expert_ids.reshape(-1).astype(mx.int32)
    sc_flat = scores.reshape(-1).astype(x.dtype)

    use_quad = (not force_per_slot) and (num_tok >= 2) and (num_slots <= 256)
    if use_quad:
        n_tg_w13 = (inter_dim + 7) // 8
        p_w13 = _get_params(inter_dim, k_dim, top_k, num_slots)
        (act_flat,) = _get_inline_quad_w13_kernel()(
            inputs=[
                x_2d,
                e_flat,
                sc_flat,
                bank.is_hot_lut,
                bank.slot_lut,
                bank.hot_w13,
                bank.hot_s13,
                bank.hot_z13,
                bank.cold_w13,
                bank.cold_s13,
                bank.cold_z13,
                p_w13,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s13.dtype)],
            grid=(n_tg_w13 * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, inter_dim)],
            output_dtypes=[x.dtype],
        )
    else:
        n_tg_w13 = (inter_dim + 3) // 4
        p_w13 = _get_params(inter_dim, k_dim, top_k)
        (act_flat,) = _get_per_slot_w13_kernel()(
            inputs=[
                x_2d,
                e_flat,
                sc_flat,
                bank.is_hot_lut,
                bank.slot_lut,
                bank.hot_w13,
                bank.hot_s13,
                bank.hot_z13,
                bank.cold_w13,
                bank.cold_s13,
                bank.cold_z13,
                p_w13,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s13.dtype)],
            grid=(n_tg_w13 * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, inter_dim)],
            output_dtypes=[x.dtype],
        )

    n_tg_w2 = (k_dim + 15) // 16
    p_w2 = _get_params(k_dim, inter_dim, top_k)
    (out_2d,) = _get_w2_4ch_kernel()(
        inputs=[
            act_flat,
            e_flat,
            sc_flat,
            bank.is_hot_lut,
            bank.slot_lut,
            bank.hot_w2,
            bank.hot_s2,
            bank.hot_z2,
            bank.cold_w2,
            bank.cold_s2,
            bank.cold_z2,
            p_w2,
        ],
        template=[("T", x.dtype), ("S", bank.hot_s2.dtype)],
        grid=(n_tg_w2 * 128, num_tok, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_tok, k_dim)],
        output_dtypes=[x.dtype],
    )
    return out_2d.reshape(*orig_prefix, k_dim)


def build_metal_bank_from_numpy(
    is_hot_mask: np.ndarray,
    hot_experts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    cold_experts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    hidden_dim: int,
    inter_dim: int,
) -> Metal2Plus2LayerBank:
    """Helper packing structured numpy Hot-4bit and Cold-Hi2bit lists into one `Metal2Plus2LayerBank`."""
    num_e = len(is_hot_mask)
    slot_lut = np.zeros((num_e,), dtype=np.uint32)
    h_idx, c_idx = 0, 0
    for e in range(num_e):
        if is_hot_mask[e]:
            slot_lut[e] = h_idx
            h_idx += 1
        else:
            slot_lut[e] = c_idx
            c_idx += 1

    def _stack_or_dummy(items: list[Any], idx: int, dummy_shape: tuple[int, ...], dtype: Any) -> Any:
        if not items:
            return mx.zeros((1, *dummy_shape), dtype=dtype)
        arr = np.stack([it[idx] for it in items], axis=0)
        return mx.array(arr)

    k, n = hidden_dim, inter_dim
    bank = Metal2Plus2LayerBank(
        is_hot_lut=mx.array(is_hot_mask.astype(np.uint32)),
        slot_lut=mx.array(slot_lut),
        hot_w13=_stack_or_dummy(hot_experts, 0, (2 * n, k // 8), mx.uint32),
        hot_s13=_stack_or_dummy(hot_experts, 1, (2 * n, k // 64), mx.float16),
        hot_z13=_stack_or_dummy(hot_experts, 2, (2 * n, k // 64), mx.float16),
        hot_w2=_stack_or_dummy(hot_experts, 3, (k, n // 8), mx.uint32),
        hot_s2=_stack_or_dummy(hot_experts, 4, (k, n // 64), mx.float16),
        hot_z2=_stack_or_dummy(hot_experts, 5, (k, n // 64), mx.float16),
        cold_w13=_stack_or_dummy(cold_experts, 0, (2 * n, k // 16), mx.uint32),
        cold_s13=_stack_or_dummy(cold_experts, 1, (2 * n, k // 64), mx.float16),
        cold_z13=_stack_or_dummy(cold_experts, 2, (2 * n, k // 64), mx.float16),
        cold_w2=_stack_or_dummy(cold_experts, 3, (k, n // 16), mx.uint32),
        cold_s2=_stack_or_dummy(cold_experts, 4, (k, n // 64), mx.float16),
        cold_z2=_stack_or_dummy(cold_experts, 5, (k, n // 64), mx.float16),
        hidden_dim=k,
        inter_dim=n,
    )
    mx.eval(bank.is_hot_lut, bank.slot_lut, bank.hot_w13, bank.cold_w13, bank.hot_w2, bank.cold_w2)
    return bank
