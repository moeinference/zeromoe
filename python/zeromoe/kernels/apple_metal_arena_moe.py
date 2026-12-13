"""Zero-Copy Unified Resident + Direct-Arena Apple Metal `2+2` MoE Kernels (`mx.from_dlpack`).

Reads resident `Hot-4bit` / `Warm-2bit` weights from `Metal2Plus2LayerBank` AND `Tier 2` NVMe SSD
`hi_record`s directly in-place from a 16KB-page-aligned Rust `AlignedArena` (`0` `StageBankPacker` scatters,
`0` `mx.array` uploads, `0` `MTLBuffer` allocations, `1` unified dispatch per layer for `M = 1..4096`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from zeromoe._rs import py_pack_moe_octa_units
from zeromoe.kernels.apple_metal_moe import (
    HAS_MLX,
    Metal2p1p1LayerBank,
    Metal2Plus2LayerBank,
    _get_params,
    detect_apple_metal_nax_support,
    get_apple_metal_backend_label,
    metal_moe_2p1p1_forward,
    metal_w2_slot_sum_epilogue,
)

if HAS_MLX:
    import mlx.core as mx

_ARENA_KERNEL_CACHE: dict[str, Any] = {}

_ZMOE_ARENA_OCTA_W13_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    int32_t raw_eid = unit_eids[u];
    if (raw_eid == -1) return;

    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t arena_stride_u32 = params[3];
    uint32_t n0 = (tg_n * 4u + simd_id) * 2u;
    if (n0 >= inter_dim) return;
    bool has_n1 = (n0 + 1u) < inter_dim;

    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 4u;
    uint32_t sl0 = unit_slots[sbase + 0u];
    uint32_t sl1 = unit_slots[sbase + 1u];
    uint32_t sl2 = unit_slots[sbase + 2u];
    uint32_t sl3 = unit_slots[sbase + 3u];

    const device T* xr0 = x + (size_t)(sl0 / TOP_K) * (size_t)K;
    const device T* xr1 = x + (size_t)(sl1 / TOP_K) * (size_t)K;
    const device T* xr2 = x + (size_t)(sl2 / TOP_K) * (size_t)K;
    const device T* xr3 = x + (size_t)(sl3 / TOP_K) * (size_t)K;

    uint32_t N2 = inter_dim * 2u;
    uint32_t n_groups = K >> 6;
    bool use_hot = (raw_eid >= 0) && (is_hot_lut[(uint32_t)raw_eid] != 0u);

    float g0_0 = 0.0f, g1_0 = 0.0f, u0_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, g1_1 = 0.0f, u0_1 = 0.0f, u1_1 = 0.0f;
    float g0_2 = 0.0f, g1_2 = 0.0f, u0_2 = 0.0f, u1_2 = 0.0f;
    float g0_3 = 0.0f, g1_3 = 0.0f, u0_3 = 0.0f, u1_3 = 0.0f;

    if (use_hot) {
        uint32_t local_e = slot_lut[(uint32_t)raw_eid];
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

            #define ZMOE_D4(P) \
                fma((float)((P) & 15u), x0, fma((float)(((P) >> 4u) & 15u), x1, \
                fma((float)(((P) >> 8u) & 15u), x2, fma((float)(((P) >> 12u) & 15u), x3, \
                fma((float)(((P) >> 16u) & 15u), x4, fma((float)(((P) >> 20u) & 15u), x5, \
                fma((float)(((P) >> 24u) & 15u), x6, (float)(((P) >> 28u) & 15u) * x7)))))))
            #define ZMOE_A4(XR, G0, G1, U0, U1) { \
                vec<T, 4> v0 = *(const device vec<T, 4>*)(XR + k0); \
                vec<T, 4> v1 = *(const device vec<T, 4>*)(XR + k0 + 4u); \
                float x0 = (float)v0.x, x1 = (float)v0.y, x2 = (float)v0.z, x3 = (float)v0.w; \
                float x4 = (float)v1.x, x5 = (float)v1.y, x6 = (float)v1.z, x7 = (float)v1.w; \
                float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
                G0 = fma(ZMOE_D4(pg0), sgv0, fma(xs, bgv0, G0)); \
                G1 = fma(ZMOE_D4(pg1), sgv1, fma(xs, bgv1, G1)); \
                U0 = fma(ZMOE_D4(pu0), suv0, fma(xs, buv0, U0)); \
                U1 = fma(ZMOE_D4(pu1), suv1, fma(xs, buv1, U1)); \
            }
            ZMOE_A4(xr0, g0_0, g1_0, u0_0, u1_0)
            if (cnt > 1u) ZMOE_A4(xr1, g0_1, g1_1, u0_1, u1_1)
            if (cnt > 2u) ZMOE_A4(xr2, g0_2, g1_2, u0_2, u1_2)
            if (cnt > 3u) ZMOE_A4(xr3, g0_3, g1_3, u0_3, u1_3)
            #undef ZMOE_A4
            #undef ZMOE_D4
        }
    } else {
        uint32_t kw = K >> 4;
        const device uint32_t* base_w13;
        const device S* base_s13;
        const device S* base_z13;
        if (raw_eid >= 0) {
            uint32_t local_e = slot_lut[(uint32_t)raw_eid];
            size_t be = (size_t)local_e * (size_t)N2;
            base_w13 = cold_w13 + be * (size_t)kw;
            base_s13 = cold_s13 + be * (size_t)n_groups;
            base_z13 = cold_z13 + be * (size_t)n_groups;
        } else {
            uint32_t ar_slot = (uint32_t)(-raw_eid - 2);
            const device uint8_t* rec = (const device uint8_t*)(arena_u32 + (size_t)ar_slot * (size_t)arena_stride_u32);
            size_t w13_hi_b = (size_t)N2 * (size_t)(K >> 2);
            size_t w13_sc_b = (size_t)N2 * (size_t)(n_groups << 1);
            base_w13 = (const device uint32_t*)rec;
            base_s13 = (const device S*)(rec + w13_hi_b);
            base_z13 = (const device S*)(rec + w13_hi_b + w13_sc_b);
        }

        const device uint32_t* wg0 = base_w13 + (size_t)n0 * (size_t)kw;
        const device uint32_t* wg1 = has_n1 ? (wg0 + kw) : wg0;
        const device uint32_t* wu0 = base_w13 + (size_t)(n0 + inter_dim) * (size_t)kw;
        const device uint32_t* wu1 = has_n1 ? (wu0 + kw) : wu0;
        const device S* sg0 = base_s13 + (size_t)n0 * (size_t)n_groups;
        const device S* bg0 = base_z13 + (size_t)n0 * (size_t)n_groups;
        const device S* sg1 = has_n1 ? (sg0 + n_groups) : sg0;
        const device S* bg1 = has_n1 ? (bg0 + n_groups) : bg0;
        const device S* su0 = base_s13 + (size_t)(n0 + inter_dim) * (size_t)n_groups;
        const device S* bu0 = base_z13 + (size_t)(n0 + inter_dim) * (size_t)n_groups;
        const device S* su1 = has_n1 ? (su0 + n_groups) : su0;
        const device S* bu1 = has_n1 ? (bu0 + n_groups) : bu0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pg0 = wg0[w_i], pg1 = wg1[w_i], pu0 = wu0[w_i], pu1 = wu1[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            float r_sg0 = (float)sg0[g], r_sg1 = (float)sg1[g];
            float r_su0 = (float)su0[g], r_su1 = (float)su1[g];
            float sgv0 = 4.0f * r_sg0, bgv0 = fma(1.5f, r_sg0, (float)bg0[g]);
            float sgv1 = 4.0f * r_sg1, bgv1 = fma(1.5f, r_sg1, (float)bg1[g]);
            float suv0 = 4.0f * r_su0, buv0 = fma(1.5f, r_su0, (float)bu0[g]);
            float suv1 = 4.0f * r_su1, buv1 = fma(1.5f, r_su1, (float)bu1[g]);

            #define ZMOE_D2_4(P, SH, V) \
                fma((float)(((P) >> (SH)) & 3u), (float)(V).x, \
                fma((float)(((P) >> ((SH) + 2u)) & 3u), (float)(V).y, \
                fma((float)(((P) >> ((SH) + 4u)) & 3u), (float)(V).z, \
                    (float)(((P) >> ((SH) + 6u)) & 3u) * (float)(V).w)))
            #define ZMOE_D2_16(P) \
                (ZMOE_D2_4(P, 0u, v0) + ZMOE_D2_4(P, 8u, v1) + \
                 ZMOE_D2_4(P, 16u, v2) + ZMOE_D2_4(P, 24u, v3))
            #define ZMOE_A2(XR, G0, G1, U0, U1) { \
                vec<T, 4> v0 = *(const device vec<T, 4>*)(XR + k0); \
                vec<T, 4> v1 = *(const device vec<T, 4>*)(XR + k0 + 4u); \
                vec<T, 4> v2 = *(const device vec<T, 4>*)(XR + k0 + 8u); \
                vec<T, 4> v3 = *(const device vec<T, 4>*)(XR + k0 + 12u); \
                float xs = ((float)v0.x + (float)v0.y + (float)v0.z + (float)v0.w) + \
                           ((float)v1.x + (float)v1.y + (float)v1.z + (float)v1.w) + \
                           ((float)v2.x + (float)v2.y + (float)v2.z + (float)v2.w) + \
                           ((float)v3.x + (float)v3.y + (float)v3.z + (float)v3.w); \
                G0 = fma(ZMOE_D2_16(pg0), sgv0, fma(xs, bgv0, G0)); \
                G1 = fma(ZMOE_D2_16(pg1), sgv1, fma(xs, bgv1, G1)); \
                U0 = fma(ZMOE_D2_16(pu0), suv0, fma(xs, buv0, U0)); \
                U1 = fma(ZMOE_D2_16(pu1), suv1, fma(xs, buv1, U1)); \
            }
            ZMOE_A2(xr0, g0_0, g1_0, u0_0, u1_0)
            if (cnt > 1u) ZMOE_A2(xr1, g0_1, g1_1, u0_1, u1_1)
            if (cnt > 2u) ZMOE_A2(xr2, g0_2, g1_2, u0_2, u1_2)
            if (cnt > 3u) ZMOE_A2(xr3, g0_3, g1_3, u0_3, u1_3)
            #undef ZMOE_A2
            #undef ZMOE_D2_16
            #undef ZMOE_D2_4
        }
    }

    #define ZMOE_WSWIGLU(SL, G0, G1, U0, U1) { \
        G0 = simd_sum(G0); G1 = simd_sum(G1); U0 = simd_sum(U0); U1 = simd_sum(U1); \
        if (lane == 0u) { \
            size_t ob = (size_t)(SL) * (size_t)inter_dim + (size_t)n0; \
            out[ob] = (T)((G0 / (1.0f + exp(-G0))) * U0); \
            if (has_n1) out[ob + 1u] = (T)((G1 / (1.0f + exp(-G1))) * U1); \
        } \
    }
    ZMOE_WSWIGLU(sl0, g0_0, g1_0, u0_0, u1_0)
    if (cnt > 1u) ZMOE_WSWIGLU(sl1, g0_1, g1_1, u0_1, u1_1)
    if (cnt > 2u) ZMOE_WSWIGLU(sl2, g0_2, g1_2, u0_2, u1_2)
    if (cnt > 3u) ZMOE_WSWIGLU(sl3, g0_3, g1_3, u0_3, u1_3)
    #undef ZMOE_WSWIGLU
"""

_ZMOE_ARENA_OCTA_W2_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t arena_stride_u32 = params[2];
    uint32_t n0 = (tg_n * 4u + simd_id) * 4u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    bool has2 = (n0 + 2u) < N;
    bool has3 = (n0 + 3u) < N;

    if (u == 0u && lane == 0u) {
        uint32_t n_inv = inv_slots[0];
        for (uint32_t i = 1u; i <= n_inv; ++i) {
            size_t zb = (size_t)inv_slots[i] * (size_t)N + (size_t)n0;
            slot_out[zb] = (T)0.0f;
            if (has1) slot_out[zb + 1u] = (T)0.0f;
            if (has2) slot_out[zb + 2u] = (T)0.0f;
            if (has3) slot_out[zb + 3u] = (T)0.0f;
        }
    }

    int32_t raw_eid = unit_eids[u];
    if (raw_eid == -1) return;

    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 4u;
    uint32_t sl0 = unit_slots[sbase + 0u];
    uint32_t sl1 = unit_slots[sbase + 1u];
    uint32_t sl2 = unit_slots[sbase + 2u];
    uint32_t sl3 = unit_slots[sbase + 3u];

    const device T* ar0 = act + (size_t)sl0 * (size_t)K;
    const device T* ar1 = act + (size_t)sl1 * (size_t)K;
    const device T* ar2 = act + (size_t)sl2 * (size_t)K;
    const device T* ar3 = act + (size_t)sl3 * (size_t)K;

    uint32_t n_groups = K >> 6;
    bool use_hot = (raw_eid >= 0) && (is_hot_lut[(uint32_t)raw_eid] != 0u);

    float a0_0 = 0.0f, a1_0 = 0.0f, a2_0 = 0.0f, a3_0 = 0.0f;
    float a0_1 = 0.0f, a1_1 = 0.0f, a2_1 = 0.0f, a3_1 = 0.0f;
    float a0_2 = 0.0f, a1_2 = 0.0f, a2_2 = 0.0f, a3_2 = 0.0f;
    float a0_3 = 0.0f, a1_3 = 0.0f, a2_3 = 0.0f, a3_3 = 0.0f;

    if (use_hot) {
        uint32_t local_e = slot_lut[(uint32_t)raw_eid];
        uint32_t kw = K >> 3;
        size_t be = (size_t)local_e * (size_t)N + (size_t)n0;
        const device uint32_t* w0 = hot_w2 + be * (size_t)kw;
        const device uint32_t* w1 = has1 ? (w0 + kw) : w0;
        const device uint32_t* w2 = has2 ? (w0 + 2u * kw) : w0;
        const device uint32_t* w3 = has3 ? (w0 + 3u * kw) : w0;
        const device S* s0 = hot_s2 + be * (size_t)n_groups;
        const device S* b0 = hot_z2 + be * (size_t)n_groups;
        const device S* s1 = has1 ? (s0 + n_groups) : s0;
        const device S* b1 = has1 ? (b0 + n_groups) : b0;
        const device S* s2 = has2 ? (s0 + 2u * n_groups) : s0;
        const device S* b2 = has2 ? (b0 + 2u * n_groups) : b0;
        const device S* s3 = has3 ? (s0 + 3u * n_groups) : s0;
        const device S* b3 = has3 ? (b0 + 3u * n_groups) : b0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t p0 = w0[w_i], p1 = w1[w_i], p2 = w2[w_i], p3 = w3[w_i];
            uint32_t g = w_i >> 3, k0 = w_i << 3;
            float sv0 = (float)s0[g], bv0 = (float)b0[g];
            float sv1 = (float)s1[g], bv1 = (float)b1[g];
            float sv2 = (float)s2[g], bv2 = (float)b2[g];
            float sv3 = (float)s3[g], bv3 = (float)b3[g];

            #define ZMOE_W2_D4(P) \
                fma((float)((P) & 15u), x0, fma((float)(((P) >> 4u) & 15u), x1, \
                fma((float)(((P) >> 8u) & 15u), x2, fma((float)(((P) >> 12u) & 15u), x3, \
                fma((float)(((P) >> 16u) & 15u), x4, fma((float)(((P) >> 20u) & 15u), x5, \
                fma((float)(((P) >> 24u) & 15u), x6, (float)(((P) >> 28u) & 15u) * x7)))))))
            #define ZMOE_W2_A4(AR, A0, A1, A2, A3) { \
                vec<T, 4> v0 = *(const device vec<T, 4>*)(AR + k0); \
                vec<T, 4> v1 = *(const device vec<T, 4>*)(AR + k0 + 4u); \
                float x0 = (float)v0.x, x1 = (float)v0.y, x2 = (float)v0.z, x3 = (float)v0.w; \
                float x4 = (float)v1.x, x5 = (float)v1.y, x6 = (float)v1.z, x7 = (float)v1.w; \
                float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
                A0 = fma(ZMOE_W2_D4(p0), sv0, fma(xs, bv0, A0)); \
                A1 = fma(ZMOE_W2_D4(p1), sv1, fma(xs, bv1, A1)); \
                A2 = fma(ZMOE_W2_D4(p2), sv2, fma(xs, bv2, A2)); \
                A3 = fma(ZMOE_W2_D4(p3), sv3, fma(xs, bv3, A3)); \
            }
            ZMOE_W2_A4(ar0, a0_0, a1_0, a2_0, a3_0)
            if (cnt > 1u) ZMOE_W2_A4(ar1, a0_1, a1_1, a2_1, a3_1)
            if (cnt > 2u) ZMOE_W2_A4(ar2, a0_2, a1_2, a2_2, a3_2)
            if (cnt > 3u) ZMOE_W2_A4(ar3, a0_3, a1_3, a2_3, a3_3)
            #undef ZMOE_W2_A4
            #undef ZMOE_W2_D4
        }
    } else {
        uint32_t kw = K >> 4;
        const device uint32_t* base_w2;
        const device S* base_s2;
        const device S* base_z2;
        if (raw_eid >= 0) {
            uint32_t local_e = slot_lut[(uint32_t)raw_eid];
            size_t be = (size_t)local_e * (size_t)N;
            base_w2 = cold_w2 + be * (size_t)kw;
            base_s2 = cold_s2 + be * (size_t)n_groups;
            base_z2 = cold_z2 + be * (size_t)n_groups;
        } else {
            uint32_t ar_slot = (uint32_t)(-raw_eid - 2);
            const device uint8_t* rec = (const device uint8_t*)(arena_u32 + (size_t)ar_slot * (size_t)arena_stride_u32);
            size_t w13_hi_b = (size_t)(2u * K) * (size_t)(N >> 2);
            size_t w13_sc_b = (size_t)(2u * K) * (size_t)((N >> 6) << 1);
            size_t o_w2 = w13_hi_b + 2u * w13_sc_b;
            size_t w2_hi_b = (size_t)N * (size_t)(K >> 2);
            size_t w2_sc_b = (size_t)N * (size_t)(n_groups << 1);
            base_w2 = (const device uint32_t*)(rec + o_w2);
            base_s2 = (const device S*)(rec + o_w2 + w2_hi_b);
            base_z2 = (const device S*)(rec + o_w2 + w2_hi_b + w2_sc_b);
        }

        const device uint32_t* w0 = base_w2 + (size_t)n0 * (size_t)kw;
        const device uint32_t* w1 = has1 ? (w0 + kw) : w0;
        const device uint32_t* w2 = has2 ? (w0 + 2u * kw) : w0;
        const device uint32_t* w3 = has3 ? (w0 + 3u * kw) : w0;
        const device S* s0 = base_s2 + (size_t)n0 * (size_t)n_groups;
        const device S* b0 = base_z2 + (size_t)n0 * (size_t)n_groups;
        const device S* s1 = has1 ? (s0 + n_groups) : s0;
        const device S* b1 = has1 ? (b0 + n_groups) : b0;
        const device S* s2 = has2 ? (s0 + 2u * n_groups) : s0;
        const device S* b2 = has2 ? (b0 + 2u * n_groups) : b0;
        const device S* s3 = has3 ? (s0 + 3u * n_groups) : s0;
        const device S* b3 = has3 ? (b0 + 3u * n_groups) : b0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t p0 = w0[w_i], p1 = w1[w_i], p2 = w2[w_i], p3 = w3[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            float rs0 = (float)s0[g], rs1 = (float)s1[g], rs2 = (float)s2[g], rs3 = (float)s3[g];
            float sv0 = 4.0f * rs0, bv0 = fma(1.5f, rs0, (float)b0[g]);
            float sv1 = 4.0f * rs1, bv1 = fma(1.5f, rs1, (float)b1[g]);
            float sv2 = 4.0f * rs2, bv2 = fma(1.5f, rs2, (float)b2[g]);
            float sv3 = 4.0f * rs3, bv3 = fma(1.5f, rs3, (float)b3[g]);

            #define ZMOE_W2_D2_4(P, SH, V) \
                fma((float)(((P) >> (SH)) & 3u), (float)(V).x, \
                fma((float)(((P) >> ((SH) + 2u)) & 3u), (float)(V).y, \
                fma((float)(((P) >> ((SH) + 4u)) & 3u), (float)(V).z, \
                    (float)(((P) >> ((SH) + 6u)) & 3u) * (float)(V).w)))
            #define ZMOE_W2_D2_16(P) \
                (ZMOE_W2_D2_4(P, 0u, v0) + ZMOE_W2_D2_4(P, 8u, v1) + \
                 ZMOE_W2_D2_4(P, 16u, v2) + ZMOE_W2_D2_4(P, 24u, v3))
            #define ZMOE_W2_A2(AR, A0, A1, A2, A3) { \
                vec<T, 4> v0 = *(const device vec<T, 4>*)(AR + k0); \
                vec<T, 4> v1 = *(const device vec<T, 4>*)(AR + k0 + 4u); \
                vec<T, 4> v2 = *(const device vec<T, 4>*)(AR + k0 + 8u); \
                vec<T, 4> v3 = *(const device vec<T, 4>*)(AR + k0 + 12u); \
                float xs = ((float)v0.x + (float)v0.y + (float)v0.z + (float)v0.w) + \
                           ((float)v1.x + (float)v1.y + (float)v1.z + (float)v1.w) + \
                           ((float)v2.x + (float)v2.y + (float)v2.z + (float)v2.w) + \
                           ((float)v3.x + (float)v3.y + (float)v3.z + (float)v3.w); \
                A0 = fma(ZMOE_W2_D2_16(p0), sv0, fma(xs, bv0, A0)); \
                A1 = fma(ZMOE_W2_D2_16(p1), sv1, fma(xs, bv1, A1)); \
                A2 = fma(ZMOE_W2_D2_16(p2), sv2, fma(xs, bv2, A2)); \
                A3 = fma(ZMOE_W2_D2_16(p3), sv3, fma(xs, bv3, A3)); \
            }
            ZMOE_W2_A2(ar0, a0_0, a1_0, a2_0, a3_0)
            if (cnt > 1u) ZMOE_W2_A2(ar1, a0_1, a1_1, a2_1, a3_1)
            if (cnt > 2u) ZMOE_W2_A2(ar2, a0_2, a1_2, a2_2, a3_2)
            if (cnt > 3u) ZMOE_W2_A2(ar3, a0_3, a1_3, a2_3, a3_3)
            #undef ZMOE_W2_A2
            #undef ZMOE_W2_D2_16
            #undef ZMOE_W2_D2_4
        }
    }

    #define ZMOE_W2_WRITE(SL, A0, A1, A2, A3) { \
        A0 = simd_sum(A0); A1 = simd_sum(A1); A2 = simd_sum(A2); A3 = simd_sum(A3); \
        if (lane == 0u) { \
            float sw = (float)scores[SL]; \
            size_t ob = (size_t)(SL) * (size_t)N + (size_t)n0; \
            slot_out[ob] = (T)(A0 * sw); \
            if (has1) slot_out[ob + 1u] = (T)(A1 * sw); \
            if (has2) slot_out[ob + 2u] = (T)(A2 * sw); \
            if (has3) slot_out[ob + 3u] = (T)(A3 * sw); \
        } \
    }
    ZMOE_W2_WRITE(sl0, a0_0, a1_0, a2_0, a3_0)
    if (cnt > 1u) ZMOE_W2_WRITE(sl1, a0_1, a1_1, a2_1, a3_1)
    if (cnt > 2u) ZMOE_W2_WRITE(sl2, a0_2, a1_2, a2_2, a3_2)
    if (cnt > 3u) ZMOE_W2_WRITE(sl3, a0_3, a1_3, a2_3, a3_3)
    #undef ZMOE_W2_WRITE
"""


def _get_arena_w13_kernel() -> Any:
    k = _ARENA_KERNEL_CACHE.get("arena_w13")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_arena_octa_w13_swiglu_gs64",
            input_names=[
                "x",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "is_hot_lut",
                "slot_lut",
                "hot_w13",
                "hot_s13",
                "hot_z13",
                "cold_w13",
                "cold_s13",
                "cold_z13",
                "arena_u32",
                "params",
            ],
            output_names=["out"],
            source=_ZMOE_ARENA_OCTA_W13_SOURCE,
        )
        _ARENA_KERNEL_CACHE["arena_w13"] = k
    return k


def _get_arena_w2_kernel() -> Any:
    k = _ARENA_KERNEL_CACHE.get("arena_w2")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_arena_octa_w2_gs64",
            input_names=[
                "act",
                "scores",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "inv_slots",
                "is_hot_lut",
                "slot_lut",
                "hot_w2",
                "hot_s2",
                "hot_z2",
                "cold_w2",
                "cold_s2",
                "cold_z2",
                "arena_u32",
                "params",
            ],
            output_names=["slot_out"],
            source=_ZMOE_ARENA_OCTA_W2_SOURCE,
        )
        _ARENA_KERNEL_CACHE["arena_w2"] = k
    return k


_ZMOE_ARENA_PACK_OCTA_UNITS_SOURCE = r"""
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t num_slots = params[0];

    threadgroup int32_t tg_e[1024];
    threadgroup uint8_t tg_leader[1024];
    threadgroup uint16_t tg_uid[1024];

    for (uint32_t s = tid; s < 1024u; s += 256u) {
        int32_t my_e = -1;
        if (s < num_slots) {
            int32_t raw_e = expert_ids[s];
            float sc = (float)scores[s];
            if (raw_e != -1 && sc != 0.0f) {
                my_e = raw_e;
            }
        }
        tg_e[s] = my_e;
        tg_leader[s] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = tid; s < num_slots; s += 256u) {
        int32_t my_e = tg_e[s];
        if (my_e != -1) {
            uint32_t occ = 0u;
            for (uint32_t j = 0u; j < s; ++j) {
                if (tg_e[j] == my_e) {
                    occ += 1u;
                }
            }
            if ((occ & 3u) == 0u) {
                tg_leader[s] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint16_t u_cur = 0u;
        uint16_t inv_cur = 0u;
        for (uint32_t s = 0u; s < num_slots; ++s) {
            if (tg_e[s] == -1) {
                inv_cur += 1u;
                inv_slots[inv_cur] = (uint32_t)s;
            } else if (tg_leader[s] != 0u) {
                tg_uid[s] = u_cur;
                u_cur += 1u;
            }
        }
        inv_slots[0] = (uint32_t)inv_cur;
        for (uint32_t u = u_cur; u < num_slots; ++u) {
            unit_eids[u] = -1;
            unit_cnt[u] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = tid; s < num_slots; s += 256u) {
        if (tg_leader[s] != 0u) {
            int32_t my_e = tg_e[s];
            uint32_t u = (uint32_t)tg_uid[s];
            unit_eids[u] = my_e;
            uint32_t c = 0u;
            uint32_t base = u * 4u;
            for (uint32_t j = s; j < num_slots && c < 4u; ++j) {
                if (tg_e[j] == my_e) {
                    unit_slots[base + c] = (uint32_t)j;
                    c += 1u;
                }
            }
            for (uint32_t r = c; r < 4u; ++r) {
                unit_slots[base + r] = unit_slots[base];
            }
            unit_cnt[u] = (uint16_t)c;
        }
    }
"""


def _get_arena_pack_octa_kernel() -> Any:
    k = _ARENA_KERNEL_CACHE.get("arena_pack_octa")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_arena_pack_octa_units",
            input_names=["expert_ids", "scores", "params"],
            output_names=["unit_eids", "unit_slots", "unit_cnt", "inv_slots"],
            source=_ZMOE_ARENA_PACK_OCTA_UNITS_SOURCE,
        )
        _ARENA_KERNEL_CACHE["arena_pack_octa"] = k
    return k


_ZMOE_ARENA_RING_OCTA_W13_SOURCE = (
    """
    uint32_t mu = params[4];
    const device int32_t* unit_eids = (const device int32_t*)(meta_row + 4u);
    const device uint32_t* unit_slots = meta_row + 4u + mu;
    const device uint32_t* unit_cnt = meta_row + 4u + 5u * mu;
"""
    + _ZMOE_ARENA_OCTA_W13_SOURCE
)

_ZMOE_ARENA_RING_OCTA_W2_SOURCE = (
    """
    uint32_t mu = params[3];
    uint32_t n_inv = meta_row[1];
    const device int32_t* unit_eids = (const device int32_t*)(meta_row + 4u);
    const device uint32_t* unit_slots = meta_row + 4u + mu;
    const device uint32_t* unit_cnt = meta_row + 4u + 5u * mu;
    const device uint32_t* inv_slots = meta_row + 4u + 6u * mu;
    const device float* scores = (const device float*)(meta_row + 4u + 7u * mu);
"""
    + _ZMOE_ARENA_OCTA_W2_SOURCE.replace(
        "uint32_t n_inv = inv_slots[0];\n        for (uint32_t i = 1u; i <= n_inv; ++i)",
        "for (uint32_t i = 0u; i < n_inv; ++i)",
    )
)


def _get_arena_ring_w13_kernel() -> Any:
    k = _ARENA_KERNEL_CACHE.get("arena_ring_w13")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_arena_ring_octa_w13_swiglu_gs64",
            input_names=[
                "x",
                "meta_row",
                "is_hot_lut",
                "slot_lut",
                "hot_w13",
                "hot_s13",
                "hot_z13",
                "cold_w13",
                "cold_s13",
                "cold_z13",
                "arena_u32",
                "params",
            ],
            output_names=["out"],
            source=_ZMOE_ARENA_RING_OCTA_W13_SOURCE,
        )
        _ARENA_KERNEL_CACHE["arena_ring_w13"] = k
    return k


def _get_arena_ring_w2_kernel() -> Any:
    k = _ARENA_KERNEL_CACHE.get("arena_ring_w2")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_arena_ring_octa_w2_gs64",
            input_names=[
                "act",
                "meta_row",
                "is_hot_lut",
                "slot_lut",
                "hot_w2",
                "hot_s2",
                "hot_z2",
                "cold_w2",
                "cold_s2",
                "cold_z2",
                "arena_u32",
                "params",
            ],
            output_names=["slot_out"],
            source=_ZMOE_ARENA_RING_OCTA_W2_SOURCE,
        )
        _ARENA_KERNEL_CACHE["arena_ring_w2"] = k
    return k


def metal_moe_2plus2_arena_forward(
    x: Any,
    encoded_ids: Any,
    scores: Any,
    bank: Metal2Plus2LayerBank,
    arena_u32: Any,
    arena_stride_u32: int,
    *,
    meta_ring: Any | None = None,
    meta_ring_mx: Any | None = None,
    layer_idx: int = 0,
    shared_out: Any | None = None,
    shared_gate_logit: Any | None = None,
    residual: Any | None = None,
) -> Any:
    """Unified zero-copy Mode B Metal MoE FFN (`M = 1..4096`, `0` stage copies, shared ring + GPU-only fast path)."""
    if not HAS_MLX:
        raise RuntimeError("MLX is required for metal_moe_2plus2_arena_forward")

    orig_prefix = x.shape[:-1]
    k_dim = bank.hidden_dim
    inter_dim = bank.inter_dim
    top_k = int(encoded_ids.shape[-1])

    x_2d = x.reshape(-1, k_dim)
    num_tok = int(x_2d.shape[0])
    num_slots = num_tok * top_k
    n_tg_w13 = (inter_dim + 7) // 8
    n_tg_w2 = (k_dim + 15) // 16

    from zeromoe.blocks import linear_norm as _ln

    if _ln._MLX_DENSE_DETERMINISTIC and 1 < num_tok <= 16:
        e_mat = encoded_ids.reshape(num_tok, top_k)
        s_mat = scores.reshape(num_tok, top_k)
        sh_mat = shared_out.reshape(num_tok, k_dim) if shared_out is not None else None
        g_mat = shared_gate_logit.reshape(num_tok, -1) if shared_gate_logit is not None else None
        r_mat = residual.reshape(num_tok, k_dim) if residual is not None else None
        parts = [
            metal_moe_2plus2_arena_forward(
                x_2d[s : s + 1],
                e_mat[s : s + 1],
                s_mat[s : s + 1],
                bank,
                arena_u32,
                arena_stride_u32,
                shared_out=sh_mat[s : s + 1] if sh_mat is not None else None,
                shared_gate_logit=g_mat[s : s + 1] if g_mat is not None else None,
                residual=r_mat[s : s + 1] if r_mat is not None else None,
            )
            for s in range(num_tok)
        ]
        return mx.concatenate(parts, axis=0).reshape(*orig_prefix, k_dim)

    if not isinstance(encoded_ids, np.ndarray):
        if num_slots > 1024:
            chunk_tok = max(1, 1024 // max(1, top_k))
            e_mat = encoded_ids.reshape(num_tok, top_k)
            s_mat = scores.reshape(num_tok, top_k)
            sh_mat = shared_out.reshape(num_tok, k_dim) if shared_out is not None else None
            g_mat = shared_gate_logit.reshape(num_tok, -1) if shared_gate_logit is not None else None
            r_mat = residual.reshape(num_tok, k_dim) if residual is not None else None
            parts = [
                metal_moe_2plus2_arena_forward(
                    x_2d[s : s + chunk_tok],
                    e_mat[s : s + chunk_tok],
                    s_mat[s : s + chunk_tok],
                    bank,
                    arena_u32,
                    arena_stride_u32,
                    shared_out=sh_mat[s : s + chunk_tok] if sh_mat is not None else None,
                    shared_gate_logit=g_mat[s : s + chunk_tok] if g_mat is not None else None,
                    residual=r_mat[s : s + chunk_tok] if r_mat is not None else None,
                )
                for s in range(0, num_tok, chunk_tok)
            ]
            return mx.concatenate(parts, axis=0).reshape(*orig_prefix, k_dim)

        e_flat = encoded_ids.reshape(-1).astype(mx.int32)
        sc_flat = scores.reshape(-1).astype(x.dtype)
        p_pack = _get_params(num_slots)
        unit_eids, unit_slots, unit_cnt, inv_slots = _get_arena_pack_octa_kernel()(
            inputs=[e_flat, sc_flat, p_pack],
            template=[("T", x.dtype)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(num_slots,), (num_slots * 4,), (num_slots,), (num_slots + 1,)],
            output_dtypes=[mx.int32, mx.uint32, mx.uint16, mx.uint32],
        )
        p_w13 = _get_params(inter_dim, k_dim, top_k, int(arena_stride_u32))
        (act_flat,) = _get_arena_w13_kernel()(
            inputs=[
                x_2d,
                unit_eids,
                unit_slots,
                unit_cnt,
                bank.is_hot_lut,
                bank.slot_lut,
                bank.hot_w13,
                bank.hot_s13,
                bank.hot_z13,
                bank.cold_w13,
                bank.cold_s13,
                bank.cold_z13,
                arena_u32,
                p_w13,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s13.dtype)],
            grid=(n_tg_w13 * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, inter_dim)],
            output_dtypes=[x.dtype],
        )
        p_w2 = _get_params(k_dim, inter_dim, int(arena_stride_u32))
        (slot_out,) = _get_arena_w2_kernel()(
            inputs=[
                act_flat,
                sc_flat,
                unit_eids,
                unit_slots,
                unit_cnt,
                inv_slots,
                bank.is_hot_lut,
                bank.slot_lut,
                bank.hot_w2,
                bank.hot_s2,
                bank.hot_z2,
                bank.cold_w2,
                bank.cold_s2,
                bank.cold_z2,
                arena_u32,
                p_w2,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s2.dtype)],
            grid=(n_tg_w2 * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, k_dim)],
            output_dtypes=[x.dtype],
        )
        out_2d = metal_w2_slot_sum_epilogue(
            slot_out,
            num_tok,
            top_k,
            k_dim,
            dtype=x.dtype,
            shared_out=shared_out,
            shared_gate_logit=shared_gate_logit,
            residual=residual,
        )
        return out_2d.reshape(*orig_prefix, k_dim)

    ids_c = np.ascontiguousarray(encoded_ids, dtype=np.int32).reshape(-1)
    sc_f32 = np.ascontiguousarray(scores, dtype=np.float32).reshape(-1)

    if meta_ring is not None and meta_ring_mx is not None:
        n_units, meta_offset_u32, max_units = meta_ring.pack_layer_from_ptrs(
            int(layer_idx),
            ids_c.ctypes.data,
            sc_f32.ctypes.data,
            num_slots,
        )
        if n_units == 0:
            out_z = mx.zeros_like(x_2d)
            if shared_out is not None:
                sh_v = shared_out.reshape(num_tok, k_dim).astype(x.dtype)
                if shared_gate_logit is not None:
                    sh_v = sh_v * mx.sigmoid(shared_gate_logit.reshape(num_tok, 1).astype(x.dtype))
                out_z = out_z + sh_v
            if residual is not None:
                out_z = out_z + residual.reshape(num_tok, k_dim).astype(x.dtype)
            return out_z.reshape(*orig_prefix, k_dim)

        meta_row_mx = meta_ring_mx[meta_offset_u32 : meta_offset_u32 + meta_ring.row_stride_u32()]
        p_w13 = _get_params(inter_dim, k_dim, top_k, int(arena_stride_u32), int(max_units))
        (act_flat,) = _get_arena_ring_w13_kernel()(
            inputs=[
                x_2d,
                meta_row_mx,
                bank.is_hot_lut,
                bank.slot_lut,
                bank.hot_w13,
                bank.hot_s13,
                bank.hot_z13,
                bank.cold_w13,
                bank.cold_s13,
                bank.cold_z13,
                arena_u32,
                p_w13,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s13.dtype)],
            grid=(n_tg_w13 * 128, n_units, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, inter_dim)],
            output_dtypes=[x.dtype],
        )
        p_w2 = _get_params(k_dim, inter_dim, int(arena_stride_u32), int(max_units))
        (slot_out,) = _get_arena_ring_w2_kernel()(
            inputs=[
                act_flat,
                meta_row_mx,
                bank.is_hot_lut,
                bank.slot_lut,
                bank.hot_w2,
                bank.hot_s2,
                bank.hot_z2,
                bank.cold_w2,
                bank.cold_s2,
                bank.cold_z2,
                arena_u32,
                p_w2,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s2.dtype)],
            grid=(n_tg_w2 * 128, n_units, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, k_dim)],
            output_dtypes=[x.dtype],
        )
        out_2d = metal_w2_slot_sum_epilogue(
            slot_out,
            num_tok,
            top_k,
            k_dim,
            dtype=x.dtype,
            shared_out=shared_out,
            shared_gate_logit=shared_gate_logit,
            residual=residual,
        )
        return out_2d.reshape(*orig_prefix, k_dim)

    n_units, b_eids, b_slots, b_cnt, b_inv = py_pack_moe_octa_units(ids_c.tobytes(), sc_f32.tobytes())
    if n_units == 0:
        out_z = mx.zeros_like(x_2d)
        if shared_out is not None:
            sh_v = shared_out.reshape(num_tok, k_dim).astype(x.dtype)
            if shared_gate_logit is not None:
                sh_v = sh_v * mx.sigmoid(shared_gate_logit.reshape(num_tok, 1).astype(x.dtype))
            out_z = out_z + sh_v
        if residual is not None:
            out_z = out_z + residual.reshape(num_tok, k_dim).astype(x.dtype)
        return out_z.reshape(*orig_prefix, k_dim)

    unit_eids = mx.array(np.frombuffer(b_eids, dtype=np.int32))
    unit_slots = mx.array(np.frombuffer(b_slots, dtype=np.uint32))
    unit_cnt = mx.array(np.frombuffer(b_cnt, dtype=np.uint16))
    inv_slots = mx.array(np.frombuffer(b_inv, dtype=np.uint32))
    sc_flat = mx.array(sc_f32).astype(x.dtype)

    p_w13 = _get_params(inter_dim, k_dim, top_k, int(arena_stride_u32))
    (act_flat,) = _get_arena_w13_kernel()(
        inputs=[
            x_2d,
            unit_eids,
            unit_slots,
            unit_cnt,
            bank.is_hot_lut,
            bank.slot_lut,
            bank.hot_w13,
            bank.hot_s13,
            bank.hot_z13,
            bank.cold_w13,
            bank.cold_s13,
            bank.cold_z13,
            arena_u32,
            p_w13,
        ],
        template=[("T", x.dtype), ("S", bank.hot_s13.dtype)],
        grid=(n_tg_w13 * 128, n_units, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_slots, inter_dim)],
        output_dtypes=[x.dtype],
    )

    p_w2 = _get_params(k_dim, inter_dim, int(arena_stride_u32))
    (slot_out,) = _get_arena_w2_kernel()(
        inputs=[
            act_flat,
            sc_flat,
            unit_eids,
            unit_slots,
            unit_cnt,
            inv_slots,
            bank.is_hot_lut,
            bank.slot_lut,
            bank.hot_w2,
            bank.hot_s2,
            bank.hot_z2,
            bank.cold_w2,
            bank.cold_s2,
            bank.cold_z2,
            arena_u32,
            p_w2,
        ],
        template=[("T", x.dtype), ("S", bank.hot_s2.dtype)],
        grid=(n_tg_w2 * 128, n_units, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_slots, k_dim)],
        output_dtypes=[x.dtype],
    )
    out_2d = metal_w2_slot_sum_epilogue(
        slot_out,
        num_tok,
        top_k,
        k_dim,
        dtype=x.dtype,
        shared_out=shared_out,
        shared_gate_logit=shared_gate_logit,
        residual=residual,
    )
    return out_2d.reshape(*orig_prefix, k_dim)


def metal_moe_2p1p1_arena_forward(
    x: Any,
    encoded_ids: Any,
    scores: Any,
    bank: Metal2p1p1LayerBank,
    arena_u32: Any | None = None,
    arena_stride_u32: int = 0,
    *,
    plane_mode: int = 2,
    arena_v2_mode: int = 0,
    backend: str | None = None,
    shared_out: Any | None = None,
    shared_gate_logit: Any | None = None,
    residual: Any | None = None,
) -> Any:
    """Unified `.zmoe v2` `2+1+1` + `FP16` outlier Arena forward (`Metal 4 NAX` or `simdgroup_matrix`)."""
    if not HAS_MLX:
        raise RuntimeError("MLX is required for metal_moe_2p1p1_arena_forward")
    eids_mx = encoded_ids if not isinstance(encoded_ids, np.ndarray) else mx.array(encoded_ids, dtype=mx.int32)
    sc_mx = scores if not isinstance(scores, np.ndarray) else mx.array(scores, dtype=x.dtype)
    return metal_moe_2p1p1_forward(
        x,
        eids_mx,
        sc_mx,
        bank,
        plane_mode=plane_mode,
        backend=backend,
        arena_u32=arena_u32,
        arena_stride_u32=arena_stride_u32,
        arena_v2_mode=arena_v2_mode,
        shared_out=shared_out,
        shared_gate_logit=shared_gate_logit,
        residual=residual,
    )


__all__ = [
    "detect_apple_metal_nax_support",
    "get_apple_metal_backend_label",
    "metal_moe_2p1p1_arena_forward",
    "metal_moe_2plus2_arena_forward",
]
