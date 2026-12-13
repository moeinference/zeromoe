"""Apple Silicon Metal Shaders for Progressive `2+2` Bit-Plane MoE (`G=64`) & Fused `GatedDeltaNet`.

Combines:
1. `zmoe_pack_octa_units` + `zmoe_octa_w13_2plus2` + `zmoe_octa_w2_2plus2`: Zero-Permutation Unique-Expert
   Octa-Coalescing across BOTH `W13` (`gate+up`) AND `W2` (`down_proj`) for speculative verification
   (`2 <= M <= 16`, `M * top_k <= 256`), reading each unique expert strictly ONCE per <=8-token group
   with `vec<T, 4>` 128-bit vectorized loads and unrolled constant-shift 2-bit/4-bit extractors (`0` atomics).
2. `zmoe_per_slot_w13_2plus2` + `zmoe_per_slot_w2_2plus2`: zero-divergence parallel-slot execution for
   `M = 1` (`8x–10x` higher GPU core parallelism on `W2` vs sequential per-token loops) and prefill `>256`.
3. `zmoe_gdn_scan_f32`: single-launch register-resident `GatedDeltaNet` recurrent state scan (`1` SIMD group
   per `v_row`, hardware `simd_sum`, optional O(1) speculative ring-buffer snapshot output).
4. `zmoe_pack_mat8_units` + `zmoe_simdmat_w13_2plus2` + `zmoe_simdmat_w2_2plus2`: Metal `simdgroup_matrix 8x8`
   (`<metal_simdgroup_matrix>`) hardware multiply-accumulate for `M >= 4` unique-expert groups.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from zeromoe.hw_profile import detect_apple_metal_nax_support, get_apple_metal_backend_label

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:  # pragma: no cover
    mx = None  # type: ignore[assignment]
    HAS_MLX = False

_KERNEL_CACHE: dict[str, Any] = {}
_PARAMS_CACHE: dict[tuple[int, ...], Any] = {}
_METAL_BUCKET_SIMDMAT: dict[int, bool] = {}
_METAL_ALLOW_SIMDMAT: bool = True


def set_metal_simdmat_enabled(enabled: bool) -> None:
    """Global enable/disable switch for Metal `simdgroup_matrix 8x8` (`<metal_simdgroup_matrix>`) MoE."""
    global _METAL_ALLOW_SIMDMAT
    _METAL_ALLOW_SIMDMAT = bool(enabled)


def set_metal_bucket_simdmat(m_tok: int, use_simdmat: bool) -> bool:
    """Pin Metal `simdgroup_matrix 8x8` vs `octa-dedup` 2+2 MoE kernel for speculative/prefill bucket `m_tok`."""
    m = int(m_tok)
    val = False if m < 4 else bool(use_simdmat)
    prev = _METAL_BUCKET_SIMDMAT.get(m)
    _METAL_BUCKET_SIMDMAT[m] = val
    return prev != val


def select_metal_moe_bucket_kernel_deterministic(
    m_bucket: int,
    num_experts: int,
    top_k: int,
    inter_dim: int,
) -> str:
    """Deterministic Apple Metal MoE kernel selector (`per_slot` | `octa_dedup` | `simdgroup_matrix`)."""
    m = int(m_bucket)
    if m <= 1:
        return "per_slot"
    if m < 32 or (not _METAL_ALLOW_SIMDMAT) or int(inter_dim) < 32:
        return "octa_dedup"
    total_slots = m * max(1, int(top_k))
    n_exp = max(1, int(num_experts))
    if m >= 32 and total_slots >= 4 * n_exp:
        return "simdgroup_matrix"
    return "octa_dedup"


def _get_params(*vals: int) -> Any:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        _PARAMS_CACHE[key] = arr
    return arr


_ZMOE_PACK_OCTA_UNITS_SOURCE = r"""
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t num_slots = params[0];

    threadgroup int32_t tg_e[256];
    threadgroup uint8_t tg_leader[256];
    threadgroup uint16_t tg_uid[256];

    int32_t my_e = -1;
    if (tid < num_slots) {
        int32_t raw_e = expert_ids[tid];
        float sc = (float)scores[tid];
        if (raw_e >= 0 && sc != 0.0f) {
            my_e = raw_e;
        }
    }
    tg_e[tid] = my_e;
    tg_leader[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < num_slots && my_e >= 0) {
        uint32_t occ = 0u;
        for (uint32_t j = 0u; j < tid; ++j) {
            if (tg_e[j] == my_e) {
                occ += 1u;
            }
        }
        if ((occ & 3u) == 0u) {
            tg_leader[tid] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint16_t u_cur = 0u;
        uint16_t inv_cur = 0u;
        for (uint32_t s = 0u; s < num_slots; ++s) {
            if (tg_e[s] < 0) {
                inv_cur += 1u;
                inv_slots[inv_cur] = (uint16_t)s;
            } else if (tg_leader[s] != 0u) {
                tg_uid[s] = u_cur;
                u_cur += 1u;
            }
        }
        inv_slots[0] = inv_cur;
        for (uint32_t u = u_cur; u < num_slots; ++u) {
            unit_eids[u] = -1;
            unit_cnt[u] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < num_slots && tg_leader[tid] != 0u) {
        uint32_t u = (uint32_t)tg_uid[tid];
        unit_eids[u] = my_e;
        uint32_t c = 0u;
        uint32_t base = u * 4u;
        for (uint32_t j = tid; j < num_slots && c < 4u; ++j) {
            if (tg_e[j] == my_e) {
                unit_slots[base + c] = (uint16_t)j;
                c += 1u;
            }
        }
        for (uint32_t r = c; r < 4u; ++r) {
            unit_slots[base + r] = unit_slots[base];
        }
        unit_cnt[u] = (uint16_t)c;
    }
"""


_ZMOE_OCTA_W13_SWIGLU_2PLUS2_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    int32_t raw_eid = unit_eids[u];
    if (raw_eid < 0) return;

    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t n0 = (tg_n * 4u + simd_id) * 2u;
    if (n0 >= inter_dim) return;
    bool has_n1 = (n0 + 1u) < inter_dim;

    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 4u;
    uint16_t sl0 = unit_slots[sbase + 0u];
    uint16_t sl1 = unit_slots[sbase + 1u];
    uint16_t sl2 = unit_slots[sbase + 2u];
    uint16_t sl3 = unit_slots[sbase + 3u];

    const device T* xr0 = x + (size_t)(sl0 / TOP_K) * (size_t)K;
    const device T* xr1 = x + (size_t)(sl1 / TOP_K) * (size_t)K;
    const device T* xr2 = x + (size_t)(sl2 / TOP_K) * (size_t)K;
    const device T* xr3 = x + (size_t)(sl3 / TOP_K) * (size_t)K;

    uint32_t expert_id = (uint32_t)raw_eid;
    uint32_t N2 = inter_dim * 2u;
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];
    uint32_t use_nested_lo = params[3];
    int32_t lo_slot = (use_nested_lo != 0u) ? lo_slot_map[expert_id] : -1;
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
    } else if (lo_slot >= 0) {
        uint32_t kw = K >> 4;
        size_t be = (size_t)local_e * (size_t)N2;
        size_t be_lo = (size_t)lo_slot * (size_t)N2;
        const device uint32_t* wg0 = cold_w13 + (be + (size_t)n0) * (size_t)kw;
        const device uint32_t* wg1 = has_n1 ? (wg0 + kw) : wg0;
        const device uint32_t* wu0 = cold_w13 + (be + (size_t)(n0 + inter_dim)) * (size_t)kw;
        const device uint32_t* wu1 = has_n1 ? (wu0 + kw) : wu0;
        const device uint32_t* wgl0 = cold_lo_w13 + (be_lo + (size_t)n0) * (size_t)kw;
        const device uint32_t* wgl1 = has_n1 ? (wgl0 + kw) : wgl0;
        const device uint32_t* wul0 = cold_lo_w13 + (be_lo + (size_t)(n0 + inter_dim)) * (size_t)kw;
        const device uint32_t* wul1 = has_n1 ? (wul0 + kw) : wul0;
        const device S* sg0 = cold_s13 + (be + (size_t)n0) * (size_t)n_groups;
        const device S* bg0 = cold_z13 + (be + (size_t)n0) * (size_t)n_groups;
        const device S* sg1 = has_n1 ? (sg0 + n_groups) : sg0;
        const device S* bg1 = has_n1 ? (bg0 + n_groups) : bg0;
        const device S* su0 = cold_s13 + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* bu0 = cold_z13 + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* su1 = has_n1 ? (su0 + n_groups) : su0;
        const device S* bu1 = has_n1 ? (bu0 + n_groups) : bu0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pgh0 = wg0[w_i], pgh1 = wg1[w_i], puh0 = wu0[w_i], puh1 = wu1[w_i];
            uint32_t pgl0 = wgl0[w_i], pgl1 = wgl1[w_i], pul0 = wul0[w_i], pul1 = wul1[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            float sgv0 = (float)sg0[g], bgv0 = (float)bg0[g];
            float sgv1 = (float)sg1[g], bgv1 = (float)bg1[g];
            float suv0 = (float)su0[g], buv0 = (float)bu0[g];
            float suv1 = (float)su1[g], buv1 = (float)bu1[g];

            #define ZMOE_D22_Q(PH, PL, SH) ((float)(((((PH) >> (SH)) & 3u) << 2) | (((PL) >> (SH)) & 3u)))
            #define ZMOE_D22_8(PH, PL, BSH, VA, VB) \
                fma(ZMOE_D22_Q(PH, PL, (BSH) + 0u), (float)(VA).x, \
                fma(ZMOE_D22_Q(PH, PL, (BSH) + 2u), (float)(VA).y, \
                fma(ZMOE_D22_Q(PH, PL, (BSH) + 4u), (float)(VA).z, \
                fma(ZMOE_D22_Q(PH, PL, (BSH) + 6u), (float)(VA).w, \
                fma(ZMOE_D22_Q(PH, PL, (BSH) + 8u), (float)(VB).x, \
                fma(ZMOE_D22_Q(PH, PL, (BSH) + 10u), (float)(VB).y, \
                fma(ZMOE_D22_Q(PH, PL, (BSH) + 12u), (float)(VB).z, \
                    ZMOE_D22_Q(PH, PL, (BSH) + 14u) * (float)(VB).w)))))))
            #define ZMOE_A22(XR, G0, G1, U0, U1) { \
                vec<T, 4> v0 = *(const device vec<T, 4>*)(XR + k0); \
                vec<T, 4> v1 = *(const device vec<T, 4>*)(XR + k0 + 4u); \
                vec<T, 4> v2 = *(const device vec<T, 4>*)(XR + k0 + 8u); \
                vec<T, 4> v3 = *(const device vec<T, 4>*)(XR + k0 + 12u); \
                float xs_a = ((float)v0.x + (float)v0.y) + ((float)v0.z + (float)v0.w) + \
                             ((float)v1.x + (float)v1.y) + ((float)v1.z + (float)v1.w); \
                G0 = fma(ZMOE_D22_8(pgh0, pgl0, 0u, v0, v1), sgv0, fma(xs_a, bgv0, G0)); \
                G1 = fma(ZMOE_D22_8(pgh1, pgl1, 0u, v0, v1), sgv1, fma(xs_a, bgv1, G1)); \
                U0 = fma(ZMOE_D22_8(puh0, pul0, 0u, v0, v1), suv0, fma(xs_a, buv0, U0)); \
                U1 = fma(ZMOE_D22_8(puh1, pul1, 0u, v0, v1), suv1, fma(xs_a, buv1, U1)); \
                float xs_b = ((float)v2.x + (float)v2.y) + ((float)v2.z + (float)v2.w) + \
                             ((float)v3.x + (float)v3.y) + ((float)v3.z + (float)v3.w); \
                G0 = fma(ZMOE_D22_8(pgh0, pgl0, 16u, v2, v3), sgv0, fma(xs_b, bgv0, G0)); \
                G1 = fma(ZMOE_D22_8(pgh1, pgl1, 16u, v2, v3), sgv1, fma(xs_b, bgv1, G1)); \
                U0 = fma(ZMOE_D22_8(puh0, pul0, 16u, v2, v3), suv0, fma(xs_b, buv0, U0)); \
                U1 = fma(ZMOE_D22_8(puh1, pul1, 16u, v2, v3), suv1, fma(xs_b, buv1, U1)); \
            }
            ZMOE_A22(xr0, g0_0, g1_0, u0_0, u1_0)
            if (cnt > 1u) ZMOE_A22(xr1, g0_1, g1_1, u0_1, u1_1)
            if (cnt > 2u) ZMOE_A22(xr2, g0_2, g1_2, u0_2, u1_2)
            if (cnt > 3u) ZMOE_A22(xr3, g0_3, g1_3, u0_3, u1_3)
            #undef ZMOE_A22
            #undef ZMOE_D22_8
            #undef ZMOE_D22_Q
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


_ZMOE_OCTA_W2_2PLUS2_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t n0 = (tg_n * 4u + simd_id) * 4u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    bool has2 = (n0 + 2u) < N;
    bool has3 = (n0 + 3u) < N;

    if (u == 0u && lane == 0u) {
        uint32_t n_inv = (uint32_t)inv_slots[0];
        for (uint32_t i = 1u; i <= n_inv; ++i) {
            size_t zb = (size_t)inv_slots[i] * (size_t)N + (size_t)n0;
            slot_out[zb] = (T)0.0f;
            if (has1) slot_out[zb + 1u] = (T)0.0f;
            if (has2) slot_out[zb + 2u] = (T)0.0f;
            if (has3) slot_out[zb + 3u] = (T)0.0f;
        }
    }

    int32_t raw_eid = unit_eids[u];
    if (raw_eid < 0) return;

    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 4u;
    uint16_t sl0 = unit_slots[sbase + 0u];
    uint16_t sl1 = unit_slots[sbase + 1u];
    uint16_t sl2 = unit_slots[sbase + 2u];
    uint16_t sl3 = unit_slots[sbase + 3u];

    const device T* ar0 = act + (size_t)sl0 * (size_t)K;
    const device T* ar1 = act + (size_t)sl1 * (size_t)K;
    const device T* ar2 = act + (size_t)sl2 * (size_t)K;
    const device T* ar3 = act + (size_t)sl3 * (size_t)K;

    uint32_t expert_id = (uint32_t)raw_eid;
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];
    uint32_t use_nested_lo = params[2];
    int32_t lo_slot = (use_nested_lo != 0u) ? lo_slot_map[expert_id] : -1;
    uint32_t n_groups = K >> 6;

    float a0_0 = 0.0f, a1_0 = 0.0f, a2_0 = 0.0f, a3_0 = 0.0f;
    float a0_1 = 0.0f, a1_1 = 0.0f, a2_1 = 0.0f, a3_1 = 0.0f;
    float a0_2 = 0.0f, a1_2 = 0.0f, a2_2 = 0.0f, a3_2 = 0.0f;
    float a0_3 = 0.0f, a1_3 = 0.0f, a2_3 = 0.0f, a3_3 = 0.0f;

    if (is_hot != 0u) {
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
    } else if (lo_slot >= 0) {
        uint32_t kw = K >> 4;
        size_t be = (size_t)local_e * (size_t)N + (size_t)n0;
        size_t be_lo = (size_t)lo_slot * (size_t)N + (size_t)n0;
        const device uint32_t* w0 = cold_w2 + be * (size_t)kw;
        const device uint32_t* w1 = has1 ? (w0 + kw) : w0;
        const device uint32_t* w2 = has2 ? (w0 + 2u * kw) : w0;
        const device uint32_t* w3 = has3 ? (w0 + 3u * kw) : w0;
        const device uint32_t* wl0 = cold_lo_w2 + be_lo * (size_t)kw;
        const device uint32_t* wl1 = has1 ? (wl0 + kw) : wl0;
        const device uint32_t* wl2 = has2 ? (wl0 + 2u * kw) : wl0;
        const device uint32_t* wl3 = has3 ? (wl0 + 3u * kw) : wl0;
        const device S* s0 = cold_s2 + be * (size_t)n_groups;
        const device S* b0 = cold_z2 + be * (size_t)n_groups;
        const device S* s1 = has1 ? (s0 + n_groups) : s0;
        const device S* b1 = has1 ? (b0 + n_groups) : b0;
        const device S* s2 = has2 ? (s0 + 2u * n_groups) : s0;
        const device S* b2 = has2 ? (b0 + 2u * n_groups) : b0;
        const device S* s3 = has3 ? (s0 + 3u * n_groups) : s0;
        const device S* b3 = has3 ? (b0 + 3u * n_groups) : b0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t ph0 = w0[w_i], ph1 = w1[w_i], ph2 = w2[w_i], ph3 = w3[w_i];
            uint32_t pl0 = wl0[w_i], pl1 = wl1[w_i], pl2 = wl2[w_i], pl3 = wl3[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            float sv0 = (float)s0[g], bv0 = (float)b0[g];
            float sv1 = (float)s1[g], bv1 = (float)b1[g];
            float sv2 = (float)s2[g], bv2 = (float)b2[g];
            float sv3 = (float)s3[g], bv3 = (float)b3[g];

            #define ZMOE_W2_D22_Q(PH, PL, SH) ((float)(((((PH) >> (SH)) & 3u) << 2) | (((PL) >> (SH)) & 3u)))
            #define ZMOE_W2_D22_8(PH, PL, BSH, VA, VB) \
                fma(ZMOE_W2_D22_Q(PH, PL, (BSH) + 0u), (float)(VA).x, \
                fma(ZMOE_W2_D22_Q(PH, PL, (BSH) + 2u), (float)(VA).y, \
                fma(ZMOE_W2_D22_Q(PH, PL, (BSH) + 4u), (float)(VA).z, \
                fma(ZMOE_W2_D22_Q(PH, PL, (BSH) + 6u), (float)(VA).w, \
                fma(ZMOE_W2_D22_Q(PH, PL, (BSH) + 8u), (float)(VB).x, \
                fma(ZMOE_W2_D22_Q(PH, PL, (BSH) + 10u), (float)(VB).y, \
                fma(ZMOE_W2_D22_Q(PH, PL, (BSH) + 12u), (float)(VB).z, \
                    ZMOE_W2_D22_Q(PH, PL, (BSH) + 14u) * (float)(VB).w)))))))
            #define ZMOE_W2_A22(AR, A0, A1, A2, A3) { \
                vec<T, 4> v0 = *(const device vec<T, 4>*)(AR + k0); \
                vec<T, 4> v1 = *(const device vec<T, 4>*)(AR + k0 + 4u); \
                vec<T, 4> v2 = *(const device vec<T, 4>*)(AR + k0 + 8u); \
                vec<T, 4> v3 = *(const device vec<T, 4>*)(AR + k0 + 12u); \
                float xs_a = ((float)v0.x + (float)v0.y) + ((float)v0.z + (float)v0.w) + \
                             ((float)v1.x + (float)v1.y) + ((float)v1.z + (float)v1.w); \
                A0 = fma(ZMOE_W2_D22_8(ph0, pl0, 0u, v0, v1), sv0, fma(xs_a, bv0, A0)); \
                A1 = fma(ZMOE_W2_D22_8(ph1, pl1, 0u, v0, v1), sv1, fma(xs_a, bv1, A1)); \
                A2 = fma(ZMOE_W2_D22_8(ph2, pl2, 0u, v0, v1), sv2, fma(xs_a, bv2, A2)); \
                A3 = fma(ZMOE_W2_D22_8(ph3, pl3, 0u, v0, v1), sv3, fma(xs_a, bv3, A3)); \
                float xs_b = ((float)v2.x + (float)v2.y) + ((float)v2.z + (float)v2.w) + \
                             ((float)v3.x + (float)v3.y) + ((float)v3.z + (float)v3.w); \
                A0 = fma(ZMOE_W2_D22_8(ph0, pl0, 16u, v2, v3), sv0, fma(xs_b, bv0, A0)); \
                A1 = fma(ZMOE_W2_D22_8(ph1, pl1, 16u, v2, v3), sv1, fma(xs_b, bv1, A1)); \
                A2 = fma(ZMOE_W2_D22_8(ph2, pl2, 16u, v2, v3), sv2, fma(xs_b, bv2, A2)); \
                A3 = fma(ZMOE_W2_D22_8(ph3, pl3, 16u, v2, v3), sv3, fma(xs_b, bv3, A3)); \
            }
            ZMOE_W2_A22(ar0, a0_0, a1_0, a2_0, a3_0)
            if (cnt > 1u) ZMOE_W2_A22(ar1, a0_1, a1_1, a2_1, a3_1)
            if (cnt > 2u) ZMOE_W2_A22(ar2, a0_2, a1_2, a2_2, a3_2)
            if (cnt > 3u) ZMOE_W2_A22(ar3, a0_3, a1_3, a2_3, a3_3)
            #undef ZMOE_W2_A22
            #undef ZMOE_W2_D22_8
            #undef ZMOE_W2_D22_Q
        }
    } else {
        uint32_t kw = K >> 4;
        size_t be = (size_t)local_e * (size_t)N + (size_t)n0;
        const device uint32_t* w0 = cold_w2 + be * (size_t)kw;
        const device uint32_t* w1 = has1 ? (w0 + kw) : w0;
        const device uint32_t* w2 = has2 ? (w0 + 2u * kw) : w0;
        const device uint32_t* w3 = has3 ? (w0 + 3u * kw) : w0;
        const device S* s0 = cold_s2 + be * (size_t)n_groups;
        const device S* b0 = cold_z2 + be * (size_t)n_groups;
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
    uint32_t use_nested_lo = params[3];
    uint32_t top_lo_k = params[4];
    int32_t lo_slot = (use_nested_lo != 0u && (slot_idx % TOP_K) < top_lo_k) ? lo_slot_map[expert_id] : -1;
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
            vec<T, 4> v0 = *(const device vec<T, 4>*)(x_row + k0);
            vec<T, 4> v1 = *(const device vec<T, 4>*)(x_row + k0 + 4u);
            float x0 = (float)v0.x, x1 = (float)v0.y, x2 = (float)v0.z, x3 = (float)v0.w;
            float x4 = (float)v1.x, x5 = (float)v1.y, x6 = (float)v1.z, x7 = (float)v1.w;
            float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            #define ZMOE_PS_D4(P) \
                fma((float)((P) & 15u), x0, fma((float)(((P) >> 4u) & 15u), x1, \
                fma((float)(((P) >> 8u) & 15u), x2, fma((float)(((P) >> 12u) & 15u), x3, \
                fma((float)(((P) >> 16u) & 15u), x4, fma((float)(((P) >> 20u) & 15u), x5, \
                fma((float)(((P) >> 24u) & 15u), x6, (float)(((P) >> 28u) & 15u) * x7)))))))
            acc_g = fma(ZMOE_PS_D4(pg), (float)sg[g], fma(xs, (float)bg[g], acc_g));
            acc_u = fma(ZMOE_PS_D4(pu), (float)su[g], fma(xs, (float)bu[g], acc_u));
            #undef ZMOE_PS_D4
        }
    } else if (lo_slot >= 0) {
        uint32_t kw = K >> 4;
        size_t base_e = (size_t)local_e * (size_t)N2;
        size_t base_lo = (size_t)lo_slot * (size_t)N2;
        const device uint32_t* wg = cold_w13 + (base_e + (size_t)n) * (size_t)kw;
        const device uint32_t* wu = cold_w13 + (base_e + (size_t)(n + inter_dim)) * (size_t)kw;
        const device uint32_t* wgl = cold_lo_w13 + (base_lo + (size_t)n) * (size_t)kw;
        const device uint32_t* wul = cold_lo_w13 + (base_lo + (size_t)(n + inter_dim)) * (size_t)kw;
        const device S* sg = cold_s13 + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* bg = cold_z13 + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* su = cold_s13 + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;
        const device S* bu = cold_z13 + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pgh = wg[w_i], puh = wu[w_i];
            uint32_t pgl = wgl[w_i], pul = wul[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            vec<T, 4> v0 = *(const device vec<T, 4>*)(x_row + k0);
            vec<T, 4> v1 = *(const device vec<T, 4>*)(x_row + k0 + 4u);
            vec<T, 4> v2 = *(const device vec<T, 4>*)(x_row + k0 + 8u);
            vec<T, 4> v3 = *(const device vec<T, 4>*)(x_row + k0 + 12u);
            float xs_a = ((float)v0.x + (float)v0.y) + ((float)v0.z + (float)v0.w) +
                         ((float)v1.x + (float)v1.y) + ((float)v1.z + (float)v1.w);
            float xs_b = ((float)v2.x + (float)v2.y) + ((float)v2.z + (float)v2.w) +
                         ((float)v3.x + (float)v3.y) + ((float)v3.z + (float)v3.w);
            #define ZMOE_PS_D22_Q(PH, PL, SH) ((float)(((((PH) >> (SH)) & 3u) << 2) | (((PL) >> (SH)) & 3u)))
            #define ZMOE_PS_D22_8(PH, PL, BSH, VA, VB) \
                fma(ZMOE_PS_D22_Q(PH, PL, (BSH) + 0u), (float)(VA).x, \
                fma(ZMOE_PS_D22_Q(PH, PL, (BSH) + 2u), (float)(VA).y, \
                fma(ZMOE_PS_D22_Q(PH, PL, (BSH) + 4u), (float)(VA).z, \
                fma(ZMOE_PS_D22_Q(PH, PL, (BSH) + 6u), (float)(VA).w, \
                fma(ZMOE_PS_D22_Q(PH, PL, (BSH) + 8u), (float)(VB).x, \
                fma(ZMOE_PS_D22_Q(PH, PL, (BSH) + 10u), (float)(VB).y, \
                fma(ZMOE_PS_D22_Q(PH, PL, (BSH) + 12u), (float)(VB).z, \
                    ZMOE_PS_D22_Q(PH, PL, (BSH) + 14u) * (float)(VB).w)))))))
            float sg_f = (float)sg[g], bg_f = (float)bg[g], su_f = (float)su[g], bu_f = (float)bu[g];
            acc_g = fma(ZMOE_PS_D22_8(pgh, pgl, 0u, v0, v1), sg_f, fma(xs_a, bg_f, acc_g));
            acc_g = fma(ZMOE_PS_D22_8(pgh, pgl, 16u, v2, v3), sg_f, fma(xs_b, bg_f, acc_g));
            acc_u = fma(ZMOE_PS_D22_8(puh, pul, 0u, v0, v1), su_f, fma(xs_a, bu_f, acc_u));
            acc_u = fma(ZMOE_PS_D22_8(puh, pul, 16u, v2, v3), su_f, fma(xs_b, bu_f, acc_u));
            #undef ZMOE_PS_D22_8
            #undef ZMOE_PS_D22_Q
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
            vec<T, 4> v0 = *(const device vec<T, 4>*)(x_row + k0);
            vec<T, 4> v1 = *(const device vec<T, 4>*)(x_row + k0 + 4u);
            vec<T, 4> v2 = *(const device vec<T, 4>*)(x_row + k0 + 8u);
            vec<T, 4> v3 = *(const device vec<T, 4>*)(x_row + k0 + 12u);
            float xs = ((float)v0.x + (float)v0.y + (float)v0.z + (float)v0.w) +
                       ((float)v1.x + (float)v1.y + (float)v1.z + (float)v1.w) +
                       ((float)v2.x + (float)v2.y + (float)v2.z + (float)v2.w) +
                       ((float)v3.x + (float)v3.y + (float)v3.z + (float)v3.w);
            #define ZMOE_PS_D2_4(P, SH, V) \
                fma((float)(((P) >> (SH)) & 3u), (float)(V).x, \
                fma((float)(((P) >> ((SH) + 2u)) & 3u), (float)(V).y, \
                fma((float)(((P) >> ((SH) + 4u)) & 3u), (float)(V).z, \
                    (float)(((P) >> ((SH) + 6u)) & 3u) * (float)(V).w)))
            float dg = ZMOE_PS_D2_4(pg, 0u, v0) + ZMOE_PS_D2_4(pg, 8u, v1) +
                       ZMOE_PS_D2_4(pg, 16u, v2) + ZMOE_PS_D2_4(pg, 24u, v3);
            float du = ZMOE_PS_D2_4(pu, 0u, v0) + ZMOE_PS_D2_4(pu, 8u, v1) +
                       ZMOE_PS_D2_4(pu, 16u, v2) + ZMOE_PS_D2_4(pu, 24u, v3);
            #undef ZMOE_PS_D2_4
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


_ZMOE_PER_SLOT_W2_4CH_2PLUS2_SOURCE = r"""
    uint32_t slot_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t use_nested_lo = params[3];
    uint32_t top_lo_k = params[4];
    uint32_t n0 = (tg_n * 4u + simd_id) * 4u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    bool has2 = (n0 + 2u) < N;
    bool has3 = (n0 + 3u) < N;

    int32_t raw_eid = expert_ids[slot_idx];
    float sc_w = (float)scores[slot_idx];
    if (raw_eid < 0 || sc_w == 0.0f) {
        if (lane == 0u) {
            size_t zb = (size_t)slot_idx * (size_t)N + (size_t)n0;
            slot_out[zb] = (T)0.0f;
            if (has1) slot_out[zb + 1u] = (T)0.0f;
            if (has2) slot_out[zb + 2u] = (T)0.0f;
            if (has3) slot_out[zb + 3u] = (T)0.0f;
        }
        return;
    }

    uint32_t expert_id = (uint32_t)raw_eid;
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];
    int32_t lo_slot = (use_nested_lo != 0u && (slot_idx % TOP_K) < top_lo_k) ? lo_slot_map[expert_id] : -1;
    const device T* xr = act + (size_t)slot_idx * (size_t)K;
    uint32_t n_groups = K >> 6;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (is_hot != 0u) {
        uint32_t kw4 = K >> 3;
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
            vec<T, 4> v0 = *(const device vec<T, 4>*)(xr + k0);
            vec<T, 4> v1 = *(const device vec<T, 4>*)(xr + k0 + 4u);
            float x0 = (float)v0.x, x1 = (float)v0.y, x2 = (float)v0.z, x3 = (float)v0.w;
            float x4 = (float)v1.x, x5 = (float)v1.y, x6 = (float)v1.z, x7 = (float)v1.w;
            float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            #define ZMOE_D4(P) \
                fma((float)((P) & 15u), x0, fma((float)(((P) >> 4u) & 15u), x1, \
                fma((float)(((P) >> 8u) & 15u), x2, fma((float)(((P) >> 12u) & 15u), x3, \
                fma((float)(((P) >> 16u) & 15u), x4, fma((float)(((P) >> 20u) & 15u), x5, \
                fma((float)(((P) >> 24u) & 15u), x6, (float)(((P) >> 28u) & 15u) * x7)))))))
            a0 = fma(ZMOE_D4(p0), (float)s0[g], fma(xs, (float)b0[g], a0));
            a1 = fma(ZMOE_D4(p1), (float)s1[g], fma(xs, (float)b1[g], a1));
            a2 = fma(ZMOE_D4(p2), (float)s2[g], fma(xs, (float)b2[g], a2));
            a3 = fma(ZMOE_D4(p3), (float)s3[g], fma(xs, (float)b3[g], a3));
            #undef ZMOE_D4
        }
    } else if (lo_slot >= 0) {
        uint32_t kw2 = K >> 4;
        size_t be = (size_t)local_e * (size_t)N + (size_t)n0;
        size_t be_lo = (size_t)lo_slot * (size_t)N + (size_t)n0;
        const device uint32_t* w0 = cold_w2 + be * (size_t)kw2;
        const device uint32_t* w1 = has1 ? (w0 + kw2) : w0;
        const device uint32_t* w2 = has2 ? (w0 + 2u * kw2) : w0;
        const device uint32_t* w3 = has3 ? (w0 + 3u * kw2) : w0;
        const device uint32_t* wl0 = cold_lo_w2 + be_lo * (size_t)kw2;
        const device uint32_t* wl1 = has1 ? (wl0 + kw2) : wl0;
        const device uint32_t* wl2 = has2 ? (wl0 + 2u * kw2) : wl0;
        const device uint32_t* wl3 = has3 ? (wl0 + 3u * kw2) : wl0;
        const device S* s0 = cold_s2 + be * (size_t)n_groups;
        const device S* b0 = cold_z2 + be * (size_t)n_groups;
        const device S* s1 = has1 ? (s0 + n_groups) : s0;
        const device S* b1 = has1 ? (b0 + n_groups) : b0;
        const device S* s2 = has2 ? (s0 + 2u * n_groups) : s0;
        const device S* b2 = has2 ? (b0 + 2u * n_groups) : b0;
        const device S* s3 = has3 ? (s0 + 3u * n_groups) : s0;
        const device S* b3 = has3 ? (b0 + 3u * n_groups) : b0;

        for (uint32_t w_i = lane; w_i < kw2; w_i += 32u) {
            uint32_t ph0 = w0[w_i], ph1 = w1[w_i], ph2 = w2[w_i], ph3 = w3[w_i];
            uint32_t pl0 = wl0[w_i], pl1 = wl1[w_i], pl2 = wl2[w_i], pl3 = wl3[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            vec<T, 4> v0 = *(const device vec<T, 4>*)(xr + k0);
            vec<T, 4> v1 = *(const device vec<T, 4>*)(xr + k0 + 4u);
            vec<T, 4> v2 = *(const device vec<T, 4>*)(xr + k0 + 8u);
            vec<T, 4> v3 = *(const device vec<T, 4>*)(xr + k0 + 12u);
            float xs_a = ((float)v0.x + (float)v0.y) + ((float)v0.z + (float)v0.w) +
                         ((float)v1.x + (float)v1.y) + ((float)v1.z + (float)v1.w);
            float xs_b = ((float)v2.x + (float)v2.y) + ((float)v2.z + (float)v2.w) +
                         ((float)v3.x + (float)v3.y) + ((float)v3.z + (float)v3.w);
            #define ZMOE_PS22_Q(PH, PL, SH) ((float)(((((PH) >> (SH)) & 3u) << 2) | (((PL) >> (SH)) & 3u)))
            #define ZMOE_PS22_8(PH, PL, BSH, VA, VB) \
                fma(ZMOE_PS22_Q(PH, PL, (BSH) + 0u), (float)(VA).x, \
                fma(ZMOE_PS22_Q(PH, PL, (BSH) + 2u), (float)(VA).y, \
                fma(ZMOE_PS22_Q(PH, PL, (BSH) + 4u), (float)(VA).z, \
                fma(ZMOE_PS22_Q(PH, PL, (BSH) + 6u), (float)(VA).w, \
                fma(ZMOE_PS22_Q(PH, PL, (BSH) + 8u), (float)(VB).x, \
                fma(ZMOE_PS22_Q(PH, PL, (BSH) + 10u), (float)(VB).y, \
                fma(ZMOE_PS22_Q(PH, PL, (BSH) + 12u), (float)(VB).z, \
                    ZMOE_PS22_Q(PH, PL, (BSH) + 14u) * (float)(VB).w)))))))
            float sf0 = (float)s0[g], bf0 = (float)b0[g];
            float sf1 = (float)s1[g], bf1 = (float)b1[g];
            float sf2 = (float)s2[g], bf2 = (float)b2[g];
            float sf3 = (float)s3[g], bf3 = (float)b3[g];
            a0 = fma(ZMOE_PS22_8(ph0, pl0, 0u, v0, v1), sf0, fma(xs_a, bf0, a0));
            a1 = fma(ZMOE_PS22_8(ph1, pl1, 0u, v0, v1), sf1, fma(xs_a, bf1, a1));
            a2 = fma(ZMOE_PS22_8(ph2, pl2, 0u, v0, v1), sf2, fma(xs_a, bf2, a2));
            a3 = fma(ZMOE_PS22_8(ph3, pl3, 0u, v0, v1), sf3, fma(xs_a, bf3, a3));
            a0 = fma(ZMOE_PS22_8(ph0, pl0, 16u, v2, v3), sf0, fma(xs_b, bf0, a0));
            a1 = fma(ZMOE_PS22_8(ph1, pl1, 16u, v2, v3), sf1, fma(xs_b, bf1, a1));
            a2 = fma(ZMOE_PS22_8(ph2, pl2, 16u, v2, v3), sf2, fma(xs_b, bf2, a2));
            a3 = fma(ZMOE_PS22_8(ph3, pl3, 16u, v2, v3), sf3, fma(xs_b, bf3, a3));
            #undef ZMOE_PS22_8
            #undef ZMOE_PS22_Q
        }
    } else {
        uint32_t kw2 = K >> 4;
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
            vec<T, 4> v0 = *(const device vec<T, 4>*)(xr + k0);
            vec<T, 4> v1 = *(const device vec<T, 4>*)(xr + k0 + 4u);
            vec<T, 4> v2 = *(const device vec<T, 4>*)(xr + k0 + 8u);
            vec<T, 4> v3 = *(const device vec<T, 4>*)(xr + k0 + 12u);
            float xs = ((float)v0.x + (float)v0.y + (float)v0.z + (float)v0.w) +
                       ((float)v1.x + (float)v1.y + (float)v1.z + (float)v1.w) +
                       ((float)v2.x + (float)v2.y + (float)v2.z + (float)v2.w) +
                       ((float)v3.x + (float)v3.y + (float)v3.z + (float)v3.w);
            #define ZMOE_PS2_4(P, SH, V) \
                fma((float)(((P) >> (SH)) & 3u), (float)(V).x, \
                fma((float)(((P) >> ((SH) + 2u)) & 3u), (float)(V).y, \
                fma((float)(((P) >> ((SH) + 4u)) & 3u), (float)(V).z, \
                    (float)(((P) >> ((SH) + 6u)) & 3u) * (float)(V).w)))
            #define ZMOE_PS2_16(P) \
                (ZMOE_PS2_4(P, 0u, v0) + ZMOE_PS2_4(P, 8u, v1) + \
                 ZMOE_PS2_4(P, 16u, v2) + ZMOE_PS2_4(P, 24u, v3))
            float rs0 = (float)s0[g], rs1 = (float)s1[g], rs2 = (float)s2[g], rs3 = (float)s3[g];
            a0 = fma(ZMOE_PS2_16(p0), 4.0f * rs0, fma(xs, fma(1.5f, rs0, (float)b0[g]), a0));
            a1 = fma(ZMOE_PS2_16(p1), 4.0f * rs1, fma(xs, fma(1.5f, rs1, (float)b1[g]), a1));
            a2 = fma(ZMOE_PS2_16(p2), 4.0f * rs2, fma(xs, fma(1.5f, rs2, (float)b2[g]), a2));
            a3 = fma(ZMOE_PS2_16(p3), 4.0f * rs3, fma(xs, fma(1.5f, rs3, (float)b3[g]), a3));
            #undef ZMOE_PS2_16
            #undef ZMOE_PS2_4
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0u) {
        size_t ob = (size_t)slot_idx * (size_t)N + (size_t)n0;
        slot_out[ob] = (T)(a0 * sc_w);
        if (has1) slot_out[ob + 1u] = (T)(a1 * sc_w);
        if (has2) slot_out[ob + 2u] = (T)(a2 * sc_w);
        if (has3) slot_out[ob + 3u] = (T)(a3 * sc_w);
    }
"""


_ZMOE_GDN_SCAN_F32_SOURCE = r"""
    uint32_t tg_v = threadgroup_position_in_grid.x;
    uint32_t h = threadgroup_position_in_grid.y;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t T_len = params[0];
    uint32_t H = params[1];
    uint32_t Dk = params[2];
    uint32_t Dv = params[3];
    uint32_t save_ring = params[4];

    uint32_t v_row = tg_v * 4u + simd_id;
    bool valid_v = v_row < Dv;
    uint32_t n_chunks = (Dk + 31u) >> 5;

    float s_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    size_t st_base = ((size_t)h * (size_t)Dv + (size_t)v_row) * (size_t)Dk;
    if (valid_v) {
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t ki = (c << 5) + lane;
            if (ki < Dk) {
                s_reg[c] = state_in[st_base + ki];
            }
        }
    }

    for (uint32_t t = 0u; t < T_len; ++t) {
        size_t th = (size_t)t * (size_t)H + (size_t)h;
        float alpha = alphas[th];
        float beta = betas[th];
        float vt = valid_v ? v_all[th * (size_t)Dv + (size_t)v_row] : 0.0f;
        const device float* kt_ptr = k_norm + th * (size_t)Dk;
        const device float* qt_ptr = q_norm + th * (size_t)Dk;

        float pred = 0.0f;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t ki = (c << 5) + lane;
            if (ki < Dk) {
                s_reg[c] *= alpha;
                pred = fma(s_reg[c], kt_ptr[ki], pred);
            }
        }
        pred = simd_sum(pred);
        float delta = beta * (vt - pred);

        float out_v = 0.0f;
        size_t ring_base = (th * (size_t)Dv + (size_t)v_row) * (size_t)Dk;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t ki = (c << 5) + lane;
            if (ki < Dk) {
                s_reg[c] = fma(delta, kt_ptr[ki], s_reg[c]);
                out_v = fma(s_reg[c], qt_ptr[ki], out_v);
                if (save_ring != 0u && valid_v) {
                    ring_out[ring_base + ki] = s_reg[c];
                }
            }
        }
        out_v = simd_sum(out_v);
        if (lane == 0u && valid_v) {
            y_out[th * (size_t)Dv + (size_t)v_row] = out_v;
        }
    }

    if (valid_v) {
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t ki = (c << 5) + lane;
            if (ki < Dk) {
                state_out[st_base + ki] = s_reg[c];
            }
        }
    }
"""


def _get_pack_octa_kernel() -> Any:
    k = _KERNEL_CACHE.get("pack_octa")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_pack_octa_units",
            input_names=["expert_ids", "scores", "params"],
            output_names=["unit_eids", "unit_slots", "unit_cnt", "inv_slots"],
            source=_ZMOE_PACK_OCTA_UNITS_SOURCE,
        )
        _KERNEL_CACHE["pack_octa"] = k
    return k


def _get_octa_w13_kernel() -> Any:
    k = _KERNEL_CACHE.get("octa_w13")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_octa_w13_swiglu_2plus2_gs64",
            input_names=[
                "x",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "is_hot_lut",
                "slot_lut",
                "lo_slot_map",
                "hot_w13",
                "hot_s13",
                "hot_z13",
                "cold_w13",
                "cold_s13",
                "cold_z13",
                "cold_lo_w13",
                "params",
            ],
            output_names=["out"],
            source=_ZMOE_OCTA_W13_SWIGLU_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["octa_w13"] = k
    return k


def _get_octa_w2_kernel() -> Any:
    k = _KERNEL_CACHE.get("octa_w2")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_octa_w2_2plus2_gs64",
            input_names=[
                "act",
                "scores",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "inv_slots",
                "is_hot_lut",
                "slot_lut",
                "lo_slot_map",
                "hot_w2",
                "hot_s2",
                "hot_z2",
                "cold_w2",
                "cold_s2",
                "cold_z2",
                "cold_lo_w2",
                "params",
            ],
            output_names=["slot_out"],
            source=_ZMOE_OCTA_W2_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["octa_w2"] = k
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
                "lo_slot_map",
                "hot_w13",
                "hot_s13",
                "hot_z13",
                "cold_w13",
                "cold_s13",
                "cold_z13",
                "cold_lo_w13",
                "params",
            ],
            output_names=["out"],
            source=_ZMOE_PER_SLOT_W13_SWIGLU_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["slot_w13"] = k
    return k


def _get_per_slot_w2_kernel() -> Any:
    k = _KERNEL_CACHE.get("slot_w2")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_per_slot_w2_4ch_2plus2_gs64",
            input_names=[
                "act",
                "expert_ids",
                "scores",
                "is_hot_lut",
                "slot_lut",
                "lo_slot_map",
                "hot_w2",
                "hot_s2",
                "hot_z2",
                "cold_w2",
                "cold_s2",
                "cold_z2",
                "cold_lo_w2",
                "params",
            ],
            output_names=["slot_out"],
            source=_ZMOE_PER_SLOT_W2_4CH_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["slot_w2"] = k
    return k


def _get_gdn_scan_kernel() -> Any:
    k = _KERNEL_CACHE.get("gdn_scan")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_gdn_scan_f32",
            input_names=["q_norm", "k_norm", "v_all", "alphas", "betas", "state_in", "params"],
            output_names=["y_out", "state_out", "ring_out"],
            source=_ZMOE_GDN_SCAN_F32_SOURCE,
        )
        _KERNEL_CACHE["gdn_scan"] = k
    return k


_ZMOE_PACK_MAT8_UNITS_SOURCE = r"""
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
            if (raw_e >= 0 && sc != 0.0f) {
                my_e = raw_e;
            }
        }
        tg_e[s] = my_e;
        tg_leader[s] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = tid; s < num_slots; s += 256u) {
        int32_t my_e = tg_e[s];
        if (my_e >= 0) {
            uint32_t occ = 0u;
            for (uint32_t j = 0u; j < s; ++j) {
                if (tg_e[j] == my_e) {
                    occ += 1u;
                }
            }
            if ((occ & 7u) == 0u) {
                tg_leader[s] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint16_t u_cur = 0u;
        uint16_t inv_cur = 0u;
        for (uint32_t s = 0u; s < num_slots; ++s) {
            if (tg_e[s] < 0) {
                inv_cur += 1u;
                inv_slots[inv_cur] = (uint16_t)s;
            } else if (tg_leader[s] != 0u) {
                tg_uid[s] = u_cur;
                u_cur += 1u;
            }
        }
        inv_slots[0] = inv_cur;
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
            uint32_t base = u * 8u;
            for (uint32_t j = s; j < num_slots && c < 8u; ++j) {
                if (tg_e[j] == my_e) {
                    unit_slots[base + c] = (uint16_t)j;
                    c += 1u;
                }
            }
            for (uint32_t r = c; r < 8u; ++r) {
                unit_slots[base + r] = unit_slots[base];
            }
            unit_cnt[u] = (uint16_t)c;
        }
    }
"""


_ZMOE_SIMDMAT_W13_2PLUS2_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    int32_t raw_eid = unit_eids[u];
    if (raw_eid < 0) return;

    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t n0 = tg_n * 32u + simd_id * 8u;
    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 8u;

    uint32_t expert_id = (uint32_t)raw_eid;
    uint32_t N2 = inter_dim * 2u;
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];
    uint32_t use_nested_lo = params[3];
    int32_t lo_slot = (use_nested_lo != 0u) ? lo_slot_map[expert_id] : -1;
    uint32_t n_groups = K >> 6;

    threadgroup half tg_x[512];
    threadgroup float tg_xsum[8];
    threadgroup half tg_wg[4][64];
    threadgroup half tg_wu[4][64];
    threadgroup float tg_acc_g[4][64];
    threadgroup float tg_acc_u[4][64];

    uint32_t c_load = tid >> 4;
    uint32_t k_load = (tid & 15u) << 2;
    uint16_t sl_load = unit_slots[sbase + c_load];
    const device T* xr_load = x + (size_t)(sl_load / TOP_K) * (size_t)K;

    uint32_t w_row = lane >> 2;
    uint32_t w_pair = (lane & 3u) << 1;
    uint32_t n_row = n0 + w_row;
    bool valid_row = n_row < inter_dim;

    uint32_t cell0 = lane;
    uint32_t cell1 = lane + 32u;
    uint32_t r0 = cell0 >> 3, c0 = cell0 & 7u;
    uint32_t r1 = cell1 >> 3, c1 = cell1 & 7u;
    float tot_g0 = 0.0f, tot_g1 = 0.0f;
    float tot_u0 = 0.0f, tot_u1 = 0.0f;

    size_t be = (size_t)local_e * (size_t)N2;
    uint32_t kw4 = K >> 3;
    uint32_t kw2 = K >> 4;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        float p_sum = 0.0f;
        if (c_load < cnt) {
            vec<T, 4> xv = *(const device vec<T, 4>*)(xr_load + (g << 6) + k_load);
            half h0 = (half)(float)xv.x, h1 = (half)(float)xv.y, h2 = (half)(float)xv.z, h3 = (half)(float)xv.w;
            tg_x[(k_load + 0u) * 8u + c_load] = h0;
            tg_x[(k_load + 1u) * 8u + c_load] = h1;
            tg_x[(k_load + 2u) * 8u + c_load] = h2;
            tg_x[(k_load + 3u) * 8u + c_load] = h3;
            p_sum = (float)h0 + (float)h1 + (float)h2 + (float)h3;
        } else {
            tg_x[(k_load + 0u) * 8u + c_load] = (half)0.0f;
            tg_x[(k_load + 1u) * 8u + c_load] = (half)0.0f;
            tg_x[(k_load + 2u) * 8u + c_load] = (half)0.0f;
            tg_x[(k_load + 3u) * 8u + c_load] = (half)0.0f;
        }
        p_sum += simd_shuffle_xor(p_sum, 8u);
        p_sum += simd_shuffle_xor(p_sum, 4u);
        p_sum += simd_shuffle_xor(p_sum, 2u);
        p_sum += simd_shuffle_xor(p_sum, 1u);
        if ((lane & 15u) == 0u) {
            tg_xsum[c_load] = p_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n0 < inter_dim) {
            simdgroup_matrix<float, 8, 8> dg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> du = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<half, 8, 8> mat_wg;
            simdgroup_matrix<half, 8, 8> mat_wu;
            simdgroup_matrix<half, 8, 8> mat_x;

            if (is_hot != 0u) {
                size_t r_use = (size_t)(valid_row ? n_row : n0);
                const device uint32_t* wg_ptr = hot_w13 + (be + r_use) * (size_t)kw4 + (g << 3);
                const device uint32_t* wu_ptr = hot_w13 + (be + r_use + inter_dim) * (size_t)kw4 + (g << 3);
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    uint32_t pg = valid_row ? wg_ptr[sub] : 0u;
                    uint32_t pu = valid_row ? wu_ptr[sub] : 0u;
                    uint32_t sh0 = w_pair << 2;
                    tg_wg[simd_id][w_row * 8u + w_pair + 0u] = (half)((pg >> sh0) & 15u);
                    tg_wg[simd_id][w_row * 8u + w_pair + 1u] = (half)((pg >> (sh0 + 4u)) & 15u);
                    tg_wu[simd_id][w_row * 8u + w_pair + 0u] = (half)((pu >> sh0) & 15u);
                    tg_wu[simd_id][w_row * 8u + w_pair + 1u] = (half)((pu >> (sh0 + 4u)) & 15u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_x, tg_x + (sub << 6), 8);
                    simdgroup_load(mat_wg, &tg_wg[simd_id][0], 8);
                    simdgroup_load(mat_wu, &tg_wu[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dg, mat_wg, mat_x, dg);
                    simdgroup_multiply_accumulate(du, mat_wu, mat_x, du);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_store(dg, &tg_acc_g[simd_id][0], 8);
                simdgroup_store(du, &tg_acc_u[simd_id][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if ((n0 + r0) < inter_dim) {
                    size_t sr0 = (be + (size_t)(n0 + r0)) * (size_t)n_groups + g;
                    size_t ur0 = (be + (size_t)(n0 + r0 + inter_dim)) * (size_t)n_groups + g;
                    float xs0 = tg_xsum[c0];
                    tot_g0 = fma(tg_acc_g[simd_id][cell0], (float)hot_s13[sr0], fma(xs0, (float)hot_z13[sr0], tot_g0));
                    tot_u0 = fma(tg_acc_u[simd_id][cell0], (float)hot_s13[ur0], fma(xs0, (float)hot_z13[ur0], tot_u0));
                }
                if ((n0 + r1) < inter_dim) {
                    size_t sr1 = (be + (size_t)(n0 + r1)) * (size_t)n_groups + g;
                    size_t ur1 = (be + (size_t)(n0 + r1 + inter_dim)) * (size_t)n_groups + g;
                    float xs1 = tg_xsum[c1];
                    tot_g1 = fma(tg_acc_g[simd_id][cell1], (float)hot_s13[sr1], fma(xs1, (float)hot_z13[sr1], tot_g1));
                    tot_u1 = fma(tg_acc_u[simd_id][cell1], (float)hot_s13[ur1], fma(xs1, (float)hot_z13[ur1], tot_u1));
                }
            } else if (lo_slot >= 0) {
                size_t r_use = (size_t)(valid_row ? n_row : n0);
                size_t be_lo = (size_t)lo_slot * (size_t)N2;
                const device uint32_t* wg_ptr = cold_w13 + (be + r_use) * (size_t)kw2 + (g << 2);
                const device uint32_t* wu_ptr = cold_w13 + (be + r_use + inter_dim) * (size_t)kw2 + (g << 2);
                const device uint32_t* wgl_ptr = cold_lo_w13 + (be_lo + r_use) * (size_t)kw2 + (g << 2);
                const device uint32_t* wul_ptr = cold_lo_w13 + (be_lo + r_use + inter_dim) * (size_t)kw2 + (g << 2);
                #define ZMOE_SM_Q4(PH, PL, SH) ((half)(((((PH) >> (SH)) & 3u) << 2) | (((PL) >> (SH)) & 3u)))
                for (uint32_t w_sub = 0u; w_sub < 4u; ++w_sub) {
                    uint32_t pg = valid_row ? wg_ptr[w_sub] : 0u;
                    uint32_t pu = valid_row ? wu_ptr[w_sub] : 0u;
                    uint32_t pgl = valid_row ? wgl_ptr[w_sub] : 0u;
                    uint32_t pul = valid_row ? wul_ptr[w_sub] : 0u;
                    uint32_t sh_lo = w_pair << 1;
                    tg_wg[simd_id][w_row * 8u + w_pair + 0u] = ZMOE_SM_Q4(pg, pgl, sh_lo);
                    tg_wg[simd_id][w_row * 8u + w_pair + 1u] = ZMOE_SM_Q4(pg, pgl, sh_lo + 2u);
                    tg_wu[simd_id][w_row * 8u + w_pair + 0u] = ZMOE_SM_Q4(pu, pul, sh_lo);
                    tg_wu[simd_id][w_row * 8u + w_pair + 1u] = ZMOE_SM_Q4(pu, pul, sh_lo + 2u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_x, tg_x + ((w_sub * 2u) << 6), 8);
                    simdgroup_load(mat_wg, &tg_wg[simd_id][0], 8);
                    simdgroup_load(mat_wu, &tg_wu[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dg, mat_wg, mat_x, dg);
                    simdgroup_multiply_accumulate(du, mat_wu, mat_x, du);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    uint32_t sh_hi = 16u + sh_lo;
                    tg_wg[simd_id][w_row * 8u + w_pair + 0u] = ZMOE_SM_Q4(pg, pgl, sh_hi);
                    tg_wg[simd_id][w_row * 8u + w_pair + 1u] = ZMOE_SM_Q4(pg, pgl, sh_hi + 2u);
                    tg_wu[simd_id][w_row * 8u + w_pair + 0u] = ZMOE_SM_Q4(pu, pul, sh_hi);
                    tg_wu[simd_id][w_row * 8u + w_pair + 1u] = ZMOE_SM_Q4(pu, pul, sh_hi + 2u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_x, tg_x + ((w_sub * 2u + 1u) << 6), 8);
                    simdgroup_load(mat_wg, &tg_wg[simd_id][0], 8);
                    simdgroup_load(mat_wu, &tg_wu[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dg, mat_wg, mat_x, dg);
                    simdgroup_multiply_accumulate(du, mat_wu, mat_x, du);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                #undef ZMOE_SM_Q4
                simdgroup_store(dg, &tg_acc_g[simd_id][0], 8);
                simdgroup_store(du, &tg_acc_u[simd_id][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if ((n0 + r0) < inter_dim) {
                    size_t sr0 = (be + (size_t)(n0 + r0)) * (size_t)n_groups + g;
                    size_t ur0 = (be + (size_t)(n0 + r0 + inter_dim)) * (size_t)n_groups + g;
                    float xs0 = tg_xsum[c0];
                    float ag0 = tg_acc_g[simd_id][cell0], au0 = tg_acc_u[simd_id][cell0];
                    tot_g0 = fma(ag0, (float)cold_s13[sr0], fma(xs0, (float)cold_z13[sr0], tot_g0));
                    tot_u0 = fma(au0, (float)cold_s13[ur0], fma(xs0, (float)cold_z13[ur0], tot_u0));
                }
                if ((n0 + r1) < inter_dim) {
                    size_t sr1 = (be + (size_t)(n0 + r1)) * (size_t)n_groups + g;
                    size_t ur1 = (be + (size_t)(n0 + r1 + inter_dim)) * (size_t)n_groups + g;
                    float xs1 = tg_xsum[c1];
                    float ag1 = tg_acc_g[simd_id][cell1], au1 = tg_acc_u[simd_id][cell1];
                    tot_g1 = fma(ag1, (float)cold_s13[sr1], fma(xs1, (float)cold_z13[sr1], tot_g1));
                    tot_u1 = fma(au1, (float)cold_s13[ur1], fma(xs1, (float)cold_z13[ur1], tot_u1));
                }
            } else {
                size_t r_use = (size_t)(valid_row ? n_row : n0);
                const device uint32_t* wg_ptr = cold_w13 + (be + r_use) * (size_t)kw2 + (g << 2);
                const device uint32_t* wu_ptr = cold_w13 + (be + r_use + inter_dim) * (size_t)kw2 + (g << 2);
                for (uint32_t w_sub = 0u; w_sub < 4u; ++w_sub) {
                    uint32_t pg = valid_row ? wg_ptr[w_sub] : 0u;
                    uint32_t pu = valid_row ? wu_ptr[w_sub] : 0u;
                    uint32_t sh_lo = w_pair << 1;
                    tg_wg[simd_id][w_row * 8u + w_pair + 0u] = (half)((pg >> sh_lo) & 3u);
                    tg_wg[simd_id][w_row * 8u + w_pair + 1u] = (half)((pg >> (sh_lo + 2u)) & 3u);
                    tg_wu[simd_id][w_row * 8u + w_pair + 0u] = (half)((pu >> sh_lo) & 3u);
                    tg_wu[simd_id][w_row * 8u + w_pair + 1u] = (half)((pu >> (sh_lo + 2u)) & 3u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_x, tg_x + ((w_sub * 2u) << 6), 8);
                    simdgroup_load(mat_wg, &tg_wg[simd_id][0], 8);
                    simdgroup_load(mat_wu, &tg_wu[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dg, mat_wg, mat_x, dg);
                    simdgroup_multiply_accumulate(du, mat_wu, mat_x, du);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    uint32_t sh_hi = 16u + sh_lo;
                    tg_wg[simd_id][w_row * 8u + w_pair + 0u] = (half)((pg >> sh_hi) & 3u);
                    tg_wg[simd_id][w_row * 8u + w_pair + 1u] = (half)((pg >> (sh_hi + 2u)) & 3u);
                    tg_wu[simd_id][w_row * 8u + w_pair + 0u] = (half)((pu >> sh_hi) & 3u);
                    tg_wu[simd_id][w_row * 8u + w_pair + 1u] = (half)((pu >> (sh_hi + 2u)) & 3u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_x, tg_x + ((w_sub * 2u + 1u) << 6), 8);
                    simdgroup_load(mat_wg, &tg_wg[simd_id][0], 8);
                    simdgroup_load(mat_wu, &tg_wu[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dg, mat_wg, mat_x, dg);
                    simdgroup_multiply_accumulate(du, mat_wu, mat_x, du);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_store(dg, &tg_acc_g[simd_id][0], 8);
                simdgroup_store(du, &tg_acc_u[simd_id][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if ((n0 + r0) < inter_dim) {
                    size_t sr0 = (be + (size_t)(n0 + r0)) * (size_t)n_groups + g;
                    size_t ur0 = (be + (size_t)(n0 + r0 + inter_dim)) * (size_t)n_groups + g;
                    float rsg0 = (float)cold_s13[sr0], rsu0 = (float)cold_s13[ur0];
                    float bg0 = fma(1.5f, rsg0, (float)cold_z13[sr0]);
                    float bu0 = fma(1.5f, rsu0, (float)cold_z13[ur0]);
                    tot_g0 = fma(tg_acc_g[simd_id][cell0], 4.0f * rsg0, fma(tg_xsum[c0], bg0, tot_g0));
                    tot_u0 = fma(tg_acc_u[simd_id][cell0], 4.0f * rsu0, fma(tg_xsum[c0], bu0, tot_u0));
                }
                if ((n0 + r1) < inter_dim) {
                    size_t sr1 = (be + (size_t)(n0 + r1)) * (size_t)n_groups + g;
                    size_t ur1 = (be + (size_t)(n0 + r1 + inter_dim)) * (size_t)n_groups + g;
                    float rsg1 = (float)cold_s13[sr1], rsu1 = (float)cold_s13[ur1];
                    float bg1 = fma(1.5f, rsg1, (float)cold_z13[sr1]);
                    float bu1 = fma(1.5f, rsu1, (float)cold_z13[ur1]);
                    tot_g1 = fma(tg_acc_g[simd_id][cell1], 4.0f * rsg1, fma(tg_xsum[c1], bg1, tot_g1));
                    tot_u1 = fma(tg_acc_u[simd_id][cell1], 4.0f * rsu1, fma(tg_xsum[c1], bu1, tot_u1));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c0 < cnt && (n0 + r0) < inter_dim) {
        uint16_t sl = unit_slots[sbase + c0];
        out[(size_t)sl * (size_t)inter_dim + (size_t)(n0 + r0)] = (T)((tot_g0 / (1.0f + exp(-tot_g0))) * tot_u0);
    }
    if (c1 < cnt && (n0 + r1) < inter_dim) {
        uint16_t sl = unit_slots[sbase + c1];
        out[(size_t)sl * (size_t)inter_dim + (size_t)(n0 + r1)] = (T)((tot_g1 / (1.0f + exp(-tot_g1))) * tot_u1);
    }
"""


_ZMOE_SIMDMAT_W2_2PLUS2_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t n0 = tg_n * 32u + simd_id * 8u;

    if (u == 0u && lane < 8u && (n0 + lane) < N) {
        uint32_t n_inv = (uint32_t)inv_slots[0];
        for (uint32_t i = 1u; i <= n_inv; ++i) {
            slot_out[(size_t)inv_slots[i] * (size_t)N + (size_t)(n0 + lane)] = (T)0.0f;
        }
    }

    int32_t raw_eid = unit_eids[u];
    if (raw_eid < 0) return;

    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 8u;
    uint32_t expert_id = (uint32_t)raw_eid;
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];
    uint32_t use_nested_lo = params[2];
    int32_t lo_slot = (use_nested_lo != 0u) ? lo_slot_map[expert_id] : -1;
    uint32_t n_groups = K >> 6;

    threadgroup half tg_a[512];
    threadgroup float tg_asum[8];
    threadgroup half tg_w[4][64];
    threadgroup float tg_acc[4][64];

    uint32_t c_load = tid >> 4;
    uint32_t k_load = (tid & 15u) << 2;
    uint16_t sl_load = unit_slots[sbase + c_load];
    const device T* ar_load = act + (size_t)sl_load * (size_t)K;

    uint32_t w_row = lane >> 2;
    uint32_t w_pair = (lane & 3u) << 1;
    uint32_t n_row = n0 + w_row;
    bool valid_row = n_row < N;

    uint32_t cell0 = lane;
    uint32_t cell1 = lane + 32u;
    uint32_t r0 = cell0 >> 3, c0 = cell0 & 7u;
    uint32_t r1 = cell1 >> 3, c1 = cell1 & 7u;
    float tot0 = 0.0f, tot1 = 0.0f;

    size_t be = (size_t)local_e * (size_t)N;
    uint32_t kw4 = K >> 3;
    uint32_t kw2 = K >> 4;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        float p_sum = 0.0f;
        if (c_load < cnt) {
            vec<T, 4> av = *(const device vec<T, 4>*)(ar_load + (g << 6) + k_load);
            half h0 = (half)(float)av.x, h1 = (half)(float)av.y, h2 = (half)(float)av.z, h3 = (half)(float)av.w;
            tg_a[(k_load + 0u) * 8u + c_load] = h0;
            tg_a[(k_load + 1u) * 8u + c_load] = h1;
            tg_a[(k_load + 2u) * 8u + c_load] = h2;
            tg_a[(k_load + 3u) * 8u + c_load] = h3;
            p_sum = (float)h0 + (float)h1 + (float)h2 + (float)h3;
        } else {
            tg_a[(k_load + 0u) * 8u + c_load] = (half)0.0f;
            tg_a[(k_load + 1u) * 8u + c_load] = (half)0.0f;
            tg_a[(k_load + 2u) * 8u + c_load] = (half)0.0f;
            tg_a[(k_load + 3u) * 8u + c_load] = (half)0.0f;
        }
        p_sum += simd_shuffle_xor(p_sum, 8u);
        p_sum += simd_shuffle_xor(p_sum, 4u);
        p_sum += simd_shuffle_xor(p_sum, 2u);
        p_sum += simd_shuffle_xor(p_sum, 1u);
        if ((lane & 15u) == 0u) {
            tg_asum[c_load] = p_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n0 < N) {
            simdgroup_matrix<float, 8, 8> dm = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<half, 8, 8> mat_w;
            simdgroup_matrix<half, 8, 8> mat_a;

            if (is_hot != 0u) {
                size_t r_use = (size_t)(valid_row ? n_row : n0);
                const device uint32_t* w_ptr = hot_w2 + (be + r_use) * (size_t)kw4 + (g << 3);
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    uint32_t pw = valid_row ? w_ptr[sub] : 0u;
                    uint32_t sh0 = w_pair << 2;
                    tg_w[simd_id][w_row * 8u + w_pair + 0u] = (half)((pw >> sh0) & 15u);
                    tg_w[simd_id][w_row * 8u + w_pair + 1u] = (half)((pw >> (sh0 + 4u)) & 15u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_a, tg_a + (sub << 6), 8);
                    simdgroup_load(mat_w, &tg_w[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dm, mat_w, mat_a, dm);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_store(dm, &tg_acc[simd_id][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if ((n0 + r0) < N) {
                    size_t sr0 = (be + (size_t)(n0 + r0)) * (size_t)n_groups + g;
                    tot0 = fma(tg_acc[simd_id][cell0], (float)hot_s2[sr0], fma(tg_asum[c0], (float)hot_z2[sr0], tot0));
                }
                if ((n0 + r1) < N) {
                    size_t sr1 = (be + (size_t)(n0 + r1)) * (size_t)n_groups + g;
                    tot1 = fma(tg_acc[simd_id][cell1], (float)hot_s2[sr1], fma(tg_asum[c1], (float)hot_z2[sr1], tot1));
                }
            } else if (lo_slot >= 0) {
                size_t r_use = (size_t)(valid_row ? n_row : n0);
                size_t be_lo = (size_t)lo_slot * (size_t)N;
                const device uint32_t* w_ptr = cold_w2 + (be + r_use) * (size_t)kw2 + (g << 2);
                const device uint32_t* wl_ptr = cold_lo_w2 + (be_lo + r_use) * (size_t)kw2 + (g << 2);
                #define ZMOE_SM2_Q4(PH, PL, SH) ((half)(((((PH) >> (SH)) & 3u) << 2) | (((PL) >> (SH)) & 3u)))
                for (uint32_t w_sub = 0u; w_sub < 4u; ++w_sub) {
                    uint32_t pw = valid_row ? w_ptr[w_sub] : 0u;
                    uint32_t pwl = valid_row ? wl_ptr[w_sub] : 0u;
                    uint32_t sh_lo = w_pair << 1;
                    tg_w[simd_id][w_row * 8u + w_pair + 0u] = ZMOE_SM2_Q4(pw, pwl, sh_lo);
                    tg_w[simd_id][w_row * 8u + w_pair + 1u] = ZMOE_SM2_Q4(pw, pwl, sh_lo + 2u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_a, tg_a + ((w_sub * 2u) << 6), 8);
                    simdgroup_load(mat_w, &tg_w[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dm, mat_w, mat_a, dm);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    uint32_t sh_hi = 16u + sh_lo;
                    tg_w[simd_id][w_row * 8u + w_pair + 0u] = ZMOE_SM2_Q4(pw, pwl, sh_hi);
                    tg_w[simd_id][w_row * 8u + w_pair + 1u] = ZMOE_SM2_Q4(pw, pwl, sh_hi + 2u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_a, tg_a + ((w_sub * 2u + 1u) << 6), 8);
                    simdgroup_load(mat_w, &tg_w[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dm, mat_w, mat_a, dm);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                #undef ZMOE_SM2_Q4
                simdgroup_store(dm, &tg_acc[simd_id][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if ((n0 + r0) < N) {
                    size_t sr0 = (be + (size_t)(n0 + r0)) * (size_t)n_groups + g;
                    float xs0 = tg_asum[c0];
                    tot0 = fma(tg_acc[simd_id][cell0], (float)cold_s2[sr0], fma(xs0, (float)cold_z2[sr0], tot0));
                }
                if ((n0 + r1) < N) {
                    size_t sr1 = (be + (size_t)(n0 + r1)) * (size_t)n_groups + g;
                    float xs1 = tg_asum[c1];
                    tot1 = fma(tg_acc[simd_id][cell1], (float)cold_s2[sr1], fma(xs1, (float)cold_z2[sr1], tot1));
                }
            } else {
                size_t r_use = (size_t)(valid_row ? n_row : n0);
                const device uint32_t* w_ptr = cold_w2 + (be + r_use) * (size_t)kw2 + (g << 2);
                for (uint32_t w_sub = 0u; w_sub < 4u; ++w_sub) {
                    uint32_t pw = valid_row ? w_ptr[w_sub] : 0u;
                    uint32_t sh_lo = w_pair << 1;
                    tg_w[simd_id][w_row * 8u + w_pair + 0u] = (half)((pw >> sh_lo) & 3u);
                    tg_w[simd_id][w_row * 8u + w_pair + 1u] = (half)((pw >> (sh_lo + 2u)) & 3u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_a, tg_a + ((w_sub * 2u) << 6), 8);
                    simdgroup_load(mat_w, &tg_w[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dm, mat_w, mat_a, dm);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    uint32_t sh_hi = 16u + sh_lo;
                    tg_w[simd_id][w_row * 8u + w_pair + 0u] = (half)((pw >> sh_hi) & 3u);
                    tg_w[simd_id][w_row * 8u + w_pair + 1u] = (half)((pw >> (sh_hi + 2u)) & 3u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mat_a, tg_a + ((w_sub * 2u + 1u) << 6), 8);
                    simdgroup_load(mat_w, &tg_w[simd_id][0], 8);
                    simdgroup_multiply_accumulate(dm, mat_w, mat_a, dm);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_store(dm, &tg_acc[simd_id][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if ((n0 + r0) < N) {
                    size_t sr0 = (be + (size_t)(n0 + r0)) * (size_t)n_groups + g;
                    float rs0 = (float)cold_s2[sr0];
                    float bz0 = fma(1.5f, rs0, (float)cold_z2[sr0]);
                    tot0 = fma(tg_acc[simd_id][cell0], 4.0f * rs0, fma(tg_asum[c0], bz0, tot0));
                }
                if ((n0 + r1) < N) {
                    size_t sr1 = (be + (size_t)(n0 + r1)) * (size_t)n_groups + g;
                    float rs1 = (float)cold_s2[sr1];
                    float bz1 = fma(1.5f, rs1, (float)cold_z2[sr1]);
                    tot1 = fma(tg_acc[simd_id][cell1], 4.0f * rs1, fma(tg_asum[c1], bz1, tot1));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c0 < cnt && (n0 + r0) < N) {
        uint16_t sl = unit_slots[sbase + c0];
        slot_out[(size_t)sl * (size_t)N + (size_t)(n0 + r0)] = (T)(tot0 * (float)scores[sl]);
    }
    if (c1 < cnt && (n0 + r1) < N) {
        uint16_t sl = unit_slots[sbase + c1];
        slot_out[(size_t)sl * (size_t)N + (size_t)(n0 + r1)] = (T)(tot1 * (float)scores[sl]);
    }
"""


def _get_pack_mat8_kernel() -> Any:
    k = _KERNEL_CACHE.get("pack_mat8")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_pack_mat8_units",
            input_names=["expert_ids", "scores", "params"],
            output_names=["unit_eids", "unit_slots", "unit_cnt", "inv_slots"],
            source=_ZMOE_PACK_MAT8_UNITS_SOURCE,
        )
        _KERNEL_CACHE["pack_mat8"] = k
    return k


def _get_simdmat_w13_kernel() -> Any:
    k = _KERNEL_CACHE.get("simdmat_w13")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_simdmat_w13_2plus2",
            input_names=[
                "x",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "is_hot_lut",
                "slot_lut",
                "lo_slot_map",
                "hot_w13",
                "hot_s13",
                "hot_z13",
                "cold_w13",
                "cold_s13",
                "cold_z13",
                "cold_lo_w13",
                "params",
            ],
            output_names=["out"],
            header="#include <metal_simdgroup_matrix>\n",
            source=_ZMOE_SIMDMAT_W13_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["simdmat_w13"] = k
    return k


def _get_simdmat_w2_kernel() -> Any:
    k = _KERNEL_CACHE.get("simdmat_w2")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_simdmat_w2_2plus2",
            input_names=[
                "act",
                "scores",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "inv_slots",
                "is_hot_lut",
                "slot_lut",
                "lo_slot_map",
                "hot_w2",
                "hot_s2",
                "hot_z2",
                "cold_w2",
                "cold_s2",
                "cold_z2",
                "cold_lo_w2",
                "params",
            ],
            output_names=["slot_out"],
            header="#include <metal_simdgroup_matrix>\n",
            source=_ZMOE_SIMDMAT_W2_2PLUS2_SOURCE,
        )
        _KERNEL_CACHE["simdmat_w2"] = k
    return k


_ZMOE_W2_SLOT_SUM_EPILOGUE_SOURCE = r"""
    uint32_t m = threadgroup_position_in_grid.y;
    uint32_t n = thread_position_in_grid.x;
    uint32_t top_k = params[0];
    uint32_t N = params[1];
    uint32_t has_shared = params[2];
    uint32_t has_gate = params[3];
    uint32_t has_residual = params[4];
    if (n >= N) return;

    float acc = 0.0f;
    size_t row_base = (size_t)m * (size_t)top_k * (size_t)N + (size_t)n;
    for (uint32_t s = 0u; s < top_k; ++s) {
        acc += (float)slot_out[row_base + (size_t)s * (size_t)N];
    }
    if (has_shared != 0u) {
        float g_scale = (has_gate != 0u) ? (1.0f / (1.0f + exp(-(float)shared_gate_logit[m]))) : 1.0f;
        acc = fma((float)shared_out[(size_t)m * (size_t)N + (size_t)n], g_scale, acc);
    }
    if (has_residual != 0u) {
        acc += (float)residual[(size_t)m * (size_t)N + (size_t)n];
    }
    out[(size_t)m * (size_t)N + (size_t)n] = (T)acc;
"""


def _get_w2_slot_sum_epilogue_kernel() -> Any:
    k = _KERNEL_CACHE.get("w2_slot_sum_epilogue")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_w2_slot_sum_epilogue",
            input_names=["slot_out", "shared_out", "shared_gate_logit", "residual", "params"],
            output_names=["out"],
            source=_ZMOE_W2_SLOT_SUM_EPILOGUE_SOURCE,
        )
        _KERNEL_CACHE["w2_slot_sum_epilogue"] = k
    return k


def metal_w2_slot_sum_epilogue(
    slot_out: Any,
    num_tok: int,
    top_k: int,
    k_dim: int,
    *,
    dtype: Any,
    shared_out: Any | None = None,
    shared_gate_logit: Any | None = None,
    residual: Any | None = None,
) -> Any:
    """Fused Metal `slot_sum + sigmoid-gated shared_expert_add + residual_add` epilogue (`0` extra dispatches)."""
    has_shared = 1 if shared_out is not None else 0
    has_gate = 1 if (shared_out is not None and shared_gate_logit is not None) else 0
    has_res = 1 if residual is not None else 0
    sh_arg = (
        shared_out.reshape(num_tok, k_dim).astype(dtype) if shared_out is not None else _get_cached_dummy((1, 1), dtype)
    )
    g_arg = (
        shared_gate_logit.reshape(num_tok).astype(dtype)
        if (has_gate != 0 and shared_gate_logit is not None)
        else _get_cached_dummy((1,), dtype)
    )
    res_arg = (
        residual.reshape(num_tok, k_dim).astype(dtype)
        if residual is not None
        else _get_cached_dummy((1, 1), dtype)
    )
    p_ep = _get_params(top_k, k_dim, has_shared, has_gate, has_res)
    n_tg = (k_dim + 127) // 128
    (out_2d,) = _get_w2_slot_sum_epilogue_kernel()(
        inputs=[slot_out, sh_arg, g_arg, res_arg, p_ep],
        template=[("T", dtype)],
        grid=(n_tg * 128, num_tok, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_tok, k_dim)],
        output_dtypes=[dtype],
    )
    return out_2d


def metal_gdn_recurrent_scan(
    q_norm: Any,
    k_norm: Any,
    v_all: Any,
    alphas: Any,
    betas: Any,
    state_in: Any,
    *,
    save_ring: bool = False,
) -> tuple[Any, Any, Any]:
    """Single-launch register-resident `GatedDeltaNet` scan returning `(y_out, state_out, ring_out)`."""
    t_len, num_h, dk = int(q_norm.shape[0]), int(q_norm.shape[1]), int(q_norm.shape[2])
    dv = int(v_all.shape[2])
    sr_flag = 1 if save_ring else 0
    ring_t = t_len if save_ring else 1
    p = _get_params(t_len, num_h, dk, dv, sr_flag)
    n_tg_v = (dv + 3) // 4
    y_out, state_out, ring_out = _get_gdn_scan_kernel()(
        inputs=[q_norm, k_norm, v_all, alphas.reshape(t_len, num_h), betas.reshape(t_len, num_h), state_in, p],
        grid=(n_tg_v * 128, num_h, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, num_h, dv), (num_h, dv, dk), (ring_t, num_h, dv, dk)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return y_out, state_out, ring_out


_ZMOE_GDN_WY_TREE_SCAN_F32_SOURCE = r"""
    uint32_t tg_v = threadgroup_position_in_grid.x;
    uint32_t h = threadgroup_position_in_grid.y;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t T_len = params[0];
    uint32_t H = params[1];
    uint32_t Dk = params[2];
    uint32_t Dv = params[3];
    uint32_t is_tree = params[4];

    uint32_t v_row = tg_v * 4u + simd_id;
    bool valid_v = v_row < Dv;
    uint32_t n_chunks = (Dk + 31u) >> 5;

    float s_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u_hist[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        u_hist[i] = 0.0f;
    }
    size_t st_base = ((size_t)h * (size_t)Dv + (size_t)v_row) * (size_t)Dk;
    if (valid_v) {
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t ki = (c << 5) + lane;
            if (ki < Dk) {
                s_reg[c] = state_in[st_base + ki];
            }
        }
    }

    for (uint32_t t = 0u; t < T_len; ++t) {
        size_t th = (size_t)t * (size_t)H + (size_t)h;
        float alpha_t = alphas[th];
        float beta_t = betas[th];
        float vt = valid_v ? v_all[th * (size_t)Dv + (size_t)v_row] : 0.0f;
        const device float* kt_ptr = k_norm + th * (size_t)Dk;
        const device float* qt_ptr = q_norm + th * (size_t)Dk;

        float kt_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float qt_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t ki = (c << 5) + lane;
            if (ki < Dk) {
                kt_reg[c] = kt_ptr[ki];
                qt_reg[c] = qt_ptr[ki];
            }
        }

        int32_t curr = (is_tree != 0u) ? parent_idx[t] : ((int32_t)t - 1);
        float decay = alpha_t;
        float pred_wy = 0.0f;
        float out_wy = 0.0f;
        uint32_t guard = 0u;
        while (curr >= 0 && curr < 32 && guard < 32u) {
            size_t ah = (size_t)curr * (size_t)H + (size_t)h;
            const device float* ka_ptr = k_norm + ah * (size_t)Dk;
            float kk = 0.0f;
            float kq = 0.0f;
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                uint32_t ki = (c << 5) + lane;
                if (ki < Dk) {
                    float kav = ka_ptr[ki];
                    kk = fma(kav, kt_reg[c], kk);
                    kq = fma(kav, qt_reg[c], kq);
                }
            }
            kk = simd_sum(kk);
            kq = simd_sum(kq);
            float ua = u_hist[curr];
            pred_wy = fma(decay * kk, ua, pred_wy);
            out_wy = fma(decay * kq, ua, out_wy);
            decay *= alphas[ah];
            curr = (is_tree != 0u) ? parent_idx[curr] : (curr - 1);
            guard += 1u;
        }

        float s0_k = 0.0f;
        float s0_q = 0.0f;
        float k_dot_q = 0.0f;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t ki = (c << 5) + lane;
            if (ki < Dk) {
                s0_k = fma(s_reg[c], kt_reg[c], s0_k);
                s0_q = fma(s_reg[c], qt_reg[c], s0_q);
                k_dot_q = fma(kt_reg[c], qt_reg[c], k_dot_q);
            }
        }
        s0_k = simd_sum(s0_k);
        s0_q = simd_sum(s0_q);
        k_dot_q = simd_sum(k_dot_q);

        float pred = fma(decay, s0_k, pred_wy);
        float ut = beta_t * (vt - pred);
        if (t < 32u) {
            u_hist[t] = ut;
        }
        float out_v = fma(decay, s0_q, fma(ut, k_dot_q, out_wy));
        if (lane == 0u && valid_v) {
            y_out[th * (size_t)Dv + (size_t)v_row] = out_v;
            u_out[th * (size_t)Dv + (size_t)v_row] = ut;
        }
    }
"""


_ZMOE_GDN_WY_COMMIT_F32_SOURCE = r"""
    uint32_t tg_v = threadgroup_position_in_grid.x;
    uint32_t h = threadgroup_position_in_grid.y;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t n_acc = params[0];
    uint32_t H = params[1];
    uint32_t Dk = params[2];
    uint32_t Dv = params[3];

    uint32_t v_row = tg_v * 4u + simd_id;
    if (v_row >= Dv) return;
    uint32_t n_chunks = (Dk + 31u) >> 5;

    size_t st_base = ((size_t)h * (size_t)Dv + (size_t)v_row) * (size_t)Dk;
    float s_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        uint32_t ki = (c << 5) + lane;
        if (ki < Dk) {
            s_reg[c] = state_in[st_base + ki];
        }
    }

    for (uint32_t step_i = 0u; step_i < n_acc; ++step_i) {
        int32_t node = path_idx[step_i];
        size_t nh = (size_t)node * (size_t)H + (size_t)h;
        float alpha = alphas[nh];
        float ut = u_wy[nh * (size_t)Dv + (size_t)v_row];
        const device float* kt_ptr = k_wy + nh * (size_t)Dk;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t ki = (c << 5) + lane;
            if (ki < Dk) {
                s_reg[c] = fma(ut, kt_ptr[ki], s_reg[c] * alpha);
            }
        }
    }

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        uint32_t ki = (c << 5) + lane;
        if (ki < Dk) {
            state_out[st_base + ki] = s_reg[c];
        }
    }
"""


def _get_gdn_wy_tree_scan_kernel() -> Any:
    k = _KERNEL_CACHE.get("gdn_wy_scan")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_gdn_wy_tree_scan_f32",
            input_names=["q_norm", "k_norm", "v_all", "alphas", "betas", "state_in", "parent_idx", "params"],
            output_names=["y_out", "u_out"],
            source=_ZMOE_GDN_WY_TREE_SCAN_F32_SOURCE,
        )
        _KERNEL_CACHE["gdn_wy_scan"] = k
    return k


def _get_gdn_wy_commit_kernel() -> Any:
    k = _KERNEL_CACHE.get("gdn_wy_commit")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_gdn_wy_commit_f32",
            input_names=["state_in", "u_wy", "k_wy", "alphas", "path_idx", "params"],
            output_names=["state_out"],
            source=_ZMOE_GDN_WY_COMMIT_F32_SOURCE,
        )
        _KERNEL_CACHE["gdn_wy_commit"] = k
    return k


def metal_gdn_wy_tree_scan(
    q_norm: Any,
    k_norm: Any,
    v_all: Any,
    alphas: Any,
    betas: Any,
    state_in: Any,
    *,
    tree_parent_idx: Any | None = None,
) -> tuple[Any, Any]:
    """State-free `TreeWY` GDN scan on Apple Metal (`0` ring-state writes, supports branching trees `T <= 32`)."""
    t_len, num_h, dk = int(q_norm.shape[0]), int(q_norm.shape[1]), int(q_norm.shape[2])
    if dk > 256 or t_len > 32:
        raise ValueError(f"metal_gdn_wy_tree_scan requires dk <= 256 and t_len <= 32, got dk={dk}, t_len={t_len}")
    dv = int(v_all.shape[2])
    is_tree = 1 if tree_parent_idx is not None else 0
    par_arg = tree_parent_idx.astype(mx.int32) if tree_parent_idx is not None else _get_params(0)
    p = _get_params(t_len, num_h, dk, dv, is_tree)
    n_tg_v = (dv + 3) // 4
    y_out, u_out = _get_gdn_wy_tree_scan_kernel()(
        inputs=[q_norm, k_norm, v_all, alphas.reshape(t_len, num_h), betas.reshape(t_len, num_h), state_in, par_arg, p],
        grid=(n_tg_v * 128, num_h, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, num_h, dv), (t_len, num_h, dv)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return y_out, u_out


def metal_gdn_wy_commit(
    state_in: Any,
    u_wy: Any,
    k_wy: Any,
    alphas_wy: Any,
    accepted_path: Any,
    n_accepted: int,
) -> Any:
    """Apply `n_accepted` (`<= 16`) rank-1 WY updates to `state_in` in 1 Metal launch."""
    n_acc = int(n_accepted)
    if n_acc <= 0:
        return state_in
    num_h, dv, dk = int(state_in.shape[0]), int(state_in.shape[1]), int(state_in.shape[2])
    if dk > 256:
        raise ValueError(f"metal_gdn_wy_commit requires dk <= 256, got dk={dk}")
    p = _get_params(n_acc, num_h, dk, dv)
    n_tg_v = (dv + 3) // 4
    (state_out,) = _get_gdn_wy_commit_kernel()(
        inputs=[state_in, u_wy, k_wy, alphas_wy.reshape(-1, num_h), accepted_path.astype(mx.int32), p],
        grid=(n_tg_v * 128, num_h, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_h, dv, dk)],
        output_dtypes=[mx.float32],
    )
    return state_out


@dataclass
class Metal2Plus2LayerBank:
    """Device-resident `mx.array` bank for one MoE layer (`Hot 4-bit` + `Cold/Warm Hi-2bit` + optional `Nested Lo`)."""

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
    has_nested_lo: bool = False
    skip_lo_plane: bool = False
    top_lo_k: int | None = None
    cold_lo_w13: Any = None  # uint32 [N_lo, 2*N, K // 16]
    cold_lo_w2: Any = None  # uint32 [N_lo, K, N // 16]
    lo_slot_map: Any = None  # int32 [E] (-1 -> Hi-only +1.5*s, >=0 -> index into cold_lo_w13/cold_lo_w2)
    # `.zmoe v2` progressive `2+1+1` (`M3` `Mid`-plane + `Gaussian LUT` + `FP16` outlier columns)
    is_v2: bool = False
    v2_profile: str = "M"
    cold_mid_w13: Any = None  # uint32 [N_cold, 2*N, K // 32]
    cold_mid_w2: Any = None  # uint32 [N_cold, K, N // 32]
    out13_idx: Any = None  # int32 [E, K13]
    out13_w: Any = None  # float16 [E, 2*N, K13]
    out13_cnt: Any = None  # int32 [E]
    out2_idx: Any = None  # int32 [E, K2]
    out2_w: Any = None  # float16 [E, K, K2]
    out2_cnt: Any = None  # int32 [E]


def _dilate_2bit_u16_mlx(x: Any) -> Any:
    v = x & mx.array(0x0000FFFF, dtype=mx.uint32)
    v = (v | (v << 8)) & mx.array(0x00FF00FF, dtype=mx.uint32)
    v = (v | (v << 4)) & mx.array(0x0F0F0F0F, dtype=mx.uint32)
    return (v | (v << 2)) & mx.array(0x33333333, dtype=mx.uint32)


def _merge_hi_lo_mlx(hi_w: Any, lo_w: Any) -> Any:
    """Fuse `hi_w` + `lo_w` (`uint32 [..., C // 16]`) into exact 4-bit `uint32 [..., C // 8]` on Apple Metal."""
    w0 = (_dilate_2bit_u16_mlx(hi_w) << 2) | _dilate_2bit_u16_mlx(lo_w)
    w1 = (_dilate_2bit_u16_mlx(hi_w >> 16) << 2) | _dilate_2bit_u16_mlx(lo_w >> 16)
    return mx.stack([w0, w1], axis=-1).reshape(*hi_w.shape[:-1], hi_w.shape[-1] * 2)


_METAL_BUCKET_PER_SLOT: dict[int, bool] = {1: True}


def set_metal_bucket_per_slot(m_tok: int, use_per_slot: bool) -> bool:
    """Pin `per-slot` vs `octa-dedup` Metal 2+2 MoE kernel for speculative bucket `m_tok`."""
    m = int(m_tok)
    val = True if m <= 1 else bool(use_per_slot)
    prev = _METAL_BUCKET_PER_SLOT.get(m)
    _METAL_BUCKET_PER_SLOT[m] = val
    return prev != val


def _silu_mlx(x: Any) -> Any:
    return x * mx.sigmoid(x)


def _metal_moe_2plus2_v2_bank_forward(
    x: Any,
    expert_ids: Any,
    scores: Any,
    bank: Metal2Plus2LayerBank,
) -> Any:
    """MLX GPU `.zmoe v2` (`2+1+1` + `Gaussian LUT` + `M3` `3.5b` + `N-Fast` + `FP16` outliers) dual-tier MoE forward."""
    orig_prefix = x.shape[:-1]
    k_dim = bank.hidden_dim
    inter_dim = bank.inter_dim
    top_k = int(expert_ids.shape[-1])
    x_2d = x.reshape(-1, k_dim).astype(mx.float32)
    num_tok = int(x_2d.shape[0])

    mx.eval(expert_ids, scores)
    e_2d = np.asarray(expert_ids, dtype=np.int32).reshape(num_tok, top_k)
    sc_2d = np.asarray(scores, dtype=np.float32).reshape(num_tok, top_k)
    is_hot_np = np.asarray(bank.is_hot_lut, dtype=np.uint32)
    slot_np = np.asarray(bank.slot_lut, dtype=np.uint32)
    num_e = len(is_hot_np)

    raw_top_lo = getattr(bank, "top_lo_k", None)
    eff_top_lo = top_k if raw_top_lo is None else max(0, min(top_k, int(raw_top_lo)))
    use_nested = bool(
        bank.has_nested_lo and (not bank.skip_lo_plane) and bank.cold_lo_w13 is not None and eff_top_lo > 0
    )
    use_m3 = bool(bank.cold_mid_w13 is not None and bank.cold_mid_w2 is not None)

    shifts2 = mx.arange(16, dtype=mx.uint32) * 2
    shifts1 = mx.arange(32, dtype=mx.uint32)
    gauss_lut = mx.array([2.45, 5.85, 9.15, 12.55], dtype=mx.float32)

    def _deq_hot(qw: Any, sc: Any, zr: Any) -> Any:
        return mx.dequantize(qw, sc, zr, group_size=64, bits=4).astype(mx.float32)

    def _deq_nested(q_hi: Any, q_lo: Any, sc: Any, zr: Any) -> Any:
        q4 = _merge_hi_lo_mlx(q_hi, q_lo)
        return mx.dequantize(q4, sc, zr, group_size=64, bits=4).astype(mx.float32)

    def _deq_m3(q_hi: Any, q_mid: Any, sc: Any, zr: Any, out_r: int, in_c: int) -> Any:
        qh = ((q_hi[..., None] >> shifts2) & mx.array(0x3, dtype=mx.uint32)).reshape(out_r, in_c // 64, 64)
        qm = ((q_mid[..., None] >> shifts1) & mx.array(0x1, dtype=mx.uint32)).reshape(out_r, in_c // 64, 64)
        code3 = 2.0 * (2 * qh + qm).astype(mx.float32) + 0.5
        s4 = sc.astype(mx.float32)[..., None]
        z4 = zr.astype(mx.float32)[..., None]
        return (z4 + s4 * code3).reshape(out_r, in_c)

    def _deq_hi_gauss(q_hi: Any, sc: Any, zr: Any, out_r: int, in_c: int) -> Any:
        qh = ((q_hi[..., None] >> shifts2) & mx.array(0x3, dtype=mx.uint32)).reshape(out_r, in_c // 64, 64)
        s4 = sc.astype(mx.float32)[..., None]
        z4 = zr.astype(mx.float32)[..., None]
        return (z4 + s4 * gauss_lut[qh.astype(mx.int32)]).reshape(out_r, in_c)

    out13_cnt_np = np.asarray(bank.out13_cnt, dtype=np.int32) if bank.out13_cnt is not None else None
    out2_cnt_np = np.asarray(bank.out2_cnt, dtype=np.int32) if bank.out2_cnt is not None else None
    out13_idx_np = np.asarray(bank.out13_idx, dtype=np.int32) if bank.out13_idx is not None else None
    out2_idx_np = np.asarray(bank.out2_idx, dtype=np.int32) if bank.out2_idx is not None else None

    w_cache: dict[tuple[int, bool], tuple[Any, Any]] = {}
    rows_out: list[Any] = []
    for m in range(num_tok):
        xm = x_2d[m]
        if use_nested and eff_top_lo < top_k:
            ord_m = np.argsort(-sc_2d[m], kind="stable")[:eff_top_lo]
            top_j_slots: set[int] | None = {int(v) for v in ord_m}
        else:
            top_j_slots = None
        acc = mx.zeros((k_dim,), dtype=mx.float32)
        for s in range(top_k):
            eid = int(e_2d[m, s])
            sc_v = float(sc_2d[m, s])
            if eid < 0 or eid >= num_e or sc_v == 0.0:
                continue
            want_lo = use_nested and (top_j_slots is None or s in top_j_slots)
            key = (eid, want_lo)
            cached = w_cache.get(key)
            if cached is None:
                c_slot = int(slot_np[eid])
                if is_hot_np[eid] != 0:
                    w13 = _deq_hot(bank.hot_w13[c_slot], bank.hot_s13[c_slot], bank.hot_z13[c_slot])
                    w2 = _deq_hot(bank.hot_w2[c_slot], bank.hot_s2[c_slot], bank.hot_z2[c_slot])
                elif want_lo:
                    w13 = _deq_nested(
                        bank.cold_w13[c_slot], bank.cold_lo_w13[c_slot], bank.cold_s13[c_slot], bank.cold_z13[c_slot]
                    )
                    w2 = _deq_nested(
                        bank.cold_w2[c_slot], bank.cold_lo_w2[c_slot], bank.cold_s2[c_slot], bank.cold_z2[c_slot]
                    )
                elif use_m3:
                    w13 = _deq_m3(
                        bank.cold_w13[c_slot],
                        bank.cold_mid_w13[c_slot],
                        bank.cold_s13[c_slot],
                        bank.cold_z13[c_slot],
                        2 * inter_dim,
                        k_dim,
                    )
                    w2 = _deq_m3(
                        bank.cold_w2[c_slot],
                        bank.cold_mid_w2[c_slot],
                        bank.cold_s2[c_slot],
                        bank.cold_z2[c_slot],
                        k_dim,
                        inter_dim,
                    )
                else:
                    w13 = _deq_hi_gauss(
                        bank.cold_w13[c_slot], bank.cold_s13[c_slot], bank.cold_z13[c_slot], 2 * inter_dim, k_dim
                    )
                    w2 = _deq_hi_gauss(
                        bank.cold_w2[c_slot], bank.cold_s2[c_slot], bank.cold_z2[c_slot], k_dim, inter_dim
                    )
                w_cache[key] = (w13, w2)
            else:
                w13, w2 = cached

            gu = mx.matmul(w13, xm)
            if out13_cnt_np is not None and out13_idx_np is not None and bank.out13_w is not None:
                c13 = int(out13_cnt_np[eid])
                if c13 > 0:
                    idx13 = mx.array(out13_idx_np[eid, :c13], dtype=mx.int32)
                    ow13 = bank.out13_w[eid, :, :c13].astype(mx.float32)
                    gu = gu + mx.matmul(ow13, xm[idx13])
            act = _silu_mlx(gu[:inter_dim]) * gu[inter_dim:]
            y = mx.matmul(w2, act)
            if out2_cnt_np is not None and out2_idx_np is not None and bank.out2_w is not None:
                c2 = int(out2_cnt_np[eid])
                if c2 > 0:
                    idx2 = mx.array(out2_idx_np[eid, :c2], dtype=mx.int32)
                    ow2 = bank.out2_w[eid, :, :c2].astype(mx.float32)
                    y = y + mx.matmul(ow2, act[idx2])
            acc = acc + y * sc_v
        rows_out.append(acc)

    return mx.stack(rows_out, axis=0).reshape(*orig_prefix, k_dim).astype(x.dtype)


def metal_moe_2plus2_forward(
    x: Any,
    expert_ids: Any,
    scores: Any,
    bank: Metal2Plus2LayerBank,
    *,
    force_per_slot: bool | None = None,
    use_simdgroup_matrix: bool | None = None,
    shared_out: Any | None = None,
    shared_gate_logit: Any | None = None,
    residual: Any | None = None,
) -> Any:
    """Execute zero-atomic Progressive `2+2` MoE FFN with in-kernel `(q_hi << 2) | q_lo` merge on Apple Metal."""
    if not HAS_MLX:
        raise RuntimeError("MLX is required for metal_moe_2plus2_forward")

    if getattr(bank, "is_v2", False):
        return metal_moe_2p1p1_forward(
            x,
            expert_ids,
            scores,
            bank,
            shared_out=shared_out,
            shared_gate_logit=shared_gate_logit,
            residual=residual,
        )

    orig_prefix = x.shape[:-1]
    k_dim = bank.hidden_dim
    inter_dim = bank.inter_dim
    top_k = int(expert_ids.shape[-1])

    x_2d = x.reshape(-1, k_dim)
    num_tok = int(x_2d.shape[0])
    num_slots = num_tok * top_k

    use_nested_lo = bool(
        bank.has_nested_lo and (not bank.skip_lo_plane) and bank.cold_lo_w13 is not None and bank.cold_lo_w2 is not None
    )
    raw_top_lo = getattr(bank, "top_lo_k", None)
    eff_top_lo = top_k if raw_top_lo is None else max(0, min(top_k, int(raw_top_lo)))
    if use_nested_lo and eff_top_lo <= 0:
        use_nested_lo = False

    if use_nested_lo and eff_top_lo < top_k:
        e_2d = expert_ids.reshape(num_tok, top_k)
        s_2d = scores.reshape(num_tok, top_k)
        ord_idx = mx.argsort(-s_2d.astype(mx.float32), axis=-1)
        e_flat = mx.take_along_axis(e_2d, ord_idx, axis=-1).reshape(-1).astype(mx.int32)
        sc_flat = mx.take_along_axis(s_2d, ord_idx, axis=-1).reshape(-1).astype(x.dtype)
        force_per_slot = True
    else:
        e_flat = expert_ids.reshape(-1).astype(mx.int32)
        sc_flat = scores.reshape(-1).astype(x.dtype)

    if use_nested_lo:
        lo_slot_map_arg = (
            bank.lo_slot_map
            if bank.lo_slot_map is not None
            else mx.where(bank.is_hot_lut == 0, bank.slot_lut.astype(mx.int32), -1)
        )
        cold_lo_w13_arg = bank.cold_lo_w13
        cold_lo_w2_arg = bank.cold_lo_w2
        use_lo_flag = 1
    else:
        lo_slot_map_arg = _get_cached_dummy((1,), mx.int32)
        cold_lo_w13_arg = bank.cold_w13
        cold_lo_w2_arg = bank.cold_w2
        use_lo_flag = 0

    eff_per_slot = _METAL_BUCKET_PER_SLOT.get(num_tok, False) if force_per_slot is None else bool(force_per_slot)
    if use_simdgroup_matrix is not None:
        eff_simdmat = bool(use_simdgroup_matrix) and (not eff_per_slot) and (num_tok >= 4)
    else:
        if num_tok in _METAL_BUCKET_SIMDMAT:
            want_simdmat = _METAL_BUCKET_SIMDMAT[num_tok]
        else:
            n_exp_bank = int(bank.is_hot_lut.shape[0])
            want_simdmat = (
                select_metal_moe_bucket_kernel_deterministic(num_tok, n_exp_bank, top_k, inter_dim)
                == "simdgroup_matrix"
            )
        eff_simdmat = _METAL_ALLOW_SIMDMAT and (not eff_per_slot) and (num_tok >= 4) and want_simdmat

    if eff_simdmat:
        if num_slots > 1024:
            chunk_tok = max(4, 1024 // max(1, top_k))
            e_mat = expert_ids.reshape(num_tok, top_k)
            s_mat = scores.reshape(num_tok, top_k)
            sh_mat = shared_out.reshape(num_tok, k_dim) if shared_out is not None else None
            g_mat = shared_gate_logit.reshape(num_tok, -1) if shared_gate_logit is not None else None
            r_mat = residual.reshape(num_tok, k_dim) if residual is not None else None
            parts = [
                metal_moe_2plus2_forward(
                    x_2d[s : s + chunk_tok],
                    e_mat[s : s + chunk_tok],
                    s_mat[s : s + chunk_tok],
                    bank,
                    use_simdgroup_matrix=True,
                    shared_out=sh_mat[s : s + chunk_tok] if sh_mat is not None else None,
                    shared_gate_logit=g_mat[s : s + chunk_tok] if g_mat is not None else None,
                    residual=r_mat[s : s + chunk_tok] if r_mat is not None else None,
                )
                for s in range(0, num_tok, chunk_tok)
            ]
            return mx.concatenate(parts, axis=0).reshape(*orig_prefix, k_dim)

        p_pack8 = _get_params(num_slots)
        u_eids8, u_slots8, u_cnt8, inv_s8 = _get_pack_mat8_kernel()(
            inputs=[e_flat, sc_flat, p_pack8],
            template=[("T", x.dtype)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(num_slots,), (num_slots * 8,), (num_slots,), (num_slots + 1,)],
            output_dtypes=[mx.int32, mx.uint16, mx.uint16, mx.uint16],
        )
        n_tg_w13_sm = (inter_dim + 31) // 32
        p_w13_sm = _get_params(inter_dim, k_dim, top_k, use_lo_flag)
        (act_sm,) = _get_simdmat_w13_kernel()(
            inputs=[
                x_2d,
                u_eids8,
                u_slots8,
                u_cnt8,
                bank.is_hot_lut,
                bank.slot_lut,
                lo_slot_map_arg,
                bank.hot_w13,
                bank.hot_s13,
                bank.hot_z13,
                bank.cold_w13,
                bank.cold_s13,
                bank.cold_z13,
                cold_lo_w13_arg,
                p_w13_sm,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s13.dtype)],
            grid=(n_tg_w13_sm * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, inter_dim)],
            output_dtypes=[x.dtype],
        )
        n_tg_w2_sm = (k_dim + 31) // 32
        p_w2_sm = _get_params(k_dim, inter_dim, use_lo_flag)
        (slot_out_sm,) = _get_simdmat_w2_kernel()(
            inputs=[
                act_sm,
                sc_flat,
                u_eids8,
                u_slots8,
                u_cnt8,
                inv_s8,
                bank.is_hot_lut,
                bank.slot_lut,
                lo_slot_map_arg,
                bank.hot_w2,
                bank.hot_s2,
                bank.hot_z2,
                bank.cold_w2,
                bank.cold_s2,
                bank.cold_z2,
                cold_lo_w2_arg,
                p_w2_sm,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s2.dtype)],
            grid=(n_tg_w2_sm * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, k_dim)],
            output_dtypes=[x.dtype],
        )
        out_sm = metal_w2_slot_sum_epilogue(
            slot_out_sm,
            num_tok,
            top_k,
            k_dim,
            dtype=x.dtype,
            shared_out=shared_out,
            shared_gate_logit=shared_gate_logit,
            residual=residual,
        )
        return out_sm.reshape(*orig_prefix, k_dim)

    use_octa = (not eff_per_slot) and (num_tok >= 2) and (num_slots <= 256)
    if use_octa:
        p_pack = _get_params(num_slots)
        unit_eids, unit_slots, unit_cnt, inv_slots = _get_pack_octa_kernel()(
            inputs=[e_flat, sc_flat, p_pack],
            template=[("T", x.dtype)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(num_slots,), (num_slots * 4,), (num_slots,), (num_slots + 1,)],
            output_dtypes=[mx.int32, mx.uint16, mx.uint16, mx.uint16],
        )

        n_tg_w13 = (inter_dim + 7) // 8
        p_w13 = _get_params(inter_dim, k_dim, top_k, use_lo_flag)
        (act_flat,) = _get_octa_w13_kernel()(
            inputs=[
                x_2d,
                unit_eids,
                unit_slots,
                unit_cnt,
                bank.is_hot_lut,
                bank.slot_lut,
                lo_slot_map_arg,
                bank.hot_w13,
                bank.hot_s13,
                bank.hot_z13,
                bank.cold_w13,
                bank.cold_s13,
                bank.cold_z13,
                cold_lo_w13_arg,
                p_w13,
            ],
            template=[("T", x.dtype), ("S", bank.hot_s13.dtype)],
            grid=(n_tg_w13 * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, inter_dim)],
            output_dtypes=[x.dtype],
        )

        n_tg_w2 = (k_dim + 15) // 16
        p_w2 = _get_params(k_dim, inter_dim, use_lo_flag)
        (slot_out,) = _get_octa_w2_kernel()(
            inputs=[
                act_flat,
                sc_flat,
                unit_eids,
                unit_slots,
                unit_cnt,
                inv_slots,
                bank.is_hot_lut,
                bank.slot_lut,
                lo_slot_map_arg,
                bank.hot_w2,
                bank.hot_s2,
                bank.hot_z2,
                bank.cold_w2,
                bank.cold_s2,
                bank.cold_z2,
                cold_lo_w2_arg,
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

    n_tg_w13 = (inter_dim + 3) // 4
    p_w13 = _get_params(inter_dim, k_dim, top_k, use_lo_flag, eff_top_lo)
    (act_flat,) = _get_per_slot_w13_kernel()(
        inputs=[
            x_2d,
            e_flat,
            sc_flat,
            bank.is_hot_lut,
            bank.slot_lut,
            lo_slot_map_arg,
            bank.hot_w13,
            bank.hot_s13,
            bank.hot_z13,
            bank.cold_w13,
            bank.cold_s13,
            bank.cold_z13,
            cold_lo_w13_arg,
            p_w13,
        ],
        template=[("T", x.dtype), ("S", bank.hot_s13.dtype)],
        grid=(n_tg_w13 * 128, num_slots, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_slots, inter_dim)],
        output_dtypes=[x.dtype],
    )

    n_tg_w2 = (k_dim + 15) // 16
    p_w2 = _get_params(k_dim, inter_dim, top_k, use_lo_flag, eff_top_lo)
    (slot_out,) = _get_per_slot_w2_kernel()(
        inputs=[
            act_flat,
            e_flat,
            sc_flat,
            bank.is_hot_lut,
            bank.slot_lut,
            lo_slot_map_arg,
            bank.hot_w2,
            bank.hot_s2,
            bank.hot_z2,
            bank.cold_w2,
            bank.cold_s2,
            bank.cold_z2,
            cold_lo_w2_arg,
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


_DUMMY_TENSOR_CACHE: dict[tuple[tuple[int, ...], Any], Any] = {}


def _get_cached_dummy(shape: tuple[int, ...], dtype: Any) -> Any:
    key = (shape, dtype)
    arr = _DUMMY_TENSOR_CACHE.get(key)
    if arr is None:
        arr = mx.zeros(shape, dtype=dtype)
        _DUMMY_TENSOR_CACHE[key] = arr
    return arr


def build_metal_bank_from_numpy(
    is_hot_mask: np.ndarray,
    hot_experts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    cold_experts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    hidden_dim: int,
    inter_dim: int,
    *,
    sync_eval: bool = False,
) -> Metal2Plus2LayerBank:
    """Pack structured numpy Hot-4bit and Cold-Hi2bit lists into one `Metal2Plus2LayerBank`."""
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
            return _get_cached_dummy((1, *dummy_shape), dtype)
        if len(items) == 1:
            return mx.array(items[0][idx][None, ...])
        return mx.array(np.stack([it[idx] for it in items], axis=0))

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
    if sync_eval:
        mx.eval(bank.is_hot_lut, bank.slot_lut, bank.hot_w13, bank.cold_w13, bank.hot_w2, bank.cold_w2)
    return bank


# ---------------------------------------------------------------------------
# Task 16: .zmoe v2 (2+1+1 + Gaussian LUT + FP16 Outliers) & Metal 4 NAX
# ---------------------------------------------------------------------------

GAUSSIAN_LUT_2BIT: tuple[float, float, float, float] = (2.45, 5.85, 9.15, 12.55)


@dataclass(frozen=True)
class Packed2p1p1Matrix:
    """One `.zmoe v2` `2+1+1` quantized `[Out, In]` matrix (`G=64`) with `FP16` outlier columns."""

    hi: np.ndarray  # uint32 [Out, In // 16]
    mid: np.ndarray  # uint32 [Out, In // 32]
    lo1: np.ndarray  # uint32 [Out, In // 32]
    scales: np.ndarray  # float16 [Out, In // 64]
    zeros: np.ndarray  # float16 [Out, In // 64]
    outlier_cols: np.ndarray  # int32 [R_out]
    outlier_vals: np.ndarray  # float16 [Out, R_out]


@dataclass
class Metal2p1p1LayerBank:
    """Device-resident `.zmoe v2` `2+1+1` + `FP16` outlier bank for one MoE layer."""

    w13_hi: Any  # uint32 [E, 2*N, K // 16]
    w13_mid: Any  # uint32 [E, 2*N, K // 32]
    w13_lo1: Any  # uint32 [E, 2*N, K // 32]
    w13_scales: Any  # float16 [E, 2*N, K // 64]
    w13_zeros: Any  # float16 [E, 2*N, K // 64]
    w13_outlier_cols: Any  # int32 [E, R_out]
    w13_outlier_vals: Any  # float16 [E, 2*N, R_out]
    w2_hi: Any  # uint32 [E, K, N // 16]
    w2_mid: Any  # uint32 [E, K, N // 32]
    w2_lo1: Any  # uint32 [E, K, N // 32]
    w2_scales: Any  # float16 [E, K, N // 64]
    w2_zeros: Any  # float16 [E, K, N // 64]
    w2_outlier_cols: Any  # int32 [E, R_out]
    w2_outlier_vals: Any  # float16 [E, K, R_out]
    hidden_dim: int
    inter_dim: int
    num_outliers: int


def pack_matrix_2p1p1_g64_np(w_f32: np.ndarray, *, num_outliers: int = 4) -> Packed2p1p1Matrix:
    """Pack a `[Out, In]` float32 matrix (`In % 64 == 0`) into `.zmoe v2` `2+1+1` + `FP16` outlier columns."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    out_d, in_d = w.shape
    if in_d % 64 != 0:
        raise ValueError(f"Input dim {in_d} must be a multiple of 64")

    r_out = max(0, min(int(num_outliers), in_d))
    w_masked = w.copy()
    if r_out > 0:
        col_med = np.median(np.abs(w), axis=0) + 1e-6
        col_peak = np.max(np.abs(w), axis=0)
        score = col_peak / col_med
        top_cols = np.sort(np.argpartition(score, -r_out)[-r_out:]).astype(np.int32)
        w_masked[:, top_cols] = 0.0
    else:
        top_cols = np.zeros((0,), dtype=np.int32)

    wg = w_masked.reshape(out_d, in_d // 64, 64)
    w_min = wg.min(axis=-1)
    w_max = wg.max(axis=-1)
    scales_f16 = np.maximum((w_max - w_min) / 15.0, 1e-7).astype(np.float16)
    zeros_f16 = w_min.astype(np.float16)
    sc_f32 = scales_f16.astype(np.float32)[..., None]
    zr_f32 = zeros_f16.astype(np.float32)[..., None]

    q4 = np.clip(np.rint((wg - zr_f32) / sc_f32), 0, 15).astype(np.uint32).reshape(out_d, in_d)
    hi_bits = (q4 >> 2) & 3
    mid_bits = (q4 >> 1) & 1
    lo1_bits = q4 & 1

    hi_u32 = np.zeros((out_d, in_d // 16), dtype=np.uint32)
    for b in range(16):
        hi_u32 |= hi_bits[:, b::16] << (2 * b)

    mid_u32 = np.zeros((out_d, in_d // 32), dtype=np.uint32)
    lo1_u32 = np.zeros((out_d, in_d // 32), dtype=np.uint32)
    for b in range(32):
        mid_u32 |= mid_bits[:, b::32] << b
        lo1_u32 |= lo1_bits[:, b::32] << b

    if r_out > 0:
        grp_idx = top_cols // 64
        w_q4_out = zeros_f16.astype(np.float32)[:, grp_idx] + scales_f16.astype(np.float32)[:, grp_idx] * q4[
            :, top_cols
        ].astype(np.float32)
        out_vals = (w[:, top_cols] - w_q4_out).astype(np.float16)
    else:
        out_vals = np.zeros((out_d, 0), dtype=np.float16)

    return Packed2p1p1Matrix(
        hi=hi_u32,
        mid=mid_u32,
        lo1=lo1_u32,
        scales=scales_f16,
        zeros=zeros_f16,
        outlier_cols=top_cols,
        outlier_vals=out_vals,
    )


def pack_2p1p1_arena_record_np(
    w13: Packed2p1p1Matrix,
    w2: Packed2p1p1Matrix,
    *,
    include_v2_planes: bool = True,
) -> bytes:
    """Serialize one `(w13, w2)` `2+1+1` expert into a DirectArena record (compatible with `hi_record` prefix)."""
    parts: list[bytes] = [
        np.ascontiguousarray(w13.hi, dtype=np.uint32).tobytes(),
        np.ascontiguousarray(w13.scales, dtype=np.float16).tobytes(),
        np.ascontiguousarray(w13.zeros, dtype=np.float16).tobytes(),
        np.ascontiguousarray(w2.hi, dtype=np.uint32).tobytes(),
        np.ascontiguousarray(w2.scales, dtype=np.float16).tobytes(),
        np.ascontiguousarray(w2.zeros, dtype=np.float16).tobytes(),
    ]
    if include_v2_planes:
        parts.extend(
            [
                np.ascontiguousarray(w13.mid, dtype=np.uint32).tobytes(),
                np.ascontiguousarray(w2.mid, dtype=np.uint32).tobytes(),
                np.ascontiguousarray(w13.lo1, dtype=np.uint32).tobytes(),
                np.ascontiguousarray(w2.lo1, dtype=np.uint32).tobytes(),
                np.ascontiguousarray(w13.outlier_cols, dtype=np.int32).tobytes(),
                np.ascontiguousarray(w13.outlier_vals, dtype=np.float16).tobytes(),
                np.ascontiguousarray(w2.outlier_cols, dtype=np.int32).tobytes(),
                np.ascontiguousarray(w2.outlier_vals, dtype=np.float16).tobytes(),
            ]
        )
    return b"".join(parts)


def build_metal_2p1p1_bank_from_numpy(
    w13_packed: list[Packed2p1p1Matrix],
    w2_packed: list[Packed2p1p1Matrix],
    hidden_dim: int,
    inter_dim: int,
    *,
    sync_eval: bool = False,
) -> Metal2p1p1LayerBank:
    """Stack per-expert `Packed2p1p1Matrix` tuples into one device-resident `Metal2p1p1LayerBank`."""
    r_out = int(w13_packed[0].outlier_cols.shape[0]) if w13_packed else 0
    bank = Metal2p1p1LayerBank(
        w13_hi=mx.array(np.stack([p.hi for p in w13_packed], axis=0)),
        w13_mid=mx.array(np.stack([p.mid for p in w13_packed], axis=0)),
        w13_lo1=mx.array(np.stack([p.lo1 for p in w13_packed], axis=0)),
        w13_scales=mx.array(np.stack([p.scales for p in w13_packed], axis=0)),
        w13_zeros=mx.array(np.stack([p.zeros for p in w13_packed], axis=0)),
        w13_outlier_cols=mx.array(np.stack([p.outlier_cols for p in w13_packed], axis=0)),
        w13_outlier_vals=mx.array(np.stack([p.outlier_vals for p in w13_packed], axis=0)),
        w2_hi=mx.array(np.stack([p.hi for p in w2_packed], axis=0)),
        w2_mid=mx.array(np.stack([p.mid for p in w2_packed], axis=0)),
        w2_lo1=mx.array(np.stack([p.lo1 for p in w2_packed], axis=0)),
        w2_scales=mx.array(np.stack([p.scales for p in w2_packed], axis=0)),
        w2_zeros=mx.array(np.stack([p.zeros for p in w2_packed], axis=0)),
        w2_outlier_cols=mx.array(np.stack([p.outlier_cols for p in w2_packed], axis=0)),
        w2_outlier_vals=mx.array(np.stack([p.outlier_vals for p in w2_packed], axis=0)),
        hidden_dim=int(hidden_dim),
        inter_dim=int(inter_dim),
        num_outliers=r_out,
    )
    if sync_eval:
        mx.eval(bank.w13_hi, bank.w13_mid, bank.w13_lo1, bank.w2_hi, bank.w2_mid, bank.w2_lo1)
    return bank


_ZMOE_2P1P1_DEQUANT_HEADER = """
constant float kZmoeGaussLut[4] = {2.45f, 5.85f, 9.15f, 12.55f};

inline float zmoe_2p1p1_qeff(uint32_t hi_w, uint32_t mid_w, uint32_t lo1_w, uint32_t k_idx, uint32_t plane_mode) {
    uint32_t hi_v = (hi_w >> ((k_idx & 15u) * 2u)) & 3u;
    if (plane_mode == 0u) {
        return kZmoeGaussLut[hi_v];
    }
    uint32_t mid_v = (mid_w >> (k_idx & 31u)) & 1u;
    if (plane_mode == 1u) {
        return (float)(hi_v * 4u + mid_v * 2u) + 0.5f;
    }
    uint32_t lo_v = (lo1_w >> (k_idx & 31u)) & 1u;
    return (float)(hi_v * 4u + mid_v * 2u + lo_v);
}
"""

_ZMOE_NAX_HEADER = (
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "#include <metal_tensor>\n"
    + _ZMOE_2P1P1_DEQUANT_HEADER
)

_ZMOE_SIMDMAT_2P1P1_HEADER = "#include <metal_simdgroup_matrix>\n" + _ZMOE_2P1P1_DEQUANT_HEADER

_ZMOE_PACK_MAT32_UNITS_SOURCE = r"""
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
            if (raw_e >= 0 && sc != 0.0f) {
                my_e = raw_e;
            }
        }
        tg_e[s] = my_e;
        tg_leader[s] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = tid; s < num_slots; s += 256u) {
        int32_t my_e = tg_e[s];
        if (my_e >= 0) {
            uint32_t occ = 0u;
            for (uint32_t j = 0u; j < s; ++j) {
                if (tg_e[j] == my_e) {
                    occ += 1u;
                }
            }
            if ((occ & 31u) == 0u) {
                tg_leader[s] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint16_t u_cur = 0u;
        uint16_t inv_cur = 0u;
        for (uint32_t s = 0u; s < num_slots; ++s) {
            if (tg_e[s] < 0) {
                inv_cur += 1u;
                inv_slots[inv_cur] = (uint16_t)s;
            } else if (tg_leader[s] != 0u) {
                tg_uid[s] = u_cur;
                u_cur += 1u;
            }
        }
        inv_slots[0] = inv_cur;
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
            uint32_t base = u * 32u;
            for (uint32_t j = s; j < num_slots && c < 32u; ++j) {
                if (tg_e[j] == my_e) {
                    unit_slots[base + c] = (uint16_t)j;
                    c += 1u;
                }
            }
            for (uint32_t r = c; r < 32u; ++r) {
                unit_slots[base + r] = unit_slots[base];
            }
            unit_cnt[u] = (uint16_t)c;
        }
    }
"""

_ZMOE_NAX_2P1P1_W13_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    int32_t raw_eid = unit_eids[u];
    if (raw_eid == -1) return;

    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t plane_mode = params[3];
    uint32_t R_out = params[4];
    uint32_t arena_stride_u32 = params[5];
    uint32_t arena_v2_mode = params[6];

    uint32_t n0 = tg_n * 64u;
    if (n0 >= inter_dim) return;
    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 32u;
    uint32_t N2 = inter_dim * 2u;
    uint32_t k16 = K >> 4;
    uint32_t k32 = K >> 5;
    uint32_t n_groups = K >> 6;

    bool from_arena = (raw_eid <= -2);
    uint32_t eff_plane = from_arena ? ((arena_v2_mode != 0u) ? plane_mode : 0u) : plane_mode;
    uint32_t eff_r_out = from_arena ? ((arena_v2_mode != 0u) ? R_out : 0u) : R_out;

    const device uint32_t* base_hi;
    const device uint32_t* base_mid;
    const device uint32_t* base_lo1;
    const device half* base_sc;
    const device half* base_zr;
    const device int32_t* base_ocol;
    const device half* base_oval;
    if (!from_arena) {
        uint32_t eid = (uint32_t)raw_eid;
        size_t e_w_base = (size_t)eid * (size_t)N2;
        base_hi = w13_hi + e_w_base * (size_t)k16;
        base_mid = w13_mid + e_w_base * (size_t)k32;
        base_lo1 = w13_lo1 + e_w_base * (size_t)k32;
        base_sc = w13_scales + e_w_base * (size_t)n_groups;
        base_zr = w13_zeros + e_w_base * (size_t)n_groups;
        base_ocol = w13_outlier_cols + (size_t)eid * (size_t)R_out;
        base_oval = w13_outlier_vals + e_w_base * (size_t)R_out;
    } else {
        uint32_t ar_slot = (uint32_t)(-raw_eid - 2);
        const device uint8_t* rec = (const device uint8_t*)(
            arena_u32 + (size_t)ar_slot * (size_t)arena_stride_u32
        );
        size_t w13_hi_b = (size_t)N2 * (size_t)(K >> 2);
        size_t w13_sc_b = (size_t)N2 * (size_t)(n_groups << 1);
        base_hi = (const device uint32_t*)rec;
        base_sc = (const device half*)(rec + w13_hi_b);
        base_zr = (const device half*)(rec + w13_hi_b + w13_sc_b);
        if (arena_v2_mode != 0u) {
            size_t o_w2 = w13_hi_b + 2u * w13_sc_b;
            size_t w2_hi_b = (size_t)K * (size_t)(inter_dim >> 2);
            size_t w2_sc_b = (size_t)K * (size_t)((inter_dim >> 6) << 1);
            size_t o_v2 = o_w2 + w2_hi_b + 2u * w2_sc_b;
            size_t w13_mid_b = (size_t)N2 * (size_t)(K >> 3);
            size_t w2_mid_b = (size_t)K * (size_t)(inter_dim >> 3);
            base_mid = (const device uint32_t*)(rec + o_v2);
            base_lo1 = (const device uint32_t*)(rec + o_v2 + w13_mid_b + w2_mid_b);
            size_t o_ocol = o_v2 + 2u * w13_mid_b + 2u * w2_mid_b;
            base_ocol = (const device int32_t*)(rec + o_ocol);
            base_oval = (const device half*)(rec + o_ocol + (size_t)R_out * 4u);
        } else {
            base_mid = base_hi;
            base_lo1 = base_hi;
            base_ocol = w13_outlier_cols;
            base_oval = w13_outlier_vals;
        }
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32,
        false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup half A_tg[32 * 32];
    threadgroup half B_tg[64 * 32];
    threadgroup float Cg_tg[32 * 64];
    threadgroup float Cu_tg[32 * 64];

    for (uint32_t i = tid; i < 2048u; i += 128u) {
        Cg_tg[i] = 0.0f;
        Cu_tg[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t i = tid; i < 1024u; i += 128u) {
            uint32_t m_l = i >> 5;
            uint32_t k_l = i & 31u;
            if (m_l < cnt) {
                uint32_t tok = (uint32_t)unit_slots[sbase + m_l] / TOP_K;
                A_tg[i] = (half)(float)x[(size_t)tok * (size_t)K + (size_t)(k0 + k_l)];
            } else {
                A_tg[i] = (half)0.0h;
            }
        }
        uint32_t g = k0 >> 6;
        uint32_t k_word32 = k0 >> 5;
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            uint32_t n_l = i >> 5;
            uint32_t k_l = i & 31u;
            uint32_t row = n0 + n_l;
            if (row < inter_dim) {
                size_t r_idx = (size_t)row;
                uint32_t k_abs = k0 + k_l;
                uint32_t hi_w = base_hi[r_idx * (size_t)k16 + (k_abs >> 4)];
                uint32_t mid_w = base_mid[r_idx * (size_t)k32 + k_word32];
                uint32_t lo1_w = base_lo1[r_idx * (size_t)k32 + k_word32];
                float q_eff = zmoe_2p1p1_qeff(hi_w, mid_w, lo1_w, k_abs, eff_plane);
                float sc = (float)base_sc[r_idx * (size_t)n_groups + g];
                float zr = (float)base_zr[r_idx * (size_t)n_groups + g];
                B_tg[i] = (half)fma(q_eff, sc, zr);
            } else {
                B_tg[i] = (half)0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = metal::tensor<threadgroup half, metal::extents<int32_t, 32, 32>, metal::tensor_inline>(
            A_tg, metal::extents<int32_t, 32, 32>()
        );
        auto tB = metal::tensor<threadgroup half, metal::extents<int32_t, 32, 64>, metal::tensor_inline>(
            B_tg, metal::extents<int32_t, 32, 64>()
        );
        auto tCg = metal::tensor<threadgroup float, metal::extents<int32_t, 64, 32>, metal::tensor_inline>(
            Cg_tg, metal::extents<int32_t, 64, 32>()
        );
        op.run(tA, tB, tCg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t i = tid; i < 2048u; i += 128u) {
            uint32_t n_l = i >> 5;
            uint32_t k_l = i & 31u;
            uint32_t row = n0 + n_l;
            if (row < inter_dim) {
                size_t r_idx = (size_t)(row + inter_dim);
                uint32_t k_abs = k0 + k_l;
                uint32_t hi_w = base_hi[r_idx * (size_t)k16 + (k_abs >> 4)];
                uint32_t mid_w = base_mid[r_idx * (size_t)k32 + k_word32];
                uint32_t lo1_w = base_lo1[r_idx * (size_t)k32 + k_word32];
                float q_eff = zmoe_2p1p1_qeff(hi_w, mid_w, lo1_w, k_abs, eff_plane);
                float sc = (float)base_sc[r_idx * (size_t)n_groups + g];
                float zr = (float)base_zr[r_idx * (size_t)n_groups + g];
                B_tg[i] = (half)fma(q_eff, sc, zr);
            } else {
                B_tg[i] = (half)0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tCu = metal::tensor<threadgroup float, metal::extents<int32_t, 64, 32>, metal::tensor_inline>(
            Cu_tg, metal::extents<int32_t, 64, 32>()
        );
        op.run(tA, tB, tCu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t i = tid; i < 2048u; i += 128u) {
        uint32_t m_l = i >> 6;
        uint32_t n_l = i & 63u;
        uint32_t row = n0 + n_l;
        if (m_l < cnt && row < inter_dim) {
            uint16_t sl = unit_slots[sbase + m_l];
            uint32_t tok = (uint32_t)sl / TOP_K;
            float g_val = Cg_tg[i];
            float u_val = Cu_tg[i];
            for (uint32_t r = 0u; r < eff_r_out; ++r) {
                int32_t col = base_ocol[r];
                if (col >= 0 && (uint32_t)col < K) {
                    float xv = (float)x[(size_t)tok * (size_t)K + (size_t)col];
                    g_val = fma(xv, (float)base_oval[(size_t)row * (size_t)R_out + r], g_val);
                    u_val = fma(xv, (float)base_oval[(size_t)(row + inter_dim) * (size_t)R_out + r], u_val);
                }
            }
            out[(size_t)sl * (size_t)inter_dim + (size_t)row] = (T)((g_val / (1.0f + exp(-g_val))) * u_val);
        }
    }
"""

_ZMOE_NAX_2P1P1_W2_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t plane_mode = params[2];
    uint32_t R_out = params[3];
    uint32_t arena_stride_u32 = params[4];
    uint32_t arena_v2_mode = params[5];
    uint32_t n0 = tg_n * 64u;

    if (u == 0u && tid < 64u && (n0 + tid) < N) {
        uint32_t n_inv = (uint32_t)inv_slots[0];
        for (uint32_t i = 1u; i <= n_inv; ++i) {
            slot_out[(size_t)inv_slots[i] * (size_t)N + (size_t)(n0 + tid)] = (T)0.0f;
        }
    }

    int32_t raw_eid = unit_eids[u];
    if (raw_eid == -1 || n0 >= N) return;

    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 32u;
    uint32_t k16 = K >> 4;
    uint32_t k32 = K >> 5;
    uint32_t n_groups = K >> 6;

    bool from_arena = (raw_eid <= -2);
    uint32_t eff_plane = from_arena ? ((arena_v2_mode != 0u) ? plane_mode : 0u) : plane_mode;
    uint32_t eff_r_out = from_arena ? ((arena_v2_mode != 0u) ? R_out : 0u) : R_out;

    const device uint32_t* base_hi;
    const device uint32_t* base_mid;
    const device uint32_t* base_lo1;
    const device half* base_sc;
    const device half* base_zr;
    const device int32_t* base_ocol;
    const device half* base_oval;
    if (!from_arena) {
        uint32_t eid = (uint32_t)raw_eid;
        size_t e_w_base = (size_t)eid * (size_t)N;
        base_hi = w2_hi + e_w_base * (size_t)k16;
        base_mid = w2_mid + e_w_base * (size_t)k32;
        base_lo1 = w2_lo1 + e_w_base * (size_t)k32;
        base_sc = w2_scales + e_w_base * (size_t)n_groups;
        base_zr = w2_zeros + e_w_base * (size_t)n_groups;
        base_ocol = w2_outlier_cols + (size_t)eid * (size_t)R_out;
        base_oval = w2_outlier_vals + e_w_base * (size_t)R_out;
    } else {
        uint32_t ar_slot = (uint32_t)(-raw_eid - 2);
        const device uint8_t* rec = (const device uint8_t*)(
            arena_u32 + (size_t)ar_slot * (size_t)arena_stride_u32
        );
        size_t w13_hi_b = (size_t)(2u * K) * (size_t)(N >> 2);
        size_t w13_sc_b = (size_t)(2u * K) * (size_t)((N >> 6) << 1);
        size_t o_w2 = w13_hi_b + 2u * w13_sc_b;
        size_t w2_hi_b = (size_t)N * (size_t)(K >> 2);
        size_t w2_sc_b = (size_t)N * (size_t)(n_groups << 1);
        base_hi = (const device uint32_t*)(rec + o_w2);
        base_sc = (const device half*)(rec + o_w2 + w2_hi_b);
        base_zr = (const device half*)(rec + o_w2 + w2_hi_b + w2_sc_b);
        if (arena_v2_mode != 0u) {
            size_t o_v2 = o_w2 + w2_hi_b + 2u * w2_sc_b;
            size_t w13_mid_b = (size_t)(2u * K) * (size_t)(N >> 3);
            size_t w2_mid_b = (size_t)N * (size_t)(K >> 3);
            base_mid = (const device uint32_t*)(rec + o_v2 + w13_mid_b);
            base_lo1 = (const device uint32_t*)(rec + o_v2 + 2u * w13_mid_b + w2_mid_b);
            size_t o_w2_ocol = (
                o_v2 + 2u * w13_mid_b + 2u * w2_mid_b
                + (size_t)R_out * 4u + (size_t)(2u * K) * (size_t)R_out * 2u
            );
            base_ocol = (const device int32_t*)(rec + o_w2_ocol);
            base_oval = (const device half*)(rec + o_w2_ocol + (size_t)R_out * 4u);
        } else {
            base_mid = base_hi;
            base_lo1 = base_hi;
            base_ocol = w2_outlier_cols;
            base_oval = w2_outlier_vals;
        }
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32,
        false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup half A_tg[32 * 32];
    threadgroup half B_tg[64 * 32];
    threadgroup float C_tg[32 * 64];

    for (uint32_t i = tid; i < 2048u; i += 128u) {
        C_tg[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t i = tid; i < 1024u; i += 128u) {
            uint32_t m_l = i >> 5;
            uint32_t k_l = i & 31u;
            if (m_l < cnt) {
                uint16_t sl = unit_slots[sbase + m_l];
                A_tg[i] = (half)(float)act[(size_t)sl * (size_t)K + (size_t)(k0 + k_l)];
            } else {
                A_tg[i] = (half)0.0h;
            }
        }
        uint32_t g = k0 >> 6;
        uint32_t k_word32 = k0 >> 5;
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            uint32_t n_l = i >> 5;
            uint32_t k_l = i & 31u;
            uint32_t row = n0 + n_l;
            if (row < N) {
                size_t r_idx = (size_t)row;
                uint32_t k_abs = k0 + k_l;
                uint32_t hi_w = base_hi[r_idx * (size_t)k16 + (k_abs >> 4)];
                uint32_t mid_w = base_mid[r_idx * (size_t)k32 + k_word32];
                uint32_t lo1_w = base_lo1[r_idx * (size_t)k32 + k_word32];
                float q_eff = zmoe_2p1p1_qeff(hi_w, mid_w, lo1_w, k_abs, eff_plane);
                float sc = (float)base_sc[r_idx * (size_t)n_groups + g];
                float zr = (float)base_zr[r_idx * (size_t)n_groups + g];
                B_tg[i] = (half)fma(q_eff, sc, zr);
            } else {
                B_tg[i] = (half)0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = metal::tensor<threadgroup half, metal::extents<int32_t, 32, 32>, metal::tensor_inline>(
            A_tg, metal::extents<int32_t, 32, 32>()
        );
        auto tB = metal::tensor<threadgroup half, metal::extents<int32_t, 32, 64>, metal::tensor_inline>(
            B_tg, metal::extents<int32_t, 32, 64>()
        );
        auto tC = metal::tensor<threadgroup float, metal::extents<int32_t, 64, 32>, metal::tensor_inline>(
            C_tg, metal::extents<int32_t, 64, 32>()
        );
        op.run(tA, tB, tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t i = tid; i < 2048u; i += 128u) {
        uint32_t m_l = i >> 6;
        uint32_t n_l = i & 63u;
        uint32_t row = n0 + n_l;
        if (m_l < cnt && row < N) {
            uint16_t sl = unit_slots[sbase + m_l];
            float acc = C_tg[i];
            for (uint32_t r = 0u; r < eff_r_out; ++r) {
                int32_t col = base_ocol[r];
                if (col >= 0 && (uint32_t)col < K) {
                    float av = (float)act[(size_t)sl * (size_t)K + (size_t)col];
                    acc = fma(av, (float)base_oval[(size_t)row * (size_t)R_out + r], acc);
                }
            }
            slot_out[(size_t)sl * (size_t)N + (size_t)row] = (T)(acc * (float)scores[sl]);
        }
    }
"""

_ZMOE_NAX_DENSE_2P1P1_SOURCE = r"""
    uint32_t tg_m = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t M = params[0];
    uint32_t N = params[1];
    uint32_t K = params[2];
    uint32_t plane_mode = params[3];
    uint32_t R_out = params[4];

    uint32_t m0 = tg_m * 32u;
    uint32_t n0 = tg_n * 64u;
    if (m0 >= M || n0 >= N) return;

    uint32_t k16 = K >> 4;
    uint32_t k32 = K >> 5;
    uint32_t n_groups = K >> 6;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32,
        false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup half A_tg[32 * 32];
    threadgroup half B_tg[64 * 32];
    threadgroup float C_tg[32 * 64];

    for (uint32_t i = tid; i < 2048u; i += 128u) {
        C_tg[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t i = tid; i < 1024u; i += 128u) {
            uint32_t m_l = i >> 5;
            uint32_t k_l = i & 31u;
            uint32_t tok = m0 + m_l;
            A_tg[i] = (tok < M) ? (half)(float)x[(size_t)tok * (size_t)K + (size_t)(k0 + k_l)] : (half)0.0h;
        }
        uint32_t g = k0 >> 6;
        uint32_t k_word32 = k0 >> 5;
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            uint32_t n_l = i >> 5;
            uint32_t k_l = i & 31u;
            uint32_t row = n0 + n_l;
            if (row < N) {
                uint32_t k_abs = k0 + k_l;
                uint32_t hi_w = w_hi[(size_t)row * (size_t)k16 + (k_abs >> 4)];
                uint32_t mid_w = w_mid[(size_t)row * (size_t)k32 + k_word32];
                uint32_t lo1_w = w_lo1[(size_t)row * (size_t)k32 + k_word32];
                float q_eff = zmoe_2p1p1_qeff(hi_w, mid_w, lo1_w, k_abs, plane_mode);
                float sc = (float)w_scales[(size_t)row * (size_t)n_groups + g];
                float zr = (float)w_zeros[(size_t)row * (size_t)n_groups + g];
                B_tg[i] = (half)fma(q_eff, sc, zr);
            } else {
                B_tg[i] = (half)0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = metal::tensor<threadgroup half, metal::extents<int32_t, 32, 32>, metal::tensor_inline>(
            A_tg, metal::extents<int32_t, 32, 32>()
        );
        auto tB = metal::tensor<threadgroup half, metal::extents<int32_t, 32, 64>, metal::tensor_inline>(
            B_tg, metal::extents<int32_t, 32, 64>()
        );
        auto tC = metal::tensor<threadgroup float, metal::extents<int32_t, 64, 32>, metal::tensor_inline>(
            C_tg, metal::extents<int32_t, 64, 32>()
        );
        op.run(tA, tB, tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t i = tid; i < 2048u; i += 128u) {
        uint32_t m_l = i >> 6;
        uint32_t n_l = i & 63u;
        uint32_t tok = m0 + m_l;
        uint32_t row = n0 + n_l;
        if (tok < M && row < N) {
            float acc = C_tg[i];
            for (uint32_t r = 0u; r < R_out; ++r) {
                int32_t col = outlier_cols[r];
                if (col >= 0 && (uint32_t)col < K) {
                    float xv = (float)x[(size_t)tok * (size_t)K + (size_t)col];
                    acc = fma(xv, (float)outlier_vals[(size_t)row * (size_t)R_out + r], acc);
                }
            }
            out[(size_t)tok * (size_t)N + (size_t)row] = (T)acc;
        }
    }
"""

_ZMOE_DBUF_SIMDMAT_2P1P1_W13_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    int32_t raw_eid = unit_eids[u];
    if (raw_eid == -1) return;

    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t plane_mode = params[3];
    uint32_t R_out = params[4];
    uint32_t arena_stride_u32 = params[5];
    uint32_t arena_v2_mode = params[6];

    uint32_t n0 = tg_n * 32u + simd_id * 8u;
    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 8u;
    uint32_t N2 = inter_dim * 2u;
    uint32_t k16 = K >> 4;
    uint32_t k32 = K >> 5;
    uint32_t n_groups = K >> 6;

    bool from_arena = (raw_eid <= -2);
    uint32_t eff_plane = from_arena ? ((arena_v2_mode != 0u) ? plane_mode : 0u) : plane_mode;
    uint32_t eff_r_out = from_arena ? ((arena_v2_mode != 0u) ? R_out : 0u) : R_out;

    const device uint32_t* base_hi;
    const device uint32_t* base_mid;
    const device uint32_t* base_lo1;
    const device half* base_sc;
    const device half* base_zr;
    const device int32_t* base_ocol;
    const device half* base_oval;
    if (!from_arena) {
        uint32_t eid = (uint32_t)raw_eid;
        size_t e_base = (size_t)eid * (size_t)N2;
        base_hi = w13_hi + e_base * (size_t)k16;
        base_mid = w13_mid + e_base * (size_t)k32;
        base_lo1 = w13_lo1 + e_base * (size_t)k32;
        base_sc = w13_scales + e_base * (size_t)n_groups;
        base_zr = w13_zeros + e_base * (size_t)n_groups;
        base_ocol = w13_outlier_cols + (size_t)eid * (size_t)R_out;
        base_oval = w13_outlier_vals + e_base * (size_t)R_out;
    } else {
        uint32_t ar_slot = (uint32_t)(-raw_eid - 2);
        const device uint8_t* rec = (const device uint8_t*)(
            arena_u32 + (size_t)ar_slot * (size_t)arena_stride_u32
        );
        size_t w13_hi_b = (size_t)N2 * (size_t)(K >> 2);
        size_t w13_sc_b = (size_t)N2 * (size_t)(n_groups << 1);
        base_hi = (const device uint32_t*)rec;
        base_sc = (const device half*)(rec + w13_hi_b);
        base_zr = (const device half*)(rec + w13_hi_b + w13_sc_b);
        if (arena_v2_mode != 0u) {
            size_t o_w2 = w13_hi_b + 2u * w13_sc_b;
            size_t w2_hi_b = (size_t)K * (size_t)(inter_dim >> 2);
            size_t w2_sc_b = (size_t)K * (size_t)((inter_dim >> 6) << 1);
            size_t o_v2 = o_w2 + w2_hi_b + 2u * w2_sc_b;
            size_t w13_mid_b = (size_t)N2 * (size_t)(K >> 3);
            size_t w2_mid_b = (size_t)K * (size_t)(inter_dim >> 3);
            base_mid = (const device uint32_t*)(rec + o_v2);
            base_lo1 = (const device uint32_t*)(rec + o_v2 + w13_mid_b + w2_mid_b);
            size_t o_ocol = o_v2 + 2u * w13_mid_b + 2u * w2_mid_b;
            base_ocol = (const device int32_t*)(rec + o_ocol);
            base_oval = (const device half*)(rec + o_ocol + (size_t)R_out * 4u);
        } else {
            base_mid = base_hi;
            base_lo1 = base_hi;
            base_ocol = w13_outlier_cols;
            base_oval = w13_outlier_vals;
        }
    }

    threadgroup half tg_x[512];
    threadgroup half tg_wg[4][2][64];
    threadgroup half tg_wu[4][2][64];
    threadgroup float tg_acc_g[4][64];
    threadgroup float tg_acc_u[4][64];

    uint32_t c_load = tid >> 4;
    uint32_t k_load = (tid & 15u) << 2;
    uint16_t sl_load = unit_slots[sbase + c_load];
    const device T* xr_load = x + (size_t)(sl_load / TOP_K) * (size_t)K;

    uint32_t w_row = lane >> 2;
    uint32_t w_pair = (lane & 3u) << 1;
    uint32_t n_row = n0 + w_row;
    bool valid_row = n_row < inter_dim;

    uint32_t cell0 = lane;
    uint32_t cell1 = lane + 32u;
    uint32_t r0 = cell0 >> 3, c0 = cell0 & 7u;
    uint32_t r1 = cell1 >> 3, c1 = cell1 & 7u;
    float tot_g0 = 0.0f, tot_g1 = 0.0f;
    float tot_u0 = 0.0f, tot_u1 = 0.0f;

    size_t r_use = (size_t)(valid_row ? n_row : 0u);
    const device uint32_t* wg_hi_row = base_hi + r_use * (size_t)k16;
    const device uint32_t* wu_hi_row = base_hi + (r_use + inter_dim) * (size_t)k16;
    const device uint32_t* wg_mid_row = base_mid + r_use * (size_t)k32;
    const device uint32_t* wu_mid_row = base_mid + (r_use + inter_dim) * (size_t)k32;
    const device uint32_t* wg_lo_row = base_lo1 + r_use * (size_t)k32;
    const device uint32_t* wu_lo_row = base_lo1 + (r_use + inter_dim) * (size_t)k32;
    const device half* wg_sc_row = base_sc + r_use * (size_t)n_groups;
    const device half* wu_sc_row = base_sc + (r_use + inter_dim) * (size_t)n_groups;
    const device half* wg_zr_row = base_zr + r_use * (size_t)n_groups;
    const device half* wu_zr_row = base_zr + (r_use + inter_dim) * (size_t)n_groups;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        if (c_load < cnt) {
            vec<T, 4> xv = *(const device vec<T, 4>*)(xr_load + (g << 6) + k_load);
            tg_x[(k_load + 0u) * 8u + c_load] = (half)(float)xv.x;
            tg_x[(k_load + 1u) * 8u + c_load] = (half)(float)xv.y;
            tg_x[(k_load + 2u) * 8u + c_load] = (half)(float)xv.z;
            tg_x[(k_load + 3u) * 8u + c_load] = (half)(float)xv.w;
        } else {
            tg_x[(k_load + 0u) * 8u + c_load] = (half)0.0h;
            tg_x[(k_load + 1u) * 8u + c_load] = (half)0.0h;
            tg_x[(k_load + 2u) * 8u + c_load] = (half)0.0h;
            tg_x[(k_load + 3u) * 8u + c_load] = (half)0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n0 < inter_dim) {
            simdgroup_matrix<float, 8, 8> dg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> du = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<half, 8, 8> mat_wg;
            simdgroup_matrix<half, 8, 8> mat_wu;
            simdgroup_matrix<half, 8, 8> mat_x;

            float g_sc = valid_row ? (float)wg_sc_row[g] : 0.0f;
            float g_zr = valid_row ? (float)wg_zr_row[g] : 0.0f;
            float u_sc = valid_row ? (float)wu_sc_row[g] : 0.0f;
            float u_zr = valid_row ? (float)wu_zr_row[g] : 0.0f;

            #define ZMOE_DB_LOAD_W13(SUB_IDX, BUF_IDX) { \
                uint32_t k_abs = (g << 6) + ((SUB_IDX) << 3) + w_pair; \
                uint32_t hi_w_i = k_abs >> 4; \
                uint32_t ml_w_i = k_abs >> 5; \
                uint32_t gh = valid_row ? wg_hi_row[hi_w_i] : 0u; \
                uint32_t gm = valid_row ? wg_mid_row[ml_w_i] : 0u; \
                uint32_t gl = valid_row ? wg_lo_row[ml_w_i] : 0u; \
                uint32_t uh = valid_row ? wu_hi_row[hi_w_i] : 0u; \
                uint32_t um = valid_row ? wu_mid_row[ml_w_i] : 0u; \
                uint32_t ul = valid_row ? wu_lo_row[ml_w_i] : 0u; \
                tg_wg[simd_id][BUF_IDX][w_row * 8u + w_pair + 0u] = (half)fma( \
                    zmoe_2p1p1_qeff(gh, gm, gl, k_abs + 0u, eff_plane), g_sc, g_zr); \
                tg_wg[simd_id][BUF_IDX][w_row * 8u + w_pair + 1u] = (half)fma( \
                    zmoe_2p1p1_qeff(gh, gm, gl, k_abs + 1u, eff_plane), g_sc, g_zr); \
                tg_wu[simd_id][BUF_IDX][w_row * 8u + w_pair + 0u] = (half)fma( \
                    zmoe_2p1p1_qeff(uh, um, ul, k_abs + 0u, eff_plane), u_sc, u_zr); \
                tg_wu[simd_id][BUF_IDX][w_row * 8u + w_pair + 1u] = (half)fma( \
                    zmoe_2p1p1_qeff(uh, um, ul, k_abs + 1u, eff_plane), u_sc, u_zr); \
            }

            ZMOE_DB_LOAD_W13(0u, 0u)
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                uint32_t buf = sub & 1u;
                if (sub + 1u < 8u) {
                    ZMOE_DB_LOAD_W13(sub + 1u, buf ^ 1u)
                }
                simdgroup_load(mat_x, tg_x + (sub << 6), 8);
                simdgroup_load(mat_wg, &tg_wg[simd_id][buf][0], 8);
                simdgroup_load(mat_wu, &tg_wu[simd_id][buf][0], 8);
                simdgroup_multiply_accumulate(dg, mat_wg, mat_x, dg);
                simdgroup_multiply_accumulate(du, mat_wu, mat_x, du);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            #undef ZMOE_DB_LOAD_W13

            simdgroup_store(dg, &tg_acc_g[simd_id][0], 8);
            simdgroup_store(du, &tg_acc_u[simd_id][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if ((n0 + r0) < inter_dim) {
                tot_g0 += tg_acc_g[simd_id][cell0];
                tot_u0 += tg_acc_u[simd_id][cell0];
            }
            if ((n0 + r1) < inter_dim) {
                tot_g1 += tg_acc_g[simd_id][cell1];
                tot_u1 += tg_acc_u[simd_id][cell1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c0 < cnt && (n0 + r0) < inter_dim) {
        uint16_t sl = unit_slots[sbase + c0];
        uint32_t tok = (uint32_t)sl / TOP_K;
        uint32_t row = n0 + r0;
        for (uint32_t r = 0u; r < eff_r_out; ++r) {
            int32_t col = base_ocol[r];
            if (col >= 0 && (uint32_t)col < K) {
                float xv = (float)x[(size_t)tok * (size_t)K + (size_t)col];
                tot_g0 = fma(xv, (float)base_oval[(size_t)row * (size_t)R_out + r], tot_g0);
                tot_u0 = fma(xv, (float)base_oval[(size_t)(row + inter_dim) * (size_t)R_out + r], tot_u0);
            }
        }
        out[(size_t)sl * (size_t)inter_dim + (size_t)row] = (T)((tot_g0 / (1.0f + exp(-tot_g0))) * tot_u0);
    }
    if (c1 < cnt && (n0 + r1) < inter_dim) {
        uint16_t sl = unit_slots[sbase + c1];
        uint32_t tok = (uint32_t)sl / TOP_K;
        uint32_t row = n0 + r1;
        for (uint32_t r = 0u; r < eff_r_out; ++r) {
            int32_t col = base_ocol[r];
            if (col >= 0 && (uint32_t)col < K) {
                float xv = (float)x[(size_t)tok * (size_t)K + (size_t)col];
                tot_g1 = fma(xv, (float)base_oval[(size_t)row * (size_t)R_out + r], tot_g1);
                tot_u1 = fma(xv, (float)base_oval[(size_t)(row + inter_dim) * (size_t)R_out + r], tot_u1);
            }
        }
        out[(size_t)sl * (size_t)inter_dim + (size_t)row] = (T)((tot_g1 / (1.0f + exp(-tot_g1))) * tot_u1);
    }
"""

_ZMOE_DBUF_SIMDMAT_2P1P1_W2_SOURCE = r"""
    uint32_t u = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t plane_mode = params[2];
    uint32_t R_out = params[3];
    uint32_t arena_stride_u32 = params[4];
    uint32_t arena_v2_mode = params[5];
    uint32_t n0 = tg_n * 32u + simd_id * 8u;

    if (u == 0u && lane < 8u && (n0 + lane) < N) {
        uint32_t n_inv = (uint32_t)inv_slots[0];
        for (uint32_t i = 1u; i <= n_inv; ++i) {
            slot_out[(size_t)inv_slots[i] * (size_t)N + (size_t)(n0 + lane)] = (T)0.0f;
        }
    }

    int32_t raw_eid = unit_eids[u];
    if (raw_eid == -1) return;

    uint32_t cnt = (uint32_t)unit_cnt[u];
    uint32_t sbase = u * 8u;
    uint32_t k16 = K >> 4;
    uint32_t k32 = K >> 5;
    uint32_t n_groups = K >> 6;

    bool from_arena = (raw_eid <= -2);
    uint32_t eff_plane = from_arena ? ((arena_v2_mode != 0u) ? plane_mode : 0u) : plane_mode;
    uint32_t eff_r_out = from_arena ? ((arena_v2_mode != 0u) ? R_out : 0u) : R_out;

    const device uint32_t* base_hi;
    const device uint32_t* base_mid;
    const device uint32_t* base_lo1;
    const device half* base_sc;
    const device half* base_zr;
    const device int32_t* base_ocol;
    const device half* base_oval;
    if (!from_arena) {
        uint32_t eid = (uint32_t)raw_eid;
        size_t e_base = (size_t)eid * (size_t)N;
        base_hi = w2_hi + e_base * (size_t)k16;
        base_mid = w2_mid + e_base * (size_t)k32;
        base_lo1 = w2_lo1 + e_base * (size_t)k32;
        base_sc = w2_scales + e_base * (size_t)n_groups;
        base_zr = w2_zeros + e_base * (size_t)n_groups;
        base_ocol = w2_outlier_cols + (size_t)eid * (size_t)R_out;
        base_oval = w2_outlier_vals + e_base * (size_t)R_out;
    } else {
        uint32_t ar_slot = (uint32_t)(-raw_eid - 2);
        const device uint8_t* rec = (const device uint8_t*)(
            arena_u32 + (size_t)ar_slot * (size_t)arena_stride_u32
        );
        size_t w13_hi_b = (size_t)(2u * K) * (size_t)(N >> 2);
        size_t w13_sc_b = (size_t)(2u * K) * (size_t)((N >> 6) << 1);
        size_t o_w2 = w13_hi_b + 2u * w13_sc_b;
        size_t w2_hi_b = (size_t)N * (size_t)(K >> 2);
        size_t w2_sc_b = (size_t)N * (size_t)(n_groups << 1);
        base_hi = (const device uint32_t*)(rec + o_w2);
        base_sc = (const device half*)(rec + o_w2 + w2_hi_b);
        base_zr = (const device half*)(rec + o_w2 + w2_hi_b + w2_sc_b);
        if (arena_v2_mode != 0u) {
            size_t o_v2 = o_w2 + w2_hi_b + 2u * w2_sc_b;
            size_t w13_mid_b = (size_t)(2u * K) * (size_t)(N >> 3);
            size_t w2_mid_b = (size_t)N * (size_t)(K >> 3);
            base_mid = (const device uint32_t*)(rec + o_v2 + w13_mid_b);
            base_lo1 = (const device uint32_t*)(rec + o_v2 + 2u * w13_mid_b + w2_mid_b);
            size_t o_w2_ocol = (
                o_v2 + 2u * w13_mid_b + 2u * w2_mid_b
                + (size_t)R_out * 4u + (size_t)(2u * K) * (size_t)R_out * 2u
            );
            base_ocol = (const device int32_t*)(rec + o_w2_ocol);
            base_oval = (const device half*)(rec + o_w2_ocol + (size_t)R_out * 4u);
        } else {
            base_mid = base_hi;
            base_lo1 = base_hi;
            base_ocol = w2_outlier_cols;
            base_oval = w2_outlier_vals;
        }
    }

    threadgroup half tg_a[512];
    threadgroup half tg_w[4][2][64];
    threadgroup float tg_acc[4][64];

    uint32_t c_load = tid >> 4;
    uint32_t k_load = (tid & 15u) << 2;
    uint16_t sl_load = unit_slots[sbase + c_load];
    const device T* ar_load = act + (size_t)sl_load * (size_t)K;

    uint32_t w_row = lane >> 2;
    uint32_t w_pair = (lane & 3u) << 1;
    uint32_t n_row = n0 + w_row;
    bool valid_row = n_row < N;

    uint32_t cell0 = lane;
    uint32_t cell1 = lane + 32u;
    uint32_t r0 = cell0 >> 3, c0 = cell0 & 7u;
    uint32_t r1 = cell1 >> 3, c1 = cell1 & 7u;
    float tot0 = 0.0f, tot1 = 0.0f;

    size_t r_use = (size_t)(valid_row ? n_row : 0u);
    const device uint32_t* w_hi_row = base_hi + r_use * (size_t)k16;
    const device uint32_t* w_mid_row = base_mid + r_use * (size_t)k32;
    const device uint32_t* w_lo_row = base_lo1 + r_use * (size_t)k32;
    const device half* w_sc_row = base_sc + r_use * (size_t)n_groups;
    const device half* w_zr_row = base_zr + r_use * (size_t)n_groups;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        if (c_load < cnt) {
            vec<T, 4> av = *(const device vec<T, 4>*)(ar_load + (g << 6) + k_load);
            tg_a[(k_load + 0u) * 8u + c_load] = (half)(float)av.x;
            tg_a[(k_load + 1u) * 8u + c_load] = (half)(float)av.y;
            tg_a[(k_load + 2u) * 8u + c_load] = (half)(float)av.z;
            tg_a[(k_load + 3u) * 8u + c_load] = (half)(float)av.w;
        } else {
            tg_a[(k_load + 0u) * 8u + c_load] = (half)0.0h;
            tg_a[(k_load + 1u) * 8u + c_load] = (half)0.0h;
            tg_a[(k_load + 2u) * 8u + c_load] = (half)0.0h;
            tg_a[(k_load + 3u) * 8u + c_load] = (half)0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n0 < N) {
            simdgroup_matrix<float, 8, 8> dm = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<half, 8, 8> mat_w;
            simdgroup_matrix<half, 8, 8> mat_a;

            float w_sc = valid_row ? (float)w_sc_row[g] : 0.0f;
            float w_zr = valid_row ? (float)w_zr_row[g] : 0.0f;

            #define ZMOE_DB_LOAD_W2(SUB_IDX, BUF_IDX) { \
                uint32_t k_abs = (g << 6) + ((SUB_IDX) << 3) + w_pair; \
                uint32_t hi_w_i = k_abs >> 4; \
                uint32_t ml_w_i = k_abs >> 5; \
                uint32_t wh = valid_row ? w_hi_row[hi_w_i] : 0u; \
                uint32_t wm = valid_row ? w_mid_row[ml_w_i] : 0u; \
                uint32_t wl = valid_row ? w_lo_row[ml_w_i] : 0u; \
                tg_w[simd_id][BUF_IDX][w_row * 8u + w_pair + 0u] = (half)fma( \
                    zmoe_2p1p1_qeff(wh, wm, wl, k_abs + 0u, eff_plane), w_sc, w_zr); \
                tg_w[simd_id][BUF_IDX][w_row * 8u + w_pair + 1u] = (half)fma( \
                    zmoe_2p1p1_qeff(wh, wm, wl, k_abs + 1u, eff_plane), w_sc, w_zr); \
            }

            ZMOE_DB_LOAD_W2(0u, 0u)
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                uint32_t buf = sub & 1u;
                if (sub + 1u < 8u) {
                    ZMOE_DB_LOAD_W2(sub + 1u, buf ^ 1u)
                }
                simdgroup_load(mat_a, tg_a + (sub << 6), 8);
                simdgroup_load(mat_w, &tg_w[simd_id][buf][0], 8);
                simdgroup_multiply_accumulate(dm, mat_w, mat_a, dm);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            #undef ZMOE_DB_LOAD_W2

            simdgroup_store(dm, &tg_acc[simd_id][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if ((n0 + r0) < N) {
                tot0 += tg_acc[simd_id][cell0];
            }
            if ((n0 + r1) < N) {
                tot1 += tg_acc[simd_id][cell1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c0 < cnt && (n0 + r0) < N) {
        uint16_t sl = unit_slots[sbase + c0];
        uint32_t row = n0 + r0;
        for (uint32_t r = 0u; r < eff_r_out; ++r) {
            int32_t col = base_ocol[r];
            if (col >= 0 && (uint32_t)col < K) {
                float av = (float)act[(size_t)sl * (size_t)K + (size_t)col];
                tot0 = fma(av, (float)base_oval[(size_t)row * (size_t)R_out + r], tot0);
            }
        }
        slot_out[(size_t)sl * (size_t)N + (size_t)row] = (T)(tot0 * (float)scores[sl]);
    }
    if (c1 < cnt && (n0 + r1) < N) {
        uint16_t sl = unit_slots[sbase + c1];
        uint32_t row = n0 + r1;
        for (uint32_t r = 0u; r < eff_r_out; ++r) {
            int32_t col = base_ocol[r];
            if (col >= 0 && (uint32_t)col < K) {
                float av = (float)act[(size_t)sl * (size_t)K + (size_t)col];
                tot1 = fma(av, (float)base_oval[(size_t)row * (size_t)R_out + r], tot1);
            }
        }
        slot_out[(size_t)sl * (size_t)N + (size_t)row] = (T)(tot1 * (float)scores[sl]);
    }
"""

_ZMOE_DBUF_SIMDMAT_DENSE_2P1P1_SOURCE = r"""
    uint32_t tg_m = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t tid = thread_index_in_threadgroup;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t M = params[0];
    uint32_t N = params[1];
    uint32_t K = params[2];
    uint32_t plane_mode = params[3];
    uint32_t R_out = params[4];

    uint32_t m0 = tg_m * 8u;
    uint32_t n0 = tg_n * 32u + simd_id * 8u;
    if (m0 >= M || n0 >= N) return;
    uint32_t cnt = min(8u, M - m0);
    uint32_t k16 = K >> 4;
    uint32_t k32 = K >> 5;
    uint32_t n_groups = K >> 6;

    threadgroup half tg_x[512];
    threadgroup half tg_w[4][2][64];
    threadgroup float tg_acc[4][64];

    uint32_t c_load = tid >> 4;
    uint32_t k_load = (tid & 15u) << 2;
    uint32_t w_row = lane >> 2;
    uint32_t w_pair = (lane & 3u) << 1;
    uint32_t n_row = n0 + w_row;
    bool valid_row = n_row < N;

    uint32_t cell0 = lane;
    uint32_t cell1 = lane + 32u;
    uint32_t r0 = cell0 >> 3, c0 = cell0 & 7u;
    uint32_t r1 = cell1 >> 3, c1 = cell1 & 7u;
    float tot0 = 0.0f, tot1 = 0.0f;

    size_t r_use = (size_t)(valid_row ? n_row : 0u);
    const device uint32_t* w_hi_row = w_hi + r_use * (size_t)k16;
    const device uint32_t* w_mid_row = w_mid + r_use * (size_t)k32;
    const device uint32_t* w_lo_row = w_lo1 + r_use * (size_t)k32;
    const device half* w_sc_row = w_scales + r_use * (size_t)n_groups;
    const device half* w_zr_row = w_zeros + r_use * (size_t)n_groups;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        if (c_load < cnt) {
            vec<T, 4> xv = *(const device vec<T, 4>*)(x + (size_t)(m0 + c_load) * (size_t)K + (g << 6) + k_load);
            tg_x[(k_load + 0u) * 8u + c_load] = (half)(float)xv.x;
            tg_x[(k_load + 1u) * 8u + c_load] = (half)(float)xv.y;
            tg_x[(k_load + 2u) * 8u + c_load] = (half)(float)xv.z;
            tg_x[(k_load + 3u) * 8u + c_load] = (half)(float)xv.w;
        } else {
            tg_x[(k_load + 0u) * 8u + c_load] = (half)0.0h;
            tg_x[(k_load + 1u) * 8u + c_load] = (half)0.0h;
            tg_x[(k_load + 2u) * 8u + c_load] = (half)0.0h;
            tg_x[(k_load + 3u) * 8u + c_load] = (half)0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> dm = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<half, 8, 8> mat_w;
        simdgroup_matrix<half, 8, 8> mat_x;

        float w_sc = valid_row ? (float)w_sc_row[g] : 0.0f;
        float w_zr = valid_row ? (float)w_zr_row[g] : 0.0f;

        #define ZMOE_DB_LOAD_DW(SUB_IDX, BUF_IDX) { \
            uint32_t k_abs = (g << 6) + ((SUB_IDX) << 3) + w_pair; \
            uint32_t hi_w_i = k_abs >> 4; \
            uint32_t ml_w_i = k_abs >> 5; \
            uint32_t wh = valid_row ? w_hi_row[hi_w_i] : 0u; \
            uint32_t wm = valid_row ? w_mid_row[ml_w_i] : 0u; \
            uint32_t wl = valid_row ? w_lo_row[ml_w_i] : 0u; \
            tg_w[simd_id][BUF_IDX][w_row * 8u + w_pair + 0u] = (half)fma( \
                zmoe_2p1p1_qeff(wh, wm, wl, k_abs + 0u, plane_mode), w_sc, w_zr); \
            tg_w[simd_id][BUF_IDX][w_row * 8u + w_pair + 1u] = (half)fma( \
                zmoe_2p1p1_qeff(wh, wm, wl, k_abs + 1u, plane_mode), w_sc, w_zr); \
        }

        ZMOE_DB_LOAD_DW(0u, 0u)
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            uint32_t buf = sub & 1u;
            if (sub + 1u < 8u) {
                ZMOE_DB_LOAD_DW(sub + 1u, buf ^ 1u)
            }
            simdgroup_load(mat_x, tg_x + (sub << 6), 8);
            simdgroup_load(mat_w, &tg_w[simd_id][buf][0], 8);
            simdgroup_multiply_accumulate(dm, mat_w, mat_x, dm);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        #undef ZMOE_DB_LOAD_DW

        simdgroup_store(dm, &tg_acc[simd_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if ((n0 + r0) < N) {
            tot0 += tg_acc[simd_id][cell0];
        }
        if ((n0 + r1) < N) {
            tot1 += tg_acc[simd_id][cell1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c0 < cnt && (n0 + r0) < N) {
        uint32_t tok = m0 + c0;
        uint32_t row = n0 + r0;
        for (uint32_t r = 0u; r < R_out; ++r) {
            int32_t col = outlier_cols[r];
            if (col >= 0 && (uint32_t)col < K) {
                float xv = (float)x[(size_t)tok * (size_t)K + (size_t)col];
                tot0 = fma(xv, (float)outlier_vals[(size_t)row * (size_t)R_out + r], tot0);
            }
        }
        out[(size_t)tok * (size_t)N + (size_t)row] = (T)tot0;
    }
    if (c1 < cnt && (n0 + r1) < N) {
        uint32_t tok = m0 + c1;
        uint32_t row = n0 + r1;
        for (uint32_t r = 0u; r < R_out; ++r) {
            int32_t col = outlier_cols[r];
            if (col >= 0 && (uint32_t)col < K) {
                float xv = (float)x[(size_t)tok * (size_t)K + (size_t)col];
                tot1 = fma(xv, (float)outlier_vals[(size_t)row * (size_t)R_out + r], tot1);
            }
        }
        out[(size_t)tok * (size_t)N + (size_t)row] = (T)tot1;
    }
"""


def _get_pack_mat32_kernel(*, allow_arena: bool = False) -> Any:
    key = "pack_mat32_arena" if allow_arena else "pack_mat32"
    k = _KERNEL_CACHE.get(key)
    if k is None:
        src = (
            _ZMOE_PACK_MAT32_UNITS_SOURCE.replace("raw_e >= 0", "raw_e != -1")
            .replace("my_e >= 0", "my_e != -1")
            .replace("tg_e[s] < 0", "tg_e[s] == -1")
            if allow_arena
            else _ZMOE_PACK_MAT32_UNITS_SOURCE
        )
        k = mx.fast.metal_kernel(
            name="zmoe_pack_mat32_arena_units" if allow_arena else "zmoe_pack_mat32_units",
            input_names=["expert_ids", "scores", "params"],
            output_names=["unit_eids", "unit_slots", "unit_cnt", "inv_slots"],
            source=src,
        )
        _KERNEL_CACHE[key] = k
    return k


def _get_pack_mat8_arena_kernel() -> Any:
    k = _KERNEL_CACHE.get("pack_mat8_arena")
    if k is None:
        src = (
            _ZMOE_PACK_MAT8_UNITS_SOURCE.replace("raw_e >= 0", "raw_e != -1")
            .replace("my_e >= 0", "my_e != -1")
            .replace("tg_e[s] < 0", "tg_e[s] == -1")
        )
        k = mx.fast.metal_kernel(
            name="zmoe_pack_mat8_arena_units",
            input_names=["expert_ids", "scores", "params"],
            output_names=["unit_eids", "unit_slots", "unit_cnt", "inv_slots"],
            source=src,
        )
        _KERNEL_CACHE["pack_mat8_arena"] = k
    return k


def _get_nax_2p1p1_w13_kernel() -> Any:
    k = _KERNEL_CACHE.get("nax_2p1p1_w13")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_nax_2p1p1_w13",
            input_names=[
                "x",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "w13_hi",
                "w13_mid",
                "w13_lo1",
                "w13_scales",
                "w13_zeros",
                "w13_outlier_cols",
                "w13_outlier_vals",
                "arena_u32",
                "params",
            ],
            output_names=["out"],
            header=_ZMOE_NAX_HEADER,
            source=_ZMOE_NAX_2P1P1_W13_SOURCE,
        )
        _KERNEL_CACHE["nax_2p1p1_w13"] = k
    return k


def _get_nax_2p1p1_w2_kernel() -> Any:
    k = _KERNEL_CACHE.get("nax_2p1p1_w2")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_nax_2p1p1_w2",
            input_names=[
                "act",
                "scores",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "inv_slots",
                "w2_hi",
                "w2_mid",
                "w2_lo1",
                "w2_scales",
                "w2_zeros",
                "w2_outlier_cols",
                "w2_outlier_vals",
                "arena_u32",
                "params",
            ],
            output_names=["slot_out"],
            header=_ZMOE_NAX_HEADER,
            source=_ZMOE_NAX_2P1P1_W2_SOURCE,
        )
        _KERNEL_CACHE["nax_2p1p1_w2"] = k
    return k


def _get_nax_dense_2p1p1_kernel() -> Any:
    k = _KERNEL_CACHE.get("nax_dense_2p1p1")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_nax_dense_2p1p1",
            input_names=[
                "x",
                "w_hi",
                "w_mid",
                "w_lo1",
                "w_scales",
                "w_zeros",
                "outlier_cols",
                "outlier_vals",
                "params",
            ],
            output_names=["out"],
            header=_ZMOE_NAX_HEADER,
            source=_ZMOE_NAX_DENSE_2P1P1_SOURCE,
        )
        _KERNEL_CACHE["nax_dense_2p1p1"] = k
    return k


def _get_dbuf_simdmat_2p1p1_w13_kernel() -> Any:
    k = _KERNEL_CACHE.get("dbuf_simdmat_2p1p1_w13")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_dbuf_simdmat_2p1p1_w13",
            input_names=[
                "x",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "w13_hi",
                "w13_mid",
                "w13_lo1",
                "w13_scales",
                "w13_zeros",
                "w13_outlier_cols",
                "w13_outlier_vals",
                "arena_u32",
                "params",
            ],
            output_names=["out"],
            header=_ZMOE_SIMDMAT_2P1P1_HEADER,
            source=_ZMOE_DBUF_SIMDMAT_2P1P1_W13_SOURCE,
        )
        _KERNEL_CACHE["dbuf_simdmat_2p1p1_w13"] = k
    return k


def _get_dbuf_simdmat_2p1p1_w2_kernel() -> Any:
    k = _KERNEL_CACHE.get("dbuf_simdmat_2p1p1_w2")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_dbuf_simdmat_2p1p1_w2",
            input_names=[
                "act",
                "scores",
                "unit_eids",
                "unit_slots",
                "unit_cnt",
                "inv_slots",
                "w2_hi",
                "w2_mid",
                "w2_lo1",
                "w2_scales",
                "w2_zeros",
                "w2_outlier_cols",
                "w2_outlier_vals",
                "arena_u32",
                "params",
            ],
            output_names=["slot_out"],
            header=_ZMOE_SIMDMAT_2P1P1_HEADER,
            source=_ZMOE_DBUF_SIMDMAT_2P1P1_W2_SOURCE,
        )
        _KERNEL_CACHE["dbuf_simdmat_2p1p1_w2"] = k
    return k


def _get_dbuf_simdmat_dense_2p1p1_kernel() -> Any:
    k = _KERNEL_CACHE.get("dbuf_simdmat_dense_2p1p1")
    if k is None:
        k = mx.fast.metal_kernel(
            name="zmoe_dbuf_simdmat_dense_2p1p1",
            input_names=[
                "x",
                "w_hi",
                "w_mid",
                "w_lo1",
                "w_scales",
                "w_zeros",
                "outlier_cols",
                "outlier_vals",
                "params",
            ],
            output_names=["out"],
            header=_ZMOE_SIMDMAT_2P1P1_HEADER,
            source=_ZMOE_DBUF_SIMDMAT_DENSE_2P1P1_SOURCE,
        )
        _KERNEL_CACHE["dbuf_simdmat_dense_2p1p1"] = k
    return k


def _resolve_nax_dispatch(m_tok: int, backend: str | None) -> bool:
    if backend == "simdgroup_matrix":
        return False
    if backend == "nax":
        return detect_apple_metal_nax_support()
    return (m_tok >= 4) and detect_apple_metal_nax_support()


def metal_moe_2p1p1_forward(
    x: Any,
    expert_ids: Any,
    scores: Any,
    bank: Metal2p1p1LayerBank | Metal2Plus2LayerBank,
    *,
    plane_mode: int = 2,
    backend: str | None = None,
    arena_u32: Any | None = None,
    arena_stride_u32: int = 0,
    arena_v2_mode: int = 0,
    shared_out: Any | None = None,
    shared_gate_logit: Any | None = None,
    residual: Any | None = None,
) -> Any:
    """Execute `.zmoe v2` `2+1+1` + `FP16` outliers on Metal 4 NAX or double-buffered `simdgroup_matrix`."""
    if not HAS_MLX:
        raise RuntimeError("MLX is required for metal_moe_2p1p1_forward")
    if isinstance(bank, Metal2Plus2LayerBank):
        y_v2 = _metal_moe_2plus2_v2_bank_forward(x, expert_ids, scores, bank)
        if shared_out is not None:
            sh = shared_out
            if shared_gate_logit is not None:
                sh = sh * mx.sigmoid(shared_gate_logit.astype(mx.float32)).astype(sh.dtype)
            y_v2 = y_v2 + sh
        if residual is not None:
            y_v2 = y_v2 + residual
        return y_v2

    orig_prefix = x.shape[:-1]
    k_dim = bank.hidden_dim
    inter_dim = bank.inter_dim
    top_k = int(expert_ids.shape[-1])
    x_2d = x.reshape(-1, k_dim)
    num_tok = int(x_2d.shape[0])
    num_slots = num_tok * top_k
    r_out = int(bank.num_outliers)
    p_mode = int(plane_mode)
    has_arena = arena_u32 is not None and int(arena_stride_u32) > 0
    arena_arg = arena_u32 if has_arena else _get_cached_dummy((1024,), mx.uint32)
    stride_arg = int(arena_stride_u32) if has_arena else 0
    v2_arg = int(arena_v2_mode) if has_arena else 0

    if num_slots > 1024:
        chunk_tok = max(4, 1024 // max(1, top_k))
        e_mat = expert_ids.reshape(num_tok, top_k)
        s_mat = scores.reshape(num_tok, top_k)
        sh_mat = shared_out.reshape(num_tok, k_dim) if shared_out is not None else None
        g_mat = shared_gate_logit.reshape(num_tok, -1) if shared_gate_logit is not None else None
        r_mat = residual.reshape(num_tok, k_dim) if residual is not None else None
        parts = [
            metal_moe_2p1p1_forward(
                x_2d[s : s + chunk_tok],
                e_mat[s : s + chunk_tok],
                s_mat[s : s + chunk_tok],
                bank,
                plane_mode=p_mode,
                backend=backend,
                arena_u32=arena_u32,
                arena_stride_u32=arena_stride_u32,
                arena_v2_mode=arena_v2_mode,
                shared_out=sh_mat[s : s + chunk_tok] if sh_mat is not None else None,
                shared_gate_logit=g_mat[s : s + chunk_tok] if g_mat is not None else None,
                residual=r_mat[s : s + chunk_tok] if r_mat is not None else None,
            )
            for s in range(0, num_tok, chunk_tok)
        ]
        return mx.concatenate(parts, axis=0).reshape(*orig_prefix, k_dim)

    e_flat = expert_ids.reshape(-1).astype(mx.int32)
    sc_flat = scores.reshape(-1).astype(x.dtype)
    p_pack = _get_params(num_slots)
    use_nax = _resolve_nax_dispatch(num_tok, backend)

    if use_nax:
        u_eids, u_slots, u_cnt, inv_s = _get_pack_mat32_kernel(allow_arena=has_arena)(
            inputs=[e_flat, sc_flat, p_pack],
            template=[("T", x.dtype)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(num_slots,), (num_slots * 32,), (num_slots,), (num_slots + 1,)],
            output_dtypes=[mx.int32, mx.uint16, mx.uint16, mx.uint16],
        )
        n_tg_w13 = (inter_dim + 63) // 64
        p_w13 = _get_params(inter_dim, k_dim, top_k, p_mode, r_out, stride_arg, v2_arg)
        (act_flat,) = _get_nax_2p1p1_w13_kernel()(
            inputs=[
                x_2d,
                u_eids,
                u_slots,
                u_cnt,
                bank.w13_hi,
                bank.w13_mid,
                bank.w13_lo1,
                bank.w13_scales,
                bank.w13_zeros,
                bank.w13_outlier_cols,
                bank.w13_outlier_vals,
                arena_arg,
                p_w13,
            ],
            template=[("T", x.dtype)],
            grid=(n_tg_w13 * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, inter_dim)],
            output_dtypes=[x.dtype],
        )
        n_tg_w2 = (k_dim + 63) // 64
        p_w2 = _get_params(k_dim, inter_dim, p_mode, r_out, stride_arg, v2_arg)
        (slot_out,) = _get_nax_2p1p1_w2_kernel()(
            inputs=[
                act_flat,
                sc_flat,
                u_eids,
                u_slots,
                u_cnt,
                inv_s,
                bank.w2_hi,
                bank.w2_mid,
                bank.w2_lo1,
                bank.w2_scales,
                bank.w2_zeros,
                bank.w2_outlier_cols,
                bank.w2_outlier_vals,
                arena_arg,
                p_w2,
            ],
            template=[("T", x.dtype)],
            grid=(n_tg_w2 * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, k_dim)],
            output_dtypes=[x.dtype],
        )
    else:
        pack_k = _get_pack_mat8_arena_kernel() if has_arena else _get_pack_mat8_kernel()
        u_eids, u_slots, u_cnt, inv_s = pack_k(
            inputs=[e_flat, sc_flat, p_pack],
            template=[("T", x.dtype)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(num_slots,), (num_slots * 8,), (num_slots,), (num_slots + 1,)],
            output_dtypes=[mx.int32, mx.uint16, mx.uint16, mx.uint16],
        )
        n_tg_w13 = (inter_dim + 31) // 32
        p_w13 = _get_params(inter_dim, k_dim, top_k, p_mode, r_out, stride_arg, v2_arg)
        (act_flat,) = _get_dbuf_simdmat_2p1p1_w13_kernel()(
            inputs=[
                x_2d,
                u_eids,
                u_slots,
                u_cnt,
                bank.w13_hi,
                bank.w13_mid,
                bank.w13_lo1,
                bank.w13_scales,
                bank.w13_zeros,
                bank.w13_outlier_cols,
                bank.w13_outlier_vals,
                arena_arg,
                p_w13,
            ],
            template=[("T", x.dtype)],
            grid=(n_tg_w13 * 128, num_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_slots, inter_dim)],
            output_dtypes=[x.dtype],
        )
        n_tg_w2 = (k_dim + 31) // 32
        p_w2 = _get_params(k_dim, inter_dim, p_mode, r_out, stride_arg, v2_arg)
        (slot_out,) = _get_dbuf_simdmat_2p1p1_w2_kernel()(
            inputs=[
                act_flat,
                sc_flat,
                u_eids,
                u_slots,
                u_cnt,
                inv_s,
                bank.w2_hi,
                bank.w2_mid,
                bank.w2_lo1,
                bank.w2_scales,
                bank.w2_zeros,
                bank.w2_outlier_cols,
                bank.w2_outlier_vals,
                arena_arg,
                p_w2,
            ],
            template=[("T", x.dtype)],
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


def metal_dense_2p1p1_matmul(
    x: Any,
    w_hi: Any,
    w_mid: Any,
    w_lo1: Any,
    w_scales: Any,
    w_zeros: Any,
    outlier_cols: Any,
    outlier_vals: Any,
    *,
    plane_mode: int = 2,
    backend: str | None = None,
) -> Any:
    """Dense `.zmoe v2` `2+1+1` + `FP16` outlier matmul (`Metal 4 NAX 32x64` or `simdgroup_matrix`)."""
    if not HAS_MLX:
        raise RuntimeError("MLX is required for metal_dense_2p1p1_matmul")
    orig_prefix = x.shape[:-1]
    k_dim = int(x.shape[-1])
    n_dim = int(w_hi.shape[0])
    x_2d = x.reshape(-1, k_dim)
    m_tok = int(x_2d.shape[0])
    r_out = int(outlier_cols.shape[0])
    p_vals = _get_params(m_tok, n_dim, k_dim, int(plane_mode), r_out)

    if _resolve_nax_dispatch(m_tok, backend):
        n_tg_n = (n_dim + 63) // 64
        n_tg_m = (m_tok + 31) // 32
        (out_2d,) = _get_nax_dense_2p1p1_kernel()(
            inputs=[x_2d, w_hi, w_mid, w_lo1, w_scales, w_zeros, outlier_cols, outlier_vals, p_vals],
            template=[("T", x.dtype)],
            grid=(n_tg_n * 128, n_tg_m, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tok, n_dim)],
            output_dtypes=[x.dtype],
        )
    else:
        n_tg_n = (n_dim + 31) // 32
        n_tg_m = (m_tok + 7) // 8
        (out_2d,) = _get_dbuf_simdmat_dense_2p1p1_kernel()(
            inputs=[x_2d, w_hi, w_mid, w_lo1, w_scales, w_zeros, outlier_cols, outlier_vals, p_vals],
            template=[("T", x.dtype)],
            grid=(n_tg_n * 128, n_tg_m, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tok, n_dim)],
            output_dtypes=[x.dtype],
        )
    return out_2d.reshape(*orig_prefix, n_dim)


__all__ = [
    "GAUSSIAN_LUT_2BIT",
    "HAS_MLX",
    "Metal2Plus2LayerBank",
    "Metal2p1p1LayerBank",
    "Packed2p1p1Matrix",
    "build_metal_2p1p1_bank_from_numpy",
    "build_metal_bank_from_numpy",
    "detect_apple_metal_nax_support",
    "get_apple_metal_backend_label",
    "metal_dense_2p1p1_matmul",
    "metal_gdn_recurrent_scan",
    "metal_gdn_wy_commit",
    "metal_gdn_wy_tree_scan",
    "metal_moe_2p1p1_forward",
    "metal_moe_2plus2_forward",
    "metal_w2_slot_sum_epilogue",
    "pack_2p1p1_arena_record_np",
    "pack_matrix_2p1p1_g64_np",
    "select_metal_moe_bucket_kernel_deterministic",
    "set_metal_bucket_per_slot",
    "set_metal_bucket_simdmat",
    "set_metal_simdmat_enabled",
]
