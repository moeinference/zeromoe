r"""2-Stage `Q1_0` (`G=128`) Certified Lossless Shadow `lm_head` (`M = 1..12`) for NumPy, CUDA Triton, and Apple Metal.

Decomposes each Group-128 weight vector $w_{v,g}$ into:
    $w_{v,g} = \mu_{v,g}\mathbf{1} + \alpha_{v,g} s_{v,g} + r_{v,g}$,
where $s_{v,g} \in \{-1, +1\}^{128}$ (1-bit signs), $\mu_{v,g}, \alpha_{v,g} \in \mathbb{F}_{16}$,
and stores a single certified IEEE-754 `fp16` upper-bound residual L2 norm $\|r_v\|_2$ per row (`~76 MiB` total
for `Qwen4-35B-A3B` `248,320 x 2,048` vs `285.5 MiB` INT4).

Execution guarantees `100.00%` exact greedy argmax parity against full-vocab INT4 `lm_head` across `M = 1..12`:
1. **Stage 1:** Reads the compact `Q1_0` shadow once across `M` rows to compute approximate logits
   $\tilde{\ell}_{m,v}$ and Cauchy-Schwarz upper bounds $U_{m,v} = \tilde{\ell}_{m,v} + \|r_v\|_2 \|x_m\|_2$.
2. **Stage 2:** Evaluates exact INT4 dot products on the top-`K` shortlist $S_m$ (sorted ascending by vocab ID for
   smallest-index tie-breaking) and verifies the lossless certificate
   $\max_{v \in S_m} \ell^{\text{exact}}_{m,v} > \max_{v \notin S_m} U_{m,v}$.
3. **Conditional Fallback:** Any row failing the certificate automatically falls back to exact full-vocab INT4
   evaluation inside a `CUDAGraph`-safe / `0-mx.eval` Metal conditional sequence (`fb_flag[m] == 0` exits immediately
   with zero weight reads).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from zeromoe._rs import py_dequant_int4_g64, py_pack_q1_g128, py_pack_q1_g128_from_int4_g64
from zeromoe.checkpoints.manifest import PrepackedInt4Weight

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:  # pragma: no cover
    mx = None  # type: ignore[assignment]
    HAS_MLX = False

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


_Q1_GROUP_SIZE = 128
_LUT_U8_TO_PM1_F32 = np.array(
    [[1.0 if ((b >> bit) & 1) else -1.0 for bit in range(8)] for b in range(256)],
    dtype=np.float32,
)
_LUT_U8_TO_PM1_TORCH_CACHE: dict[str, Any] = {}
_MLX_KERNEL_CACHE: dict[str, Any] = {}


def _get_torch_sign_lut(device: Any) -> Any:
    key = str(device)
    lut = _LUT_U8_TO_PM1_TORCH_CACHE.get(key)
    if lut is None:
        lut = torch.as_tensor(_LUT_U8_TO_PM1_F32, device=device, dtype=torch.float32)
        _LUT_U8_TO_PM1_TORCH_CACHE[key] = lut
    return lut


def _dequant_int4_rows_np(q4: PrepackedInt4Weight, row_ids: np.ndarray) -> np.ndarray:
    """Dequantize only `row_ids` (`[K]`) rows of a `PrepackedInt4Weight` into `float32 [K, H]`."""
    idx = np.asarray(row_ids, dtype=np.int64)
    k_rows = int(idx.shape[0])
    _, hidden_dim = q4.shape
    if k_rows == 0:
        return np.empty((0, hidden_dim), dtype=np.float32)
    q_sub = np.ascontiguousarray(q4.qweight[idx], dtype=np.uint32)
    s_sub = np.ascontiguousarray(q4.scales[idx], dtype=np.float16)
    b_sub = np.ascontiguousarray(q4.biases[idx], dtype=np.float16)
    raw = py_dequant_int4_g64(q_sub.tobytes(), s_sub.tobytes(), b_sub.tobytes(), k_rows, hidden_dim)
    return np.frombuffer(raw, dtype=np.float32).reshape(k_rows, hidden_dim).copy()


def _full_int4_argmax_np(x_rows: np.ndarray, q4: PrepackedInt4Weight) -> np.ndarray:
    """Chunked memory-bounded exact INT4 full-vocab argmax (`float32`, smallest-index tie break)."""
    m_rows, hidden_dim = x_rows.shape
    vocab_size = int(q4.qweight.shape[0])
    x_f32 = np.ascontiguousarray(x_rows, dtype=np.float32)
    chunk_v = 8192
    best_val = np.full((m_rows,), -np.inf, dtype=np.float32)
    best_id = np.zeros((m_rows,), dtype=np.int64)
    for v0 in range(0, vocab_size, chunk_v):
        v1 = min(vocab_size, v0 + chunk_v)
        n_c = v1 - v0
        raw = py_dequant_int4_g64(
            np.ascontiguousarray(q4.qweight[v0:v1], dtype=np.uint32).tobytes(),
            np.ascontiguousarray(q4.scales[v0:v1], dtype=np.float16).tobytes(),
            np.ascontiguousarray(q4.biases[v0:v1], dtype=np.float16).tobytes(),
            n_c,
            hidden_dim,
        )
        w_chunk = np.frombuffer(raw, dtype=np.float32).reshape(n_c, hidden_dim)
        logits_chunk = x_f32 @ w_chunk.T
        c_pos = np.argmax(logits_chunk, axis=-1)
        c_val = logits_chunk[np.arange(m_rows), c_pos]
        take = c_val > best_val
        best_val = np.where(take, c_val, best_val)
        best_id = np.where(take, v0 + c_pos.astype(np.int64), best_id)
    return best_id


def _full_int4_logits_np(x_rows: np.ndarray, q4: PrepackedInt4Weight) -> np.ndarray:
    m_rows, hidden_dim = x_rows.shape
    vocab_size = int(q4.qweight.shape[0])
    x_f32 = np.ascontiguousarray(x_rows, dtype=np.float32)
    out = np.empty((m_rows, vocab_size), dtype=np.float32)
    chunk_v = 8192
    for v0 in range(0, vocab_size, chunk_v):
        v1 = min(vocab_size, v0 + chunk_v)
        n_c = v1 - v0
        raw = py_dequant_int4_g64(
            np.ascontiguousarray(q4.qweight[v0:v1], dtype=np.uint32).tobytes(),
            np.ascontiguousarray(q4.scales[v0:v1], dtype=np.float16).tobytes(),
            np.ascontiguousarray(q4.biases[v0:v1], dtype=np.float16).tobytes(),
            n_c,
            hidden_dim,
        )
        w_chunk = np.frombuffer(raw, dtype=np.float32).reshape(n_c, hidden_dim)
        out[:, v0:v1] = x_f32 @ w_chunk.T
    return out


# ---------------------------------------------------------------------------
# Apple Silicon Metal Kernels (0 intermediate mx.eval syncs)
# ---------------------------------------------------------------------------

_METAL_Q1_STAGE1_UB_SOURCE = r"""
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;
    uint32_t v = threadgroup_position_in_grid.x * 4u + simd_id;

    uint32_t M = params[0];
    uint32_t V = params[1];
    uint32_t H = params[2];
    if (v >= V) return;

    uint32_t words_per_row = H >> 5u;
    uint32_t n_groups = H >> 7u;

    const device uint32_t* sw = sign_u32 + (size_t)v * words_per_row;
    const device half* mn = means_f16 + (size_t)v * n_groups;
    const device half* sc = scales_f16 + (size_t)v * n_groups;
    float r_l2 = (float)row_res_l2_f16[v];

    float acc[16];
    for (uint32_t m = 0u; m < M; ++m) {
        acc[m] = 0.0f;
    }

    for (uint32_t w = lane; w < words_per_row; w += 32u) {
        uint32_t word = sw[w];
        uint32_t g = w >> 2u;
        float mu = (float)mn[g];
        float alpha = (float)sc[g];
        float c_base = mu - alpha;
        float c_step = 2.0f * alpha;
        uint32_t k0 = w << 5u;

        for (uint32_t m = 0u; m < M; ++m) {
            const device T* xr = x + (size_t)m * H + k0;
            float x_sum = 0.0f;
            float x_bit = 0.0f;
            uint32_t wc = word;
            for (uint32_t p = 0u; p < 8u; ++p) {
                vec<T, 4> xv = *(const device vec<T, 4>*)(xr + (p << 2u));
                float f0 = (float)xv.x, f1 = (float)xv.y, f2 = (float)xv.z, f3 = (float)xv.w;
                x_sum += (f0 + f1) + (f2 + f3);
                x_bit += ((wc & 1u) ? f0 : 0.0f) + ((wc & 2u) ? f1 : 0.0f)
                       + ((wc & 4u) ? f2 : 0.0f) + ((wc & 8u) ? f3 : 0.0f);
                wc >>= 4u;
            }
            acc[m] = fma(c_step, x_bit, fma(c_base, x_sum, acc[m]));
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        float tot = simd_sum(acc[m]);
        if (lane == 0u) {
            size_t idx = (size_t)m * V + v;
            approx_out[idx] = tot;
            float xn = (float)x_norm[m];
            float cs_term = (xn > 0.0f) ? (r_l2 * xn) : 0.0f;
            ub_out[idx] = tot + cs_term + 1e-5f * abs(tot) + 1e-6f * xn + 1e-6f;
        }
    }
"""

_METAL_Q1_STAGE2_INT4_CAND_SOURCE = r"""
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;
    uint32_t k_idx = threadgroup_position_in_grid.x * 4u + simd_id;
    uint32_t m = threadgroup_position_in_grid.y;

    uint32_t K_cand = params[1];
    uint32_t H = params[2];
    if (k_idx >= K_cand) return;

    uint32_t v = cand_ids[(size_t)m * K_cand + k_idx];
    uint32_t kw = H >> 3u;
    uint32_t ng = H >> 6u;

    const device uint32_t* w_row = qw + (size_t)v * kw;
    const device half* s_row = scales + (size_t)v * ng;
    const device half* b_row = biases + (size_t)v * ng;
    const device T* x_row = x + (size_t)m * H;

    float acc = 0.0f;
    for (uint32_t w = lane; w < kw; w += 32u) {
        uint32_t word = w_row[w];
        uint32_t g = w >> 3u;
        float sc = (float)s_row[g];
        float zr = (float)b_row[g];
        uint32_t k0 = w << 3u;

        vec<T, 4> v0 = *(const device vec<T, 4>*)(x_row + k0);
        vec<T, 4> v1 = *(const device vec<T, 4>*)(x_row + k0 + 4u);
        float x0 = (float)v0.x, x1 = (float)v0.y, x2 = (float)v0.z, x3 = (float)v0.w;
        float x4 = (float)v1.x, x5 = (float)v1.y, x6 = (float)v1.z, x7 = (float)v1.w;
        float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        float dot_q = fma((float)(word & 15u), x0,
                      fma((float)((word >> 4u) & 15u), x1,
                      fma((float)((word >> 8u) & 15u), x2,
                      fma((float)((word >> 12u) & 15u), x3,
                      fma((float)((word >> 16u) & 15u), x4,
                      fma((float)((word >> 20u) & 15u), x5,
                      fma((float)((word >> 24u) & 15u), x6,
                          (float)((word >> 28u) & 15u) * x7)))))));
        acc = fma(dot_q, sc, fma(xs, zr, acc));
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        cand_logits[(size_t)m * K_cand + k_idx] = acc;
    }
"""

_METAL_Q1_STAGE2_FLOAT_CAND_SOURCE = r"""
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;
    uint32_t k_idx = threadgroup_position_in_grid.x * 4u + simd_id;
    uint32_t m = threadgroup_position_in_grid.y;

    uint32_t K_cand = params[1];
    uint32_t H = params[2];
    if (k_idx >= K_cand) return;

    uint32_t v = cand_ids[(size_t)m * K_cand + k_idx];
    const device W* w_row = wt_nk + (size_t)v * H;
    const device T* x_row = x + (size_t)m * H;

    float acc = 0.0f;
    uint32_t h4 = H >> 2u;
    for (uint32_t i = lane; i < h4; i += 32u) {
        uint32_t k0 = i << 2u;
        vec<T, 4> xv = *(const device vec<T, 4>*)(x_row + k0);
        vec<W, 4> wv = *(const device vec<W, 4>*)(w_row + k0);
        acc = fma((float)xv.x, (float)wv.x,
              fma((float)xv.y, (float)wv.y,
              fma((float)xv.z, (float)wv.z,
              fma((float)xv.w, (float)wv.w, acc))));
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        cand_logits[(size_t)m * K_cand + k_idx] = acc;
    }
"""

_METAL_Q1_COND_FULL_INT4_CHUNK_MAX_SOURCE = r"""
    uint32_t m = threadgroup_position_in_grid.y;
    if (fb_flag[m] == 0u) return;

    uint32_t tg_x = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t V = params[1];
    uint32_t H = params[2];
    uint32_t n_chunks = params[3];
    uint32_t kw = H >> 3u;
    uint32_t ng = H >> 6u;
    const device T* x_row = x + (size_t)m * H;

    float sg_best_val = -INFINITY;
    uint32_t sg_best_id = V;

    for (uint32_t it = 0u; it < 8u; ++it) {
        uint32_t v = tg_x * 32u + simd_id * 8u + it;
        if (v < V) {
            const device uint32_t* w_row = qw + (size_t)v * kw;
            const device half* s_row = scales + (size_t)v * ng;
            const device half* b_row = biases + (size_t)v * ng;

            float acc = 0.0f;
            for (uint32_t w = lane; w < kw; w += 32u) {
                uint32_t word = w_row[w];
                uint32_t g = w >> 3u;
                float sc = (float)s_row[g];
                float zr = (float)b_row[g];
                uint32_t k0 = w << 3u;

                vec<T, 4> v0 = *(const device vec<T, 4>*)(x_row + k0);
                vec<T, 4> v1 = *(const device vec<T, 4>*)(x_row + k0 + 4u);
                float x0 = (float)v0.x, x1 = (float)v0.y, x2 = (float)v0.z, x3 = (float)v0.w;
                float x4 = (float)v1.x, x5 = (float)v1.y, x6 = (float)v1.z, x7 = (float)v1.w;
                float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
                float dot_q = fma((float)(word & 15u), x0,
                              fma((float)((word >> 4u) & 15u), x1,
                              fma((float)((word >> 8u) & 15u), x2,
                              fma((float)((word >> 12u) & 15u), x3,
                              fma((float)((word >> 16u) & 15u), x4,
                              fma((float)((word >> 20u) & 15u), x5,
                              fma((float)((word >> 24u) & 15u), x6,
                                  (float)((word >> 28u) & 15u) * x7)))))));
                acc = fma(dot_q, sc, fma(xs, zr, acc));
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                if (acc > sg_best_val || (acc == sg_best_val && v < sg_best_id)) {
                    sg_best_val = acc;
                    sg_best_id = v;
                }
            }
        }
    }

    threadgroup float tg_vals[4];
    threadgroup uint32_t tg_ids[4];
    if (lane == 0u) {
        tg_vals[simd_id] = sg_best_val;
        tg_ids[simd_id] = sg_best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && lane == 0u) {
        float bv = tg_vals[0];
        uint32_t bi = tg_ids[0];
        for (uint32_t s = 1u; s < 4u; ++s) {
            float cv = tg_vals[s];
            uint32_t ci = tg_ids[s];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bi = ci;
            }
        }
        size_t out_idx = (size_t)m * n_chunks + tg_x;
        chunk_vals[out_idx] = bv;
        chunk_ids[out_idx] = bi;
    }
"""

_METAL_Q1_COND_FULL_FLOAT_CHUNK_MAX_SOURCE = r"""
    uint32_t m = threadgroup_position_in_grid.y;
    if (fb_flag[m] == 0u) return;

    uint32_t tg_x = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t V = params[1];
    uint32_t H = params[2];
    uint32_t n_chunks = params[3];
    uint32_t h4 = H >> 2u;
    const device T* x_row = x + (size_t)m * H;

    float sg_best_val = -INFINITY;
    uint32_t sg_best_id = V;

    for (uint32_t it = 0u; it < 8u; ++it) {
        uint32_t v = tg_x * 32u + simd_id * 8u + it;
        if (v < V) {
            const device W* w_row = wt_nk + (size_t)v * H;
            float acc = 0.0f;
            for (uint32_t i = lane; i < h4; i += 32u) {
                uint32_t k0 = i << 2u;
                vec<T, 4> xv = *(const device vec<T, 4>*)(x_row + k0);
                vec<W, 4> wv = *(const device vec<W, 4>*)(w_row + k0);
                acc = fma((float)xv.x, (float)wv.x,
                      fma((float)xv.y, (float)wv.y,
                      fma((float)xv.z, (float)wv.z,
                      fma((float)xv.w, (float)wv.w, acc))));
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                if (acc > sg_best_val || (acc == sg_best_val && v < sg_best_id)) {
                    sg_best_val = acc;
                    sg_best_id = v;
                }
            }
        }
    }

    threadgroup float tg_vals[4];
    threadgroup uint32_t tg_ids[4];
    if (lane == 0u) {
        tg_vals[simd_id] = sg_best_val;
        tg_ids[simd_id] = sg_best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && lane == 0u) {
        float bv = tg_vals[0];
        uint32_t bi = tg_ids[0];
        for (uint32_t s = 1u; s < 4u; ++s) {
            float cv = tg_vals[s];
            uint32_t ci = tg_ids[s];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bi = ci;
            }
        }
        size_t out_idx = (size_t)m * n_chunks + tg_x;
        chunk_vals[out_idx] = bv;
        chunk_ids[out_idx] = bi;
    }
"""

_METAL_Q1_COND_REDUCE_ARGMAX_SOURCE = r"""
    uint32_t m = threadgroup_position_in_grid.y;
    uint32_t tid = thread_index_in_threadgroup;
    if (fb_flag[m] == 0u) {
        if (tid == 0u) {
            out_ids[m] = stage2_ids[m];
        }
        return;
    }

    uint32_t V = params[1];
    uint32_t n_chunks = params[3];
    const device float* vals_row = chunk_vals + (size_t)m * n_chunks;
    const device uint32_t* ids_row = chunk_ids + (size_t)m * n_chunks;

    float best_v = -INFINITY;
    uint32_t best_i = V;
    for (uint32_t c = tid; c < n_chunks; c += 128u) {
        float cv = vals_row[c];
        uint32_t ci = ids_row[c];
        if (cv > best_v || (cv == best_v && ci < best_i)) {
            best_v = cv;
            best_i = ci;
        }
    }

    threadgroup float tg_v[128];
    threadgroup uint32_t tg_i[128];
    tg_v[tid] = best_v;
    tg_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ov = tg_v[tid + stride];
            uint32_t oi = tg_i[tid + stride];
            if (ov > tg_v[tid] || (ov == tg_v[tid] && oi < tg_i[tid])) {
                tg_v[tid] = ov;
                tg_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_ids[m] = tg_i[0];
    }
"""


def _get_mlx_q1_kernel(key: str) -> Any:
    k = _MLX_KERNEL_CACHE.get(key)
    if k is not None:
        return k
    if key == "stage1_ub":
        k = mx.fast.metal_kernel(
            name="zmoe_q1_g128_ub_f32",
            input_names=[
                "x",
                "x_norm",
                "sign_u32",
                "means_f16",
                "scales_f16",
                "row_res_l2_f16",
                "params",
            ],
            output_names=["approx_out", "ub_out"],
            source=_METAL_Q1_STAGE1_UB_SOURCE,
        )
    elif key == "stage2_int4":
        k = mx.fast.metal_kernel(
            name="zmoe_q1_stage2_int4_cand",
            input_names=["x", "cand_ids", "qw", "scales", "biases", "params"],
            output_names=["cand_logits"],
            source=_METAL_Q1_STAGE2_INT4_CAND_SOURCE,
        )
    elif key == "stage2_float":
        k = mx.fast.metal_kernel(
            name="zmoe_q1_stage2_float_cand",
            input_names=["x", "cand_ids", "wt_nk", "params"],
            output_names=["cand_logits"],
            source=_METAL_Q1_STAGE2_FLOAT_CAND_SOURCE,
        )
    elif key == "cond_full_int4":
        k = mx.fast.metal_kernel(
            name="zmoe_q1_cond_full_int4_chunk_max",
            input_names=["x", "fb_flag", "qw", "scales", "biases", "params"],
            output_names=["chunk_vals", "chunk_ids"],
            source=_METAL_Q1_COND_FULL_INT4_CHUNK_MAX_SOURCE,
        )
    elif key == "cond_full_float":
        k = mx.fast.metal_kernel(
            name="zmoe_q1_cond_full_float_chunk_max",
            input_names=["x", "fb_flag", "wt_nk", "params"],
            output_names=["chunk_vals", "chunk_ids"],
            source=_METAL_Q1_COND_FULL_FLOAT_CHUNK_MAX_SOURCE,
        )
    elif key == "cond_reduce":
        k = mx.fast.metal_kernel(
            name="zmoe_q1_cond_reduce_argmax",
            input_names=["fb_flag", "stage2_ids", "chunk_vals", "chunk_ids", "params"],
            output_names=["out_ids"],
            source=_METAL_Q1_COND_REDUCE_ARGMAX_SOURCE,
        )
    else:
        raise ValueError(f"Unknown MLX Q1 kernel key: {key}")
    _MLX_KERNEL_CACHE[key] = k
    return k


# ---------------------------------------------------------------------------
# CUDA Triton Kernels (CUDAGraph-safe static sequence, 0 CPU syncs)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _q1_g128_ub_kernel(
        x_ptr,
        xnorm_ptr,
        sign_ptr,
        mean_ptr,
        scale_ptr,
        rl2_ptr,
        ub_ptr,
        approx_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        M_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        WRITE_APPROX: tl.constexpr,
    ) -> None:
        """Read `Q1_0` (`G=128`) shadow once across `1 <= M <= 12` rows and emit Cauchy-Schwarz upper bounds."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_m = tl.arange(0, M_PAD)
        mask_m = offs_m < M_actual

        n_groups: tl.constexpr = K // 128
        k_words: tl.constexpr = K // 32
        words_step: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 128)
        shifts32 = tl.arange(0, 32)[None, None, :]

        acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            packed = tl.load(
                sign_ptr + offs_n[:, None] * k_words + (g0 * 4 + offs_w)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            bits_f = tl.reshape(
                ((packed[:, :, None] >> shifts32) & 1).to(tl.float32),
                (BLOCK_N, GSTEP, 128),
            )
            col_g = (g0 + offs_gs)[None, :]
            mu = tl.load(mean_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            alpha = tl.load(scale_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            c_base = mu - alpha
            c_step = 2.0 * alpha

            for m in range(0, M_actual):
                x_vec = tl.load(x_ptr + m * K + g0 * 128 + offs_x).to(tl.float32)
                x_grp = tl.reshape(x_vec, (GSTEP, 128))
                x_sum = tl.sum(x_grp, axis=1)
                dot_bit = tl.sum(bits_f * x_grp[None, :, :], axis=2)
                v = tl.sum(c_base * x_sum[None, :] + c_step * dot_bit, axis=1)
                acc = tl.where((offs_m == m)[:, None], acc + v[None, :], acc)

        r_l2 = tl.load(rl2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        xn = tl.load(xnorm_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        cs_term = tl.where(xn[:, None] > 0.0, xn[:, None] * r_l2[None, :], 0.0)
        ub = acc + cs_term + 1e-5 * tl.abs(acc) + 1e-6 * xn[:, None] + 1e-6
        tl.store(ub_ptr + offs_m[:, None] * N + offs_n[None, :], ub, mask=mask_m[:, None] & mask_n[None, :])
        if WRITE_APPROX:
            tl.store(
                approx_ptr + offs_m[:, None] * N + offs_n[None, :],
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _q1_stage2_exact_int4_kernel(
        x_ptr,
        cand_ids_ptr,
        qw_ptr,
        sc_ptr,
        zr_ptr,
        cand_logits_ptr,
        SHORTLIST_K: tl.constexpr,
        K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        GSTEP: tl.constexpr,
    ) -> None:
        """Exact FP32 INT4 Group-64 evaluation strictly on the `K` shortlist candidates per row."""
        pid_c = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < SHORTLIST_K
        v_ids = tl.load(cand_ids_ptr + pid_m * SHORTLIST_K + offs_c, mask=mask_c, other=0).to(tl.int64)

        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = n_groups // GSTEP

        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for st in range(0, n_steps):
            g0 = st * GSTEP
            x_vec = tl.load(x_ptr + pid_m * K + g0 * 64 + offs_x).to(tl.float32)
            x_w = tl.reshape(x_vec, (words_step, 8))
            x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)

            packed = tl.load(
                qw_ptr + v_ids[:, None] * k_words + (g0 * 8 + offs_w)[None, :],
                mask=mask_c[:, None],
                other=0,
            )
            dot_w = tl.zeros((BLOCK_C, words_step), dtype=tl.float32)
            for j in tl.static_range(8):
                x_j = tl.sum(x_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                dot_w += ((packed >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
            dot_g = tl.sum(tl.reshape(dot_w, (BLOCK_C, GSTEP, 8)), axis=2)

            col_g = (g0 + offs_gs)[None, :]
            sc = tl.load(sc_ptr + v_ids[:, None] * n_groups + col_g, mask=mask_c[:, None], other=0.0).to(
                tl.float32
            )
            zp = tl.load(zr_ptr + v_ids[:, None] * n_groups + col_g, mask=mask_c[:, None], other=0.0).to(
                tl.float32
            )
            acc += tl.sum(dot_g * sc + zp * x_sum[None, :], axis=1)

        tl.store(cand_logits_ptr + pid_m * SHORTLIST_K + offs_c, acc, mask=mask_c)

    @triton.jit
    def _q1_cond_full_int4_chunk_max_kernel(
        x_ptr,
        fb_flag_ptr,
        qw_ptr,
        sc_ptr,
        zr_ptr,
        chunk_vals_ptr,
        chunk_ids_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
    ) -> None:
        """Conditional full-vocab exact INT4 chunk argmax: returns with 0 weight reads when `fb_flag[m] == 0`."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        if tl.load(fb_flag_ptr + pid_m) != 0:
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
                x_vec = tl.load(x_ptr + pid_m * K + g0 * 64 + offs_x).to(tl.float32)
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
                sc = tl.load(sc_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                    tl.float32
                )
                zp = tl.load(zr_ptr + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                    tl.float32
                )
                acc += tl.sum(dot_g * sc + zp * x_sum[None, :], axis=1)

            acc = tl.where(mask_n, acc, -float("inf"))
            c_max = tl.max(acc, axis=0)
            c_id = tl.min(tl.where(acc == c_max, offs_n, N), axis=0)
            tl.store(chunk_vals_ptr + pid_m * N_CHUNKS + pid_n, c_max)
            tl.store(chunk_ids_ptr + pid_m * N_CHUNKS + pid_n, c_id.to(tl.int64))

    @triton.jit
    def _q1_cond_reduce_argmax_kernel(
        fb_flag_ptr,
        stage2_ids_ptr,
        chunk_vals_ptr,
        chunk_ids_ptr,
        out_ids_ptr,
        N: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ) -> None:
        """Conditional chunk reduction: keeps `stage2_ids[m]` when `fb_flag[m] == 0`, else reduces full vocab."""
        pid_m = tl.program_id(0)
        if tl.load(fb_flag_ptr + pid_m) == 0:
            tl.store(out_ids_ptr + pid_m, tl.load(stage2_ids_ptr + pid_m))
        else:
            best_v = tl.full((), -float("inf"), dtype=tl.float32)
            best_id = tl.full((), N, dtype=tl.int64)
            n_steps: tl.constexpr = (N_CHUNKS + BLOCK_R - 1) // BLOCK_R
            for st in range(0, n_steps):
                offs = st * BLOCK_R + tl.arange(0, BLOCK_R)
                mask = offs < N_CHUNKS
                vals = tl.load(chunk_vals_ptr + pid_m * N_CHUNKS + offs, mask=mask, other=-float("inf"))
                ids = tl.load(chunk_ids_ptr + pid_m * N_CHUNKS + offs, mask=mask, other=N).to(tl.int64)
                b_max = tl.max(vals, axis=0)
                b_id = tl.min(tl.where(vals == b_max, ids, N), axis=0)
                take = (b_max > best_v) | ((b_max == best_v) & (b_id < best_id))
                best_v = tl.where(take, b_max, best_v)
                best_id = tl.where(take, b_id, best_id)
            tl.store(out_ids_ptr + pid_m, best_id)


def triton_q1_shortlist_and_exact_int4_lm_head(
    x: Any,
    sign_u32: Any,
    means_f16: Any,
    scales_f16: Any,
    row_res_l2_f16: Any,
    qw: Any,
    q4_scales: Any,
    q4_biases: Any,
    *,
    shortlist_k: int = 1024,
) -> tuple[Any, Any]:
    """2-stage `CUDAGraph`-safe Triton `Q1_0` certified lossless shortlist + conditional INT4 argmax."""
    x_2d = x.reshape(-1, int(x.shape[-1])).contiguous()
    m_tok, hidden_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    vocab_size = int(sign_u32.shape[0])
    k_eff = min(max(1, int(shortlist_k)), vocab_size)

    ub = torch.empty((m_tok, vocab_size), device=x_2d.device, dtype=torch.float32)
    x_norm = torch.linalg.vector_norm(x_2d.to(torch.float32), dim=-1).contiguous()
    block_n = 16 if vocab_size >= 4096 else 8
    gstep_q1 = 2 if (hidden_dim // 128) % 2 == 0 else 1
    _q1_g128_ub_kernel[(triton.cdiv(vocab_size, block_n),)](
        x_2d,
        x_norm,
        sign_u32,
        means_f16,
        scales_f16,
        row_res_l2_f16,
        ub,
        ub,
        m_tok,
        N=vocab_size,
        K=hidden_dim,
        M_PAD=16,
        BLOCK_N=block_n,
        GSTEP=gstep_q1,
        WRITE_APPROX=False,
        num_warps=4,
    )

    topk_ub, topk_ids = torch.topk(ub, k=k_eff, dim=-1, largest=True, sorted=True)
    cand_ids_sorted, _ = torch.sort(topk_ids, dim=-1)
    cand_logits = torch.empty((m_tok, k_eff), device=x_2d.device, dtype=torch.float32)

    n_g64 = hidden_dim // 64
    gstep_q4 = 4 if n_g64 % 4 == 0 else (2 if n_g64 % 2 == 0 else 1)
    block_c = 16
    _q1_stage2_exact_int4_kernel[(triton.cdiv(k_eff, block_c), m_tok)](
        x_2d,
        cand_ids_sorted,
        qw,
        q4_scales,
        q4_biases,
        cand_logits,
        SHORTLIST_K=k_eff,
        K=hidden_dim,
        BLOCK_C=block_c,
        GSTEP=gstep_q4,
        num_warps=2,
    )

    best_val, best_pos = torch.max(cand_logits, dim=-1)
    stage2_ids = torch.gather(cand_ids_sorted, 1, best_pos.unsqueeze(-1)).squeeze(-1).to(torch.int64)

    if k_eff < vocab_size:
        tau = topk_ub[:, -1]
        fb_flag = (best_val <= tau).to(torch.int32)
    else:
        fb_flag = torch.zeros((m_tok,), device=x_2d.device, dtype=torch.int32)

    chunk_n = 64
    n_chunks = triton.cdiv(vocab_size, chunk_n)
    chunk_vals = torch.empty((m_tok, n_chunks), device=x_2d.device, dtype=torch.float32)
    chunk_ids = torch.empty((m_tok, n_chunks), device=x_2d.device, dtype=torch.int64)
    _q1_cond_full_int4_chunk_max_kernel[(n_chunks, m_tok)](
        x_2d,
        fb_flag,
        qw,
        q4_scales,
        q4_biases,
        chunk_vals,
        chunk_ids,
        N=vocab_size,
        K=hidden_dim,
        N_CHUNKS=n_chunks,
        BLOCK_N=chunk_n,
        GSTEP=gstep_q4,
        num_warps=4,
    )

    out_ids = torch.empty((m_tok,), device=x_2d.device, dtype=torch.int64)
    _q1_cond_reduce_argmax_kernel[(m_tok,)](
        fb_flag,
        stage2_ids,
        chunk_vals,
        chunk_ids,
        out_ids,
        N=vocab_size,
        N_CHUNKS=n_chunks,
        BLOCK_R=1024,
        num_warps=4,
    )
    return out_ids, fb_flag


# ---------------------------------------------------------------------------
# Unified `Q1ShadowLmHead` Class
# ---------------------------------------------------------------------------


class Q1ShadowLmHead:
    """2-stage `Q1_0` (`G=128`) certified lossless shadow `lm_head` across NumPy, CUDA Triton, and Apple Metal."""

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_dim: int,
        sign_u32_np: np.ndarray,
        means_f16_np: np.ndarray,
        scales_f16_np: np.ndarray,
        row_res_l2_f16_np: np.ndarray,
        backend: str = "numpy",
        device: Any = None,
        default_shortlist_k: int = 1024,
        source_q4: PrepackedInt4Weight | None = None,
        default_exact_head: Any = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.backend = str(backend)
        self.device = device
        self.default_shortlist_k = int(default_shortlist_k)
        self._source_q4 = source_q4
        self._default_exact_head = default_exact_head
        self.calls: int = 0

        if self.backend == "numpy":
            self.sign_u32 = np.ascontiguousarray(sign_u32_np, dtype=np.uint32)
            self.sign_u8 = self.sign_u32.view(np.uint8)
            self.means_f16 = np.ascontiguousarray(means_f16_np, dtype=np.float16)
            self.scales_f16 = np.ascontiguousarray(scales_f16_np, dtype=np.float16)
            self.row_res_l2_f16 = np.ascontiguousarray(row_res_l2_f16_np, dtype=np.float16)
            self.means_f32 = self.means_f16.astype(np.float32)
            self.scales_f32 = self.scales_f16.astype(np.float32)
            self.row_res_l2_f32 = self.row_res_l2_f16.astype(np.float32)
            if self._default_exact_head is None and source_q4 is not None:
                self._default_exact_head = source_q4
        elif self.backend == "mlx":
            assert HAS_MLX, "MLX backend requested but mlx is unavailable"
            self.sign_u32 = mx.array(np.ascontiguousarray(sign_u32_np, dtype=np.uint32))
            self.means_f16 = mx.array(np.ascontiguousarray(means_f16_np, dtype=np.float16))
            self.scales_f16 = mx.array(np.ascontiguousarray(scales_f16_np, dtype=np.float16))
            self.row_res_l2_f16 = mx.array(np.ascontiguousarray(row_res_l2_f16_np, dtype=np.float16))
            mx.eval(self.sign_u32, self.means_f16, self.scales_f16, self.row_res_l2_f16)
            if self._default_exact_head is None and source_q4 is not None:
                eq = mx.array(np.ascontiguousarray(source_q4.qweight, dtype=np.uint32))
                es = mx.array(np.ascontiguousarray(source_q4.scales, dtype=np.float16))
                eb = mx.array(np.ascontiguousarray(source_q4.biases, dtype=np.float16))
                mx.eval(eq, es, eb)
                self._default_exact_head = (eq, es, eb)
        elif self.backend == "torch":
            assert HAS_TORCH, "PyTorch backend requested but torch is unavailable"
            self.sign_u32 = torch.as_tensor(
                np.ascontiguousarray(sign_u32_np, dtype=np.uint32).view(np.int32),
                device=device,
                dtype=torch.int32,
            ).contiguous()
            self.means_f16 = torch.as_tensor(
                np.ascontiguousarray(means_f16_np, dtype=np.float16),
                device=device,
                dtype=torch.float16,
            ).contiguous()
            self.scales_f16 = torch.as_tensor(
                np.ascontiguousarray(scales_f16_np, dtype=np.float16),
                device=device,
                dtype=torch.float16,
            ).contiguous()
            self.row_res_l2_f16 = torch.as_tensor(
                np.ascontiguousarray(row_res_l2_f16_np, dtype=np.float16),
                device=device,
                dtype=torch.float16,
            ).contiguous()
            if not (device is not None and str(device).startswith("cuda")):
                self.sign_u8 = torch.as_tensor(
                    np.ascontiguousarray(sign_u32_np, dtype=np.uint32).view(np.uint8),
                    device=device,
                    dtype=torch.uint8,
                ).contiguous()
                self.means_f32 = self.means_f16.to(torch.float32)
                self.scales_f32 = self.scales_f16.to(torch.float32)
                self.row_res_l2_f32 = self.row_res_l2_f16.to(torch.float32)
            else:
                self.sign_u8 = None
                self.means_f32 = None
                self.scales_f32 = None
                self.row_res_l2_f32 = None
            if self._default_exact_head is None and source_q4 is not None:
                eq = torch.as_tensor(
                    np.ascontiguousarray(source_q4.qweight, dtype=np.uint32).view(np.int32),
                    device=device,
                    dtype=torch.int32,
                ).contiguous()
                es = torch.as_tensor(
                    np.ascontiguousarray(source_q4.scales, dtype=np.float16),
                    device=device,
                    dtype=torch.float16,
                ).contiguous()
                eb = torch.as_tensor(
                    np.ascontiguousarray(source_q4.biases, dtype=np.float16),
                    device=device,
                    dtype=torch.float16,
                ).contiguous()
                self._default_exact_head = (eq, es, eb)
        else:
            raise ValueError(f"Unsupported Q1ShadowLmHead backend: {backend!r}")

    @classmethod
    def from_prepacked_int4(
        cls,
        q4: PrepackedInt4Weight,
        *,
        backend: str = "numpy",
        device: Any = None,
        default_shortlist_k: int = 1024,
        default_exact_head: Any = None,
    ) -> Q1ShadowLmHead:
        vocab_size, hidden_dim = q4.shape
        s_b, m_b, a_b, r_b = py_pack_q1_g128_from_int4_g64(
            np.ascontiguousarray(q4.qweight, dtype=np.uint32).tobytes(),
            np.ascontiguousarray(q4.scales, dtype=np.float16).tobytes(),
            np.ascontiguousarray(q4.biases, dtype=np.float16).tobytes(),
            vocab_size,
            hidden_dim,
        )
        return cls(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            sign_u32_np=np.frombuffer(s_b, dtype=np.uint32).reshape(vocab_size, hidden_dim // 32).copy(),
            means_f16_np=np.frombuffer(m_b, dtype=np.float16).reshape(vocab_size, hidden_dim // 128).copy(),
            scales_f16_np=np.frombuffer(a_b, dtype=np.float16).reshape(vocab_size, hidden_dim // 128).copy(),
            row_res_l2_f16_np=np.frombuffer(r_b, dtype=np.float16).reshape(vocab_size).copy(),
            backend=backend,
            device=device,
            default_shortlist_k=default_shortlist_k,
            source_q4=q4,
            default_exact_head=default_exact_head,
        )

    @classmethod
    def from_float_weights(
        cls,
        weights: np.ndarray,
        *,
        backend: str = "numpy",
        device: Any = None,
        default_shortlist_k: int = 1024,
        default_exact_head: Any = None,
    ) -> Q1ShadowLmHead:
        w_f32 = np.ascontiguousarray(weights, dtype=np.float32)
        vocab_size, hidden_dim = int(w_f32.shape[0]), int(w_f32.shape[1])
        s_b, m_b, a_b, r_b = py_pack_q1_g128(w_f32.tobytes(), vocab_size, hidden_dim)
        return cls(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            sign_u32_np=np.frombuffer(s_b, dtype=np.uint32).reshape(vocab_size, hidden_dim // 32).copy(),
            means_f16_np=np.frombuffer(m_b, dtype=np.float16).reshape(vocab_size, hidden_dim // 128).copy(),
            scales_f16_np=np.frombuffer(a_b, dtype=np.float16).reshape(vocab_size, hidden_dim // 128).copy(),
            row_res_l2_f16_np=np.frombuffer(r_b, dtype=np.float16).reshape(vocab_size).copy(),
            backend=backend,
            device=device,
            default_shortlist_k=default_shortlist_k,
            default_exact_head=default_exact_head,
        )

    @classmethod
    def from_dense_linear(
        cls,
        dense_linear: Any,
        *,
        backend: str,
        device: Any = None,
        default_shortlist_k: int = 1024,
        bound_sigma: float | None = None,
    ) -> Q1ShadowLmHead:
        """Lazily build `Q1ShadowLmHead` from `MLXDenseLinear` or `TorchDenseLinear` without duplicating INT4."""
        if getattr(dense_linear, "is_quant", False):
            if backend == "mlx":
                qw_np = np.asarray(dense_linear.qw, dtype=np.uint32)
                sc_np = np.asarray(dense_linear.scales, dtype=np.float16)
                bi_np = np.asarray(dense_linear.biases, dtype=np.float16)
                exact_ref: Any = (dense_linear.qw, dense_linear.scales, dense_linear.biases)
            else:
                qw_np = np.ascontiguousarray(dense_linear.qw.detach().cpu().numpy()).view(np.uint32)
                sc_np = np.ascontiguousarray(dense_linear.scales.detach().cpu().numpy(), dtype=np.float16)
                bi_np = np.ascontiguousarray(dense_linear.biases.detach().cpu().numpy(), dtype=np.float16)
                exact_ref = (dense_linear.qw, dense_linear.scales, dense_linear.biases)
            vocab_size, hidden_dim = int(qw_np.shape[0]), int(qw_np.shape[1]) * 8
            s_b, m_b, a_b, r_b = py_pack_q1_g128_from_int4_g64(
                qw_np.tobytes(),
                sc_np.tobytes(),
                bi_np.tobytes(),
                vocab_size,
                hidden_dim,
            )
            res_np = np.frombuffer(r_b, dtype=np.float16).reshape(vocab_size).copy()
            if bound_sigma is not None and bound_sigma > 0.0:
                scale_sig = min(1.0, float(bound_sigma) / float(np.sqrt(max(1, hidden_dim))))
                res_np = (res_np.astype(np.float32) * scale_sig).astype(np.float16)
            return cls(
                vocab_size=vocab_size,
                hidden_dim=hidden_dim,
                sign_u32_np=np.frombuffer(s_b, dtype=np.uint32).reshape(vocab_size, hidden_dim // 32).copy(),
                means_f16_np=np.frombuffer(m_b, dtype=np.float16).reshape(vocab_size, hidden_dim // 128).copy(),
                scales_f16_np=np.frombuffer(a_b, dtype=np.float16).reshape(vocab_size, hidden_dim // 128).copy(),
                row_res_l2_f16_np=res_np,
                backend=backend,
                device=device,
                default_shortlist_k=default_shortlist_k,
                default_exact_head=exact_ref,
            )

        if backend == "mlx":
            w_np = np.asarray(dense_linear.wt.T, dtype=np.float32)
            sh = cls.from_float_weights(
                w_np,
                backend=backend,
                device=device,
                default_shortlist_k=default_shortlist_k,
                default_exact_head=dense_linear,
            )
        else:
            w_np = dense_linear.wt.detach().cpu().float().t().contiguous().numpy()
            sh = cls.from_float_weights(
                w_np,
                backend=backend,
                device=device,
                default_shortlist_k=default_shortlist_k,
                default_exact_head=dense_linear,
            )
        if bound_sigma is not None and bound_sigma > 0.0:
            scale_sig = min(1.0, float(bound_sigma) / float(np.sqrt(max(1, sh.hidden_dim))))
            if sh.backend == "mlx":
                sh.row_res_l2_f16 = (sh.row_res_l2_f16.astype(mx.float32) * scale_sig).astype(mx.float16)
                mx.eval(sh.row_res_l2_f16)
            elif sh.backend == "torch":
                sh.row_res_l2_f16 = (sh.row_res_l2_f16.to(torch.float32) * scale_sig).to(torch.float16)
                if sh.row_res_l2_f32 is not None:
                    sh.row_res_l2_f32 = sh.row_res_l2_f16.to(torch.float32)
        return sh

    @property
    def shadow_nbytes(self) -> int:
        if self.backend == "numpy":
            return int(
                self.sign_u32.nbytes + self.means_f16.nbytes + self.scales_f16.nbytes + self.row_res_l2_f16.nbytes
            )
        n_groups = self.hidden_dim // _Q1_GROUP_SIZE
        return self.vocab_size * ((self.hidden_dim // 32) * 4 + n_groups * 4 + 2)

    def _approx_and_ub_numpy(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)
        if x_f32.ndim == 1:
            x_f32 = x_f32[None, :]
        m_tok, hidden_dim = int(x_f32.shape[0]), int(x_f32.shape[1])
        n_groups = hidden_dim // _Q1_GROUP_SIZE
        x_gsum = x_f32.reshape(m_tok, n_groups, _Q1_GROUP_SIZE).sum(axis=-1)
        x_norm = np.linalg.norm(x_f32, axis=-1, keepdims=True)

        approx = np.empty((m_tok, self.vocab_size), dtype=np.float32)
        chunk_v = 4096
        for v0 in range(0, self.vocab_size, chunk_v):
            v1 = min(self.vocab_size, v0 + chunk_v)
            n_c = v1 - v0
            mu_term = x_gsum @ self.means_f32[v0:v1].T
            signs = _LUT_U8_TO_PM1_F32[self.sign_u8[v0:v1]].reshape(n_c, n_groups, _Q1_GROUP_SIZE)
            scaled_signs = (signs * self.scales_f32[v0:v1, :, None]).reshape(n_c, hidden_dim)
            approx[:, v0:v1] = mu_term + (x_f32 @ scaled_signs.T)

        cs_term = np.where(x_norm > 0.0, x_norm * self.row_res_l2_f32[None, :], 0.0)
        ub = approx + cs_term + 1e-5 * np.abs(approx) + 1e-6 * x_norm + 1e-6
        return approx, ub

    def _approx_and_ub_mlx(self, x: Any) -> tuple[Any, Any]:
        x_2d = x if x.ndim == 2 else x.reshape(-1, self.hidden_dim)
        m_tok = int(x_2d.shape[0])
        if m_tok == 0:
            return mx.zeros((0, self.vocab_size), dtype=mx.float32), mx.zeros((0, self.vocab_size), dtype=mx.float32)
        if m_tok > 16:
            approx_parts = []
            ub_parts = []
            for m0 in range(0, m_tok, 16):
                a_p, u_p = self._approx_and_ub_mlx(x_2d[m0 : min(m_tok, m0 + 16)])
                approx_parts.append(a_p)
                ub_parts.append(u_p)
            return mx.concatenate(approx_parts, axis=0), mx.concatenate(ub_parts, axis=0)

        x_f32 = x_2d.astype(mx.float32)
        x_norm = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1))
        params = mx.array([m_tok, self.vocab_size, self.hidden_dim], dtype=mx.uint32)
        n_tg = (self.vocab_size + 3) // 4
        approx_out, ub_out = _get_mlx_q1_kernel("stage1_ub")(
            inputs=[
                x_2d,
                x_norm,
                self.sign_u32,
                self.means_f16,
                self.scales_f16,
                self.row_res_l2_f16,
                params,
            ],
            template=[("T", x_2d.dtype)],
            grid=(n_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tok, self.vocab_size), (m_tok, self.vocab_size)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return approx_out, ub_out

    def _approx_and_ub_torch(self, x: Any) -> tuple[Any, Any]:
        x_2d = x if x.ndim == 2 else x.reshape(-1, self.hidden_dim)
        m_tok, hidden_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        if x_2d.is_cuda and HAS_TRITON and 1 <= m_tok <= 16:
            x_c = x_2d.contiguous()
            x_norm = torch.linalg.vector_norm(x_c.to(torch.float32), dim=-1).contiguous()
            ub = torch.empty((m_tok, self.vocab_size), device=x_c.device, dtype=torch.float32)
            approx = torch.empty((m_tok, self.vocab_size), device=x_c.device, dtype=torch.float32)
            block_n = 16 if self.vocab_size >= 4096 else 8
            gstep = 2 if (hidden_dim // 128) % 2 == 0 else 1
            _q1_g128_ub_kernel[(triton.cdiv(self.vocab_size, block_n),)](
                x_c,
                x_norm,
                self.sign_u32,
                self.means_f16,
                self.scales_f16,
                self.row_res_l2_f16,
                ub,
                approx,
                m_tok,
                N=self.vocab_size,
                K=hidden_dim,
                M_PAD=16,
                BLOCK_N=block_n,
                GSTEP=gstep,
                WRITE_APPROX=True,
                num_warps=4,
            )
            return approx, ub

        x_f32 = x_2d.to(torch.float32)
        n_groups = hidden_dim // _Q1_GROUP_SIZE
        x_gsum = x_f32.reshape(m_tok, n_groups, _Q1_GROUP_SIZE).sum(dim=-1)
        x_norm = torch.linalg.vector_norm(x_f32, dim=-1, keepdim=True)
        lut = _get_torch_sign_lut(x_f32.device)
        sign_u8 = (
            self.sign_u8
            if self.sign_u8 is not None
            else self.sign_u32.detach().cpu().numpy().view(np.uint8)
        )
        means_f32 = self.means_f32 if self.means_f32 is not None else self.means_f16.to(torch.float32)
        scales_f32 = self.scales_f32 if self.scales_f32 is not None else self.scales_f16.to(torch.float32)
        rl2_f32 = self.row_res_l2_f32 if self.row_res_l2_f32 is not None else self.row_res_l2_f16.to(torch.float32)

        approx = torch.empty((m_tok, self.vocab_size), device=x_f32.device, dtype=torch.float32)
        chunk_v = 4096
        for v0 in range(0, self.vocab_size, chunk_v):
            v1 = min(self.vocab_size, v0 + chunk_v)
            n_c = v1 - v0
            mu_term = x_gsum @ means_f32[v0:v1].t()
            su8 = sign_u8[v0:v1]
            if isinstance(su8, np.ndarray):
                su8_t = torch.as_tensor(su8, device=x_f32.device, dtype=torch.long)
            else:
                su8_t = su8.to(torch.long)
            signs = lut[su8_t].reshape(n_c, n_groups, _Q1_GROUP_SIZE)
            scaled_signs = (signs * scales_f32[v0:v1].unsqueeze(-1)).reshape(n_c, hidden_dim)
            approx[:, v0:v1] = mu_term + (x_f32 @ scaled_signs.t())

        cs_term = torch.where(x_norm > 0.0, x_norm * rl2_f32.unsqueeze(0), 0.0)
        ub = approx + cs_term + 1e-5 * approx.abs() + 1e-6 * x_norm + 1e-6
        return approx, ub

    def approx_logits_and_upper_bound(self, x: Any) -> tuple[Any, Any]:
        """Compute Stage-1 `Q1_0` approximate logits and certified Cauchy-Schwarz upper bounds."""
        if self.backend == "numpy":
            return self._approx_and_ub_numpy(np.asarray(x))
        if self.backend == "mlx":
            return self._approx_and_ub_mlx(x)
        return self._approx_and_ub_torch(x)

    def _resolve_exact_head(self, exact_int4_head: Any) -> Any:
        if exact_int4_head is None:
            return self._default_exact_head
        if self._source_q4 is not None and exact_int4_head is self._source_q4 and self._default_exact_head is not None:
            return self._default_exact_head
        return exact_int4_head

    def _argmax_numpy(self, x: np.ndarray, exact_head: Any, shortlist_k: int) -> tuple[np.ndarray, np.ndarray]:
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)
        if x_f32.ndim == 1:
            x_f32 = x_f32[None, :]
        m_tok = int(x_f32.shape[0])
        k_eff = min(max(1, int(shortlist_k)), self.vocab_size)
        _, ub = self._approx_and_ub_numpy(x_f32)

        out_ids = np.empty((m_tok,), dtype=np.int64)
        fb_mask = np.zeros((m_tok,), dtype=np.int32)
        fb_rows: list[int] = []

        for m in range(m_tok):
            ub_m = ub[m]
            if k_eff < self.vocab_size:
                raw_cand = np.argpartition(ub_m, -k_eff)[-k_eff:]
                cand_ids = np.sort(raw_cand.astype(np.int64))
                tau_m = float(np.min(ub_m[cand_ids]))
            else:
                cand_ids = np.arange(self.vocab_size, dtype=np.int64)
                tau_m = -np.inf

            if isinstance(exact_head, PrepackedInt4Weight):
                w_sub = _dequant_int4_rows_np(exact_head, cand_ids)
                cand_logits = x_f32[m] @ w_sub.T
            elif callable(exact_head):
                full_m = np.asarray(exact_head(x_f32[m : m + 1]), dtype=np.float32)[0]
                cand_logits = full_m[cand_ids]
            else:
                w_arr = np.asarray(exact_head, dtype=np.float32)
                cand_logits = x_f32[m] @ w_arr[cand_ids].T

            best_pos = int(np.argmax(cand_logits))
            best_val = float(cand_logits[best_pos])
            if k_eff < self.vocab_size and best_val <= tau_m:
                fb_mask[m] = 1
                fb_rows.append(m)
            else:
                out_ids[m] = int(cand_ids[best_pos])

        if fb_rows:
            x_fb = x_f32[fb_rows]
            if isinstance(exact_head, PrepackedInt4Weight):
                fb_ids = _full_int4_argmax_np(x_fb, exact_head)
            elif callable(exact_head):
                fb_ids = np.argmax(np.asarray(exact_head(x_fb), dtype=np.float32), axis=-1).astype(np.int64)
            else:
                fb_ids = np.argmax(x_fb @ np.asarray(exact_head, dtype=np.float32).T, axis=-1).astype(np.int64)
            for idx_pos, m in enumerate(fb_rows):
                out_ids[m] = int(fb_ids[idx_pos])

        return out_ids, fb_mask

    def _argmax_mlx(self, x: Any, exact_head: Any, shortlist_k: int) -> tuple[Any, Any]:
        x_2d = x if x.ndim == 2 else x.reshape(-1, self.hidden_dim)
        m_tok = int(x_2d.shape[0])
        if m_tok == 0:
            return mx.zeros((0,), dtype=mx.int64), mx.zeros((0,), dtype=mx.int32)
        if m_tok > 16:
            id_parts = []
            fb_parts = []
            for m0 in range(0, m_tok, 16):
                ids_p, fb_p = self._argmax_mlx(x_2d[m0 : min(m_tok, m0 + 16)], exact_head, shortlist_k)
                id_parts.append(ids_p)
                fb_parts.append(fb_p)
            return mx.concatenate(id_parts, axis=0), mx.concatenate(fb_parts, axis=0)

        k_eff = min(max(1, int(shortlist_k)), self.vocab_size)
        _, ub_out = self._approx_and_ub_mlx(x_2d)

        if k_eff < self.vocab_size:
            raw_cand = mx.argpartition(-ub_out, kth=k_eff - 1, axis=-1)[:, :k_eff]
            cand_ids = mx.sort(raw_cand.astype(mx.uint32), axis=-1)
            cand_ub = mx.take_along_axis(ub_out, cand_ids.astype(mx.int32), axis=-1)
            tau = mx.min(cand_ub, axis=-1)
        else:
            cand_ids = mx.broadcast_to(mx.arange(self.vocab_size, dtype=mx.uint32)[None, :], (m_tok, self.vocab_size))
            tau = mx.full((m_tok,), -float("inf"), dtype=mx.float32)

        if isinstance(exact_head, PrepackedInt4Weight):
            qw = mx.array(np.ascontiguousarray(exact_head.qweight, dtype=np.uint32))
            sc = mx.array(np.ascontiguousarray(exact_head.scales, dtype=np.float16))
            bi = mx.array(np.ascontiguousarray(exact_head.biases, dtype=np.float16))
            is_quant = True
            wt_nk = None
        elif isinstance(exact_head, tuple) and len(exact_head) == 3:
            qw, sc, bi = exact_head
            is_quant = True
            wt_nk = None
        elif hasattr(exact_head, "is_quant"):
            if exact_head.is_quant:
                qw, sc, bi = exact_head.qw, exact_head.scales, exact_head.biases
                is_quant = True
                wt_nk = None
            else:
                is_quant = False
                wt_nk = exact_head.wt.T
                qw = sc = bi = None
        else:
            is_quant = False
            wt_nk = (
                exact_head
                if isinstance(exact_head, mx.array)
                else mx.array(np.asarray(exact_head, dtype=np.float32))
            )
            qw = sc = bi = None

        p_s2 = mx.array([m_tok, k_eff, self.hidden_dim], dtype=mx.uint32)
        grid_s2 = (((k_eff + 3) // 4) * 128, m_tok, 1)
        if is_quant:
            (cand_logits,) = _get_mlx_q1_kernel("stage2_int4")(
                inputs=[x_2d, cand_ids, qw, sc, bi, p_s2],
                template=[("T", x_2d.dtype)],
                grid=grid_s2,
                threadgroup=(128, 1, 1),
                output_shapes=[(m_tok, k_eff)],
                output_dtypes=[mx.float32],
            )
        else:
            (cand_logits,) = _get_mlx_q1_kernel("stage2_float")(
                inputs=[x_2d, cand_ids, wt_nk, p_s2],
                template=[("T", x_2d.dtype), ("W", wt_nk.dtype)],
                grid=grid_s2,
                threadgroup=(128, 1, 1),
                output_shapes=[(m_tok, k_eff)],
                output_dtypes=[mx.float32],
            )

        best_pos = mx.argmax(cand_logits, axis=-1)
        stage2_ids = mx.take_along_axis(cand_ids, best_pos[:, None], axis=-1).squeeze(-1)
        best_val = mx.max(cand_logits, axis=-1)

        if k_eff < self.vocab_size:
            fb_flag = (best_val <= tau).astype(mx.uint32)
        else:
            fb_flag = mx.zeros((m_tok,), dtype=mx.uint32)

        n_chunks = (self.vocab_size + 31) // 32
        p_s3 = mx.array([m_tok, self.vocab_size, self.hidden_dim, n_chunks], dtype=mx.uint32)
        if is_quant:
            chunk_vals, chunk_ids = _get_mlx_q1_kernel("cond_full_int4")(
                inputs=[x_2d, fb_flag, qw, sc, bi, p_s3],
                template=[("T", x_2d.dtype)],
                grid=(n_chunks * 128, m_tok, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(m_tok, n_chunks), (m_tok, n_chunks)],
                output_dtypes=[mx.float32, mx.uint32],
            )
        else:
            chunk_vals, chunk_ids = _get_mlx_q1_kernel("cond_full_float")(
                inputs=[x_2d, fb_flag, wt_nk, p_s3],
                template=[("T", x_2d.dtype), ("W", wt_nk.dtype)],
                grid=(n_chunks * 128, m_tok, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(m_tok, n_chunks), (m_tok, n_chunks)],
                output_dtypes=[mx.float32, mx.uint32],
            )

        (final_ids_u32,) = _get_mlx_q1_kernel("cond_reduce")(
            inputs=[fb_flag, stage2_ids, chunk_vals, chunk_ids, p_s3],
            grid=(128, m_tok, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tok,)],
            output_dtypes=[mx.uint32],
        )
        return final_ids_u32.astype(mx.int64), fb_flag.astype(mx.int32)

    def _argmax_torch(self, x: Any, exact_head: Any, shortlist_k: int) -> tuple[Any, Any]:
        x_2d = x if x.ndim == 2 else x.reshape(-1, self.hidden_dim)
        m_tok = int(x_2d.shape[0])
        if m_tok == 0:
            return (
                torch.empty((0,), device=x_2d.device, dtype=torch.int64),
                torch.empty((0,), device=x_2d.device, dtype=torch.int32),
            )
        k_eff = min(max(1, int(shortlist_k)), self.vocab_size)

        # Fast CUDAGraph-safe Triton path on CUDA for M=1..12 (up to 16)
        if x_2d.is_cuda and HAS_TRITON and 1 <= m_tok <= 16:
            if isinstance(exact_head, tuple) and len(exact_head) == 3:
                qw, sc, bi = exact_head
                return triton_q1_shortlist_and_exact_int4_lm_head(
                    x_2d,
                    self.sign_u32,
                    self.means_f16,
                    self.scales_f16,
                    self.row_res_l2_f16,
                    qw,
                    sc,
                    bi,
                    shortlist_k=k_eff,
                )
            if isinstance(exact_head, PrepackedInt4Weight):
                qw = torch.as_tensor(
                    np.ascontiguousarray(exact_head.qweight, dtype=np.uint32).view(np.int32),
                    device=x_2d.device,
                    dtype=torch.int32,
                ).contiguous()
                sc = torch.as_tensor(
                    np.ascontiguousarray(exact_head.scales, dtype=np.float16),
                    device=x_2d.device,
                    dtype=torch.float16,
                ).contiguous()
                bi = torch.as_tensor(
                    np.ascontiguousarray(exact_head.biases, dtype=np.float16),
                    device=x_2d.device,
                    dtype=torch.float16,
                ).contiguous()
                return triton_q1_shortlist_and_exact_int4_lm_head(
                    x_2d,
                    self.sign_u32,
                    self.means_f16,
                    self.scales_f16,
                    self.row_res_l2_f16,
                    qw,
                    sc,
                    bi,
                    shortlist_k=k_eff,
                )
            if hasattr(exact_head, "is_quant") and exact_head.is_quant:
                return triton_q1_shortlist_and_exact_int4_lm_head(
                    x_2d,
                    self.sign_u32,
                    self.means_f16,
                    self.scales_f16,
                    self.row_res_l2_f16,
                    exact_head.qw,
                    exact_head.scales,
                    exact_head.biases,
                    shortlist_k=k_eff,
                )

        # General PyTorch path (CPU tests or non-quantized float head)
        _, ub = self._approx_and_ub_torch(x_2d)
        topk_ub, topk_ids = torch.topk(ub, k=k_eff, dim=-1, largest=True, sorted=True)
        cand_ids_sorted, _ = torch.sort(topk_ids, dim=-1)

        out_ids = torch.empty((m_tok,), device=x_2d.device, dtype=torch.int64)
        fb_mask = torch.zeros((m_tok,), device=x_2d.device, dtype=torch.int32)
        fb_rows: list[int] = []

        shifts = (torch.arange(8, device=x_2d.device, dtype=torch.int32) * 4).view(1, 1, 8)
        n_g64 = self.hidden_dim // 64
        x_f32 = x_2d.to(torch.float32)

        for m in range(m_tok):
            cand_m = cand_ids_sorted[m]
            if isinstance(exact_head, tuple) and len(exact_head) == 3:
                qw, sc, bi = exact_head
                rq = qw.index_select(0, cand_m)
                rs = sc.index_select(0, cand_m).to(torch.float32)
                rb = bi.index_select(0, cand_m).to(torch.float32)
                qu = ((rq.unsqueeze(-1) >> shifts) & 0xF).reshape(k_eff, n_g64, 64)
                w_cand = (rb.unsqueeze(-1) + rs.unsqueeze(-1) * qu.to(torch.float32)).reshape(k_eff, self.hidden_dim)
                cand_logits = (x_f32[m : m + 1] @ w_cand.t()).squeeze(0)
            elif isinstance(exact_head, PrepackedInt4Weight):
                cand_np = cand_m.detach().cpu().numpy()
                w_cand = torch.as_tensor(
                    _dequant_int4_rows_np(exact_head, cand_np),
                    device=x_2d.device,
                    dtype=torch.float32,
                )
                cand_logits = (x_f32[m : m + 1] @ w_cand.t()).squeeze(0)
            elif hasattr(exact_head, "wt") and not getattr(exact_head, "is_quant", False):
                w_cand = exact_head.wt.index_select(1, cand_m).to(torch.float32)
                cand_logits = (x_f32[m : m + 1] @ w_cand).squeeze(0)
            elif callable(exact_head):
                cand_logits = exact_head(x_2d[m : m + 1]).to(torch.float32).squeeze(0).index_select(0, cand_m)
            else:
                w_cand = torch.as_tensor(exact_head, device=x_2d.device, dtype=torch.float32).index_select(0, cand_m)
                cand_logits = (x_f32[m : m + 1] @ w_cand.t()).squeeze(0)

            best_pos = int(torch.argmax(cand_logits).item())
            best_val = float(cand_logits[best_pos].item())
            tau_m = float(topk_ub[m, -1].item()) if k_eff < self.vocab_size else -float("inf")
            if k_eff < self.vocab_size and best_val <= tau_m:
                fb_mask[m] = 1
                fb_rows.append(m)
            else:
                out_ids[m] = cand_m[best_pos]

        if fb_rows:
            x_fb = x_2d[fb_rows]
            if isinstance(exact_head, tuple) and len(exact_head) == 3:
                qw, sc, bi = exact_head
                x_fb_f32 = x_fb.to(torch.float32)
                best_v = torch.full((len(fb_rows),), -float("inf"), device=x_2d.device, dtype=torch.float32)
                best_i = torch.zeros((len(fb_rows),), device=x_2d.device, dtype=torch.int64)
                chunk_v = 8192
                for v0 in range(0, self.vocab_size, chunk_v):
                    v1 = min(self.vocab_size, v0 + chunk_v)
                    n_c = v1 - v0
                    qu = ((qw[v0:v1].unsqueeze(-1) >> shifts) & 0xF).reshape(n_c, n_g64, 64)
                    w_c = (
                        bi[v0:v1].to(torch.float32).unsqueeze(-1)
                        + sc[v0:v1].to(torch.float32).unsqueeze(-1) * qu.to(torch.float32)
                    ).reshape(n_c, self.hidden_dim)
                    lg = x_fb_f32 @ w_c.t()
                    cv, ci = torch.max(lg, dim=-1)
                    take = cv > best_v
                    best_v = torch.where(take, cv, best_v)
                    best_i = torch.where(take, v0 + ci.to(torch.int64), best_i)
                fb_ids = best_i
            elif isinstance(exact_head, PrepackedInt4Weight):
                fb_ids = torch.as_tensor(
                    _full_int4_argmax_np(x_fb.detach().cpu().numpy(), exact_head),
                    device=x_2d.device,
                    dtype=torch.int64,
                )
            elif hasattr(exact_head, "wt") and not getattr(exact_head, "is_quant", False):
                fb_ids = torch.argmax(x_fb.to(torch.float32) @ exact_head.wt.to(torch.float32), dim=-1)
            elif callable(exact_head):
                fb_ids = torch.argmax(exact_head(x_fb).to(torch.float32), dim=-1)
            else:
                w_all = torch.as_tensor(exact_head, device=x_2d.device, dtype=torch.float32)
                fb_ids = torch.argmax(x_fb.to(torch.float32) @ w_all.t(), dim=-1)

            for idx_pos, m in enumerate(fb_rows):
                out_ids[m] = fb_ids[idx_pos]

        return out_ids, fb_mask

    def argmax_certified_with_stats(
        self,
        x: Any,
        *,
        exact_int4_head: Any = None,
        shortlist_k: int | None = None,
    ) -> tuple[Any, Any]:
        """Return `(greedy_token_ids [M] int64, fallback_mask [M])` with 100.00% exactness guarantee."""
        k_eff = self.default_shortlist_k if shortlist_k is None else int(shortlist_k)
        exact_head = self._resolve_exact_head(exact_int4_head)
        if exact_head is None:
            raise ValueError("exact_int4_head must be provided or attached at initialization")
        self.calls += 1
        if self.backend == "numpy":
            return self._argmax_numpy(np.asarray(x), exact_head, k_eff)
        if self.backend == "mlx":
            return self._argmax_mlx(x, exact_head, k_eff)
        return self._argmax_torch(x, exact_head, k_eff)

    def argmax_certified(
        self,
        x: Any,
        *,
        exact_int4_head: Any = None,
        shortlist_k: int | None = None,
    ) -> Any:
        """Return certified 100%-exact greedy token IDs `[M]` using 2-stage `Q1_0` shortlist + INT4 fallback."""
        ids, _ = self.argmax_certified_with_stats(x, exact_int4_head=exact_int4_head, shortlist_k=shortlist_k)
        return ids

    def project_greedy_or_topk(
        self,
        h_normed: Any,
        *,
        exact_int4_head: Any = None,
        shortlist_k: int = 1024,
        need_full_logits: bool = False,
    ) -> Any:
        """Project either full `[M, V]` logits (`need_full_logits=True`) or certified `[M]` greedy token IDs."""
        exact_head = self._resolve_exact_head(exact_int4_head)
        if exact_head is None:
            raise ValueError("exact_int4_head must be provided or attached at initialization")
        if need_full_logits:
            if callable(exact_head):
                return exact_head(h_normed)
            if self.backend == "numpy":
                if isinstance(exact_head, PrepackedInt4Weight):
                    return _full_int4_logits_np(np.asarray(h_normed), exact_head)
                return np.asarray(h_normed, dtype=np.float32) @ np.asarray(exact_head, dtype=np.float32).T
            if self.backend == "mlx":
                if isinstance(exact_head, tuple) and len(exact_head) == 3:
                    qw, sc, bi = exact_head
                    return mx.quantized_matmul(h_normed, qw, sc, bi, transpose=True, group_size=64, bits=4)
                if isinstance(exact_head, PrepackedInt4Weight):
                    qw = mx.array(exact_head.qweight)
                    sc = mx.array(exact_head.scales)
                    bi = mx.array(exact_head.biases)
                    return mx.quantized_matmul(h_normed, qw, sc, bi, transpose=True, group_size=64, bits=4)
                return mx.matmul(h_normed, exact_head.T)
            if isinstance(exact_head, tuple) and len(exact_head) == 3:
                from zeromoe.kernels.cuda_dense_int4 import triton_int4_g64_matmul

                qw, sc, bi = exact_head
                return triton_int4_g64_matmul(h_normed, qw, sc, bi)
            if isinstance(exact_head, PrepackedInt4Weight):
                return torch.as_tensor(
                    _full_int4_logits_np(h_normed.detach().cpu().numpy(), exact_head),
                    device=h_normed.device,
                    dtype=torch.float32,
                )
            return h_normed @ exact_head.t()

        return self.argmax_certified(h_normed, exact_int4_head=exact_head, shortlist_k=shortlist_k)


__all__ = [
    "Q1ShadowLmHead",
    "triton_q1_shortlist_and_exact_int4_lm_head",
]
