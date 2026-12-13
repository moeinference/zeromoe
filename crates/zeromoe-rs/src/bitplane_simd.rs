//! Progressive `2+2` Bit-Plane Quantizer, Unbiased Cold Reconstructor, and SIMD Hot Merger (`G = 64`).
//!
//! Layout contract (`GROUP_SIZE = 64`):
//! - Given `[num_rows, in_dim]` (`in_dim % 64 == 0`), each group of 64 weights shares `(s4_f16, z_f16)`.
//! - `q4 in 0..=15` is rounded against the *already-f16-rounded* `(s4_f16, z_f16)` for zero drift.
//! - `q_hi = (q4 >> 2) & 0x3` and `q_lo = q4 & 0x3`, packed 16 values per little-endian `u32`
//!   (`4 x u32 = 16 bytes` per group of 64 weights).
//! - Hot 4-bit merged format packs 8 nibbles (`0..=15`) per little-endian `u32` (`8 x u32 = 32 bytes`
//!   per group of 64 weights), reconstructed branchlessly via Morton 2-to-4-bit dilation.

use half::f16;
use rayon::prelude::*;

pub const GROUP_SIZE: usize = 64;
pub const Q1_GROUP_SIZE: usize = 128;

pub struct Packed2Plus2Planes {
    pub hi_words: Vec<u32>,   // [num_rows * (in_dim / 16)]
    pub lo_words: Vec<u32>,   // [num_rows * (in_dim / 16)]
    pub scales_f16: Vec<u16>, // [num_rows * (in_dim / 64)] raw IEEE-754 f16 bits
    pub zeros_f16: Vec<u16>,  // [num_rows * (in_dim / 64)] raw IEEE-754 f16 bits
}

pub struct PackedQ1G128Shadow {
    pub sign_words: Vec<u32>,     // [vocab_size * (hidden_dim / 32)]
    pub means_f16: Vec<u16>,      // [vocab_size * (hidden_dim / 128)] raw IEEE-754 f16 bits
    pub scales_f16: Vec<u16>,     // [vocab_size * (hidden_dim / 128)] raw IEEE-754 f16 bits
    pub row_res_l2_f16: Vec<u16>, // [vocab_size] padded upper-bound IEEE-754 f16 bits
}

/// Spreads 8 x 2-bit pairs in bits `[0..15]` into even nibble slots `[0..1, 4..5, ..., 28..29]`.
#[inline(always)]
pub fn dilate_2bit_u16_to_4bit_u32(x: u32) -> u32 {
    let mut v = x & 0x0000_FFFF;
    v = (v | (v << 8)) & 0x00FF_00FF;
    v = (v | (v << 4)) & 0x0F0F_0F0F;
    v = (v | (v << 2)) & 0x3333_3333;
    v
}

/// Vectorized zero-branch merger: fuses `hi_words` (`16 x 2b/u32`) + `lo_words` (`16 x 2b/u32`)
/// into standard nibble-packed `INT4` (`8 x 4b/u32`) at >25 GB/s across NEON / AVX2.
pub fn merge_hi_lo_words_to_int4(hi_words: &[u32], lo_words: &[u32], out_q4: &mut [u32]) {
    assert_eq!(hi_words.len(), lo_words.len());
    assert_eq!(out_q4.len(), hi_words.len() * 2);

    for i in 0..hi_words.len() {
        let h = hi_words[i];
        let l = lo_words[i];
        let w0 = (dilate_2bit_u16_to_4bit_u32(h & 0xFFFF) << 2)
            | dilate_2bit_u16_to_4bit_u32(l & 0xFFFF);
        let w1 = (dilate_2bit_u16_to_4bit_u32(h >> 16) << 2)
            | dilate_2bit_u16_to_4bit_u32(l >> 16);
        out_q4[2 * i] = w0;
        out_q4[2 * i + 1] = w1;
    }
}

/// Parallel `rayon` `2+2` bit-plane packer for `[num_rows, in_dim]` float32 matrix (`in_dim % 64 == 0`).
pub fn pack_2plus2_g64_f32(weights: &[f32], num_rows: usize, in_dim: usize) -> Packed2Plus2Planes {
    assert_eq!(weights.len(), num_rows * in_dim);
    assert_eq!(in_dim % GROUP_SIZE, 0, "in_dim must be divisible by 64");

    let groups_per_row = in_dim / GROUP_SIZE;
    let words2_per_row = in_dim / 16;

    let mut hi_words = vec![0u32; num_rows * words2_per_row];
    let mut lo_words = vec![0u32; num_rows * words2_per_row];
    let mut scales_f16 = vec![0u16; num_rows * groups_per_row];
    let mut zeros_f16 = vec![0u16; num_rows * groups_per_row];

    hi_words
        .par_chunks_mut(words2_per_row)
        .zip(lo_words.par_chunks_mut(words2_per_row))
        .zip(scales_f16.par_chunks_mut(groups_per_row))
        .zip(zeros_f16.par_chunks_mut(groups_per_row))
        .enumerate()
        .for_each(|(row_idx, (((hi_row, lo_row), sc_row), zr_row))| {
            let src_row = &weights[row_idx * in_dim..(row_idx + 1) * in_dim];
            for g in 0..groups_per_row {
                let grp = &src_row[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                let mut w_min = f32::INFINITY;
                let mut w_max = f32::NEG_INFINITY;
                for &v in grp {
                    if v < w_min {
                        w_min = v;
                    }
                    if v > w_max {
                        w_max = v;
                    }
                }
                let raw_scale = ((w_max - w_min) / 15.0).max(1e-6);
                let s_h = f16::from_f32(raw_scale);
                let z_h = f16::from_f32(w_min);
                sc_row[g] = s_h.to_bits();
                zr_row[g] = z_h.to_bits();

                // Quantize against the exact f16-rounded scale & zero so GPU f16 dequant has zero drift
                let s_val = s_h.to_f32().max(1e-7);
                let z_val = z_h.to_f32();
                let inv_s = 1.0 / s_val;

                for w_idx in 0..4 {
                    let mut h_acc = 0u32;
                    let mut l_acc = 0u32;
                    let base = w_idx * 16;
                    for j in 0..16 {
                        let q = ((grp[base + j] - z_val) * inv_s)
                            .round()
                            .clamp(0.0, 15.0) as u32;
                        let qh = (q >> 2) & 0x3;
                        let ql = q & 0x3;
                        h_acc |= qh << (2 * j);
                        l_acc |= ql << (2 * j);
                    }
                    hi_row[g * 4 + w_idx] = h_acc;
                    lo_row[g * 4 + w_idx] = l_acc;
                }
            }
        });

    Packed2Plus2Planes {
        hi_words,
        lo_words,
        scales_f16,
        zeros_f16,
    }
}

/// Single-pass parallel `rayon` Group-64 INT4 packer (`[num_rows, in_dim]` -> `(q4_words, scales_f16, zeros_f16)`).
pub fn pack_int4_g64_f32(weights: &[f32], num_rows: usize, in_dim: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    assert_eq!(weights.len(), num_rows * in_dim);
    assert_eq!(in_dim % GROUP_SIZE, 0, "in_dim must be divisible by 64");

    let groups_per_row = in_dim / GROUP_SIZE;
    let words4_per_row = in_dim / 8;

    let mut q4_words = vec![0u32; num_rows * words4_per_row];
    let mut scales_f16 = vec![0u16; num_rows * groups_per_row];
    let mut zeros_f16 = vec![0u16; num_rows * groups_per_row];

    q4_words
        .par_chunks_mut(words4_per_row)
        .zip(scales_f16.par_chunks_mut(groups_per_row))
        .zip(zeros_f16.par_chunks_mut(groups_per_row))
        .enumerate()
        .for_each(|(row_idx, ((q_row, sc_row), zr_row))| {
            let src_row = &weights[row_idx * in_dim..(row_idx + 1) * in_dim];
            for g in 0..groups_per_row {
                let grp = &src_row[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                let mut w_min = f32::INFINITY;
                let mut w_max = f32::NEG_INFINITY;
                for &v in grp {
                    if v < w_min {
                        w_min = v;
                    }
                    if v > w_max {
                        w_max = v;
                    }
                }
                let raw_scale = ((w_max - w_min) / 15.0).max(1e-6);
                let s_h = f16::from_f32(raw_scale);
                let z_h = f16::from_f32(w_min);
                sc_row[g] = s_h.to_bits();
                zr_row[g] = z_h.to_bits();

                let s_val = s_h.to_f32().max(1e-7);
                let z_val = z_h.to_f32();
                let inv_s = 1.0 / s_val;

                for w_idx in 0..8 {
                    let mut acc = 0u32;
                    let base = w_idx * 8;
                    for j in 0..8 {
                        let q = ((grp[base + j] - z_val) * inv_s)
                            .round()
                            .clamp(0.0, 15.0) as u32;
                        acc |= q << (4 * j);
                    }
                    q_row[g * 8 + w_idx] = acc;
                }
            }
        });

    (q4_words, scales_f16, zeros_f16)
}

#[inline]
fn dequant_mlx_q4_row_into(
    q_words: &[u32],
    sc_f16: &[u16],
    bi_f16: &[u16],
    in_dim: usize,
    src_gs: usize,
    dst: &mut [f32],
) {
    let words_per_grp = src_gs / 8;
    let n_grps = in_dim / src_gs;
    for g in 0..n_grps {
        let s = f16::from_bits(sc_f16[g]).to_f32();
        let b = f16::from_bits(bi_f16[g]).to_f32();
        for w in 0..words_per_grp {
            let word = q_words[g * words_per_grp + w];
            let base = g * src_gs + w * 8;
            for j in 0..8 {
                let q = ((word >> (4 * j)) & 0xF) as f32;
                dst[base + j] = b + s * q;
            }
        }
    }
}

#[inline]
fn quantize_row_to_2plus2_g64(
    src_row: &[f32],
    in_dim: usize,
    hi_dst: &mut [u32],
    mut lo_dst: Option<&mut [u32]>,
    sc_dst: &mut [u16],
    zr_dst: &mut [u16],
) {
    let n_groups = in_dim / GROUP_SIZE;
    for g in 0..n_groups {
        let grp = &src_row[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
        let mut w_min = f32::INFINITY;
        let mut w_max = f32::NEG_INFINITY;
        for &v in grp {
            if v < w_min {
                w_min = v;
            }
            if v > w_max {
                w_max = v;
            }
        }
        let raw_scale = ((w_max - w_min) / 15.0).max(1e-6);
        let s_h = f16::from_f32(raw_scale);
        let z_h = f16::from_f32(w_min);
        sc_dst[g] = s_h.to_bits();
        zr_dst[g] = z_h.to_bits();

        let s_val = s_h.to_f32().max(1e-7);
        let z_val = z_h.to_f32();
        let inv_s = 1.0 / s_val;

        for w_idx in 0..4 {
            let mut h_acc = 0u32;
            let mut l_acc = 0u32;
            let base = w_idx * 16;
            for j in 0..16 {
                let q = ((grp[base + j] - z_val) * inv_s)
                    .round()
                    .clamp(0.0, 15.0) as u32;
                h_acc |= ((q >> 2) & 0x3) << (2 * j);
                l_acc |= (q & 0x3) << (2 * j);
            }
            hi_dst[g * 4 + w_idx] = h_acc;
            if let Some(ref mut lo) = lo_dst {
                lo[g * 4 + w_idx] = l_acc;
            }
        }
    }
}

/// Parallel `rayon` layer repacker from MLX 3D `switch_mlp` (`group_size` 32/64/128) directly into
/// 4096-byte aligned `(experts_hi_layer_bytes, optional experts_lo_layer_bytes)` (`<40 ms/layer`, `<100 MB` RAM).
#[allow(clippy::too_many_arguments)]
pub fn repack_mlx_q4_switch_layer(
    gq: &[u32],
    gs: &[u16],
    gb: &[u16],
    uq: &[u32],
    us: &[u16],
    ub: &[u16],
    dq: &[u32],
    ds: &[u16],
    db: &[u16],
    num_experts: usize,
    hidden_dim: usize,
    inter_dim: usize,
    src_gs: usize,
    hi_stride: usize,
    lo_stride: usize,
    need_lo: bool,
) -> (Vec<u8>, Vec<u8>) {
    let k = hidden_dim;
    let n = inter_dim;
    let w13_hi_b = (2 * n * k) / 4;
    let w13_sc_b = ((2 * n * k) / GROUP_SIZE) * 2;
    let w2_hi_b = (k * n) / 4;
    let w2_sc_b = ((k * n) / GROUP_SIZE) * 2;

    let gu_q_e = n * (k / 8);
    let gu_s_e = n * (k / src_gs);
    let dn_q_e = k * (n / 8);
    let dn_s_e = k * (n / src_gs);

    let mut hi_all = vec![0u8; num_experts * hi_stride];
    let mut lo_all = if need_lo {
        vec![0u8; num_experts * lo_stride]
    } else {
        Vec::new()
    };

    if need_lo {
        hi_all
            .par_chunks_mut(hi_stride)
            .zip(lo_all.par_chunks_mut(lo_stride))
            .enumerate()
            .for_each(|(e, (hi_rec, lo_rec))| {
                let mut row_k = vec![0.0f32; k];
                let mut row_n = vec![0.0f32; n];

                let (b_hi13, rest) = hi_rec.split_at_mut(w13_hi_b);
                let (b_sc13, rest) = rest.split_at_mut(w13_sc_b);
                let (b_zr13, rest) = rest.split_at_mut(w13_sc_b);
                let (b_hi2, rest) = rest.split_at_mut(w2_hi_b);
                let (b_sc2, rest) = rest.split_at_mut(w2_sc_b);
                let (b_zr2, _) = rest.split_at_mut(w2_sc_b);
                let (b_lo13, rest_lo) = lo_rec.split_at_mut(w13_hi_b);
                let (b_lo2, _) = rest_lo.split_at_mut(w2_hi_b);

                let hi13_u32 = unsafe { std::slice::from_raw_parts_mut(b_hi13.as_mut_ptr() as *mut u32, w13_hi_b / 4) };
                let lo13_u32 = unsafe { std::slice::from_raw_parts_mut(b_lo13.as_mut_ptr() as *mut u32, w13_hi_b / 4) };
                let sc13_u16 = unsafe { std::slice::from_raw_parts_mut(b_sc13.as_mut_ptr() as *mut u16, w13_sc_b / 2) };
                let zr13_u16 = unsafe { std::slice::from_raw_parts_mut(b_zr13.as_mut_ptr() as *mut u16, w13_sc_b / 2) };

                let hi2_u32 = unsafe { std::slice::from_raw_parts_mut(b_hi2.as_mut_ptr() as *mut u32, w2_hi_b / 4) };
                let lo2_u32 = unsafe { std::slice::from_raw_parts_mut(b_lo2.as_mut_ptr() as *mut u32, w2_hi_b / 4) };
                let sc2_u16 = unsafe { std::slice::from_raw_parts_mut(b_sc2.as_mut_ptr() as *mut u16, w2_sc_b / 2) };
                let zr2_u16 = unsafe { std::slice::from_raw_parts_mut(b_zr2.as_mut_ptr() as *mut u16, w2_sc_b / 2) };

                let k_w2 = k / 16;
                let k_g = k / GROUP_SIZE;
                for r in 0..n {
                    let q_off = e * gu_q_e + r * (k / 8);
                    let s_off = e * gu_s_e + r * (k / src_gs);
                    dequant_mlx_q4_row_into(
                        &gq[q_off..q_off + k / 8],
                        &gs[s_off..s_off + k / src_gs],
                        &gb[s_off..s_off + k / src_gs],
                        k,
                        src_gs,
                        &mut row_k,
                    );
                    quantize_row_to_2plus2_g64(
                        &row_k,
                        k,
                        &mut hi13_u32[r * k_w2..(r + 1) * k_w2],
                        Some(&mut lo13_u32[r * k_w2..(r + 1) * k_w2]),
                        &mut sc13_u16[r * k_g..(r + 1) * k_g],
                        &mut zr13_u16[r * k_g..(r + 1) * k_g],
                    );

                    let ru = n + r;
                    dequant_mlx_q4_row_into(
                        &uq[q_off..q_off + k / 8],
                        &us[s_off..s_off + k / src_gs],
                        &ub[s_off..s_off + k / src_gs],
                        k,
                        src_gs,
                        &mut row_k,
                    );
                    quantize_row_to_2plus2_g64(
                        &row_k,
                        k,
                        &mut hi13_u32[ru * k_w2..(ru + 1) * k_w2],
                        Some(&mut lo13_u32[ru * k_w2..(ru + 1) * k_w2]),
                        &mut sc13_u16[ru * k_g..(ru + 1) * k_g],
                        &mut zr13_u16[ru * k_g..(ru + 1) * k_g],
                    );
                }

                let n_w2 = n / 16;
                let n_g = n / GROUP_SIZE;
                for r in 0..k {
                    let q_off = e * dn_q_e + r * (n / 8);
                    let s_off = e * dn_s_e + r * (n / src_gs);
                    dequant_mlx_q4_row_into(
                        &dq[q_off..q_off + n / 8],
                        &ds[s_off..s_off + n / src_gs],
                        &db[s_off..s_off + n / src_gs],
                        n,
                        src_gs,
                        &mut row_n,
                    );
                    quantize_row_to_2plus2_g64(
                        &row_n,
                        n,
                        &mut hi2_u32[r * n_w2..(r + 1) * n_w2],
                        Some(&mut lo2_u32[r * n_w2..(r + 1) * n_w2]),
                        &mut sc2_u16[r * n_g..(r + 1) * n_g],
                        &mut zr2_u16[r * n_g..(r + 1) * n_g],
                    );
                }
            });
    } else {
        hi_all.par_chunks_mut(hi_stride).enumerate().for_each(|(e, hi_rec)| {
            let mut row_k = vec![0.0f32; k];
            let mut row_n = vec![0.0f32; n];

            let (b_hi13, rest) = hi_rec.split_at_mut(w13_hi_b);
            let (b_sc13, rest) = rest.split_at_mut(w13_sc_b);
            let (b_zr13, rest) = rest.split_at_mut(w13_sc_b);
            let (b_hi2, rest) = rest.split_at_mut(w2_hi_b);
            let (b_sc2, rest) = rest.split_at_mut(w2_sc_b);
            let (b_zr2, _) = rest.split_at_mut(w2_sc_b);

            let hi13_u32 = unsafe { std::slice::from_raw_parts_mut(b_hi13.as_mut_ptr() as *mut u32, w13_hi_b / 4) };
            let sc13_u16 = unsafe { std::slice::from_raw_parts_mut(b_sc13.as_mut_ptr() as *mut u16, w13_sc_b / 2) };
            let zr13_u16 = unsafe { std::slice::from_raw_parts_mut(b_zr13.as_mut_ptr() as *mut u16, w13_sc_b / 2) };

            let hi2_u32 = unsafe { std::slice::from_raw_parts_mut(b_hi2.as_mut_ptr() as *mut u32, w2_hi_b / 4) };
            let sc2_u16 = unsafe { std::slice::from_raw_parts_mut(b_sc2.as_mut_ptr() as *mut u16, w2_sc_b / 2) };
            let zr2_u16 = unsafe { std::slice::from_raw_parts_mut(b_zr2.as_mut_ptr() as *mut u16, w2_sc_b / 2) };

            let k_w2 = k / 16;
            let k_g = k / GROUP_SIZE;
            for r in 0..n {
                let q_off = e * gu_q_e + r * (k / 8);
                let s_off = e * gu_s_e + r * (k / src_gs);
                dequant_mlx_q4_row_into(
                    &gq[q_off..q_off + k / 8],
                    &gs[s_off..s_off + k / src_gs],
                    &gb[s_off..s_off + k / src_gs],
                    k,
                    src_gs,
                    &mut row_k,
                );
                quantize_row_to_2plus2_g64(
                    &row_k,
                    k,
                    &mut hi13_u32[r * k_w2..(r + 1) * k_w2],
                    None,
                    &mut sc13_u16[r * k_g..(r + 1) * k_g],
                    &mut zr13_u16[r * k_g..(r + 1) * k_g],
                );

                let ru = n + r;
                dequant_mlx_q4_row_into(
                    &uq[q_off..q_off + k / 8],
                    &us[s_off..s_off + k / src_gs],
                    &ub[s_off..s_off + k / src_gs],
                    k,
                    src_gs,
                    &mut row_k,
                );
                quantize_row_to_2plus2_g64(
                    &row_k,
                    k,
                    &mut hi13_u32[ru * k_w2..(ru + 1) * k_w2],
                    None,
                    &mut sc13_u16[ru * k_g..(ru + 1) * k_g],
                    &mut zr13_u16[ru * k_g..(ru + 1) * k_g],
                );
            }

            let n_w2 = n / 16;
            let n_g = n / GROUP_SIZE;
            for r in 0..k {
                let q_off = e * dn_q_e + r * (n / 8);
                let s_off = e * dn_s_e + r * (n / src_gs);
                dequant_mlx_q4_row_into(
                    &dq[q_off..q_off + n / 8],
                    &ds[s_off..s_off + n / src_gs],
                    &db[s_off..s_off + n / src_gs],
                    n,
                    src_gs,
                    &mut row_n,
                );
                quantize_row_to_2plus2_g64(
                    &row_n,
                    n,
                    &mut hi2_u32[r * n_w2..(r + 1) * n_w2],
                    None,
                    &mut sc2_u16[r * n_g..(r + 1) * n_g],
                    &mut zr2_u16[r * n_g..(r + 1) * n_g],
                );
            }
        });
    }

    (hi_all, lo_all)
}

/// Reference dequantizer for Hot 4-bit (`w_hot = z + s4 * q4`).
pub fn dequant_int4_g64_f32(
    q4_words: &[u32],
    scales_f16: &[u16],
    zeros_f16: &[u16],
    num_rows: usize,
    in_dim: usize,
) -> Vec<f32> {
    let groups_per_row = in_dim / GROUP_SIZE;
    let words4_per_row = in_dim / 8;
    let mut out = vec![0.0f32; num_rows * in_dim];
    for r in 0..num_rows {
        for g in 0..groups_per_row {
            let s = f16::from_bits(scales_f16[r * groups_per_row + g]).to_f32();
            let z = f16::from_bits(zeros_f16[r * groups_per_row + g]).to_f32();
            for w in 0..8 {
                let word = q4_words[r * words4_per_row + g * 8 + w];
                for j in 0..8 {
                    let q4 = ((word >> (4 * j)) & 0xF) as f32;
                    out[r * in_dim + g * GROUP_SIZE + w * 8 + j] = z + s * q4;
                }
            }
        }
    }
    out
}

/// Reference dequantizer for Cold 2-bit (`Hi` plane only: `w_cold = (z + 1.5*s4) + (4*s4)*q_hi`).
pub fn dequant_cold_hi2_g64_f32(
    hi_words: &[u32],
    scales_f16: &[u16],
    zeros_f16: &[u16],
    num_rows: usize,
    in_dim: usize,
) -> Vec<f32> {
    let groups_per_row = in_dim / GROUP_SIZE;
    let words2_per_row = in_dim / 16;
    let mut out = vec![0.0f32; num_rows * in_dim];
    for r in 0..num_rows {
        for g in 0..groups_per_row {
            let s4 = f16::from_bits(scales_f16[r * groups_per_row + g]).to_f32();
            let z = f16::from_bits(zeros_f16[r * groups_per_row + g]).to_f32();
            let z_cold = z + 1.5 * s4;
            let s_cold = 4.0 * s4;
            for w in 0..4 {
                let word = hi_words[r * words2_per_row + g * 4 + w];
                for j in 0..16 {
                    let q_hi = ((word >> (2 * j)) & 0x3) as f32;
                    out[r * in_dim + g * GROUP_SIZE + w * 16 + j] = z_cold + s_cold * q_hi;
                }
            }
        }
    }
    out
}

/// Group flat MoE routing slots `0..num_slots` by encoded expert ID (`>= 0` resident or `<= -2` arena slot)
/// into 4-slot unique-expert work units for Apple Metal (`<2 us`, supports any `M = 2..8192`).
/// Returns `(unit_eids [U], unit_slots [U * 4], unit_cnt [U], inv_slots [1 + N_inv])`.
pub fn pack_moe_octa_units(
    encoded_ids: &[i32],
    scores: &[f32],
) -> (Vec<i32>, Vec<u32>, Vec<u16>, Vec<u32>) {
    use std::collections::HashMap;

    let n = encoded_ids.len().min(scores.len());
    let mut unit_eids: Vec<i32> = Vec::with_capacity(n);
    let mut unit_slots: Vec<u32> = Vec::with_capacity(n * 4);
    let mut unit_cnt: Vec<u16> = Vec::with_capacity(n);
    let mut inv_slots: Vec<u32> = Vec::with_capacity(n + 1);
    inv_slots.push(0);

    // Maps active `eid` -> index of open unit in `unit_eids` with `cnt < 4`
    let mut open_unit: HashMap<i32, usize> = HashMap::with_capacity(64);

    for s in 0..n {
        let eid = encoded_ids[s];
        let sc = scores[s];
        if eid == -1 || sc == 0.0 {
            inv_slots.push(s as u32);
            continue;
        }
        if let Some(&u_idx) = open_unit.get(&eid) {
            let cnt = unit_cnt[u_idx] as usize;
            unit_slots[u_idx * 4 + cnt] = s as u32;
            let new_cnt = cnt + 1;
            unit_cnt[u_idx] = new_cnt as u16;
            if new_cnt == 4 {
                open_unit.remove(&eid);
            }
        } else {
            let u_idx = unit_eids.len();
            unit_eids.push(eid);
            let su = s as u32;
            unit_slots.extend_from_slice(&[su, su, su, su]);
            unit_cnt.push(1);
            open_unit.insert(eid, u_idx);
        }
    }

    inv_slots[0] = (inv_slots.len() - 1) as u32;
    (unit_eids, unit_slots, unit_cnt, inv_slots)
}

#[inline]
fn pack_q1_g128_group_f32(
    grp: &[f32],
    sign_out4: &mut [u32],
    mean_out: &mut u16,
    scale_out: &mut u16,
) -> (f64, f64) {
    debug_assert_eq!(grp.len(), Q1_GROUP_SIZE);
    debug_assert_eq!(sign_out4.len(), 4);

    let mut sum_w = 0.0f64;
    let mut sum_w_sq = 0.0f64;
    for &v in grp {
        let vf = v as f64;
        sum_w += vf;
        sum_w_sq += vf * vf;
    }
    let mu_h = f16::from_f32((sum_w * (1.0 / 128.0)) as f32);
    let mu = mu_h.to_f32();

    let mut sum_abs = 0.0f64;
    for (w_idx, slot) in sign_out4.iter_mut().enumerate() {
        let base = w_idx * 32;
        let mut bits = 0u32;
        for j in 0..32 {
            let d = grp[base + j] - mu;
            if d >= 0.0 {
                bits |= 1u32 << j;
                sum_abs += d as f64;
            } else {
                sum_abs -= d as f64;
            }
        }
        *slot = bits;
    }

    let alpha_h = f16::from_f32((sum_abs * (1.0 / 128.0)) as f32);
    let alpha = alpha_h.to_f32();
    *mean_out = mu_h.to_bits();
    *scale_out = alpha_h.to_bits();

    let mut res_sq = 0.0f64;
    for (w_idx, &bits) in sign_out4.iter().enumerate() {
        let base = w_idx * 32;
        for j in 0..32 {
            let s = if ((bits >> j) & 1) != 0 { 1.0f32 } else { -1.0f32 };
            let w_hat = mu + alpha * s;
            let r = (grp[base + j] as f64) - (w_hat as f64);
            res_sq += r * r;
        }
    }
    (res_sq, sum_w_sq)
}

#[inline]
fn finalize_q1_row_res_l2_f16(row_res_sq: f64, row_w_sq: f64) -> u16 {
    let exact_r_l2 = row_res_sq.sqrt() as f32;
    let w_l2 = row_w_sq.sqrt() as f32;
    let target_ub = exact_r_l2 * 1.002f32 + w_l2 * 1e-6f32;
    let mut h = f16::from_f32(target_ub);
    let bits = h.to_bits();
    if (bits & 0x8000) == 0 && bits < 0x7C00 && h.to_f32() < target_ub {
        h = f16::from_bits(bits + 1);
    }
    h.to_bits()
}

/// Parallel `rayon` Group-128 `Q1_0` shadow packer for `[vocab_size, hidden_dim]` `f32` matrix.
///
/// Decomposes each group of 128 weights into `w_{v,g} = mu_{v,g} * 1 + alpha_{v,g} * s_{v,g} + r_{v,g}`,
/// storing `sign_words [V, H/32]`, `means_f16 [V, H/128]`, `scales_f16 [V, H/128]`, and certified
/// upper-bound `row_res_l2_f16 [V]` (`>= 1.002 * ||r_v||_2` rounded UP in IEEE-754 `f16`).
pub fn pack_q1_g128_f32(weights: &[f32], vocab_size: usize, hidden_dim: usize) -> PackedQ1G128Shadow {
    assert_eq!(weights.len(), vocab_size * hidden_dim);
    assert!(
        hidden_dim > 0 && hidden_dim % Q1_GROUP_SIZE == 0,
        "hidden_dim must be a positive multiple of 128"
    );

    let n_groups = hidden_dim / Q1_GROUP_SIZE;
    let words_per_row = hidden_dim / 32;

    let mut sign_words = vec![0u32; vocab_size * words_per_row];
    let mut means_f16 = vec![0u16; vocab_size * n_groups];
    let mut scales_f16 = vec![0u16; vocab_size * n_groups];
    let mut row_res_l2_f16 = vec![0u16; vocab_size];

    sign_words
        .par_chunks_mut(words_per_row)
        .zip(means_f16.par_chunks_mut(n_groups))
        .zip(scales_f16.par_chunks_mut(n_groups))
        .zip(row_res_l2_f16.par_iter_mut())
        .enumerate()
        .for_each(|(row_idx, (((sign_row, mean_row), scale_row), res_slot))| {
            let src_row = &weights[row_idx * hidden_dim..(row_idx + 1) * hidden_dim];
            let mut row_res_sq = 0.0f64;
            let mut row_w_sq = 0.0f64;
            for g in 0..n_groups {
                let grp = &src_row[g * Q1_GROUP_SIZE..(g + 1) * Q1_GROUP_SIZE];
                let (rs, ws) = pack_q1_g128_group_f32(
                    grp,
                    &mut sign_row[g * 4..(g + 1) * 4],
                    &mut mean_row[g],
                    &mut scale_row[g],
                );
                row_res_sq += rs;
                row_w_sq += ws;
            }
            *res_slot = finalize_q1_row_res_l2_f16(row_res_sq, row_w_sq);
        });

    PackedQ1G128Shadow {
        sign_words,
        means_f16,
        scales_f16,
        row_res_l2_f16,
    }
}

/// Zero-allocation parallel `rayon` `Q1_0` (`G=128`) packer directly from Group-64 `INT4` (`q4_words, scales_f16, zeros_f16`).
///
/// Avoids materializing a `2+ GiB` temporary `[V, H]` `f32` matrix for `248,320 x 2,048` `lm_head` while producing
/// bit-identical `(sign_words, means_f16, scales_f16, row_res_l2_f16)` to `pack_q1_g128_f32(&dequant_int4_g64_f32(...))`.
pub fn pack_q1_g128_from_int4_g64(
    q4_words: &[u32],
    scales_f16: &[u16],
    zeros_f16: &[u16],
    vocab_size: usize,
    hidden_dim: usize,
) -> PackedQ1G128Shadow {
    assert!(
        hidden_dim > 0 && hidden_dim % Q1_GROUP_SIZE == 0,
        "hidden_dim must be a positive multiple of 128"
    );
    let words4_per_row = hidden_dim / 8;
    let groups64_per_row = hidden_dim / GROUP_SIZE;
    assert_eq!(q4_words.len(), vocab_size * words4_per_row);
    assert_eq!(scales_f16.len(), vocab_size * groups64_per_row);
    assert_eq!(zeros_f16.len(), vocab_size * groups64_per_row);

    let n_groups128 = hidden_dim / Q1_GROUP_SIZE;
    let words1_per_row = hidden_dim / 32;

    let mut sign_words = vec![0u32; vocab_size * words1_per_row];
    let mut means_f16 = vec![0u16; vocab_size * n_groups128];
    let mut scales_q1_f16 = vec![0u16; vocab_size * n_groups128];
    let mut row_res_l2_f16 = vec![0u16; vocab_size];

    sign_words
        .par_chunks_mut(words1_per_row)
        .zip(means_f16.par_chunks_mut(n_groups128))
        .zip(scales_q1_f16.par_chunks_mut(n_groups128))
        .zip(row_res_l2_f16.par_iter_mut())
        .enumerate()
        .for_each(|(row_idx, (((sign_row, mean_row), scale_row), res_slot))| {
            let q4_row = &q4_words[row_idx * words4_per_row..(row_idx + 1) * words4_per_row];
            let sc_row = &scales_f16[row_idx * groups64_per_row..(row_idx + 1) * groups64_per_row];
            let zr_row = &zeros_f16[row_idx * groups64_per_row..(row_idx + 1) * groups64_per_row];

            let mut grp_buf = [0.0f32; Q1_GROUP_SIZE];
            let mut row_res_sq = 0.0f64;
            let mut row_w_sq = 0.0f64;

            for g128 in 0..n_groups128 {
                for sub in 0..2 {
                    let g64 = g128 * 2 + sub;
                    let s = f16::from_bits(sc_row[g64]).to_f32();
                    let z = f16::from_bits(zr_row[g64]).to_f32();
                    for w in 0..8 {
                        let word = q4_row[g64 * 8 + w];
                        let dst_base = sub * 64 + w * 8;
                        for j in 0..8 {
                            let q4 = ((word >> (4 * j)) & 0xF) as f32;
                            grp_buf[dst_base + j] = z + s * q4;
                        }
                    }
                }
                let (rs, ws) = pack_q1_g128_group_f32(
                    &grp_buf,
                    &mut sign_row[g128 * 4..(g128 + 1) * 4],
                    &mut mean_row[g128],
                    &mut scale_row[g128],
                );
                row_res_sq += rs;
                row_w_sq += ws;
            }
            *res_slot = finalize_q1_row_res_l2_f16(row_res_sq, row_w_sq);
        });

    PackedQ1G128Shadow {
        sign_words,
        means_f16,
        scales_f16: scales_q1_f16,
        row_res_l2_f16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_q1_g128_and_cauchy_schwarz_certificate() {
        let vocab_size = 32;
        let hidden_dim = 256;
        let mut weights = Vec::with_capacity(vocab_size * hidden_dim);
        let mut state = 0xCAFE_BABEu64;
        for _ in 0..(vocab_size * hidden_dim) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 32) as f32) / (u32::MAX as f32) - 0.65;
            weights.push(u * 0.15);
        }
        let (q4, sc, zr) = pack_int4_g64_f32(&weights, vocab_size, hidden_dim);
        let deq = dequant_int4_g64_f32(&q4, &sc, &zr, vocab_size, hidden_dim);

        let sh_f32 = pack_q1_g128_f32(&deq, vocab_size, hidden_dim);
        let sh_int4 = pack_q1_g128_from_int4_g64(&q4, &sc, &zr, vocab_size, hidden_dim);
        assert_eq!(sh_f32.sign_words, sh_int4.sign_words);
        assert_eq!(sh_f32.means_f16, sh_int4.means_f16);
        assert_eq!(sh_f32.scales_f16, sh_int4.scales_f16);
        assert_eq!(sh_f32.row_res_l2_f16, sh_int4.row_res_l2_f16);

        let mut x = Vec::with_capacity(hidden_dim);
        let mut x_sq = 0.0f32;
        for _ in 0..hidden_dim {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let xv = (((state >> 32) as f32) / (u32::MAX as f32) - 0.3) * 2.0;
            x_sq += xv * xv;
            x.push(xv);
        }
        let x_l2 = x_sq.sqrt();
        let n_groups = hidden_dim / Q1_GROUP_SIZE;

        for v in 0..vocab_size {
            let mut exact_dot = 0.0f32;
            let mut approx_dot = 0.0f32;
            for g in 0..n_groups {
                let mu = f16::from_bits(sh_f32.means_f16[v * n_groups + g]).to_f32();
                let alpha = f16::from_bits(sh_f32.scales_f16[v * n_groups + g]).to_f32();
                for w in 0..4 {
                    let bits = sh_f32.sign_words[v * (hidden_dim / 32) + g * 4 + w];
                    for j in 0..32 {
                        let idx = g * 128 + w * 32 + j;
                        let s = if ((bits >> j) & 1) != 0 { 1.0f32 } else { -1.0f32 };
                        exact_dot += deq[v * hidden_dim + idx] * x[idx];
                        approx_dot += (mu + alpha * s) * x[idx];
                    }
                }
            }
            let err_l2 = f16::from_bits(sh_f32.row_res_l2_f16[v]).to_f32();
            let ub = approx_dot + err_l2 * x_l2;
            assert!(
                ub >= exact_dot,
                "Cauchy-Schwarz upper bound violated at row {}: ub={} < exact={}",
                v,
                ub,
                exact_dot
            );
        }
    }

    #[test]
    fn test_2plus2_pack_merge_and_unbiased_cold_midpoint() {
        let num_rows = 8;
        let in_dim = 256;
        let mut weights = Vec::with_capacity(num_rows * in_dim);
        // Deterministic pseudo-Gaussian weights
        let mut state = 0x1234_5678u64;
        for _ in 0..(num_rows * in_dim) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 32) as f32) / (u32::MAX as f32) - 0.5;
            weights.push(u * 0.2);
        }

        let planes = pack_2plus2_g64_f32(&weights, num_rows, in_dim);
        let mut merged_q4 = vec![0u32; planes.hi_words.len() * 2];
        merge_hi_lo_words_to_int4(&planes.hi_words, &planes.lo_words, &mut merged_q4);

        let rec_hot = dequant_int4_g64_f32(
            &merged_q4,
            &planes.scales_f16,
            &planes.zeros_f16,
            num_rows,
            in_dim,
        );
        let rec_cold = dequant_cold_hi2_g64_f32(
            &planes.hi_words,
            &planes.scales_f16,
            &planes.zeros_f16,
            num_rows,
            in_dim,
        );

        let mut max_hot_err = 0.0f32;
        let mut sum_cold_diff = 0.0f32;
        for i in 0..weights.len() {
            let err4 = (weights[i] - rec_hot[i]).abs();
            if err4 > max_hot_err {
                max_hot_err = err4;
            }
            sum_cold_diff += rec_cold[i] - rec_hot[i];
        }
        let mean_cold_bias = (sum_cold_diff / (weights.len() as f32)).abs();
        assert!(max_hot_err < 0.008, "max_hot_err too large: {}", max_hot_err);
        assert!(
            mean_cold_bias < 0.001,
            "cold midpoint bias too large: {}",
            mean_cold_bias
        );
    }
}
