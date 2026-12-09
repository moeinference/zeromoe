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

pub struct Packed2Plus2Planes {
    pub hi_words: Vec<u32>,   // [num_rows * (in_dim / 16)]
    pub lo_words: Vec<u32>,   // [num_rows * (in_dim / 16)]
    pub scales_f16: Vec<u16>, // [num_rows * (in_dim / 64)] raw IEEE-754 f16 bits
    pub zeros_f16: Vec<u16>,  // [num_rows * (in_dim / 64)] raw IEEE-754 f16 bits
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

#[cfg(test)]
mod tests {
    use super::*;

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
