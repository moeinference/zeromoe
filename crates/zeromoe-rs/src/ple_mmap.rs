//! Zero-VRAM `memmap2` Reader for `Qwen4` (`20B`) & `Qwen3.8-Flash-Next` (`51B`) PLE / Engram Tables.
//!
//! Computes deterministic rolling bigram/trigram hashes across `[M]` speculative candidate tokens
//! and gathers `num_heads` (`16`) fixed-width (`160` or `264` byte) rows directly from OS-mapped
//! NVMe pages (`MADV_RANDOM` so random table lookups do not evict hot MoE pages).

use memmap2::Mmap;
use rayon::prelude::*;
use std::fs::File;
use std::io;
use std::path::Path;

pub struct PleMmapTable {
    mmap: Mmap,
    num_rows: usize,
    row_bytes: usize,
}

impl PleMmapTable {
    pub fn open(path: &Path, row_bytes: usize) -> io::Result<Self> {
        assert!(row_bytes > 0);
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        assert_eq!(
            mmap.len() % row_bytes,
            0,
            "PLE file length ({}) must be a multiple of row_bytes ({})",
            mmap.len(),
            row_bytes
        );
        let num_rows = mmap.len() / row_bytes;

        #[cfg(unix)]
        unsafe {
            let _ = libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_RANDOM,
            );
        }

        Ok(Self {
            mmap,
            num_rows,
            row_bytes,
        })
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Fast splitmix64-based rolling n-gram hash for `(prev2, prev1, cur, head_idx)`.
    #[inline(always)]
    pub fn hash_ngram_row(prev2: u32, prev1: u32, cur: u32, head_idx: u32, num_rows: usize) -> usize {
        let mut x = (prev2 as u64)
            ^ ((prev1 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((cur as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ ((head_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x as usize) % num_rows
    }

    /// Gather `num_heads` rows for each of `M` candidate tokens given `context_plus_candidates`
    /// (length `>= M`, where the last `M` elements are the tokens being evaluated).
    /// Returns contiguous `[M * num_heads * row_bytes]` raw bytes outside the Python GIL.
    pub fn gather_batch_ngram_rows(&self, seq_tokens: &[u32], m_count: usize, num_heads: usize) -> Vec<u8> {
        assert!(m_count <= seq_tokens.len());
        let stride_tok = num_heads * self.row_bytes;
        let mut out = vec![0u8; m_count * stride_tok];
        let start_idx = seq_tokens.len() - m_count;

        out.par_chunks_mut(stride_tok)
            .enumerate()
            .for_each(|(m_i, dst_tok)| {
                let pos = start_idx + m_i;
                let cur = seq_tokens[pos];
                let prev1 = if pos >= 1 { seq_tokens[pos - 1] } else { 0 };
                let prev2 = if pos >= 2 { seq_tokens[pos - 2] } else { 0 };
                for h in 0..num_heads {
                    let row_idx = Self::hash_ngram_row(prev2, prev1, cur, h as u32, self.num_rows);
                    let src_off = row_idx * self.row_bytes;
                    let dst_off = h * self.row_bytes;
                    dst_tok[dst_off..dst_off + self.row_bytes]
                        .copy_from_slice(&self.mmap[src_off..src_off + self.row_bytes]);
                }
            });
        out
    }

    /// Direct gather by explicit precomputed `row_indices` (`[K]`), returning `[K * row_bytes]`.
    pub fn gather_rows_by_index(&self, row_indices: &[u64]) -> Vec<u8> {
        let mut out = vec![0u8; row_indices.len() * self.row_bytes];
        out.par_chunks_mut(self.row_bytes)
            .zip(row_indices.par_iter())
            .for_each(|(dst, &idx)| {
                let r = (idx as usize) % self.num_rows;
                let off = r * self.row_bytes;
                dst.copy_from_slice(&self.mmap[off..off + self.row_bytes]);
            });
        out
    }

    /// Exact `qwen4_exp_text` (`Qwen3.8-Flash-Next` 51B PLE) hash + 4-bit Group-32 dequantizer into `float16` bytes.
    ///
    /// Each row in `ple_ngram.bin` (`row_bytes = head_dim / 2 + (head_dim / 32) * 4`, e.g. `100` bytes for `head_dim = 160`)
    /// stores `[q4_u32 (head_dim / 8 u32s) | scales_f16 (head_dim / 32 f16s) | biases_f16 (head_dim / 32 f16s)]`.
    /// Returns `(out_f16_bytes [S * num_heads * head_dim * 2], new_history [<=2])`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qwen38_q4_g32_f16(
        &self,
        ids: &[i64],
        init_history: &[i64],
        eos_id: i64,
        heads_per_ngram: usize,
        head_dim: usize,
        multipliers: &[i64],
        head_vocab: &[i64],
        head_offset: &[i64],
    ) -> (Vec<u8>, Vec<i64>) {
        use half::f16;
        let num_heads = head_vocab.len();
        assert_eq!(head_offset.len(), num_heads);
        assert!(multipliers.len() >= 3);
        let q_bytes = head_dim / 2;
        let s_bytes = (head_dim / 32) * 2;
        assert_eq!(self.row_bytes, q_bytes + 2 * s_bytes);

        let s_len = ids.len();
        let mut rows = vec![0usize; s_len * num_heads];
        let mut hist: Vec<i64> = init_history.iter().copied().take(2).collect();

        for (s, &tok) in ids.iter().enumerate() {
            let p1 = if !hist.is_empty() { hist[hist.len() - 1] } else { eos_id };
            let p2 = if hist.len() >= 2 { hist[hist.len() - 2] } else { eos_id };
            for h in 0..num_heads {
                let ng = if h < heads_per_ngram { 2 } else { 3 };
                let mut x = (tok as u64).wrapping_mul(multipliers[0] as u64);
                x ^= (p1 as u64).wrapping_mul(multipliers[1] as u64);
                if ng == 3 {
                    x ^= (p2 as u64).wrapping_mul(multipliers[2] as u64);
                }
                let sx = x as i64;
                let m = head_vocab[h];
                let mut r = sx % m;
                if r < 0 {
                    r += m;
                }
                let row = (head_offset[h] + r) as usize;
                rows[s * num_heads + h] = row % self.num_rows;
            }
            if tok == eos_id {
                hist.clear();
            } else if hist.len() < 2 {
                hist.push(tok);
            } else {
                hist[0] = hist[1];
                hist[1] = tok;
            }
        }

        let mut out_u16 = vec![0u16; s_len * num_heads * head_dim];
        let n_grps = head_dim / 32;
        out_u16
            .par_chunks_mut(head_dim)
            .zip(rows.par_iter())
            .for_each(|(dst_f16, &row_idx)| {
                let off = row_idx * self.row_bytes;
                let rec = &self.mmap[off..off + self.row_bytes];
                let qb = &rec[0..q_bytes];
                let sb = &rec[q_bytes..q_bytes + s_bytes];
                let bb = &rec[q_bytes + s_bytes..q_bytes + 2 * s_bytes];

                for g in 0..n_grps {
                    let s_bits = u16::from_le_bytes([sb[2 * g], sb[2 * g + 1]]);
                    let b_bits = u16::from_le_bytes([bb[2 * g], bb[2 * g + 1]]);
                    let s_val = f16::from_bits(s_bits).to_f32();
                    let b_val = f16::from_bits(b_bits).to_f32();
                    for w in 0..4 {
                        let wb = (g * 4 + w) * 4;
                        let word = u32::from_le_bytes([qb[wb], qb[wb + 1], qb[wb + 2], qb[wb + 3]]);
                        let d_base = g * 32 + w * 8;
                        for j in 0..8 {
                            let q = ((word >> (4 * j)) & 0xF) as f32;
                            dst_f16[d_base + j] = f16::from_f32(b_val + s_val * q).to_bits();
                        }
                    }
                }
            });

        let byte_len = out_u16.len() * 2;
        let mut out_bytes = vec![0u8; byte_len];
        unsafe {
            std::ptr::copy_nonoverlapping(out_u16.as_ptr() as *const u8, out_bytes.as_mut_ptr(), byte_len);
        }
        (out_bytes, hist)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_ple_mmap_ngram_batch_gather() {
        let tmp = std::env::temp_dir().join("zeromoe_test_ple.bin");
        let row_bytes = 160;
        let num_rows = 128;
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            for r in 0..num_rows {
                let row = vec![(r & 0xFF) as u8; row_bytes];
                f.write_all(&row).unwrap();
            }
            f.sync_all().unwrap();
        }

        let table = PleMmapTable::open(&tmp, row_bytes).unwrap();
        assert_eq!(table.num_rows(), num_rows);
        let out = table.gather_batch_ngram_rows(&[10, 20, 30, 40, 50], 3, 16);
        assert_eq!(out.len(), 3 * 16 * row_bytes);

        let expected_r0 = PleMmapTable::hash_ngram_row(10, 20, 30, 0, num_rows) as u8;
        assert_eq!(out[0], expected_r0);
        assert_eq!(out[row_bytes - 1], expected_r0);

        let _ = std::fs::remove_file(&tmp);
    }
}
