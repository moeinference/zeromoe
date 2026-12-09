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
