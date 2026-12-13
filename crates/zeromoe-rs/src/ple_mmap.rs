//! Zero-VRAM Reader for `Qwen4` (`20B`) & `Qwen3.8-Flash-Next` (`51B`) PLE / Engram Tables.
//!
//! Automatically switches large (`>= 1 GiB`, e.g. `30-32 GB`) `ple_ngram.bin` tables to a bounded
//! `F_NOCACHE` 8-way Set-Associative Clock Cache + `pread`, preventing macOS unified page-cache
//! eviction of resident Metal MoE experts while remaining 100% bit-for-bit identical to `Mmap`.

use memmap2::Mmap;
use rayon::prelude::*;
use std::ffi::CString;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Mutex;

#[cfg(target_os = "macos")]
pub const DEFAULT_PLE_DIRECT_THRESHOLD_BYTES: usize = 1 << 30; // 1 GiB on macOS unified memory (`F_NOCACHE`)
#[cfg(not(target_os = "macos"))]
pub const DEFAULT_PLE_DIRECT_THRESHOLD_BYTES: usize = 0; // Keep zero-lock Mmap by default on Linux unless explicitly requested
pub const DEFAULT_PLE_CLOCK_CACHE_BYTES: usize = 128 * 1024 * 1024; // 128 MiB fixed ceiling
const CLOCK_WAYS: usize = 8;
const NUM_SHARDS: usize = 64;

struct ClockSet {
    tags: [u64; CLOCK_WAYS],
    ref_bits: u8,
    hand: u8,
}

impl ClockSet {
    #[inline]
    fn new() -> Self {
        Self {
            tags: [u64::MAX; CLOCK_WAYS],
            ref_bits: 0,
            hand: 0,
        }
    }
}

struct ClockShard {
    sets: Vec<ClockSet>,
    data: Vec<u8>,
}

pub struct PleDirectClockTable {
    fd: libc::c_int,
    row_bytes: usize,
    sets_per_shard: usize,
    cache_capacity_bytes: usize,
    direct_nocache: bool,
    shards: Vec<Mutex<ClockShard>>,
}

impl PleDirectClockTable {
    pub fn open(path: &Path, row_bytes: usize, file_len: usize, cache_budget_bytes: usize) -> io::Result<Self> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        #[allow(unused_mut)]
        let mut direct_nocache = false;
        #[cfg(target_os = "macos")]
        unsafe {
            if libc::fcntl(fd, libc::F_NOCACHE, 1) == 0 {
                direct_nocache = true;
            }
        }
        let _ = file_len;
        let min_set_bytes = CLOCK_WAYS * row_bytes;
        let target_sets = (cache_budget_bytes.max(NUM_SHARDS * min_set_bytes)) / min_set_bytes;
        let raw_sets = (target_sets / NUM_SHARDS).max(1);
        let sets_per_shard = 1usize << (usize::BITS - 1 - raw_sets.leading_zeros());
        let shard_bytes = sets_per_shard * min_set_bytes;
        let cache_capacity_bytes = shard_bytes * NUM_SHARDS;

        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            let mut sets = Vec::with_capacity(sets_per_shard);
            for _ in 0..sets_per_shard {
                sets.push(ClockSet::new());
            }
            shards.push(Mutex::new(ClockShard {
                sets,
                data: vec![0u8; shard_bytes],
            }));
        }

        Ok(Self {
            fd,
            row_bytes,
            sets_per_shard,
            cache_capacity_bytes,
            direct_nocache,
            shards,
        })
    }

    #[inline(always)]
    fn mix_row(row_idx: usize) -> u64 {
        let mut x = (row_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^ (x >> 27)
    }

    fn pread_exact(&self, row_idx: usize, dst: &mut [u8]) {
        let mut done = 0usize;
        let base_off = (row_idx * self.row_bytes) as libc::off_t;
        while done < self.row_bytes {
            let n = unsafe {
                libc::pread(
                    self.fd,
                    dst.as_mut_ptr().add(done) as *mut libc::c_void,
                    self.row_bytes - done,
                    base_off + (done as libc::off_t),
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                panic!("PLE pread failed at row {}: {}", row_idx, err);
            }
            if n == 0 {
                break;
            }
            done += n as usize;
        }
    }

    #[inline]
    pub fn read_row_into(&self, row_idx: usize, dst: &mut [u8]) {
        let h = Self::mix_row(row_idx);
        let shard_idx = (h as usize) & (NUM_SHARDS - 1);
        let set_idx = ((h >> 6) as usize) & (self.sets_per_shard - 1);
        let tag = row_idx as u64;
        let rb = self.row_bytes;

        {
            let mut sh = self.shards[shard_idx].lock().unwrap();
            let set = &mut sh.sets[set_idx];
            for w in 0..CLOCK_WAYS {
                if set.tags[w] == tag {
                    set.ref_bits |= 1u8 << w;
                    let off = (set_idx * CLOCK_WAYS + w) * rb;
                    dst.copy_from_slice(&sh.data[off..off + rb]);
                    return;
                }
            }
        }

        // Cache miss: issue pread OUTSIDE shard lock so concurrent hits never stall on NVMe!
        self.pread_exact(row_idx, dst);

        let mut sh = self.shards[shard_idx].lock().unwrap();
        for w in 0..CLOCK_WAYS {
            if sh.sets[set_idx].tags[w] == tag {
                sh.sets[set_idx].ref_bits |= 1u8 << w;
                return;
            }
        }
        let victim_way = {
            let set = &mut sh.sets[set_idx];
            let mut found = None;
            for w in 0..CLOCK_WAYS {
                if set.tags[w] == u64::MAX {
                    found = Some(w);
                    break;
                }
            }
            if let Some(w) = found {
                set.tags[w] = tag;
                set.ref_bits |= 1u8 << w;
                w
            } else {
                loop {
                    let h_way = (set.hand as usize) & (CLOCK_WAYS - 1);
                    set.hand = ((h_way + 1) & (CLOCK_WAYS - 1)) as u8;
                    if (set.ref_bits & (1u8 << h_way)) != 0 {
                        set.ref_bits &= !(1u8 << h_way);
                    } else {
                        set.tags[h_way] = tag;
                        set.ref_bits |= 1u8 << h_way;
                        break h_way;
                    }
                }
            }
        };
        let off = (set_idx * CLOCK_WAYS + victim_way) * rb;
        sh.data[off..off + rb].copy_from_slice(dst);
    }
}

impl Drop for PleDirectClockTable {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

enum PleStorage {
    Mapped(Mmap),
    DirectClock(PleDirectClockTable),
}

pub struct PleMmapTable {
    storage: PleStorage,
    num_rows: usize,
    row_bytes: usize,
}

impl PleMmapTable {
    pub fn open(path: &Path, row_bytes: usize) -> io::Result<Self> {
        Self::open_with_options(
            path,
            row_bytes,
            DEFAULT_PLE_DIRECT_THRESHOLD_BYTES,
            DEFAULT_PLE_CLOCK_CACHE_BYTES,
        )
    }

    pub fn open_with_options(
        path: &Path,
        row_bytes: usize,
        direct_threshold_bytes: usize,
        cache_budget_bytes: usize,
    ) -> io::Result<Self> {
        assert!(row_bytes > 0);
        let file = File::open(path)?;
        let file_len = file.metadata()?.len() as usize;
        assert_eq!(
            file_len % row_bytes,
            0,
            "PLE file length ({}) must be a multiple of row_bytes ({})",
            file_len,
            row_bytes
        );
        let num_rows = file_len / row_bytes;

        if direct_threshold_bytes > 0 && file_len >= direct_threshold_bytes {
            drop(file);
            let direct = PleDirectClockTable::open(path, row_bytes, file_len, cache_budget_bytes)?;
            return Ok(Self {
                storage: PleStorage::DirectClock(direct),
                num_rows,
                row_bytes,
            });
        }

        let mmap = unsafe { Mmap::map(&file)? };
        #[cfg(unix)]
        unsafe {
            let _ = libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_RANDOM,
            );
        }

        Ok(Self {
            storage: PleStorage::Mapped(mmap),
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

    #[inline]
    pub fn is_direct_cached(&self) -> bool {
        matches!(self.storage, PleStorage::DirectClock(_))
    }

    #[inline]
    pub fn direct_nocache_active(&self) -> bool {
        match &self.storage {
            PleStorage::Mapped(_) => false,
            PleStorage::DirectClock(d) => d.direct_nocache,
        }
    }

    #[inline]
    pub fn cache_capacity_bytes(&self) -> usize {
        match &self.storage {
            PleStorage::Mapped(_) => 0,
            PleStorage::DirectClock(d) => d.cache_capacity_bytes,
        }
    }

    #[inline]
    fn copy_row_into(&self, row_idx: usize, dst: &mut [u8]) {
        match &self.storage {
            PleStorage::Mapped(mmap) => {
                let off = row_idx * self.row_bytes;
                dst.copy_from_slice(&mmap[off..off + self.row_bytes]);
            }
            PleStorage::DirectClock(dc) => {
                dc.read_row_into(row_idx, dst);
            }
        }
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
                    let dst_off = h * self.row_bytes;
                    self.copy_row_into(row_idx, &mut dst_tok[dst_off..dst_off + self.row_bytes]);
                }
            });
        out
    }

    pub fn gather_rows_by_index(&self, row_indices: &[u64]) -> Vec<u8> {
        let mut out = vec![0u8; row_indices.len() * self.row_bytes];
        out.par_chunks_mut(self.row_bytes)
            .zip(row_indices.par_iter())
            .for_each(|(dst, &idx)| {
                let r = (idx as usize) % self.num_rows;
                self.copy_row_into(r, dst);
            });
        out
    }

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
        let rb = self.row_bytes;
        out_u16
            .par_chunks_mut(head_dim)
            .zip(rows.par_iter())
            .for_each(|(dst_f16, &row_idx)| {
                let mut stack_buf = [0u8; 512];
                let mut heap_buf = Vec::new();
                let rec: &[u8] = match &self.storage {
                    PleStorage::Mapped(mmap) => {
                        let off = row_idx * rb;
                        &mmap[off..off + rb]
                    }
                    PleStorage::DirectClock(dc) => {
                        if rb <= stack_buf.len() {
                            dc.read_row_into(row_idx, &mut stack_buf[..rb]);
                            &stack_buf[..rb]
                        } else {
                            heap_buf.resize(rb, 0u8);
                            dc.read_row_into(row_idx, &mut heap_buf);
                            &heap_buf[..]
                        }
                    }
                };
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
        assert!(!table.is_direct_cached());
        let out = table.gather_batch_ngram_rows(&[10, 20, 30, 40, 50], 3, 16);
        assert_eq!(out.len(), 3 * 16 * row_bytes);

        let expected_r0 = PleMmapTable::hash_ngram_row(10, 20, 30, 0, num_rows) as u8;
        assert_eq!(out[0], expected_r0);
        assert_eq!(out[row_bytes - 1], expected_r0);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_ple_direct_nocache_clock_table_matches_mmap_bit_for_bit() {
        let tmp = std::env::temp_dir().join("zeromoe_test_ple_direct_clock.bin");
        let head_dim = 64usize; // q_bytes=32, s_bytes=4 -> row_bytes=40
        let row_bytes = 40usize;
        let num_rows = 2048usize; // exceeds tiny test cache so Clock eviction runs heavily!
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            for r in 0..num_rows {
                let mut row = vec![0u8; row_bytes];
                for i in 0..32 {
                    row[i] = ((r * 13 + i * 7) & 0xFF) as u8;
                }
                // scale = 0.5 (0x3800), bias = -1.0 (0xBC00) for both 32-elem groups
                for g in 0..2 {
                    row[32 + 2 * g] = 0x00;
                    row[32 + 2 * g + 1] = 0x38;
                    row[36 + 2 * g] = 0x00;
                    row[36 + 2 * g + 1] = 0xBC;
                }
                f.write_all(&row).unwrap();
            }
            f.sync_all().unwrap();
        }

        let t_mmap = PleMmapTable::open_with_options(&tmp, row_bytes, usize::MAX, 0).unwrap();
        // Force DirectClock with a tiny 16 KB cache (< 81.9 KB file) to exercise hits, misses, & Clock evictions
        let t_direct = PleMmapTable::open_with_options(&tmp, row_bytes, 1024, 16 * 1024).unwrap();
        assert!(!t_mmap.is_direct_cached());
        assert!(t_direct.is_direct_cached());
        assert!(t_direct.cache_capacity_bytes() <= 32 * 1024);

        let seq: Vec<u32> = (0..96).map(|v| (v * 19 + 3) % 41).collect();
        assert_eq!(
            t_mmap.gather_batch_ngram_rows(&seq, 32, 8),
            t_direct.gather_batch_ngram_rows(&seq, 32, 8)
        );

        let ids: Vec<i64> = (0..64).map(|v| ((v * 11 + 5) % 29) as i64).collect();
        let mults = vec![1315423911i64, 2654435761i64, 97531i64];
        let h_vocab = vec![512i64, 512, 512, 512];
        let h_off = vec![0i64, 512, 1024, 1536];
        let (b_m, h_m) = t_mmap.gather_qwen38_q4_g32_f16(&ids, &[1, 2], 0, 2, head_dim, &mults, &h_vocab, &h_off);
        let (b_d, h_d) = t_direct.gather_qwen38_q4_g32_f16(&ids, &[1, 2], 0, 2, head_dim, &mults, &h_vocab, &h_off);
        assert_eq!(h_m, h_d);
        assert_eq!(b_m, b_d);
        // Repeat query to hit hot Clock entries
        let (b_d2, _) = t_direct.gather_qwen38_q4_g32_f16(&ids, &[1, 2], 0, 2, head_dim, &mults, &h_vocab, &h_off);
        assert_eq!(b_m, b_d2);

        let _ = std::fs::remove_file(&tmp);
    }
}
