//! Page-Aligned (`4096 B`) `F_NOCACHE` / `O_DIRECT` L2 Paged SSD Spill Store for `HybridStateCache`
//! with Coalescing Slab Extent Reuse, Bounded Disk LRU, and SIMD/Rayon `int8_rowwise` / `bf16` GDN Compression.

use rayon::prelude::*;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::OpenOptions;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

pub const PAGE_ALIGN: usize = 4096;
pub const IO_BUF_ALIGN: usize = 16384;
pub const DEFAULT_MAX_DISK_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB
const RECORD_MAGIC: [u8; 8] = *b"ZMKVSPL1";
const RECORD_HEADER_BYTES: usize = 32;

const HASH_SEED_A: u64 = 0x9E37_79B9_7F4A_7C15;
const HASH_SEED_B: u64 = 0xD1B5_4A32_D192_ED03;

#[inline(always)]
fn align_up_page(n: usize) -> Option<usize> {
    let rem = n % PAGE_ALIGN;
    if rem == 0 {
        Some(n.max(PAGE_ALIGN))
    } else {
        n.checked_add(PAGE_ALIGN - rem)
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn rolling_step_a(acc_a: u64, tok: u32, pos: usize) -> u64 {
    let mixed_tok = splitmix64((tok as u64) ^ ((pos as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
    acc_a.rotate_left(13).wrapping_mul(0x9E37_79B1_85EB_CA87) ^ mixed_tok
}

#[inline(always)]
fn rolling_step_b(acc_b: u64, tok: u32, pos: usize) -> u64 {
    let mixed_tok = splitmix64(((tok as u64) << 1) ^ ((pos as u64).wrapping_mul(0x94D0_49BB_1331_11EB)));
    acc_b.rotate_right(17).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ mixed_tok
}

#[inline(always)]
fn finalize_hash_a(acc_a: u64, len: usize) -> u64 {
    splitmix64(acc_a ^ ((len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
}

#[inline(always)]
fn finalize_hash_b(acc_b: u64, len: usize) -> u64 {
    splitmix64(acc_b ^ ((len as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)))
}

/// Deterministic 128-bit (`(primary_u64, check_u64)`) rolling token prefix hash.
#[inline]
pub fn hash_token_prefix_pair(tokens: &[u32]) -> (u64, u64) {
    let mut acc_a = HASH_SEED_A;
    let mut acc_b = HASH_SEED_B;
    for (pos, &tok) in tokens.iter().enumerate() {
        acc_a = rolling_step_a(acc_a, tok, pos);
        acc_b = rolling_step_b(acc_b, tok, pos);
    }
    (finalize_hash_a(acc_a, tokens.len()), finalize_hash_b(acc_b, tokens.len()))
}

/// Deterministic 64-bit token prefix hash matching `match_longest_prefix` prefix steps bit-for-bit.
#[inline]
pub fn hash_token_prefix(tokens: &[u32]) -> u64 {
    hash_token_prefix_pair(tokens).0
}

struct AlignedIoBuf {
    ptr: *mut u8,
    layout: Layout,
}

unsafe impl Send for AlignedIoBuf {}
unsafe impl Sync for AlignedIoBuf {}

impl AlignedIoBuf {
    fn new_zeroed(aligned_bytes: usize) -> Self {
        assert!(aligned_bytes >= PAGE_ALIGN && aligned_bytes % PAGE_ALIGN == 0);
        let layout = Layout::from_size_align(aligned_bytes, IO_BUF_ALIGN).expect("valid aligned direct-IO layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "AlignedIoBuf allocation failed");
        Self { ptr, layout }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedIoBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                dealloc(self.ptr, self.layout);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[derive(Clone, Debug)]
struct SlabEntry {
    offset: u64,
    byte_len: usize,
    aligned_len: usize,
    prefix_len: usize,
    check_hash: u64,
    last_tick: u64,
    readers: u32,
    evicted: bool,
}

struct SpillMeta {
    index: HashMap<u64, SlabEntry>,
    deferred_evicted: Vec<SlabEntry>,
    length_counts: HashMap<usize, usize>,
    free_extents: Vec<(u64, usize)>,
    used_bytes: usize,
    high_water: u64,
    max_disk_bytes: usize,
    tick: u64,
    evicted_entries: u64,
    total_bytes_written: u64,
    total_bytes_read: u64,
}

impl SpillMeta {
    fn new(max_disk_bytes: usize) -> Self {
        Self {
            index: HashMap::new(),
            deferred_evicted: Vec::new(),
            length_counts: HashMap::new(),
            free_extents: Vec::new(),
            used_bytes: 0,
            high_water: 0,
            max_disk_bytes,
            tick: 1,
            evicted_entries: 0,
            total_bytes_written: 0,
            total_bytes_read: 0,
        }
    }

    fn dec_length(&mut self, prefix_len: usize) {
        if prefix_len == 0 {
            return;
        }
        if let Some(cnt) = self.length_counts.get_mut(&prefix_len) {
            if *cnt <= 1 {
                self.length_counts.remove(&prefix_len);
            } else {
                *cnt -= 1;
            }
        }
    }

    fn inc_length(&mut self, prefix_len: usize) {
        if prefix_len == 0 {
            return;
        }
        *self.length_counts.entry(prefix_len).or_insert(0) += 1;
    }

    fn free_extent(&mut self, offset: u64, aligned_len: usize) {
        if aligned_len == 0 {
            return;
        }
        let pos = self.free_extents.partition_point(|&(off, _)| off < offset);
        self.free_extents.insert(pos, (offset, aligned_len));

        // Coalesce with right neighbor
        if pos + 1 < self.free_extents.len() {
            let (cur_off, cur_len) = self.free_extents[pos];
            let (nxt_off, nxt_len) = self.free_extents[pos + 1];
            if cur_off + (cur_len as u64) == nxt_off {
                self.free_extents[pos] = (cur_off, cur_len + nxt_len);
                self.free_extents.remove(pos + 1);
            }
        }
        // Coalesce with left neighbor
        if pos > 0 {
            let (prev_off, prev_len) = self.free_extents[pos - 1];
            let (cur_off, cur_len) = self.free_extents[pos];
            if prev_off + (prev_len as u64) == cur_off {
                self.free_extents[pos - 1] = (prev_off, prev_len + cur_len);
                self.free_extents.remove(pos);
            }
        }
        // Trim trailing free extent back into high_water
        if let Some(&(last_off, last_len)) = self.free_extents.last() {
            if last_off + (last_len as u64) == self.high_water {
                self.high_water = last_off;
                self.free_extents.pop();
            }
        }
    }

    fn try_alloc(&mut self, aligned_len: usize) -> Option<u64> {
        if self.used_bytes.saturating_add(aligned_len) > self.max_disk_bytes {
            return None;
        }
        // Best-fit search across coalesced free extents for atomic slab reuse
        let mut best_idx: Option<usize> = None;
        let mut best_len = usize::MAX;
        for (idx, &(_, ext_len)) in self.free_extents.iter().enumerate() {
            if ext_len >= aligned_len && ext_len < best_len {
                best_len = ext_len;
                best_idx = Some(idx);
                if ext_len == aligned_len {
                    break;
                }
            }
        }
        if let Some(idx) = best_idx {
            let (off, ext_len) = self.free_extents[idx];
            if ext_len == aligned_len {
                self.free_extents.remove(idx);
            } else {
                self.free_extents[idx] = (off + (aligned_len as u64), ext_len - aligned_len);
            }
            self.used_bytes += aligned_len;
            return Some(off);
        }
        if (self.high_water as usize).saturating_add(aligned_len) <= self.max_disk_bytes {
            let off = self.high_water;
            self.high_water += aligned_len as u64;
            self.used_bytes += aligned_len;
            return Some(off);
        }
        None
    }

    fn evict_one_lru(&mut self) -> bool {
        let mut victim_hash: Option<u64> = None;
        let mut oldest_tick = u64::MAX;
        for (&h, entry) in &self.index {
            if entry.readers == 0 && !entry.evicted && entry.last_tick < oldest_tick {
                oldest_tick = entry.last_tick;
                victim_hash = Some(h);
            }
        }
        let Some(vh) = victim_hash else {
            return false;
        };
        if let Some(removed) = self.index.remove(&vh) {
            self.dec_length(removed.prefix_len);
            self.used_bytes = self.used_bytes.saturating_sub(removed.aligned_len);
            self.free_extent(removed.offset, removed.aligned_len);
            self.evicted_entries += 1;
            return true;
        }
        false
    }

    fn remove_key(&mut self, prefix_hash: u64, count_as_eviction: bool) -> bool {
        if let Some(mut entry) = self.index.remove(&prefix_hash) {
            self.dec_length(entry.prefix_len);
            self.used_bytes = self.used_bytes.saturating_sub(entry.aligned_len);
            if count_as_eviction {
                self.evicted_entries += 1;
            }
            if entry.readers == 0 {
                self.free_extent(entry.offset, entry.aligned_len);
            } else {
                entry.evicted = true;
                self.deferred_evicted.push(entry);
            }
            return true;
        }
        false
    }
}

/// Page-aligned (`4096 B`) Direct-I/O L2 SSD slab store (`F_NOCACHE` on macOS, `O_DIRECT` + fallback on Linux).
pub struct PagedStateSpillStore {
    fd: libc::c_int,
    slab_path: PathBuf,
    direct_active: AtomicBool,
    meta: Mutex<SpillMeta>,
}

impl PagedStateSpillStore {
    pub fn open(cache_dir: &Path, max_disk_bytes: usize, nocache: bool) -> io::Result<Self> {
        if max_disk_bytes < PAGE_ALIGN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("max_disk_bytes ({max_disk_bytes}) must be >= {PAGE_ALIGN}"),
            ));
        }
        std::fs::create_dir_all(cache_dir)?;
        let slab_path = cache_dir.join("hybrid_state_l2.slab");
        {
            let _f = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(true)
                .open(&slab_path)?;
        }

        let c_path = CString::new(slab_path.to_string_lossy().as_bytes())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

        #[allow(unused_mut)]
        let mut direct_active = false;

        #[cfg(target_os = "linux")]
        let fd = unsafe {
            if nocache {
                let d_fd = libc::open(c_path.as_ptr(), libc::O_RDWR | libc::O_DIRECT);
                if d_fd >= 0 {
                    direct_active = true;
                    d_fd
                } else {
                    libc::open(c_path.as_ptr(), libc::O_RDWR)
                }
            } else {
                libc::open(c_path.as_ptr(), libc::O_RDWR)
            }
        };

        #[cfg(not(target_os = "linux"))]
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) };

        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        #[cfg(target_os = "macos")]
        if nocache {
            unsafe {
                if libc::fcntl(fd, libc::F_NOCACHE, 1) == 0 {
                    direct_active = true;
                }
            }
        }

        Ok(Self {
            fd,
            slab_path,
            direct_active: AtomicBool::new(direct_active),
            meta: Mutex::new(SpillMeta::new(max_disk_bytes)),
        })
    }

    #[inline]
    pub fn slab_path(&self) -> &Path {
        &self.slab_path
    }

    #[inline]
    pub fn direct_active(&self) -> bool {
        self.direct_active.load(Ordering::Relaxed)
    }

    pub fn max_disk_bytes(&self) -> usize {
        self.meta.lock().unwrap().max_disk_bytes
    }

    pub fn used_disk_bytes(&self) -> usize {
        self.meta.lock().unwrap().used_bytes
    }

    pub fn high_water_bytes(&self) -> usize {
        self.meta.lock().unwrap().high_water as usize
    }

    pub fn num_entries(&self) -> usize {
        self.meta.lock().unwrap().index.len()
    }

    pub fn free_extent_count(&self) -> usize {
        self.meta.lock().unwrap().free_extents.len()
    }

    pub fn evicted_entries(&self) -> u64 {
        self.meta.lock().unwrap().evicted_entries
    }

    pub fn total_bytes_written(&self) -> u64 {
        self.meta.lock().unwrap().total_bytes_written
    }

    pub fn total_bytes_read(&self) -> u64 {
        self.meta.lock().unwrap().total_bytes_read
    }

    #[cfg(target_os = "linux")]
    fn disable_o_direct_fallback(&self) {
        unsafe {
            let flags = libc::fcntl(self.fd, libc::F_GETFL);
            if flags >= 0 && (flags & libc::O_DIRECT) != 0 {
                let _ = libc::fcntl(self.fd, libc::F_SETFL, flags & !libc::O_DIRECT);
            }
        }
        self.direct_active.store(false, Ordering::Relaxed);
    }

    fn pwrite_aligned(&self, buf: &AlignedIoBuf, offset: u64) -> io::Result<()> {
        let slice = buf.as_slice();
        let total = slice.len();
        debug_assert_eq!(offset as usize % PAGE_ALIGN, 0);
        debug_assert_eq!(total % PAGE_ALIGN, 0);

        let mut done = 0usize;
        while done < total {
            let n = unsafe {
                libc::pwrite(
                    self.fd,
                    slice.as_ptr().add(done) as *const libc::c_void,
                    total - done,
                    (offset as libc::off_t) + (done as libc::off_t),
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                #[cfg(target_os = "linux")]
                if err.raw_os_error() == Some(libc::EINVAL) && self.direct_active.load(Ordering::Relaxed) {
                    self.disable_o_direct_fallback();
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::WriteZero, "slab pwrite returned 0 bytes"));
            }
            done += n as usize;
        }
        Ok(())
    }

    fn pread_aligned(&self, buf: &mut AlignedIoBuf, offset: u64) -> io::Result<()> {
        let slice = buf.as_mut_slice();
        let total = slice.len();
        debug_assert_eq!(offset as usize % PAGE_ALIGN, 0);
        debug_assert_eq!(total % PAGE_ALIGN, 0);

        let mut done = 0usize;
        while done < total {
            let n = unsafe {
                libc::pread(
                    self.fd,
                    slice.as_mut_ptr().add(done) as *mut libc::c_void,
                    total - done,
                    (offset as libc::off_t) + (done as libc::off_t),
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                #[cfg(target_os = "linux")]
                if err.raw_os_error() == Some(libc::EINVAL) && self.direct_active.load(Ordering::Relaxed) {
                    self.disable_o_direct_fallback();
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "slab pread reached unexpected EOF",
                ));
            }
            done += n as usize;
        }
        Ok(())
    }

    fn put_internal(&self, prefix_hash: u64, check_hash: u64, prefix_len: usize, payload: &[u8]) -> io::Result<bool> {
        let raw_total = RECORD_HEADER_BYTES
            .checked_add(payload.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "payload size overflow"))?;
        let aligned_len = align_up_page(raw_total)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "aligned payload size overflow"))?;

        let offset = {
            let mut meta = self.meta.lock().unwrap();
            if aligned_len > meta.max_disk_bytes {
                return Ok(false);
            }
            meta.remove_key(prefix_hash, false);
            loop {
                if let Some(off) = meta.try_alloc(aligned_len) {
                    break off;
                }
                if !meta.evict_one_lru() {
                    return Ok(false);
                }
            }
        };

        let mut io_buf = AlignedIoBuf::new_zeroed(aligned_len);
        {
            let dst = io_buf.as_mut_slice();
            dst[0..8].copy_from_slice(&RECORD_MAGIC);
            dst[8..16].copy_from_slice(&prefix_hash.to_le_bytes());
            dst[16..24].copy_from_slice(&check_hash.to_le_bytes());
            dst[24..32].copy_from_slice(&(payload.len() as u64).to_le_bytes());
            dst[RECORD_HEADER_BYTES..RECORD_HEADER_BYTES + payload.len()].copy_from_slice(payload);
        }

        if let Err(e) = self.pwrite_aligned(&io_buf, offset) {
            let mut meta = self.meta.lock().unwrap();
            meta.used_bytes = meta.used_bytes.saturating_sub(aligned_len);
            meta.free_extent(offset, aligned_len);
            return Err(e);
        }

        let mut meta = self.meta.lock().unwrap();
        meta.tick += 1;
        let cur_tick = meta.tick;
        // Handle concurrent overwrite of the exact same prefix_hash cleanly
        meta.remove_key(prefix_hash, false);
        meta.inc_length(prefix_len);
        meta.total_bytes_written += aligned_len as u64;
        meta.index.insert(
            prefix_hash,
            SlabEntry {
                offset,
                byte_len: payload.len(),
                aligned_len,
                prefix_len,
                check_hash,
                last_tick: cur_tick,
                readers: 0,
                evicted: false,
            },
        );
        Ok(true)
    }

    pub fn put(&self, prefix_hash: u64, payload: &[u8]) -> io::Result<bool> {
        self.put_internal(prefix_hash, splitmix64(prefix_hash), 0, payload)
    }

    pub fn put_prefix(&self, tokens: &[u32], payload: &[u8]) -> io::Result<(bool, u64)> {
        let (h_a, h_b) = hash_token_prefix_pair(tokens);
        let ok = self.put_internal(h_a, h_b, tokens.len(), payload)?;
        Ok((ok, h_a))
    }

    fn begin_read(&self, prefix_hash: u64) -> Option<(u64, usize, usize, u64)> {
        let mut meta = self.meta.lock().unwrap();
        meta.tick += 1;
        let tick = meta.tick;
        let entry = meta.index.get_mut(&prefix_hash)?;
        entry.last_tick = tick;
        entry.readers += 1;
        Some((entry.offset, entry.byte_len, entry.aligned_len, entry.check_hash))
    }

    fn finish_read(&self, prefix_hash: u64, offset: u64, aligned_len: usize, read_ok: bool) {
        let mut meta = self.meta.lock().unwrap();
        let mut decremented = false;
        if let Some(entry) = meta.index.get_mut(&prefix_hash) {
            if entry.offset == offset {
                entry.readers = entry.readers.saturating_sub(1);
                decremented = true;
            }
        }
        if !decremented {
            if let Some(pos) = meta.deferred_evicted.iter().position(|e| e.offset == offset) {
                meta.deferred_evicted[pos].readers = meta.deferred_evicted[pos].readers.saturating_sub(1);
                if meta.deferred_evicted[pos].readers == 0 {
                    let done_entry = meta.deferred_evicted.swap_remove(pos);
                    meta.free_extent(done_entry.offset, done_entry.aligned_len);
                }
            }
        }
        if read_ok {
            meta.total_bytes_read += aligned_len as u64;
        }
    }

    pub fn get(&self, prefix_hash: u64) -> io::Result<Option<Vec<u8>>> {
        let Some((offset, byte_len, aligned_len, expected_check)) = self.begin_read(prefix_hash) else {
            return Ok(None);
        };

        let mut io_buf = AlignedIoBuf::new_zeroed(aligned_len);
        let read_res = self.pread_aligned(&mut io_buf, offset);
        self.finish_read(prefix_hash, offset, aligned_len, read_res.is_ok());

        read_res?;
        let raw = io_buf.as_slice();
        if raw[0..8] != RECORD_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted slab record magic",
            ));
        }
        let rec_hash = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let rec_check = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let rec_len = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
        if rec_hash != prefix_hash || rec_check != expected_check || rec_len != byte_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "slab record header hash/length mismatch",
            ));
        }
        Ok(Some(raw[RECORD_HEADER_BYTES..RECORD_HEADER_BYTES + byte_len].to_vec()))
    }

    pub fn contains(&self, prefix_hash: u64) -> bool {
        self.meta.lock().unwrap().index.contains_key(&prefix_hash)
    }

    pub fn touch(&self, prefix_hash: u64) -> bool {
        let mut meta = self.meta.lock().unwrap();
        meta.tick += 1;
        let tick = meta.tick;
        if let Some(entry) = meta.index.get_mut(&prefix_hash) {
            entry.last_tick = tick;
            true
        } else {
            false
        }
    }

    pub fn remove(&self, prefix_hash: u64) -> bool {
        self.meta.lock().unwrap().remove_key(prefix_hash, false)
    }

    pub fn entry_info(&self, prefix_hash: u64) -> Option<(u64, usize, usize)> {
        let meta = self.meta.lock().unwrap();
        meta.index
            .get(&prefix_hash)
            .map(|e| (e.offset, e.byte_len, e.aligned_len))
    }

    /// Single-pass `O(N)` rolling prefix lookup finding the deepest stored token prefix `<= query_tokens.len()`.
    pub fn match_longest_prefix(&self, query_tokens: &[u32]) -> Option<(usize, u64)> {
        if query_tokens.is_empty() {
            return None;
        }
        let meta = self.meta.lock().unwrap();
        if meta.index.is_empty() || meta.length_counts.is_empty() {
            return None;
        }
        let mut acc_a = HASH_SEED_A;
        let mut acc_b = HASH_SEED_B;
        let mut best: Option<(usize, u64)> = None;
        for (pos, &tok) in query_tokens.iter().enumerate() {
            acc_a = rolling_step_a(acc_a, tok, pos);
            acc_b = rolling_step_b(acc_b, tok, pos);
            let cur_len = pos + 1;
            if meta.length_counts.contains_key(&cur_len) {
                let h_a = finalize_hash_a(acc_a, cur_len);
                if let Some(entry) = meta.index.get(&h_a) {
                    if !entry.evicted && entry.prefix_len == cur_len && entry.check_hash == finalize_hash_b(acc_b, cur_len)
                    {
                        best = Some((cur_len, h_a));
                    }
                }
            }
        }
        best
    }

    pub fn clear(&self) -> io::Result<()> {
        let mut meta = self.meta.lock().unwrap();
        meta.index.clear();
        meta.deferred_evicted.clear();
        meta.length_counts.clear();
        meta.free_extents.clear();
        meta.used_bytes = 0;
        meta.high_water = 0;
        unsafe {
            if libc::ftruncate(self.fd, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

impl Drop for PagedStateSpillStore {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

// ============================================================================
// Fast SIMD / Rayon Symmetric `int8_rowwise` & `bf16` GDN State Compression
// ============================================================================

#[inline]
fn quantize_row_int8_scalar(row: &[f32], dst_q: &mut [u8]) -> f32 {
    let mut min_v = 0.0f32;
    let mut max_v = 0.0f32;
    for &v in row {
        if !v.is_finite() {
            dst_q.fill(0);
            return 0.0;
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let scale = (max_v / 127.0f32).max((-min_v) / 128.0f32);
    if !scale.is_finite() || scale == 0.0 {
        dst_q.fill(0);
        return 0.0;
    }
    let inv_scale = 1.0f32 / scale;
    for (q_out, &v) in dst_q.iter_mut().zip(row.iter()) {
        let q = (v * inv_scale).round_ties_even().clamp(-128.0, 127.0) as i8;
        *q_out = q as u8;
    }
    scale
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn quantize_row_int8_neon(row: &[f32], dst_q: &mut [u8]) -> f32 {
    use std::arch::aarch64::*;
    let n = row.len();
    let mut i = 0usize;
    let mut vmin0 = vdupq_n_f32(0.0);
    let mut vmin1 = vdupq_n_f32(0.0);
    let mut vmax0 = vdupq_n_f32(0.0);
    let mut vmax1 = vdupq_n_f32(0.0);

    while i + 8 <= n {
        let v0 = vld1q_f32(row.as_ptr().add(i));
        let v1 = vld1q_f32(row.as_ptr().add(i + 4));
        vmin0 = vminq_f32(vmin0, v0);
        vmin1 = vminq_f32(vmin1, v1);
        vmax0 = vmaxq_f32(vmax0, v0);
        vmax1 = vmaxq_f32(vmax1, v1);
        i += 8;
    }
    let mut min_v = vminvq_f32(vminq_f32(vmin0, vmin1));
    let mut max_v = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    while i < n {
        let v = *row.get_unchecked(i);
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }
    if !min_v.is_finite() || !max_v.is_finite() || row.iter().any(|x| !x.is_finite()) {
        dst_q.fill(0);
        return 0.0;
    }
    let scale = (max_v / 127.0f32).max((-min_v) / 128.0f32);
    if !scale.is_finite() || scale == 0.0 {
        dst_q.fill(0);
        return 0.0;
    }

    let inv_scale = 1.0f32 / scale;
    let vmin_i32 = vdupq_n_s32(-128);
    let vmax_i32 = vdupq_n_s32(127);

    let mut j = 0usize;
    while j + 16 <= n {
        let f0 = vmulq_n_f32(vld1q_f32(row.as_ptr().add(j)), inv_scale);
        let f1 = vmulq_n_f32(vld1q_f32(row.as_ptr().add(j + 4)), inv_scale);
        let f2 = vmulq_n_f32(vld1q_f32(row.as_ptr().add(j + 8)), inv_scale);
        let f3 = vmulq_n_f32(vld1q_f32(row.as_ptr().add(j + 12)), inv_scale);

        let i0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(f0), vmin_i32), vmax_i32);
        let i1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(f1), vmin_i32), vmax_i32);
        let i2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(f2), vmin_i32), vmax_i32);
        let i3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(f3), vmin_i32), vmax_i32);

        let s16_lo = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        let s16_hi = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        let s8 = vcombine_s8(vqmovn_s16(s16_lo), vqmovn_s16(s16_hi));
        vst1q_s8(dst_q.as_mut_ptr().add(j) as *mut i8, s8);
        j += 16;
    }
    while j < n {
        let q = (*row.get_unchecked(j) * inv_scale)
            .round_ties_even()
            .clamp(-128.0, 127.0) as i8;
        *dst_q.get_unchecked_mut(j) = q as u8;
        j += 1;
    }
    scale
}

#[inline]
fn quantize_one_row(row: &[f32], dst_q: &mut [u8]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if row.len() >= 16 {
            return unsafe { quantize_row_int8_neon(row, dst_q) };
        }
    }
    quantize_row_int8_scalar(row, dst_q)
}

#[inline]
fn dequantize_row_int8_scalar(src_q: &[u8], scale: f32, dst_f32: &mut [f32]) {
    if scale == 0.0 {
        dst_f32.fill(0.0);
        return;
    }
    for (out, &qb) in dst_f32.iter_mut().zip(src_q.iter()) {
        *out = ((qb as i8) as f32) * scale;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dequantize_row_int8_neon(src_q: &[u8], scale: f32, dst_f32: &mut [f32]) {
    use std::arch::aarch64::*;
    if scale == 0.0 {
        dst_f32.fill(0.0);
        return;
    }
    let n = src_q.len();
    let mut j = 0usize;
    while j + 16 <= n {
        let q8 = vld1q_s8(src_q.as_ptr().add(j) as *const i8);
        let lo16 = vmovl_s8(vget_low_s8(q8));
        let hi16 = vmovl_s8(vget_high_s8(q8));

        let f0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), scale);
        let f1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), scale);
        let f2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), scale);
        let f3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), scale);

        vst1q_f32(dst_f32.as_mut_ptr().add(j), f0);
        vst1q_f32(dst_f32.as_mut_ptr().add(j + 4), f1);
        vst1q_f32(dst_f32.as_mut_ptr().add(j + 8), f2);
        vst1q_f32(dst_f32.as_mut_ptr().add(j + 12), f3);
        j += 16;
    }
    while j < n {
        *dst_f32.get_unchecked_mut(j) = ((*src_q.get_unchecked(j) as i8) as f32) * scale;
        j += 1;
    }
}

#[inline]
fn dequantize_one_row(src_q: &[u8], scale: f32, dst_f32: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        if src_q.len() >= 16 {
            unsafe { dequantize_row_int8_neon(src_q, scale, dst_f32) };
            return;
        }
    }
    dequantize_row_int8_scalar(src_q, scale, dst_f32);
}

/// Symmetric per-row `int8` quantization (`q in [-127, 127]`, 1 `fp32` scale per row).
/// Shrinks `72 MiB` FP32 30-layer GDN recurrent state -> `18 MiB` `int8` + `fp32` row scales.
pub fn quantize_int8_rowwise_f32(src: &[f32], num_rows: usize, row_dim: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(row_dim > 0, "row_dim must be > 0");
    assert_eq!(src.len(), num_rows * row_dim, "src length mismatch");
    if num_rows == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut q_out = vec![0u8; num_rows * row_dim];
    let mut scales = vec![0.0f32; num_rows];

    if src.len() >= 32_768 && num_rows >= 32 {
        let batch_rows = (4096 / row_dim).max(16);
        src.par_chunks(batch_rows * row_dim)
            .zip(q_out.par_chunks_mut(batch_rows * row_dim))
            .zip(scales.par_chunks_mut(batch_rows))
            .for_each(|((s_chunk, q_chunk), sc_chunk)| {
                for ((row, q_row), sc_dst) in s_chunk
                    .chunks_exact(row_dim)
                    .zip(q_chunk.chunks_exact_mut(row_dim))
                    .zip(sc_chunk.iter_mut())
                {
                    *sc_dst = quantize_one_row(row, q_row);
                }
            });
    } else {
        for ((row, q_row), sc_dst) in src
            .chunks_exact(row_dim)
            .zip(q_out.chunks_exact_mut(row_dim))
            .zip(scales.iter_mut())
        {
            *sc_dst = quantize_one_row(row, q_row);
        }
    }
    (q_out, scales)
}

/// Dequantize symmetric `int8_rowwise` buffer + `fp32` scales back to `Vec<f32>`.
pub fn dequantize_int8_rowwise_f32(q_bytes: &[u8], scales: &[f32], num_rows: usize, row_dim: usize) -> Vec<f32> {
    assert!(row_dim > 0, "row_dim must be > 0");
    assert_eq!(q_bytes.len(), num_rows * row_dim, "q_bytes length mismatch");
    assert_eq!(scales.len(), num_rows, "scales length mismatch");
    if num_rows == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f32; num_rows * row_dim];

    if out.len() >= 32_768 && num_rows >= 32 {
        let batch_rows = (4096 / row_dim).max(16);
        q_bytes
            .par_chunks(batch_rows * row_dim)
            .zip(scales.par_chunks(batch_rows))
            .zip(out.par_chunks_mut(batch_rows * row_dim))
            .for_each(|((q_chunk, sc_chunk), out_chunk)| {
                for ((q_row, &sc), dst_row) in q_chunk
                    .chunks_exact(row_dim)
                    .zip(sc_chunk.iter())
                    .zip(out_chunk.chunks_exact_mut(row_dim))
                {
                    dequantize_one_row(q_row, sc, dst_row);
                }
            });
    } else {
        for ((q_row, &sc), dst_row) in q_bytes
            .chunks_exact(row_dim)
            .zip(scales.iter())
            .zip(out.chunks_exact_mut(row_dim))
        {
            dequantize_one_row(q_row, sc, dst_row);
        }
    }
    out
}

#[inline(always)]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        ((bits >> 16) as u16) | 0x0040 // preserve quiet NaN
    } else {
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
    }
}

#[inline(always)]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// IEEE-754 round-to-nearest-even `f32 -> bf16` compression (`2x` shrinkage).
pub fn compress_f32_to_bf16(src: &[f32]) -> Vec<u16> {
    let mut out = vec![0u16; src.len()];
    if src.len() >= 65_536 {
        src.par_chunks(8192)
            .zip(out.par_chunks_mut(8192))
            .for_each(|(s, d)| {
                for (dst, &v) in d.iter_mut().zip(s.iter()) {
                    *dst = f32_to_bf16_bits(v);
                }
            });
    } else {
        for (dst, &v) in out.iter_mut().zip(src.iter()) {
            *dst = f32_to_bf16_bits(v);
        }
    }
    out
}

/// Zero-loss `bf16 -> f32` decompression.
pub fn decompress_bf16_to_f32(src: &[u16]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    if src.len() >= 65_536 {
        src.par_chunks(8192)
            .zip(out.par_chunks_mut(8192))
            .for_each(|(s, d)| {
                for (dst, &b) in d.iter_mut().zip(s.iter()) {
                    *dst = bf16_bits_to_f32(b);
                }
            });
    } else {
        for (dst, &b) in out.iter_mut().zip(src.iter()) {
            *dst = bf16_bits_to_f32(b);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rolling_prefix_hash_matches_longest_prefix_scan() {
        let dir = std::env::temp_dir().join("zeromoe_kv_spill_rust_test_hash");
        let _ = std::fs::remove_dir_all(&dir);
        let store = PagedStateSpillStore::open(&dir, 256 * 1024, true).unwrap();

        let toks: Vec<u32> = (0..192).map(|i| i * 7 + 3).collect();
        let (ok64, h64) = store.put_prefix(&toks[..64], b"snap64").unwrap();
        let (ok128, h128) = store.put_prefix(&toks[..128], b"snap128").unwrap();
        assert!(ok64 && ok128);
        assert_eq!(h64, hash_token_prefix(&toks[..64]));
        assert_eq!(h128, hash_token_prefix(&toks[..128]));

        assert_eq!(store.match_longest_prefix(&toks[..80]), Some((64, h64)));
        assert_eq!(store.match_longest_prefix(&toks), Some((128, h128)));
        assert_eq!(store.get(h128).unwrap().as_deref(), Some(&b"snap128"[..]));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_slab_lru_eviction_and_coalesced_extent_reuse() {
        let dir = std::env::temp_dir().join("zeromoe_kv_spill_rust_test_lru");
        let _ = std::fs::remove_dir_all(&dir);
        let cap = 32 * 1024; // 8 pages of 4096 B
        let store = PagedStateSpillStore::open(&dir, cap, true).unwrap();

        let a = vec![0x11u8; 10_000]; // 32 + 10000 -> 12288 B (3 pages)
        let b = vec![0x22u8; 10_000]; // 3 pages
        let c = vec![0x33u8; 20_000]; // 32 + 20000 -> 20480 B (5 pages -> requires evicting BOTH a and b if fragmented or at least 1 + tail!)

        assert!(store.put(1, &a).unwrap());
        assert!(store.put(2, &b).unwrap());
        // Touch 1 so 2 is older, though 3 + 5 = 8 pages fits once 2 (3 pages) is evicted + 2 tail pages coalesced!
        assert_eq!(store.get(1).unwrap().unwrap(), a);
        assert!(store.put(3, &c).unwrap());

        assert!(store.contains(1));
        assert!(!store.contains(2));
        assert!(store.contains(3));
        assert!(store.used_disk_bytes() <= cap);
        assert!(store.high_water_bytes() <= cap);
        assert_eq!(store.get(3).unwrap().unwrap(), c);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_int8_rowwise_and_bf16_roundtrip_accuracy() {
        let num_rows = 64usize;
        let row_dim = 131usize; // non-multiple of 16 to test both SIMD vector loop & scalar tail!
        let mut src = vec![0.0f32; num_rows * row_dim];
        for (idx, v) in src.iter_mut().enumerate() {
            if idx / row_dim == 5 {
                *v = 0.0;
            } else {
                *v = (((idx * 37) % 1009) as f32 - 504.0) * 0.0031;
            }
        }
        let (q, sc) = quantize_int8_rowwise_f32(&src, num_rows, row_dim);
        let rec = dequantize_int8_rowwise_f32(&q, &sc, num_rows, row_dim);
        let min_v = src.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let max_err = src
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err / (max_v - min_v) < 2e-3);
        assert!(rec[5 * row_dim..6 * row_dim].iter().all(|&x| x == 0.0));

        let bf = compress_f32_to_bf16(&src);
        let bf_rec = decompress_bf16_to_f32(&bf);
        for (&orig, (&bits, &got)) in src.iter().zip(bf.iter().zip(bf_rec.iter())) {
            assert_eq!(bits, half::bf16::from_f32(orig).to_bits());
            assert!((orig - got).abs() <= orig.abs() * 4e-3 + 1e-7);
        }
    }

    #[test]
    fn test_interleaved_read_and_overwrite_put_frees_deferred_extent() {
        let dir = std::env::temp_dir().join("zeromoe_kv_spill_rust_test_deferred_overwrite");
        let _ = std::fs::remove_dir_all(&dir);
        let cap = 2 * PAGE_ALIGN; // exactly 2 pages: fits old (1 page) + new (1 page) concurrently
        let store = PagedStateSpillStore::open(&dir, cap, true).unwrap();

        let h = 42u64;
        let old_payload = vec![0xAAu8; 512];
        let new_payload = vec![0xBBu8; 512];
        assert!(store.put(h, &old_payload).unwrap());
        assert_eq!(store.high_water_bytes(), PAGE_ALIGN);

        // Simulate Thread A entering get(h) and holding reader pin during pread_aligned
        let (old_offset, _, old_aligned_len, _) = store.begin_read(h).unwrap();
        assert_eq!(old_offset, 0);

        // Simulate Thread B overwriting the exact same prefix_hash while Thread A reads old_offset
        assert!(store.put(h, &new_payload).unwrap());
        assert_eq!(store.used_disk_bytes(), PAGE_ALIGN);
        assert_eq!(store.high_water_bytes(), 2 * PAGE_ALIGN);
        assert_eq!(store.meta.lock().unwrap().deferred_evicted.len(), 1);

        // Thread A completes pread_aligned and releases its reader pin
        let mut io_buf = AlignedIoBuf::new_zeroed(old_aligned_len);
        store.pread_aligned(&mut io_buf, old_offset).unwrap();
        store.finish_read(h, old_offset, old_aligned_len, true);

        // Old deferred extent must be freed with 0 leaked bytes, allowing subsequent full-cap reuse
        assert!(
            store.meta.lock().unwrap().deferred_evicted.is_empty(),
            "deferred_evicted leaked old extent after overwrite put"
        );
        assert_eq!(store.free_extent_count(), 1);
        assert_eq!(store.used_disk_bytes(), PAGE_ALIGN);

        // Verify another 1-page entry fits into the reclaimed offset 0 without exceeding cap
        let other_payload = vec![0xCCu8; 512];
        assert!(store.put(99u64, &other_payload).unwrap());
        assert_eq!(store.entry_info(99u64).unwrap().0, 0);
        assert_eq!(store.used_disk_bytes(), 2 * PAGE_ALIGN);
        assert_eq!(store.high_water_bytes(), 2 * PAGE_ALIGN);
        assert_eq!(store.get(h).unwrap().unwrap(), new_payload);
        assert_eq!(store.get(99u64).unwrap().unwrap(), other_payload);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
