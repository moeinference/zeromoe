//! Zero-VRAM Reader for `Qwen4` (`20B`) & `Qwen3.8-Flash-Next` (`51B`) PLE / Engram Tables.
//!
//! Automatically switches large (`>= 1 GiB`, e.g. `30-32 GB`) `ple_ngram.bin` tables to a bounded
//! Direct-I/O (`F_NOCACHE` on macOS, `O_DIRECT` + 4096 B sector-aligned `pread` with transparent
//! `tmpfs`/`overlayfs` fallback on Linux) 8-way Set-Associative Clock Cache + async background
//! draft-time prefetcher, preventing unified/host page-cache eviction of resident MoE weights
//! while remaining 100% bit-for-bit identical to `Mmap`.

use memmap2::Mmap;
use rayon::prelude::*;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::RefCell;
use std::ffi::CString;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub const DEFAULT_PLE_DIRECT_THRESHOLD_BYTES: usize = 1 << 30; // 1 GiB on macOS (`F_NOCACHE`) & Linux (`O_DIRECT`)
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub const DEFAULT_PLE_DIRECT_THRESHOLD_BYTES: usize = 0;
pub const DEFAULT_PLE_CLOCK_CACHE_BYTES: usize = 128 * 1024 * 1024; // 128 MiB fixed ceiling

const DIRECT_PAGE_ALIGN: usize = 4096;
const CLOCK_WAYS: usize = 8;
const MAX_SHARDS: usize = 64;
const PREFETCH_QUEUE_CAP: usize = 64;

struct AlignedDirectBuf {
    ptr: *mut u8,
    layout: Option<Layout>,
    cap: usize,
}

impl AlignedDirectBuf {
    const fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            layout: None,
            cap: 0,
        }
    }

    fn ensure_cap(&mut self, min_bytes: usize) -> &mut [u8] {
        let aligned = ((min_bytes.max(DIRECT_PAGE_ALIGN) + DIRECT_PAGE_ALIGN - 1) / DIRECT_PAGE_ALIGN)
            * DIRECT_PAGE_ALIGN;
        if aligned > self.cap {
            if let Some(old_layout) = self.layout.take() {
                if !self.ptr.is_null() {
                    unsafe {
                        dealloc(self.ptr, old_layout);
                    }
                    self.ptr = std::ptr::null_mut();
                }
            }
            let layout = Layout::from_size_align(aligned, DIRECT_PAGE_ALIGN)
                .expect("valid 4096B-aligned O_DIRECT scratch layout");
            let ptr = unsafe { alloc_zeroed(layout) };
            assert!(!ptr.is_null(), "AlignedDirectBuf allocation failed");
            self.ptr = ptr;
            self.layout = Some(layout);
            self.cap = aligned;
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, aligned) }
    }
}

impl Drop for AlignedDirectBuf {
    fn drop(&mut self) {
        if let Some(layout) = self.layout.take() {
            if !self.ptr.is_null() {
                unsafe {
                    dealloc(self.ptr, layout);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }
}

thread_local! {
    static TLS_DIRECT_BUF: RefCell<AlignedDirectBuf> = const { RefCell::new(AlignedDirectBuf::empty()) };
}

fn pread_standard_fd(fd: libc::c_int, byte_off: usize, dst: &mut [u8]) -> io::Result<()> {
    let mut done = 0usize;
    let want = dst.len();
    let base_off = byte_off as libc::off_t;
    while done < want {
        let n = unsafe {
            libc::pread(
                fd,
                dst.as_mut_ptr().add(done) as *mut libc::c_void,
                want - done,
                base_off + (done as libc::off_t),
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            break;
        }
        done += n as usize;
    }
    if done < want {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("short standard PLE pread at offset {}: got {} of {}", byte_off, done, want),
        ));
    }
    Ok(())
}

/// Read an arbitrary `(byte_off, dst.len())` span using 4096 B-aligned buffer, offset, and length
/// as required by Linux `O_DIRECT`, falling back transparently to `fallback_fd` if the filesystem
/// (`tmpfs` / `overlayfs` / unaligned EOF sector) rejects `O_DIRECT`.
fn pread_sector_aligned_with_fallback(
    direct_fd: libc::c_int,
    fallback_fd: libc::c_int,
    byte_off: usize,
    dst: &mut [u8],
) -> io::Result<()> {
    let want = dst.len();
    if want == 0 {
        return Ok(());
    }
    let aligned_off = byte_off & !(DIRECT_PAGE_ALIGN - 1);
    let in_page_off = byte_off - aligned_off;
    let needed = in_page_off + want;
    let aligned_len = ((needed + DIRECT_PAGE_ALIGN - 1) / DIRECT_PAGE_ALIGN) * DIRECT_PAGE_ALIGN;

    let res = TLS_DIRECT_BUF.with(|cell| -> Result<bool, io::Error> {
        let mut guard = cell.borrow_mut();
        let buf = guard.ensure_cap(aligned_len);
        let mut done = 0usize;
        while done < aligned_len {
            if (done & (DIRECT_PAGE_ALIGN - 1)) != 0 {
                break;
            }
            let n = unsafe {
                libc::pread(
                    direct_fd,
                    buf.as_mut_ptr().add(done) as *mut libc::c_void,
                    aligned_len - done,
                    (aligned_off + done) as libc::off_t,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                if fallback_fd >= 0 {
                    return Ok(false);
                }
                return Err(err);
            }
            if n == 0 {
                break;
            }
            done += n as usize;
            if done >= needed {
                break;
            }
        }
        if done >= needed {
            dst.copy_from_slice(&buf[in_page_off..in_page_off + want]);
            Ok(true)
        } else if fallback_fd >= 0 {
            Ok(false)
        } else {
            Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "short aligned PLE pread at offset {}: got {} of {} aligned bytes",
                    byte_off, done, needed
                ),
            ))
        }
    })?;

    if res {
        Ok(())
    } else {
        pread_standard_fd(fallback_fd, byte_off, dst)
    }
}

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

struct PleDirectClockCore {
    fd: libc::c_int,
    fallback_fd: libc::c_int,
    num_rows: usize,
    row_bytes: usize,
    num_shards: usize,
    shard_shift: u32,
    sets_per_shard: usize,
    cache_capacity_bytes: usize,
    direct_nocache: bool,
    use_sector_aligned_pread: bool,
    resident_rows: AtomicUsize,
    shards: Vec<Mutex<ClockShard>>,
    inflight_jobs: AtomicUsize,
    done_notify: (Mutex<()>, Condvar),
}

impl PleDirectClockCore {
    #[inline(always)]
    fn mix_row(row_idx: usize) -> u64 {
        let mut x = (row_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^ (x >> 27)
    }

    fn pread_exact(&self, row_idx: usize, dst: &mut [u8]) {
        let byte_off = row_idx * self.row_bytes;
        let res = if self.use_sector_aligned_pread {
            pread_sector_aligned_with_fallback(self.fd, self.fallback_fd, byte_off, dst)
        } else {
            pread_standard_fd(self.fd, byte_off, dst)
        };
        if let Err(err) = res {
            panic!("PLE pread failed at row {}: {}", row_idx, err);
        }
    }

    fn insert_loaded_row(&self, shard_idx: usize, set_idx: usize, tag: u64, src: &[u8]) {
        let rb = self.row_bytes;
        let mut sh = self.shards[shard_idx].lock().unwrap();
        for w in 0..CLOCK_WAYS {
            if sh.sets[set_idx].tags[w] == tag {
                sh.sets[set_idx].ref_bits |= 1u8 << w;
                return;
            }
        }
        let mut added_new = false;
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
                added_new = true;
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
        if added_new {
            self.resident_rows.fetch_add(1, Ordering::Relaxed);
        }
        let off = (set_idx * CLOCK_WAYS + victim_way) * rb;
        sh.data[off..off + rb].copy_from_slice(src);
    }

    #[inline]
    fn read_row_into(&self, row_idx: usize, dst: &mut [u8]) {
        let h = Self::mix_row(row_idx);
        let shard_idx = (h as usize) & (self.num_shards - 1);
        let set_idx = ((h >> self.shard_shift) as usize) & (self.sets_per_shard - 1);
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
        self.insert_loaded_row(shard_idx, set_idx, tag, dst);
    }

    fn warm_rows(&self, row_ids: &[u64]) {
        if self.num_rows == 0 || row_ids.is_empty() {
            return;
        }
        let rb = self.row_bytes;
        let mut scratch = vec![0u8; rb];
        for &raw_id in row_ids {
            let row_idx = (raw_id as usize) % self.num_rows;
            let h = Self::mix_row(row_idx);
            let shard_idx = (h as usize) & (self.num_shards - 1);
            let set_idx = ((h >> self.shard_shift) as usize) & (self.sets_per_shard - 1);
            let tag = row_idx as u64;

            let already_resident = {
                let mut sh = self.shards[shard_idx].lock().unwrap();
                let set = &mut sh.sets[set_idx];
                let mut hit = false;
                for w in 0..CLOCK_WAYS {
                    if set.tags[w] == tag {
                        set.ref_bits |= 1u8 << w;
                        hit = true;
                        break;
                    }
                }
                hit
            };
            if already_resident {
                continue;
            }
            self.pread_exact(row_idx, &mut scratch);
            self.insert_loaded_row(shard_idx, set_idx, tag, &scratch);
        }
    }
}

impl Drop for PleDirectClockCore {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
        if self.fallback_fd >= 0 {
            unsafe {
                libc::close(self.fallback_fd);
            }
            self.fallback_fd = -1;
        }
    }
}

pub struct PleDirectClockTable {
    core: Arc<PleDirectClockCore>,
    tx: Option<SyncSender<Vec<u64>>>,
    worker: Option<JoinHandle<()>>,
}

impl PleDirectClockTable {
    pub fn open(path: &Path, row_bytes: usize, file_len: usize, cache_budget_bytes: usize) -> io::Result<Self> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

        #[allow(unused_mut)]
        let mut direct_nocache = false;
        #[allow(unused_mut)]
        let mut use_sector_aligned_pread = false;
        #[allow(unused_mut)]
        let mut fallback_fd: libc::c_int = -1;

        #[cfg(target_os = "linux")]
        let fd = unsafe {
            let std_fd = libc::open(c_path.as_ptr(), libc::O_RDONLY);
            if std_fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let d_fd = libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_DIRECT);
            if d_fd >= 0 {
                direct_nocache = true;
                use_sector_aligned_pread = true;
                fallback_fd = std_fd;
                d_fd
            } else {
                std_fd
            }
        };

        #[cfg(not(target_os = "linux"))]
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };

        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        #[cfg(target_os = "macos")]
        unsafe {
            if libc::fcntl(fd, libc::F_NOCACHE, 1) == 0 {
                direct_nocache = true;
            }
        }

        let num_rows = file_len / row_bytes;
        let min_set_bytes = CLOCK_WAYS * row_bytes;
        let max_total_sets = (cache_budget_bytes.max(min_set_bytes)) / min_set_bytes;
        let capped_shards = max_total_sets.min(MAX_SHARDS).max(1);
        let num_shards = 1usize << (usize::BITS - 1 - capped_shards.leading_zeros());
        let shard_shift = num_shards.trailing_zeros();
        let raw_sets = (max_total_sets / num_shards).max(1);
        let sets_per_shard = 1usize << (usize::BITS - 1 - raw_sets.leading_zeros());
        let shard_bytes = sets_per_shard * min_set_bytes;
        let cache_capacity_bytes = shard_bytes * num_shards;

        let mut shards = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            let mut sets = Vec::with_capacity(sets_per_shard);
            for _ in 0..sets_per_shard {
                sets.push(ClockSet::new());
            }
            shards.push(Mutex::new(ClockShard {
                sets,
                data: vec![0u8; shard_bytes],
            }));
        }

        let core = Arc::new(PleDirectClockCore {
            fd,
            fallback_fd,
            num_rows,
            row_bytes,
            num_shards,
            shard_shift,
            sets_per_shard,
            cache_capacity_bytes,
            direct_nocache,
            use_sector_aligned_pread,
            resident_rows: AtomicUsize::new(0),
            shards,
            inflight_jobs: AtomicUsize::new(0),
            done_notify: (Mutex::new(()), Condvar::new()),
        });

        let (tx, rx) = sync_channel::<Vec<u64>>(PREFETCH_QUEUE_CAP);
        let core_worker = Arc::clone(&core);
        let worker = thread::Builder::new()
            .name("zmoe-ple-pf".to_string())
            .spawn(move || {
                while let Ok(batch) = rx.recv() {
                    core_worker.warm_rows(&batch);
                    if core_worker.inflight_jobs.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let (lk, cv) = &core_worker.done_notify;
                        let _g = lk.lock().unwrap();
                        cv.notify_all();
                    }
                }
            })?;

        Ok(Self {
            core,
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    #[inline]
    pub fn read_row_into(&self, row_idx: usize, dst: &mut [u8]) {
        self.core.read_row_into(row_idx, dst);
    }

    #[inline]
    pub fn direct_nocache(&self) -> bool {
        self.core.direct_nocache
    }

    #[inline]
    pub fn cache_capacity_bytes(&self) -> usize {
        self.core.cache_capacity_bytes
    }

    #[inline]
    pub fn resident_cache_bytes(&self) -> usize {
        self.core.resident_rows.load(Ordering::Relaxed) * self.core.row_bytes
    }

    pub fn prefetch_rows_async(&self, row_ids: &[u64]) {
        if row_ids.is_empty() {
            return;
        }
        if let Some(tx) = &self.tx {
            self.core.inflight_jobs.fetch_add(1, Ordering::AcqRel);
            if tx.try_send(row_ids.to_vec()).is_err()
                && self.core.inflight_jobs.fetch_sub(1, Ordering::AcqRel) == 1
            {
                let (lk, cv) = &self.core.done_notify;
                let _g = lk.lock().unwrap();
                cv.notify_all();
            }
        }
    }

    pub fn wait_prefetch(&self) {
        let (lk, cv) = &self.core.done_notify;
        let mut g = lk.lock().unwrap();
        while self.core.inflight_jobs.load(Ordering::Acquire) > 0 {
            g = cv.wait(g).unwrap();
        }
    }
}

impl Drop for PleDirectClockTable {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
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
            PleStorage::DirectClock(d) => d.direct_nocache(),
        }
    }

    #[inline]
    pub fn cache_capacity_bytes(&self) -> usize {
        match &self.storage {
            PleStorage::Mapped(_) => 0,
            PleStorage::DirectClock(d) => d.cache_capacity_bytes(),
        }
    }

    #[inline]
    pub fn resident_cache_bytes(&self) -> usize {
        match &self.storage {
            PleStorage::Mapped(_) => 0,
            PleStorage::DirectClock(d) => d.resident_cache_bytes(),
        }
    }

    pub fn prefetch_rows_async(&self, row_ids: &[u64]) {
        match &self.storage {
            PleStorage::DirectClock(dc) => dc.prefetch_rows_async(row_ids),
            PleStorage::Mapped(mmap) => {
                #[cfg(unix)]
                if self.num_rows > 0 && !row_ids.is_empty() {
                    let base_ptr = mmap.as_ptr() as usize;
                    let total_len = mmap.len();
                    for &raw in row_ids {
                        let r = (raw as usize) % self.num_rows;
                        let off = r * self.row_bytes;
                        let p_off = off & !(DIRECT_PAGE_ALIGN - 1);
                        let p_end = ((off + self.row_bytes + DIRECT_PAGE_ALIGN - 1) & !(DIRECT_PAGE_ALIGN - 1))
                            .min(total_len);
                        if p_end > p_off {
                            unsafe {
                                let _ = libc::madvise(
                                    (base_ptr + p_off) as *mut libc::c_void,
                                    p_end - p_off,
                                    libc::MADV_WILLNEED,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn wait_prefetch(&self) {
        if let PleStorage::DirectClock(dc) = &self.storage {
            dc.wait_prefetch();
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

    pub fn compute_ngram_row_ids(&self, seq_tokens: &[u32], m_count: usize, num_heads: usize) -> Vec<u64> {
        assert!(m_count <= seq_tokens.len());
        let start_idx = seq_tokens.len() - m_count;
        let mut out = Vec::with_capacity(m_count * num_heads);
        for m_i in 0..m_count {
            let pos = start_idx + m_i;
            let cur = seq_tokens[pos];
            let prev1 = if pos >= 1 { seq_tokens[pos - 1] } else { 0 };
            let prev2 = if pos >= 2 { seq_tokens[pos - 2] } else { 0 };
            for h in 0..num_heads {
                out.push(Self::hash_ngram_row(prev2, prev1, cur, h as u32, self.num_rows) as u64);
            }
        }
        out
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
    use std::os::unix::io::AsRawFd;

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
        assert!(t_direct.cache_capacity_bytes() <= 16 * 1024);
        assert_eq!(t_direct.resident_cache_bytes(), 0);

        t_direct.prefetch_rows_async(&[3, 19, 257, 511]);
        t_direct.wait_prefetch();
        assert!(t_direct.resident_cache_bytes() > 0);
        assert!(t_direct.resident_cache_bytes() <= 16 * 1024);

        let seq: Vec<u32> = (0..96).map(|v| (v * 19 + 3) % 41).collect();
        assert_eq!(
            t_mmap.gather_batch_ngram_rows(&seq, 32, 8),
            t_direct.gather_batch_ngram_rows(&seq, 32, 8)
        );
        assert!(t_direct.resident_cache_bytes() <= 16 * 1024);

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

    #[test]
    fn test_sector_aligned_pread_straddling_pages_and_fallback() {
        let tmp = std::env::temp_dir().join("zeromoe_test_ple_sector_align.bin");
        let total_bytes = 12_300usize; // 3 x 4096 + 12 bytes unaligned tail
        let expected: Vec<u8> = (0..total_bytes).map(|i| ((i * 31 + 17) & 0xFF) as u8).collect();
        std::fs::write(&tmp, &expected).unwrap();

        let f_main = std::fs::File::open(&tmp).unwrap();
        let f_fb = std::fs::File::open(&tmp).unwrap();
        let mut dst = vec![0u8; 100];

        // Straddles 4096 B page boundary (4000..4100) and unaligned EOF tail (12200..12300)
        for &off in &[0usize, 37, 4000, 4095, 8100, 12_200] {
            pread_sector_aligned_with_fallback(f_main.as_raw_fd(), f_fb.as_raw_fd(), off, &mut dst).unwrap();
            assert_eq!(&dst[..], &expected[off..off + 100]);
        }

        // Invalid direct_fd (-1) must transparently fall back to fallback_fd without error
        pread_sector_aligned_with_fallback(-1, f_fb.as_raw_fd(), 4000, &mut dst).unwrap();
        assert_eq!(&dst[..], &expected[4000..4100]);

        let _ = std::fs::remove_file(&tmp);
    }
}
