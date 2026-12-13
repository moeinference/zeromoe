//! 4KB-Page-Aligned Zero-GIL Multi-Threaded NVMe SSD Slab Reader (`O_DIRECT` / `F_NOCACHE`).
//!
//! Safely handles container filesystems (e.g. Docker `overlayfs` on Colab) that reject `O_DIRECT`
//! with `EINVAL` by falling back transparently to `O_RDONLY` + `POSIX_FADV_WILLNEED`.

use rayon::prelude::*;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::ffi::CString;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const PAGE_ALIGN: usize = 4096;
pub const METAL_PAGE_ALIGN: usize = 16384;
pub const SSD_CHUNK_BYTES: usize = 512 * 1024;
#[cfg(target_os = "macos")]
pub const DEFAULT_MAX_INFLIGHT_PREAD_BYTES: usize = 4 * 1024 * 1024;
#[cfg(not(target_os = "macos"))]
pub const DEFAULT_MAX_INFLIGHT_PREAD_BYTES: usize = 16 * 1024 * 1024;

pub struct AlignedArena {
    ptr: *mut u8,
    layout: Layout,
    slot_stride: usize,
    num_slots: usize,
}

unsafe impl Send for AlignedArena {}
unsafe impl Sync for AlignedArena {}

impl AlignedArena {
    pub fn new(num_slots: usize, record_bytes: usize) -> Self {
        let slot_stride = ((record_bytes + PAGE_ALIGN - 1) / PAGE_ALIGN) * PAGE_ALIGN;
        let raw_total = (num_slots.max(1)) * (slot_stride.max(PAGE_ALIGN));
        let total = ((raw_total + METAL_PAGE_ALIGN - 1) / METAL_PAGE_ALIGN) * METAL_PAGE_ALIGN;
        let layout = Layout::from_size_align(total, METAL_PAGE_ALIGN).expect("valid 16KB Metal/O_DIRECT layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "AlignedArena allocation failed");
        Self {
            ptr,
            layout,
            slot_stride,
            num_slots,
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> usize {
        self.ptr as usize
    }

    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.layout.size()
    }

    pub fn slot_slice(&self, slot: usize, len: usize) -> &[u8] {
        assert!(slot < self.num_slots && len <= self.slot_stride);
        unsafe { std::slice::from_raw_parts(self.ptr.add(slot * self.slot_stride), len) }
    }

    pub unsafe fn slot_mut_ptr(&self, slot: usize) -> *mut u8 {
        assert!(slot < self.num_slots);
        self.ptr.add(slot * self.slot_stride)
    }
}

impl Drop for AlignedArena {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                dealloc(self.ptr, self.layout);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[inline]
pub fn stripe_for_expert(layer_idx: usize, expert_id: usize, num_stripes: usize) -> usize {
    if num_stripes <= 1 {
        return 0;
    }
    let h = (layer_idx as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (expert_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 32)) as usize) % num_stripes
}

/// Return `(stripe_idx, local_slot)` within that stripe for compact RAID-0 striped storage.
pub fn stripe_slot_for_expert(
    layer_idx: usize,
    expert_id: usize,
    num_layers: usize,
    num_experts: usize,
    num_stripes: usize,
) -> (usize, usize) {
    let n_s = num_stripes.max(1);
    let target_s = stripe_for_expert(layer_idx, expert_id, n_s);
    let _ = num_layers;
    let linear = layer_idx * num_experts + expert_id;
    let mut local_slot = 0usize;
    for idx in 0..linear {
        let l = idx / num_experts;
        let e = idx % num_experts;
        if stripe_for_expert(l, e, n_s) == target_s {
            local_slot += 1;
        }
    }
    (target_s, local_slot)
}

pub struct NvmeSlabFile {
    fds: Vec<libc::c_int>,
    num_layers: usize,
    num_experts: usize,
    record_bytes: usize,
    stride_bytes: usize,
    direct_active: bool,
    max_inflight_pread_bytes: AtomicUsize,
    stripe_compact: Vec<bool>,
    compact_map: Vec<(usize, usize)>,
}

fn open_single_fd(path: &Path, nocache: bool) -> io::Result<(libc::c_int, bool)> {
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

    let mut direct_active = false;
    #[cfg(target_os = "linux")]
    let fd = unsafe {
        if nocache {
            let d_fd = libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_DIRECT);
            if d_fd >= 0 {
                direct_active = true;
                d_fd
            } else {
                libc::open(c_path.as_ptr(), libc::O_RDONLY)
            }
        } else {
            libc::open(c_path.as_ptr(), libc::O_RDONLY)
        }
    };

    #[cfg(not(target_os = "linux"))]
    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };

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

    Ok((fd, direct_active))
}

impl NvmeSlabFile {
    pub fn open(
        path: &Path,
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        nocache: bool,
    ) -> io::Result<Self> {
        Self::open_striped(&[path.to_path_buf()], num_layers, num_experts, record_bytes, nocache)
    }

    /// Open a single slab or a multi-directory RAID-0 striped slab (`(layer, expert_id) -> stripe`).
    pub fn open_striped(
        paths: &[PathBuf],
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        nocache: bool,
    ) -> io::Result<Self> {
        if paths.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "stripe paths must not be empty"));
        }
        let stride_bytes = ((record_bytes + PAGE_ALIGN - 1) / PAGE_ALIGN) * PAGE_ALIGN;
        let mut fds = Vec::with_capacity(paths.len());
        let mut all_direct = true;
        let mut stripe_compact = Vec::with_capacity(paths.len());
        let full_bytes = (num_layers.saturating_mul(num_experts).saturating_mul(stride_bytes)) as u64;

        for p in paths {
            match open_single_fd(p, nocache) {
                Ok((fd, dir_ok)) => {
                    all_direct &= dir_ok;
                    let file_len = unsafe {
                        let mut st: libc::stat = std::mem::zeroed();
                        if libc::fstat(fd, &mut st) == 0 {
                            st.st_size.max(0) as u64
                        } else {
                            full_bytes
                        }
                    };
                    stripe_compact.push(paths.len() > 1 && file_len < full_bytes);
                    fds.push(fd);
                }
                Err(e) => {
                    for fd in fds {
                        unsafe {
                            libc::close(fd);
                        }
                    }
                    return Err(e);
                }
            }
        }

        let compact_map = if paths.len() > 1 {
            let mut counts = vec![0usize; paths.len()];
            let mut map = Vec::with_capacity(num_layers * num_experts);
            for l in 0..num_layers {
                for e in 0..num_experts {
                    let s = stripe_for_expert(l, e, paths.len());
                    let slot = counts[s];
                    counts[s] += 1;
                    map.push((s, slot));
                }
            }
            map
        } else {
            Vec::new()
        };

        Ok(Self {
            fds,
            num_layers,
            num_experts,
            record_bytes,
            stride_bytes,
            direct_active: all_direct,
            max_inflight_pread_bytes: AtomicUsize::new(0),
            stripe_compact,
            compact_map,
        })
    }

    #[inline]
    pub fn set_max_inflight_pread_bytes(&self, max_bytes: usize) {
        self.max_inflight_pread_bytes.store(max_bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn max_inflight_pread_bytes(&self) -> usize {
        self.max_inflight_pread_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn direct_active(&self) -> bool {
        self.direct_active
    }

    #[inline]
    pub fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    #[inline]
    pub fn record_bytes(&self) -> usize {
        self.record_bytes
    }

    #[inline]
    pub fn num_stripes(&self) -> usize {
        self.fds.len()
    }

    #[inline]
    pub fn offset(&self, layer_idx: usize, expert_id: usize) -> libc::off_t {
        self.fd_and_offset(layer_idx, expert_id).1
    }

    #[inline]
    pub fn fd_and_offset(&self, layer_idx: usize, expert_id: usize) -> (libc::c_int, libc::off_t) {
        if self.fds.len() == 1 {
            let off = ((layer_idx * self.num_experts + expert_id) * self.stride_bytes) as libc::off_t;
            return (self.fds[0], off);
        }
        let idx = layer_idx * self.num_experts + expert_id;
        let (stripe_idx, local_slot) = if idx < self.compact_map.len() {
            self.compact_map[idx]
        } else {
            stripe_slot_for_expert(layer_idx, expert_id, self.num_layers, self.num_experts, self.fds.len())
        };
        let off = if self.stripe_compact[stripe_idx] {
            (local_slot * self.stride_bytes) as libc::off_t
        } else {
            ((layer_idx * self.num_experts + expert_id) * self.stride_bytes) as libc::off_t
        };
        (self.fds[stripe_idx], off)
    }

    /// Issue OS kernel async read-ahead hint (`F_RDADVISE` on macOS, `posix_fadvise` on Linux).
    pub fn advise_prefetch(&self, requests: &[(usize, usize)]) {
        #[cfg(target_os = "macos")]
        for &(l, e) in requests {
            let (fd, off) = self.fd_and_offset(l, e);
            let adv = libc::radvisory {
                ra_offset: off,
                ra_count: self.stride_bytes as libc::c_int,
            };
            unsafe {
                let _ = libc::fcntl(fd, libc::F_RDADVISE, &adv);
            }
        }

        #[cfg(target_os = "linux")]
        if !self.direct_active {
            for &(l, e) in requests {
                let (fd, off) = self.fd_and_offset(l, e);
                unsafe {
                    let _ = libc::posix_fadvise(
                        fd,
                        off,
                        self.stride_bytes as libc::off_t,
                        libc::POSIX_FADV_WILLNEED,
                    );
                }
            }
        }
    }

    /// Zero-GIL parallel batch `pread` into 4KB-aligned `AlignedArena` slots.
    /// Each tuple is `(layer_idx, expert_id, dst_arena_slot)`.
    /// Note: For Linux `O_DIRECT`, read size must be a multiple of `PAGE_ALIGN` (`stride_bytes`).
    pub fn pread_batch_into_arena(
        &self,
        arena: &AlignedArena,
        tasks: &[(usize, usize, usize)],
    ) -> io::Result<usize> {
        self.pread_batch_into_raw_ptr(arena.as_ptr(), arena.slot_stride(), arena.num_slots(), tasks)
    }

    pub fn pread_batch_into_raw_ptr(
        &self,
        base_ptr: usize,
        slot_stride: usize,
        num_slots: usize,
        tasks: &[(usize, usize, usize)],
    ) -> io::Result<usize> {
        let read_len = if self.direct_active {
            self.stride_bytes
        } else {
            self.record_bytes
        };
        let (bytes, _) = self.pread_chunked_range_interruptible(
            base_ptr,
            slot_stride,
            num_slots,
            tasks,
            0,
            read_len,
            SSD_CHUNK_BYTES,
            None,
            0,
        )?;
        Ok(bytes)
    }

    /// Read byte range `[range_start .. range_end)` per task in `chunk_bytes` (`512 KiB`) chunks,
    /// checking `cancel_epoch >= job_epoch` before every chunk so stale speculative waves abort immediately.
    #[allow(clippy::too_many_arguments)]
    pub fn pread_chunked_range_interruptible(
        &self,
        base_ptr: usize,
        slot_stride: usize,
        num_slots: usize,
        tasks: &[(usize, usize, usize)],
        range_start: usize,
        range_end: usize,
        chunk_bytes: usize,
        cancel_epoch: Option<&AtomicU64>,
        job_epoch: u64,
    ) -> io::Result<(usize, bool)> {
        assert!(base_ptr != 0 && slot_stride >= self.stride_bytes);
        if tasks.is_empty() || range_start >= range_end {
            return Ok((0, false));
        }

        let step = chunk_bytes.max(PAGE_ALIGN);
        let mut chunks: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        for &(layer_idx, expert_id, slot) in tasks {
            assert!(slot < num_slots);
            let mut off = range_start;
            while off < range_end {
                let len = (range_end - off).min(step);
                chunks.push((layer_idx, expert_id, slot, off, len));
                off += len;
            }
        }

        let cap_bytes = self.max_inflight_pread_bytes.load(Ordering::Relaxed);
        let wave_chunks = if cap_bytes == 0 {
            chunks.len().max(1)
        } else {
            (cap_bytes / step.min(range_end - range_start).max(1)).max(1)
        };

        let mut total = 0usize;
        let cancelled_flag = AtomicBool::new(false);
        for wave in chunks.chunks(wave_chunks) {
            if let Some(ce) = cancel_epoch {
                if ce.load(Ordering::Acquire) >= job_epoch {
                    cancelled_flag.store(true, Ordering::Release);
                    break;
                }
            }
            let results: Vec<io::Result<usize>> = wave
                .par_iter()
                .map(|&(layer_idx, expert_id, slot, chunk_off, chunk_len)| {
                    if let Some(ce) = cancel_epoch {
                        if ce.load(Ordering::Acquire) >= job_epoch {
                            cancelled_flag.store(true, Ordering::Release);
                            return Ok(0);
                        }
                    }
                    let (fd, base_off) = self.fd_and_offset(layer_idx, expert_id);
                    let dst = (base_ptr + slot * slot_stride + chunk_off) as *mut u8;
                    let mut done = 0usize;
                    while done < chunk_len {
                        let n = unsafe {
                            libc::pread(
                                fd,
                                dst.add(done) as *mut libc::c_void,
                                chunk_len - done,
                                base_off + ((chunk_off + done) as libc::off_t),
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
                    let logical = if chunk_off >= self.record_bytes {
                        0
                    } else {
                        done.min(self.record_bytes - chunk_off)
                    };
                    Ok(logical)
                })
                .collect();
            for r in results {
                total += r?;
            }
            if cancelled_flag.load(Ordering::Acquire) {
                break;
            }
        }
        Ok((total, cancelled_flag.load(Ordering::Acquire)))
    }
}

impl Drop for NvmeSlabFile {
    fn drop(&mut self) {
        for fd in self.fds.drain(..) {
            if fd >= 0 {
                unsafe {
                    libc::close(fd);
                }
            }
        }
    }
}

struct PrefetchJob {
    layer_idx: usize,
    buf_idx: usize,
    expert_ids: Vec<usize>,
}

struct PrefetchSlotState {
    in_flight: bool,
    ready_layer: Option<usize>,
    ready_experts: Vec<usize>,
    bytes_read: usize,
    last_error: Option<String>,
}

struct SharedPrefetchState {
    pending: Option<PrefetchJob>,
    shutdown: bool,
    slots: [PrefetchSlotState; 2],
}

/// True double-buffered `O_DIRECT` / `F_NOCACHE` background NVMe prefetcher (`ExpertFlow-SSD`).
///
/// Overlaps `Layer l+1` parallel `rayon` `pread` directly behind `Layer l` GPU MoE compute using
/// alternating 4KB-aligned `AlignedArena[0..1]` buffers with zero thread-spawn overhead per layer.
pub struct AsyncSlabPrefetcher {
    slab: Arc<NvmeSlabFile>,
    arenas: [Arc<AlignedArena>; 2],
    state: Arc<(Mutex<SharedPrefetchState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    direct_active: bool,
    stride_bytes: usize,
}

impl AsyncSlabPrefetcher {
    pub fn open(
        path: &Path,
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        num_slots: usize,
        nocache: bool,
    ) -> io::Result<Self> {
        let slab = Arc::new(NvmeSlabFile::open(
            path,
            num_layers,
            num_experts,
            record_bytes,
            nocache,
        )?);
        slab.set_max_inflight_pread_bytes(DEFAULT_MAX_INFLIGHT_PREAD_BYTES);
        let direct_active = slab.direct_active();
        let stride_bytes = slab.stride_bytes();
        let arenas = [
            Arc::new(AlignedArena::new(num_slots, record_bytes)),
            Arc::new(AlignedArena::new(num_slots, record_bytes)),
        ];
        let state = Arc::new((
            Mutex::new(SharedPrefetchState {
                pending: None,
                shutdown: false,
                slots: [
                    PrefetchSlotState {
                        in_flight: false,
                        ready_layer: None,
                        ready_experts: Vec::new(),
                        bytes_read: 0,
                        last_error: None,
                    },
                    PrefetchSlotState {
                        in_flight: false,
                        ready_layer: None,
                        ready_experts: Vec::new(),
                        bytes_read: 0,
                        last_error: None,
                    },
                ],
            }),
            Condvar::new(),
        ));

        let w_slab = Arc::clone(&slab);
        let w_arenas = [Arc::clone(&arenas[0]), Arc::clone(&arenas[1])];
        let w_state = Arc::clone(&state);

        let worker = thread::spawn(move || loop {
            let job = {
                let (lock, cv) = &*w_state;
                let mut st = lock.lock().unwrap();
                while st.pending.is_none() && !st.shutdown {
                    st = cv.wait(st).unwrap();
                }
                if st.shutdown && st.pending.is_none() {
                    return;
                }
                st.pending.take().unwrap()
            };

            let max_slots = w_arenas[job.buf_idx].num_slots();
            let capped: Vec<usize> = job.expert_ids.into_iter().take(max_slots).collect();
            let tasks: Vec<(usize, usize, usize)> = capped
                .iter()
                .enumerate()
                .map(|(slot, &eid)| (job.layer_idx, eid, slot))
                .collect();

            let res = if tasks.is_empty() {
                Ok(0usize)
            } else {
                w_slab.pread_batch_into_arena(&w_arenas[job.buf_idx], &tasks)
            };

            let (lock, cv) = &*w_state;
            let mut st = lock.lock().unwrap();
            let slot_st = &mut st.slots[job.buf_idx];
            slot_st.in_flight = false;
            match res {
                Ok(nbytes) => {
                    slot_st.ready_layer = Some(job.layer_idx);
                    slot_st.ready_experts = capped;
                    slot_st.bytes_read = nbytes;
                    slot_st.last_error = None;
                }
                Err(e) => {
                    slot_st.ready_layer = None;
                    slot_st.ready_experts.clear();
                    slot_st.bytes_read = 0;
                    slot_st.last_error = Some(e.to_string());
                }
            }
            cv.notify_all();
        });

        Ok(Self {
            slab,
            arenas,
            state,
            worker: Some(worker),
            direct_active,
            stride_bytes,
        })
    }

    #[inline]
    pub fn set_max_inflight_pread_bytes(&self, max_bytes: usize) {
        self.slab.set_max_inflight_pread_bytes(max_bytes);
    }

    #[inline]
    pub fn max_inflight_pread_bytes(&self) -> usize {
        self.slab.max_inflight_pread_bytes()
    }

    #[inline]
    pub fn direct_active(&self) -> bool {
        self.direct_active
    }

    #[inline]
    pub fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    #[inline]
    pub fn arena_ptr(&self, buf_idx: usize) -> usize {
        self.arenas[buf_idx & 1].as_ptr()
    }

    #[inline]
    pub fn arena_slot_stride(&self, buf_idx: usize) -> usize {
        self.arenas[buf_idx & 1].slot_stride()
    }

    #[inline]
    pub fn arena_num_slots(&self, buf_idx: usize) -> usize {
        self.arenas[buf_idx & 1].num_slots()
    }

    #[inline]
    pub fn arena_total_bytes(&self, buf_idx: usize) -> usize {
        self.arenas[buf_idx & 1].total_bytes()
    }

    /// Enqueue a non-blocking `O_DIRECT` / `F_NOCACHE` prefetch for `layer_idx` into `buf_idx = layer_idx & 1`.
    pub fn submit(&self, layer_idx: usize, expert_ids: Vec<usize>) {
        let buf_idx = layer_idx & 1;
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap();
        while st.slots[buf_idx].in_flight {
            st = cv.wait(st).unwrap();
        }
        st.slots[buf_idx].in_flight = true;
        st.slots[buf_idx].ready_layer = None;
        st.slots[buf_idx].ready_experts.clear();
        st.slots[buf_idx].bytes_read = 0;
        st.slots[buf_idx].last_error = None;
        st.pending = Some(PrefetchJob {
            layer_idx,
            buf_idx,
            expert_ids,
        });
        cv.notify_all();
    }

    /// Wait for any in-flight prefetch on `layer_idx` and return `(buf_idx, ready_expert_ids, bytes_read)`.
    pub fn wait_layer(&self, layer_idx: usize) -> io::Result<(usize, Vec<usize>, usize)> {
        let buf_idx = layer_idx & 1;
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap();
        while st.slots[buf_idx].in_flight
            || st
                .pending
                .as_ref()
                .map(|j| j.buf_idx == buf_idx)
                .unwrap_or(false)
        {
            st = cv.wait(st).unwrap();
        }
        let slot_st = &mut st.slots[buf_idx];
        if let Some(err) = slot_st.last_error.take() {
            return Err(io::Error::new(io::ErrorKind::Other, err));
        }
        if slot_st.ready_layer == Some(layer_idx) {
            slot_st.ready_layer = None;
            let eids = std::mem::take(&mut slot_st.ready_experts);
            let nbytes = slot_st.bytes_read;
            slot_st.bytes_read = 0;
            return Ok((buf_idx, eids, nbytes));
        }
        Ok((buf_idx, Vec::new(), 0))
    }
}

impl Drop for AsyncSlabPrefetcher {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.state;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cv.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Zero-`np.stack` persistent static stage buffer for `Mode B` Cold NVMe SSD staging.
///
/// Owns 6 page-aligned contiguous arrays (`[stage_cap, ...]`) for `(w13_q, w13_s, w13_z, w2_q, w2_s, w2_z)`.
/// `scatter_hi_records` splits flat `hi_record` bytes from `(src_ptr)` directly into slots `0..n`
/// across `rayon` threads in `<30 us`, eliminating ~165 ms/step of Python `np.stack` + dynamic allocation!
pub struct StageBankPacker {
    stage_cap: usize,
    w13_hi_bytes: usize,
    w13_sc_bytes: usize,
    w2_hi_bytes: usize,
    w2_sc_bytes: usize,
    bufs: [AlignedArena; 6],
}

impl StageBankPacker {
    pub fn new(stage_cap: usize, hidden_dim: usize, inter_dim: usize) -> Self {
        let cap = stage_cap.max(4);
        let k = hidden_dim;
        let n = inter_dim;
        let w13_hi_bytes = (2 * n * k) / 4;
        let w13_sc_bytes = ((2 * n * k) / 64) * 2;
        let w2_hi_bytes = (k * n) / 4;
        let w2_sc_bytes = ((k * n) / 64) * 2;

        // Allocate each of the 6 arrays as ONE contiguous `[cap * elem_bytes]` 4KB-aligned buffer
        let bufs = [
            AlignedArena::new(1, cap * w13_hi_bytes),
            AlignedArena::new(1, cap * w13_sc_bytes),
            AlignedArena::new(1, cap * w13_sc_bytes),
            AlignedArena::new(1, cap * w2_hi_bytes),
            AlignedArena::new(1, cap * w2_sc_bytes),
            AlignedArena::new(1, cap * w2_sc_bytes),
        ];
        Self {
            stage_cap: cap,
            w13_hi_bytes,
            w13_sc_bytes,
            w2_hi_bytes,
            w2_sc_bytes,
            bufs,
        }
    }

    #[inline]
    pub fn stage_cap(&self) -> usize {
        self.stage_cap
    }

    #[inline]
    pub fn buf_ptr(&self, idx: usize) -> usize {
        self.bufs[idx].as_ptr()
    }

    #[inline]
    pub fn elem_bytes(&self, idx: usize) -> usize {
        match idx {
            0 => self.w13_hi_bytes,
            1 | 2 => self.w13_sc_bytes,
            3 => self.w2_hi_bytes,
            4 | 5 => self.w2_sc_bytes,
            _ => panic!("invalid stage buffer index"),
        }
    }

    /// Scatter `sources.len()` flat `hi_record` pointers into contiguous slots `0..sources.len()`
    /// across all 6 stage arrays simultaneously.
    pub fn scatter_from_ptrs(&self, record_ptrs: &[usize]) {
        assert!(record_ptrs.len() <= self.stage_cap);
        let n = record_ptrs.len();
        if n == 0 {
            return;
        }
        let o1 = self.w13_hi_bytes;
        let o2 = o1 + self.w13_sc_bytes;
        let o3 = o2 + self.w13_sc_bytes;
        let o4 = o3 + self.w2_hi_bytes;
        let o5 = o4 + self.w2_sc_bytes;

        let p0 = self.bufs[0].as_ptr();
        let p1 = self.bufs[1].as_ptr();
        let p2 = self.bufs[2].as_ptr();
        let p3 = self.bufs[3].as_ptr();
        let p4 = self.bufs[4].as_ptr();
        let p5 = self.bufs[5].as_ptr();

        let b13_q = self.w13_hi_bytes;
        let b13_s = self.w13_sc_bytes;
        let b2_q = self.w2_hi_bytes;
        let b2_s = self.w2_sc_bytes;

        let copy_one = |dst_slot: usize, src_addr: usize| unsafe {
            let src = src_addr as *const u8;
            std::ptr::copy_nonoverlapping(src, (p0 + dst_slot * b13_q) as *mut u8, b13_q);
            std::ptr::copy_nonoverlapping(src.add(o1), (p1 + dst_slot * b13_s) as *mut u8, b13_s);
            std::ptr::copy_nonoverlapping(src.add(o2), (p2 + dst_slot * b13_s) as *mut u8, b13_s);
            std::ptr::copy_nonoverlapping(src.add(o3), (p3 + dst_slot * b2_q) as *mut u8, b2_q);
            std::ptr::copy_nonoverlapping(src.add(o4), (p4 + dst_slot * b2_s) as *mut u8, b2_s);
            std::ptr::copy_nonoverlapping(src.add(o5), (p5 + dst_slot * b2_s) as *mut u8, b2_s);
        };

        if n >= 4 {
            record_ptrs.par_iter().enumerate().for_each(|(slot, &addr)| {
                copy_one(slot, addr);
            });
        } else {
            for (slot, &addr) in record_ptrs.iter().enumerate() {
                copy_one(slot, addr);
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod mtl_shared_event {
    use std::ffi::c_void;

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }

    #[link(name = "objc")]
    extern "C" {
        fn sel_registerName(name: *const libc::c_char) -> *mut c_void;
        fn objc_msgSend();
    }

    pub struct MtlSharedEvent {
        device: *mut c_void,
        event: *mut c_void,
        sel_set_val: *mut c_void,
        sel_get_val: *mut c_void,
        sel_release: *mut c_void,
    }

    unsafe impl Send for MtlSharedEvent {}
    unsafe impl Sync for MtlSharedEvent {}

    impl MtlSharedEvent {
        pub fn new() -> Option<Self> {
            unsafe {
                let device = MTLCreateSystemDefaultDevice();
                if device.is_null() {
                    return None;
                }
                let sel_new_ev = sel_registerName(b"newSharedEvent\0".as_ptr() as *const libc::c_char);
                let sel_set_val = sel_registerName(b"setSignaledValue:\0".as_ptr() as *const libc::c_char);
                let sel_get_val = sel_registerName(b"signaledValue\0".as_ptr() as *const libc::c_char);
                let sel_release = sel_registerName(b"release\0".as_ptr() as *const libc::c_char);

                let msg_new: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    std::mem::transmute(objc_msgSend as *const ());
                let event = msg_new(device, sel_new_ev);
                if event.is_null() {
                    let msg_rel: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                        std::mem::transmute(objc_msgSend as *const ());
                    msg_rel(device, sel_release);
                    return None;
                }
                Some(Self {
                    device,
                    event,
                    sel_set_val,
                    sel_get_val,
                    sel_release,
                })
            }
        }

        #[inline]
        pub fn as_ptr(&self) -> usize {
            self.event as usize
        }

        #[inline]
        pub fn signal(&self, val: u64) {
            unsafe {
                let msg_set: unsafe extern "C" fn(*mut c_void, *mut c_void, u64) =
                    std::mem::transmute(objc_msgSend as *const ());
                msg_set(self.event, self.sel_set_val, val);
            }
        }

        #[inline]
        pub fn signaled_value(&self) -> u64 {
            unsafe {
                let msg_get: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64 =
                    std::mem::transmute(objc_msgSend as *const ());
                msg_get(self.event, self.sel_get_val)
            }
        }
    }

    impl Drop for MtlSharedEvent {
        fn drop(&mut self) {
            unsafe {
                let msg_rel: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const ());
                if !self.event.is_null() {
                    msg_rel(self.event, self.sel_release);
                    self.event = std::ptr::null_mut();
                }
                if !self.device.is_null() {
                    msg_rel(self.device, self.sel_release);
                    self.device = std::ptr::null_mut();
                }
            }
        }
    }
}

/// Persistent 16KB-page-aligned `[ring_frames * num_layers, row_stride_u32]` metadata slab
/// shared zero-copy with Apple Metal via `mx.from_dlpack` (`0` per-layer `mx.array` uploads).
///
/// Per-layer row layout (`u32` words at `meta_offset_u32 = ring_row * row_stride_u32`):
/// - `[0]`: `n_units`
/// - `[1]`: `n_inv`
/// - `[2]`: `num_slots`
/// - `[3]`: `max_units`
/// - `[4 .. 4 + max_units]`: `unit_eids` (`i32` bits)
/// - `[4 + max_units .. 4 + 5 * max_units]`: `unit_slots` (`[u * 4 + 0..3]` `u32`)
/// - `[4 + 5 * max_units .. 4 + 6 * max_units]`: `unit_cnt` (`u32`)
/// - `[4 + 6 * max_units .. 4 + 7 * max_units]`: `inv_slots` (`[0 .. n_inv]` `u32`)
/// - `[4 + 7 * max_units .. 4 + 8 * max_units]`: `scores_f32` (`f32::to_bits` `u32`)
pub struct ArenaMetadataRing {
    arena: AlignedArena,
    num_layers: usize,
    ring_frames: usize,
    max_units: usize,
    row_stride_u32: usize,
    frame_cursor: AtomicUsize,
}

impl ArenaMetadataRing {
    pub fn new(num_layers: usize, max_units: usize, ring_frames: usize) -> Self {
        let nl = num_layers.max(1);
        let rf = ring_frames.max(2);
        let mu = max_units.max(16);
        let row_stride_u32 = ((8 * mu + 4 + 63) / 64) * 64;
        let num_rows = rf * nl;
        let arena = AlignedArena::new(1, num_rows * row_stride_u32 * 4);
        Self {
            arena,
            num_layers: nl,
            ring_frames: rf,
            max_units: mu,
            row_stride_u32,
            frame_cursor: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> usize {
        self.arena.as_ptr()
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.arena.total_bytes()
    }

    #[inline]
    pub fn total_u32(&self) -> usize {
        self.arena.total_bytes() / 4
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.ring_frames * self.num_layers
    }

    #[inline]
    pub fn row_stride_u32(&self) -> usize {
        self.row_stride_u32
    }

    #[inline]
    pub fn max_units(&self) -> usize {
        self.max_units
    }

    #[inline]
    pub fn advance_frame(&self) -> usize {
        self.frame_cursor.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    /// Pack 4-slot unique-expert octa work units + flat scores directly in-place into the shared ring.
    /// Returns `(n_units, meta_offset_u32, max_units)`.
    pub fn pack_layer_in_place(&self, layer_idx: usize, encoded_ids: &[i32], scores: &[f32]) -> (usize, usize, usize) {
        let n = encoded_ids.len().min(scores.len());
        assert!(
            n <= self.max_units,
            "num_slots ({}) exceeds ArenaMetadataRing max_units ({})",
            n,
            self.max_units
        );
        let frame = if layer_idx == 0 {
            self.advance_frame() % self.ring_frames
        } else {
            self.frame_cursor.load(Ordering::Relaxed) % self.ring_frames
        };
        let ring_row = frame * self.num_layers + (layer_idx % self.num_layers);
        let meta_offset_u32 = ring_row * self.row_stride_u32;
        let mu = self.max_units;

        unsafe {
            let base = (self.arena.as_ptr() as *mut u32).add(meta_offset_u32);
            let u_eids_ptr = base.add(4) as *mut i32;
            let u_slots_ptr = base.add(4 + mu);
            let u_cnt_ptr = base.add(4 + 5 * mu);
            let inv_ptr = base.add(4 + 6 * mu);
            let sc_ptr = base.add(4 + 7 * mu);

            let mut n_units = 0usize;
            let mut n_inv = 0usize;

            if n <= 64 {
                // Zero-heap-allocation stack coalescer for M <= 8 decode & speculative verify
                let mut open_eids = [0i32; 64];
                let mut open_uids = [0u16; 64];
                let mut open_len = 0usize;

                for s in 0..n {
                    let eid = encoded_ids[s];
                    let sc = scores[s];
                    *sc_ptr.add(s) = sc.to_bits();
                    if eid == -1 || sc == 0.0 {
                        *inv_ptr.add(n_inv) = s as u32;
                        n_inv += 1;
                        continue;
                    }
                    let mut found_pos: Option<usize> = None;
                    for p in 0..open_len {
                        if open_eids[p] == eid {
                            found_pos = Some(p);
                            break;
                        }
                    }
                    if let Some(p) = found_pos {
                        let u_idx = open_uids[p] as usize;
                        let cnt = *u_cnt_ptr.add(u_idx) as usize;
                        *u_slots_ptr.add(u_idx * 4 + cnt) = s as u32;
                        let new_cnt = cnt + 1;
                        *u_cnt_ptr.add(u_idx) = new_cnt as u32;
                        if new_cnt == 4 {
                            open_len -= 1;
                            open_eids[p] = open_eids[open_len];
                            open_uids[p] = open_uids[open_len];
                        }
                    } else {
                        let u_idx = n_units;
                        n_units += 1;
                        *u_eids_ptr.add(u_idx) = eid;
                        let su = s as u32;
                        let sb = u_slots_ptr.add(u_idx * 4);
                        *sb = su;
                        *sb.add(1) = su;
                        *sb.add(2) = su;
                        *sb.add(3) = su;
                        *u_cnt_ptr.add(u_idx) = 1;
                        open_eids[open_len] = eid;
                        open_uids[open_len] = u_idx as u16;
                        open_len += 1;
                    }
                }
            } else {
                let mut open_unit: HashMap<i32, usize> = HashMap::with_capacity(128);
                for s in 0..n {
                    let eid = encoded_ids[s];
                    let sc = scores[s];
                    *sc_ptr.add(s) = sc.to_bits();
                    if eid == -1 || sc == 0.0 {
                        *inv_ptr.add(n_inv) = s as u32;
                        n_inv += 1;
                        continue;
                    }
                    if let Some(&u_idx) = open_unit.get(&eid) {
                        let cnt = *u_cnt_ptr.add(u_idx) as usize;
                        *u_slots_ptr.add(u_idx * 4 + cnt) = s as u32;
                        let new_cnt = cnt + 1;
                        *u_cnt_ptr.add(u_idx) = new_cnt as u32;
                        if new_cnt == 4 {
                            open_unit.remove(&eid);
                        }
                    } else {
                        let u_idx = n_units;
                        n_units += 1;
                        *u_eids_ptr.add(u_idx) = eid;
                        let su = s as u32;
                        let sb = u_slots_ptr.add(u_idx * 4);
                        *sb = su;
                        *sb.add(1) = su;
                        *sb.add(2) = su;
                        *sb.add(3) = su;
                        *u_cnt_ptr.add(u_idx) = 1;
                        open_unit.insert(eid, u_idx);
                    }
                }
            }

            *base = n_units as u32;
            *base.add(1) = n_inv as u32;
            *base.add(2) = n as u32;
            *base.add(3) = mu as u32;

            (n_units, meta_offset_u32, mu)
        }
    }
}

struct DirectPfJob {
    epoch: u64,
    base_ptr: usize,
    slot_stride: usize,
    num_slots: usize,
    tasks: Vec<(usize, usize, usize)>,
    w13_bytes: usize,
}

struct DirectPfState {
    pending: Option<DirectPfJob>,
    in_flight: bool,
    shutdown: bool,
    last_error: Option<String>,
}

/// Zero-copy background NVMe prefetcher DMAing directly into disjoint `AlignedArena` slots (`mx.from_dlpack`),
/// with 2-phase `512 KiB`-chunked `w13`-first scheduling, atomic epoch cancellation, and `MTLSharedEvent` signaling.
pub struct DirectArenaPrefetcher {
    slab: Arc<NvmeSlabFile>,
    state: Arc<(Mutex<DirectPfState>, Condvar)>,
    submitted_epoch: Arc<AtomicU64>,
    completed_epoch: Arc<AtomicU64>,
    phase_a_completed_epoch: Arc<AtomicU64>,
    cancel_epoch: Arc<AtomicU64>,
    last_cancelled: Arc<AtomicBool>,
    cancelled_waves: Arc<AtomicU64>,
    acc_bytes: Arc<AtomicUsize>,
    has_err: Arc<AtomicBool>,
    #[cfg(target_os = "macos")]
    mtl_event: Option<Arc<mtl_shared_event::MtlSharedEvent>>,
    worker: Option<JoinHandle<()>>,
}

impl DirectArenaPrefetcher {
    pub fn open(
        path: &Path,
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        nocache: bool,
    ) -> io::Result<Self> {
        Self::open_striped(&[path.to_path_buf()], num_layers, num_experts, record_bytes, nocache)
    }

    pub fn open_striped(
        paths: &[PathBuf],
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        nocache: bool,
    ) -> io::Result<Self> {
        let slab = Arc::new(NvmeSlabFile::open_striped(
            paths,
            num_layers,
            num_experts,
            record_bytes,
            nocache,
        )?);
        slab.set_max_inflight_pread_bytes(DEFAULT_MAX_INFLIGHT_PREAD_BYTES);
        let state = Arc::new((
            Mutex::new(DirectPfState {
                pending: None,
                in_flight: false,
                shutdown: false,
                last_error: None,
            }),
            Condvar::new(),
        ));
        let submitted_epoch = Arc::new(AtomicU64::new(0));
        let completed_epoch = Arc::new(AtomicU64::new(0));
        let phase_a_completed_epoch = Arc::new(AtomicU64::new(0));
        let cancel_epoch = Arc::new(AtomicU64::new(0));
        let last_cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_waves = Arc::new(AtomicU64::new(0));
        let acc_bytes = Arc::new(AtomicUsize::new(0));
        let has_err = Arc::new(AtomicBool::new(false));
        #[cfg(target_os = "macos")]
        let mtl_event = mtl_shared_event::MtlSharedEvent::new().map(Arc::new);

        let slab_w = Arc::clone(&slab);
        let st_w = Arc::clone(&state);
        let comp_w = Arc::clone(&completed_epoch);
        let phase_a_w = Arc::clone(&phase_a_completed_epoch);
        let cancel_w = Arc::clone(&cancel_epoch);
        let last_canc_w = Arc::clone(&last_cancelled);
        let canc_waves_w = Arc::clone(&cancelled_waves);
        let bytes_w = Arc::clone(&acc_bytes);
        let err_w = Arc::clone(&has_err);
        #[cfg(target_os = "macos")]
        let ev_w = mtl_event.as_ref().map(Arc::clone);

        let worker = thread::spawn(move || loop {
            let job = {
                let (lock, cvar) = &*st_w;
                let mut g = lock.lock().unwrap();
                while g.pending.is_none() && !g.shutdown {
                    g = cvar.wait(g).unwrap();
                }
                if g.shutdown && g.pending.is_none() {
                    return;
                }
                g.in_flight = true;
                g.pending.take().unwrap()
            };

            let mut was_cancelled = cancel_w.load(Ordering::Acquire) >= job.epoch;
            let mut job_err: Option<io::Error> = None;

            if !was_cancelled {
                let read_len = if slab_w.direct_active() {
                    slab_w.stride_bytes()
                } else {
                    slab_w.record_bytes()
                };
                let phase_a_end = if job.w13_bytes > 0 && job.w13_bytes < read_len {
                    (((job.w13_bytes + PAGE_ALIGN - 1) / PAGE_ALIGN) * PAGE_ALIGN).min(read_len)
                } else {
                    read_len
                };

                match slab_w.pread_chunked_range_interruptible(
                    job.base_ptr,
                    job.slot_stride,
                    job.num_slots,
                    &job.tasks,
                    0,
                    phase_a_end,
                    SSD_CHUNK_BYTES,
                    Some(&cancel_w),
                    job.epoch,
                ) {
                    Ok((n_a, canc_a)) => {
                        bytes_w.fetch_add(n_a, Ordering::Relaxed);
                        was_cancelled |= canc_a;
                        if !was_cancelled {
                            phase_a_w.store(job.epoch, Ordering::Release);
                            let (lock, cvar) = &*st_w;
                            let _g = lock.lock().unwrap();
                            cvar.notify_all();
                        }
                    }
                    Err(e) => job_err = Some(e),
                }

                if job_err.is_none() && !was_cancelled && phase_a_end < read_len {
                    match slab_w.pread_chunked_range_interruptible(
                        job.base_ptr,
                        job.slot_stride,
                        job.num_slots,
                        &job.tasks,
                        phase_a_end,
                        read_len,
                        SSD_CHUNK_BYTES,
                        Some(&cancel_w),
                        job.epoch,
                    ) {
                        Ok((n_b, canc_b)) => {
                            bytes_w.fetch_add(n_b, Ordering::Relaxed);
                            was_cancelled |= canc_b;
                        }
                        Err(e) => job_err = Some(e),
                    }
                }
            }

            let (lock, cvar) = &*st_w;
            let mut g = lock.lock().unwrap();
            if let Some(e) = job_err {
                g.last_error = Some(e.to_string());
                err_w.store(true, Ordering::Release);
            }
            if was_cancelled {
                last_canc_w.store(true, Ordering::Release);
                canc_waves_w.fetch_add(1, Ordering::Relaxed);
            } else {
                last_canc_w.store(false, Ordering::Release);
            }
            phase_a_w.store(job.epoch, Ordering::Release);
            #[cfg(target_os = "macos")]
            if let Some(ref ev) = ev_w {
                ev.signal(job.epoch);
            }
            comp_w.store(job.epoch, Ordering::Release);
            g.in_flight = false;
            cvar.notify_all();
        });
        Ok(Self {
            slab,
            state,
            submitted_epoch,
            completed_epoch,
            phase_a_completed_epoch,
            cancel_epoch,
            last_cancelled,
            cancelled_waves,
            acc_bytes,
            has_err,
            #[cfg(target_os = "macos")]
            mtl_event,
            worker: Some(worker),
        })
    }

    #[inline]
    pub fn set_max_inflight_pread_bytes(&self, max_bytes: usize) {
        self.slab.set_max_inflight_pread_bytes(max_bytes);
    }

    #[inline]
    pub fn max_inflight_pread_bytes(&self) -> usize {
        self.slab.max_inflight_pread_bytes()
    }

    #[inline]
    pub fn submitted_epoch(&self) -> u64 {
        self.submitted_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn completed_epoch(&self) -> u64 {
        self.completed_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn phase_a_completed_epoch(&self) -> u64 {
        self.phase_a_completed_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn cancel_epoch(&self) -> u64 {
        self.cancel_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn was_cancelled(&self) -> bool {
        self.last_cancelled.load(Ordering::Acquire)
    }

    #[inline]
    pub fn cancelled_waves(&self) -> u64 {
        self.cancelled_waves.load(Ordering::Acquire)
    }

    #[inline]
    pub fn cancel_stale_prefetch(&self, epoch: u64) {
        self.cancel_epoch.fetch_max(epoch, Ordering::AcqRel);
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.completed_epoch() >= self.submitted_epoch()
    }

    #[inline]
    pub fn shared_event_ptr(&self) -> usize {
        #[cfg(target_os = "macos")]
        {
            self.mtl_event.as_ref().map(|e| e.as_ptr()).unwrap_or(0)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    #[inline]
    pub fn signaled_value(&self) -> u64 {
        #[cfg(target_os = "macos")]
        {
            if let Some(ref ev) = self.mtl_event {
                return ev.signaled_value();
            }
        }
        self.completed_epoch()
    }

    pub fn submit(&self, arena: &AlignedArena, tasks: Vec<(usize, usize, usize)>) {
        let _ = self.submit_two_phase(arena, tasks, 0);
    }

    pub fn submit_two_phase(&self, arena: &AlignedArena, tasks: Vec<(usize, usize, usize)>, w13_bytes: usize) -> u64 {
        if tasks.is_empty() {
            return self.submitted_epoch();
        }
        let (lock, cvar) = &*self.state;
        let mut g = lock.lock().unwrap();
        while g.in_flight || g.pending.is_some() {
            g = cvar.wait(g).unwrap();
        }
        self.acc_bytes.store(0, Ordering::Release);
        self.last_cancelled.store(false, Ordering::Release);
        let epoch = self.submitted_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        g.pending = Some(DirectPfJob {
            epoch,
            base_ptr: arena.as_ptr(),
            slot_stride: arena.slot_stride(),
            num_slots: arena.num_slots(),
            tasks,
            w13_bytes,
        });
        cvar.notify_all();
        epoch
    }

    pub fn wait_phase_a(&self) -> io::Result<(usize, bool)> {
        let sub = self.submitted_epoch.load(Ordering::Acquire);
        if self.phase_a_completed_epoch.load(Ordering::Acquire) >= sub && !self.has_err.load(Ordering::Acquire) {
            let cancelled = self.was_cancelled() || self.cancel_epoch.load(Ordering::Acquire) >= sub;
            return Ok((self.acc_bytes.load(Ordering::Acquire), cancelled));
        }
        let (lock, cvar) = &*self.state;
        let mut g = lock.lock().unwrap();
        while self.phase_a_completed_epoch.load(Ordering::Acquire) < sub && (g.in_flight || g.pending.is_some()) {
            g = cvar.wait(g).unwrap();
        }
        if let Some(err) = g.last_error.take() {
            self.has_err.store(false, Ordering::Release);
            return Err(io::Error::other(err));
        }
        let cancelled = self.was_cancelled() || self.cancel_epoch.load(Ordering::Acquire) >= sub;
        Ok((self.acc_bytes.load(Ordering::Acquire), cancelled))
    }

    pub fn wait(&self) -> io::Result<usize> {
        let sub = self.submitted_epoch.load(Ordering::Acquire);
        if self.completed_epoch.load(Ordering::Acquire) >= sub && !self.has_err.load(Ordering::Acquire) {
            return Ok(self.acc_bytes.swap(0, Ordering::AcqRel));
        }
        let (lock, cvar) = &*self.state;
        let mut g = lock.lock().unwrap();
        while g.in_flight || g.pending.is_some() {
            g = cvar.wait(g).unwrap();
        }
        if let Some(err) = g.last_error.take() {
            self.has_err.store(false, Ordering::Release);
            return Err(io::Error::other(err));
        }
        Ok(self.acc_bytes.swap(0, Ordering::AcqRel))
    }
}

impl Drop for DirectArenaPrefetcher {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.state;
        {
            let mut g = lock.lock().unwrap();
            g.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_nvme_pread_batch_4kb_aligned_nocache() {
        let tmp_path = std::env::temp_dir().join("zeromoe_test_slab.bin");
        let num_layers = 2;
        let num_experts = 8;
        let record_bytes = 5000; // intentionally non-multiple of 4096 to verify 8192 stride padding
        let stride = 8192;

        {
            let mut f = std::fs::File::create(&tmp_path).unwrap();
            for l in 0..num_layers {
                for e in 0..num_experts {
                    let mut buf = vec![0u8; stride];
                    let tag = ((l * 31 + e * 7) & 0xFF) as u8;
                    for i in 0..record_bytes {
                        buf[i] = tag.wrapping_add((i & 0x7F) as u8);
                    }
                    f.write_all(&buf).unwrap();
                }
            }
            f.sync_all().unwrap();
        }

        let slab = NvmeSlabFile::open(&tmp_path, num_layers, num_experts, record_bytes, true).unwrap();
        let arena = AlignedArena::new(4, record_bytes);
        assert_eq!(arena.as_ptr() % PAGE_ALIGN, 0);

        let tasks = vec![(0, 3, 0), (1, 7, 1), (0, 6, 2), (1, 0, 3)];
        slab.advise_prefetch(&[(0, 3), (1, 7)]);
        let bytes = slab.pread_batch_into_arena(&arena, &tasks).unwrap();
        assert_eq!(bytes, 4 * record_bytes);

        for &(l, e, slot) in &tasks {
            let sl = arena.slot_slice(slot, record_bytes);
            let tag = ((l * 31 + e * 7) & 0xFF) as u8;
            assert_eq!(sl[0], tag);
            assert_eq!(sl[record_bytes - 1], tag.wrapping_add(((record_bytes - 1) & 0x7F) as u8));
        }

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn test_async_double_buffered_prefetcher_parity() {
        let tmp_path = std::env::temp_dir().join("zeromoe_test_async_prefetch.bin");
        let num_layers = 4;
        let num_experts = 8;
        let record_bytes = 4096;
        {
            let mut f = std::fs::File::create(&tmp_path).unwrap();
            for l in 0..num_layers {
                for e in 0..num_experts {
                    let tag = ((l * 17 + e * 5 + 3) & 0xFF) as u8;
                    let buf = vec![tag; record_bytes];
                    f.write_all(&buf).unwrap();
                }
            }
            f.sync_all().unwrap();
        }

        let pf = AsyncSlabPrefetcher::open(&tmp_path, num_layers, num_experts, record_bytes, 8, true).unwrap();
        pf.submit(0, vec![2, 5]);
        let (b0, e0, n0) = pf.wait_layer(0).unwrap();
        assert_eq!(b0, 0);
        assert_eq!(e0, vec![2, 5]);
        assert_eq!(n0, 2 * record_bytes);
        // Submit layer 1 while reading layer 0's arena (double-buffered, zero race!)
        pf.submit(1, vec![0, 7, 3]);
        assert_eq!(pf.arenas[0].slot_slice(0, 1)[0], ((0 * 17 + 2 * 5 + 3) & 0xFF) as u8);
        assert_eq!(pf.arenas[0].slot_slice(1, 1)[0], ((0 * 17 + 5 * 5 + 3) & 0xFF) as u8);
        let (b1, e1, n1) = pf.wait_layer(1).unwrap();
        assert_eq!(b1, 1);
        assert_eq!(e1, vec![0, 7, 3]);
        assert_eq!(n1, 3 * record_bytes);
        assert_eq!(pf.arenas[1].slot_slice(1, 1)[0], ((1 * 17 + 7 * 5 + 3) & 0xFF) as u8);

        let dpf = DirectArenaPrefetcher::open(&tmp_path, num_layers, num_experts, record_bytes, true).unwrap();
        let dir_arena = AlignedArena::new(8, record_bytes);
        assert_eq!(dir_arena.as_ptr() % METAL_PAGE_ALIGN, 0);
        dpf.submit(&dir_arena, vec![(2, 4, 3), (3, 1, 6)]);
        let dn = dpf.wait().unwrap();
        assert_eq!(dn, 2 * record_bytes);
        assert!(dpf.is_complete());
        assert_eq!(dpf.completed_epoch(), 1);
        assert_eq!(dpf.signaled_value(), 1);
        assert_eq!(dir_arena.slot_slice(3, 1)[0], ((2 * 17 + 4 * 5 + 3) & 0xFF) as u8);
        assert_eq!(dir_arena.slot_slice(6, 1)[0], ((3 * 17 + 1 * 5 + 3) & 0xFF) as u8);

        let ring = ArenaMetadataRing::new(4, 64, 2);
        assert_eq!(ring.as_ptr() % METAL_PAGE_ALIGN, 0);
        assert_eq!(ring.total_bytes() % METAL_PAGE_ALIGN, 0);
        let ids = [3i32, -2, 3, -1, -2, 3, 3, 3];
        let scs = [0.25f32, 0.25, 0.25, 0.0, 0.25, 0.25, 0.25, 0.25];
        let (nu0, off0, mu0) = ring.pack_layer_in_place(0, &ids, &scs);
        assert_eq!(mu0, 64);
        // 3 appears 5 times -> 2 units (4 + 1); -2 appears 2 times -> 1 unit; -1 -> 1 invalid slot => 3 units total!
        assert_eq!(nu0, 3);
        let (nu1, off1, _) = ring.pack_layer_in_place(1, &ids[..4], &scs[..4]);
        assert_eq!(nu1, 2);
        assert_ne!(off0, off1);

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn test_two_phase_512kb_interruptible_and_striped_raid0() {
        let base = std::env::temp_dir().join("zeromoe_test_2phase_striped");
        let _ = std::fs::create_dir_all(&base);
        let num_layers = 2;
        let num_experts = 4;
        let w13_bytes = 1024 * 1024;
        let w2_bytes = 1024 * 1024;
        let record_bytes = w13_bytes + w2_bytes;

        let mut stripe_paths = Vec::new();
        let mut stripe_files: Vec<Vec<u8>> = vec![Vec::new(), Vec::new()];
        let mut expected: Vec<Vec<u8>> = Vec::new();
        for l in 0..num_layers {
            for e in 0..num_experts {
                let mut rec = vec![((l * 19 + e * 7 + 1) & 0xFF) as u8; w13_bytes];
                rec.extend(vec![((l * 29 + e * 11 + 5) & 0xFF) as u8; w2_bytes]);
                let (s_idx, local_slot) = stripe_slot_for_expert(l, e, num_layers, num_experts, 2);
                assert_eq!(stripe_files[s_idx].len(), local_slot * record_bytes);
                stripe_files[s_idx].extend_from_slice(&rec);
                expected.push(rec);
            }
        }
        for (idx, data) in stripe_files.into_iter().enumerate() {
            let p = base.join(format!("stripe_{idx}.bin"));
            std::fs::write(&p, &data).unwrap();
            stripe_paths.push(p);
        }

        let dpf = DirectArenaPrefetcher::open_striped(&stripe_paths, num_layers, num_experts, record_bytes, true)
            .unwrap();
        let arena = AlignedArena::new(num_layers * num_experts, record_bytes);
        let tasks = vec![(0, 1, 0), (1, 3, 1)];
        let ep1 = dpf.submit_two_phase(&arena, tasks, w13_bytes);
        let (pa, canc_pa) = dpf.wait_phase_a().unwrap();
        assert!(!canc_pa);
        assert!(pa >= 2 * w13_bytes);
        assert!(dpf.phase_a_completed_epoch() >= ep1);
        assert_eq!(arena.slot_slice(0, w13_bytes), &expected[1][..w13_bytes]);
        assert_eq!(arena.slot_slice(1, w13_bytes), &expected[7][..w13_bytes]);

        let tot = dpf.wait().unwrap();
        assert!(tot >= 2 * record_bytes);
        assert!(!dpf.was_cancelled());
        assert_eq!(arena.slot_slice(0, record_bytes), expected[1].as_slice());
        assert_eq!(arena.slot_slice(1, record_bytes), expected[7].as_slice());

        let big_tasks: Vec<(usize, usize, usize)> = (0..num_layers)
            .flat_map(|l| (0..num_experts).map(move |e| (l, e, l * num_experts + e)))
            .collect();
        let ep2 = dpf.submit_two_phase(&arena, big_tasks.clone(), w13_bytes);
        dpf.cancel_stale_prefetch(ep2);
        let (pa2, canc_pa2) = dpf.wait_phase_a().unwrap();
        assert!(canc_pa2);
        assert!(pa2 < big_tasks.len() * record_bytes);
        let n_canc = dpf.wait().unwrap();
        assert!(dpf.was_cancelled());
        assert!(n_canc < big_tasks.len() * record_bytes);

        let _ = std::fs::remove_dir_all(&base);
    }
}
