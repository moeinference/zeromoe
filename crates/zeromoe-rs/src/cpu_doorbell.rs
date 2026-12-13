//! Persistent SIMD Worker Pool woken via Atomic Epoch Doorbell (`DoorbellCpuMoePool`).
//!
//! Designed for desktop DDR5 + discrete PCIe GPUs (`ik #3095`):
//! - Persistent OS worker threads sleep on an atomic epoch doorbell (`<3 us` wake via short spin + condvar).
//! - Executes Group-64 `2-bit` (`Hi`), `3-bit` (`Hi+Mid`), and `4-bit` (`INT4`) MoE `W13 + SwiGLU + W2`
//!   projections across NEON (`aarch64`), AVX2/FMA (`x86_64`), or scalar fallback.
//! - Holds `dma_paused = true` strictly throughout every active CPU burst (`Review Focus #5`) so async
//!   H2D `ClassLRU` PCIe promotions yield host DRAM bandwidth to the CPU MoE split.

use half::f16;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const GROUP_SIZE: usize = 64;
const ROW_TILE: usize = 16;

#[derive(Clone, Copy)]
struct SyncConstPtr<T>(*const T);
unsafe impl<T> Send for SyncConstPtr<T> {}
unsafe impl<T> Sync for SyncConstPtr<T> {}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum BurstPhase {
    W13SwiGlu = 1,
    W2Proj = 2,
}

struct ActiveJob {
    phase: BurstPhase,
    bits: u8,
    hidden_dim: usize,
    inter_dim: usize,
    total_tasks: usize,
    // Borrowed strictly for the duration of a single `dispatch_burst` call:
    x_ptr: SyncConstPtr<f32>,
    x_gsums_ptr: SyncConstPtr<f32>,
    token_idx_ptr: SyncConstPtr<usize>,
    expert_idx_ptr: SyncConstPtr<usize>,
    router_w_ptr: SyncConstPtr<f32>,
    w13_q_ptr: SyncConstPtr<u32>,
    w13_mid_ptr: SyncConstPtr<u32>,
    w13_s_ptr: SyncConstPtr<u16>,
    w13_z_ptr: SyncConstPtr<u16>,
    w2_q_ptr: SyncConstPtr<u32>,
    w2_mid_ptr: SyncConstPtr<u32>,
    w2_s_ptr: SyncConstPtr<u16>,
    w2_z_ptr: SyncConstPtr<u16>,
    mid_act_ptr: SyncMutPtr<f32>,
    mid_gsums_ptr: SyncMutPtr<f32>,
    assign_out_ptr: SyncMutPtr<f32>,
}

struct DoorbellShared {
    num_threads: usize,
    epoch: AtomicU64,
    shutdown: AtomicBool,
    dma_paused: AtomicBool,
    dma_pause_count: AtomicU64,
    dma_violation: AtomicBool,
    next_task: AtomicUsize,
    remaining_workers: AtomicUsize,
    job_ptr: AtomicPtr<ActiveJob>,
    wake_mu: Mutex<()>,
    wake_cvar: Condvar,
}

impl DoorbellShared {
    fn execute_active_job(&self) {
        let j_ptr = self.job_ptr.load(Ordering::Acquire);
        if j_ptr.is_null() {
            return;
        }
        // SAFETY: `j_ptr` points to a stack-pinned `ActiveJob` inside `dispatch_phase` which does not
        // return until `remaining_workers` drops to 0.
        let job = unsafe { &*j_ptr };
        loop {
            let task_id = self.next_task.fetch_add(1, Ordering::Relaxed);
            if task_id >= job.total_tasks {
                break;
            }
            if !self.dma_paused.load(Ordering::SeqCst) {
                self.dma_violation.store(true, Ordering::SeqCst);
            }
            unsafe {
                run_job_task(job, task_id);
            }
            if !self.dma_paused.load(Ordering::SeqCst) {
                self.dma_violation.store(true, Ordering::SeqCst);
            }
        }
    }
}

struct DmaPauseGuard<'a> {
    shared: &'a DoorbellShared,
}

impl<'a> DmaPauseGuard<'a> {
    fn enter(shared: &'a DoorbellShared) -> Self {
        shared.dma_violation.store(false, Ordering::SeqCst);
        shared.dma_paused.store(true, Ordering::SeqCst);
        shared.dma_pause_count.fetch_add(1, Ordering::Relaxed);
        Self { shared }
    }
}

impl Drop for DmaPauseGuard<'_> {
    fn drop(&mut self) {
        while self.shared.remaining_workers.load(Ordering::Acquire) != 0 {
            thread::yield_now();
        }
        self.shared.job_ptr.store(std::ptr::null_mut(), Ordering::SeqCst);
        self.shared.dma_paused.store(false, Ordering::SeqCst);
    }
}

/// Persistent worker pool woken via atomic epoch doorbell (`<3 us` latency) with H2D DMA pause guard.
pub struct DoorbellCpuMoePool {
    shared: Arc<DoorbellShared>,
    workers: Vec<JoinHandle<()>>,
    dispatch_lock: Mutex<()>,
}

impl DoorbellCpuMoePool {
    pub fn new(num_threads: usize) -> Self {
        let n_threads = if num_threads == 0 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 16)
        } else {
            num_threads.clamp(1, 64)
        };

        let shared = Arc::new(DoorbellShared {
            num_threads: n_threads,
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            dma_paused: AtomicBool::new(false),
            dma_pause_count: AtomicU64::new(0),
            dma_violation: AtomicBool::new(false),
            next_task: AtomicUsize::new(0),
            remaining_workers: AtomicUsize::new(0),
            job_ptr: AtomicPtr::new(std::ptr::null_mut()),
            wake_mu: Mutex::new(()),
            wake_cvar: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let sh = Arc::clone(&shared);
            let handle = thread::spawn(move || worker_loop(sh));
            workers.push(handle);
        }

        Self {
            shared,
            workers,
            dispatch_lock: Mutex::new(()),
        }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    pub fn active_epoch(&self) -> u64 {
        self.shared.epoch.load(Ordering::Acquire)
    }

    pub fn is_dma_paused(&self) -> bool {
        self.shared.dma_paused.load(Ordering::SeqCst)
    }

    pub fn dma_pause_count(&self) -> u64 {
        self.shared.dma_pause_count.load(Ordering::Relaxed)
    }

    fn dispatch_phase(&self, job: &ActiveJob) {
        self.shared
            .job_ptr
            .store(job as *const ActiveJob as *mut ActiveJob, Ordering::Release);
        self.shared.next_task.store(0, Ordering::Relaxed);
        self.shared
            .remaining_workers
            .store(self.shared.num_threads, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);

        {
            let _g = self.shared.wake_mu.lock().expect("wake_mu poisoned");
            self.shared.wake_cvar.notify_all();
        }

        let mut spins = 0u32;
        while self.shared.remaining_workers.load(Ordering::Acquire) != 0 {
            if spins < 512 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
        self.shared.job_ptr.store(std::ptr::null_mut(), Ordering::SeqCst);
    }

    /// Execute `W13 + SwiGLU + W2` across persistent doorbell threads while holding `dma_paused = true`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_cold_experts(
        &self,
        x_f32: &[f32],
        num_tokens: usize,
        token_indices: &[usize],
        expert_indices: &[usize],
        router_weights: &[f32],
        hidden_dim: usize,
        inter_dim: usize,
        num_experts: usize,
        bits: u8,
        w13_q: &[u32],
        w13_s: &[u16],
        w13_z: &[u16],
        w2_q: &[u32],
        w2_s: &[u16],
        w2_z: &[u16],
        w13_mid: Option<&[u32]>,
        w2_mid: Option<&[u32]>,
    ) -> Result<Vec<f32>, String> {
        let (out, _) = self.run_cold_experts_internal(
            x_f32,
            num_tokens,
            token_indices,
            expert_indices,
            router_weights,
            hidden_dim,
            inter_dim,
            num_experts,
            bits,
            w13_q,
            w13_s,
            w13_z,
            w2_q,
            w2_s,
            w2_z,
            w13_mid,
            w2_mid,
            false,
        )?;
        Ok(out)
    }

    /// Same as `run_cold_experts`, while concurrently probing `is_dma_paused()` from a dedicated watcher
    /// thread across the entire active CPU burst (`Review Focus #5`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_cold_experts_with_dma_probe(
        &self,
        x_f32: &[f32],
        num_tokens: usize,
        token_indices: &[usize],
        expert_indices: &[usize],
        router_weights: &[f32],
        hidden_dim: usize,
        inter_dim: usize,
        num_experts: usize,
        bits: u8,
        w13_q: &[u32],
        w13_s: &[u16],
        w13_z: &[u16],
        w2_q: &[u32],
        w2_s: &[u16],
        w2_z: &[u16],
        w13_mid: Option<&[u32]>,
        w2_mid: Option<&[u32]>,
    ) -> Result<(Vec<f32>, bool), String> {
        self.run_cold_experts_internal(
            x_f32,
            num_tokens,
            token_indices,
            expert_indices,
            router_weights,
            hidden_dim,
            inter_dim,
            num_experts,
            bits,
            w13_q,
            w13_s,
            w13_z,
            w2_q,
            w2_s,
            w2_z,
            w13_mid,
            w2_mid,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cold_experts_internal(
        &self,
        x_f32: &[f32],
        num_tokens: usize,
        token_indices: &[usize],
        expert_indices: &[usize],
        router_weights: &[f32],
        hidden_dim: usize,
        inter_dim: usize,
        num_experts: usize,
        bits: u8,
        w13_q: &[u32],
        w13_s: &[u16],
        w13_z: &[u16],
        w2_q: &[u32],
        w2_s: &[u16],
        w2_z: &[u16],
        w13_mid: Option<&[u32]>,
        w2_mid: Option<&[u32]>,
        with_probe: bool,
    ) -> Result<(Vec<f32>, bool), String> {
        if hidden_dim == 0 || hidden_dim % GROUP_SIZE != 0 {
            return Err("hidden_dim must be a positive multiple of 64".to_string());
        }
        if inter_dim == 0 || inter_dim % GROUP_SIZE != 0 {
            return Err("inter_dim must be a positive multiple of 64".to_string());
        }
        if !matches!(bits, 2 | 3 | 4) {
            return Err(format!("Unsupported bits={bits}; expected 2, 3, or 4"));
        }
        if x_f32.len() != num_tokens * hidden_dim {
            return Err("x_f32 length mismatch".to_string());
        }
        let n_assign = token_indices.len();
        if expert_indices.len() != n_assign || router_weights.len() != n_assign {
            return Err("token_indices, expert_indices, and router_weights lengths must match".to_string());
        }
        for &t in token_indices {
            if t >= num_tokens {
                return Err(format!("token index {t} out of range (num_tokens={num_tokens})"));
            }
        }
        for &e in expert_indices {
            if e >= num_experts {
                return Err(format!("expert index {e} out of range (num_experts={num_experts})"));
            }
        }

        let k_groups = hidden_dim / GROUP_SIZE;
        let n_groups = inter_dim / GROUP_SIZE;
        let w13_words_per_row = if bits == 4 { hidden_dim / 8 } else { hidden_dim / 16 };
        let w2_words_per_row = if bits == 4 { inter_dim / 8 } else { inter_dim / 16 };

        if w13_q.len() != num_experts * 2 * inter_dim * w13_words_per_row {
            return Err("w13_q length mismatch".to_string());
        }
        if w13_s.len() != num_experts * 2 * inter_dim * k_groups
            || w13_z.len() != num_experts * 2 * inter_dim * k_groups
        {
            return Err("w13_s/w13_z length mismatch".to_string());
        }
        if w2_q.len() != num_experts * hidden_dim * w2_words_per_row {
            return Err("w2_q length mismatch".to_string());
        }
        if w2_s.len() != num_experts * hidden_dim * n_groups
            || w2_z.len() != num_experts * hidden_dim * n_groups
        {
            return Err("w2_s/w2_z length mismatch".to_string());
        }

        let (w13_mid_ptr, w2_mid_ptr) = if bits == 3 {
            let m13 = w13_mid.ok_or_else(|| "bits=3 requires w13_mid".to_string())?;
            let m2 = w2_mid.ok_or_else(|| "bits=3 requires w2_mid".to_string())?;
            if m13.len() != num_experts * 2 * inter_dim * (hidden_dim / 32) {
                return Err("w13_mid length mismatch".to_string());
            }
            if m2.len() != num_experts * hidden_dim * (inter_dim / 32) {
                return Err("w2_mid length mismatch".to_string());
            }
            (m13.as_ptr(), m2.as_ptr())
        } else {
            (std::ptr::null(), std::ptr::null())
        };

        let mut out = vec![0.0f32; num_tokens * hidden_dim];
        if n_assign == 0 || num_tokens == 0 {
            return Ok((out, false));
        }

        // Precompute Group-64 sums of each input token vector once.
        let mut x_gsums = vec![0.0f32; num_tokens * k_groups];
        for t in 0..num_tokens {
            let x_row = &x_f32[t * hidden_dim..(t + 1) * hidden_dim];
            for g in 0..k_groups {
                let mut s = 0.0f32;
                let base = g * GROUP_SIZE;
                for j in 0..GROUP_SIZE {
                    s += x_row[base + j];
                }
                x_gsums[t * k_groups + g] = s;
            }
        }

        let mut mid_act = vec![0.0f32; n_assign * inter_dim];
        let mut mid_gsums = vec![0.0f32; n_assign * n_groups];
        let mut assign_out = vec![0.0f32; n_assign * hidden_dim];

        let _dispatch_guard = self.dispatch_lock.lock().expect("dispatch_lock poisoned");
        let _dma_guard = DmaPauseGuard::enter(&self.shared);

        let n_tiles_p1 = inter_dim.div_ceil(ROW_TILE);
        let n_tiles_p2 = hidden_dim.div_ceil(ROW_TILE);

        let job_p1 = ActiveJob {
            phase: BurstPhase::W13SwiGlu,
            bits,
            hidden_dim,
            inter_dim,
            total_tasks: n_assign * n_tiles_p1,
            x_ptr: SyncConstPtr(x_f32.as_ptr()),
            x_gsums_ptr: SyncConstPtr(x_gsums.as_ptr()),
            token_idx_ptr: SyncConstPtr(token_indices.as_ptr()),
            expert_idx_ptr: SyncConstPtr(expert_indices.as_ptr()),
            router_w_ptr: SyncConstPtr(router_weights.as_ptr()),
            w13_q_ptr: SyncConstPtr(w13_q.as_ptr()),
            w13_mid_ptr: SyncConstPtr(w13_mid_ptr),
            w13_s_ptr: SyncConstPtr(w13_s.as_ptr()),
            w13_z_ptr: SyncConstPtr(w13_z.as_ptr()),
            w2_q_ptr: SyncConstPtr(w2_q.as_ptr()),
            w2_mid_ptr: SyncConstPtr(w2_mid_ptr),
            w2_s_ptr: SyncConstPtr(w2_s.as_ptr()),
            w2_z_ptr: SyncConstPtr(w2_z.as_ptr()),
            mid_act_ptr: SyncMutPtr(mid_act.as_mut_ptr()),
            mid_gsums_ptr: SyncMutPtr(mid_gsums.as_mut_ptr()),
            assign_out_ptr: SyncMutPtr(assign_out.as_mut_ptr()),
        };

        let job_p2 = ActiveJob {
            phase: BurstPhase::W2Proj,
            total_tasks: n_assign * n_tiles_p2,
            ..job_p1
        };

        let mut all_paused = true;
        if with_probe {
            let burst_done = AtomicBool::new(false);
            let probe_ready = AtomicBool::new(false);
            let probe_all_paused = AtomicBool::new(true);
            let probe_samples = AtomicU64::new(0);
            thread::scope(|s| {
                let sh_ref = &self.shared;
                let done_ref = &burst_done;
                let ready_ref = &probe_ready;
                let paused_ref = &probe_all_paused;
                let samples_ref = &probe_samples;
                s.spawn(move || {
                    let p0 = sh_ref.dma_paused.load(Ordering::SeqCst);
                    if !p0 {
                        paused_ref.store(false, Ordering::SeqCst);
                    }
                    samples_ref.fetch_add(1, Ordering::Relaxed);
                    ready_ref.store(true, Ordering::Release);
                    while !done_ref.load(Ordering::Acquire) {
                        let p = sh_ref.dma_paused.load(Ordering::SeqCst);
                        if !p {
                            paused_ref.store(false, Ordering::SeqCst);
                        }
                        samples_ref.fetch_add(1, Ordering::Relaxed);
                        std::hint::spin_loop();
                    }
                });

                while !probe_ready.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                self.dispatch_phase(&job_p1);
                compute_mid_group_sums(&mid_act, &mut mid_gsums, n_assign, inter_dim);
                self.dispatch_phase(&job_p2);
                reduce_assignments(&assign_out, token_indices, hidden_dim, &mut out);

                burst_done.store(true, Ordering::Release);
            });
            all_paused = probe_all_paused.load(Ordering::SeqCst)
                && probe_samples.load(Ordering::Relaxed) > 0
                && !self.shared.dma_violation.load(Ordering::SeqCst);
        } else {
            self.dispatch_phase(&job_p1);
            compute_mid_group_sums(&mid_act, &mut mid_gsums, n_assign, inter_dim);
            self.dispatch_phase(&job_p2);
            reduce_assignments(&assign_out, token_indices, hidden_dim, &mut out);
        }

        drop(_dma_guard);
        drop(_dispatch_guard);
        Ok((out, all_paused))
    }
}

impl Drop for DoorbellCpuMoePool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        {
            let _g = self.shared.wake_mu.lock().expect("wake_mu poisoned");
            self.shared.wake_cvar.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: Arc<DoorbellShared>) {
    let mut local_epoch = 0u64;
    loop {
        let mut spins = 0u32;
        while shared.epoch.load(Ordering::Acquire) == local_epoch {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let guard = shared.wake_mu.lock().expect("wake_mu poisoned");
                let _unused = shared
                    .wake_cvar
                    .wait_while(guard, |_| {
                        shared.epoch.load(Ordering::Acquire) == local_epoch
                            && !shared.shutdown.load(Ordering::Acquire)
                    })
                    .expect("wake_cvar wait failed");
                break;
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        let new_epoch = shared.epoch.load(Ordering::Acquire);
        if new_epoch == local_epoch {
            continue;
        }
        local_epoch = new_epoch;
        shared.execute_active_job();
        shared.remaining_workers.fetch_sub(1, Ordering::Release);
    }
}

fn compute_mid_group_sums(mid_act: &[f32], mid_gsums: &mut [f32], n_assign: usize, inter_dim: usize) {
    let n_groups = inter_dim / GROUP_SIZE;
    for a in 0..n_assign {
        let row = &mid_act[a * inter_dim..(a + 1) * inter_dim];
        for g in 0..n_groups {
            let mut s = 0.0f32;
            let base = g * GROUP_SIZE;
            for j in 0..GROUP_SIZE {
                s += row[base + j];
            }
            mid_gsums[a * n_groups + g] = s;
        }
    }
}

fn reduce_assignments(assign_out: &[f32], token_indices: &[usize], hidden_dim: usize, out: &mut [f32]) {
    for (a, &t_idx) in token_indices.iter().enumerate() {
        let src = &assign_out[a * hidden_dim..(a + 1) * hidden_dim];
        let dst = &mut out[t_idx * hidden_dim..(t_idx + 1) * hidden_dim];
        for j in 0..hidden_dim {
            dst[j] += src[j];
        }
    }
}

#[inline(always)]
unsafe fn run_job_task(job: &ActiveJob, task_id: usize) {
    match job.phase {
        BurstPhase::W13SwiGlu => {
            let n_tiles = job.inter_dim.div_ceil(ROW_TILE);
            let a = task_id / n_tiles;
            let tile_idx = task_id % n_tiles;
            let r_start = tile_idx * ROW_TILE;
            let r_end = (r_start + ROW_TILE).min(job.inter_dim);

            let t_idx = *job.token_idx_ptr.0.add(a);
            let e_idx = *job.expert_idx_ptr.0.add(a);
            let k = job.hidden_dim;
            let n = job.inter_dim;
            let k_groups = k / GROUP_SIZE;
            let words_per_row = if job.bits == 4 { k / 8 } else { k / 16 };
            let mid_words_per_row = k / 32;

            let x_ptr = job.x_ptr.0.add(t_idx * k);
            let x_gsums_ptr = job.x_gsums_ptr.0.add(t_idx * k_groups);
            let e_w13_row_base = e_idx * 2 * n;

            for r in r_start..r_end {
                let rg = e_w13_row_base + r;
                let ru = e_w13_row_base + n + r;

                let gate = dot_quant_row_g64(
                    job.bits,
                    k_groups,
                    x_ptr,
                    x_gsums_ptr,
                    job.w13_q_ptr.0.add(rg * words_per_row),
                    if job.w13_mid_ptr.0.is_null() {
                        std::ptr::null()
                    } else {
                        job.w13_mid_ptr.0.add(rg * mid_words_per_row)
                    },
                    job.w13_s_ptr.0.add(rg * k_groups),
                    job.w13_z_ptr.0.add(rg * k_groups),
                );
                let up = dot_quant_row_g64(
                    job.bits,
                    k_groups,
                    x_ptr,
                    x_gsums_ptr,
                    job.w13_q_ptr.0.add(ru * words_per_row),
                    if job.w13_mid_ptr.0.is_null() {
                        std::ptr::null()
                    } else {
                        job.w13_mid_ptr.0.add(ru * mid_words_per_row)
                    },
                    job.w13_s_ptr.0.add(ru * k_groups),
                    job.w13_z_ptr.0.add(ru * k_groups),
                );
                let silu_g = gate / (1.0f32 + (-gate).exp());
                *job.mid_act_ptr.0.add(a * n + r) = silu_g * up;
            }
        }
        BurstPhase::W2Proj => {
            let n_tiles = job.hidden_dim.div_ceil(ROW_TILE);
            let a = task_id / n_tiles;
            let tile_idx = task_id % n_tiles;
            let r_start = tile_idx * ROW_TILE;
            let r_end = (r_start + ROW_TILE).min(job.hidden_dim);

            let e_idx = *job.expert_idx_ptr.0.add(a);
            let alpha = *job.router_w_ptr.0.add(a);
            let k = job.hidden_dim;
            let n = job.inter_dim;
            let n_groups = n / GROUP_SIZE;
            let words_per_row = if job.bits == 4 { n / 8 } else { n / 16 };
            let mid_words_per_row = n / 32;

            let mid_ptr = job.mid_act_ptr.0.add(a * n);
            let mid_gsums_ptr = job.mid_gsums_ptr.0.add(a * n_groups);
            let e_w2_row_base = e_idx * k;

            for r in r_start..r_end {
                let row_idx = e_w2_row_base + r;
                let y = dot_quant_row_g64(
                    job.bits,
                    n_groups,
                    mid_ptr,
                    mid_gsums_ptr,
                    job.w2_q_ptr.0.add(row_idx * words_per_row),
                    if job.w2_mid_ptr.0.is_null() {
                        std::ptr::null()
                    } else {
                        job.w2_mid_ptr.0.add(row_idx * mid_words_per_row)
                    },
                    job.w2_s_ptr.0.add(row_idx * n_groups),
                    job.w2_z_ptr.0.add(row_idx * n_groups),
                );
                *job.assign_out_ptr.0.add(a * k + r) = alpha * y;
            }
        }
    }
}

#[inline(always)]
unsafe fn dot_quant_row_g64(
    bits: u8,
    n_groups: usize,
    x_ptr: *const f32,
    x_gsums_ptr: *const f32,
    q_ptr: *const u32,
    mid_ptr: *const u32,
    s_ptr: *const u16,
    z_ptr: *const u16,
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        return dot_quant_row_g64_neon(bits, n_groups, x_ptr, x_gsums_ptr, q_ptr, mid_ptr, s_ptr, z_ptr);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return dot_quant_row_g64_avx2(bits, n_groups, x_ptr, x_gsums_ptr, q_ptr, mid_ptr, s_ptr, z_ptr);
        }
    }
    #[allow(unreachable_code)]
    dot_quant_row_g64_scalar(bits, n_groups, x_ptr, x_gsums_ptr, q_ptr, mid_ptr, s_ptr, z_ptr)
}

#[allow(dead_code)]
#[inline]
unsafe fn dot_quant_row_g64_scalar(
    bits: u8,
    n_groups: usize,
    x_ptr: *const f32,
    x_gsums_ptr: *const f32,
    q_ptr: *const u32,
    mid_ptr: *const u32,
    s_ptr: *const u16,
    z_ptr: *const u16,
) -> f32 {
    let mut total = 0.0f32;
    match bits {
        4 => {
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let qg = q_ptr.add(g * 8);
                let mut dot_q = 0.0f32;
                for w in 0..8 {
                    let word = *qg.add(w);
                    let base = w * 8;
                    for j in 0..8 {
                        let q = ((word >> (4 * j)) & 0xF) as f32;
                        dot_q += q * (*xg.add(base + j));
                    }
                }
                total += z * x_sum + s4 * dot_q;
            }
        }
        3 => {
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let hg = q_ptr.add(g * 4);
                let mg = mid_ptr.add(g * 2);
                let mut dot_q = 0.0f32;
                for half_g in 0..2 {
                    let mw = *mg.add(half_g);
                    for sub in 0..2 {
                        let hw = *hg.add(half_g * 2 + sub);
                        let m16 = (mw >> (16 * sub)) & 0xFFFF;
                        let base = half_g * 32 + sub * 16;
                        for j in 0..16 {
                            let q_hi = (hw >> (2 * j)) & 0x3;
                            let q_mid = (m16 >> j) & 0x1;
                            let q3 = ((q_hi << 1) | q_mid) as f32;
                            dot_q += q3 * (*xg.add(base + j));
                        }
                    }
                }
                total += (z + 0.5 * s4) * x_sum + (2.0 * s4) * dot_q;
            }
        }
        _ => {
            // bits == 2
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let hg = q_ptr.add(g * 4);
                let mut dot_q = 0.0f32;
                for w in 0..4 {
                    let word = *hg.add(w);
                    let base = w * 16;
                    for j in 0..16 {
                        let q_hi = ((word >> (2 * j)) & 0x3) as f32;
                        dot_q += q_hi * (*xg.add(base + j));
                    }
                }
                total += (z + 1.5 * s4) * x_sum + (4.0 * s4) * dot_q;
            }
        }
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_quant_row_g64_neon(
    bits: u8,
    n_groups: usize,
    x_ptr: *const f32,
    x_gsums_ptr: *const f32,
    q_ptr: *const u32,
    mid_ptr: *const u32,
    s_ptr: *const u16,
    z_ptr: *const u16,
) -> f32 {
    use std::arch::aarch64::*;

    const SH4_0: [i32; 4] = [0, -4, -8, -12];
    const SH4_1: [i32; 4] = [-16, -20, -24, -28];
    const SH2_0: [i32; 4] = [0, -2, -4, -6];
    const SH2_1: [i32; 4] = [-8, -10, -12, -14];
    const SH2_2: [i32; 4] = [-16, -18, -20, -22];
    const SH2_3: [i32; 4] = [-24, -26, -28, -30];
    const SH1_0: [i32; 4] = [0, -1, -2, -3];
    const SH1_1: [i32; 4] = [-4, -5, -6, -7];
    const SH1_2: [i32; 4] = [-8, -9, -10, -11];
    const SH1_3: [i32; 4] = [-12, -13, -14, -15];

    let mut total = 0.0f32;
    match bits {
        4 => {
            let sh0 = vld1q_s32(SH4_0.as_ptr());
            let sh1 = vld1q_s32(SH4_1.as_ptr());
            let mask = vdupq_n_u32(0xF);
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let qg = q_ptr.add(g * 8);
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                for w in 0..8 {
                    let wv = vdupq_n_u32(*qg.add(w));
                    let q0 = vcvtq_f32_u32(vandq_u32(vshlq_u32(wv, sh0), mask));
                    let q1 = vcvtq_f32_u32(vandq_u32(vshlq_u32(wv, sh1), mask));
                    let xp = xg.add(w * 8);
                    acc0 = vfmaq_f32(acc0, q0, vld1q_f32(xp));
                    acc1 = vfmaq_f32(acc1, q1, vld1q_f32(xp.add(4)));
                }
                let dot_q = vaddvq_f32(vaddq_f32(acc0, acc1));
                total += z * x_sum + s4 * dot_q;
            }
        }
        3 => {
            let sh2_0 = vld1q_s32(SH2_0.as_ptr());
            let sh2_1 = vld1q_s32(SH2_1.as_ptr());
            let sh2_2 = vld1q_s32(SH2_2.as_ptr());
            let sh2_3 = vld1q_s32(SH2_3.as_ptr());
            let sh1_0 = vld1q_s32(SH1_0.as_ptr());
            let sh1_1 = vld1q_s32(SH1_1.as_ptr());
            let sh1_2 = vld1q_s32(SH1_2.as_ptr());
            let sh1_3 = vld1q_s32(SH1_3.as_ptr());
            let mask2 = vdupq_n_u32(0x3);
            let mask1 = vdupq_n_u32(0x1);
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let hg = q_ptr.add(g * 4);
                let mg = mid_ptr.add(g * 2);
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                for half_g in 0..2 {
                    let mw = *mg.add(half_g);
                    for sub in 0..2 {
                        let hw = vdupq_n_u32(*hg.add(half_g * 2 + sub));
                        let m16 = vdupq_n_u32((mw >> (16 * sub)) & 0xFFFF);
                        let xp = xg.add(half_g * 32 + sub * 16);

                        let q0 = vorrq_u32(
                            vshlq_n_u32::<1>(vandq_u32(vshlq_u32(hw, sh2_0), mask2)),
                            vandq_u32(vshlq_u32(m16, sh1_0), mask1),
                        );
                        let q1 = vorrq_u32(
                            vshlq_n_u32::<1>(vandq_u32(vshlq_u32(hw, sh2_1), mask2)),
                            vandq_u32(vshlq_u32(m16, sh1_1), mask1),
                        );
                        let q2 = vorrq_u32(
                            vshlq_n_u32::<1>(vandq_u32(vshlq_u32(hw, sh2_2), mask2)),
                            vandq_u32(vshlq_u32(m16, sh1_2), mask1),
                        );
                        let q3 = vorrq_u32(
                            vshlq_n_u32::<1>(vandq_u32(vshlq_u32(hw, sh2_3), mask2)),
                            vandq_u32(vshlq_u32(m16, sh1_3), mask1),
                        );
                        acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(q0), vld1q_f32(xp));
                        acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(q1), vld1q_f32(xp.add(4)));
                        acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(q2), vld1q_f32(xp.add(8)));
                        acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(q3), vld1q_f32(xp.add(12)));
                    }
                }
                let dot_q = vaddvq_f32(vaddq_f32(acc0, acc1));
                total += (z + 0.5 * s4) * x_sum + (2.0 * s4) * dot_q;
            }
        }
        _ => {
            let sh0 = vld1q_s32(SH2_0.as_ptr());
            let sh1 = vld1q_s32(SH2_1.as_ptr());
            let sh2 = vld1q_s32(SH2_2.as_ptr());
            let sh3 = vld1q_s32(SH2_3.as_ptr());
            let mask = vdupq_n_u32(0x3);
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let hg = q_ptr.add(g * 4);
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                for w in 0..4 {
                    let wv = vdupq_n_u32(*hg.add(w));
                    let xp = xg.add(w * 16);
                    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vandq_u32(vshlq_u32(wv, sh0), mask)), vld1q_f32(xp));
                    acc1 = vfmaq_f32(
                        acc1,
                        vcvtq_f32_u32(vandq_u32(vshlq_u32(wv, sh1), mask)),
                        vld1q_f32(xp.add(4)),
                    );
                    acc0 = vfmaq_f32(
                        acc0,
                        vcvtq_f32_u32(vandq_u32(vshlq_u32(wv, sh2), mask)),
                        vld1q_f32(xp.add(8)),
                    );
                    acc1 = vfmaq_f32(
                        acc1,
                        vcvtq_f32_u32(vandq_u32(vshlq_u32(wv, sh3), mask)),
                        vld1q_f32(xp.add(12)),
                    );
                }
                let dot_q = vaddvq_f32(vaddq_f32(acc0, acc1));
                total += (z + 1.5 * s4) * x_sum + (4.0 * s4) * dot_q;
            }
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_quant_row_g64_avx2(
    bits: u8,
    n_groups: usize,
    x_ptr: *const f32,
    x_gsums_ptr: *const f32,
    q_ptr: *const u32,
    mid_ptr: *const u32,
    s_ptr: *const u16,
    z_ptr: *const u16,
) -> f32 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    let mut total = 0.0f32;
    match bits {
        4 => {
            let sh4 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
            let mask4 = _mm256_set1_epi32(0xF);
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let qg = q_ptr.add(g * 8);
                let mut acc = _mm256_setzero_ps();
                for w in 0..8 {
                    let wv = _mm256_set1_epi32(*qg.add(w) as i32);
                    let qv = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(wv, sh4), mask4));
                    let xv = _mm256_loadu_ps(xg.add(w * 8));
                    acc = _mm256_fmadd_ps(qv, xv, acc);
                }
                total += z * x_sum + s4 * hsum256(acc);
            }
        }
        3 => {
            let sh2_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            let sh2_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
            let sh1_lo = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let sh1_hi = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
            let mask2 = _mm256_set1_epi32(0x3);
            let mask1 = _mm256_set1_epi32(0x1);
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let hg = q_ptr.add(g * 4);
                let mg = mid_ptr.add(g * 2);
                let mut acc = _mm256_setzero_ps();
                for half_g in 0..2 {
                    let mw = *mg.add(half_g);
                    for sub in 0..2 {
                        let hw = _mm256_set1_epi32(*hg.add(half_g * 2 + sub) as i32);
                        let m16 = _mm256_set1_epi32(((mw >> (16 * sub)) & 0xFFFF) as i32);
                        let xp = xg.add(half_g * 32 + sub * 16);

                        let q_lo = _mm256_or_si256(
                            _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(hw, sh2_lo), mask2), 1),
                            _mm256_and_si256(_mm256_srlv_epi32(m16, sh1_lo), mask1),
                        );
                        let q_hi = _mm256_or_si256(
                            _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(hw, sh2_hi), mask2), 1),
                            _mm256_and_si256(_mm256_srlv_epi32(m16, sh1_hi), mask1),
                        );
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q_lo), _mm256_loadu_ps(xp), acc);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q_hi), _mm256_loadu_ps(xp.add(8)), acc);
                    }
                }
                total += (z + 0.5 * s4) * x_sum + (2.0 * s4) * hsum256(acc);
            }
        }
        _ => {
            let sh2_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            let sh2_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
            let mask2 = _mm256_set1_epi32(0x3);
            for g in 0..n_groups {
                let s4 = f16::from_bits(*s_ptr.add(g)).to_f32();
                let z = f16::from_bits(*z_ptr.add(g)).to_f32();
                let x_sum = *x_gsums_ptr.add(g);
                let xg = x_ptr.add(g * GROUP_SIZE);
                let hg = q_ptr.add(g * 4);
                let mut acc = _mm256_setzero_ps();
                for w in 0..4 {
                    let hw = _mm256_set1_epi32(*hg.add(w) as i32);
                    let xp = xg.add(w * 16);
                    let q_lo = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(hw, sh2_lo), mask2));
                    let q_hi = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(hw, sh2_hi), mask2));
                    acc = _mm256_fmadd_ps(q_lo, _mm256_loadu_ps(xp), acc);
                    acc = _mm256_fmadd_ps(q_hi, _mm256_loadu_ps(xp.add(8)), acc);
                }
                total += (z + 1.5 * s4) * x_sum + (4.0 * s4) * hsum256(acc);
            }
        }
    }
    total
}

/// Pack `[num_rows, in_dim]` float32 weights into Group-64 `Hi + Mid` (`3-bit`: `2b + 1b`) planes.
pub fn pack_hi_mid_g64_f32(
    weights: &[f32],
    num_rows: usize,
    in_dim: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u16>, Vec<u16>) {
    assert_eq!(weights.len(), num_rows * in_dim);
    assert_eq!(in_dim % GROUP_SIZE, 0, "in_dim must be divisible by 64");

    let groups_per_row = in_dim / GROUP_SIZE;
    let hi_words_per_row = in_dim / 16;
    let mid_words_per_row = in_dim / 32;

    let mut hi_words = vec![0u32; num_rows * hi_words_per_row];
    let mut mid_words = vec![0u32; num_rows * mid_words_per_row];
    let mut scales_f16 = vec![0u16; num_rows * groups_per_row];
    let mut zeros_f16 = vec![0u16; num_rows * groups_per_row];

    for r in 0..num_rows {
        let src_row = &weights[r * in_dim..(r + 1) * in_dim];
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
            scales_f16[r * groups_per_row + g] = s_h.to_bits();
            zeros_f16[r * groups_per_row + g] = z_h.to_bits();

            let s_val = s_h.to_f32().max(1e-7);
            let z_val = z_h.to_f32();
            let inv_s = 1.0 / s_val;

            let mut qs = [0u32; GROUP_SIZE];
            for i in 0..GROUP_SIZE {
                qs[i] = ((grp[i] - z_val) * inv_s).round().clamp(0.0, 15.0) as u32;
            }
            for w_idx in 0..4 {
                let mut h_acc = 0u32;
                let base = w_idx * 16;
                for j in 0..16 {
                    let qh = (qs[base + j] >> 2) & 0x3;
                    h_acc |= qh << (2 * j);
                }
                hi_words[r * hi_words_per_row + g * 4 + w_idx] = h_acc;
            }
            for w_idx in 0..2 {
                let mut m_acc = 0u32;
                let base = w_idx * 32;
                for j in 0..32 {
                    let qm = (qs[base + j] >> 1) & 0x1;
                    m_acc |= qm << j;
                }
                mid_words[r * mid_words_per_row + g * 2 + w_idx] = m_acc;
            }
        }
    }

    (hi_words, mid_words, scales_f16, zeros_f16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitplane_simd::{dequant_cold_hi2_g64_f32, dequant_int4_g64_f32, pack_2plus2_g64_f32, pack_int4_g64_f32};

    fn dequant_3bit_ref(hi: &[u32], mid: &[u32], sc: &[u16], zr: &[u16], rows: usize, in_dim: usize) -> Vec<f32> {
        let gpr = in_dim / GROUP_SIZE;
        let hwpr = in_dim / 16;
        let mwpr = in_dim / 32;
        let mut out = vec![0.0f32; rows * in_dim];
        for r in 0..rows {
            for g in 0..gpr {
                let s4 = f16::from_bits(sc[r * gpr + g]).to_f32();
                let z = f16::from_bits(zr[r * gpr + g]).to_f32();
                for idx in 0..GROUP_SIZE {
                    let q_hi = (hi[r * hwpr + g * 4 + idx / 16] >> (2 * (idx % 16))) & 0x3;
                    let q_mid = (mid[r * mwpr + g * 2 + idx / 32] >> (idx % 32)) & 0x1;
                    let q3 = ((q_hi << 1) | q_mid) as f32;
                    out[r * in_dim + g * GROUP_SIZE + idx] = z + s4 * (2.0 * q3 + 0.5);
                }
            }
        }
        out
    }

    #[test]
    fn test_doorbell_pool_2_3_4bit_and_dma_pause_probe() {
        let k = 128usize;
        let n = 64usize;
        let num_experts = 3usize;
        let num_tokens = 2usize;

        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f32 = |scale: f32| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 32) as f32) / (u32::MAX as f32) - 0.5;
            u * scale
        };

        let x: Vec<f32> = (0..num_tokens * k).map(|_| next_f32(1.0)).collect();
        let w13_raw: Vec<f32> = (0..num_experts * 2 * n * k).map(|_| next_f32(0.2)).collect();
        let w2_raw: Vec<f32> = (0..num_experts * k * n).map(|_| next_f32(0.2)).collect();

        let token_idx = [0usize, 0, 1];
        let expert_idx = [0usize, 2, 1];
        let r_weights = [0.6f32, 0.4, 0.85];

        let pool = DoorbellCpuMoePool::new(4);
        assert!(!pool.is_dma_paused());

        for bits in [2u8, 3u8, 4u8] {
            let (w13_q, w13_mid, w13_s, w13_z, w13_ref) = match bits {
                4 => {
                    let (q, s, z) = pack_int4_g64_f32(&w13_raw, num_experts * 2 * n, k);
                    let r = dequant_int4_g64_f32(&q, &s, &z, num_experts * 2 * n, k);
                    (q, None, s, z, r)
                }
                3 => {
                    let (q, m, s, z) = pack_hi_mid_g64_f32(&w13_raw, num_experts * 2 * n, k);
                    let r = dequant_3bit_ref(&q, &m, &s, &z, num_experts * 2 * n, k);
                    (q, Some(m), s, z, r)
                }
                _ => {
                    let p = pack_2plus2_g64_f32(&w13_raw, num_experts * 2 * n, k);
                    let r = dequant_cold_hi2_g64_f32(&p.hi_words, &p.scales_f16, &p.zeros_f16, num_experts * 2 * n, k);
                    (p.hi_words, None, p.scales_f16, p.zeros_f16, r)
                }
            };
            let (w2_q, w2_mid, w2_s, w2_z, w2_ref) = match bits {
                4 => {
                    let (q, s, z) = pack_int4_g64_f32(&w2_raw, num_experts * k, n);
                    let r = dequant_int4_g64_f32(&q, &s, &z, num_experts * k, n);
                    (q, None, s, z, r)
                }
                3 => {
                    let (q, m, s, z) = pack_hi_mid_g64_f32(&w2_raw, num_experts * k, n);
                    let r = dequant_3bit_ref(&q, &m, &s, &z, num_experts * k, n);
                    (q, Some(m), s, z, r)
                }
                _ => {
                    let p = pack_2plus2_g64_f32(&w2_raw, num_experts * k, n);
                    let r = dequant_cold_hi2_g64_f32(&p.hi_words, &p.scales_f16, &p.zeros_f16, num_experts * k, n);
                    (p.hi_words, None, p.scales_f16, p.zeros_f16, r)
                }
            };

            let (out, dma_paused_ok) = pool
                .run_cold_experts_with_dma_probe(
                    &x,
                    num_tokens,
                    &token_idx,
                    &expert_idx,
                    &r_weights,
                    k,
                    n,
                    num_experts,
                    bits,
                    &w13_q,
                    &w13_s,
                    &w13_z,
                    &w2_q,
                    &w2_s,
                    &w2_z,
                    w13_mid.as_deref(),
                    w2_mid.as_deref(),
                )
                .expect("doorbell execution failed");

            assert!(dma_paused_ok, "DMA pause flag dropped during bits={bits} burst");
            assert!(!pool.is_dma_paused());

            // Independent scalar reference
            let mut ref_out = vec![0.0f32; num_tokens * k];
            for a in 0..token_idx.len() {
                let t = token_idx[a];
                let e = expert_idx[a];
                let alpha = r_weights[a];
                let mut h_mid = vec![0.0f32; n];
                for r in 0..n {
                    let mut g_val = 0.0f32;
                    let mut u_val = 0.0f32;
                    for c in 0..k {
                        let xv = x[t * k + c];
                        g_val += w13_ref[(e * 2 * n + r) * k + c] * xv;
                        u_val += w13_ref[(e * 2 * n + n + r) * k + c] * xv;
                    }
                    h_mid[r] = (g_val / (1.0 + (-g_val).exp())) * u_val;
                }
                for r in 0..k {
                    let mut acc = 0.0f32;
                    for c in 0..n {
                        acc += w2_ref[(e * k + r) * n + c] * h_mid[c];
                    }
                    ref_out[t * k + r] += alpha * acc;
                }
            }

            let max_diff = out
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "bits={bits} max_diff={max_diff}");
        }
    }
}
