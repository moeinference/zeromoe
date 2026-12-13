//! PyO3 Python Bindings for `zeromoe._rs` (`ZeroMoE` Rust Systems Core).

pub mod bitplane_simd;
pub mod cpu_doorbell;
pub mod lfu_radix;
pub mod nvme_pool;
pub mod ple_mmap;
pub mod suffix_automaton;

use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::path::PathBuf;

use bitplane_simd::{
    dequant_cold_hi2_g64_f32, dequant_int4_g64_f32, merge_hi_lo_words_to_int4, pack_2plus2_g64_f32,
    pack_int4_g64_f32, pack_moe_octa_units, repack_mlx_q4_switch_layer,
};
use cpu_doorbell::{pack_hi_mid_g64_f32, DoorbellCpuMoePool as RustDoorbellCpuMoePool};
use lfu_radix::{HybridRadixIndex, OnlineLfuTracker};
use nvme_pool::{AlignedArena, AsyncSlabPrefetcher, DirectArenaPrefetcher, NvmeSlabFile, StageBankPacker};
use ple_mmap::PleMmapTable;
use suffix_automaton::TokenSuffixAutomaton;

#[inline]
fn bytes_as_f32(b: &[u8]) -> PyResult<&[f32]> {
    if b.len() % 4 != 0 || (b.as_ptr() as usize) % 4 != 0 {
        return Err(PyValueError::new_err(
            "Expected 4-byte aligned f32 buffer bytes",
        ));
    }
    Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) })
}

#[inline]
fn bytes_as_u32(b: &[u8]) -> PyResult<&[u32]> {
    if b.len() % 4 != 0 || (b.as_ptr() as usize) % 4 != 0 {
        return Err(PyValueError::new_err(
            "Expected 4-byte aligned u32 buffer bytes",
        ));
    }
    Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u32, b.len() / 4) })
}

#[inline]
fn bytes_as_u16(b: &[u8]) -> PyResult<&[u16]> {
    if b.len() % 2 != 0 || (b.as_ptr() as usize) % 2 != 0 {
        return Err(PyValueError::new_err(
            "Expected 2-byte aligned u16 buffer bytes",
        ));
    }
    Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) })
}

#[inline]
fn slice_to_pybytes<'py, T: Copy>(py: Python<'py>, s: &[T]) -> Bound<'py, PyBytes> {
    let byte_len = std::mem::size_of_val(s);
    let ptr = s.as_ptr() as *const u8;
    let raw = unsafe { std::slice::from_raw_parts(ptr, byte_len) };
    PyBytes::new(py, raw)
}

/// Pack `[num_rows, in_dim]` contiguous `f32` bytes into `(hi_u32_bytes, lo_u32_bytes, scale_f16_bytes, zero_f16_bytes)`.
#[pyfunction]
fn py_pack_2plus2_g64<'py>(
    py: Python<'py>,
    weights_f32_bytes: &[u8],
    num_rows: usize,
    in_dim: usize,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    if in_dim == 0 || in_dim % 64 != 0 {
        return Err(PyValueError::new_err("in_dim must be a positive multiple of 64"));
    }
    if weights_f32_bytes.len() != num_rows * in_dim * 4 {
        return Err(PyValueError::new_err("weights_f32_bytes size mismatch"));
    }
    // Copy unaligned or aligned bytes safely if pointer isn't 4-byte aligned
    let planes = if (weights_f32_bytes.as_ptr() as usize) % 4 == 0 {
        let slice = bytes_as_f32(weights_f32_bytes)?;
        py.allow_threads(|| pack_2plus2_g64_f32(slice, num_rows, in_dim))
    } else {
        let mut owned = vec![0.0f32; num_rows * in_dim];
        unsafe {
            std::ptr::copy_nonoverlapping(
                weights_f32_bytes.as_ptr(),
                owned.as_mut_ptr() as *mut u8,
                weights_f32_bytes.len(),
            );
        }
        py.allow_threads(|| pack_2plus2_g64_f32(&owned, num_rows, in_dim))
    };

    Ok((
        slice_to_pybytes(py, &planes.hi_words),
        slice_to_pybytes(py, &planes.lo_words),
        slice_to_pybytes(py, &planes.scales_f16),
        slice_to_pybytes(py, &planes.zeros_f16),
    ))
}

#[pyfunction]
fn py_pack_int4_g64<'py>(
    py: Python<'py>,
    weights_f32_bytes: &[u8],
    num_rows: usize,
    in_dim: usize,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if in_dim == 0 || in_dim % 64 != 0 {
        return Err(PyValueError::new_err("in_dim must be a positive multiple of 64"));
    }
    if weights_f32_bytes.len() != num_rows * in_dim * 4 {
        return Err(PyValueError::new_err("weights_f32_bytes size mismatch"));
    }
    let (q4, sc, zr) = if (weights_f32_bytes.as_ptr() as usize) % 4 == 0 {
        let slice = bytes_as_f32(weights_f32_bytes)?;
        py.allow_threads(|| pack_int4_g64_f32(slice, num_rows, in_dim))
    } else {
        let mut owned = vec![0.0f32; num_rows * in_dim];
        unsafe {
            std::ptr::copy_nonoverlapping(
                weights_f32_bytes.as_ptr(),
                owned.as_mut_ptr() as *mut u8,
                weights_f32_bytes.len(),
            );
        }
        py.allow_threads(|| pack_int4_g64_f32(&owned, num_rows, in_dim))
    };
    Ok((
        slice_to_pybytes(py, &q4),
        slice_to_pybytes(py, &sc),
        slice_to_pybytes(py, &zr),
    ))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn py_repack_mlx_q4_switch_layer<'py>(
    py: Python<'py>,
    gq_b: &[u8],
    gs_b: &[u8],
    gb_b: &[u8],
    uq_b: &[u8],
    us_b: &[u8],
    ub_b: &[u8],
    dq_b: &[u8],
    ds_b: &[u8],
    db_b: &[u8],
    num_experts: usize,
    hidden_dim: usize,
    inter_dim: usize,
    src_gs: usize,
    hi_stride: usize,
    lo_stride: usize,
    need_lo: bool,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    fn copy_u32(b: &[u8]) -> PyResult<Vec<u32>> {
        if b.len() % 4 != 0 {
            return Err(PyValueError::new_err("u32 buffer len not multiple of 4"));
        }
        let mut v = vec![0u32; b.len() / 4];
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, b.len());
        }
        Ok(v)
    }
    fn copy_u16(b: &[u8]) -> PyResult<Vec<u16>> {
        if b.len() % 2 != 0 {
            return Err(PyValueError::new_err("u16 buffer len not multiple of 2"));
        }
        let mut v = vec![0u16; b.len() / 2];
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, b.len());
        }
        Ok(v)
    }
    let gq = copy_u32(gq_b)?;
    let gs = copy_u16(gs_b)?;
    let gb = copy_u16(gb_b)?;
    let uq = copy_u32(uq_b)?;
    let us = copy_u16(us_b)?;
    let ub = copy_u16(ub_b)?;
    let dq = copy_u32(dq_b)?;
    let ds = copy_u16(ds_b)?;
    let db = copy_u16(db_b)?;

    let (hi_all, lo_all) = py.allow_threads(|| {
        repack_mlx_q4_switch_layer(
            &gq, &gs, &gb, &uq, &us, &ub, &dq, &ds, &db, num_experts, hidden_dim, inter_dim, src_gs, hi_stride,
            lo_stride, need_lo,
        )
    });
    Ok((PyBytes::new(py, &hi_all), PyBytes::new(py, &lo_all)))
}

/// Zero-GIL SIMD merger reconstructing nibble-packed `uint32` `INT4` bytes from `(hi_bytes, lo_bytes)`.
#[pyfunction]
fn py_merge_hi_lo_to_int4<'py>(
    py: Python<'py>,
    hi_u32_bytes: &[u8],
    lo_u32_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    if hi_u32_bytes.len() != lo_u32_bytes.len() || hi_u32_bytes.len() % 4 != 0 {
        return Err(PyValueError::new_err("hi and lo byte lengths must match and be multiples of 4"));
    }
    let n_words = hi_u32_bytes.len() / 4;
    let mut hi_vec = vec![0u32; n_words];
    let mut lo_vec = vec![0u32; n_words];
    unsafe {
        std::ptr::copy_nonoverlapping(
            hi_u32_bytes.as_ptr(),
            hi_vec.as_mut_ptr() as *mut u8,
            hi_u32_bytes.len(),
        );
        std::ptr::copy_nonoverlapping(
            lo_u32_bytes.as_ptr(),
            lo_vec.as_mut_ptr() as *mut u8,
            lo_u32_bytes.len(),
        );
    }
    let out_q4 = py.allow_threads(|| {
        let mut q4 = vec![0u32; n_words * 2];
        merge_hi_lo_words_to_int4(&hi_vec, &lo_vec, &mut q4);
        q4
    });
    Ok(slice_to_pybytes(py, &out_q4))
}

#[pyfunction]
fn py_dequant_int4_g64<'py>(
    py: Python<'py>,
    q4_bytes: &[u8],
    scales_bytes: &[u8],
    zeros_bytes: &[u8],
    num_rows: usize,
    in_dim: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut q4 = vec![0u32; q4_bytes.len() / 4];
    let mut sc = vec![0u16; scales_bytes.len() / 2];
    let mut zr = vec![0u16; zeros_bytes.len() / 2];
    unsafe {
        std::ptr::copy_nonoverlapping(q4_bytes.as_ptr(), q4.as_mut_ptr() as *mut u8, q4_bytes.len());
        std::ptr::copy_nonoverlapping(scales_bytes.as_ptr(), sc.as_mut_ptr() as *mut u8, scales_bytes.len());
        std::ptr::copy_nonoverlapping(zeros_bytes.as_ptr(), zr.as_mut_ptr() as *mut u8, zeros_bytes.len());
    }
    let out = py.allow_threads(|| dequant_int4_g64_f32(&q4, &sc, &zr, num_rows, in_dim));
    Ok(slice_to_pybytes(py, &out))
}

#[pyfunction]
fn py_dequant_cold_hi2_g64<'py>(
    py: Python<'py>,
    hi_bytes: &[u8],
    scales_bytes: &[u8],
    zeros_bytes: &[u8],
    num_rows: usize,
    in_dim: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut hi = vec![0u32; hi_bytes.len() / 4];
    let mut sc = vec![0u16; scales_bytes.len() / 2];
    let mut zr = vec![0u16; zeros_bytes.len() / 2];
    unsafe {
        std::ptr::copy_nonoverlapping(hi_bytes.as_ptr(), hi.as_mut_ptr() as *mut u8, hi_bytes.len());
        std::ptr::copy_nonoverlapping(scales_bytes.as_ptr(), sc.as_mut_ptr() as *mut u8, scales_bytes.len());
        std::ptr::copy_nonoverlapping(zeros_bytes.as_ptr(), zr.as_mut_ptr() as *mut u8, zeros_bytes.len());
    }
    let out = py.allow_threads(|| dequant_cold_hi2_g64_f32(&hi, &sc, &zr, num_rows, in_dim));
    Ok(slice_to_pybytes(py, &out))
}

#[pyclass]
pub struct PyAlignedArena {
    inner: AlignedArena,
}

#[pymethods]
impl PyAlignedArena {
    #[new]
    fn new(num_slots: usize, record_bytes: usize) -> Self {
        Self {
            inner: AlignedArena::new(num_slots, record_bytes),
        }
    }

    fn ptr_address(&self) -> usize {
        self.inner.as_ptr()
    }

    fn slot_stride(&self) -> usize {
        self.inner.slot_stride()
    }

    fn num_slots(&self) -> usize {
        self.inner.num_slots()
    }

    fn total_bytes(&self) -> usize {
        self.inner.total_bytes()
    }

    fn read_slot_bytes<'py>(&self, py: Python<'py>, slot: usize, length: usize) -> PyResult<Bound<'py, PyBytes>> {
        if slot >= self.inner.num_slots() || length > self.inner.slot_stride() {
            return Err(PyValueError::new_err("slot or length out of bounds"));
        }
        Ok(PyBytes::new(py, self.inner.slot_slice(slot, length)))
    }

    fn slot_ptr(&self, slot: usize) -> PyResult<usize> {
        if slot >= self.inner.num_slots() {
            return Err(PyValueError::new_err("slot out of bounds"));
        }
        Ok(self.inner.as_ptr() + slot * self.inner.slot_stride())
    }

    fn write_slot_from_ptr(&self, slot: usize, src_ptr: usize, length: usize) -> PyResult<()> {
        if slot >= self.inner.num_slots() || length > self.inner.slot_stride() || src_ptr == 0 {
            return Err(PyValueError::new_err("invalid slot, length, or null src_ptr"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr as *const u8, self.inner.slot_mut_ptr(slot), length);
        }
        Ok(())
    }
}

#[pyclass]
pub struct PyStageBankPacker {
    inner: StageBankPacker,
}

#[pymethods]
impl PyStageBankPacker {
    #[new]
    fn new(stage_cap: usize, hidden_dim: usize, inter_dim: usize) -> Self {
        Self {
            inner: StageBankPacker::new(stage_cap, hidden_dim, inter_dim),
        }
    }

    fn stage_cap(&self) -> usize {
        self.inner.stage_cap()
    }

    fn buf_ptr(&self, idx: usize) -> PyResult<usize> {
        if idx >= 6 {
            return Err(PyValueError::new_err("buf_ptr idx must be in 0..6"));
        }
        Ok(self.inner.buf_ptr(idx))
    }

    fn buf_total_bytes(&self, idx: usize) -> PyResult<usize> {
        if idx >= 6 {
            return Err(PyValueError::new_err("buf_total_bytes idx must be in 0..6"));
        }
        Ok(self.inner.stage_cap() * self.inner.elem_bytes(idx))
    }

    fn scatter_from_ptrs(&self, py: Python<'_>, record_ptrs: Vec<usize>) -> PyResult<()> {
        if record_ptrs.len() > self.inner.stage_cap() {
            return Err(PyValueError::new_err("record_ptrs exceeds stage_cap"));
        }
        py.allow_threads(|| self.inner.scatter_from_ptrs(&record_ptrs));
        Ok(())
    }
}

#[pyclass]
pub struct PyNvmeSlabReader {
    inner: NvmeSlabFile,
}

#[pymethods]
impl PyNvmeSlabReader {
    #[new]
    #[pyo3(signature = (path, num_layers, num_experts, record_bytes, nocache=true))]
    fn new(
        path: String,
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        nocache: bool,
    ) -> PyResult<Self> {
        let inner = NvmeSlabFile::open(&PathBuf::from(path), num_layers, num_experts, record_bytes, nocache)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn direct_active(&self) -> bool {
        self.inner.direct_active()
    }

    fn stride_bytes(&self) -> usize {
        self.inner.stride_bytes()
    }

    fn set_max_inflight_pread_bytes(&self, max_bytes: usize) {
        self.inner.set_max_inflight_pread_bytes(max_bytes);
    }

    fn max_inflight_pread_bytes(&self) -> usize {
        self.inner.max_inflight_pread_bytes()
    }

    fn advise_prefetch(&self, py: Python<'_>, requests: Vec<(usize, usize)>) {
        py.allow_threads(|| self.inner.advise_prefetch(&requests));
    }

    fn pread_batch(&self, py: Python<'_>, arena: &PyAlignedArena, tasks: Vec<(usize, usize, usize)>) -> PyResult<usize> {
        py.allow_threads(|| self.inner.pread_batch_into_arena(&arena.inner, &tasks))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }
}

#[pyclass]
pub struct PyAsyncSlabPrefetcher {
    inner: AsyncSlabPrefetcher,
}

#[pymethods]
impl PyAsyncSlabPrefetcher {
    #[new]
    #[pyo3(signature = (path, num_layers, num_experts, record_bytes, num_slots=160, nocache=true))]
    fn new(
        path: String,
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        num_slots: usize,
        nocache: bool,
    ) -> PyResult<Self> {
        let inner = AsyncSlabPrefetcher::open(
            &PathBuf::from(path),
            num_layers,
            num_experts,
            record_bytes,
            num_slots,
            nocache,
        )
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn direct_active(&self) -> bool {
        self.inner.direct_active()
    }

    fn stride_bytes(&self) -> usize {
        self.inner.stride_bytes()
    }

    fn set_max_inflight_pread_bytes(&self, max_bytes: usize) {
        self.inner.set_max_inflight_pread_bytes(max_bytes);
    }

    fn max_inflight_pread_bytes(&self) -> usize {
        self.inner.max_inflight_pread_bytes()
    }

    fn arena_ptr(&self, buf_idx: usize) -> usize {
        self.inner.arena_ptr(buf_idx)
    }

    fn arena_slot_stride(&self, buf_idx: usize) -> usize {
        self.inner.arena_slot_stride(buf_idx)
    }

    fn arena_num_slots(&self, buf_idx: usize) -> usize {
        self.inner.arena_num_slots(buf_idx)
    }

    fn arena_total_bytes(&self, buf_idx: usize) -> usize {
        self.inner.arena_total_bytes(buf_idx)
    }

    fn submit(&self, py: Python<'_>, layer_idx: usize, expert_ids: Vec<usize>) {
        py.allow_threads(|| self.inner.submit(layer_idx, expert_ids));
    }

    fn wait_layer(&self, py: Python<'_>, layer_idx: usize) -> PyResult<(usize, Vec<usize>, usize)> {
        py.allow_threads(|| self.inner.wait_layer(layer_idx))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }
}

#[pyclass]
pub struct PyDirectArenaPrefetcher {
    inner: DirectArenaPrefetcher,
}

#[pymethods]
impl PyDirectArenaPrefetcher {
    #[new]
    #[pyo3(signature = (path, num_layers, num_experts, record_bytes, nocache=true))]
    fn new(
        path: String,
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        nocache: bool,
    ) -> PyResult<Self> {
        let inner = DirectArenaPrefetcher::open(&PathBuf::from(path), num_layers, num_experts, record_bytes, nocache)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn submit(&self, py: Python<'_>, arena: &PyAlignedArena, tasks: Vec<(usize, usize, usize)>) {
        py.allow_threads(|| self.inner.submit(&arena.inner, tasks));
    }

    fn wait(&self, py: Python<'_>) -> PyResult<usize> {
        py.allow_threads(|| self.inner.wait())
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn set_max_inflight_pread_bytes(&self, max_bytes: usize) {
        self.inner.set_max_inflight_pread_bytes(max_bytes);
    }

    fn max_inflight_pread_bytes(&self) -> usize {
        self.inner.max_inflight_pread_bytes()
    }
}

#[pyclass]
pub struct PySuffixAutomaton {
    inner: TokenSuffixAutomaton,
}

#[pymethods]
impl PySuffixAutomaton {
    #[new]
    #[pyo3(signature = (expected_tokens=32768))]
    fn new(expected_tokens: usize) -> Self {
        Self {
            inner: TokenSuffixAutomaton::with_capacity(expected_tokens),
        }
    }

    fn token_len(&self) -> usize {
        self.inner.token_len()
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn extend_tokens(&mut self, tokens: Vec<u32>) {
        self.inner.extend_tokens(&tokens);
    }

    #[pyo3(signature = (query_tail, max_k=12, min_match_len=3))]
    fn draft_continuation(&self, query_tail: Vec<u32>, max_k: usize, min_match_len: usize) -> (Vec<u32>, usize) {
        self.inner.draft_continuation(&query_tail, max_k, min_match_len)
    }
}

#[pyclass]
pub struct PyPleMmapTable {
    inner: PleMmapTable,
}

#[pymethods]
impl PyPleMmapTable {
    #[new]
    #[pyo3(signature = (path, row_bytes, direct_threshold_bytes=None, cache_budget_bytes=None))]
    fn new(
        path: String,
        row_bytes: usize,
        direct_threshold_bytes: Option<usize>,
        cache_budget_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let thresh = direct_threshold_bytes.unwrap_or(ple_mmap::DEFAULT_PLE_DIRECT_THRESHOLD_BYTES);
        let budget = cache_budget_bytes.unwrap_or(ple_mmap::DEFAULT_PLE_CLOCK_CACHE_BYTES);
        let inner = PleMmapTable::open_with_options(&PathBuf::from(path), row_bytes, thresh, budget)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn is_direct_cached(&self) -> bool {
        self.inner.is_direct_cached()
    }

    fn direct_nocache_active(&self) -> bool {
        self.inner.direct_nocache_active()
    }

    fn cache_capacity_bytes(&self) -> usize {
        self.inner.cache_capacity_bytes()
    }

    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    fn row_bytes(&self) -> usize {
        self.inner.row_bytes()
    }

    fn gather_batch_ngram_rows<'py>(
        &self,
        py: Python<'py>,
        seq_tokens: Vec<u32>,
        m_count: usize,
        num_heads: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if m_count > seq_tokens.len() {
            return Err(PyValueError::new_err("m_count exceeds seq_tokens length"));
        }
        let raw = py.allow_threads(|| self.inner.gather_batch_ngram_rows(&seq_tokens, m_count, num_heads));
        Ok(PyBytes::new(py, &raw))
    }

    fn gather_rows_by_index<'py>(&self, py: Python<'py>, row_indices: Vec<u64>) -> Bound<'py, PyBytes> {
        let raw = py.allow_threads(|| self.inner.gather_rows_by_index(&row_indices));
        PyBytes::new(py, &raw)
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_qwen38_q4_g32_f16<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<i64>,
        init_history: Vec<i64>,
        eos_id: i64,
        heads_per_ngram: usize,
        head_dim: usize,
        multipliers: Vec<i64>,
        head_vocab: Vec<i64>,
        head_offset: Vec<i64>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<i64>)> {
        let (raw, new_hist) = py.allow_threads(|| {
            self.inner.gather_qwen38_q4_g32_f16(
                &ids,
                &init_history,
                eos_id,
                heads_per_ngram,
                head_dim,
                &multipliers,
                &head_vocab,
                &head_offset,
            )
        });
        Ok((PyBytes::new(py, &raw), new_hist))
    }
}

#[pyclass]
pub struct PyOnlineLfuTracker {
    inner: OnlineLfuTracker,
}

#[pymethods]
impl PyOnlineLfuTracker {
    #[new]
    #[pyo3(signature = (num_layers, num_experts, decay_interval=256))]
    fn new(num_layers: usize, num_experts: usize, decay_interval: u64) -> Self {
        Self {
            inner: OnlineLfuTracker::new(num_layers, num_experts, decay_interval),
        }
    }

    fn record_layer(&mut self, layer_idx: usize, expert_ids: Vec<i32>) {
        self.inner.record_layer(layer_idx, &expert_ids);
    }

    fn ingest_histogram_and_pair(
        &mut self,
        layer_idx: usize,
        hist_counts: Vec<u32>,
        prev_eids: Vec<i32>,
        cur_eids: Vec<i32>,
    ) {
        self.inner
            .ingest_histogram_and_pair(layer_idx, &hist_counts, &prev_eids, &cur_eids);
    }

    fn step_and_maybe_decay(&mut self) -> bool {
        self.inner.step_and_maybe_decay()
    }

    fn layer_counts(&self, layer_idx: usize) -> Vec<u32> {
        self.inner.layer_counts(layer_idx).to_vec()
    }

    #[pyo3(signature = (layer_idx, top_m=4))]
    fn predict_markov_next(&self, layer_idx: usize, top_m: usize) -> Vec<usize> {
        self.inner.predict_markov_next(layer_idx, top_m)
    }

    fn set_belady_pins(&mut self, layer_idx: usize, expert_ids: Vec<i32>) {
        self.inner.set_belady_pins(layer_idx, &expert_ids);
    }

    fn clear_belady_pins(&mut self) {
        self.inner.clear_belady_pins();
    }

    fn is_belady_pinned(&self, layer_idx: usize, expert_id: usize) -> bool {
        self.inner.is_belady_pinned(layer_idx, expert_id)
    }

    #[pyo3(signature = (layer_idx, is_hot, hot_cap, hysteresis=2))]
    fn rebalance_diff(
        &self,
        layer_idx: usize,
        is_hot: Vec<bool>,
        hot_cap: usize,
        hysteresis: u32,
    ) -> PyResult<(Vec<usize>, Vec<usize>)> {
        if is_hot.len() != self.inner.layer_counts(0).len() {
            return Err(PyValueError::new_err("is_hot length mismatch"));
        }
        Ok(self.inner.rebalance_diff(layer_idx, &is_hot, hot_cap, hysteresis))
    }
}

#[pyclass]
pub struct PyHybridRadixIndex {
    inner: HybridRadixIndex,
}

#[pymethods]
impl PyHybridRadixIndex {
    #[new]
    #[pyo3(signature = (block_size=64, max_slots=512))]
    fn new(block_size: usize, max_slots: u32) -> Self {
        Self {
            inner: HybridRadixIndex::new(block_size, max_slots),
        }
    }

    fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    fn free_slot_count(&self) -> usize {
        self.inner.free_slot_count()
    }

    fn match_prefix(&mut self, tokens: Vec<u32>) -> (Vec<u32>, usize) {
        self.inner.match_prefix(&tokens)
    }

    #[pyo3(signature = (tokens, pin=false))]
    fn insert_prefix(&mut self, tokens: Vec<u32>, pin: bool) -> PyResult<Vec<(u32, bool)>> {
        self.inner
            .insert_prefix(&tokens, pin)
            .map_err(PyRuntimeError::new_err)
    }

    fn unpin_prefix(&mut self, tokens: Vec<u32>) {
        self.inner.unpin_prefix(&tokens);
    }
}

#[pyfunction]
fn py_pack_moe_octa_units<'py>(
    py: Python<'py>,
    encoded_ids_bytes: &[u8],
    scores_f32_bytes: &[u8],
) -> PyResult<(
    usize,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    if encoded_ids_bytes.len() % 4 != 0 || scores_f32_bytes.len() != encoded_ids_bytes.len() {
        return Err(PyValueError::new_err("encoded_ids and scores byte length mismatch"));
    }
    let n = encoded_ids_bytes.len() / 4;
    let mut ids_v = vec![0i32; n];
    let mut sc_v = vec![0.0f32; n];
    unsafe {
        std::ptr::copy_nonoverlapping(encoded_ids_bytes.as_ptr(), ids_v.as_mut_ptr() as *mut u8, n * 4);
        std::ptr::copy_nonoverlapping(scores_f32_bytes.as_ptr(), sc_v.as_mut_ptr() as *mut u8, n * 4);
    }
    let (u_eids, u_slots, u_cnt, inv_s) = pack_moe_octa_units(&ids_v, &sc_v);
    let n_units = u_eids.len();
    Ok((
        n_units,
        slice_to_pybytes(py, &u_eids),
        slice_to_pybytes(py, &u_slots),
        slice_to_pybytes(py, &u_cnt),
        slice_to_pybytes(py, &inv_s),
    ))
}

fn extract_typed_vec<T: Copy + Default>(obj: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<T>> {
    let elem_sz = std::mem::size_of::<T>();
    let owned_py_bytes: Option<Bound<'_, PyBytes>> = if obj.is_instance_of::<PyBytes>() {
        None
    } else {
        let b_obj = obj.call_method0("tobytes")?;
        Some(b_obj.downcast_into::<PyBytes>().map_err(|_| {
            PyValueError::new_err(format!("{label}.tobytes() did not return bytes"))
        })?)
    };
    let raw: &[u8] = if let Some(ref b) = owned_py_bytes {
        b.as_bytes()
    } else {
        obj.downcast::<PyBytes>()?.as_bytes()
    };
    if raw.len() % elem_sz != 0 {
        return Err(PyValueError::new_err(format!(
            "{label} byte length {} is not a multiple of {elem_sz}",
            raw.len()
        )));
    }
    let count = raw.len() / elem_sz;
    let mut out = vec![T::default(); count];
    if count > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, raw.len());
        }
    }
    Ok(out)
}

fn f32_vec_to_numpy<'py>(py: Python<'py>, data: &[f32], rows: usize, cols: usize) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let raw = slice_to_pybytes(py, data);
    let arr = np.call_method1("frombuffer", (raw, "float32"))?;
    let reshaped = arr.call_method1("reshape", ((rows, cols),))?;
    reshaped.call_method0("copy")
}

/// Pack `[num_rows, in_dim]` contiguous `f32` bytes into `(hi_u32_bytes, mid_u32_bytes, scale_f16_bytes, zero_f16_bytes)`.
#[pyfunction]
fn py_pack_hi_mid_g64<'py>(
    py: Python<'py>,
    weights_f32_bytes: &[u8],
    num_rows: usize,
    in_dim: usize,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    if in_dim == 0 || in_dim % 64 != 0 {
        return Err(PyValueError::new_err("in_dim must be a positive multiple of 64"));
    }
    if weights_f32_bytes.len() != num_rows * in_dim * 4 {
        return Err(PyValueError::new_err("weights_f32_bytes size mismatch"));
    }
    let (hi, mid, sc, zr) = if (weights_f32_bytes.as_ptr() as usize) % 4 == 0 {
        let slice = bytes_as_f32(weights_f32_bytes)?;
        py.allow_threads(|| pack_hi_mid_g64_f32(slice, num_rows, in_dim))
    } else {
        let mut owned = vec![0.0f32; num_rows * in_dim];
        unsafe {
            std::ptr::copy_nonoverlapping(
                weights_f32_bytes.as_ptr(),
                owned.as_mut_ptr() as *mut u8,
                weights_f32_bytes.len(),
            );
        }
        py.allow_threads(|| pack_hi_mid_g64_f32(&owned, num_rows, in_dim))
    };
    Ok((
        slice_to_pybytes(py, &hi),
        slice_to_pybytes(py, &mid),
        slice_to_pybytes(py, &sc),
        slice_to_pybytes(py, &zr),
    ))
}

#[pyclass(name = "DoorbellCpuMoePool")]
pub struct PyDoorbellCpuMoePool {
    inner: RustDoorbellCpuMoePool,
}

#[pymethods]
impl PyDoorbellCpuMoePool {
    #[new]
    #[pyo3(signature = (num_threads=0))]
    fn new(num_threads: usize) -> Self {
        Self {
            inner: RustDoorbellCpuMoePool::new(num_threads),
        }
    }

    fn num_threads(&self) -> usize {
        self.inner.num_threads()
    }

    fn active_epoch(&self) -> u64 {
        self.inner.active_epoch()
    }

    fn is_dma_paused(&self) -> bool {
        self.inner.is_dma_paused()
    }

    fn dma_pause_count(&self) -> u64 {
        self.inner.dma_pause_count()
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x_f32, token_indices, expert_indices, router_weights, hidden_dim, inter_dim, num_experts, bits, w13_q, w13_s, w13_z, w2_q, w2_s, w2_z, w13_mid=None, w2_mid=None))]
    fn run_cold_experts<'py>(
        &self,
        py: Python<'py>,
        x_f32: &Bound<'py, PyAny>,
        token_indices: Vec<usize>,
        expert_indices: Vec<usize>,
        router_weights: Vec<f32>,
        hidden_dim: usize,
        inter_dim: usize,
        num_experts: usize,
        bits: u8,
        w13_q: &Bound<'py, PyAny>,
        w13_s: &Bound<'py, PyAny>,
        w13_z: &Bound<'py, PyAny>,
        w2_q: &Bound<'py, PyAny>,
        w2_s: &Bound<'py, PyAny>,
        w2_z: &Bound<'py, PyAny>,
        w13_mid: Option<&Bound<'py, PyAny>>,
        w2_mid: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if hidden_dim == 0 {
            return Err(PyValueError::new_err("hidden_dim must be > 0"));
        }
        let x_v: Vec<f32> = extract_typed_vec(x_f32, "x_f32")?;
        if x_v.len() % hidden_dim != 0 {
            return Err(PyValueError::new_err("x_f32 length not divisible by hidden_dim"));
        }
        let num_tokens = x_v.len() / hidden_dim;
        let w13_qv: Vec<u32> = extract_typed_vec(w13_q, "w13_q")?;
        let w13_sv: Vec<u16> = extract_typed_vec(w13_s, "w13_s")?;
        let w13_zv: Vec<u16> = extract_typed_vec(w13_z, "w13_z")?;
        let w2_qv: Vec<u32> = extract_typed_vec(w2_q, "w2_q")?;
        let w2_sv: Vec<u16> = extract_typed_vec(w2_s, "w2_s")?;
        let w2_zv: Vec<u16> = extract_typed_vec(w2_z, "w2_z")?;
        let w13_mv: Option<Vec<u32>> = match w13_mid {
            Some(obj) => Some(extract_typed_vec(obj, "w13_mid")?),
            None => None,
        };
        let w2_mv: Option<Vec<u32>> = match w2_mid {
            Some(obj) => Some(extract_typed_vec(obj, "w2_mid")?),
            None => None,
        };

        let out = py
            .allow_threads(|| {
                self.inner.run_cold_experts(
                    &x_v,
                    num_tokens,
                    &token_indices,
                    &expert_indices,
                    &router_weights,
                    hidden_dim,
                    inter_dim,
                    num_experts,
                    bits,
                    &w13_qv,
                    &w13_sv,
                    &w13_zv,
                    &w2_qv,
                    &w2_sv,
                    &w2_zv,
                    w13_mv.as_deref(),
                    w2_mv.as_deref(),
                )
            })
            .map_err(PyValueError::new_err)?;
        f32_vec_to_numpy(py, &out, num_tokens, hidden_dim)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x_f32, token_indices, expert_indices, router_weights, hidden_dim, inter_dim, num_experts, bits, w13_q, w13_s, w13_z, w2_q, w2_s, w2_z, w13_mid=None, w2_mid=None))]
    fn run_cold_experts_with_dma_probe<'py>(
        &self,
        py: Python<'py>,
        x_f32: &Bound<'py, PyAny>,
        token_indices: Vec<usize>,
        expert_indices: Vec<usize>,
        router_weights: Vec<f32>,
        hidden_dim: usize,
        inter_dim: usize,
        num_experts: usize,
        bits: u8,
        w13_q: &Bound<'py, PyAny>,
        w13_s: &Bound<'py, PyAny>,
        w13_z: &Bound<'py, PyAny>,
        w2_q: &Bound<'py, PyAny>,
        w2_s: &Bound<'py, PyAny>,
        w2_z: &Bound<'py, PyAny>,
        w13_mid: Option<&Bound<'py, PyAny>>,
        w2_mid: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyAny>, bool)> {
        if hidden_dim == 0 {
            return Err(PyValueError::new_err("hidden_dim must be > 0"));
        }
        let x_v: Vec<f32> = extract_typed_vec(x_f32, "x_f32")?;
        if x_v.len() % hidden_dim != 0 {
            return Err(PyValueError::new_err("x_f32 length not divisible by hidden_dim"));
        }
        let num_tokens = x_v.len() / hidden_dim;
        let w13_qv: Vec<u32> = extract_typed_vec(w13_q, "w13_q")?;
        let w13_sv: Vec<u16> = extract_typed_vec(w13_s, "w13_s")?;
        let w13_zv: Vec<u16> = extract_typed_vec(w13_z, "w13_z")?;
        let w2_qv: Vec<u32> = extract_typed_vec(w2_q, "w2_q")?;
        let w2_sv: Vec<u16> = extract_typed_vec(w2_s, "w2_s")?;
        let w2_zv: Vec<u16> = extract_typed_vec(w2_z, "w2_z")?;
        let w13_mv: Option<Vec<u32>> = match w13_mid {
            Some(obj) => Some(extract_typed_vec(obj, "w13_mid")?),
            None => None,
        };
        let w2_mv: Option<Vec<u32>> = match w2_mid {
            Some(obj) => Some(extract_typed_vec(obj, "w2_mid")?),
            None => None,
        };

        let (out, dma_paused_throughout) = py
            .allow_threads(|| {
                self.inner.run_cold_experts_with_dma_probe(
                    &x_v,
                    num_tokens,
                    &token_indices,
                    &expert_indices,
                    &router_weights,
                    hidden_dim,
                    inter_dim,
                    num_experts,
                    bits,
                    &w13_qv,
                    &w13_sv,
                    &w13_zv,
                    &w2_qv,
                    &w2_sv,
                    &w2_zv,
                    w13_mv.as_deref(),
                    w2_mv.as_deref(),
                )
            })
            .map_err(PyValueError::new_err)?;
        let arr = f32_vec_to_numpy(py, &out, num_tokens, hidden_dim)?;
        Ok((arr, dma_paused_throughout))
    }
}

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = (bytes_as_u32, bytes_as_u16);
    m.add_function(wrap_pyfunction!(py_pack_2plus2_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_hi_mid_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_int4_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_moe_octa_units, m)?)?;
    m.add_function(wrap_pyfunction!(py_repack_mlx_q4_switch_layer, m)?)?;
    m.add_function(wrap_pyfunction!(py_merge_hi_lo_to_int4, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequant_int4_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequant_cold_hi2_g64, m)?)?;
    m.add_class::<PyAlignedArena>()?;
    m.add_class::<PyStageBankPacker>()?;
    m.add_class::<PyNvmeSlabReader>()?;
    m.add_class::<PyAsyncSlabPrefetcher>()?;
    m.add_class::<PyDirectArenaPrefetcher>()?;
    m.add_class::<PySuffixAutomaton>()?;
    m.add_class::<PyPleMmapTable>()?;
    m.add_class::<PyOnlineLfuTracker>()?;
    m.add_class::<PyHybridRadixIndex>()?;
    m.add_class::<PyDoorbellCpuMoePool>()?;
    Ok(())
}
