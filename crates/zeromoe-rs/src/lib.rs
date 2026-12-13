//! PyO3 Python Bindings for `zeromoe._rs` (`ZeroMoE` Rust Systems Core).

pub mod bitplane_simd;
pub mod gguf_stream;
pub mod gguf_tables;
pub mod lfu_radix;
pub mod nvme_pool;
pub mod ple_mmap;
pub mod suffix_automaton;

use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::path::PathBuf;

use bitplane_simd::{
    dequant_2p1p1_tier, dequant_cold_hi2_g64_f32, dequant_int4_g64_f32, merge_2p1p1_to_int4,
    merge_hi_lo_words_to_int4, merge_mid_lo1_to_lo2, pack_2p1p1_g64_mse, pack_2plus2_g64_f32,
    pack_int4_g64_f32, pack_moe_octa_units, repack_mlx_q4_switch_layer, Packed2P1P1Planes,
};
use gguf_stream::{dequantize_ggml_bytes, parse_gguf_header_slice, StreamingGgufIngester};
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

fn copy_bytes_to_u32(b: &[u8], label: &str) -> PyResult<Vec<u32>> {
    if b.len() % 4 != 0 {
        return Err(PyValueError::new_err(format!("{label} length must be multiple of 4")));
    }
    let mut v = vec![0u32; b.len() / 4];
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, b.len());
    }
    Ok(v)
}

fn copy_bytes_to_u16(b: &[u8], label: &str) -> PyResult<Vec<u16>> {
    if b.len() % 2 != 0 {
        return Err(PyValueError::new_err(format!("{label} length must be multiple of 2")));
    }
    let mut v = vec![0u16; b.len() / 2];
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, b.len());
    }
    Ok(v)
}

fn copy_bytes_to_f32(b: &[u8], expected_len: usize, label: &str) -> PyResult<Vec<f32>> {
    if b.len() != expected_len * 4 {
        return Err(PyValueError::new_err(format!("{label} byte length mismatch")));
    }
    let mut v = vec![0.0f32; expected_len];
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, b.len());
    }
    Ok(v)
}

#[pyclass(name = "Packed2P1P1Result")]
pub struct PyPacked2P1P1Result {
    inner: Packed2P1P1Planes,
}

#[pymethods]
impl PyPacked2P1P1Result {
    #[getter]
    fn num_rows(&self) -> usize {
        self.inner.num_rows
    }

    #[getter]
    fn in_dim(&self) -> usize {
        self.inner.in_dim
    }

    #[getter]
    fn clip_ratio(&self) -> f32 {
        self.inner.clip_ratio
    }

    #[getter]
    fn mse_hi_tier(&self) -> f64 {
        self.inner.mse_hi_tier
    }

    #[getter]
    fn mse_m3_tier(&self) -> f64 {
        self.inner.mse_m3_tier
    }

    #[getter]
    fn mse_4b_tier(&self) -> f64 {
        self.inner.mse_4b_tier
    }

    #[getter]
    fn hi_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        slice_to_pybytes(py, &self.inner.hi_words)
    }

    #[getter]
    fn mid_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        slice_to_pybytes(py, &self.inner.mid_words)
    }

    #[getter]
    fn lo1_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        slice_to_pybytes(py, &self.inner.lo1_words)
    }

    #[getter]
    fn scales_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        slice_to_pybytes(py, &self.inner.scales_f16)
    }

    #[getter]
    fn zeros_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        slice_to_pybytes(py, &self.inner.zeros_f16)
    }

    #[getter]
    fn outlier_idx(&self) -> Vec<u16> {
        self.inner.outlier_idx.clone()
    }

    #[getter]
    fn outlier_w_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        slice_to_pybytes(py, &self.inner.outlier_w_f16)
    }

    fn dequant_tier<'py>(&self, py: Python<'py>, tier: u8) -> Bound<'py, PyBytes> {
        let out = py.allow_threads(|| {
            dequant_2p1p1_tier(
                &self.inner.hi_words,
                if tier >= 1 { Some(&self.inner.mid_words) } else { None },
                if tier >= 2 { Some(&self.inner.lo1_words) } else { None },
                &self.inner.scales_f16,
                &self.inner.zeros_f16,
                &self.inner.outlier_idx,
                &self.inner.outlier_w_f16,
                self.inner.num_rows,
                self.inner.in_dim,
                tier,
            )
        });
        slice_to_pybytes(py, &out)
    }

    fn merge_to_int4_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let out = py.allow_threads(|| {
            let mut q4 = vec![0u32; self.inner.hi_words.len() * 2];
            merge_2p1p1_to_int4(&self.inner.hi_words, &self.inner.mid_words, &self.inner.lo1_words, &mut q4);
            q4
        });
        slice_to_pybytes(py, &out)
    }
}

#[pyfunction]
#[pyo3(signature = (weights_f32_bytes, act_scales_f32_bytes, num_rows, in_dim, max_outliers=8))]
fn py_pack_2p1p1_g64_mse(
    py: Python<'_>,
    weights_f32_bytes: &[u8],
    act_scales_f32_bytes: &[u8],
    num_rows: usize,
    in_dim: usize,
    max_outliers: usize,
) -> PyResult<PyPacked2P1P1Result> {
    if in_dim == 0 || in_dim % 64 != 0 {
        return Err(PyValueError::new_err("in_dim must be a positive multiple of 64"));
    }
    let w_vec = copy_bytes_to_f32(weights_f32_bytes, num_rows * in_dim, "weights_f32_bytes")?;
    let act_vec = if act_scales_f32_bytes.is_empty() {
        Vec::new()
    } else {
        copy_bytes_to_f32(act_scales_f32_bytes, in_dim, "act_scales_f32_bytes")?
    };
    let planes = py.allow_threads(|| pack_2p1p1_g64_mse(&w_vec, &act_vec, num_rows, in_dim, max_outliers));
    Ok(PyPacked2P1P1Result { inner: planes })
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (hi_bytes, mid_bytes, lo1_bytes, scales_bytes, zeros_bytes, outlier_idx, outlier_w_bytes, num_rows, in_dim, tier))]
fn py_dequant_2p1p1_tier<'py>(
    py: Python<'py>,
    hi_bytes: &[u8],
    mid_bytes: Option<&[u8]>,
    lo1_bytes: Option<&[u8]>,
    scales_bytes: &[u8],
    zeros_bytes: &[u8],
    outlier_idx: Vec<u16>,
    outlier_w_bytes: &[u8],
    num_rows: usize,
    in_dim: usize,
    tier: u8,
) -> PyResult<Bound<'py, PyBytes>> {
    if in_dim == 0 || in_dim % 64 != 0 {
        return Err(PyValueError::new_err("in_dim must be a positive multiple of 64"));
    }
    let hi = copy_bytes_to_u32(hi_bytes, "hi_bytes")?;
    let mid = match mid_bytes {
        Some(b) => Some(copy_bytes_to_u32(b, "mid_bytes")?),
        None => None,
    };
    let lo1 = match lo1_bytes {
        Some(b) => Some(copy_bytes_to_u32(b, "lo1_bytes")?),
        None => None,
    };
    let sc = copy_bytes_to_u16(scales_bytes, "scales_bytes")?;
    let zr = copy_bytes_to_u16(zeros_bytes, "zeros_bytes")?;
    let ow = copy_bytes_to_u16(outlier_w_bytes, "outlier_w_bytes")?;
    let out = py.allow_threads(|| {
        dequant_2p1p1_tier(
            &hi,
            mid.as_deref(),
            lo1.as_deref(),
            &sc,
            &zr,
            &outlier_idx,
            &ow,
            num_rows,
            in_dim,
            tier,
        )
    });
    Ok(slice_to_pybytes(py, &out))
}

#[pyfunction]
fn py_merge_2p1p1_to_int4<'py>(
    py: Python<'py>,
    hi_bytes: &[u8],
    mid_bytes: &[u8],
    lo1_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let hi = copy_bytes_to_u32(hi_bytes, "hi_bytes")?;
    let mid = copy_bytes_to_u32(mid_bytes, "mid_bytes")?;
    let lo1 = copy_bytes_to_u32(lo1_bytes, "lo1_bytes")?;
    if hi.len() != mid.len() * 2 || mid.len() != lo1.len() {
        return Err(PyValueError::new_err("2+1+1 plane word count mismatch"));
    }
    let out_q4 = py.allow_threads(|| {
        let mut q4 = vec![0u32; hi.len() * 2];
        merge_2p1p1_to_int4(&hi, &mid, &lo1, &mut q4);
        q4
    });
    Ok(slice_to_pybytes(py, &out_q4))
}

#[pyfunction]
fn py_merge_mid_lo1_to_lo2<'py>(
    py: Python<'py>,
    mid_bytes: &[u8],
    lo1_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let mid = copy_bytes_to_u32(mid_bytes, "mid_bytes")?;
    let lo1 = copy_bytes_to_u32(lo1_bytes, "lo1_bytes")?;
    if mid.len() != lo1.len() {
        return Err(PyValueError::new_err("mid and lo1 word counts must match"));
    }
    let out_lo2 = py.allow_threads(|| {
        let mut lo2 = vec![0u32; mid.len() * 2];
        merge_mid_lo1_to_lo2(&mid, &lo1, &mut lo2);
        lo2
    });
    Ok(slice_to_pybytes(py, &out_lo2))
}

#[pyfunction]
fn py_dequantize_ggml_tensor<'py>(
    py: Python<'py>,
    ggml_type: u32,
    raw_bytes: &[u8],
    num_elements: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let vals = py
        .allow_threads(|| dequantize_ggml_bytes(ggml_type, raw_bytes, num_elements))
        .map_err(PyValueError::new_err)?;
    Ok(slice_to_pybytes(py, &vals))
}

#[pyfunction]
fn py_parse_gguf_header<'py>(py: Python<'py>, header_bytes: &[u8]) -> PyResult<PyObject> {
    let hdr = parse_gguf_header_slice(header_bytes).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("version", hdr.version)?;
    d.set_item("alignment", hdr.alignment)?;
    d.set_item("tensor_data_offset", hdr.tensor_data_offset)?;
    let meta = PyDict::new(py);
    for (k, v) in &hdr.metadata {
        meta.set_item(k, v.to_json_string())?;
    }
    d.set_item("metadata_json", meta)?;
    let t_list = PyList::empty(py);
    for t in &hdr.tensors {
        let td = PyDict::new(py);
        td.set_item("name", &t.name)?;
        td.set_item("dims", &t.dims)?;
        td.set_item("ggml_type", t.ggml_type)?;
        td.set_item("ggml_type_name", &t.ggml_type_name)?;
        td.set_item("abs_offset", t.abs_offset)?;
        td.set_item("nbytes", t.nbytes)?;
        td.set_item("num_elements", t.num_elements)?;
        t_list.append(td)?;
    }
    d.set_item("tensors", t_list)?;
    Ok(d.into_any().unbind())
}

#[pyclass(name = "StreamingGgufIngester")]
pub struct PyStreamingGgufIngester {
    inner: StreamingGgufIngester,
}

#[pymethods]
impl PyStreamingGgufIngester {
    #[new]
    fn new(paths: Vec<String>) -> PyResult<Self> {
        let pbufs: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
        let inner = StreamingGgufIngester::open(&pbufs).map_err(PyIOError::new_err)?;
        Ok(Self { inner })
    }

    fn version(&self) -> u32 {
        self.inner.headers.first().map(|h| h.version).unwrap_or(3)
    }

    fn metadata_json(&self) -> String {
        self.inner.metadata_json()
    }

    fn tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.inner.tensor_index.keys().cloned().collect();
        names.sort();
        names
    }

    fn tensor_infos<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        let mut names: Vec<&String> = self.inner.tensor_index.keys().collect();
        names.sort();
        for name in names {
            let t = &self.inner.tensor_index[name];
            let td = PyDict::new(py);
            td.set_item("name", &t.name)?;
            td.set_item("dims", &t.dims)?;
            td.set_item("ggml_type", t.ggml_type)?;
            td.set_item("ggml_type_name", &t.ggml_type_name)?;
            td.set_item("abs_offset", t.abs_offset)?;
            td.set_item("nbytes", t.nbytes)?;
            td.set_item("num_elements", t.num_elements)?;
            td.set_item("shard_idx", t.shard_idx)?;
            list.append(td)?;
        }
        Ok(list)
    }

    fn read_tensor_f32<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<(Vec<u64>, Bound<'py, PyBytes>)> {
        let (shape, vals) = py
            .allow_threads(|| self.inner.read_tensor_f32(name))
            .map_err(PyIOError::new_err)?;
        Ok((shape, slice_to_pybytes(py, &vals)))
    }

    fn read_tensor_slice_f32<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        slice_idx: usize,
    ) -> PyResult<(Vec<u64>, Bound<'py, PyBytes>)> {
        let (shape, vals) = py
            .allow_threads(|| self.inner.read_tensor_slice_f32(name, slice_idx))
            .map_err(PyIOError::new_err)?;
        Ok((shape, slice_to_pybytes(py, &vals)))
    }

    fn read_tensor_rows_f32<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        row_start: usize,
        row_count: usize,
    ) -> PyResult<(Vec<u64>, Bound<'py, PyBytes>)> {
        let (shape, vals) = py
            .allow_threads(|| self.inner.read_tensor_rows_f32(name, row_start, row_count))
            .map_err(PyIOError::new_err)?;
        Ok((shape, slice_to_pybytes(py, &vals)))
    }
}

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = (bytes_as_u32, bytes_as_u16);
    m.add_function(wrap_pyfunction!(py_pack_2plus2_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_int4_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_moe_octa_units, m)?)?;
    m.add_function(wrap_pyfunction!(py_repack_mlx_q4_switch_layer, m)?)?;
    m.add_function(wrap_pyfunction!(py_merge_hi_lo_to_int4, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequant_int4_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequant_cold_hi2_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_2p1p1_g64_mse, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequant_2p1p1_tier, m)?)?;
    m.add_function(wrap_pyfunction!(py_merge_2p1p1_to_int4, m)?)?;
    m.add_function(wrap_pyfunction!(py_merge_mid_lo1_to_lo2, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequantize_ggml_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(py_parse_gguf_header, m)?)?;
    m.add_class::<PyPacked2P1P1Result>()?;
    m.add_class::<PyStreamingGgufIngester>()?;
    m.add_class::<PyAlignedArena>()?;
    m.add_class::<PyStageBankPacker>()?;
    m.add_class::<PyNvmeSlabReader>()?;
    m.add_class::<PyAsyncSlabPrefetcher>()?;
    m.add_class::<PyDirectArenaPrefetcher>()?;
    m.add_class::<PySuffixAutomaton>()?;
    m.add_class::<PyPleMmapTable>()?;
    m.add_class::<PyOnlineLfuTracker>()?;
    m.add_class::<PyHybridRadixIndex>()?;
    Ok(())
}
