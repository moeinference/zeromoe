//! PyO3 Python Bindings for `zeromoe._rs` (`ZeroMoE` Rust Systems Core).

pub mod bitplane_simd;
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
};
use lfu_radix::{HybridRadixIndex, OnlineLfuTracker};
use nvme_pool::{AlignedArena, AsyncSlabPrefetcher, NvmeSlabFile};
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
    fn new(path: String, row_bytes: usize) -> PyResult<Self> {
        let inner = PleMmapTable::open(&PathBuf::from(path), row_bytes)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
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

    fn step_and_maybe_decay(&mut self) -> bool {
        self.inner.step_and_maybe_decay()
    }

    fn layer_counts(&self, layer_idx: usize) -> Vec<u32> {
        self.inner.layer_counts(layer_idx).to_vec()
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

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = (bytes_as_u32, bytes_as_u16);
    m.add_function(wrap_pyfunction!(py_pack_2plus2_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_merge_hi_lo_to_int4, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequant_int4_g64, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequant_cold_hi2_g64, m)?)?;
    m.add_class::<PyAlignedArena>()?;
    m.add_class::<PyNvmeSlabReader>()?;
    m.add_class::<PyAsyncSlabPrefetcher>()?;
    m.add_class::<PySuffixAutomaton>()?;
    m.add_class::<PyPleMmapTable>()?;
    m.add_class::<PyOnlineLfuTracker>()?;
    m.add_class::<PyHybridRadixIndex>()?;
    Ok(())
}
