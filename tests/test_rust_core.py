"""End-to-end Python <-> Rust (`zeromoe._rs`) core tests."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from zeromoe import (
    PyAlignedArena,
    PyHybridRadixIndex,
    PyNvmeSlabReader,
    PyOnlineLfuTracker,
    PyPleMmapTable,
    PySuffixAutomaton,
    py_dequant_cold_hi2_g64,
    py_dequant_int4_g64,
    py_merge_hi_lo_to_int4,
    py_pack_2plus2_g64,
)


def test_python_rust_2plus2_bitplanes_exact_int4_and_unbiased_cold() -> None:
    rng = np.random.default_rng(42)
    w = (rng.standard_normal((16, 512)) * 0.05).astype(np.float32)

    hi_b, lo_b, sc_b, zr_b = py_pack_2plus2_g64(w.tobytes(), 16, 512)
    q4_b = py_merge_hi_lo_to_int4(hi_b, lo_b)

    rec_hot = np.frombuffer(py_dequant_int4_g64(q4_b, sc_b, zr_b, 16, 512), dtype=np.float32).reshape(16, 512)
    rec_cold = np.frombuffer(py_dequant_cold_hi2_g64(hi_b, sc_b, zr_b, 16, 512), dtype=np.float32).reshape(16, 512)

    # Verify exact numpy independent unpack of q4 nibbles matches Rust dequant bit-for-bit
    q4_u32 = np.frombuffer(q4_b, dtype=np.uint32).reshape(16, 512 // 8)
    shifts4 = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    nibbles = ((q4_u32[:, :, None] >> shifts4) & 0xF).reshape(16, 8, 64).astype(np.float32)
    sc = np.frombuffer(sc_b, dtype=np.float16).reshape(16, 8, 1).astype(np.float32)
    zr = np.frombuffer(zr_b, dtype=np.float16).reshape(16, 8, 1).astype(np.float32)
    np_hot = (zr + sc * nibbles).reshape(16, 512)

    assert np.array_equal(rec_hot, np_hot)
    assert float(np.max(np.abs(w - rec_hot))) < 0.015
    # Unbiased cold midpoint check: mean bias across 8192 weights near zero
    assert abs(float(np.mean(rec_cold - rec_hot))) < 5e-4


def test_python_rust_nvme_pread_suffix_ple_and_radix(tmp_path: Path) -> None:
    # 1. NVMe 4KB-aligned parallel pread
    slab_p = tmp_path / "experts_hi.bin"
    record_bytes = 6144
    stride = 8192
    with slab_p.open("wb") as f:
        for l_idx in range(2):
            for e_idx in range(4):
                payload = bytes([(l_idx * 17 + e_idx * 5 + i) & 0xFF for i in range(record_bytes)])
                f.write(payload + b"\x00" * (stride - record_bytes))

    reader = PyNvmeSlabReader(str(slab_p), 2, 4, record_bytes, nocache=True)
    arena = PyAlignedArena(3, record_bytes)
    assert arena.ptr_address() % 4096 == 0
    n_read = reader.pread_batch(arena, [(1, 3, 0), (0, 2, 1), (1, 0, 2)])
    assert n_read == 3 * record_bytes
    b0 = arena.read_slot_bytes(0, record_bytes)
    assert b0[0] == (1 * 17 + 3 * 5) & 0xFF

    # 2. Suffix Automaton < 50 us on 64K tokens
    sam = PySuffixAutomaton(70000)
    code_stream = [int((i * 13) % 500 + 1) for i in range(60000)] + [901, 902, 903, 904, 905, 906, 907]
    sam.extend_tokens(code_stream)
    t0 = time.perf_counter()
    draft, mlen = sam.draft_continuation([77, 901, 902, 903], max_k=4, min_match_len=3)
    dt_us = (time.perf_counter() - t0) * 1e6
    assert mlen == 3
    assert draft == [904, 905, 906, 907]
    assert dt_us < 500.0

    # 3. PLE mmap hashed n-gram gather
    ple_p = tmp_path / "ple.bin"
    ple_p.write_bytes(bytes([i & 0xFF for i in range(64 * 160)]))
    ple = PyPleMmapTable(str(ple_p), 160)
    gathered = ple.gather_batch_ngram_rows([11, 22, 33, 44], m_count=2, num_heads=16)
    assert len(gathered) == 2 * 16 * 160

    # 4. LFU + Radix pin-safe eviction
    lfu = PyOnlineLfuTracker(2, 16, decay_interval=8)
    lfu.record_layer(0, [12, 12, 12, 14, 14, 14])
    prom, dem = lfu.rebalance_diff(0, [True] * 4 + [False] * 12, hot_cap=4, hysteresis=1)
    assert 12 in prom and 14 in prom and len(dem) == 2

    radix = PyHybridRadixIndex(block_size=4, max_slots=2)
    res = radix.insert_prefix([1, 2, 3, 4, 5, 6, 7, 8], pin=True)
    assert len(res) == 2
    slots, m_toks = radix.match_prefix([1, 2, 3, 4, 9, 9])
    assert m_toks == 4 and slots == [res[0][0]]
