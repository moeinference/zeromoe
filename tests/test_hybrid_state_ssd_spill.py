"""TDD Tests for `PagedStateSpillStore` (`F_NOCACHE` / `O_DIRECT`) & `HybridStateCache` L2 SSD Spill."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe._rs import (
    PagedStateSpillStore,
    py_compress_f32_to_bf16,
    py_decompress_bf16_to_f32,
    py_dequantize_int8_rowwise_f32,
    py_hash_token_prefix,
    py_quantize_int8_rowwise_f32,
)
from zeromoe.cache.hybrid_state import HybridPrefixSnapshot, HybridStateCache
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models import HybridMoEModel

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch

BACKENDS: list[str] = ["numpy"]
if HAS_TORCH:
    BACKENDS.append("torch")
if HAS_MLX:
    BACKENDS.append("mlx")


def _to_f32_np(x: Any) -> np.ndarray:
    if HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().to(device="cpu", dtype=torch.float32).numpy()
    if HAS_MLX and isinstance(x, mx.array):
        return np.array(x.astype(mx.float32), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


def _make_tensor(arr: np.ndarray, backend: str, *, bf16: bool = False) -> Any:
    if backend == "torch":
        dt = torch.bfloat16 if bf16 else (torch.float16 if arr.dtype == np.float16 else torch.float32)
        return torch.as_tensor(arr).to(dtype=dt)
    if backend == "mlx":
        dt = mx.bfloat16 if bf16 else (mx.float16 if arr.dtype == np.float16 else mx.float32)
        return mx.array(arr).astype(dt)
    return arr.copy()


def _rel_err(got: Any, ref: Any) -> float:
    g = _to_f32_np(got)
    r = _to_f32_np(ref)
    full_scale = float(2.0 * np.max(np.abs(r)))
    if full_scale == 0.0:
        return float(np.max(np.abs(g - r)))
    return float(np.max(np.abs(g - r)) / full_scale)


def test_paged_state_spill_store_direct_io_alignment_lru_and_extent_reuse(tmp_path: Path) -> None:
    max_bytes = 128 * 1024  # 128 KiB (32 x 4096 B pages)
    store = PagedStateSpillStore(str(tmp_path / "spill"), max_disk_bytes=max_bytes, nocache=True)
    assert store.max_disk_bytes() == max_bytes
    assert store.used_disk_bytes() == 0
    if Path("/System/Library").exists():
        # macOS APFS must activate F_NOCACHE direct page-cache bypass
        assert store.direct_active() is True

    rng = np.random.default_rng(11)
    p1 = rng.integers(0, 256, size=36_000, dtype=np.uint8).tobytes()  # 32B hdr + 36000 -> 36864 (9 pages)
    p2 = rng.integers(0, 256, size=40_000, dtype=np.uint8).tobytes()  # 32B hdr + 40000 -> 40960 (10 pages)
    p3 = rng.integers(0, 256, size=56_000, dtype=np.uint8).tobytes()  # 32B hdr + 56000 -> 57344 (14 pages)

    h1 = py_hash_token_prefix([1, 2, 3, 4] * 16)
    h2 = py_hash_token_prefix([5, 6, 7, 8] * 16)
    h3 = py_hash_token_prefix([9, 10, 11, 12] * 16)
    assert len({h1, h2, h3}) == 3

    assert store.put(h1, p1) is True
    assert store.put(h2, p2) is True

    info1 = store.entry_info(h1)
    info2 = store.entry_info(h2)
    assert info1 is not None and info2 is not None
    off1, len1, alen1 = info1
    off2, len2, alen2 = info2
    assert off1 % 4096 == 0 and alen1 % 4096 == 0 and len1 == len(p1)
    assert off2 % 4096 == 0 and alen2 % 4096 == 0 and len2 == len(p2)

    # Touch h1 so h2 becomes the oldest LRU entry; inserting h3 (9+10+14 = 33 > 32 pages) must evict h2!
    assert store.get(h1) == p1
    assert store.put(h3, p3) is True
    assert store.contains(h1) is True
    assert store.contains(h2) is False
    assert store.contains(h3) is True
    assert store.get(h2) is None
    assert store.get(h3) == p3
    assert store.evicted_entries() >= 1

    # Write 8 more payloads (> 320 KiB total > 2.5x max_disk_bytes) to verify atomic reuse of evicted extents!
    for i in range(8):
        pi = rng.integers(0, 256, size=42_000, dtype=np.uint8).tobytes()
        hi = py_hash_token_prefix([100 + i, 200 + i] * 32)
        assert store.put(hi, pi) is True
        assert store.get(hi) == pi
        assert store.used_disk_bytes() <= max_bytes
        assert store.high_water_bytes() <= max_bytes

    slab_file = tmp_path / "spill" / "hybrid_state_l2.slab"
    assert slab_file.is_file()
    assert slab_file.stat().st_size <= max_bytes

    # Oversized record (> max_disk_bytes) returns False cleanly without corrupting live entries
    huge = b"\xAB" * (max_bytes + 4096)
    assert store.put(999_999, huge) is False

    # Also verify standard pread/pwrite fallback mode (nocache=False)
    store_std = PagedStateSpillStore(str(tmp_path / "spill_std"), max_disk_bytes=max_bytes, nocache=False)
    assert store_std.direct_active() is False
    assert store_std.put(h1, p1) is True
    assert store_std.get(h1) == p1


def test_gdn_int8_rowwise_72mib_shrinkage_and_bf16_helpers() -> None:
    rng = np.random.default_rng(42)
    # 72 MiB FP32 GDN state: 30 layers x 20 heads x 128 dv x 245.76 -> exact 72 MiB: (30, 48, 128, 102.4)
    # Use (24, 48, 128, 128) = 18,874,368 float32 = exact 72.00 MiB (75,497,472 bytes)!
    num_rows = 24 * 48 * 128
    row_dim = 128
    gdn_72mib = (rng.standard_normal((num_rows, row_dim)).astype(np.float32)) * 0.35
    # Include an exact-zero row to verify 0.0 preservation
    gdn_72mib[17, :] = 0.0
    raw_f32 = gdn_72mib.tobytes()
    assert len(raw_f32) == 72 * 1024 * 1024

    q_bytes, sc_bytes = py_quantize_int8_rowwise_f32(raw_f32, num_rows, row_dim)
    assert len(q_bytes) == 18 * 1024 * 1024  # exact 4x payload shrinkage: 72 MiB -> 18 MiB!
    assert len(sc_bytes) == num_rows * 4

    rec_bytes = py_dequantize_int8_rowwise_f32(q_bytes, sc_bytes, num_rows, row_dim)
    rec = np.frombuffer(rec_bytes, dtype=np.float32).reshape(num_rows, row_dim)
    np.testing.assert_array_equal(rec[17], np.zeros(row_dim, dtype=np.float32))
    assert _rel_err(rec, gdn_72mib) < 2e-3
    norm_rmse = float(np.sqrt(np.mean((rec - gdn_72mib) ** 2)) / np.max(np.abs(gdn_72mib)))
    assert norm_rmse < 2e-3

    # BF16 helper check on smaller slice
    sub = gdn_72mib[:256].copy()
    bf16_b = py_compress_f32_to_bf16(sub.tobytes())
    assert len(bf16_b) == sub.nbytes // 2
    sub_rec = np.frombuffer(py_decompress_bf16_to_f32(bf16_b), dtype=np.float32).reshape(sub.shape)
    assert _rel_err(sub_rec, sub) < 2e-3


@pytest.mark.parametrize("backend", BACKENDS)
def test_hybrid_state_cache_spills_to_l2_ssd_and_restores_cleanly(tmp_path: Path, backend: str) -> None:
    rng = np.random.default_rng(7)

    def _build_snapshot(seed_scale: float) -> HybridPrefixSnapshot:
        gqa_k = _make_tensor((rng.standard_normal((256, 2, 32)) * seed_scale).astype(np.float16), backend)
        gqa_v = _make_tensor(
            (rng.standard_normal((256, 2, 32)) * seed_scale).astype(np.float16),
            backend,
            bf16=(backend != "numpy"),
        )
        qsa_idx = _make_tensor((rng.standard_normal((256, 16)) * seed_scale).astype(np.float16), backend)
        gdn_s0 = _make_tensor((rng.standard_normal((8, 32, 32)) * seed_scale).astype(np.float32), backend)
        gdn_s1 = _make_tensor((rng.standard_normal((8, 32, 32)) * seed_scale).astype(np.float32), backend)
        conv0 = _make_tensor((rng.standard_normal((3, 192)) * seed_scale).astype(np.float16), backend)
        conv1 = _make_tensor((rng.standard_normal((3, 192)) * seed_scale).astype(np.float16), backend)
        ple_ring = _make_tensor((rng.standard_normal((3, 4, 64)) * seed_scale).astype(np.float16), backend)
        df_k = _make_tensor((rng.standard_normal((256, 2, 16)) * seed_scale).astype(np.float16), backend)
        df_v = _make_tensor((rng.standard_normal((256, 2, 16)) * seed_scale).astype(np.float16), backend)
        bool_arr = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
        if backend == "torch":
            bool_tensor: Any = torch.as_tensor(bool_arr, dtype=torch.bool)
        elif backend == "mlx":
            bool_tensor = mx.array(bool_arr, dtype=mx.bool_)
        else:
            bool_tensor = bool_arr.copy()
        return HybridPrefixSnapshot(
            kv_caches=[(gqa_k, gqa_v, 256)],
            gdn_states=[gdn_s0, gdn_s1],
            gdn_conv_bufs=[conv0, conv1],
            qsa_index_caches=[qsa_idx],
            ple_state=([11, 22], ple_ring),
            dflash_state=(256, False, [(df_k, df_v)]),
            token_history=[1, 2, 3, 4] * 64,
            extra={"mask": bool_tensor},
        )

    state_a = _build_snapshot(0.5)
    state_b = _build_snapshot(0.9)

    cache = HybridStateCache(
        max_ram_entries=1,
        ssd_spill_dir=tmp_path / f"l2_{backend}",
        gdn_spill_dtype="int8_rowwise",
    )
    prefix_a = [1, 2, 3, 4] * 64
    prefix_b = [5, 6, 7, 8] * 64

    cache.put(prefix_a, state_a)
    assert cache.telemetry.ssd_spills == 0
    cache.put(prefix_b, state_b)  # Evicts state_a from L1 RAM -> F_NOCACHE / O_DIRECT L2 SSD slab!
    assert cache.telemetry.ssd_spills == 1

    hit_len, restored_a = cache.match_longest_prefix(prefix_a + [99])
    assert hit_len == 256
    assert restored_a is not None
    assert cache.telemetry.ssd_hits == 1

    # Verify active backend type restoration
    expected_type = np.ndarray if backend == "numpy" else (torch.Tensor if backend == "torch" else mx.array)
    assert isinstance(restored_a.gdn_states[0], expected_type)
    assert isinstance(restored_a.kv_caches[0][0], expected_type)
    assert isinstance(restored_a.gdn_conv_bufs[0], expected_type)

    # GDN recurrent states compressed via int8_rowwise with < 2e-3 relative error
    assert _rel_err(restored_a.gdn_states[0], state_a.gdn_states[0]) < 2e-3
    assert _rel_err(restored_a.gdn_states[1], state_a.gdn_states[1]) < 2e-3

    # GQA KV (including bf16), QSA index KV, GDN conv_buf, PLE ring, and DFlash KV are bit-exact lossless!
    np.testing.assert_array_equal(_to_f32_np(restored_a.kv_caches[0][0]), _to_f32_np(state_a.kv_caches[0][0]))
    np.testing.assert_array_equal(_to_f32_np(restored_a.kv_caches[0][1]), _to_f32_np(state_a.kv_caches[0][1]))
    np.testing.assert_array_equal(_to_f32_np(restored_a.qsa_index_caches[0]), _to_f32_np(state_a.qsa_index_caches[0]))
    np.testing.assert_array_equal(_to_f32_np(restored_a.gdn_conv_bufs[0]), _to_f32_np(state_a.gdn_conv_bufs[0]))
    np.testing.assert_array_equal(_to_f32_np(restored_a.ple_state[1]), _to_f32_np(state_a.ple_state[1]))
    np.testing.assert_array_equal(
        _to_f32_np(restored_a.dflash_state[2][0][0]),
        _to_f32_np(state_a.dflash_state[2][0][0]),
    )
    assert isinstance(restored_a.extra["mask"], expected_type)
    if backend == "mlx":
        assert restored_a.extra["mask"].dtype == mx.bool_
    elif backend == "torch":
        assert restored_a.extra["mask"].dtype == torch.bool
    else:
        assert restored_a.extra["mask"].dtype == np.bool_
    np.testing.assert_array_equal(_to_f32_np(restored_a.extra["mask"]), _to_f32_np(state_a.extra["mask"]))

    # state_a was promoted back to L1 RAM, so an immediate lookup hits L1 RAM (0 extra ssd_hits)!
    hit_len_2, _ = cache.lookup(prefix_a + [100, 101])
    assert hit_len_2 == 256
    assert cache.telemetry.ssd_hits == 1

    # And state_b (which was evicted to L2 SSD during state_a's promotion) reloads cleanly from L2 SSD too!
    hit_b, restored_b = cache.lookup(prefix_b)
    assert hit_b == 256
    assert _rel_err(restored_b.gdn_states[0], state_b.gdn_states[0]) < 2e-3
    assert cache.telemetry.ssd_hits == 2


def test_hybrid_state_cache_custom_object_dtypes_and_l2_deeper_than_l1(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="gdn_spill_dtype"):
        HybridStateCache(ssd_spill_dir=tmp_path / "bad", gdn_spill_dtype="int4")

    @dataclass
    class CustomTurnState:
        gdn_states: list[np.ndarray]
        conv_buf: np.ndarray

    rng = np.random.default_rng(99)
    st_128 = CustomTurnState(
        gdn_states=[rng.standard_normal((4, 32, 32)).astype(np.float32)],
        conv_buf=rng.standard_normal((3, 64)).astype(np.float16),
    )
    st_256 = CustomTurnState(
        gdn_states=[rng.standard_normal((4, 32, 32)).astype(np.float32)],
        conv_buf=rng.standard_normal((3, 64)).astype(np.float16),
    )

    # Test fp32 (0.0 loss) and bf16 GDN spill modes, plus deeper L2 prefix beating shallower L1 prefix!
    for dtype_mode in ("fp32", "bf16"):
        cache = HybridStateCache(
            max_ram_entries=1,
            ssd_spill_dir=tmp_path / f"mode_{dtype_mode}",
            gdn_spill_dtype=dtype_mode,
        )
        toks_256 = [10, 20, 30, 40] * 64
        toks_128 = toks_256[:128]

        cache.put(toks_256, st_256)
        cache.put(toks_128, st_128)  # toks_128 is in L1 RAM; deeper toks_256 was evicted to L2 SSD!

        hit_len, got = cache.match_longest_prefix(toks_256 + [777])
        assert hit_len == 256  # Must pick deeper L2 match (256) over shallower L1 match (128)!
        np.testing.assert_array_equal(got.conv_buf, st_256.conv_buf)
        if dtype_mode == "fp32":
            np.testing.assert_array_equal(got.gdn_states[0], st_256.gdn_states[0])
        else:
            assert _rel_err(got.gdn_states[0], st_256.gdn_states[0]) < 2e-3


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
    ],
)
def test_hybrid_moe_model_prefill_l1_eviction_and_l2_ssd_reload_parity(tmp_path: Path, backend: str) -> None:
    slab_dir = tmp_path / f"qwen4_spill_{backend}.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    model_ref = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend=backend)
    model_cached = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend=backend)

    cache = HybridStateCache(
        block_size=4,
        snapshot_every=8,
        max_snapshots=1,
        ssd_spill_dir=tmp_path / f"model_l2_{backend}",
        gdn_spill_dtype="int8_rowwise",
    )

    prompt_a = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]  # 12 tokens -> snapshots at 8 and 12
    prompt_b = [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]  # disjoint 12 tokens -> evicts prompt_a@12 to SSD!
    tail_a = [15, 16, 17]

    # Reference full forward on prompt_a + tail_a
    logits_ref_all, _ = model_ref.forward_with_hidden(prompt_a + tail_a, last_logits_only=True)
    logits_ref = _to_f32_np(logits_ref_all[-1:])

    # Prefill A, then prefill disjoint B (overwriting active model KV/GDN & spilling A@12 to L2 SSD)
    cache.prefill(model_cached, prompt_a)
    cache.prefill(model_cached, prompt_b)
    assert cache.telemetry.ssd_spills >= 2

    # Revisit A + tail_a: must reload A@12 from L2 SSD, promote to L1, and compute only the 3 new tokens!
    prev_computed = cache.telemetry.computed_tokens
    logits_got, _, matched_len = cache.prefill(model_cached, prompt_a + tail_a)
    assert matched_len == 12
    assert cache.telemetry.computed_tokens - prev_computed == len(tail_a)
    assert cache.telemetry.ssd_hits >= 1

    got_np = _to_f32_np(logits_got)
    np.testing.assert_allclose(got_np, logits_ref, rtol=1e-2, atol=1e-2)
    assert int(np.argmax(got_np, axis=-1)[0]) == int(np.argmax(logits_ref, axis=-1)[0])
