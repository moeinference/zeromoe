"""TDD suite for Task 16 (Metal 4 NAX / 2+1+1 + outliers) and Task 17 Part B (2-phase 512KB SSD + striping)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from zeromoe._rs import PyAlignedArena, PyDirectArenaPrefetcher, PyNvmeSlabReader, py_stripe_slot
from zeromoe.checkpoints import ZMoeManifest, pack_single_expert_record
from zeromoe.hw_profile import (
    detect_apple_metal_nax_support,
    get_apple_metal_backend_label,
    probe_hardware,
)
from zeromoe.kernels.apple_metal_arena_moe import metal_moe_2p1p1_arena_forward
from zeromoe.kernels.apple_metal_moe import (
    GAUSSIAN_LUT_2BIT,
    build_metal_2p1p1_bank_from_numpy,
    metal_dense_2p1p1_matmul,
    metal_moe_2p1p1_forward,
    pack_2p1p1_arena_record_np,
    pack_matrix_2p1p1_g64_np,
)
from zeromoe.runtime.expert_pool import TieredExpertPool
from zeromoe.slab_format import ExpertRecordLayout

mx = pytest.importorskip("mlx.core")


def _rel_err(actual: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref.astype(np.float64)))
    if denom < 1e-12:
        return float(np.max(np.abs(actual.astype(np.float64) - ref.astype(np.float64))))
    return float(np.linalg.norm(actual.astype(np.float64) - ref.astype(np.float64)) / denom)


def _dequant_2p1p1_ref(
    hi: np.ndarray,
    mid: np.ndarray,
    lo1: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    outlier_cols: np.ndarray,
    outlier_vals: np.ndarray,
    plane_mode: int,
) -> np.ndarray:
    """Exact float32 reference reconstruction for `.zmoe v2` `2+1+1` (`plane_mode`: 0=Hi-Gauss, 1=Hi+Mid, 2=Full 4b)."""
    out_d, k_u16 = hi.shape
    in_d = k_u16 * 16
    hi_vals = np.empty((out_d, in_d), dtype=np.float32)
    for b in range(16):
        hi_vals[:, b::16] = ((hi >> (2 * b)) & 3).astype(np.float32)

    mid_vals = np.empty((out_d, in_d), dtype=np.float32)
    lo1_vals = np.empty((out_d, in_d), dtype=np.float32)
    for b in range(32):
        mid_vals[:, b::32] = ((mid >> b) & 1).astype(np.float32)
        lo1_vals[:, b::32] = ((lo1 >> b) & 1).astype(np.float32)

    if plane_mode == 0:
        lut = np.array(GAUSSIAN_LUT_2BIT, dtype=np.float32)
        q_eff = lut[hi_vals.astype(np.int32)]
    elif plane_mode == 1:
        q_eff = hi_vals * 4.0 + mid_vals * 2.0 + 0.5
    else:
        q_eff = hi_vals * 4.0 + mid_vals * 2.0 + lo1_vals

    sc = np.repeat(scales.astype(np.float32), 64, axis=1)
    zr = np.repeat(zeros.astype(np.float32), 64, axis=1)
    w = zr + sc * q_eff
    for r, col in enumerate(outlier_cols.tolist()):
        if 0 <= int(col) < in_d:
            w[:, int(col)] += outlier_vals[:, r].astype(np.float32)
    return w


def _silu(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return x32 / (1.0 + np.exp(-x32))


def test_detect_apple_metal_nax_support_and_fallback_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M5 NAX probe succeeds on g17 and never crashes if compiler rejects Metal 4 headers."""
    detect_apple_metal_nax_support(force_probe=True)
    info = mx.device_info()
    arch = str(info.get("architecture", "")).lower()
    if arch.startswith("applegpu_g17"):
        assert detect_apple_metal_nax_support() is True
        assert get_apple_metal_backend_label() == "Metal4-NAX (g17)"
        assert get_apple_metal_backend_label(use_nax=False) == "simdgroup_matrix"
    hw = probe_hardware()
    assert hw.has_metal4_nax == detect_apple_metal_nax_support()

    # Simulate MLX runtime compiling with -std=metal3.1 (shader compilation raises RuntimeError)
    def _fail_kernel(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("Compiler error: Metal 4 MPP requires -std=metal4.0")

    monkeypatch.setattr(mx.fast, "metal_kernel", _fail_kernel)
    assert detect_apple_metal_nax_support(force_probe=True) is False
    assert get_apple_metal_backend_label() == "simdgroup_matrix"
    # Restore cached live state after test
    monkeypatch.undo()
    detect_apple_metal_nax_support(force_probe=True)


@pytest.mark.parametrize(
    ("backend", "m_tok", "plane_mode"),
    [
        ("nax", 4, 0),
        ("nax", 4, 1),
        ("nax", 4, 2),
        ("nax", 16, 0),
        ("nax", 16, 1),
        ("nax", 16, 2),
        ("nax", 40, 1),
        ("simdgroup_matrix", 1, 0),
        ("simdgroup_matrix", 1, 1),
        ("simdgroup_matrix", 1, 2),
        ("simdgroup_matrix", 4, 0),
        ("simdgroup_matrix", 4, 1),
        ("simdgroup_matrix", 4, 2),
        ("simdgroup_matrix", 16, 0),
        ("simdgroup_matrix", 16, 1),
        ("simdgroup_matrix", 16, 2),
        (None, 8, 2),
    ],
)
def test_metal_2p1p1_with_outliers_nax_and_simdgroup_fallback(
    backend: str | None,
    m_tok: int,
    plane_mode: int,
) -> None:
    """Verify `.zmoe v2` `2+1+1` (`Hi` Gaussian, `Hi+Mid`, `4b`) + `FP16` outliers (`rel_err < 1e-3`)."""
    if backend == "nax" and not detect_apple_metal_nax_support():
        pytest.skip("Metal 4 NAX hardware/compiler not present")

    rng = np.random.default_rng(100 + plane_mode * 10 + m_tok)
    num_e, k_dim, inter_dim, top_k, n_out = 4, 128, 192 if m_tok == 40 else 128, 2, 4
    w13_list, w2_list = [], []
    w13_packed, w2_packed = [], []
    for _ in range(num_e):
        w13 = (rng.standard_normal((2 * inter_dim, k_dim)) * 0.25).astype(np.float32)
        w2 = (rng.standard_normal((k_dim, inter_dim)) * 0.25).astype(np.float32)
        # Inject heavy outlier columns
        w13[:, [5, 37, 71, 119]] *= 18.0
        w2[:, [3, 29, 64, 102]] *= 18.0
        w13_list.append(w13)
        w2_list.append(w2)
        w13_packed.append(pack_matrix_2p1p1_g64_np(w13, num_outliers=n_out))
        w2_packed.append(pack_matrix_2p1p1_g64_np(w2, num_outliers=n_out))

    bank = build_metal_2p1p1_bank_from_numpy(w13_packed, w2_packed, hidden_dim=k_dim, inter_dim=inter_dim)
    x_np = (rng.standard_normal((m_tok, k_dim)) * 0.5).astype(np.float16)
    eids_np = rng.integers(0, num_e, size=(m_tok, top_k), dtype=np.int32)
    # Force duplicate expert in batch to test cooperative coalescing
    if m_tok >= 4:
        eids_np[:4, 0] = 1
    sc_np = rng.uniform(0.1, 0.9, size=(m_tok, top_k)).astype(np.float16)

    out_mx = metal_moe_2p1p1_forward(
        mx.array(x_np),
        mx.array(eids_np),
        mx.array(sc_np),
        bank,
        plane_mode=plane_mode,
        backend=backend,
    )
    mx.eval(out_mx)
    out_np = np.array(out_mx, dtype=np.float32)

    # Exact float32 reference of quantized plane + FP16 outliers
    ref_out = np.zeros((m_tok, k_dim), dtype=np.float32)
    w13_refs = [
        _dequant_2p1p1_ref(p.hi, p.mid, p.lo1, p.scales, p.zeros, p.outlier_cols, p.outlier_vals, plane_mode)
        for p in w13_packed
    ]
    w2_refs = [
        _dequant_2p1p1_ref(p.hi, p.mid, p.lo1, p.scales, p.zeros, p.outlier_cols, p.outlier_vals, plane_mode)
        for p in w2_packed
    ]
    x_f32 = x_np.astype(np.float32)
    for t in range(m_tok):
        for s in range(top_k):
            e = int(eids_np[t, s])
            w13_r = w13_refs[e]
            gate = x_f32[t] @ w13_r[:inter_dim].T
            up = x_f32[t] @ w13_r[inter_dim:].T
            act = _silu(gate) * up
            y = act @ w2_refs[e].T
            ref_out[t] += y * float(sc_np[t, s])

    assert _rel_err(out_np, ref_out) < 1e-3


@pytest.mark.parametrize("backend", ["nax", "simdgroup_matrix"])
def test_metal_dense_2p1p1_prefill_with_outliers(backend: str) -> None:
    """Verify dense `M=32` `2+1+1` + outlier matmul on NAX `32x64` and double-buffered `simdgroup_matrix`."""
    if backend == "nax" and not detect_apple_metal_nax_support():
        pytest.skip("Metal 4 NAX hardware/compiler not present")

    rng = np.random.default_rng(77)
    m_tok, k_dim, n_dim = 32, 192, 128
    w_f32 = (rng.standard_normal((n_dim, k_dim)) * 0.2).astype(np.float32)
    w_f32[:, [11, 53, 100, 177]] *= 20.0
    packed = pack_matrix_2p1p1_g64_np(w_f32, num_outliers=4)
    x_np = (rng.standard_normal((m_tok, k_dim)) * 0.5).astype(np.float16)

    for plane_mode in (0, 1, 2):
        y_mx = metal_dense_2p1p1_matmul(
            mx.array(x_np),
            mx.array(packed.hi),
            mx.array(packed.mid),
            mx.array(packed.lo1),
            mx.array(packed.scales),
            mx.array(packed.zeros),
            mx.array(packed.outlier_cols),
            mx.array(packed.outlier_vals),
            plane_mode=plane_mode,
            backend=backend,
        )
        mx.eval(y_mx)
        w_ref = _dequant_2p1p1_ref(
            packed.hi,
            packed.mid,
            packed.lo1,
            packed.scales,
            packed.zeros,
            packed.outlier_cols,
            packed.outlier_vals,
            plane_mode,
        )
        ref = x_np.astype(np.float32) @ w_ref.T
        assert _rel_err(np.array(y_mx), ref) < 1e-3


def test_metal_arena_2p1p1_nax_and_fallback() -> None:
    """Verify `metal_moe_2p1p1_arena_forward` with mixed resident (`>=0`) and `DirectArena` (`<=-2`) slots."""
    rng = np.random.default_rng(91)
    num_e, m_tok, k_dim, inter_dim, top_k = 4, 8, 128, 128, 2
    w13_packed = []
    w2_packed = []
    for _ in range(num_e):
        w13 = (rng.standard_normal((2 * inter_dim, k_dim)) * 0.2).astype(np.float32)
        w2 = (rng.standard_normal((k_dim, inter_dim)) * 0.2).astype(np.float32)
        w13[:, [5, 37, 71, 119]] *= 18.0
        w2[:, [3, 29, 64, 102]] *= 18.0
        w13_packed.append(pack_matrix_2p1p1_g64_np(w13, num_outliers=4))
        w2_packed.append(pack_matrix_2p1p1_g64_np(w2, num_outliers=4))

    bank = build_metal_2p1p1_bank_from_numpy(w13_packed[:2], w2_packed[:2], hidden_dim=k_dim, inter_dim=inter_dim)
    x_np = (rng.standard_normal((m_tok, k_dim)) * 0.5).astype(np.float16)
    # Mix resident experts (0, 1) and DirectArena slots (-2 -> arena slot 0, -3 -> arena slot 1)
    logical_eids = np.array([[0, 2], [1, 3], [2, 3], [0, 2], [3, 1], [2, 0], [3, 2], [1, 3]], dtype=np.int32)
    encoded_eids = np.where(logical_eids >= 2, -(logical_eids - 2 + 2), logical_eids).astype(np.int32)
    sc_np = rng.uniform(0.2, 0.8, size=(m_tok, top_k)).astype(np.float16)

    backends = ["simdgroup_matrix"]
    if detect_apple_metal_nax_support():
        backends.append("nax")

    for include_v2 in (False, True):
        rec2 = pack_2p1p1_arena_record_np(w13_packed[2], w2_packed[2], include_v2_planes=include_v2)
        rec3 = pack_2p1p1_arena_record_np(w13_packed[3], w2_packed[3], include_v2_planes=include_v2)
        stride_b = ((max(len(rec2), len(rec3)) + 15) // 16) * 16
        arena_buf = np.zeros((2, stride_b), dtype=np.uint8)
        arena_buf[0, : len(rec2)] = np.frombuffer(rec2, dtype=np.uint8)
        arena_buf[1, : len(rec3)] = np.frombuffer(rec3, dtype=np.uint8)
        arena_u32 = mx.array(arena_buf.view(np.uint32).reshape(-1))
        arena_stride_u32 = stride_b // 4
        arena_v2_mode = 1 if include_v2 else 0
        arena_plane = 1 if include_v2 else 0

        w13_refs = [
            _dequant_2p1p1_ref(
                w13_packed[e].hi,
                w13_packed[e].mid,
                w13_packed[e].lo1,
                w13_packed[e].scales,
                w13_packed[e].zeros,
                w13_packed[e].outlier_cols if (e < 2 or include_v2) else np.zeros((0,), dtype=np.int32),
                w13_packed[e].outlier_vals if (e < 2 or include_v2) else np.zeros((2 * inter_dim, 0), dtype=np.float16),
                1 if e < 2 else arena_plane,
            )
            for e in range(num_e)
        ]
        w2_refs = [
            _dequant_2p1p1_ref(
                w2_packed[e].hi,
                w2_packed[e].mid,
                w2_packed[e].lo1,
                w2_packed[e].scales,
                w2_packed[e].zeros,
                w2_packed[e].outlier_cols if (e < 2 or include_v2) else np.zeros((0,), dtype=np.int32),
                w2_packed[e].outlier_vals if (e < 2 or include_v2) else np.zeros((k_dim, 0), dtype=np.float16),
                1 if e < 2 else arena_plane,
            )
            for e in range(num_e)
        ]
        ref_out = np.zeros((m_tok, k_dim), dtype=np.float32)
        x_f32 = x_np.astype(np.float32)
        for t in range(m_tok):
            for s in range(top_k):
                e = int(logical_eids[t, s])
                gate = x_f32[t] @ w13_refs[e][:inter_dim].T
                up = x_f32[t] @ w13_refs[e][inter_dim:].T
                y = (_silu(gate) * up) @ w2_refs[e].T
                ref_out[t] += y * float(sc_np[t, s])

        for be in backends:
            y_mx = metal_moe_2p1p1_arena_forward(
                mx.array(x_np),
                mx.array(encoded_eids),
                mx.array(sc_np),
                bank,
                arena_u32=arena_u32,
                arena_stride_u32=arena_stride_u32,
                plane_mode=1,
                arena_v2_mode=arena_v2_mode,
                backend=be,
            )
            mx.eval(y_mx)
            assert _rel_err(np.array(y_mx), ref_out) < 1e-3


def test_two_phase_512kb_w13_first_and_atomic_epoch_cancel(tmp_path: Path) -> None:
    """Verify 2-phase `512 KiB` chunked `w13`-first reads and `cancel_stale_prefetch(epoch)` abort."""
    slab_path = tmp_path / "experts_hi.bin"
    num_layers, num_experts = 2, 8
    w13_bytes = 1024 * 1024  # 1 MiB (2 x 512 KiB chunks)
    w2_bytes = 1024 * 1024  # 1 MiB (2 x 512 KiB chunks)
    record_bytes = w13_bytes + w2_bytes  # 2 MiB per expert

    expected: dict[tuple[int, int], bytes] = {}
    with slab_path.open("wb") as f:
        for l_idx in range(num_layers):
            for e_idx in range(num_experts):
                # Distinct pattern for w13 vs w2
                a = np.full((w13_bytes,), (l_idx * 17 + e_idx * 5 + 1) & 0xFF, dtype=np.uint8)
                b = np.full((w2_bytes,), (l_idx * 31 + e_idx * 9 + 7) & 0xFF, dtype=np.uint8)
                rec = a.tobytes() + b.tobytes()
                expected[(l_idx, e_idx)] = rec
                f.write(rec)

    pf = PyDirectArenaPrefetcher(str(slab_path), num_layers, num_experts, record_bytes, nocache=True)
    arena = PyAlignedArena(num_experts, record_bytes)

    # 1. 2-phase read: Phase A (w13) completes before/independently, then Phase B (w2) completes
    tasks = [(0, 2, 0), (1, 5, 1)]
    ep1 = pf.submit_two_phase(arena, tasks, w13_bytes)
    assert ep1 == 1
    pa_bytes, pa_cancelled = pf.wait_phase_a()
    assert not pa_cancelled
    assert pa_bytes >= 2 * w13_bytes
    assert pf.phase_a_completed_epoch() >= ep1
    # Verify Phase A w13 data is already valid in arena!
    assert arena.read_slot_bytes(0, w13_bytes) == expected[(0, 2)][:w13_bytes]
    assert arena.read_slot_bytes(1, w13_bytes) == expected[(1, 5)][:w13_bytes]

    tot_bytes = pf.wait()
    assert tot_bytes >= 2 * record_bytes
    assert not pf.was_cancelled()
    assert arena.read_slot_bytes(0, record_bytes) == expected[(0, 2)]
    assert arena.read_slot_bytes(1, record_bytes) == expected[(1, 5)]

    # 2. Atomic cancellation epoch aborts remaining 512 KiB chunks & wait_phase_a surfaces cancel + resets acc_bytes
    big_tasks = [(l_i, e_i, e_i) for l_i in range(2) for e_i in range(4)]
    ep2 = pf.submit_two_phase(arena, big_tasks, w13_bytes)
    pf.cancel_stale_prefetch(ep2)
    pa_bytes2, pa_cancelled2 = pf.wait_phase_a()
    assert pa_cancelled2 is True
    assert pa_bytes2 < len(big_tasks) * record_bytes
    cancelled_bytes = pf.wait()
    assert pf.was_cancelled() is True
    assert cancelled_bytes < len(big_tasks) * record_bytes

    # 3. Subsequent non-cancelled wave completes cleanly and does not inherit prior acc_bytes
    ep3 = pf.submit_two_phase(arena, [(1, 7, 3)], w13_bytes)
    assert ep3 > ep2
    pa_bytes3, pa_cancelled3 = pf.wait_phase_a()
    assert pa_cancelled3 is False
    assert pa_bytes3 <= record_bytes
    n3 = pf.wait()
    assert pf.was_cancelled() is False
    assert n3 == record_bytes
    assert arena.read_slot_bytes(3, record_bytes) == expected[(1, 7)]


def test_multi_ssd_raid0_striping_reader_and_pool(tmp_path: Path) -> None:
    """Verify multi-directory RAID-0 striping `(layer, expert_id) -> stripe` matches unstriped slab bit-for-bit."""
    num_layers, num_experts = 3, 6
    hidden_dim, inter_dim = 64, 64
    layout = ExpertRecordLayout.from_dims(hidden_dim, inter_dim)

    rng = np.random.default_rng(314)
    unstriped_dir = tmp_path / "unstriped"
    unstriped_dir.mkdir(parents=True)
    stripe_dirs = [tmp_path / f"ssd{i}" for i in range(3)]
    for sd in stripe_dirs:
        sd.mkdir(parents=True)

    # Build identical manifest in unstriped and stripe_dirs[0]
    manifest = ZMoeManifest(
        format_version="zmoe-2plus2-v1",
        model_id="test-striped",
        model_type="qwen3_5_moe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=2,
        hidden_dim=hidden_dim,
        moe_inter_dim=inter_dim,
        group_size=64,
        layout={},
        skipped_multimodal_tensors=0,
        classified_tensor_count=0,
        profile="M",
    )
    manifest.save(unstriped_dir)

    hi_records: dict[tuple[int, int], bytes] = {}
    stripe_buckets: list[list[bytes]] = [[] for _ in range(3)]
    seen_stripes: set[int] = set()
    with (unstriped_dir / "experts_hi.bin").open("wb") as f_hi, (unstriped_dir / "experts_lo.bin").open("wb") as f_lo:
        for l_i in range(num_layers):
            for e_i in range(num_experts):
                w13 = rng.standard_normal((2 * inter_dim, hidden_dim)).astype(np.float32)
                w2 = rng.standard_normal((hidden_dim, inter_dim)).astype(np.float32)
                hi_rec, lo_rec = pack_single_expert_record(w13, w2, layout)
                hi_records[(l_i, e_i)] = hi_rec
                f_hi.write(hi_rec)
                f_lo.write(lo_rec)
                s_idx, local_slot = py_stripe_slot(l_i, e_i, num_layers, num_experts, len(stripe_dirs))
                seen_stripes.add(s_idx)
                while len(stripe_buckets[s_idx]) <= local_slot:
                    stripe_buckets[s_idx].append(b"")
                stripe_buckets[s_idx][local_slot] = hi_rec

    # Ensure experts actually distributed across all 3 stripes
    assert seen_stripes == {0, 1, 2}

    stripe_hi_paths: list[str] = []
    for s_idx, sd in enumerate(stripe_dirs):
        p = sd / "experts_hi.bin"
        stripe_hi_paths.append(str(p))
        with p.open("wb") as f_s:
            for rec in stripe_buckets[s_idx]:
                f_s.write(rec)

    # 1. Verify PyNvmeSlabReader striped mode matches every record bit-for-bit
    reader = PyNvmeSlabReader(
        stripe_hi_paths[0],
        num_layers,
        num_experts,
        layout.hi_record_bytes,
        nocache=True,
        stripe_paths=stripe_hi_paths,
    )
    arena = PyAlignedArena(num_layers * num_experts, layout.hi_record_bytes)
    all_tasks = [(l_i, e_i, l_i * num_experts + e_i) for l_i in range(num_layers) for e_i in range(num_experts)]
    n_read = reader.pread_batch(arena, all_tasks)
    assert n_read == len(all_tasks) * layout.hi_record_bytes
    for l_i, e_i, slot in all_tasks:
        assert arena.read_slot_bytes(slot, layout.hi_record_bytes) == hi_records[(l_i, e_i)][: layout.hi_record_bytes]

    # 2. Verify PyDirectArenaPrefetcher striped mode
    dpf = PyDirectArenaPrefetcher(
        stripe_hi_paths[0],
        num_layers,
        num_experts,
        layout.hi_record_bytes,
        nocache=True,
        stripe_paths=stripe_hi_paths,
    )
    arena2 = PyAlignedArena(num_layers * num_experts, layout.hi_record_bytes)
    dpf.submit_two_phase(arena2, all_tasks, layout.w13_hi_bytes + layout.w13_scale_bytes + layout.w13_zero_bytes)
    assert dpf.wait() == len(all_tasks) * layout.hi_record_bytes
    for l_i, e_i, slot in all_tasks:
        assert arena2.read_slot_bytes(slot, layout.hi_record_bytes) == hi_records[(l_i, e_i)][: layout.hi_record_bytes]

    # 3. Verify TieredExpertPool with ssd_stripe_dirs
    pool = TieredExpertPool(
        unstriped_dir,
        hot_slots_per_layer=0,
        warm_slots_per_layer=0,
        use_direct_arena=True,
        ssd_stripe_dirs=stripe_dirs,
    )
    pool.direct_prefetcher.submit_two_phase(
        pool.hi_arena,
        [(2, 4, 0), (1, 1, 1)],
        layout.w13_hi_bytes + layout.w13_scale_bytes + layout.w13_zero_bytes,
    )
    pool.wait_direct_prefetch()
    assert pool.hi_arena.read_slot_bytes(0, layout.hi_record_bytes) == hi_records[(2, 4)][: layout.hi_record_bytes]
    assert pool.hi_arena.read_slot_bytes(1, layout.hi_record_bytes) == hi_records[(1, 1)][: layout.hi_record_bytes]


def test_cancelled_prefetch_rolls_back_slru_residency(tmp_path: Path) -> None:
    """Verify cancelled `submit_direct_prefetch` rolls back SLRU slots so step resolution treats them as misses."""
    num_layers, num_experts = 2, 6
    hidden_dim, inter_dim = 64, 64
    layout = ExpertRecordLayout.from_dims(hidden_dim, inter_dim)
    rng = np.random.default_rng(515)

    slab_dir = tmp_path / "slab"
    slab_dir.mkdir(parents=True)
    manifest = ZMoeManifest(
        format_version="zmoe-2plus2-v1",
        model_id="test-cancel-slru",
        model_type="qwen3_5_moe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=2,
        hidden_dim=hidden_dim,
        moe_inter_dim=inter_dim,
        group_size=64,
        layout={},
        skipped_multimodal_tensors=0,
        classified_tensor_count=0,
        profile="M",
    )
    manifest.save(slab_dir)

    hi_records: dict[tuple[int, int], bytes] = {}
    with (slab_dir / "experts_hi.bin").open("wb") as f_hi, (slab_dir / "experts_lo.bin").open("wb") as f_lo:
        for l_i in range(num_layers):
            for e_i in range(num_experts):
                w13 = rng.standard_normal((2 * inter_dim, hidden_dim)).astype(np.float32)
                w2 = rng.standard_normal((hidden_dim, inter_dim)).astype(np.float32)
                hi_rec, lo_rec = pack_single_expert_record(w13, w2, layout)
                hi_records[(l_i, e_i)] = hi_rec
                f_hi.write(hi_rec)
                f_lo.write(lo_rec)

    pool = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=0,
        warm_slots_per_layer=0,
        use_direct_arena=True,
        direct_arena_slots=16,
    )
    free_before = len(pool._direct_free_slots)
    n_pf = pool.submit_direct_prefetch(1, [2, 4])
    assert n_pf == 2
    # Pending wave must not be marked resident before completion!
    assert not pool._has_direct_cached((1, 2))
    assert not pool._has_direct_cached((1, 4))
    lut_inflight = pool.get_direct_arena_enc_lut(1)
    assert lut_inflight[2] == -1 and lut_inflight[4] == -1

    pool.cancel_stale_prefetch()
    pa_bytes, pa_cancelled = pool.wait_direct_prefetch_phase_a()
    assert pa_cancelled is True
    assert pa_bytes >= 0
    pool.wait_direct_prefetch()

    # After cancellation rollback: 0 cached, all free slots restored, LUT reports -1
    assert not pool._has_direct_cached((1, 2))
    assert not pool._has_direct_cached((1, 4))
    assert len(pool._direct_free_slots) == free_before
    lut_after = pool.get_direct_arena_enc_lut(1)
    assert lut_after[2] == -1 and lut_after[4] == -1
    assert pool.layer_is_fully_arena_resident(1) is False

    # Step resolution must treat (1, 2) and (1, 4) as misses (0 prefetch hits) and load valid slab bytes
    enc, _ = pool.resolve_step_experts_direct_arena(
        1,
        np.array([[2, 4]], dtype=np.int32),
        np.array([[0.6, 0.4]], dtype=np.float32),
    )
    assert pool.telemetry.async_prefetch_hits == 0
    assert pool.telemetry.async_prefetch_misses == 2
    slot_2 = int(-enc[0, 0] - 2)
    slot_4 = int(-enc[0, 1] - 2)
    assert slot_2 >= 0 and slot_4 >= 0 and slot_2 != slot_4
    assert pool.hi_arena.read_slot_bytes(slot_2, layout.hi_record_bytes) == hi_records[(1, 2)][: layout.hi_record_bytes]
    assert pool.hi_arena.read_slot_bytes(slot_4, layout.hi_record_bytes) == hi_records[(1, 4)][: layout.hi_record_bytes]
