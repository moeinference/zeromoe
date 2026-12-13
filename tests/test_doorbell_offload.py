"""TDD tests for Milestone 3 Task 17 (Part A): Desktop DDR5 DoorbellCpuMoePool & --defer-cold-tail."""

from __future__ import annotations

import numpy as np
import pytest

from zeromoe._rs import (
    DoorbellCpuMoePool,
    py_dequant_cold_hi2_g64,
    py_dequant_int4_g64,
    py_pack_2plus2_g64,
    py_pack_hi_mid_g64,
    py_pack_int4_g64,
)
from zeromoe.cli import build_parser
from zeromoe.hw_profile import HardwareProfile, compute_pcie_cpu_cold_split, probe_hardware
from zeromoe.runtime.doorbell_offload import (
    DoorbellOffloadCoordinator,
    apply_cold_tail_deferral,
)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _dequant_3bit_hi_mid_np(
    hi_u32: np.ndarray,
    mid_u32: np.ndarray,
    sc_f16: np.ndarray,
    zr_f16: np.ndarray,
    rows: int,
    in_dim: int,
) -> np.ndarray:
    n_groups = in_dim // 64
    out = np.zeros((rows, in_dim), dtype=np.float32)
    for r in range(rows):
        for g in range(n_groups):
            s4 = float(sc_f16[r, g])
            z = float(zr_f16[r, g])
            for idx in range(64):
                hw = int(hi_u32[r, g * 4 + (idx // 16)])
                mw = int(mid_u32[r, g * 2 + (idx // 32)])
                q_hi = (hw >> (2 * (idx % 16))) & 0x3
                q_mid = (mw >> (idx % 32)) & 0x1
                q3 = (q_hi << 1) | q_mid
                out[r, g * 64 + idx] = z + s4 * (2.0 * float(q3) + 0.5)
    return out


def _make_packed_moe_batch(
    rng: np.random.Generator,
    *,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    bits: int,
) -> dict[str, np.ndarray]:
    w13_f32 = (rng.standard_normal((num_experts, 2 * inter_dim, hidden_dim)) * 0.08).astype(np.float32)
    w2_f32 = (rng.standard_normal((num_experts, hidden_dim, inter_dim)) * 0.08).astype(np.float32)

    w13_q_list, w13_mid_list, w13_s_list, w13_z_list, w13_ref = [], [], [], [], []
    w2_q_list, w2_mid_list, w2_s_list, w2_z_list, w2_ref = [], [], [], [], []

    for e in range(num_experts):
        if bits == 4:
            q13_b, s13_b, z13_b = py_pack_int4_g64(w13_f32[e].tobytes(), 2 * inter_dim, hidden_dim)
            q2_b, s2_b, z2_b = py_pack_int4_g64(w2_f32[e].tobytes(), hidden_dim, inter_dim)
            q13 = np.frombuffer(q13_b, dtype=np.uint32).reshape(2 * inter_dim, hidden_dim // 8).copy()
            s13 = np.frombuffer(s13_b, dtype=np.float16).reshape(2 * inter_dim, hidden_dim // 64).copy()
            z13 = np.frombuffer(z13_b, dtype=np.float16).reshape(2 * inter_dim, hidden_dim // 64).copy()
            q2 = np.frombuffer(q2_b, dtype=np.uint32).reshape(hidden_dim, inter_dim // 8).copy()
            s2 = np.frombuffer(s2_b, dtype=np.float16).reshape(hidden_dim, inter_dim // 64).copy()
            z2 = np.frombuffer(z2_b, dtype=np.float16).reshape(hidden_dim, inter_dim // 64).copy()
            ref13 = (
                np.frombuffer(py_dequant_int4_g64(q13_b, s13_b, z13_b, 2 * inter_dim, hidden_dim), dtype=np.float32)
                .reshape(2 * inter_dim, hidden_dim)
                .copy()
            )
            ref2 = (
                np.frombuffer(py_dequant_int4_g64(q2_b, s2_b, z2_b, hidden_dim, inter_dim), dtype=np.float32)
                .reshape(hidden_dim, inter_dim)
                .copy()
            )
        elif bits == 2:
            q13_b, _, s13_b, z13_b = py_pack_2plus2_g64(w13_f32[e].tobytes(), 2 * inter_dim, hidden_dim)
            q2_b, _, s2_b, z2_b = py_pack_2plus2_g64(w2_f32[e].tobytes(), hidden_dim, inter_dim)
            q13 = np.frombuffer(q13_b, dtype=np.uint32).reshape(2 * inter_dim, hidden_dim // 16).copy()
            s13 = np.frombuffer(s13_b, dtype=np.float16).reshape(2 * inter_dim, hidden_dim // 64).copy()
            z13 = np.frombuffer(z13_b, dtype=np.float16).reshape(2 * inter_dim, hidden_dim // 64).copy()
            q2 = np.frombuffer(q2_b, dtype=np.uint32).reshape(hidden_dim, inter_dim // 16).copy()
            s2 = np.frombuffer(s2_b, dtype=np.float16).reshape(hidden_dim, inter_dim // 64).copy()
            z2 = np.frombuffer(z2_b, dtype=np.float16).reshape(hidden_dim, inter_dim // 64).copy()
            ref13 = (
                np.frombuffer(
                    py_dequant_cold_hi2_g64(q13_b, s13_b, z13_b, 2 * inter_dim, hidden_dim), dtype=np.float32
                )
                .reshape(2 * inter_dim, hidden_dim)
                .copy()
            )
            ref2 = (
                np.frombuffer(py_dequant_cold_hi2_g64(q2_b, s2_b, z2_b, hidden_dim, inter_dim), dtype=np.float32)
                .reshape(hidden_dim, inter_dim)
                .copy()
            )
        else:
            assert bits == 3
            q13_b, m13_b, s13_b, z13_b = py_pack_hi_mid_g64(w13_f32[e].tobytes(), 2 * inter_dim, hidden_dim)
            q2_b, m2_b, s2_b, z2_b = py_pack_hi_mid_g64(w2_f32[e].tobytes(), hidden_dim, inter_dim)
            q13 = np.frombuffer(q13_b, dtype=np.uint32).reshape(2 * inter_dim, hidden_dim // 16).copy()
            m13 = np.frombuffer(m13_b, dtype=np.uint32).reshape(2 * inter_dim, hidden_dim // 32).copy()
            s13 = np.frombuffer(s13_b, dtype=np.float16).reshape(2 * inter_dim, hidden_dim // 64).copy()
            z13 = np.frombuffer(z13_b, dtype=np.float16).reshape(2 * inter_dim, hidden_dim // 64).copy()
            q2 = np.frombuffer(q2_b, dtype=np.uint32).reshape(hidden_dim, inter_dim // 16).copy()
            m2 = np.frombuffer(m2_b, dtype=np.uint32).reshape(hidden_dim, inter_dim // 32).copy()
            s2 = np.frombuffer(s2_b, dtype=np.float16).reshape(hidden_dim, inter_dim // 64).copy()
            z2 = np.frombuffer(z2_b, dtype=np.float16).reshape(hidden_dim, inter_dim // 64).copy()
            ref13 = _dequant_3bit_hi_mid_np(q13, m13, s13, z13, 2 * inter_dim, hidden_dim)
            ref2 = _dequant_3bit_hi_mid_np(q2, m2, s2, z2, hidden_dim, inter_dim)
            w13_mid_list.append(m13)
            w2_mid_list.append(m2)

        w13_q_list.append(q13)
        w13_s_list.append(s13)
        w13_z_list.append(z13)
        w13_ref.append(ref13)
        w2_q_list.append(q2)
        w2_s_list.append(s2)
        w2_z_list.append(z2)
        w2_ref.append(ref2)

    return {
        "w13_q": np.stack(w13_q_list, axis=0),
        "w13_mid": np.stack(w13_mid_list, axis=0) if w13_mid_list else None,
        "w13_s": np.stack(w13_s_list, axis=0),
        "w13_z": np.stack(w13_z_list, axis=0),
        "w2_q": np.stack(w2_q_list, axis=0),
        "w2_mid": np.stack(w2_mid_list, axis=0) if w2_mid_list else None,
        "w2_s": np.stack(w2_s_list, axis=0),
        "w2_z": np.stack(w2_z_list, axis=0),
        "w13_ref": np.stack(w13_ref, axis=0),
        "w2_ref": np.stack(w2_ref, axis=0),
    }


def _reference_moe_forward(
    x: np.ndarray,
    token_indices: list[int],
    expert_indices: list[int],
    router_weights: list[float],
    w13_ref: np.ndarray,
    w2_ref: np.ndarray,
) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    inter_dim = w2_ref.shape[2]
    for t_i, e_i, alpha in zip(token_indices, expert_indices, router_weights, strict=True):
        proj13 = w13_ref[e_i] @ x[t_i]
        gate = proj13[:inter_dim]
        up = proj13[inter_dim:]
        act = _silu(gate) * up
        y = w2_ref[e_i] @ act
        out[t_i] += float(alpha) * y
    return out


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_doorbell_pauses_h2d_dma_during_active_cpu_split(bits: int) -> None:
    rng = np.random.default_rng(3095 + bits)
    num_tokens, num_experts, hidden_dim, inter_dim = 4, 6, 256, 128
    x = (rng.standard_normal((num_tokens, hidden_dim)) * 0.5).astype(np.float32)
    packed = _make_packed_moe_batch(
        rng,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        bits=bits,
    )
    token_indices = [0, 0, 1, 2, 2, 3, 3]
    expert_indices = [0, 4, 2, 1, 4, 5, 3]
    router_weights = [0.42, 0.18, 0.65, 0.30, 0.25, 0.51, 0.19]

    ref_out = _reference_moe_forward(
        x,
        token_indices,
        expert_indices,
        router_weights,
        packed["w13_ref"],
        packed["w2_ref"],
    )

    pool = DoorbellCpuMoePool(num_threads=4)
    assert pool.num_threads() == 4
    assert pool.is_dma_paused() is False

    out, dma_was_paused_throughout = pool.run_cold_experts_with_dma_probe(
        x,
        token_indices,
        expert_indices,
        router_weights,
        hidden_dim,
        inter_dim,
        num_experts,
        bits,
        packed["w13_q"],
        packed["w13_s"],
        packed["w13_z"],
        packed["w2_q"],
        packed["w2_s"],
        packed["w2_z"],
        packed["w13_mid"],
        packed["w2_mid"],
    )
    assert dma_was_paused_throughout is True
    assert pool.is_dma_paused() is False
    assert pool.dma_pause_count() >= 1
    assert pool.active_epoch() >= 2  # Phase 1 (W13+SwiGLU) + Phase 2 (W2)
    np.testing.assert_allclose(out, ref_out, rtol=1e-3, atol=1e-3)


def test_doorbell_persistent_threads_reuse_epoch_across_bursts() -> None:
    rng = np.random.default_rng(1701)
    hidden_dim, inter_dim = 192, 128
    packed = _make_packed_moe_batch(rng, num_experts=3, hidden_dim=hidden_dim, inter_dim=inter_dim, bits=4)
    pool = DoorbellCpuMoePool(num_threads=3)
    prev_epoch = pool.active_epoch()
    for step in range(4):
        x = (rng.standard_normal((2, hidden_dim)) * 0.4).astype(np.float32)
        t_idx = [0, 1]
        e_idx = [step % 3, (step + 1) % 3]
        rw = [0.6, 0.4]
        ref = _reference_moe_forward(x, t_idx, e_idx, rw, packed["w13_ref"], packed["w2_ref"])
        out = pool.run_cold_experts(
            x,
            t_idx,
            e_idx,
            rw,
            hidden_dim,
            inter_dim,
            3,
            4,
            packed["w13_q"],
            packed["w13_s"],
            packed["w13_z"],
            packed["w2_q"],
            packed["w2_s"],
            packed["w2_z"],
        )
        assert pool.active_epoch() > prev_epoch
        prev_epoch = pool.active_epoch()
        assert pool.is_dma_paused() is False
        np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)


def test_pcie_cpu_cold_split_gating_and_bandwidth_ratio() -> None:
    # 1. Slow Xeon vCPU (Colab-like: host_dram_gbps < 38.0) -> auto-disabled
    colab_split = compute_pcie_cpu_cold_split(
        10,
        host_dram_gbps=18.5,
        physical_cores=8,
        pcie_gbps=12.0,
        is_unified_memory=False,
    )
    assert colab_split.enabled is False
    assert colab_split.cpu_experts == 0
    assert colab_split.gpu_experts == 10

    # 2. Fast DDR5 but < 6 physical cores -> auto-disabled
    quad_split = compute_pcie_cpu_cold_split(
        10,
        host_dram_gbps=64.0,
        physical_cores=4,
        pcie_gbps=24.0,
        is_unified_memory=False,
    )
    assert quad_split.enabled is False
    assert quad_split.cpu_experts == 0
    assert quad_split.gpu_experts == 10

    # 3. Unified memory (Apple Silicon) -> auto-disabled (no PCIe CPU/GPU split)
    mac_split = compute_pcie_cpu_cold_split(
        10,
        host_dram_gbps=150.0,
        physical_cores=10,
        pcie_gbps=24.0,
        is_unified_memory=True,
    )
    assert mac_split.enabled is False
    assert mac_split.cpu_experts == 0

    # 4. Exact boundary (host_dram_gbps == 38.0, physical_cores == 6) -> enabled
    edge_split = compute_pcie_cpu_cold_split(
        8,
        host_dram_gbps=38.0,
        physical_cores=6,
        pcie_gbps=24.0,
        is_unified_memory=False,
    )
    assert edge_split.enabled is True
    assert 0 < edge_split.cpu_experts < 8
    assert edge_split.cpu_experts + edge_split.gpu_experts == 8

    # 5. Desktop DDR5 workstation -> exact floor(N_cold * BW_cpu_eff / (BW_cpu_eff + BW_pcie))
    desk_split = compute_pcie_cpu_cold_split(
        9,
        host_dram_gbps=64.0,
        physical_cores=8,
        pcie_gbps=24.0,
        is_unified_memory=False,
        cpu_efficiency=0.75,
    )
    assert desk_split.enabled is True
    # bw_cpu_eff = 48.0, frac = 48 / (48 + 24) = 2/3, floor(9 * 2/3) = 6
    assert desk_split.cpu_experts == 6
    assert desk_split.gpu_experts == 3


def test_apply_cold_tail_deferral_watch_your_norms() -> None:
    topk_ids = np.array(
        [
            [10, 11, 12, 13],  # 10=hot, 11/12/13=cold
            [20, 21, 22, 23],  # all cold, argmax=20 (0.55)
        ],
        dtype=np.int32,
    )
    topk_weights = np.array(
        [
            [0.45, 0.30, 0.15, 0.10],
            [0.55, 0.25, 0.12, 0.08],
        ],
        dtype=np.float32,
    )
    cold_miss_mask = np.array(
        [
            [False, True, True, True],
            [True, True, True, True],
        ],
        dtype=bool,
    )

    # Default max_defer_k=0: lossless, zero experts deferred
    ids0, w0 = apply_cold_tail_deferral(topk_ids, topk_weights, cold_miss_mask)
    np.testing.assert_array_equal(ids0, topk_ids)
    np.testing.assert_allclose(w0, topk_weights)
    assert np.allclose(w0.sum(axis=-1), 1.0)

    # Opt-in max_defer_k=2: drops lowest 2 cold-miss slots per token without renormalizing!
    ids2, w2 = apply_cold_tail_deferral(topk_ids, topk_weights, cold_miss_mask, max_defer_k=2)
    # Row 0: drops 13 (0.10) and 12 (0.15), keeps 10 (0.45) and 11 (0.30) -> sum = 0.75 < 1.0
    assert ids2[0].tolist() == [10, 11, -1, -1]
    np.testing.assert_allclose(w2[0], [0.45, 0.30, 0.0, 0.0], atol=1e-6)
    assert float(w2[0].sum()) == pytest.approx(0.75, abs=1e-6)
    assert float(w2[0].sum()) < 1.0

    # Row 1: drops 23 (0.08) and 22 (0.12), keeps argmax 20 (0.55) and 21 (0.25) -> sum = 0.80 < 1.0
    assert ids2[1].tolist() == [20, 21, -1, -1]
    assert float(w2[1].sum()) == pytest.approx(0.80, abs=1e-6)
    assert float(w2[1].sum()) < 1.0

    # Extreme max_defer_k=10 still protects at least 1 highest-weight expert per token
    ids_max, w_max = apply_cold_tail_deferral(topk_ids, topk_weights, cold_miss_mask, max_defer_k=10)
    assert ids_max[0].tolist() == [10, -1, -1, -1]
    assert ids_max[1].tolist() == [20, -1, -1, -1]
    assert float(w_max[1].sum()) == pytest.approx(0.55, abs=1e-6)


def test_doorbell_coordinator_and_cli_defer_cold_tail_flag() -> None:
    parser = build_parser()
    ns_default = parser.parse_args(["run", "qwen4-35b"])
    assert ns_default.defer_cold_tail == 0
    ns_opt = parser.parse_args(["run", "qwen4-35b", "--defer-cold-tail", "2"])
    assert ns_opt.defer_cold_tail == 2

    hw_desktop = HardwareProfile(
        backend="cuda",
        device_name="RTX 4090",
        vram_bytes=24 * 1024**3,
        host_ram_bytes=64 * 1024**3,
        nvme_read_gb_s=7.0,
        is_unified_memory=False,
        physical_cores=8,
        host_dram_gbps=64.0,
        pcie_h2d_gbps=24.0,
    )
    coord = DoorbellOffloadCoordinator(hw_desktop, num_threads=2, defer_cold_tail=1)
    assert coord.enabled is True
    assert coord.can_launch_h2d_dma() is True

    # Live probe populates physical_cores and host_dram_gbps without breaking 6-arg HardwareProfile
    hw_live = probe_hardware()
    assert hw_live.physical_cores >= 1
    assert hw_live.host_dram_gbps > 0.0


def test_doorbell_partition_and_tier_map_deferral_edge_cases() -> None:
    rng = np.random.default_rng(77)
    hw_desk = HardwareProfile(
        backend="cuda",
        device_name="RTX 3090",
        vram_bytes=24 * 1024**3,
        host_ram_bytes=64 * 1024**3,
        nvme_read_gb_s=5.5,
        is_unified_memory=False,
        physical_cores=8,
        host_dram_gbps=64.0,
        pcie_h2d_gbps=24.0,
    )
    coord = DoorbellOffloadCoordinator(hw_desk, num_threads=2, defer_cold_tail=1)
    # 3 unique cold experts -> cpu_experts = floor(3 * 48 / 72) = 2, gpu_experts = 1
    (ct, ce, cw), (gt, ge, gw) = coord.partition_cold_assignments(
        [0, 0, 1, 1],
        [5, 2, 5, 7],
        [0.3, 0.2, 0.4, 0.1],
    )
    assert len(set(ce)) == 2 and len(set(ge)) == 1
    assert len(ct) + len(gt) == 4
    assert len(cw) + len(gw) == 4

    hidden_dim, inter_dim = 128, 64
    packed = _make_packed_moe_batch(rng, num_experts=8, hidden_dim=hidden_dim, inter_dim=inter_dim, bits=3)
    x = (rng.standard_normal((2, hidden_dim)) * 0.3).astype(np.float32)
    ref_cpu = _reference_moe_forward(x, ct, ce, cw, packed["w13_ref"], packed["w2_ref"])
    got_cpu = coord.run_cpu_split(
        x,
        ct,
        ce,
        cw,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        num_experts=8,
        bits=3,
        w13_q=packed["w13_q"],
        w13_s=packed["w13_s"],
        w13_z=packed["w13_z"],
        w2_q=packed["w2_q"],
        w2_s=packed["w2_s"],
        w2_z=packed["w2_z"],
        w13_mid=packed["w13_mid"],
        w2_mid=packed["w2_mid"],
    )
    assert coord.can_launch_h2d_dma() is True
    np.testing.assert_allclose(got_cpu, ref_cpu, rtol=1e-3, atol=1e-3)

    # 1D deferral via tier_map (-1 indicates cold miss)
    tmap = np.array([0, -1, 1, -1], dtype=np.int32)
    ids_1d = np.array([0, 1, 2, 3], dtype=np.int32)
    w_1d = np.array([0.4, 0.1, 0.3, 0.2], dtype=np.float32)
    d_ids, d_w = coord.apply_tail_deferral(ids_1d, w_1d, tier_map=tmap)
    assert d_ids.tolist() == [0, -1, 2, 3]
    np.testing.assert_allclose(d_w, [0.4, 0.0, 0.3, 0.2], atol=1e-6)
    assert float(d_w.sum()) == pytest.approx(0.9, abs=1e-6)

