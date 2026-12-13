"""TDD tests for Milestone 3 Task 15: Folded Virtual Shared Expert & Single-Launch SMEM MonoMoE."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from zeromoe import py_dequant_cold_hi2_g64, py_dequant_int4_g64, py_merge_hi_lo_to_int4, py_pack_2plus2_g64
from zeromoe.blocks import MoERouter, SharedExpertFFN, TieredMoELayer
from zeromoe.checkpoints import ZMoeManifest, pack_matrix_int4_g64
from zeromoe.checkpoints.manifest import ExpertRecordLayout, pack_single_expert_record
from zeromoe.kernels import (
    HAS_TORCH,
    HAS_TRITON,
    Cuda2Plus2LayerBank,
    CudaTwoStreamMoERunner,
    cuda_triton_moe,
    reference_2plus2_moe_pytorch,
)
from zeromoe.runtime.expert_pool import TieredExpertPool

GAUSSIAN_LUT_NP = np.array([2.45, 5.85, 9.15, 12.55], dtype=np.float32)


def _pack_2p1p1_from_f32_np(
    w_f32: np.ndarray,
    *,
    outlier_cols: list[int] | None = None,
    max_outliers: int = 8,
) -> dict[str, np.ndarray]:
    """Pack a `[rows, in_dim]` matrix into `4b`, `Hi-2b`, `Mid-1b`, and optional `FP16` outlier columns."""
    rows, in_dim = w_f32.shape
    w_work = w_f32.astype(np.float32).copy()
    out_idx = np.full((max_outliers,), -1, dtype=np.int32)
    out_w = np.zeros((rows, max_outliers), dtype=np.float16)
    if outlier_cols:
        for k_i, col in enumerate(outlier_cols[:max_outliers]):
            out_idx[k_i] = int(col)
            out_w[:, k_i] = w_work[:, col].astype(np.float16)
            w_work[:, col] = 0.0

    hi_b, lo_b, s_b, z_b = py_pack_2plus2_g64(np.ascontiguousarray(w_work).tobytes(), rows, in_dim)
    q4_b = py_merge_hi_lo_to_int4(hi_b, lo_b)

    hi_u32 = np.frombuffer(hi_b, dtype=np.uint32).reshape(rows, in_dim // 16).copy()
    lo_u32 = np.frombuffer(lo_b, dtype=np.uint32).reshape(rows, in_dim // 16).copy()
    q4_u32 = np.frombuffer(q4_b, dtype=np.uint32).reshape(rows, in_dim // 8).copy()
    s_f16 = np.frombuffer(s_b, dtype=np.float16).reshape(rows, in_dim // 64).copy()
    z_f16 = np.frombuffer(z_b, dtype=np.float16).reshape(rows, in_dim // 64).copy()

    # Extract 1-bit `mid` plane (bit 1 of q4, i.e., bit 1 of 2-bit q_lo) packed 32 values/u32.
    shifts2 = np.arange(16, dtype=np.uint32) * 2
    q_lo_vals = (lo_u32[:, :, None] >> shifts2[None, None, :]) & 0x3  # [rows, in_dim//16, 16]
    q_mid_bits = ((q_lo_vals >> 1) & 0x1).reshape(rows, in_dim // 32, 32)
    shifts1 = np.arange(32, dtype=np.uint32)
    mid_u32 = np.bitwise_or.reduce(q_mid_bits << shifts1[None, None, :], axis=-1).astype(np.uint32)

    return {
        "q4": q4_u32,
        "hi": hi_u32,
        "mid": mid_u32,
        "s": s_f16,
        "z": z_f16,
        "out_idx": out_idx,
        "out_w": out_w,
    }


def _dequant_packed_np(
    packed: dict[str, np.ndarray],
    mode: str,
    rows: int,
    in_dim: int,
    *,
    has_outliers: bool = False,
) -> np.ndarray:
    """Exact NumPy FP32 dequantizer for `hot4`, `cold2_uniform`, `cold2_gaussian`, and `cold3_mid`."""
    s_f32 = packed["s"].astype(np.float32)[:, :, None]
    z_f32 = packed["z"].astype(np.float32)[:, :, None]
    if mode == "hot4":
        w = np.frombuffer(
            py_dequant_int4_g64(
                packed["q4"].tobytes(),
                packed["s"].tobytes(),
                packed["z"].tobytes(),
                rows,
                in_dim,
            ),
            dtype=np.float32,
        ).reshape(rows, in_dim).copy()
    elif mode == "cold2_uniform":
        w = np.frombuffer(
            py_dequant_cold_hi2_g64(
                packed["hi"].tobytes(),
                packed["s"].tobytes(),
                packed["z"].tobytes(),
                rows,
                in_dim,
            ),
            dtype=np.float32,
        ).reshape(rows, in_dim).copy()
    elif mode == "cold2_gaussian":
        shifts2 = np.arange(16, dtype=np.uint32) * 2
        q_hi = ((packed["hi"][:, :, None] >> shifts2[None, None, :]) & 0x3).reshape(rows, in_dim // 64, 64)
        c_val = GAUSSIAN_LUT_NP[q_hi]
        w = (z_f32 + s_f32 * c_val).reshape(rows, in_dim).copy()
    elif mode == "cold3_mid":
        shifts2 = np.arange(16, dtype=np.uint32) * 2
        shifts1 = np.arange(32, dtype=np.uint32)
        q_hi = ((packed["hi"][:, :, None] >> shifts2[None, None, :]) & 0x3).reshape(rows, in_dim // 64, 64)
        q_mid = ((packed["mid"][:, :, None] >> shifts1[None, None, :]) & 0x1).reshape(rows, in_dim // 64, 64)
        code = 2.0 * (2 * q_hi + q_mid).astype(np.float32) + 0.5
        w = (z_f32 + s_f32 * code).reshape(rows, in_dim).copy()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if has_outliers:
        for ko, col in enumerate(packed["out_idx"].tolist()):
            if col >= 0:
                w[:, col] += packed["out_w"][:, ko].astype(np.float32)
    return w


def _numpy_2p1p1_moe_ref(
    x_np: np.ndarray,
    ids_np: np.ndarray,
    scores_np: np.ndarray,
    deq_w13: list[np.ndarray],
    deq_w2: list[np.ndarray],
    inter_dim: int,
) -> np.ndarray:
    m_tok, k_dim = x_np.shape
    out = np.zeros((m_tok, k_dim), dtype=np.float32)
    for m in range(m_tok):
        xm = x_np[m].astype(np.float32)
        for s in range(ids_np.shape[1]):
            eid = int(ids_np[m, s])
            sc = float(scores_np[m, s])
            if eid < 0 or eid >= len(deq_w13) or sc == 0.0:
                continue
            gu = deq_w13[eid] @ xm
            gate, up = gu[:inter_dim], gu[inter_dim:]
            act = (gate / (1.0 + np.exp(-gate))) * up
            out[m] += (deq_w2[eid] @ act) * sc
    return out


def _make_synthetic_pool(
    tmp_path,
    *,
    num_experts: int = 8,
    hidden_dim: int = 128,
    inter_dim: int = 128,
    top_k: int = 2,
    hot_slots: int = 4,
    warm_slots: int = 4,
    seed: int = 15,
) -> TieredExpertPool:
    rng = np.random.default_rng(seed)
    layout = ExpertRecordLayout.from_dims(hidden_dim, inter_dim)
    hi_buf = bytearray()
    lo_buf = bytearray()
    for _ in range(num_experts):
        w13 = (rng.standard_normal((2 * inter_dim, hidden_dim)) * 0.05).astype(np.float32)
        w2 = (rng.standard_normal((hidden_dim, inter_dim)) * 0.05).astype(np.float32)
        rec_hi, rec_lo = pack_single_expert_record(w13, w2, layout)
        hi_buf.extend(rec_hi)
        lo_buf.extend(rec_lo)

    slab_dir = tmp_path / "slab_t15"
    slab_dir.mkdir(parents=True, exist_ok=True)
    (slab_dir / "experts_hi.bin").write_bytes(bytes(hi_buf))
    (slab_dir / "experts_lo.bin").write_bytes(bytes(lo_buf))
    manifest = ZMoeManifest(
        format_version="1.0",
        model_id="synthetic-t15",
        model_type="qwen3_moe",
        num_layers=1,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        moe_inter_dim=inter_dim,
        group_size=64,
        layout={
            "hidden_dim": layout.hidden_dim,
            "inter_dim": layout.inter_dim,
            "w13_hi_bytes": layout.w13_hi_bytes,
            "w13_scale_bytes": layout.w13_scale_bytes,
            "w13_zero_bytes": layout.w13_zero_bytes,
            "w2_hi_bytes": layout.w2_hi_bytes,
            "w2_scale_bytes": layout.w2_scale_bytes,
            "w2_zero_bytes": layout.w2_zero_bytes,
            "hi_record_bytes": layout.hi_record_bytes,
            "hi_stride_bytes": layout.hi_stride_bytes,
            "w13_lo_bytes": layout.w13_lo_bytes,
            "w2_lo_bytes": layout.w2_lo_bytes,
            "lo_record_bytes": layout.lo_record_bytes,
            "lo_stride_bytes": layout.lo_stride_bytes,
            "hot_4bit_expert_bytes": layout.hot_4bit_expert_bytes,
        },
        skipped_multimodal_tensors=0,
        classified_tensor_count=0,
    )
    manifest.save(slab_dir)
    return TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=hot_slots,
        warm_slots_per_layer=warm_slots,
        policy="turbo",
        nocache_ssd=True,
    )


def _build_cuda_2p1p1_bank(
    *,
    num_e: int,
    k_dim: int,
    inter_dim: int,
    is_hot_mask: np.ndarray,
    cold_mode: str,
    with_outliers: bool,
    dev: Any,
    seed: int = 2027,
):
    import torch

    rng = np.random.default_rng(seed)
    max_out = 4 if with_outliers else 0
    hot_p13, hot_p2 = [], []
    cold_p13, cold_p2 = [], []
    deq_w13, deq_w2 = [], []
    tmap = []
    h_idx, c_idx = 0, 0

    for e in range(num_e):
        w13 = (rng.standard_normal((2 * inter_dim, k_dim)) * 0.04).astype(np.float32)
        w2 = (rng.standard_normal((k_dim, inter_dim)) * 0.04).astype(np.float32)
        cols13 = [3, 47] if with_outliers else None
        cols2 = [5, min(inter_dim - 1, 71)] if with_outliers else None
        if with_outliers:
            for c in cols13 or ():
                w13[:, c] *= 10.0
            for c in cols2 or ():
                w2[:, c] *= 10.0

        p13 = _pack_2p1p1_from_f32_np(w13, outlier_cols=cols13, max_outliers=max(1, max_out))
        p2 = _pack_2p1p1_from_f32_np(w2, outlier_cols=cols2, max_outliers=max(1, max_out))

        if is_hot_mask[e]:
            tmap.append(h_idx)
            h_idx += 1
            hot_p13.append(p13)
            hot_p2.append(p2)
            deq_w13.append(_dequant_packed_np(p13, "hot4", 2 * inter_dim, k_dim, has_outliers=with_outliers))
            deq_w2.append(_dequant_packed_np(p2, "hot4", k_dim, inter_dim, has_outliers=with_outliers))
        else:
            tmap.append(-(c_idx + 2))
            c_idx += 1
            cold_p13.append(p13)
            cold_p2.append(p2)
            deq_w13.append(_dequant_packed_np(p13, cold_mode, 2 * inter_dim, k_dim, has_outliers=with_outliers))
            deq_w2.append(_dequant_packed_np(p2, cold_mode, k_dim, inter_dim, has_outliers=with_outliers))

    def _stk(lst, key, empty_shape, dt):
        if not lst:
            return torch.zeros((1, *empty_shape), device=dev, dtype=dt)
        arr = np.stack([it[key] for it in lst], axis=0)
        if dt == torch.int32 and arr.dtype == np.uint32:
            arr = arr.view(np.int32)
        return torch.as_tensor(arr, device=dev, dtype=dt).contiguous()

    has_mid = cold_mode == "cold3_mid"
    use_gauss = cold_mode == "cold2_gaussian"

    bank = Cuda2Plus2LayerBank(
        tier_map=torch.tensor(tmap, device=dev, dtype=torch.int32),
        hot_w13=_stk(hot_p13, "q4", (2 * inter_dim, k_dim // 8), torch.int32),
        hot_s13=_stk(hot_p13, "s", (2 * inter_dim, k_dim // 64), torch.float16),
        hot_z13=_stk(hot_p13, "z", (2 * inter_dim, k_dim // 64), torch.float16),
        hot_w2=_stk(hot_p2, "q4", (k_dim, inter_dim // 8), torch.int32),
        hot_s2=_stk(hot_p2, "s", (k_dim, inter_dim // 64), torch.float16),
        hot_z2=_stk(hot_p2, "z", (k_dim, inter_dim // 64), torch.float16),
        cold_w13=_stk(cold_p13, "hi", (2 * inter_dim, k_dim // 16), torch.int32),
        cold_s13=_stk(cold_p13, "s", (2 * inter_dim, k_dim // 64), torch.float16),
        cold_z13=_stk(cold_p13, "z", (2 * inter_dim, k_dim // 64), torch.float16),
        cold_w2=_stk(cold_p2, "hi", (k_dim, inter_dim // 16), torch.int32),
        cold_s2=_stk(cold_p2, "s", (k_dim, inter_dim // 64), torch.float16),
        cold_z2=_stk(cold_p2, "z", (k_dim, inter_dim // 64), torch.float16),
        hidden_dim=k_dim,
        inter_dim=inter_dim,
        has_hot=bool(hot_p13),
        has_cold=bool(cold_p13),
        has_cold_mid=has_mid,
        cold_mid_w13=_stk(cold_p13, "mid", (2 * inter_dim, k_dim // 32), torch.int32) if has_mid else None,
        cold_mid_w2=_stk(cold_p2, "mid", (k_dim, inter_dim // 32), torch.int32) if has_mid else None,
        use_gaussian_lut=use_gauss,
        has_outliers=with_outliers,
        max_outliers=max_out,
        hot_w13_out_idx=_stk(hot_p13, "out_idx", (max(1, max_out),), torch.int32) if with_outliers else None,
        hot_w13_out_w=_stk(hot_p13, "out_w", (2 * inter_dim, max(1, max_out)), torch.float16)
        if with_outliers
        else None,
        hot_w2_out_idx=_stk(hot_p2, "out_idx", (max(1, max_out),), torch.int32) if with_outliers else None,
        hot_w2_out_w=_stk(hot_p2, "out_w", (k_dim, max(1, max_out)), torch.float16) if with_outliers else None,
        cold_w13_out_idx=_stk(cold_p13, "out_idx", (max(1, max_out),), torch.int32) if with_outliers else None,
        cold_w13_out_w=_stk(cold_p13, "out_w", (2 * inter_dim, max(1, max_out)), torch.float16)
        if with_outliers
        else None,
        cold_w2_out_idx=_stk(cold_p2, "out_idx", (max(1, max_out),), torch.int32) if with_outliers else None,
        cold_w2_out_w=_stk(cold_p2, "out_w", (k_dim, max(1, max_out)), torch.float16) if with_outliers else None,
    )
    return bank, deq_w13, deq_w2


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
@pytest.mark.parametrize("gated", [True, False])
def test_folded_shared_expert_gated_and_ungated_equivalence(tmp_path, gated: bool) -> None:
    import torch

    rng = np.random.default_rng(101 + int(gated))
    num_e, k_dim, inter_dim, top_k = 8, 128, 128, 2
    pool = _make_synthetic_pool(
        tmp_path, num_experts=num_e, hidden_dim=k_dim, inter_dim=inter_dim, top_k=top_k, hot_slots=4, warm_slots=4
    )
    router_w = (rng.standard_normal((num_e, k_dim)) * 0.2).astype(np.float32)
    sh_w13_f32 = (rng.standard_normal((2 * inter_dim, k_dim)) * 0.05).astype(np.float32)
    sh_w2_f32 = (rng.standard_normal((k_dim, inter_dim)) * 0.05).astype(np.float32)
    sh_w13_q4 = pack_matrix_int4_g64(sh_w13_f32)
    sh_w2_q4 = pack_matrix_int4_g64(sh_w2_f32)
    gate_w = (rng.standard_normal((1, k_dim)) * 0.25).astype(np.float32) if gated else None

    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev in devs:
        router_ref = MoERouter(router_w, top_k=top_k, backend="torch", device=dev)
        router_fold = MoERouter(router_w, top_k=top_k, backend="torch", device=dev)
        sh_ref = SharedExpertFFN(sh_w13_q4, sh_w2_q4, gate_w=gate_w, backend="torch", device=dev)
        sh_fold = SharedExpertFFN(sh_w13_q4, sh_w2_q4, gate_w=gate_w, backend="torch", device=dev)

        layer_fold = TieredMoELayer(
            layer_idx=0, router=router_fold, pool=pool, shared_expert=sh_fold, backend="torch", device=dev
        )
        assert layer_fold.has_folded_shared is True
        assert layer_fold.folded_shared_expert_id == num_e
        assert layer_fold.cuda_bank is not None
        assert layer_fold.cuda_bank.tier_map.shape == (num_e + 1,)
        assert int(layer_fold.cuda_bank.tier_map[num_e].item()) == layer_fold.folded_shared_hot_slot
        assert layer_fold.folded_shared_hot_slot >= 0

        # Unfolded reference: same pool, no shared_expert inside TieredMoELayer + separate sh_ref(x)
        layer_routed = TieredMoELayer(
            layer_idx=0, router=router_ref, pool=pool, shared_expert=None, backend="torch", device=dev
        )
        assert layer_routed.has_folded_shared is False

        dt = torch.float16
        for m_tok in (1, 4, 8):
            x_np = (rng.standard_normal((m_tok, k_dim)) * 0.4).astype(np.float16)
            x_t = torch.as_tensor(x_np, device=dev, dtype=dt)
            ref_out = layer_routed.forward(x_t) + sh_ref(x_t)
            fold_out = layer_fold.forward(x_t)
            max_err = float((fold_out.float() - ref_out.float()).abs().max().item())
            assert max_err < 1e-3, f"Folded shared mismatch dev={dev} gated={gated} M={m_tok}: {max_err}"

            # forward_slots appends slot=top_k and returns (slot_out, None, None)
            slot_out, sh_ret, sh_gate_ret = layer_fold.forward_slots(x_t, return_gate_logit=True)
            assert slot_out.shape == (m_tok * (top_k + 1), k_dim)
            assert sh_ret is None and sh_gate_ret is None
            slot_sum = slot_out.view(m_tok, top_k + 1, k_dim).sum(dim=1).to(dt)
            slot_err = float((slot_sum.float() - ref_out.float()).abs().max().item())
            assert slot_err < 1e-3, f"Folded forward_slots mismatch dev={dev} M={m_tok}: {slot_err}"

        # Re-syncing bank must preserve virtual shared expert slot in tier_map
        layer_fold.sync_resident_device_bank()
        assert layer_fold.cuda_bank.tier_map.shape == (num_e + 1,)
        assert int(layer_fold.cuda_bank.tier_map[num_e].item()) == layer_fold.folded_shared_hot_slot


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_folded_shared_expert_clean_fallback_on_mismatch_or_unquantized(tmp_path) -> None:
    import torch

    rng = np.random.default_rng(202)
    num_e, k_dim, inter_dim, top_k = 8, 128, 128, 2
    pool = _make_synthetic_pool(
        tmp_path, num_experts=num_e, hidden_dim=k_dim, inter_dim=inter_dim, top_k=top_k, hot_slots=4, warm_slots=4
    )
    router_w = (rng.standard_normal((num_e, k_dim)) * 0.2).astype(np.float32)

    # Case 1: shared_inter_dim != inter_dim (even with INT4 PrepackedInt4Weight)
    sh_small_w13 = pack_matrix_int4_g64((rng.standard_normal((2 * 64, k_dim)) * 0.05).astype(np.float32))
    sh_small_w2 = pack_matrix_int4_g64((rng.standard_normal((k_dim, 64)) * 0.05).astype(np.float32))
    # Case 2: unquantized FP16 numpy weights (matching inter_dim)
    sh_fp16_w13 = (rng.standard_normal((2 * inter_dim, k_dim)) * 0.05).astype(np.float16)
    sh_fp16_w2 = (rng.standard_normal((k_dim, inter_dim)) * 0.05).astype(np.float16)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for label, w13_arg, w2_arg in (
        ("dim_mismatch", sh_small_w13, sh_small_w2),
        ("unquantized", sh_fp16_w13, sh_fp16_w2),
    ):
        router = MoERouter(router_w, top_k=top_k, backend="torch", device=dev)
        sh = SharedExpertFFN(w13_arg, w2_arg, backend="torch", device=dev)
        if label == "unquantized" and dev == "cuda":
            sh.w13_lin.is_quant = False
            sh.w2_lin.is_quant = False
        layer = TieredMoELayer(layer_idx=0, router=router, pool=pool, shared_expert=sh, backend="torch", device=dev)
        assert layer.has_folded_shared is False, f"Expected fallback for {label}"
        assert layer.cuda_bank is not None and layer.cuda_bank.tier_map.shape == (num_e,)
        x = torch.randn((3, k_dim), device=dev, dtype=torch.float16)
        slot_out, sh_out = layer.forward_slots(x)
        assert slot_out.shape == (3 * top_k, k_dim)
        assert sh_out is not None
        out = layer.forward(x)
        ref = slot_out.view(3, top_k, k_dim).sum(dim=1).to(x.dtype) + sh_out
        assert float((out.float() - ref.float()).abs().max().item()) < 1e-3


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
@pytest.mark.parametrize("cold_mode", ["cold2_uniform", "cold2_gaussian", "cold3_mid"])
@pytest.mark.parametrize("with_outliers", [False, True])
def test_monomoe_2p1p1_reference_parity_all_modes(cold_mode: str, with_outliers: bool) -> None:
    import torch

    num_e, k_dim, inter_dim, top_k = 8, 256, 768, 4
    is_hot = np.array([True, False, True, False, False, True, False, False])
    bank, deq_w13, deq_w2 = _build_cuda_2p1p1_bank(
        num_e=num_e,
        k_dim=k_dim,
        inter_dim=inter_dim,
        is_hot_mask=is_hot,
        cold_mode=cold_mode,
        with_outliers=with_outliers,
        dev="cpu",
    )

    rng = np.random.default_rng(777)
    for m_tok in (1, 5, 16):
        x_np = (rng.standard_normal((m_tok, k_dim)) * 0.35).astype(np.float16).astype(np.float32)
        ids_np = rng.integers(0, num_e, size=(m_tok, top_k), dtype=np.int32)
        ids_np[0, -1] = -1
        sc_np = np.full((m_tok, top_k), 0.25, dtype=np.float32)
        sc_np[0, -1] = 0.0

        ref_np = _numpy_2p1p1_moe_ref(x_np, ids_np, sc_np, deq_w13, deq_w2, inter_dim)
        ref_pt = reference_2plus2_moe_pytorch(
            torch.as_tensor(x_np, dtype=torch.float16),
            torch.as_tensor(ids_np, dtype=torch.int32),
            torch.as_tensor(sc_np, dtype=torch.float16),
            bank,
        )
        err = float(np.max(np.abs(ref_pt.float().numpy() - ref_np)))
        assert err < 1e-3, f"CPU Torch vs NumPy ref parity failed ({cold_mode}, out={with_outliers}, M={m_tok}): {err}"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_monomoe_fused_smem_kernel_symbol_and_cuda_parity() -> None:
    import torch

    assert hasattr(cuda_triton_moe, "set_cuda_smem_monomoe_enabled")
    if HAS_TRITON:
        assert hasattr(cuda_triton_moe, "_monomoe_fused_smem_kernel")

    if not (torch.cuda.is_available() and HAS_TRITON):
        pytest.skip("CUDA + Triton required for GPU _monomoe_fused_smem_kernel parity execution")

    dev = torch.device("cuda")
    num_e, k_dim, inter_dim, top_k = 8, 256, 768, 4
    is_hot = np.array([True, False, True, False, False, True, False, False])
    rng = np.random.default_rng(909)

    for cold_mode in ("cold2_uniform", "cold2_gaussian", "cold3_mid"):
        for with_outliers in (False, True):
            bank, deq_w13, deq_w2 = _build_cuda_2p1p1_bank(
                num_e=num_e,
                k_dim=k_dim,
                inter_dim=inter_dim,
                is_hot_mask=is_hot,
                cold_mode=cold_mode,
                with_outliers=with_outliers,
                dev=dev,
            )
            runner = CudaTwoStreamMoERunner(device=dev)
            for m_tok in (1, 4, 16):
                x_np = (rng.standard_normal((m_tok, k_dim)) * 0.35).astype(np.float16).astype(np.float32)
                ids_np = rng.integers(0, num_e, size=(m_tok, top_k), dtype=np.int32)
                ids_np[0, -1] = -1
                if m_tok > 2:
                    ids_np[1, 0] = ids_np[0, 0]
                sc_np = np.full((m_tok, top_k), 0.25, dtype=np.float16).astype(np.float32)
                sc_np[0, -1] = 0.0

                ref_np = _numpy_2p1p1_moe_ref(x_np, ids_np, sc_np, deq_w13, deq_w2, inter_dim)
                x_t = torch.as_tensor(x_np, device=dev, dtype=torch.float16)
                ids_t = torch.as_tensor(ids_np, device=dev, dtype=torch.int32)
                sc_t = torch.as_tensor(sc_np, device=dev, dtype=torch.float16)

                y_smem = runner.forward(x_t, ids_t, sc_t, bank, deterministic=False, force_smem=True)
                assert runner.last_kernel_kind == "monomoe_smem"
                err = float(np.max(np.abs(y_smem.float().cpu().numpy() - ref_np)))
                assert err < 1e-3, f"SMEM MonoMoE CUDA err ({cold_mode}, out={with_outliers}, M={m_tok}): {err}"

                slots = runner.forward(x_t, ids_t, sc_t, bank, deterministic=False, force_smem=True, return_slots=True)
                assert runner.last_kernel_kind == "monomoe_smem"
                y_sum = slots.view(m_tok, top_k, k_dim).sum(dim=1)
                err_slots = float(np.max(np.abs(y_sum.float().cpu().numpy() - ref_np)))
                assert err_slots < 1e-3, f"SMEM MonoMoE slots err: {err_slots}"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_end_to_end_folded_shared_with_qwen4_inter_dim_768(tmp_path) -> None:
    import torch

    rng = np.random.default_rng(303)
    num_e, k_dim, inter_dim, top_k = 8, 256, 768, 4
    pool = _make_synthetic_pool(
        tmp_path, num_experts=num_e, hidden_dim=k_dim, inter_dim=inter_dim, top_k=top_k, hot_slots=4, warm_slots=4
    )
    router_w = (rng.standard_normal((num_e, k_dim)) * 0.15).astype(np.float32)
    sh_w13_q4 = pack_matrix_int4_g64((rng.standard_normal((2 * inter_dim, k_dim)) * 0.04).astype(np.float32))
    sh_w2_q4 = pack_matrix_int4_g64((rng.standard_normal((k_dim, inter_dim)) * 0.04).astype(np.float32))
    gate_w = (rng.standard_normal((1, k_dim)) * 0.2).astype(np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    layer_fold = TieredMoELayer(
        layer_idx=0,
        router=MoERouter(router_w, top_k=top_k, backend="torch", device=dev),
        pool=pool,
        shared_expert=SharedExpertFFN(sh_w13_q4, sh_w2_q4, gate_w=gate_w, backend="torch", device=dev),
        backend="torch",
        device=dev,
    )
    layer_routed = TieredMoELayer(
        layer_idx=0,
        router=MoERouter(router_w, top_k=top_k, backend="torch", device=dev),
        pool=pool,
        shared_expert=None,
        backend="torch",
        device=dev,
    )
    sh_ref = SharedExpertFFN(sh_w13_q4, sh_w2_q4, gate_w=gate_w, backend="torch", device=dev)

    assert layer_fold.has_folded_shared is True
    for m_tok in (1, 5, 12):
        x = torch.randn((m_tok, k_dim), device=dev, dtype=torch.float16) * 0.4
        ref = layer_routed.forward(x) + sh_ref(x)
        got = layer_fold.forward(x)
        err = float((got.float() - ref.float()).abs().max().item())
        assert err < 1e-3, f"End-to-end folded shared inter_dim=768 mismatch M={m_tok}: {err}"

    # precomputed_shared_out must not double-count folded shared expert
    pre_sh = sh_ref(x)
    got_pre = layer_fold.forward(x, precomputed_shared_out=pre_sh)
    assert float((got_pre.float() - ref.float()).abs().max().item()) < 1e-3
    slots_pre, sh_ret_pre = layer_fold.forward_slots(x, precomputed_shared_out=pre_sh)
    assert slots_pre.shape == (12 * top_k, k_dim)
    assert sh_ret_pre is pre_sh


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_folded_shared_expert_zero_hot_routed_slots_and_rebalance_preservation(tmp_path) -> None:
    import torch

    rng = np.random.default_rng(404)
    num_e, k_dim, inter_dim, top_k = 8, 128, 128, 2

    # 1. Zero hot routed experts (hot_slots=0, warm_slots=8): virtual shared expert becomes hot_slot=0!
    pool_cold = _make_synthetic_pool(
        tmp_path / "cold_only",
        num_experts=num_e,
        hidden_dim=k_dim,
        inter_dim=inter_dim,
        top_k=top_k,
        hot_slots=0,
        warm_slots=num_e,
    )
    router_w = (rng.standard_normal((num_e, k_dim)) * 0.2).astype(np.float32)
    sh_w13_q4 = pack_matrix_int4_g64((rng.standard_normal((2 * inter_dim, k_dim)) * 0.05).astype(np.float32))
    sh_w2_q4 = pack_matrix_int4_g64((rng.standard_normal((k_dim, inter_dim)) * 0.05).astype(np.float32))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    layer_cold = TieredMoELayer(
        layer_idx=0,
        router=MoERouter(router_w, top_k=top_k, backend="torch", device=dev),
        pool=pool_cold,
        shared_expert=SharedExpertFFN(sh_w13_q4, sh_w2_q4, gate_w=None, backend="torch", device=dev),
        backend="torch",
        device=dev,
    )
    layer_cold_routed = TieredMoELayer(
        layer_idx=0,
        router=MoERouter(router_w, top_k=top_k, backend="torch", device=dev),
        pool=pool_cold,
        shared_expert=None,
        backend="torch",
        device=dev,
    )
    sh_ref = SharedExpertFFN(sh_w13_q4, sh_w2_q4, gate_w=None, backend="torch", device=dev)

    assert layer_cold.has_folded_shared is True
    assert layer_cold.folded_shared_hot_slot == 0
    assert layer_cold.cuda_bank is not None and layer_cold.cuda_bank.has_hot is True
    assert int(layer_cold.cuda_bank.tier_map[num_e].item()) == 0
    x = torch.randn((4, k_dim), device=dev, dtype=torch.float16) * 0.4
    ref_cold = layer_cold_routed.forward(x) + sh_ref(x)
    got_cold = layer_cold.forward(x)
    assert float((got_cold.float() - ref_cold.float()).abs().max().item()) < 1e-3

    # 2. Hot/warm rebalance preserves tier_map[num_experts] == folded_shared_hot_slot
    pool_mix = _make_synthetic_pool(
        tmp_path / "mix_reb",
        num_experts=num_e,
        hidden_dim=k_dim,
        inter_dim=inter_dim,
        top_k=top_k,
        hot_slots=4,
        warm_slots=4,
    )
    layer_mix = TieredMoELayer(
        layer_idx=0,
        router=MoERouter(router_w, top_k=top_k, backend="torch", device=dev),
        pool=pool_mix,
        shared_expert=SharedExpertFFN(sh_w13_q4, sh_w2_q4, gate_w=None, backend="torch", device=dev),
        backend="torch",
        device=dev,
    )
    assert layer_mix.folded_shared_hot_slot == 4
    tmap = pool_mix.tier_map[0]
    warm_eids = [e for e in range(num_e) if tmap[e] <= -2]
    for _ in range(10):
        pool_mix.lfu.record_layer(0, warm_eids)
    deltas = pool_mix.rebalance_layer_hot_set_delta(0, hysteresis=1, max_swaps=2)
    assert deltas
    layer_mix.apply_hot_warm_swaps(deltas)
    assert layer_mix.cuda_bank is not None
    assert layer_mix.cuda_bank.tier_map.shape == (num_e + 1,)
    assert int(layer_mix.cuda_bank.tier_map[num_e].item()) == 4
    # Virtual shared expert weights remain intact and produce accurate output
    assert float((layer_mix.forward(x).float() - ref_cold.float()).abs().max().item()) < 0.25


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_cuda_smem_monomoe_toggle_and_deterministic_bypass() -> None:
    import torch

    prev = cuda_triton_moe._CUDA_USE_SMEM_MONOMOE
    try:
        cuda_triton_moe.set_cuda_smem_monomoe_enabled(False)
        assert cuda_triton_moe._CUDA_USE_SMEM_MONOMOE is False
        cuda_triton_moe.set_cuda_smem_monomoe_enabled(True)
        assert cuda_triton_moe._CUDA_USE_SMEM_MONOMOE is True

        if not (torch.cuda.is_available() and HAS_TRITON):
            return
        dev = torch.device("cuda")
        num_e, k_dim, inter_dim, top_k = 8, 256, 768, 4
        is_hot = np.array([True, False, True, False, False, True, False, False])
        bank, _, _ = _build_cuda_2p1p1_bank(
            num_e=num_e,
            k_dim=k_dim,
            inter_dim=inter_dim,
            is_hot_mask=is_hot,
            cold_mode="cold2_uniform",
            with_outliers=False,
            dev=dev,
        )
        runner = CudaTwoStreamMoERunner(device=dev)
        x = torch.randn((4, k_dim), device=dev, dtype=torch.float16) * 0.3
        ids = torch.randint(0, num_e, (4, top_k), device=dev, dtype=torch.int32)
        sc = torch.full((4, top_k), 0.25, device=dev, dtype=torch.float16)
        _ = runner.forward(x, ids, sc, bank, deterministic=True)
        assert runner.last_kernel_kind == "per_slot_gemv"
        _ = runner.forward(x, ids, sc, bank, deterministic=False)
        assert runner.last_kernel_kind == "monomoe_smem"
    finally:
        cuda_triton_moe.set_cuda_smem_monomoe_enabled(prev)

