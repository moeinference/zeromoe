"""CUDA Triton Zero-Permutation Bitmask-Coalesced `2+2` Bit-Plane MoE Kernels (`G=64`).

Unites all three CUDA breakthroughs into one zero-sync, `FULL CUDA Graph`-safe module:
1. 1-CTA Tier-Aware Bitmask Compaction (`_build_tier_bitmask_kernel` for `B_active * M <= 16`):
   builds separate compact unique-expert queues for `Hot 4-bit HBM` and `Cold 2-bit Pinned UVA / SSD`
   with 16-bit `tok_mask[u]` — `0` token permutation, `0` tile padding waste, `0` host syncs.
2. Stream 0 (`Hot 4-bit HBM`): FP16 Tensor-Core `[16, 64] x [64, BLOCK_N]` `tl.dot` reading each
   unique hot expert strictly ONCE from HBM.
3. Stream 1 (`Cold 2-bit Pinned UVA / SSD Stage`): 128-byte PCIe-TLP-coalesced (`GSTEP`) unique-expert
   reader reconstructing the unbiased `2+2` midpoint `(z + 1.5*s4) + (4*s4)*q_hi` in registers,
   overlapped concurrently with Stream 0 via `cudaEvent` fork/join inside `FULL CUDA Graph`!
4. Optional `deterministic=True` mode replacing `tl.atomic_add` with fixed-order slot reduction.
"""

from __future__ import annotations

from typing import Any

from zeromoe.kernels.cuda_dense_int4 import (
    select_hot_gstep as _select_hot_gstep,
)
from zeromoe.kernels.cuda_dense_int4 import (
    triton_int4_g64_matmul,
)
from zeromoe.kernels.cuda_gdn_scan import triton_gdn_recurrent_scan
from zeromoe.kernels.cuda_moe_bank import (
    ColdBankStager,
    Cuda2Plus2LayerBank,
    get_uva_tensor_view,
    reference_2plus2_moe_pytorch,
)
from zeromoe.kernels.cuda_moe_bank import (
    select_cold_gstep as _select_cold_gstep,
)

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

__all__ = [
    "HAS_TORCH",
    "HAS_TRITON",
    "ColdBankStager",
    "Cuda2Plus2LayerBank",
    "CudaTwoStreamMoERunner",
    "get_uva_tensor_view",
    "reference_2plus2_moe_pytorch",
    "triton_gdn_recurrent_scan",
    "triton_int4_g64_matmul",
]


if HAS_TRITON:

    @triton.jit
    def _build_tier_bitmask_kernel(
        expert_ids_ptr,
        scores_ptr,
        tier_map_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        num_slots,
        M_actual,
        num_e,
        u_max,
        top_k,
        SELECT_HOT: tl.constexpr,
        MAX_SLOTS: tl.constexpr,
    ) -> None:
        """1-CTA zero-sync bitmask compaction for either Hot (`tier >= 0`) or Cold (`tier <= -2`) experts."""
        offs_s = tl.arange(0, MAX_SLOTS)
        valid_s = offs_s < num_slots
        eids = tl.load(expert_ids_ptr + offs_s, mask=valid_s, other=-1).to(tl.int32)
        scs = tl.load(scores_ptr + offs_s, mask=valid_s, other=0.0).to(tl.float32)

        in_range = valid_s & (eids >= 0) & (eids < num_e) & (scs != 0.0)
        safe_eids = tl.where(in_range, eids, 0)
        t_code = tl.where(in_range, tl.load(tier_map_ptr + safe_eids), -1)

        if SELECT_HOT:
            active = in_range & (t_code >= 0)
            local_s = tl.where(active, t_code, -1)
        else:
            active = in_range & (t_code <= -2)
            local_s = tl.where(active, -(t_code + 2), -1)

        eids_clean = tl.where(active, eids, -1)
        has_earlier = tl.zeros((MAX_SLOTS,), dtype=tl.int32)
        for j in range(0, num_slots):
            ej = tl.load(expert_ids_ptr + j).to(tl.int32)
            sj = tl.load(scores_ptr + j).to(tl.float32)
            same_j = active & (sj != 0.0) & (ej == eids_clean) & (j < offs_s)
            has_earlier = has_earlier | tl.where(same_j, 1, 0)
        is_first = active & (has_earlier == 0)

        u_rank = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
        u_total = tl.sum(is_first.to(tl.int32), axis=0)
        write_u = is_first & (u_rank < u_max)
        safe_u_rank = tl.maximum(u_rank, 0)

        mask_acc = tl.zeros((MAX_SLOTS,), dtype=tl.int32)

        for m in range(0, M_actual):
            has_m = tl.zeros((MAX_SLOTS,), dtype=tl.int32)
            sc_m = tl.zeros((MAX_SLOTS,), dtype=tl.float32)
            raw_slot = tl.full((MAX_SLOTS,), MAX_SLOTS, dtype=tl.int32)
            base_j = m * top_k
            for k_i in range(0, top_k):
                j = base_j + k_i
                in_j = j < num_slots
                ej = tl.load(expert_ids_ptr + j, mask=in_j, other=-2).to(tl.int32)
                sj = tl.load(scores_ptr + j, mask=in_j, other=0.0).to(tl.float32)
                match_j = active & (sj != 0.0) & (ej == eids_clean)
                has_m = has_m | tl.where(match_j, 1, 0)
                sc_m = sc_m + tl.where(match_j, sj, 0.0)
                raw_slot = tl.minimum(raw_slot, tl.where(match_j, j, MAX_SLOTS))
            has_m_b = has_m != 0
            slot_m = tl.where(has_m_b, raw_slot, 0)
            mask_acc = mask_acc | tl.where(has_m_b, 1 << m, 0)
            tl.store(u_slots_ptr + safe_u_rank * 16 + m, slot_m, mask=write_u)
            tl.store(u_scores_ptr + safe_u_rank * 16 + m, sc_m, mask=write_u)

        tl.store(unique_slot_ptr + safe_u_rank, local_s, mask=write_u)
        tl.store(tok_mask_ptr + safe_u_rank, mask_acc, mask=write_u)

        tail_mask = (offs_s >= u_total) & (offs_s < u_max)
        tl.store(unique_slot_ptr + offs_s, -1, mask=tail_mask)
        tl.store(tok_mask_ptr + offs_s, 0, mask=tail_mask)

    @triton.jit
    def _build_mix_hbm_bitmask_kernel(
        expert_ids_ptr,
        scores_ptr,
        tier_map_ptr,
        unique_tcode_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        num_slots,
        M_actual,
        num_e,
        u_max,
        top_k,
        MAX_SLOTS: tl.constexpr,
        ALLOW_HOT: tl.constexpr = True,
        ALLOW_COLD: tl.constexpr = True,
    ) -> None:
        """1-CTA zero-sync MixMoE bitmask compaction for Hot-4b (`t_code >= 0`) and Cold (`t_code <= -2`)."""
        offs_s = tl.arange(0, MAX_SLOTS)
        valid_s = offs_s < num_slots
        eids = tl.load(expert_ids_ptr + offs_s, mask=valid_s, other=-1).to(tl.int32)
        scs = tl.load(scores_ptr + offs_s, mask=valid_s, other=0.0).to(tl.float32)

        in_range = valid_s & (eids >= 0) & (eids < num_e) & (scs != 0.0)
        safe_eids = tl.where(in_range, eids, 0)
        t_code = tl.where(in_range, tl.load(tier_map_ptr + safe_eids), -1)

        tier_ok = ((t_code >= 0) & ALLOW_HOT) | ((t_code <= -2) & ALLOW_COLD)
        active = in_range & tier_ok
        eids_clean = tl.where(active, eids, -1)
        has_earlier = tl.zeros((MAX_SLOTS,), dtype=tl.int32)
        for j in range(0, num_slots):
            ej = tl.load(expert_ids_ptr + j).to(tl.int32)
            sj = tl.load(scores_ptr + j).to(tl.float32)
            same_j = active & (sj != 0.0) & (ej == eids_clean) & (j < offs_s)
            has_earlier = has_earlier | tl.where(same_j, 1, 0)
        is_first = active & (has_earlier == 0)

        u_rank = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
        u_total = tl.sum(is_first.to(tl.int32), axis=0)
        write_u = is_first & (u_rank < u_max)
        safe_u_rank = tl.maximum(u_rank, 0)

        mask_acc = tl.zeros((MAX_SLOTS,), dtype=tl.int32)

        for m in range(0, M_actual):
            has_m = tl.zeros((MAX_SLOTS,), dtype=tl.int32)
            sc_m = tl.zeros((MAX_SLOTS,), dtype=tl.float32)
            raw_slot = tl.full((MAX_SLOTS,), MAX_SLOTS, dtype=tl.int32)
            base_j = m * top_k
            for k_i in range(0, top_k):
                j = base_j + k_i
                in_j = j < num_slots
                ej = tl.load(expert_ids_ptr + j, mask=in_j, other=-2).to(tl.int32)
                sj = tl.load(scores_ptr + j, mask=in_j, other=0.0).to(tl.float32)
                match_j = active & (sj != 0.0) & (ej == eids_clean)
                has_m = has_m | tl.where(match_j, 1, 0)
                sc_m = sc_m + tl.where(match_j, sj, 0.0)
                raw_slot = tl.minimum(raw_slot, tl.where(match_j, j, MAX_SLOTS))
            has_m_b = has_m != 0
            slot_m = tl.where(has_m_b, raw_slot, 0)
            mask_acc = mask_acc | tl.where(has_m_b, 1 << m, 0)
            tl.store(u_slots_ptr + safe_u_rank * 16 + m, slot_m, mask=write_u)
            tl.store(u_scores_ptr + safe_u_rank * 16 + m, sc_m, mask=write_u)

        tl.store(unique_tcode_ptr + safe_u_rank, t_code, mask=write_u)
        tl.store(tok_mask_ptr + safe_u_rank, mask_acc, mask=write_u)

        tail_mask = (offs_s >= u_total) & (offs_s < u_max)
        tl.store(unique_tcode_ptr + offs_s, -1, mask=tail_mask)
        tl.store(tok_mask_ptr + offs_s, 0, mask=tail_mask)

    @triton.jit
    def _monomoe_wm_w13_kernel(
        x_ptr,
        unique_tcode_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """MonoMoE (arXiv:2609.04244) Swap-AB Weight-Major Tensor-Core W13+SwiGLU (`weights [BN, 64] @ x_t [64, 16]`).

        Eliminates 2x `[BLOCK_N, 64]` weight transposes per group, reads each unique expert once across `M=1..16`,
        and achieves 0.0 ULP batch invariance between `M=1` and `M>1`.
        """
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        t_code = tl.load(unique_tcode_ptr + u_idx)
        if t_code == -1:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        offs_k = tl.arange(0, 64)
        offs_m = tl.arange(0, 16)
        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)

        acc_g = tl.zeros((BLOCK_N, 16), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N, 16), dtype=tl.float32)

        if t_code >= 0:
            local_slot = t_code.to(tl.int64)
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (n2 * k_words)
            s_base = local_slot * (n2 * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(0, n_groups):
                x_tile = tl.load(
                    x_ptr + offs_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=active_m[:, None],
                    other=0.0,
                ).to(COMPUTE_DT)
                x_sum = tl.sum(x_tile.to(tl.float32), axis=1)
                x_t = tl.trans(x_tile)

                col_w = (g * 8 + offs_w4)[None, :]
                pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)

                qg = tl.reshape(((pg[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
                qu = tl.reshape(((pu[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))

                dg = tl.dot(qg, x_t)
                du = tl.dot(qu, x_t)

                sg = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zg = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                su = tl.load(hot_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zu = tl.load(hot_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                acc_g += dg * sg[:, None] + zg[:, None] * x_sum[None, :]
                acc_u += du * su[:, None] + zu[:, None] * x_sum[None, :]
        else:
            local_slot = (-(t_code + 2)).to(tl.int64)
            k_words2: tl.constexpr = K // 16
            w_base = local_slot * (n2 * k_words2)
            s_base = local_slot * (n2 * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2

            for g in range(0, n_groups):
                x_tile = tl.load(
                    x_ptr + offs_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=active_m[:, None],
                    other=0.0,
                ).to(COMPUTE_DT)
                x_sum = tl.sum(x_tile.to(tl.float32), axis=1)
                x_t = tl.trans(x_tile)

                col_w = (g * 4 + offs_w2)[None, :]
                pg = tl.load(cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)

                qg = tl.reshape(((pg[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, 64))
                qu = tl.reshape(((pu[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, 64))

                dg = tl.dot(qg, x_t)
                du = tl.dot(qu, x_t)

                sg_r = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zg_r = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                su_r = tl.load(cold_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zu_r = tl.load(cold_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                acc_g += dg * (4.0 * sg_r)[:, None] + (zg_r + 1.5 * sg_r)[:, None] * x_sum[None, :]
                acc_u += du * (4.0 * su_r)[:, None] + (zu_r + 1.5 * su_r)[:, None] * x_sum[None, :]

        act_f32 = tl.trans((acc_g * tl.sigmoid(acc_g)) * acc_u)
        if USE_BF16:
            act_out = act_f32.to(tl.bfloat16)
        else:
            act_out = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        tl.store(
            inter_out_ptr + slots_m[:, None] * INTER + offs_n[None, :],
            act_out,
            mask=active_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _monomoe_wm_w2_slot_kernel(
        act_ptr,
        unique_tcode_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        slot_out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """MonoMoE (arXiv:2609.04244) Swap-AB Weight-Major W2 writing directly to `slot_out` (`0` `tl.atomic_add`)."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        t_code = tl.load(unique_tcode_ptr + u_idx)
        if t_code == -1:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        offs_k = tl.arange(0, 64)
        offs_m = tl.arange(0, 16)
        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        scores_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=active_m, other=0.0).to(tl.float32)

        acc = tl.zeros((BLOCK_N, 16), dtype=tl.float32)

        if t_code >= 0:
            local_slot = t_code.to(tl.int64)
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (N * k_words)
            s_base = local_slot * (N * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(0, n_groups):
                a_tile = tl.load(
                    act_ptr + slots_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=active_m[:, None],
                    other=0.0,
                ).to(COMPUTE_DT)
                a_sum = tl.sum(a_tile.to(tl.float32), axis=1)
                a_t = tl.trans(a_tile)

                col_w = (g * 8 + offs_w4)[None, :]
                packed = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                qw = tl.reshape(((packed[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
                dot_q = tl.dot(qw, a_t)

                sc = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * sc[:, None] + zp[:, None] * a_sum[None, :]
        else:
            local_slot = (-(t_code + 2)).to(tl.int64)
            k_words2: tl.constexpr = K // 16
            w_base = local_slot * (N * k_words2)
            s_base = local_slot * (N * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2

            for g in range(0, n_groups):
                a_tile = tl.load(
                    act_ptr + slots_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=active_m[:, None],
                    other=0.0,
                ).to(COMPUTE_DT)
                a_sum = tl.sum(a_tile.to(tl.float32), axis=1)
                a_t = tl.trans(a_tile)

                col_w = (g * 4 + offs_w2)[None, :]
                packed = tl.load(
                    cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                qw = tl.reshape(((packed[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, 64))
                dot_q = tl.dot(qw, a_t)

                sc_r = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp_r = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * (4.0 * sc_r)[:, None] + (zp_r + 1.5 * sc_r)[:, None] * a_sum[None, :]

        weighted = tl.trans(acc) * scores_m[:, None]
        tl.store(
            slot_out_ptr + slots_m[:, None] * N + offs_n[None, :],
            weighted,
            mask=active_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _monomoe_fused_smem_kernel(
        x_ptr,
        unique_tcode_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        hot_w13_ptr,
        hot_s13_ptr,
        hot_z13_ptr,
        hot_w2_ptr,
        hot_s2_ptr,
        hot_z2_ptr,
        cold_w13_ptr,
        cold_s13_ptr,
        cold_z13_ptr,
        cold_mid_w13_ptr,
        cold_w2_ptr,
        cold_s2_ptr,
        cold_z2_ptr,
        cold_mid_w2_ptr,
        hot_w13_out_idx_ptr,
        hot_w13_out_w_ptr,
        hot_w2_out_idx_ptr,
        hot_w2_out_w_ptr,
        cold_w13_out_idx_ptr,
        cold_w13_out_w_ptr,
        cold_w2_out_idx_ptr,
        cold_w2_out_w_ptr,
        out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        N_INTER_GROUPS: tl.constexpr,
        N_INTER_GROUPS_PAD: tl.constexpr,
        BLOCK_N2: tl.constexpr,
        K_OUT: tl.constexpr,
        K_OUT_PAD: tl.constexpr,
        HAS_COLD_MID: tl.constexpr,
        USE_GAUSSIAN_LUT: tl.constexpr,
        HAS_HOT_OUT_13: tl.constexpr,
        HAS_COLD_OUT_13: tl.constexpr,
        HAS_HOT_OUT_2: tl.constexpr,
        HAS_COLD_OUT_2: tl.constexpr,
        WRITE_SLOTS: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Single-launch persistent SMEM MonoMoE (`W13 + SwiGLU + W2`) for `M=1..16`, `INTER <= 1024`.

        Keeps intermediate `[INTER, 16]` SwiGLU activations in registers/SMEM (`0` intermediate HBM I/O)
        and supports `Hot-4b`, `Cold-2b` (`+1.5*s` or Gaussian LUT `{2.45, 5.85, 9.15, 12.55}`),
        `Cold-3b` (`Hi+Mid` `2*(2*hi+mid)+0.5`), and optional `FP16` outlier column gather-add.
        """
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)

        t_code = tl.load(unique_tcode_ptr + u_idx)
        if t_code == -1:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_m = tl.arange(0, 16)
        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        scores_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=active_m, other=0.0).to(tl.float32)

        hot_slot = tl.where(t_code >= 0, t_code, 0).to(tl.int64)
        cold_slot = tl.where(t_code < 0, -(t_code + 2), 0).to(tl.int64)

        x_out_buf = tl.zeros((K_OUT_PAD, 16), dtype=tl.float32)
        if (HAS_HOT_OUT_13 and (t_code >= 0)) or (HAS_COLD_OUT_13 and (t_code < 0)):
            offs_ko = tl.arange(0, K_OUT_PAD)
            for ko in range(0, K_OUT):
                if HAS_HOT_OUT_13 and (t_code >= 0):
                    col_j = tl.load(hot_w13_out_idx_ptr + hot_slot * K_OUT + ko)
                else:
                    col_j = tl.load(cold_w13_out_idx_ptr + cold_slot * K_OUT + ko)
                if col_j >= 0 and col_j < K:
                    xv = tl.load(x_ptr + offs_m * K + col_j, mask=active_m, other=0.0).to(tl.float32)
                    x_out_buf = tl.where((offs_ko == ko)[:, None], xv[None, :], x_out_buf)

        n2: tl.constexpr = INTER * 2
        n_groups_k: tl.constexpr = K // 64
        offs_k = tl.arange(0, 64)
        offs_64 = tl.arange(0, 64)
        offs_ig = tl.arange(0, N_INTER_GROUPS_PAD)
        act_all = tl.zeros((N_INTER_GROUPS_PAD, 64, 16), dtype=COMPUTE_DT)

        # Phase 1: W13 + SwiGLU -> keep [N_INTER_GROUPS_PAD, 64, 16] in registers/SMEM
        for g_i in range(0, N_INTER_GROUPS):
            offs_n = g_i * 64 + offs_64
            mask_n = offs_n < INTER
            offs_u = offs_n + INTER

            acc_g = tl.zeros((64, 16), dtype=tl.float32)
            acc_u = tl.zeros((64, 16), dtype=tl.float32)

            if t_code >= 0:
                k_words: tl.constexpr = K // 8
                w_base = hot_slot * (n2 * k_words)
                s_base = hot_slot * (n2 * n_groups_k)
                offs_w4 = tl.arange(0, 8)
                shifts4 = tl.arange(0, 8) * 4

                for g in range(0, n_groups_k):
                    x_tile = tl.load(
                        x_ptr + offs_m[:, None] * K + (g * 64 + offs_k)[None, :],
                        mask=active_m[:, None],
                        other=0.0,
                    ).to(COMPUTE_DT)
                    x_sum = tl.sum(x_tile.to(tl.float32), axis=1)
                    x_t = tl.trans(x_tile)

                    col_w = (g * 8 + offs_w4)[None, :]
                    pg = tl.load(
                        hot_w13_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        hot_w13_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0
                    )

                    qg = tl.reshape(((pg[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (64, 64))
                    qu = tl.reshape(((pu[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (64, 64))

                    dg = tl.dot(qg, x_t)
                    du = tl.dot(qu, x_t)

                    sg = tl.load(hot_s13_ptr + s_base + offs_n * n_groups_k + g, mask=mask_n, other=0.0).to(tl.float32)
                    zg = tl.load(hot_z13_ptr + s_base + offs_n * n_groups_k + g, mask=mask_n, other=0.0).to(tl.float32)
                    su = tl.load(hot_s13_ptr + s_base + offs_u * n_groups_k + g, mask=mask_n, other=0.0).to(tl.float32)
                    zu = tl.load(hot_z13_ptr + s_base + offs_u * n_groups_k + g, mask=mask_n, other=0.0).to(tl.float32)

                    acc_g += dg * sg[:, None] + zg[:, None] * x_sum[None, :]
                    acc_u += du * su[:, None] + zu[:, None] * x_sum[None, :]
            else:
                k_words2: tl.constexpr = K // 16
                w_base = cold_slot * (n2 * k_words2)
                s_base = cold_slot * (n2 * n_groups_k)
                offs_w2 = tl.arange(0, 4)
                shifts2 = tl.arange(0, 16) * 2
                k_words1: tl.constexpr = K // 32
                w1_base = cold_slot * (n2 * k_words1)
                offs_w1 = tl.arange(0, 2)
                shifts1 = tl.arange(0, 32)

                for g in range(0, n_groups_k):
                    x_tile = tl.load(
                        x_ptr + offs_m[:, None] * K + (g * 64 + offs_k)[None, :],
                        mask=active_m[:, None],
                        other=0.0,
                    ).to(COMPUTE_DT)
                    x_sum = tl.sum(x_tile.to(tl.float32), axis=1)
                    x_t = tl.trans(x_tile)

                    col_w = (g * 4 + offs_w2)[None, :]
                    pg = tl.load(
                        cold_w13_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        cold_w13_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    q_hi_g = tl.reshape((pg[:, :, None] >> shifts2[None, None, :]) & 0x3, (64, 64))
                    q_hi_u = tl.reshape((pu[:, :, None] >> shifts2[None, None, :]) & 0x3, (64, 64))

                    sg_r = tl.load(cold_s13_ptr + s_base + offs_n * n_groups_k + g, mask=mask_n, other=0.0).to(
                        tl.float32
                    )
                    zg_r = tl.load(cold_z13_ptr + s_base + offs_n * n_groups_k + g, mask=mask_n, other=0.0).to(
                        tl.float32
                    )
                    su_r = tl.load(cold_s13_ptr + s_base + offs_u * n_groups_k + g, mask=mask_n, other=0.0).to(
                        tl.float32
                    )
                    zu_r = tl.load(cold_z13_ptr + s_base + offs_u * n_groups_k + g, mask=mask_n, other=0.0).to(
                        tl.float32
                    )

                    if HAS_COLD_MID:
                        col_w1 = (g * 2 + offs_w1)[None, :]
                        mg = tl.load(
                            cold_mid_w13_ptr + w1_base + offs_n[:, None] * k_words1 + col_w1,
                            mask=mask_n[:, None],
                            other=0,
                        )
                        mu = tl.load(
                            cold_mid_w13_ptr + w1_base + offs_u[:, None] * k_words1 + col_w1,
                            mask=mask_n[:, None],
                            other=0,
                        )
                        q_mid_g = tl.reshape((mg[:, :, None] >> shifts1[None, None, :]) & 0x1, (64, 64))
                        q_mid_u = tl.reshape((mu[:, :, None] >> shifts1[None, None, :]) & 0x1, (64, 64))
                        qg = ((q_hi_g << 1) | q_mid_g).to(COMPUTE_DT)
                        qu = ((q_hi_u << 1) | q_mid_u).to(COMPUTE_DT)
                        dg = tl.dot(qg, x_t)
                        du = tl.dot(qu, x_t)
                        acc_g += dg * (2.0 * sg_r)[:, None] + (zg_r + 0.5 * sg_r)[:, None] * x_sum[None, :]
                        acc_u += du * (2.0 * su_r)[:, None] + (zu_r + 0.5 * su_r)[:, None] * x_sum[None, :]
                    elif USE_GAUSSIAN_LUT:
                        qg = tl.where(
                            q_hi_g == 0,
                            2.45,
                            tl.where(q_hi_g == 1, 5.85, tl.where(q_hi_g == 2, 9.15, 12.55)),
                        ).to(COMPUTE_DT)
                        qu = tl.where(
                            q_hi_u == 0,
                            2.45,
                            tl.where(q_hi_u == 1, 5.85, tl.where(q_hi_u == 2, 9.15, 12.55)),
                        ).to(COMPUTE_DT)
                        dg = tl.dot(qg, x_t)
                        du = tl.dot(qu, x_t)
                        acc_g += dg * sg_r[:, None] + zg_r[:, None] * x_sum[None, :]
                        acc_u += du * su_r[:, None] + zu_r[:, None] * x_sum[None, :]
                    else:
                        dg = tl.dot(q_hi_g.to(COMPUTE_DT), x_t)
                        du = tl.dot(q_hi_u.to(COMPUTE_DT), x_t)
                        acc_g += dg * (4.0 * sg_r)[:, None] + (zg_r + 1.5 * sg_r)[:, None] * x_sum[None, :]
                        acc_u += du * (4.0 * su_r)[:, None] + (zu_r + 1.5 * su_r)[:, None] * x_sum[None, :]

            if (HAS_HOT_OUT_13 and (t_code >= 0)) or (HAS_COLD_OUT_13 and (t_code < 0)):
                offs_ko = tl.arange(0, K_OUT_PAD)
                for ko in range(0, K_OUT):
                    if HAS_HOT_OUT_13 and (t_code >= 0):
                        col_j = tl.load(hot_w13_out_idx_ptr + hot_slot * K_OUT + ko)
                    else:
                        col_j = tl.load(cold_w13_out_idx_ptr + cold_slot * K_OUT + ko)
                    if col_j >= 0 and col_j < K:
                        xk = tl.sum(tl.where((offs_ko == ko)[:, None], x_out_buf, 0.0), axis=0)
                        if HAS_HOT_OUT_13 and (t_code >= 0):
                            wg_k = tl.load(
                                hot_w13_out_w_ptr + hot_slot * (n2 * K_OUT) + offs_n * K_OUT + ko,
                                mask=mask_n,
                                other=0.0,
                            ).to(tl.float32)
                            wu_k = tl.load(
                                hot_w13_out_w_ptr + hot_slot * (n2 * K_OUT) + offs_u * K_OUT + ko,
                                mask=mask_n,
                                other=0.0,
                            ).to(tl.float32)
                        else:
                            wg_k = tl.load(
                                cold_w13_out_w_ptr + cold_slot * (n2 * K_OUT) + offs_n * K_OUT + ko,
                                mask=mask_n,
                                other=0.0,
                            ).to(tl.float32)
                            wu_k = tl.load(
                                cold_w13_out_w_ptr + cold_slot * (n2 * K_OUT) + offs_u * K_OUT + ko,
                                mask=mask_n,
                                other=0.0,
                            ).to(tl.float32)
                        acc_g += wg_k[:, None] * xk[None, :]
                        acc_u += wu_k[:, None] * xk[None, :]

            act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
            if USE_BF16:
                act_tile = act_f32.to(tl.bfloat16)
            else:
                act_tile = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
            if N_INTER_GROUPS_PAD == 1:
                act_all = tl.reshape(act_tile, (1, 64, 16))
            else:
                act_all = tl.where((offs_ig == g_i)[:, None, None], act_tile[None, :, :], act_all)

        # Gather W2 outlier intermediate activations once before streaming W2 output tiles
        a_out_buf = tl.zeros((K_OUT_PAD, 16), dtype=tl.float32)
        if (HAS_HOT_OUT_2 and (t_code >= 0)) or (HAS_COLD_OUT_2 and (t_code < 0)):
            offs_ko = tl.arange(0, K_OUT_PAD)
            for ko in range(0, K_OUT):
                if HAS_HOT_OUT_2 and (t_code >= 0):
                    col_j = tl.load(hot_w2_out_idx_ptr + hot_slot * K_OUT + ko)
                else:
                    col_j = tl.load(cold_w2_out_idx_ptr + cold_slot * K_OUT + ko)
                if col_j >= 0 and col_j < INTER:
                    grp_j = col_j // 64
                    off_j = col_j % 64
                    sel = (offs_ig == grp_j)[:, None, None] & (offs_64 == off_j)[None, :, None]
                    a_k = tl.sum(tl.sum(tl.where(sel, act_all.to(tl.float32), 0.0), axis=0), axis=0)
                    a_out_buf = tl.where((offs_ko == ko)[:, None], a_k[None, :], a_out_buf)

        # Phase 2: Stream W2 tiles in the same CTA and reduce/store to out_ptr
        n_tiles2 = tl.cdiv(K, BLOCK_N2)
        offs_w4_2 = tl.arange(0, 8)
        shifts4_2 = tl.arange(0, 8) * 4
        offs_w2_2 = tl.arange(0, 4)
        shifts2_2 = tl.arange(0, 16) * 2
        offs_w1_2 = tl.arange(0, 2)
        shifts1_2 = tl.arange(0, 32)
        k2_words4: tl.constexpr = INTER // 8
        k2_words2: tl.constexpr = INTER // 16
        k2_words1: tl.constexpr = INTER // 32

        for pid_n in range(0, n_tiles2):
            offs_n2 = pid_n * BLOCK_N2 + tl.arange(0, BLOCK_N2)
            mask_n2 = offs_n2 < K
            acc2 = tl.zeros((BLOCK_N2, 16), dtype=tl.float32)

            for g2 in range(0, N_INTER_GROUPS):
                if N_INTER_GROUPS_PAD == 1:
                    a_t = tl.reshape(act_all, (64, 16))
                else:
                    a_t = tl.sum(
                        tl.where((offs_ig == g2)[:, None, None], act_all.to(tl.float32), 0.0),
                        axis=0,
                    ).to(COMPUTE_DT)
                a_sum = tl.sum(a_t.to(tl.float32), axis=0)

                if t_code >= 0:
                    w2_base_h = hot_slot * (K * k2_words4)
                    s2_base_h = hot_slot * (K * N_INTER_GROUPS)
                    col_wh = (g2 * 8 + offs_w4_2)[None, :]
                    packed_h = tl.load(
                        hot_w2_ptr + w2_base_h + offs_n2[:, None] * k2_words4 + col_wh, mask=mask_n2[:, None], other=0
                    )
                    qw_h = tl.reshape(
                        ((packed_h[:, :, None] >> shifts4_2[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N2, 64)
                    )
                    dot_qh = tl.dot(qw_h, a_t)
                    sc = tl.load(hot_s2_ptr + s2_base_h + offs_n2 * N_INTER_GROUPS + g2, mask=mask_n2, other=0.0).to(
                        tl.float32
                    )
                    zp = tl.load(hot_z2_ptr + s2_base_h + offs_n2 * N_INTER_GROUPS + g2, mask=mask_n2, other=0.0).to(
                        tl.float32
                    )
                    acc2 += dot_qh * sc[:, None] + zp[:, None] * a_sum[None, :]
                else:
                    w2_base_c = cold_slot * (K * k2_words2)
                    s2_base_c = cold_slot * (K * N_INTER_GROUPS)
                    col_wc = (g2 * 4 + offs_w2_2)[None, :]
                    packed_c = tl.load(
                        cold_w2_ptr + w2_base_c + offs_n2[:, None] * k2_words2 + col_wc, mask=mask_n2[:, None], other=0
                    )
                    q_hi = tl.reshape((packed_c[:, :, None] >> shifts2_2[None, None, :]) & 0x3, (BLOCK_N2, 64))
                    sc_r = tl.load(
                        cold_s2_ptr + s2_base_c + offs_n2 * N_INTER_GROUPS + g2, mask=mask_n2, other=0.0
                    ).to(tl.float32)
                    zp_r = tl.load(
                        cold_z2_ptr + s2_base_c + offs_n2 * N_INTER_GROUPS + g2, mask=mask_n2, other=0.0
                    ).to(tl.float32)

                    if HAS_COLD_MID:
                        w2_mid_base = cold_slot * (K * k2_words1)
                        col_w1 = (g2 * 2 + offs_w1_2)[None, :]
                        mp = tl.load(
                            cold_mid_w2_ptr + w2_mid_base + offs_n2[:, None] * k2_words1 + col_w1,
                            mask=mask_n2[:, None],
                            other=0,
                        )
                        q_mid = tl.reshape((mp[:, :, None] >> shifts1_2[None, None, :]) & 0x1, (BLOCK_N2, 64))
                        qw_c = ((q_hi << 1) | q_mid).to(COMPUTE_DT)
                        dot_qc = tl.dot(qw_c, a_t)
                        acc2 += dot_qc * (2.0 * sc_r)[:, None] + (zp_r + 0.5 * sc_r)[:, None] * a_sum[None, :]
                    elif USE_GAUSSIAN_LUT:
                        qw_c = tl.where(
                            q_hi == 0,
                            2.45,
                            tl.where(q_hi == 1, 5.85, tl.where(q_hi == 2, 9.15, 12.55)),
                        ).to(COMPUTE_DT)
                        dot_qc = tl.dot(qw_c, a_t)
                        acc2 += dot_qc * sc_r[:, None] + zp_r[:, None] * a_sum[None, :]
                    else:
                        dot_qc = tl.dot(q_hi.to(COMPUTE_DT), a_t)
                        acc2 += dot_qc * (4.0 * sc_r)[:, None] + (zp_r + 1.5 * sc_r)[:, None] * a_sum[None, :]

            if (HAS_HOT_OUT_2 and (t_code >= 0)) or (HAS_COLD_OUT_2 and (t_code < 0)):
                offs_ko = tl.arange(0, K_OUT_PAD)
                for ko in range(0, K_OUT):
                    if HAS_HOT_OUT_2 and (t_code >= 0):
                        col_j = tl.load(hot_w2_out_idx_ptr + hot_slot * K_OUT + ko)
                    else:
                        col_j = tl.load(cold_w2_out_idx_ptr + cold_slot * K_OUT + ko)
                    if col_j >= 0 and col_j < INTER:
                        a_k = tl.sum(tl.where((offs_ko == ko)[:, None], a_out_buf, 0.0), axis=0)
                        if HAS_HOT_OUT_2 and (t_code >= 0):
                            w_k = tl.load(
                                hot_w2_out_w_ptr + hot_slot * (K * K_OUT) + offs_n2 * K_OUT + ko,
                                mask=mask_n2,
                                other=0.0,
                            ).to(tl.float32)
                        else:
                            w_k = tl.load(
                                cold_w2_out_w_ptr + cold_slot * (K * K_OUT) + offs_n2 * K_OUT + ko,
                                mask=mask_n2,
                                other=0.0,
                            ).to(tl.float32)
                        acc2 += w_k[:, None] * a_k[None, :]

            weighted = tl.trans(acc2) * scores_m[:, None]
            if WRITE_SLOTS:
                tl.store(
                    out_ptr + slots_m[:, None] * K + offs_n2[None, :],
                    weighted,
                    mask=active_m[:, None] & mask_n2[None, :],
                )
            else:
                tl.atomic_add(
                    out_ptr + offs_m[:, None] * K + offs_n2[None, :],
                    weighted,
                    mask=active_m[:, None] & mask_n2[None, :],
                )

    _monomoe_2p1p1_fused_smem_kernel = _monomoe_fused_smem_kernel

    @triton.jit
    def _mix_hbm_tc_w13_swiglu_kernel(
        x_ptr,
        unique_tcode_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        cold_mid_ptr,
        hot_out_idx_ptr,
        hot_out_w_ptr,
        cold_out_idx_ptr,
        cold_out_w_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16: tl.constexpr,
        HAS_COLD_MID: tl.constexpr,
        USE_GAUSSIAN_LUT: tl.constexpr,
        HAS_HOT_OUT: tl.constexpr,
        HAS_COLD_OUT: tl.constexpr,
        K_OUT: tl.constexpr,
    ) -> None:
        """Single-launch MixMoE Tensor-Core (`tl.dot`) W13+SwiGLU over unified Hot-4b + Cold-2b/3b HBM bank."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        t_code = tl.load(unique_tcode_ptr + u_idx)
        if t_code == -1:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        offs_k = tl.arange(0, 64)
        offs_m = tl.arange(0, 16)
        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)

        acc_g = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        if t_code >= 0:
            local_slot = t_code.to(tl.int64)
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (n2 * k_words)
            s_base = local_slot * (n2 * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(0, n_groups):
                x_tile = tl.load(
                    x_ptr + offs_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=active_m[:, None],
                    other=0.0,
                ).to(COMPUTE_DT)
                x_sum = tl.sum(x_tile.to(tl.float32), axis=1)

                col_w = (g * 8 + offs_w4)[None, :]
                pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)

                qg_t = tl.trans(
                    tl.reshape(((pg[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
                )
                qu_t = tl.trans(
                    tl.reshape(((pu[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
                )

                dg = tl.dot(x_tile, qg_t)
                du = tl.dot(x_tile, qu_t)

                sg = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zg = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                su = tl.load(hot_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zu = tl.load(hot_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                acc_g += dg * sg[None, :] + x_sum[:, None] * zg[None, :]
                acc_u += du * su[None, :] + x_sum[:, None] * zu[None, :]

            if HAS_HOT_OUT:
                for ko in tl.static_range(K_OUT):
                    col_j = tl.load(hot_out_idx_ptr + local_slot * K_OUT + ko)
                    if (col_j >= 0) and (col_j < K):
                        xk = tl.load(x_ptr + offs_m * K + col_j, mask=active_m, other=0.0).to(tl.float32)
                        wg_k = tl.load(
                            hot_out_w_ptr + local_slot * (n2 * K_OUT) + offs_n * K_OUT + ko, mask=mask_n, other=0.0
                        ).to(tl.float32)
                        wu_k = tl.load(
                            hot_out_w_ptr + local_slot * (n2 * K_OUT) + offs_u * K_OUT + ko, mask=mask_n, other=0.0
                        ).to(tl.float32)
                        acc_g += xk[:, None] * wg_k[None, :]
                        acc_u += xk[:, None] * wu_k[None, :]
        else:
            local_slot = (-(t_code + 2)).to(tl.int64)
            k_words2: tl.constexpr = K // 16
            k_words1: tl.constexpr = K // 32
            w_base = local_slot * (n2 * k_words2)
            w1_base = local_slot * (n2 * k_words1)
            s_base = local_slot * (n2 * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2
            offs_w1 = tl.arange(0, 2)
            shifts1 = tl.arange(0, 32)

            for g in range(0, n_groups):
                x_tile = tl.load(
                    x_ptr + offs_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=active_m[:, None],
                    other=0.0,
                ).to(COMPUTE_DT)
                x_sum = tl.sum(x_tile.to(tl.float32), axis=1)

                col_w = (g * 4 + offs_w2)[None, :]
                pg = tl.load(cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                sg_r = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zg_r = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                su_r = tl.load(cold_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zu_r = tl.load(cold_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                if HAS_COLD_MID:
                    col_w1 = (g * 2 + offs_w1)[None, :]
                    mg = tl.load(
                        cold_mid_ptr + w1_base + offs_n[:, None] * k_words1 + col_w1, mask=mask_n[:, None], other=0
                    )
                    mu = tl.load(
                        cold_mid_ptr + w1_base + offs_u[:, None] * k_words1 + col_w1, mask=mask_n[:, None], other=0
                    )
                    qhg = tl.reshape((pg[:, :, None] >> shifts2[None, None, :]) & 0x3, (BLOCK_N, 64))
                    qhu = tl.reshape((pu[:, :, None] >> shifts2[None, None, :]) & 0x3, (BLOCK_N, 64))
                    qmg = tl.reshape((mg[:, :, None] >> shifts1[None, None, :]) & 0x1, (BLOCK_N, 64))
                    qmu = tl.reshape((mu[:, :, None] >> shifts1[None, None, :]) & 0x1, (BLOCK_N, 64))
                    qg_t = tl.trans(((qhg << 1) | qmg).to(COMPUTE_DT))
                    qu_t = tl.trans(((qhu << 1) | qmu).to(COMPUTE_DT))
                    dg = tl.dot(x_tile, qg_t)
                    du = tl.dot(x_tile, qu_t)
                    acc_g += dg * (2.0 * sg_r)[None, :] + x_sum[:, None] * (zg_r + 0.5 * sg_r)[None, :]
                    acc_u += du * (2.0 * su_r)[None, :] + x_sum[:, None] * (zu_r + 0.5 * su_r)[None, :]
                elif USE_GAUSSIAN_LUT:
                    qhg = tl.reshape((pg[:, :, None] >> shifts2[None, None, :]) & 0x3, (BLOCK_N, 64))
                    qhu = tl.reshape((pu[:, :, None] >> shifts2[None, None, :]) & 0x3, (BLOCK_N, 64))
                    qg_t = tl.trans(
                        tl.where(qhg == 0, 2.45, tl.where(qhg == 1, 5.85, tl.where(qhg == 2, 9.15, 12.55))).to(
                            COMPUTE_DT
                        )
                    )
                    qu_t = tl.trans(
                        tl.where(qhu == 0, 2.45, tl.where(qhu == 1, 5.85, tl.where(qhu == 2, 9.15, 12.55))).to(
                            COMPUTE_DT
                        )
                    )
                    dg = tl.dot(x_tile, qg_t)
                    du = tl.dot(x_tile, qu_t)
                    acc_g += dg * sg_r[None, :] + x_sum[:, None] * zg_r[None, :]
                    acc_u += du * su_r[None, :] + x_sum[:, None] * zu_r[None, :]
                else:
                    qg_t = tl.trans(
                        tl.reshape(((pg[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, 64))
                    )
                    qu_t = tl.trans(
                        tl.reshape(((pu[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, 64))
                    )
                    dg = tl.dot(x_tile, qg_t)
                    du = tl.dot(x_tile, qu_t)
                    acc_g += dg * (4.0 * sg_r)[None, :] + x_sum[:, None] * (zg_r + 1.5 * sg_r)[None, :]
                    acc_u += du * (4.0 * su_r)[None, :] + x_sum[:, None] * (zu_r + 1.5 * su_r)[None, :]

            if HAS_COLD_OUT:
                for ko in tl.static_range(K_OUT):
                    col_j = tl.load(cold_out_idx_ptr + local_slot * K_OUT + ko)
                    if (col_j >= 0) and (col_j < K):
                        xk = tl.load(x_ptr + offs_m * K + col_j, mask=active_m, other=0.0).to(tl.float32)
                        wg_k = tl.load(
                            cold_out_w_ptr + local_slot * (n2 * K_OUT) + offs_n * K_OUT + ko, mask=mask_n, other=0.0
                        ).to(tl.float32)
                        wu_k = tl.load(
                            cold_out_w_ptr + local_slot * (n2 * K_OUT) + offs_u * K_OUT + ko, mask=mask_n, other=0.0
                        ).to(tl.float32)
                        acc_g += xk[:, None] * wg_k[None, :]
                        acc_u += xk[:, None] * wu_k[None, :]

        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_out = act_f32.to(tl.bfloat16)
        else:
            act_out = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        tl.store(
            inter_out_ptr + slots_m[:, None] * INTER + offs_n[None, :],
            act_out,
            mask=active_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _mix_hbm_tc_w2_reduce_kernel(
        act_ptr,
        unique_tcode_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        cold_mid_ptr,
        hot_out_idx_ptr,
        hot_out_w_ptr,
        cold_out_idx_ptr,
        cold_out_w_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
        USE_BF16: tl.constexpr,
        HAS_COLD_MID: tl.constexpr,
        USE_GAUSSIAN_LUT: tl.constexpr,
        HAS_HOT_OUT: tl.constexpr,
        HAS_COLD_OUT: tl.constexpr,
        K_OUT: tl.constexpr,
    ) -> None:
        """Single-launch MixMoE Tensor-Core W2 + scatter-add over Hot-4b + Cold-2b/3b HBM."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        t_code = tl.load(unique_tcode_ptr + u_idx)
        if t_code == -1:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        offs_k = tl.arange(0, 64)
        offs_m = tl.arange(0, 16)
        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        scores_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=active_m, other=0.0).to(tl.float32)

        acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        if t_code >= 0:
            local_slot = t_code.to(tl.int64)
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (N * k_words)
            s_base = local_slot * (N * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(0, n_groups):
                a_tile = tl.load(
                    act_ptr + slots_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=active_m[:, None],
                    other=0.0,
                ).to(COMPUTE_DT)
                a_sum = tl.sum(a_tile.to(tl.float32), axis=1)

                col_w = (g * 8 + offs_w4)[None, :]
                packed = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                q_t = tl.trans(
                    tl.reshape(((packed[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
                )
                dot_q = tl.dot(a_tile, q_t)

                sc = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * sc[None, :] + a_sum[:, None] * zp[None, :]

            if HAS_HOT_OUT:
                for ko in tl.static_range(K_OUT):
                    col_j = tl.load(hot_out_idx_ptr + local_slot * K_OUT + ko)
                    if (col_j >= 0) and (col_j < K):
                        ak = tl.load(act_ptr + slots_m * K + col_j, mask=active_m, other=0.0).to(tl.float32)
                        wk = tl.load(
                            hot_out_w_ptr + local_slot * (N * K_OUT) + offs_n * K_OUT + ko, mask=mask_n, other=0.0
                        ).to(tl.float32)
                        acc += ak[:, None] * wk[None, :]
        else:
            local_slot = (-(t_code + 2)).to(tl.int64)
            k_words2: tl.constexpr = K // 16
            k_words1: tl.constexpr = K // 32
            w_base = local_slot * (N * k_words2)
            w1_base = local_slot * (N * k_words1)
            s_base = local_slot * (N * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2
            offs_w1 = tl.arange(0, 2)
            shifts1 = tl.arange(0, 32)

            for g in range(0, n_groups):
                a_tile = tl.load(
                    act_ptr + slots_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=active_m[:, None],
                    other=0.0,
                ).to(COMPUTE_DT)
                a_sum = tl.sum(a_tile.to(tl.float32), axis=1)

                col_w = (g * 4 + offs_w2)[None, :]
                packed = tl.load(
                    cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                sc_r = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp_r = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                if HAS_COLD_MID:
                    col_w1 = (g * 2 + offs_w1)[None, :]
                    mp = tl.load(
                        cold_mid_ptr + w1_base + offs_n[:, None] * k_words1 + col_w1, mask=mask_n[:, None], other=0
                    )
                    qh = tl.reshape((packed[:, :, None] >> shifts2[None, None, :]) & 0x3, (BLOCK_N, 64))
                    qm = tl.reshape((mp[:, :, None] >> shifts1[None, None, :]) & 0x1, (BLOCK_N, 64))
                    q_t = tl.trans(((qh << 1) | qm).to(COMPUTE_DT))
                    dot_q = tl.dot(a_tile, q_t)
                    acc += dot_q * (2.0 * sc_r)[None, :] + a_sum[:, None] * (zp_r + 0.5 * sc_r)[None, :]
                elif USE_GAUSSIAN_LUT:
                    qh = tl.reshape((packed[:, :, None] >> shifts2[None, None, :]) & 0x3, (BLOCK_N, 64))
                    q_t = tl.trans(
                        tl.where(qh == 0, 2.45, tl.where(qh == 1, 5.85, tl.where(qh == 2, 9.15, 12.55))).to(COMPUTE_DT)
                    )
                    dot_q = tl.dot(a_tile, q_t)
                    acc += dot_q * sc_r[None, :] + a_sum[:, None] * zp_r[None, :]
                else:
                    q_t = tl.trans(
                        tl.reshape(((packed[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, 64))
                    )
                    dot_q = tl.dot(a_tile, q_t)
                    acc += dot_q * (4.0 * sc_r)[None, :] + a_sum[:, None] * (zp_r + 1.5 * sc_r)[None, :]

            if HAS_COLD_OUT:
                for ko in tl.static_range(K_OUT):
                    col_j = tl.load(cold_out_idx_ptr + local_slot * K_OUT + ko)
                    if (col_j >= 0) and (col_j < K):
                        ak = tl.load(act_ptr + slots_m * K + col_j, mask=active_m, other=0.0).to(tl.float32)
                        wk = tl.load(
                            cold_out_w_ptr + local_slot * (N * K_OUT) + offs_n * K_OUT + ko, mask=mask_n, other=0.0
                        ).to(tl.float32)
                        acc += ak[:, None] * wk[None, :]

        weighted = acc * scores_m[:, None]
        if DETERMINISTIC:
            tl.store(
                out_ptr + slots_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _mix_hbm_128b_w13_swiglu_kernel(
        x_ptr,
        unique_tcode_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        M_CAP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Zero-Transpose 128B (`GSTEP=4`) active-token MixMoE W13+SwiGLU for `2 <= M <= 12` (`-5.0 ms` vs TC on L4)."""
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        t_code = tl.load(unique_tcode_ptr + u_idx)
        if t_code == -1:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        n_steps: tl.constexpr = n_groups // GSTEP
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)
        offs_m = tl.arange(0, M_CAP)

        acc_g = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)

        if t_code >= 0:
            local_slot = t_code
            k_words: tl.constexpr = K // 8
            words_step: tl.constexpr = GSTEP * 8
            w_base = local_slot * (n2 * k_words)
            s_base = local_slot * (n2 * n_groups)
            offs_w = tl.arange(0, words_step)

            for st in range(0, n_steps):
                g0 = st * GSTEP
                col_w = (g0 * 8 + offs_w)[None, :]
                col_g = (g0 + offs_gs)[None, :]
                pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                sg = tl.load(
                    hot_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zg = tl.load(
                    hot_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                su = tl.load(
                    hot_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zu = tl.load(
                    hot_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)

                for m in range(0, M_actual):
                    if ((tmask >> m) & 1) != 0:
                        x_vec = tl.load(x_ptr + m * K + g0 * 64 + offs_x).to(tl.float32)
                        x_w = tl.reshape(x_vec, (words_step, 8))
                        x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)
                        dot_gw = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
                        dot_uw = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
                        for j in tl.static_range(8):
                            x_j = tl.sum(x_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                            dot_gw += ((pg >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
                            dot_uw += ((pu >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
                        dg = tl.sum(tl.reshape(dot_gw, (BLOCK_N, GSTEP, 8)), axis=2)
                        du = tl.sum(tl.reshape(dot_uw, (BLOCK_N, GSTEP, 8)), axis=2)
                        vg = tl.sum(dg * sg + zg * x_sum[None, :], axis=1)
                        vu = tl.sum(du * su + zu * x_sum[None, :], axis=1)
                        is_m = (offs_m == m)[:, None]
                        acc_g = tl.where(is_m, acc_g + vg[None, :], acc_g)
                        acc_u = tl.where(is_m, acc_u + vu[None, :], acc_u)
        else:
            local_slot = -(t_code + 2)
            k_words2: tl.constexpr = K // 16
            words_step2: tl.constexpr = GSTEP * 4
            w_base = local_slot * (n2 * k_words2)
            s_base = local_slot * (n2 * n_groups)
            offs_w2 = tl.arange(0, words_step2)

            for st in range(0, n_steps):
                g0 = st * GSTEP
                col_w = (g0 * 4 + offs_w2)[None, :]
                col_g = (g0 + offs_gs)[None, :]
                pg = tl.load(cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                sg_r = tl.load(
                    cold_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zg_r = tl.load(
                    cold_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                su_r = tl.load(
                    cold_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zu_r = tl.load(
                    cold_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                sg = 4.0 * sg_r
                zg = zg_r + 1.5 * sg_r
                su = 4.0 * su_r
                zu = zu_r + 1.5 * su_r

                for m in range(0, M_actual):
                    if ((tmask >> m) & 1) != 0:
                        x_vec = tl.load(x_ptr + m * K + g0 * 64 + offs_x).to(tl.float32)
                        x_w = tl.reshape(x_vec, (words_step2, 16))
                        x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)
                        dot_gw = tl.zeros((BLOCK_N, words_step2), dtype=tl.float32)
                        dot_uw = tl.zeros((BLOCK_N, words_step2), dtype=tl.float32)
                        for j in tl.static_range(16):
                            x_j = tl.sum(x_w * (tl.arange(0, 16)[None, :] == j).to(tl.float32), axis=1)
                            dot_gw += ((pg >> (j * 2)) & 0x3).to(tl.float32) * x_j[None, :]
                            dot_uw += ((pu >> (j * 2)) & 0x3).to(tl.float32) * x_j[None, :]
                        dg = tl.sum(tl.reshape(dot_gw, (BLOCK_N, GSTEP, 4)), axis=2)
                        du = tl.sum(tl.reshape(dot_uw, (BLOCK_N, GSTEP, 4)), axis=2)
                        vg = tl.sum(dg * sg + zg * x_sum[None, :], axis=1)
                        vu = tl.sum(du * su + zu * x_sum[None, :], axis=1)
                        is_m = (offs_m == m)[:, None]
                        acc_g = tl.where(is_m, acc_g + vg[None, :], acc_g)
                        acc_u = tl.where(is_m, acc_u + vu[None, :], acc_u)

        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_out = act_f32.to(tl.bfloat16)
        else:
            act_out = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        tl.store(
            inter_out_ptr + slots_m[:, None] * INTER + offs_n[None, :],
            act_out,
            mask=active_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _mix_hbm_128b_w2_reduce_kernel(
        act_ptr,
        unique_tcode_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        M_CAP: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
    ) -> None:
        """Zero-Transpose 128B (`GSTEP=4`) active-token MixMoE W2 + weighted scatter-add for `2 <= M <= 12`."""
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        t_code = tl.load(unique_tcode_ptr + u_idx)
        if t_code == -1:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        n_steps: tl.constexpr = n_groups // GSTEP
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)
        offs_m = tl.arange(0, M_CAP)

        acc = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)

        if t_code >= 0:
            local_slot = t_code
            k_words: tl.constexpr = K // 8
            words_step: tl.constexpr = GSTEP * 8
            w_base = local_slot * (N * k_words)
            s_base = local_slot * (N * n_groups)
            offs_w = tl.arange(0, words_step)

            for st in range(0, n_steps):
                g0 = st * GSTEP
                col_w = (g0 * 8 + offs_w)[None, :]
                col_g = (g0 + offs_gs)[None, :]
                packed = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                sc = tl.load(
                    hot_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zp = tl.load(
                    hot_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)

                for m in range(0, M_actual):
                    if ((tmask >> m) & 1) != 0:
                        s_m = tl.load(u_slots_ptr + u_idx * 16 + m)
                        a_vec = tl.load(act_ptr + s_m * K + g0 * 64 + offs_x).to(tl.float32)
                        a_w = tl.reshape(a_vec, (words_step, 8))
                        a_sum = tl.sum(tl.reshape(a_vec, (GSTEP, 64)), axis=1)
                        dot_w = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
                        for j in tl.static_range(8):
                            a_j = tl.sum(a_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                            dot_w += ((packed >> (j * 4)) & 0xF).to(tl.float32) * a_j[None, :]
                        dg = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 8)), axis=2)
                        v = tl.sum(dg * sc + zp * a_sum[None, :], axis=1)
                        acc = tl.where((offs_m == m)[:, None], acc + v[None, :], acc)
        else:
            local_slot = -(t_code + 2)
            k_words2: tl.constexpr = K // 16
            words_step2: tl.constexpr = GSTEP * 4
            w_base = local_slot * (N * k_words2)
            s_base = local_slot * (N * n_groups)
            offs_w2 = tl.arange(0, words_step2)

            for st in range(0, n_steps):
                g0 = st * GSTEP
                col_w = (g0 * 4 + offs_w2)[None, :]
                col_g = (g0 + offs_gs)[None, :]
                packed = tl.load(
                    cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                s_raw = tl.load(
                    cold_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                z_raw = tl.load(
                    cold_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                sc = 4.0 * s_raw
                zp = z_raw + 1.5 * s_raw

                for m in range(0, M_actual):
                    if ((tmask >> m) & 1) != 0:
                        s_m = tl.load(u_slots_ptr + u_idx * 16 + m)
                        a_vec = tl.load(act_ptr + s_m * K + g0 * 64 + offs_x).to(tl.float32)
                        a_w = tl.reshape(a_vec, (words_step2, 16))
                        a_sum = tl.sum(tl.reshape(a_vec, (GSTEP, 64)), axis=1)
                        dot_w = tl.zeros((BLOCK_N, words_step2), dtype=tl.float32)
                        for j in tl.static_range(16):
                            a_j = tl.sum(a_w * (tl.arange(0, 16)[None, :] == j).to(tl.float32), axis=1)
                            dot_w += ((packed >> (j * 2)) & 0x3).to(tl.float32) * a_j[None, :]
                        dg = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 4)), axis=2)
                        v = tl.sum(dg * sc + zp * a_sum[None, :], axis=1)
                        acc = tl.where((offs_m == m)[:, None], acc + v[None, :], acc)

        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        scores_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=active_m, other=0.0).to(tl.float32)
        weighted = acc * scores_m[:, None]
        if DETERMINISTIC:
            slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
            tl.store(
                out_ptr + slots_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _hot4_128b_w13_swiglu_kernel(
        x_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        M_CAP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Zero-Transpose 128B (`GSTEP=4`) active-token Hot-4bit W13+SwiGLU for `2 <= M <= 12`."""
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = n_groups // GSTEP
        w_base = local_slot * (n2 * k_words)
        s_base = local_slot * (n2 * n_groups)
        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)
        offs_m = tl.arange(0, M_CAP)

        acc_g = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            col_w = (g0 * 8 + offs_w)[None, :]
            col_g = (g0 + offs_gs)[None, :]
            pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
            pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
            sg = tl.load(hot_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            zg = tl.load(hot_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            su = tl.load(hot_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            zu = tl.load(hot_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )

            for m in range(0, M_actual):
                if ((tmask >> m) & 1) != 0:
                    x_vec = tl.load(x_ptr + m * K + g0 * 64 + offs_x).to(tl.float32)
                    x_w = tl.reshape(x_vec, (words_step, 8))
                    x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)
                    dot_gw = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
                    dot_uw = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
                    for j in tl.static_range(8):
                        x_j = tl.sum(x_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                        dot_gw += ((pg >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
                        dot_uw += ((pu >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
                    dg = tl.sum(tl.reshape(dot_gw, (BLOCK_N, GSTEP, 8)), axis=2)
                    du = tl.sum(tl.reshape(dot_uw, (BLOCK_N, GSTEP, 8)), axis=2)
                    vg = tl.sum(dg * sg + zg * x_sum[None, :], axis=1)
                    vu = tl.sum(du * su + zu * x_sum[None, :], axis=1)
                    is_m = (offs_m == m)[:, None]
                    acc_g = tl.where(is_m, acc_g + vg[None, :], acc_g)
                    acc_u = tl.where(is_m, acc_u + vu[None, :], acc_u)

        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_out = act_f32.to(tl.bfloat16)
        else:
            act_out = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        tl.store(
            inter_out_ptr + slots_m[:, None] * INTER + offs_n[None, :],
            act_out,
            mask=active_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _hot4_128b_w2_reduce_kernel(
        act_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        M_CAP: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
    ) -> None:
        """Zero-Transpose 128B (`GSTEP=4`) active-token Hot-4bit W2 + weighted scatter-add for `2 <= M <= 12`."""
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = n_groups // GSTEP
        w_base = local_slot * (N * k_words)
        s_base = local_slot * (N * n_groups)
        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)
        offs_m = tl.arange(0, M_CAP)

        acc = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            col_w = (g0 * 8 + offs_w)[None, :]
            col_g = (g0 + offs_gs)[None, :]
            packed = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
            sc = tl.load(hot_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            zp = tl.load(hot_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )

            for m in range(0, M_actual):
                if ((tmask >> m) & 1) != 0:
                    s_m = tl.load(u_slots_ptr + u_idx * 16 + m)
                    a_vec = tl.load(act_ptr + s_m * K + g0 * 64 + offs_x).to(tl.float32)
                    a_w = tl.reshape(a_vec, (words_step, 8))
                    a_sum = tl.sum(tl.reshape(a_vec, (GSTEP, 64)), axis=1)
                    dot_w = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
                    for j in tl.static_range(8):
                        a_j = tl.sum(a_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                        dot_w += ((packed >> (j * 4)) & 0xF).to(tl.float32) * a_j[None, :]
                    dg = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 8)), axis=2)
                    v = tl.sum(dg * sc + zp * a_sum[None, :], axis=1)
                    acc = tl.where((offs_m == m)[:, None], acc + v[None, :], acc)

        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        scores_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=active_m, other=0.0).to(tl.float32)
        weighted = acc * scores_m[:, None]
        if DETERMINISTIC:
            slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
            tl.store(
                out_ptr + slots_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _hot4_tc_w13_swiglu_kernel(
        x_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """1-read Tensor-Core (`tl.dot`) bitmask-driven Hot-4bit SwiGLU (reads each unique expert ONCE for all M)."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        offs_k = tl.arange(0, 64)
        offs_w = tl.arange(0, 8)
        shifts4 = tl.arange(0, 8) * 4
        offs_m = tl.arange(0, 16)
        active_m = ((tmask >> offs_m) & 1) != 0

        w_base = local_slot * (n2 * k_words)
        s_base = local_slot * (n2 * n_groups)

        acc_g = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for g in range(0, n_groups):
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * K + (g * 64 + offs_k)[None, :],
                mask=active_m[:, None],
                other=0.0,
            ).to(COMPUTE_DT)
            x_sum = tl.sum(x_tile.to(tl.float32), axis=1)

            col_w = (g * 8 + offs_w)[None, :]
            pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
            pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)

            qg_t = tl.trans(
                tl.reshape(((pg[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
            )
            qu_t = tl.trans(
                tl.reshape(((pu[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
            )

            dg = tl.dot(x_tile, qg_t)
            du = tl.dot(x_tile, qu_t)

            sg = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            zg = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            su = tl.load(hot_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            zu = tl.load(hot_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

            acc_g += dg * sg[None, :] + x_sum[:, None] * zg[None, :]
            acc_u += du * su[None, :] + x_sum[:, None] * zu[None, :]

        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_out = act_f32.to(tl.bfloat16)
        else:
            act_out = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        tl.store(
            inter_out_ptr + slots_m[:, None] * INTER + offs_n[None, :],
            act_out,
            mask=active_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _hot4_tc_w2_reduce_kernel(
        act_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """1-read Tensor-Core (`tl.dot`) bitmask-driven Hot-4bit W2 down-projection & weighted scatter-add."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        offs_k = tl.arange(0, 64)
        offs_w = tl.arange(0, 8)
        shifts4 = tl.arange(0, 8) * 4
        offs_m = tl.arange(0, 16)
        active_m = ((tmask >> offs_m) & 1) != 0
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        scores_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=active_m, other=0.0).to(tl.float32)

        w_base = local_slot * (N * k_words)
        s_base = local_slot * (N * n_groups)

        acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for g in range(0, n_groups):
            a_tile = tl.load(
                act_ptr + slots_m[:, None] * K + (g * 64 + offs_k)[None, :],
                mask=active_m[:, None],
                other=0.0,
            ).to(COMPUTE_DT)
            a_sum = tl.sum(a_tile.to(tl.float32), axis=1)

            col_w = (g * 8 + offs_w)[None, :]
            packed = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
            q_t = tl.trans(
                tl.reshape(((packed[:, :, None] >> shifts4[None, None, :]) & 0xF).to(COMPUTE_DT), (BLOCK_N, 64))
            )
            dot_q = tl.dot(a_tile, q_t)

            sc = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            zp = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            acc += dot_q * sc[None, :] + a_sum[:, None] * zp[None, :]

        weighted = acc * scores_m[:, None]
        if DETERMINISTIC:
            tl.store(
                out_ptr + slots_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _cold2_128b_uva_w13_swiglu_kernel(
        x_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        cache_map_ptr,
        cache_w_ptr,
        cache_s_ptr,
        cache_z_ptr,
        stage_map_ptr,
        stage_w_ptr,
        stage_s_ptr,
        stage_z_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
        HAS_CACHE: tl.constexpr,
        HAS_STAGE: tl.constexpr,
    ) -> None:
        """1-read PCIe-UVA 128B-coalesced unique-expert Cold `Hi-2bit` SwiGLU with `SelectiveColdCache` + DMA Stage."""
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_m = tl.arange(0, 16)
        tok_active = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        safe_m = tl.where(tok_active, offs_m, 0)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        k_words2: tl.constexpr = K // 16
        words_per_step: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        c_slot = tl.load(cache_map_ptr + local_slot) if HAS_CACHE else -1
        use_cache = HAS_CACHE and (c_slot >= 0)
        s_slot = tl.load(stage_map_ptr + local_slot) if (HAS_STAGE and (not use_cache)) else -1
        use_stage = (HAS_STAGE and (not use_cache)) and (s_slot >= 0)
        eff_slot = c_slot if use_cache else (s_slot if use_stage else local_slot)
        w_base = eff_slot * (n2 * k_words2)
        s_base = eff_slot * (n2 * n_groups)
        offs_w = tl.arange(0, words_per_step)
        shifts2 = tl.arange(0, 16) * 2
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc_g = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            col_w = (g0 * 4 + offs_w)[None, :]
            col_g = (g0 + offs_gs)[None, :]
            if use_cache:
                pg = tl.load(cache_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(cache_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                sg_raw = tl.load(
                    cache_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zg_raw = tl.load(
                    cache_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                su_raw = tl.load(
                    cache_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zu_raw = tl.load(
                    cache_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
            elif use_stage:
                pg = tl.load(stage_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(stage_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                sg_raw = tl.load(
                    stage_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zg_raw = tl.load(
                    stage_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                su_raw = tl.load(
                    stage_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zu_raw = tl.load(
                    stage_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
            else:
                pg = tl.load(cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                sg_raw = tl.load(
                    cold_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zg_raw = tl.load(
                    cold_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                su_raw = tl.load(
                    cold_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zu_raw = tl.load(
                    cold_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)

            x_step = tl.load(
                x_ptr + safe_m[:, None] * K + (g0 * 64 + offs_x)[None, :],
                mask=tok_active[:, None],
                other=0.0,
            ).to(COMPUTE_DT)
            x_f32 = tl.reshape(x_step.to(tl.float32), (16, GSTEP, 64))
            qg_3d = tl.reshape(((pg[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, GSTEP, 64))
            qu_3d = tl.reshape(((pu[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, GSTEP, 64))
            for gs in tl.static_range(GSTEP):
                g_mask = tl.arange(0, GSTEP) == gs
                x_sub = tl.reshape(tl.sum(x_f32 * g_mask[None, :, None].to(tl.float32), axis=1), (16, 64))
                x_sum = tl.sum(x_sub, axis=1)
                qg_s = tl.sum(tl.where(g_mask[None, :, None], qg_3d.to(tl.float32), 0.0), axis=1)
                qu_s = tl.sum(tl.where(g_mask[None, :, None], qu_3d.to(tl.float32), 0.0), axis=1)
                qg_t = tl.trans(tl.reshape(qg_s, (BLOCK_N, 64))).to(COMPUTE_DT)
                qu_t = tl.trans(tl.reshape(qu_s, (BLOCK_N, 64))).to(COMPUTE_DT)
                dg = tl.dot(x_sub.to(COMPUTE_DT), qg_t)
                du = tl.dot(x_sub.to(COMPUTE_DT), qu_t)
                sg_g = tl.sum(sg_raw * g_mask[None, :].to(tl.float32), axis=1)
                zg_g = tl.sum(zg_raw * g_mask[None, :].to(tl.float32), axis=1)
                su_g = tl.sum(su_raw * g_mask[None, :].to(tl.float32), axis=1)
                zu_g = tl.sum(zu_raw * g_mask[None, :].to(tl.float32), axis=1)
                acc_g += dg * (4.0 * sg_g)[None, :] + x_sum[:, None] * (zg_g + 1.5 * sg_g)[None, :]
                acc_u += du * (4.0 * su_g)[None, :] + x_sum[:, None] * (zu_g + 1.5 * su_g)[None, :]

        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_tile = act_f32.to(tl.bfloat16)
        else:
            act_tile = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        slot_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0)
        tl.store(
            inter_out_ptr + slot_m[:, None] * INTER + offs_n[None, :],
            act_tile,
            mask=tok_active[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _cold2_128b_uva_w2_reduce_kernel(
        act_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        cache_map_ptr,
        cache_w_ptr,
        cache_s_ptr,
        cache_z_ptr,
        stage_map_ptr,
        stage_w_ptr,
        stage_s_ptr,
        stage_z_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
        USE_BF16: tl.constexpr,
        HAS_CACHE: tl.constexpr,
        HAS_STAGE: tl.constexpr,
    ) -> None:
        COMPUTE_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_m = tl.arange(0, 16)
        tok_active = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        slot_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0)
        sc_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0.0).to(tl.float32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        k_words2: tl.constexpr = K // 16
        words_per_step: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        c_slot = tl.load(cache_map_ptr + local_slot) if HAS_CACHE else -1
        use_cache = HAS_CACHE and (c_slot >= 0)
        s_slot = tl.load(stage_map_ptr + local_slot) if (HAS_STAGE and (not use_cache)) else -1
        use_stage = (HAS_STAGE and (not use_cache)) and (s_slot >= 0)
        eff_slot = c_slot if use_cache else (s_slot if use_stage else local_slot)
        w_base = eff_slot * (N * k_words2)
        s_base = eff_slot * (N * n_groups)
        offs_w = tl.arange(0, words_per_step)
        shifts2 = tl.arange(0, 16) * 2
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            col_w = (g0 * 4 + offs_w)[None, :]
            col_g = (g0 + offs_gs)[None, :]
            if use_cache:
                packed = tl.load(
                    cache_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                s_raw = tl.load(
                    cache_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                z_raw = tl.load(
                    cache_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
            elif use_stage:
                packed = tl.load(
                    stage_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                s_raw = tl.load(
                    stage_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                z_raw = tl.load(
                    stage_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
            else:
                packed = tl.load(
                    cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                s_raw = tl.load(
                    cold_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                z_raw = tl.load(
                    cold_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)

            a_step = tl.load(
                act_ptr + slot_m[:, None] * K + (g0 * 64 + offs_x)[None, :],
                mask=tok_active[:, None],
                other=0.0,
            ).to(COMPUTE_DT)
            a_f32 = tl.reshape(a_step.to(tl.float32), (16, GSTEP, 64))
            q_3d = tl.reshape(
                ((packed[:, :, None] >> shifts2[None, None, :]) & 0x3).to(COMPUTE_DT), (BLOCK_N, GSTEP, 64)
            )
            for gs in tl.static_range(GSTEP):
                g_mask = tl.arange(0, GSTEP) == gs
                a_sub = tl.reshape(tl.sum(a_f32 * g_mask[None, :, None].to(tl.float32), axis=1), (16, 64))
                a_sum = tl.sum(a_sub, axis=1)
                q_t = tl.trans(
                    tl.reshape(tl.sum(tl.where(g_mask[None, :, None], q_3d.to(tl.float32), 0.0), axis=1), (BLOCK_N, 64))
                ).to(COMPUTE_DT)
                dg = tl.dot(a_sub.to(COMPUTE_DT), q_t)
                s_g = tl.sum(s_raw * g_mask[None, :].to(tl.float32), axis=1)
                z_g = tl.sum(z_raw * g_mask[None, :].to(tl.float32), axis=1)
                acc += dg * (4.0 * s_g)[None, :] + a_sum[:, None] * (z_g + 1.5 * s_g)[None, :]

        weighted = acc * sc_m[:, None]
        if DETERMINISTIC:
            tl.store(
                out_ptr + slot_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=tok_active[:, None] & mask_n[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=tok_active[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _cold2_128b_act_w13_swiglu_kernel(
        x_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        cache_map_ptr,
        cache_w_ptr,
        cache_s_ptr,
        cache_z_ptr,
        stage_map_ptr,
        stage_w_ptr,
        stage_s_ptr,
        stage_z_ptr,
        cold_lo_ptr,
        cache_lo_ptr,
        stage_lo_ptr,
        inter_out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        M_CAP: tl.constexpr,
        USE_BF16: tl.constexpr,
        HAS_CACHE: tl.constexpr,
        HAS_STAGE: tl.constexpr,
        HAS_LO: tl.constexpr,
    ) -> None:
        """Zero-Transpose FP32 active-token PCIe-UVA Cold `Hi-2bit` / Nested `2+2` Exact-4bit SwiGLU."""
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        k_words2: tl.constexpr = K // 16
        words_step2: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        c_slot = tl.load(cache_map_ptr + local_slot) if HAS_CACHE else -1
        use_cache = HAS_CACHE and (c_slot >= 0)
        s_slot = tl.load(stage_map_ptr + local_slot) if (HAS_STAGE and (not use_cache)) else -1
        use_stage = (HAS_STAGE and (not use_cache)) and (s_slot >= 0)
        eff_slot = c_slot if use_cache else (s_slot if use_stage else local_slot)
        w_base = eff_slot * (n2 * k_words2)
        s_base = eff_slot * (n2 * n_groups)
        hi_w_base = local_slot * (n2 * k_words2)
        hi_s_base = local_slot * (n2 * n_groups)
        offs_w2 = tl.arange(0, words_step2)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)
        offs_m = tl.arange(0, M_CAP)

        acc_g = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            col_w = (g0 * 4 + offs_w2)[None, :]
            col_g = (g0 + offs_gs)[None, :]
            if HAS_LO:
                pg = tl.load(
                    cold_w_ptr + hi_w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                pu = tl.load(
                    cold_w_ptr + hi_w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                sg = tl.load(
                    cold_s_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zg = tl.load(
                    cold_z_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                su = tl.load(
                    cold_s_ptr + hi_s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zu = tl.load(
                    cold_z_ptr + hi_s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                if use_cache:
                    lg = tl.load(
                        cache_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    lu = tl.load(
                        cache_lo_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                elif use_stage:
                    lg = tl.load(
                        stage_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    lu = tl.load(
                        stage_lo_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                else:
                    lg = tl.load(
                        cold_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    lu = tl.load(
                        cold_lo_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
            else:
                if use_cache:
                    pg = tl.load(
                        cache_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        cache_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sg_raw = tl.load(
                        cache_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zg_raw = tl.load(
                        cache_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    su_raw = tl.load(
                        cache_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zu_raw = tl.load(
                        cache_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                elif use_stage:
                    pg = tl.load(
                        stage_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        stage_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sg_raw = tl.load(
                        stage_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zg_raw = tl.load(
                        stage_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    su_raw = tl.load(
                        stage_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zu_raw = tl.load(
                        stage_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                else:
                    pg = tl.load(
                        cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sg_raw = tl.load(
                        cold_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zg_raw = tl.load(
                        cold_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    su_raw = tl.load(
                        cold_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zu_raw = tl.load(
                        cold_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)

                sg = 4.0 * sg_raw
                zg = zg_raw + 1.5 * sg_raw
                su = 4.0 * su_raw
                zu = zu_raw + 1.5 * su_raw

            for m in range(0, M_actual):
                if ((tmask >> m) & 1) != 0:
                    x_vec = tl.load(x_ptr + m * K + g0 * 64 + offs_x).to(tl.float32)
                    x_w = tl.reshape(x_vec, (words_step2, 16))
                    x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)
                    dot_gw = tl.zeros((BLOCK_N, words_step2), dtype=tl.float32)
                    dot_uw = tl.zeros((BLOCK_N, words_step2), dtype=tl.float32)
                    for j in tl.static_range(16):
                        x_j = tl.sum(x_w * (tl.arange(0, 16)[None, :] == j).to(tl.float32), axis=1)
                        if HAS_LO:
                            qg = ((((pg >> (j * 2)) & 0x3) << 2) | ((lg >> (j * 2)) & 0x3)).to(tl.float32)
                            qu = ((((pu >> (j * 2)) & 0x3) << 2) | ((lu >> (j * 2)) & 0x3)).to(tl.float32)
                        else:
                            qg = ((pg >> (j * 2)) & 0x3).to(tl.float32)
                            qu = ((pu >> (j * 2)) & 0x3).to(tl.float32)
                        dot_gw += qg * x_j[None, :]
                        dot_uw += qu * x_j[None, :]
                    dg = tl.sum(tl.reshape(dot_gw, (BLOCK_N, GSTEP, 4)), axis=2)
                    du = tl.sum(tl.reshape(dot_uw, (BLOCK_N, GSTEP, 4)), axis=2)
                    vg = tl.sum(dg * sg + zg * x_sum[None, :], axis=1)
                    vu = tl.sum(du * su + zu * x_sum[None, :], axis=1)
                    sel = (offs_m == m)[:, None]
                    acc_g = tl.where(sel, acc_g + vg[None, :], acc_g)
                    acc_u = tl.where(sel, acc_u + vu[None, :], acc_u)

        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_out = act_f32.to(tl.bfloat16)
        else:
            act_out = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
        tl.store(
            inter_out_ptr + slots_m[:, None] * INTER + offs_n[None, :],
            act_out,
            mask=active_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _cold2_128b_act_w2_reduce_kernel(
        act_ptr,
        unique_slot_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        cache_map_ptr,
        cache_w_ptr,
        cache_s_ptr,
        cache_z_ptr,
        stage_map_ptr,
        stage_w_ptr,
        stage_s_ptr,
        stage_z_ptr,
        cold_lo_ptr,
        cache_lo_ptr,
        stage_lo_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        M_CAP: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
        HAS_CACHE: tl.constexpr,
        HAS_STAGE: tl.constexpr,
        HAS_LO: tl.constexpr,
    ) -> None:
        """Zero-Transpose FP32 active-token PCIe-UVA Cold `Hi-2bit` / Nested `2+2` Exact-4bit W2."""
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        local_slot = tl.load(unique_slot_ptr + u_idx)
        if local_slot < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        k_words2: tl.constexpr = K // 16
        words_step2: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        c_slot = tl.load(cache_map_ptr + local_slot) if HAS_CACHE else -1
        use_cache = HAS_CACHE and (c_slot >= 0)
        s_slot = tl.load(stage_map_ptr + local_slot) if (HAS_STAGE and (not use_cache)) else -1
        use_stage = (HAS_STAGE and (not use_cache)) and (s_slot >= 0)
        eff_slot = c_slot if use_cache else (s_slot if use_stage else local_slot)
        w_base = eff_slot * (N * k_words2)
        s_base = eff_slot * (N * n_groups)
        hi_w_base = local_slot * (N * k_words2)
        hi_s_base = local_slot * (N * n_groups)
        offs_w2 = tl.arange(0, words_step2)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)
        offs_m = tl.arange(0, M_CAP)

        acc = tl.zeros((M_CAP, BLOCK_N), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            col_w = (g0 * 4 + offs_w2)[None, :]
            col_g = (g0 + offs_gs)[None, :]
            if HAS_LO:
                packed = tl.load(
                    cold_w_ptr + hi_w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                sc = tl.load(
                    cold_s_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zp = tl.load(
                    cold_z_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                if use_cache:
                    lo_p = tl.load(
                        cache_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                elif use_stage:
                    lo_p = tl.load(
                        stage_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                else:
                    lo_p = tl.load(
                        cold_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
            else:
                if use_cache:
                    packed = tl.load(
                        cache_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    s_raw = tl.load(
                        cache_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    z_raw = tl.load(
                        cache_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                elif use_stage:
                    packed = tl.load(
                        stage_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    s_raw = tl.load(
                        stage_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    z_raw = tl.load(
                        stage_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                else:
                    packed = tl.load(
                        cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    s_raw = tl.load(
                        cold_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    z_raw = tl.load(
                        cold_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)

                sc = 4.0 * s_raw
                zp = z_raw + 1.5 * s_raw

            for m in range(0, M_actual):
                if ((tmask >> m) & 1) != 0:
                    s_m = tl.load(u_slots_ptr + u_idx * 16 + m)
                    a_vec = tl.load(act_ptr + s_m * K + g0 * 64 + offs_x).to(tl.float32)
                    a_w = tl.reshape(a_vec, (words_step2, 16))
                    a_sum = tl.sum(tl.reshape(a_vec, (GSTEP, 64)), axis=1)
                    dot_w = tl.zeros((BLOCK_N, words_step2), dtype=tl.float32)
                    for j in tl.static_range(16):
                        a_j = tl.sum(a_w * (tl.arange(0, 16)[None, :] == j).to(tl.float32), axis=1)
                        if HAS_LO:
                            qw = ((((packed >> (j * 2)) & 0x3) << 2) | ((lo_p >> (j * 2)) & 0x3)).to(tl.float32)
                        else:
                            qw = ((packed >> (j * 2)) & 0x3).to(tl.float32)
                        dot_w += qw * a_j[None, :]
                    dg = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 4)), axis=2)
                    v = tl.sum(dg * sc + zp * a_sum[None, :], axis=1)
                    acc = tl.where((offs_m == m)[:, None], acc + v[None, :], acc)

        active_m = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        scores_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=active_m, other=0.0).to(tl.float32)
        weighted = acc * scores_m[:, None]
        if DETERMINISTIC:
            slots_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=active_m, other=0)
            tl.store(
                out_ptr + slots_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                weighted,
                mask=active_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _hot4_m1_gemv_w13_swiglu_kernel(
        x_ptr,
        expert_ids_ptr,
        scores_ptr,
        tier_map_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        hot_out_idx_ptr,
        hot_out_w_ptr,
        inter_out_ptr,
        num_e,
        INTER: tl.constexpr,
        K: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
        HAS_OUTLIERS: tl.constexpr,
        K_OUT: tl.constexpr,
    ) -> None:
        """Zero-padding 128B warp-coalesced per-slot Hot-4bit MoE W13+SwiGLU kernel (no bitmask CTA, 0 atomics)."""
        slot_i = tl.program_id(0)
        pid_n = tl.program_id(1)
        x_base = (slot_i // TOP_K) * K

        eid = tl.load(expert_ids_ptr + slot_i).to(tl.int32)
        sc_v = tl.load(scores_ptr + slot_i).to(tl.float32)
        if ((eid < 0) or (eid >= num_e)) or (sc_v == 0.0):
            return
        local_slot = tl.load(tier_map_ptr + eid).to(tl.int64)
        if local_slot < 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = n_groups // GSTEP

        w_base = local_slot * (n2 * k_words)
        s_base = local_slot * (n2 * n_groups)
        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            x_vec = tl.load(x_ptr + x_base + g0 * 64 + offs_x).to(tl.float32)
            x_w = tl.reshape(x_vec, (words_step, 8))
            x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)

            col_w = (g0 * 8 + offs_w)[None, :]
            pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
            pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)

            dot_gw = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
            dot_uw = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
            for j in tl.static_range(8):
                x_j = tl.sum(x_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                dot_gw += ((pg >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
                dot_uw += ((pu >> (j * 4)) & 0xF).to(tl.float32) * x_j[None, :]
            dg = tl.sum(tl.reshape(dot_gw, (BLOCK_N, GSTEP, 8)), axis=2)
            du = tl.sum(tl.reshape(dot_uw, (BLOCK_N, GSTEP, 8)), axis=2)

            col_g = (g0 + offs_gs)[None, :]
            sg = tl.load(hot_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            zg = tl.load(hot_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            su = tl.load(hot_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            zu = tl.load(hot_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )

            acc_g += tl.sum(dg * sg + zg * x_sum[None, :], axis=1)
            acc_u += tl.sum(du * su + zu * x_sum[None, :], axis=1)

        if HAS_OUTLIERS:
            for ko in tl.static_range(K_OUT):
                col_j = tl.load(hot_out_idx_ptr + local_slot * K_OUT + ko)
                if (col_j >= 0) and (col_j < K):
                    xk = tl.load(x_ptr + x_base + col_j).to(tl.float32)
                    wg_k = tl.load(
                        hot_out_w_ptr + local_slot * (n2 * K_OUT) + offs_n * K_OUT + ko, mask=mask_n, other=0.0
                    ).to(tl.float32)
                    wu_k = tl.load(
                        hot_out_w_ptr + local_slot * (n2 * K_OUT) + offs_u * K_OUT + ko, mask=mask_n, other=0.0
                    ).to(tl.float32)
                    acc_g += wg_k * xk
                    acc_u += wu_k * xk

        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_out = act_f32.to(tl.bfloat16)
        else:
            act_out = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        tl.store(inter_out_ptr + slot_i * INTER + offs_n, act_out, mask=mask_n)

    @triton.jit
    def _hot4_m1_gemv_w2_kernel(
        act_ptr,
        expert_ids_ptr,
        scores_ptr,
        tier_map_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        hot_out_idx_ptr,
        hot_out_w_ptr,
        slot_out_ptr,
        num_e,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        ZERO_UNMAPPED: tl.constexpr,
        HAS_OUTLIERS: tl.constexpr,
        K_OUT: tl.constexpr,
    ) -> None:
        slot_i = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        eid = tl.load(expert_ids_ptr + slot_i).to(tl.int32)
        sc_v = tl.load(scores_ptr + slot_i).to(tl.float32)
        if ((eid < 0) or (eid >= num_e)) or (sc_v == 0.0):
            if ZERO_UNMAPPED:
                tl.store(slot_out_ptr + slot_i * N + offs_n, 0.0, mask=mask_n)
            return
        local_slot = tl.load(tier_map_ptr + eid).to(tl.int64)
        if local_slot < 0:
            if ZERO_UNMAPPED and (local_slot == -1):
                tl.store(slot_out_ptr + slot_i * N + offs_n, 0.0, mask=mask_n)
            return

        n_groups: tl.constexpr = K // 64
        k_words: tl.constexpr = K // 8
        words_step: tl.constexpr = GSTEP * 8
        n_steps: tl.constexpr = n_groups // GSTEP

        w_base = local_slot * (N * k_words)
        s_base = local_slot * (N * n_groups)
        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        act_base = slot_i * K

        for st in range(0, n_steps):
            g0 = st * GSTEP
            a_vec = tl.load(act_ptr + act_base + g0 * 64 + offs_x).to(tl.float32)
            a_w = tl.reshape(a_vec, (words_step, 8))
            a_sum = tl.sum(tl.reshape(a_vec, (GSTEP, 64)), axis=1)

            packed = tl.load(
                hot_w_ptr + w_base + offs_n[:, None] * k_words + (g0 * 8 + offs_w)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            dot_w = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
            for j in tl.static_range(8):
                a_j = tl.sum(a_w * (tl.arange(0, 8)[None, :] == j).to(tl.float32), axis=1)
                dot_w += ((packed >> (j * 4)) & 0xF).to(tl.float32) * a_j[None, :]
            dot_g = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 8)), axis=2)

            col_g = (g0 + offs_gs)[None, :]
            sc = tl.load(hot_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            zp = tl.load(hot_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0).to(
                tl.float32
            )
            acc += tl.sum(dot_g * sc + zp * a_sum[None, :], axis=1)

        if HAS_OUTLIERS:
            for ko in tl.static_range(K_OUT):
                col_j = tl.load(hot_out_idx_ptr + local_slot * K_OUT + ko)
                if (col_j >= 0) and (col_j < K):
                    ak = tl.load(act_ptr + act_base + col_j).to(tl.float32)
                    wk = tl.load(
                        hot_out_w_ptr + local_slot * (N * K_OUT) + offs_n * K_OUT + ko, mask=mask_n, other=0.0
                    ).to(tl.float32)
                    acc += wk * ak

        tl.store(slot_out_ptr + slot_i * N + offs_n, acc * sc_v, mask=mask_n)

    @triton.jit
    def _cold2_m1_gemv_w13_swiglu_kernel(
        x_ptr,
        expert_ids_ptr,
        scores_ptr,
        tier_map_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        cache_map_ptr,
        cache_w_ptr,
        cache_s_ptr,
        cache_z_ptr,
        stage_map_ptr,
        stage_w_ptr,
        stage_s_ptr,
        stage_z_ptr,
        cold_lo_ptr,
        cache_lo_ptr,
        stage_lo_ptr,
        cold_mid_ptr,
        cold_out_idx_ptr,
        cold_out_w_ptr,
        inter_out_ptr,
        num_e,
        top_lo_k,
        INTER: tl.constexpr,
        K: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        USE_BF16: tl.constexpr,
        HAS_CACHE: tl.constexpr,
        HAS_STAGE: tl.constexpr,
        HAS_LO: tl.constexpr,
        HAS_COLD_MID: tl.constexpr,
        USE_GAUSSIAN_LUT: tl.constexpr,
        HAS_OUTLIERS: tl.constexpr,
        K_OUT: tl.constexpr,
    ) -> None:
        """128B PCIe-TLP-coalesced per-slot Cold Hi-2bit / M3 3-bit / Nested `2+2` W13+SwiGLU GEMV."""
        slot_i = tl.program_id(0)
        pid_n = tl.program_id(1)
        x_base = (slot_i // TOP_K) * K
        slot_uses_lo = HAS_LO and ((slot_i % TOP_K) < top_lo_k)

        eid = tl.load(expert_ids_ptr + slot_i).to(tl.int32)
        sc_v = tl.load(scores_ptr + slot_i).to(tl.float32)
        if ((eid < 0) or (eid >= num_e)) or (sc_v == 0.0):
            return
        t_code = tl.load(tier_map_ptr + eid)
        if t_code > -2:
            return
        local_slot = (-(t_code + 2)).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        k_words2: tl.constexpr = K // 16
        k_words1: tl.constexpr = K // 32
        words_step: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        c_slot = tl.load(cache_map_ptr + local_slot) if HAS_CACHE else -1
        use_cache = HAS_CACHE and (c_slot >= 0)
        s_slot = tl.load(stage_map_ptr + local_slot) if (HAS_STAGE and (not use_cache)) else -1
        use_stage = (HAS_STAGE and (not use_cache)) and (s_slot >= 0)
        eff_slot = c_slot.to(tl.int64) if use_cache else (s_slot.to(tl.int64) if use_stage else local_slot)
        w_base = eff_slot * (n2 * k_words2)
        s_base = eff_slot * (n2 * n_groups)
        hi_w_base = local_slot * (n2 * k_words2)
        hi_w1_base = local_slot * (n2 * k_words1)
        hi_s_base = local_slot * (n2 * n_groups)
        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for st in range(0, n_steps):
            g0 = st * GSTEP
            x_vec = tl.load(x_ptr + x_base + g0 * 64 + offs_x).to(tl.float32)
            x_w = tl.reshape(x_vec, (words_step, 16))
            x_sum = tl.sum(tl.reshape(x_vec, (GSTEP, 64)), axis=1)

            col_w = (g0 * 4 + offs_w)[None, :]
            col_g = (g0 + offs_gs)[None, :]
            col_w1 = ((g0 * 4 + offs_w) >> 1)[None, :]
            mid_half = (((g0 * 4 + offs_w) & 1) * 16)[None, :]
            if slot_uses_lo:
                pg = tl.load(
                    cold_w_ptr + hi_w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                pu = tl.load(
                    cold_w_ptr + hi_w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                sg = tl.load(
                    cold_s_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zg = tl.load(
                    cold_z_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                su = tl.load(
                    cold_s_ptr + hi_s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zu = tl.load(
                    cold_z_ptr + hi_s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                if use_cache:
                    lg = tl.load(
                        cache_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    lu = tl.load(
                        cache_lo_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                elif use_stage:
                    lg = tl.load(
                        stage_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    lu = tl.load(
                        stage_lo_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                else:
                    lg = tl.load(
                        cold_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    lu = tl.load(
                        cold_lo_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                mg = tl.zeros_like(pg)
                mu = tl.zeros_like(pu)
            else:
                if HAS_LO:
                    pg = tl.load(
                        cold_w_ptr + hi_w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        cold_w_ptr + hi_w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sg_r = tl.load(
                        cold_s_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zg_r = tl.load(
                        cold_z_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    su_r = tl.load(
                        cold_s_ptr + hi_s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zu_r = tl.load(
                        cold_z_ptr + hi_s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                elif use_cache:
                    pg = tl.load(
                        cache_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        cache_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sg_r = tl.load(
                        cache_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zg_r = tl.load(
                        cache_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    su_r = tl.load(
                        cache_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zu_r = tl.load(
                        cache_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                elif use_stage:
                    pg = tl.load(
                        stage_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        stage_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sg_r = tl.load(
                        stage_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zg_r = tl.load(
                        stage_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    su_r = tl.load(
                        stage_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zu_r = tl.load(
                        stage_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                else:
                    pg = tl.load(
                        cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    pu = tl.load(
                        cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sg_r = tl.load(
                        cold_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zg_r = tl.load(
                        cold_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    su_r = tl.load(
                        cold_s_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zu_r = tl.load(
                        cold_z_ptr + s_base + offs_u[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                if HAS_COLD_MID:
                    mg = tl.load(
                        cold_mid_ptr + hi_w1_base + offs_n[:, None] * k_words1 + col_w1, mask=mask_n[:, None], other=0
                    )
                    mu = tl.load(
                        cold_mid_ptr + hi_w1_base + offs_u[:, None] * k_words1 + col_w1, mask=mask_n[:, None], other=0
                    )
                    sg = 2.0 * sg_r
                    zg = zg_r + 0.5 * sg_r
                    su = 2.0 * su_r
                    zu = zu_r + 0.5 * su_r
                elif USE_GAUSSIAN_LUT:
                    mg = tl.zeros_like(pg)
                    mu = tl.zeros_like(pu)
                    sg = sg_r
                    zg = zg_r
                    su = su_r
                    zu = zu_r
                else:
                    mg = tl.zeros_like(pg)
                    mu = tl.zeros_like(pu)
                    sg = 4.0 * sg_r
                    zg = zg_r + 1.5 * sg_r
                    su = 4.0 * su_r
                    zu = zu_r + 1.5 * su_r
                lg = tl.zeros_like(pg)
                lu = tl.zeros_like(pu)

            dot_gw = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
            dot_uw = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
            for j in tl.static_range(16):
                x_j = tl.sum(x_w * (tl.arange(0, 16)[None, :] == j).to(tl.float32), axis=1)
                if slot_uses_lo:
                    qg = ((((pg >> (j * 2)) & 0x3) << 2) | ((lg >> (j * 2)) & 0x3)).to(tl.float32)
                    qu = ((((pu >> (j * 2)) & 0x3) << 2) | ((lu >> (j * 2)) & 0x3)).to(tl.float32)
                elif HAS_COLD_MID:
                    qhg = (pg >> (j * 2)) & 0x3
                    qhu = (pu >> (j * 2)) & 0x3
                    qmg = (mg >> (mid_half + j)) & 0x1
                    qmu = (mu >> (mid_half + j)) & 0x1
                    qg = ((qhg << 1) | qmg).to(tl.float32)
                    qu = ((qhu << 1) | qmu).to(tl.float32)
                elif USE_GAUSSIAN_LUT:
                    qhg = (pg >> (j * 2)) & 0x3
                    qhu = (pu >> (j * 2)) & 0x3
                    qg = tl.where(qhg == 0, 2.45, tl.where(qhg == 1, 5.85, tl.where(qhg == 2, 9.15, 12.55)))
                    qu = tl.where(qhu == 0, 2.45, tl.where(qhu == 1, 5.85, tl.where(qhu == 2, 9.15, 12.55)))
                else:
                    qg = ((pg >> (j * 2)) & 0x3).to(tl.float32)
                    qu = ((pu >> (j * 2)) & 0x3).to(tl.float32)
                dot_gw += qg * x_j[None, :]
                dot_uw += qu * x_j[None, :]
            dg = tl.sum(tl.reshape(dot_gw, (BLOCK_N, GSTEP, 4)), axis=2)
            du = tl.sum(tl.reshape(dot_uw, (BLOCK_N, GSTEP, 4)), axis=2)

            acc_g += tl.sum(dg * sg + zg * x_sum[None, :], axis=1)
            acc_u += tl.sum(du * su + zu * x_sum[None, :], axis=1)

        if HAS_OUTLIERS:
            for ko in tl.static_range(K_OUT):
                col_j = tl.load(cold_out_idx_ptr + local_slot * K_OUT + ko)
                if (col_j >= 0) and (col_j < K):
                    xk = tl.load(x_ptr + x_base + col_j).to(tl.float32)
                    wg_k = tl.load(
                        cold_out_w_ptr + local_slot * (n2 * K_OUT) + offs_n * K_OUT + ko, mask=mask_n, other=0.0
                    ).to(tl.float32)
                    wu_k = tl.load(
                        cold_out_w_ptr + local_slot * (n2 * K_OUT) + offs_u * K_OUT + ko, mask=mask_n, other=0.0
                    ).to(tl.float32)
                    acc_g += wg_k * xk
                    acc_u += wu_k * xk

        act_f32 = (acc_g * tl.sigmoid(acc_g)) * acc_u
        if USE_BF16:
            act_out = act_f32.to(tl.bfloat16)
        else:
            act_out = tl.maximum(tl.minimum(act_f32, 65000.0), -65000.0).to(tl.float16)
        tl.store(inter_out_ptr + slot_i * INTER + offs_n, act_out, mask=mask_n)

    @triton.jit
    def _cold2_m1_gemv_w2_kernel(
        act_ptr,
        expert_ids_ptr,
        scores_ptr,
        tier_map_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        cache_map_ptr,
        cache_w_ptr,
        cache_s_ptr,
        cache_z_ptr,
        stage_map_ptr,
        stage_w_ptr,
        stage_s_ptr,
        stage_z_ptr,
        cold_lo_ptr,
        cache_lo_ptr,
        stage_lo_ptr,
        cold_mid_ptr,
        cold_out_idx_ptr,
        cold_out_w_ptr,
        slot_out_ptr,
        num_e,
        top_lo_k,
        N: tl.constexpr,
        K: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
        ZERO_UNMAPPED: tl.constexpr,
        HAS_CACHE: tl.constexpr,
        HAS_STAGE: tl.constexpr,
        HAS_LO: tl.constexpr,
        HAS_COLD_MID: tl.constexpr,
        USE_GAUSSIAN_LUT: tl.constexpr,
        HAS_OUTLIERS: tl.constexpr,
        K_OUT: tl.constexpr,
    ) -> None:
        slot_i = tl.program_id(0)
        pid_n = tl.program_id(1)
        slot_uses_lo = HAS_LO and ((slot_i % TOP_K) < top_lo_k)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        eid = tl.load(expert_ids_ptr + slot_i).to(tl.int32)
        sc_v = tl.load(scores_ptr + slot_i).to(tl.float32)
        if ((eid < 0) or (eid >= num_e)) or (sc_v == 0.0):
            if ZERO_UNMAPPED:
                tl.store(slot_out_ptr + slot_i * N + offs_n, 0.0, mask=mask_n)
            return
        t_code = tl.load(tier_map_ptr + eid)
        if t_code > -2:
            if ZERO_UNMAPPED and (t_code == -1):
                tl.store(slot_out_ptr + slot_i * N + offs_n, 0.0, mask=mask_n)
            return
        local_slot = (-(t_code + 2)).to(tl.int64)

        n_groups: tl.constexpr = K // 64
        k_words2: tl.constexpr = K // 16
        k_words1: tl.constexpr = K // 32
        words_step: tl.constexpr = GSTEP * 4
        n_steps: tl.constexpr = n_groups // GSTEP

        c_slot = tl.load(cache_map_ptr + local_slot) if HAS_CACHE else -1
        use_cache = HAS_CACHE and (c_slot >= 0)
        s_slot = tl.load(stage_map_ptr + local_slot) if (HAS_STAGE and (not use_cache)) else -1
        use_stage = (HAS_STAGE and (not use_cache)) and (s_slot >= 0)
        eff_slot = c_slot.to(tl.int64) if use_cache else (s_slot.to(tl.int64) if use_stage else local_slot)
        w_base = eff_slot * (N * k_words2)
        s_base = eff_slot * (N * n_groups)
        hi_w_base = local_slot * (N * k_words2)
        hi_w1_base = local_slot * (N * k_words1)
        hi_s_base = local_slot * (N * n_groups)
        offs_w = tl.arange(0, words_step)
        offs_gs = tl.arange(0, GSTEP)
        offs_x = tl.arange(0, GSTEP * 64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        act_base = slot_i * K

        for st in range(0, n_steps):
            g0 = st * GSTEP
            a_vec = tl.load(act_ptr + act_base + g0 * 64 + offs_x).to(tl.float32)
            a_w = tl.reshape(a_vec, (words_step, 16))
            a_sum = tl.sum(tl.reshape(a_vec, (GSTEP, 64)), axis=1)

            col_w = (g0 * 4 + offs_w)[None, :]
            col_g = (g0 + offs_gs)[None, :]
            col_w1 = ((g0 * 4 + offs_w) >> 1)[None, :]
            mid_half = (((g0 * 4 + offs_w) & 1) * 16)[None, :]
            if slot_uses_lo:
                packed = tl.load(
                    cold_w_ptr + hi_w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                )
                sc = tl.load(
                    cold_s_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                zp = tl.load(
                    cold_z_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                if use_cache:
                    lo_p = tl.load(
                        cache_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                elif use_stage:
                    lo_p = tl.load(
                        stage_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                else:
                    lo_p = tl.load(
                        cold_lo_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                mp = tl.zeros_like(packed)
            else:
                if HAS_LO:
                    packed = tl.load(
                        cold_w_ptr + hi_w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sc_r = tl.load(
                        cold_s_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zp_r = tl.load(
                        cold_z_ptr + hi_s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                elif use_cache:
                    packed = tl.load(
                        cache_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sc_r = tl.load(
                        cache_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zp_r = tl.load(
                        cache_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                elif use_stage:
                    packed = tl.load(
                        stage_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sc_r = tl.load(
                        stage_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zp_r = tl.load(
                        stage_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                else:
                    packed = tl.load(
                        cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0
                    )
                    sc_r = tl.load(
                        cold_s_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                    zp_r = tl.load(
                        cold_z_ptr + s_base + offs_n[:, None] * n_groups + col_g, mask=mask_n[:, None], other=0.0
                    ).to(tl.float32)
                if HAS_COLD_MID:
                    mp = tl.load(
                        cold_mid_ptr + hi_w1_base + offs_n[:, None] * k_words1 + col_w1, mask=mask_n[:, None], other=0
                    )
                    sc = 2.0 * sc_r
                    zp = zp_r + 0.5 * sc_r
                elif USE_GAUSSIAN_LUT:
                    mp = tl.zeros_like(packed)
                    sc = sc_r
                    zp = zp_r
                else:
                    mp = tl.zeros_like(packed)
                    sc = 4.0 * sc_r
                    zp = zp_r + 1.5 * sc_r
                lo_p = tl.zeros_like(packed)

            dot_w = tl.zeros((BLOCK_N, words_step), dtype=tl.float32)
            for j in tl.static_range(16):
                a_j = tl.sum(a_w * (tl.arange(0, 16)[None, :] == j).to(tl.float32), axis=1)
                if slot_uses_lo:
                    qw = ((((packed >> (j * 2)) & 0x3) << 2) | ((lo_p >> (j * 2)) & 0x3)).to(tl.float32)
                elif HAS_COLD_MID:
                    qh = (packed >> (j * 2)) & 0x3
                    qm = (mp >> (mid_half + j)) & 0x1
                    qw = ((qh << 1) | qm).to(tl.float32)
                elif USE_GAUSSIAN_LUT:
                    qh = (packed >> (j * 2)) & 0x3
                    qw = tl.where(qh == 0, 2.45, tl.where(qh == 1, 5.85, tl.where(qh == 2, 9.15, 12.55)))
                else:
                    qw = ((packed >> (j * 2)) & 0x3).to(tl.float32)
                dot_w += qw * a_j[None, :]
            dot_g = tl.sum(tl.reshape(dot_w, (BLOCK_N, GSTEP, 4)), axis=2)

            acc += tl.sum(dot_g * sc + zp * a_sum[None, :], axis=1)

        if HAS_OUTLIERS:
            for ko in tl.static_range(K_OUT):
                col_j = tl.load(cold_out_idx_ptr + local_slot * K_OUT + ko)
                if (col_j >= 0) and (col_j < K):
                    ak = tl.load(act_ptr + act_base + col_j).to(tl.float32)
                    wk = tl.load(
                        cold_out_w_ptr + local_slot * (N * K_OUT) + offs_n * K_OUT + ko, mask=mask_n, other=0.0
                    ).to(tl.float32)
                    acc += wk * ak

        tl.store(slot_out_ptr + slot_i * N + offs_n, acc * sc_v, mask=mask_n)

    @triton.jit
    def _dedup_cold_miss_kernel(
        pred_ids_ptr,
        tier_map_ptr,
        cache_map_ptr,
        out_ids_ptr,
        num_slots,
        num_e,
        out_cap,
        MAX_SLOTS: tl.constexpr,
        HAS_CACHE: tl.constexpr,
    ) -> None:
        """1-CTA zero-sync deduplication of multi-token `ExpertFlow` cold-miss expert IDs (`CUDAGraph`-safe)."""
        offs = tl.arange(0, MAX_SLOTS)
        valid = offs < num_slots
        eids = tl.load(pred_ids_ptr + offs, mask=valid, other=-1).to(tl.int32)
        in_rng = valid & (eids >= 0) & (eids < num_e)
        t_code = tl.load(tier_map_ptr + tl.where(in_rng, eids, 0), mask=in_rng, other=-1)
        is_cold = in_rng & (t_code <= -2)
        local_s = tl.where(is_cold, -(t_code + 2), 0)
        if HAS_CACHE:
            c_slot = tl.load(cache_map_ptr + local_s, mask=is_cold, other=-1)
            is_miss = is_cold & (c_slot < 0)
        else:
            is_miss = is_cold

        clean_e = tl.where(is_miss, eids, -1)
        same = (clean_e[:, None] == clean_e[None, :]) & is_miss[:, None] & is_miss[None, :]
        earlier = offs[None, :] < offs[:, None]
        has_prev = tl.max(tl.where(same & earlier, 1, 0), axis=1) != 0
        is_first = is_miss & (~has_prev)
        # Prioritize cold misses demanded by multiple draft tokens first, tie-breaking by earlier router rank
        freq = tl.sum(same.to(tl.int32), axis=1)
        prio = tl.where(is_first, freq * (MAX_SLOTS + 1) + (MAX_SLOTS - offs), -1)
        higher = (prio[None, :] > prio[:, None]) | (
            (prio[None, :] == prio[:, None]) & (offs[None, :] < offs[:, None])
        )
        rank = tl.sum((higher & is_first[None, :]).to(tl.int32), axis=1)
        total_u = tl.sum(is_first.to(tl.int32), axis=0)

        tl.store(out_ids_ptr + rank, eids, mask=is_first & (rank < out_cap))
        tl.store(out_ids_ptr + offs, -1, mask=(offs >= total_u) & (offs < out_cap))

    @triton.jit
    def _det_slot_sum_kernel(
        slot_ptr,  # [M * TOP_K, N] float32
        out_ptr,  # [M, N] out_dtype
        N: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16: tl.constexpr,
    ) -> None:
        """Batch-invariant sequential `0..TOP_K-1` slot reduction (`0.0` ULP drift between `M=1` and `M>1`)."""
        m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        base = m * TOP_K
        for k in tl.static_range(TOP_K):
            acc += tl.load(slot_ptr + (base + k) * N + offs, mask=mask, other=0.0).to(tl.float32)
        out_v = acc.to(tl.bfloat16) if USE_BF16 else acc.to(tl.float16)
        tl.store(out_ptr + m * N + offs, out_v, mask=mask)

    @triton.jit
    def _prefetch_cold2_tensor_kernel(
        pred_ids_ptr,
        tier_map_ptr,
        cache_map_ptr,
        src_ptr,
        dst_ptr,
        stage_map_ptr,
        num_e,
        ELEMS: tl.constexpr,
        BLOCK: tl.constexpr,
        WRITE_MAP: tl.constexpr,
        HAS_CACHE: tl.constexpr,
    ) -> None:
        """Cache-miss-only GPU-driven 128B PCIe UVA -> HBM ping-pong stage copy (`0` CPU sync, `CUDAGraph`-safe)."""
        slot_i = tl.program_id(0)
        pid = tl.program_id(1)
        eid = tl.load(pred_ids_ptr + slot_i).to(tl.int32)
        if eid < 0 or eid >= num_e:
            return
        t_code = tl.load(tier_map_ptr + eid)
        if t_code > -2:
            return
        local_slot = -(t_code + 2)
        if HAS_CACHE:
            if tl.load(cache_map_ptr + local_slot) >= 0:
                return
        if WRITE_MAP and pid == 0:
            tl.store(stage_map_ptr + local_slot, slot_i)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < ELEMS
        vals = tl.load(src_ptr + local_slot * ELEMS + offs, mask=mask, other=0)
        tl.store(dst_ptr + slot_i * ELEMS + offs, vals, mask=mask)


class CudaPingPongColdPrefetcher:
    """Zero-CPU-sync `l -> l+1` GPU-driven PCIe UVA -> HBM ping-pong prefetcher (`~16 MB` VRAM, `CUDAGraph`-safe)."""

    def __init__(
        self,
        device: Any,
        *,
        top_m: int,
        max_cold: int,
        hidden_dim: int,
        inter_dim: int,
        scale_dtype: Any,
    ) -> None:
        self.device = torch.device(device)
        self.top_m = int(top_m)
        self.stream = torch.cuda.Stream(device=self.device)
        self.fork_ev = torch.cuda.Event(enable_timing=False)
        self.done_ev = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        self.stage_map = [torch.full((max_cold,), -1, device=self.device, dtype=torch.int32) for _ in range(2)]
        self.dedup_ids = [torch.full((top_m,), -1, device=self.device, dtype=torch.int32) for _ in range(2)]
        self.w13 = [
            torch.empty((top_m, 2 * inter_dim, hidden_dim // 16), device=self.device, dtype=torch.int32)
            for _ in range(2)
        ]
        self.s13 = [
            torch.empty((top_m, 2 * inter_dim, hidden_dim // 64), device=self.device, dtype=scale_dtype)
            for _ in range(2)
        ]
        self.z13 = [
            torch.empty((top_m, 2 * inter_dim, hidden_dim // 64), device=self.device, dtype=scale_dtype)
            for _ in range(2)
        ]
        self.w2 = [
            torch.empty((top_m, hidden_dim, inter_dim // 16), device=self.device, dtype=torch.int32) for _ in range(2)
        ]
        self.s2 = [
            torch.empty((top_m, hidden_dim, inter_dim // 64), device=self.device, dtype=scale_dtype) for _ in range(2)
        ]
        self.z2 = [
            torch.empty((top_m, hidden_dim, inter_dim // 64), device=self.device, dtype=scale_dtype) for _ in range(2)
        ]

    def prefetch_batch(
        self,
        pred_ids_2d: Any,
        bank: Cuda2Plus2LayerBank,
        parity: int,
        *,
        max_copy: int | None = None,
    ) -> None:
        """Multi-token `ExpertFlow` `l -> l+1` deduplicated cold-miss prefetch (`M=1..12`, `0` CPU sync)."""
        if not (HAS_TRITON and bank.has_cold and bank.cold_w13 is not None):
            return
        raw_top_lo_pf = getattr(bank, "top_lo_k", None)
        if bank.has_nested_lo and raw_top_lo_pf is not None and int(raw_top_lo_pf) <= 0:
            return
        if (
            bank.has_nested_lo
            and raw_top_lo_pf is not None
            and pred_ids_2d.ndim == 2
            and int(raw_top_lo_pf) < int(pred_ids_2d.shape[1])
        ):
            pred_ids_2d = pred_ids_2d[:, : int(raw_top_lo_pf)].contiguous()
        eff_cap = self.top_m if max_copy is None else max(1, min(self.top_m, int(max_copy)))
        flat = pred_ids_2d.reshape(-1)
        n_slots = int(flat.shape[0])
        if n_slots <= eff_cap and pred_ids_2d.ndim == 1:
            self.prefetch(flat[:eff_cap], bank, parity)
            return
        p = parity & 1
        num_e = int(bank.tier_map.shape[0])
        max_pow2 = 32 if n_slots <= 32 else (64 if n_slots <= 64 else (128 if n_slots <= 128 else 256))
        has_c = bank.cache_map is not None
        cm_p = bank.cache_map if has_c else bank.tier_map
        main_s = torch.cuda.current_stream(self.device)
        self.fork_ev.record(main_s)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.fork_ev)
            self.stage_map[p].fill_(-1)
            _dedup_cold_miss_kernel[(1,)](
                flat,
                bank.tier_map,
                cm_p,
                self.dedup_ids[p],
                n_slots,
                num_e,
                eff_cap,
                MAX_SLOTS=max_pow2,
                HAS_CACHE=has_c,
                num_warps=4,
            )
            use_nested = bool(bank.has_nested_lo and (not bank.skip_lo_plane) and bank.cold_lo_w13 is not None)
            if use_nested:
                pairs: tuple[tuple[Any, Any, bool], ...] = (
                    (bank.cold_lo_w13, self.w13[p], True),
                    (bank.cold_lo_w2, self.w2[p], False),
                )
            else:
                pairs = (
                    (bank.cold_w13, self.w13[p], True),
                    (bank.cold_s13, self.s13[p], False),
                    (bank.cold_z13, self.z13[p], False),
                    (bank.cold_w2, self.w2[p], False),
                    (bank.cold_s2, self.s2[p], False),
                    (bank.cold_z2, self.z2[p], False),
                )
            for src_t, dst_t, w_map in pairs:
                elems = int(src_t[0].numel())
                blk = 1024
                _prefetch_cold2_tensor_kernel[(eff_cap, triton.cdiv(elems, blk))](
                    self.dedup_ids[p],
                    bank.tier_map,
                    cm_p,
                    src_t,
                    dst_t,
                    self.stage_map[p],
                    num_e,
                    ELEMS=elems,
                    BLOCK=blk,
                    WRITE_MAP=w_map,
                    HAS_CACHE=has_c,
                    num_warps=4,
                )
            self.done_ev[p].record(self.stream)

    def prefetch(self, pred_ids_1d: Any, bank: Cuda2Plus2LayerBank, parity: int) -> None:
        """Enqueue GPU-driven PCIe UVA -> HBM copy of predicted cold experts for layer `l+1` on `self.stream`."""
        if not (HAS_TRITON and bank.has_cold and bank.cold_w13 is not None):
            return
        raw_top_lo_pf1 = getattr(bank, "top_lo_k", None)
        if bank.has_nested_lo and raw_top_lo_pf1 is not None:
            if int(raw_top_lo_pf1) <= 0:
                return
            if int(raw_top_lo_pf1) < int(pred_ids_1d.shape[0]):
                pred_ids_1d = pred_ids_1d[: int(raw_top_lo_pf1)]
        p = parity & 1
        num_e = int(bank.tier_map.shape[0])
        m = min(self.top_m, int(pred_ids_1d.shape[0]))
        main_s = torch.cuda.current_stream(self.device)
        self.fork_ev.record(main_s)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.fork_ev)
            self.stage_map[p].fill_(-1)
            use_nested = bool(bank.has_nested_lo and (not bank.skip_lo_plane) and bank.cold_lo_w13 is not None)
            if use_nested:
                pairs: tuple[tuple[Any, Any, bool], ...] = (
                    (bank.cold_lo_w13, self.w13[p], True),
                    (bank.cold_lo_w2, self.w2[p], False),
                )
            else:
                pairs = (
                    (bank.cold_w13, self.w13[p], True),
                    (bank.cold_s13, self.s13[p], False),
                    (bank.cold_z13, self.z13[p], False),
                    (bank.cold_w2, self.w2[p], False),
                    (bank.cold_s2, self.s2[p], False),
                    (bank.cold_z2, self.z2[p], False),
                )
            has_c = bank.cache_map is not None
            cm_p = bank.cache_map if has_c else bank.tier_map
            for src_t, dst_t, w_map in pairs:
                elems = int(src_t[0].numel())
                blk = 1024
                _prefetch_cold2_tensor_kernel[(m, triton.cdiv(elems, blk))](
                    pred_ids_1d,
                    bank.tier_map,
                    cm_p,
                    src_t,
                    dst_t,
                    self.stage_map[p],
                    num_e,
                    ELEMS=elems,
                    BLOCK=blk,
                    WRITE_MAP=w_map,
                    HAS_CACHE=has_c,
                    num_warps=4,
                )
            self.done_ev[p].record(self.stream)

    def wait_and_get(self, parity: int) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        """Sync compute stream with completed ping-pong stage `parity` and return `(map, w13..z2)`."""
        p = parity & 1
        torch.cuda.current_stream(self.device).wait_event(self.done_ev[p])
        return (self.stage_map[p], self.w13[p], self.s13[p], self.z13[p], self.w2[p], self.s2[p], self.z2[p])


_CUDA_BUCKET_PER_SLOT: dict[int, bool] = {1: True}


_CUDA_USE_MONOMOE: bool = True
_CUDA_USE_SMEM_MONOMOE: bool = False
_MOE_DETERMINISTIC_FP32: bool = False


def set_moe_deterministic_fp32(enabled: bool = True) -> bool:
    """Force per-slot FP32 MoE GEMV across `M=1..16` (disables BF16 Tensor-Core `MonoMoE` / `dedup_tc`)."""
    global _MOE_DETERMINISTIC_FP32
    prev = _MOE_DETERMINISTIC_FP32
    _MOE_DETERMINISTIC_FP32 = bool(enabled)
    return prev != _MOE_DETERMINISTIC_FP32


def set_cuda_monomoe_enabled(enabled: bool) -> None:
    """Enable or disable `MonoMoE` swap-AB weight-major MixMoE kernel (for A/B ablation benchmarking)."""
    global _CUDA_USE_MONOMOE
    _CUDA_USE_MONOMOE = bool(enabled)


def set_cuda_smem_monomoe_enabled(enabled: bool) -> None:
    """Enable or disable single-launch persistent SMEM `MonoMoE` (`W13+SwiGLU+W2`) kernel."""
    global _CUDA_USE_SMEM_MONOMOE
    _CUDA_USE_SMEM_MONOMOE = bool(enabled)


def set_cuda_bucket_per_slot(m_tok: int, use_per_slot: bool) -> bool:
    """Pin `per-slot` vs `dedup` CUDA 2+2 MoE kernel for speculative bucket `m_tok`."""
    m = int(m_tok)
    val = True if m <= 1 else bool(use_per_slot)
    prev = _CUDA_BUCKET_PER_SLOT.get(m)
    _CUDA_BUCKET_PER_SLOT[m] = val
    return prev != val


def select_moe_bucket_kernel_deterministic(
    m_bucket: int,
    num_experts: int,
    top_k: int,
    inter_dim: int,
    sm_major: int,
) -> str:
    """Deterministic architecture-aware CUDA MoE kernel selector (eliminates wall-clock startup timing races)."""
    m = int(m_bucket)
    if m <= 1:
        return "per_slot_gemv"
    if m > 16:
        return "grouped_gemm"
    n_exp = max(1, int(num_experts))
    tk = max(1, int(top_k))
    inter = int(inter_dim)
    sm = int(sm_major)
    if sm < 8 or inter < 64:
        return "per_slot_gemv" if m <= 4 else "dedup_tc"
    if m in (2, 3) and (m * tk) < 16 and n_exp >= 256:
        return "per_slot_gemv"
    return "monomoe_tc" if _CUDA_USE_MONOMOE else "dedup_tc"


class CudaTwoStreamMoERunner:
    """CUDA-Graph-capturable 2-stream `Hot-4bit Tensor-Core || Cold-2bit 128B-UVA` Zero-Permutation runner."""

    def __init__(self, device: Any = "cuda", max_slots: int = 160, deterministic: bool = False) -> None:
        self.device = torch.device(device)
        self.max_slots = max_slots
        self.deterministic = deterministic
        self.per_slot_m_buckets: set[int] = {1}
        self.cold_stream = (
            torch.cuda.Stream(device=self.device)
            if (HAS_TORCH and torch.cuda.is_available() and self.device.type == "cuda")
            else None
        )
        self.fork_ev = torch.cuda.Event(enable_timing=False) if self.cold_stream is not None else None
        self.join_ev = torch.cuda.Event(enable_timing=False) if self.cold_stream is not None else None

        if HAS_TORCH and self.device.type == "cuda":
            self.hot_u_slot = torch.empty((max_slots,), device=self.device, dtype=torch.int32)
            self.hot_tmask = torch.empty((max_slots,), device=self.device, dtype=torch.int32)
            self.hot_uslots = torch.empty((max_slots * 16,), device=self.device, dtype=torch.int32)
            self.hot_uscores = torch.empty((max_slots * 16,), device=self.device, dtype=torch.float32)

            self.cold_u_slot = torch.empty((max_slots,), device=self.device, dtype=torch.int32)
            self.cold_tmask = torch.empty((max_slots,), device=self.device, dtype=torch.int32)
            self.cold_uslots = torch.empty((max_slots * 16,), device=self.device, dtype=torch.int32)
            self.cold_uscores = torch.empty((max_slots * 16,), device=self.device, dtype=torch.float32)
            self._scratch_inter: Any = None
            self._scratch_hot_out: Any = None
            self._scratch_cold_out: Any = None
            self._scratch_slot_out: Any = None
            self._scratch_smem_out: Any = None
            self.stager: ColdBankStager | None = ColdBankStager(self.device)
        else:
            self._scratch_smem_out = None
            self.stager = None
        self.last_kernel_kind: str = ""

    def forward(
        self,
        x: Any,
        expert_ids: Any,
        scores: Any,
        bank: Cuda2Plus2LayerBank,
        *,
        deterministic: bool | None = None,
        two_stream_overlap: bool = True,
        block_n: int = 32,
        skip_cold: bool = False,
        stage_override: tuple[Any, ...] | None = None,
        force_per_slot: bool | None = None,
        force_smem: bool | None = None,
        return_slots: bool = False,
    ) -> Any:
        if not (HAS_TORCH and HAS_TRITON and x.is_cuda):
            self.last_kernel_kind = "cpu_ref"
            return reference_2plus2_moe_pytorch(x, expert_ids, scores, bank, return_slots=return_slots)

        use_det = (self.deterministic or _MOE_DETERMINISTIC_FP32) if deterministic is None else bool(deterministic)
        is_v2_bank = bool(
            getattr(bank, "is_v2", False)
            or getattr(bank, "has_cold_mid", False)
            or getattr(bank, "use_gaussian_lut", False)
            or getattr(bank, "has_outliers", False)
        )
        m_tok, k_dim = x.shape
        if m_tok > 16:
            # Prefill: expert-grouped GEMM reads each expert once per chunk (supports both v1 and v2 2+1+1+outliers).
            if not bool(torch.any(bank.tier_map == -999).item()):
                from zeromoe.kernels.cuda_grouped_moe import grouped_moe_prefill

                staged = self.stager.get(bank) if self.stager is not None else None
                self.last_kernel_kind = "grouped_gemm"
                return grouped_moe_prefill(x, expert_ids, scores, bank, cold_override=staged)
            # SSD-tier experts present: fall back to 16-token Tensor-Core micro-batches
            outs = [
                self.forward(
                    x[s : s + 16],
                    expert_ids[s : s + 16],
                    scores[s : s + 16],
                    bank,
                    deterministic=use_det,
                    two_stream_overlap=two_stream_overlap,
                    block_n=block_n,
                )
                for s in range(0, m_tok, 16)
            ]
            return torch.cat(outs, dim=0)

        deterministic = use_det
        top_k = expert_ids.shape[1]
        num_slots = m_tok * top_k
        max_pow2 = 1 << max(4, (num_slots - 1).bit_length())
        if num_slots > self.max_slots and HAS_TORCH and self.device.type == "cuda":
            self.max_slots = max_pow2
            self.hot_u_slot = torch.empty((self.max_slots,), device=self.device, dtype=torch.int32)
            self.hot_tmask = torch.empty((self.max_slots,), device=self.device, dtype=torch.int32)
            self.hot_uslots = torch.empty((self.max_slots * 16,), device=self.device, dtype=torch.int32)
            self.hot_uscores = torch.empty((self.max_slots * 16,), device=self.device, dtype=torch.float32)
            self.cold_u_slot = torch.empty((self.max_slots,), device=self.device, dtype=torch.int32)
            self.cold_tmask = torch.empty((self.max_slots,), device=self.device, dtype=torch.int32)
            self.cold_uslots = torch.empty((self.max_slots * 16,), device=self.device, dtype=torch.int32)
            self.cold_uscores = torch.empty((self.max_slots * 16,), device=self.device, dtype=torch.float32)
        u_max = min(num_slots, self.max_slots)
        inter = bank.inter_dim
        num_e = bank.tier_map.shape[0]
        gstep_13_m1 = _select_cold_gstep(k_dim // 64)
        gstep_2_m1 = _select_cold_gstep(inter // 64)
        gstep_13 = min(4, gstep_13_m1)
        gstep_2 = min(4, gstep_2_m1)
        if deterministic or (bank.cold_w13 is not None and not hasattr(bank.cold_w13, "_zmoe_host")):
            gstep_13_m1 = _select_hot_gstep(k_dim // 64)
            gstep_2_m1 = _select_hot_gstep(inter // 64)
            gstep_13 = gstep_13_m1
            gstep_2 = gstep_2_m1

        run_hot = bank.has_hot
        run_cold = bank.has_cold and (not skip_cold)
        if not run_hot and not run_cold:
            if return_slots:
                return torch.zeros((num_slots, k_dim), device=x.device, dtype=torch.float32)
            return torch.zeros((m_tok, k_dim), device=x.device, dtype=x.dtype)

        use_bf16 = x.dtype == torch.bfloat16
        raw_top_lo = getattr(bank, "top_lo_k", None)
        eff_top_lo = top_k if raw_top_lo is None else max(0, min(top_k, int(raw_top_lo)))
        use_nested = bool(
            bank.has_nested_lo and (not bank.skip_lo_plane) and bank.cold_lo_w13 is not None and eff_top_lo > 0
        )
        if use_nested and eff_top_lo < top_k:
            sc_sorted, ord_idx = torch.sort(scores, dim=-1, descending=True, stable=True)
            expert_ids = torch.gather(expert_ids, -1, ord_idx)
            scores = sc_sorted
        e_flat = expert_ids.to(torch.int32).contiguous().view(-1)
        sc_flat = scores.contiguous().view(-1)

        if (
            self._scratch_inter is None
            or self._scratch_inter.shape[0] < num_slots
            or self._scratch_inter.shape[1] != inter
            or self._scratch_inter.dtype != x.dtype
        ):
            self._scratch_inter = torch.empty((max(num_slots, self.max_slots), inter), device=x.device, dtype=x.dtype)
        inter_buf = self._scratch_inter[:num_slots]

        is_hbm_resident = (
            (run_hot or run_cold)
            and (not use_nested)
            and (not hasattr(bank.cold_w13, "_zmoe_host"))
            and (bank.cache_map is None or bank.skip_lo_plane)
            and (stage_override is None or bank.skip_lo_plane)
        )
        is_mix_hbm = run_hot and run_cold and is_hbm_resident
        has_v2_features = is_v2_bank
        v2_has_cold_mid = bool(
            getattr(bank, "has_cold_mid", False)
            and getattr(bank, "cold_mid_w13", None) is not None
            and getattr(bank, "cold_mid_w2", None) is not None
        )
        v2_use_gaussian_lut = bool(getattr(bank, "use_gaussian_lut", False)) and (not v2_has_cold_mid)
        v2_has_outliers = bool(getattr(bank, "has_outliers", False)) and int(getattr(bank, "max_outliers", 0)) > 0
        v2_k_out = max(1, int(getattr(bank, "max_outliers", 0))) if v2_has_outliers else 1
        v2_has_hot_out13 = v2_has_outliers and (
            getattr(bank, "hot_w13_out_idx", None) is not None and getattr(bank, "hot_w13_out_w", None) is not None
        )
        v2_has_cold_out13 = v2_has_outliers and (
            getattr(bank, "cold_w13_out_idx", None) is not None and getattr(bank, "cold_w13_out_w", None) is not None
        )
        v2_has_hot_out2 = v2_has_outliers and (
            getattr(bank, "hot_w2_out_idx", None) is not None and getattr(bank, "hot_w2_out_w", None) is not None
        )
        v2_has_cold_out2 = v2_has_outliers and (
            getattr(bank, "cold_w2_out_idx", None) is not None and getattr(bank, "cold_w2_out_w", None) is not None
        )

        v2_hw13 = bank.hot_w13 if bank.hot_w13 is not None else bank.cold_w13
        v2_hs13 = bank.hot_s13 if bank.hot_s13 is not None else bank.cold_s13
        v2_hz13 = bank.hot_z13 if bank.hot_z13 is not None else bank.cold_z13
        v2_hw2 = bank.hot_w2 if bank.hot_w2 is not None else bank.cold_w2
        v2_hs2 = bank.hot_s2 if bank.hot_s2 is not None else bank.cold_s2
        v2_hz2 = bank.hot_z2 if bank.hot_z2 is not None else bank.cold_z2
        v2_cw13 = bank.cold_w13 if bank.cold_w13 is not None else v2_hw13
        v2_cs13 = bank.cold_s13 if bank.cold_s13 is not None else v2_hs13
        v2_cz13 = bank.cold_z13 if bank.cold_z13 is not None else v2_hz13
        v2_cw2 = bank.cold_w2 if bank.cold_w2 is not None else v2_hw2
        v2_cs2 = bank.cold_s2 if bank.cold_s2 is not None else v2_hs2
        v2_cz2 = bank.cold_z2 if bank.cold_z2 is not None else v2_hz2
        v2_cmid13 = bank.cold_mid_w13 if v2_has_cold_mid else v2_cw13
        v2_cmid2 = bank.cold_mid_w2 if v2_has_cold_mid else v2_cw2
        v2_hw13_oi = bank.hot_w13_out_idx if v2_has_hot_out13 else v2_hw13
        v2_hw13_ow = bank.hot_w13_out_w if v2_has_hot_out13 else v2_hs13
        v2_hw2_oi = bank.hot_w2_out_idx if v2_has_hot_out2 else v2_hw2
        v2_hw2_ow = bank.hot_w2_out_w if v2_has_hot_out2 else v2_hs2
        v2_cw13_oi = bank.cold_w13_out_idx if v2_has_cold_out13 else v2_hw13_oi
        v2_cw13_ow = bank.cold_w13_out_w if v2_has_cold_out13 else v2_hw13_ow
        v2_cw2_oi = bank.cold_w2_out_idx if v2_has_cold_out2 else v2_hw2_oi
        v2_cw2_ow = bank.cold_w2_out_w if v2_has_cold_out2 else v2_hw2_ow

        smem_dims_ok = (
            _CUDA_USE_MONOMOE
            and (run_hot or run_cold)
            and (not use_nested)
            and 1 <= m_tok <= 16
            and 64 <= inter <= 1024
            and (inter % 64) == 0
            and k_dim >= 64
            and (k_dim % 64) == 0
        )
        # Persistent single-CTA SMEM MonoMoE is opt-in (`force_smem=True` or `set_cuda_smem_monomoe_enabled(True)`);
        # default decode routes to high-occupancy per-slot GEMV (`M=1`/det/UVA) and `_mix_hbm_tc` (`M>=2`).
        use_smem_monomoe = smem_dims_ok and (
            bool(force_smem)
            or (
                _CUDA_USE_SMEM_MONOMOE
                and is_hbm_resident
                and (not deterministic)
                and (force_smem is None)
                and (force_per_slot is not True)
            )
        )
        if use_smem_monomoe:
            write_slots = bool(return_slots or deterministic)
            if write_slots:
                if (
                    self._scratch_slot_out is None
                    or self._scratch_slot_out.shape[0] < num_slots
                    or self._scratch_slot_out.shape[1] != k_dim
                ):
                    self._scratch_slot_out = torch.empty(
                        (max(num_slots, self.max_slots), k_dim), device=x.device, dtype=torch.float32
                    )
                smem_out = self._scratch_slot_out[:num_slots]
            else:
                if self._scratch_smem_out is None or self._scratch_smem_out.shape[1] != k_dim:
                    self._scratch_smem_out = torch.empty((16, k_dim), device=x.device, dtype=torch.float32)
                smem_out = self._scratch_smem_out[:m_tok]
            smem_out.zero_()

            _build_mix_hbm_bitmask_kernel[(1,)](
                e_flat,
                sc_flat,
                bank.tier_map,
                self.hot_u_slot,
                self.hot_tmask,
                self.hot_uslots,
                self.hot_uscores,
                num_slots,
                m_tok,
                num_e,
                u_max,
                top_k,
                MAX_SLOTS=max_pow2,
                ALLOW_HOT=run_hot,
                ALLOW_COLD=run_cold,
            )

            n_inter_groups = inter // 64
            n_inter_groups_pad = 1 << max(0, (n_inter_groups - 1).bit_length())
            has_cold_mid = bool(
                getattr(bank, "has_cold_mid", False)
                and getattr(bank, "cold_mid_w13", None) is not None
                and getattr(bank, "cold_mid_w2", None) is not None
            )
            use_gaussian_lut = bool(getattr(bank, "use_gaussian_lut", False)) and (not has_cold_mid)
            has_outliers = bool(getattr(bank, "has_outliers", False)) and int(getattr(bank, "max_outliers", 0)) > 0
            k_out = max(1, int(getattr(bank, "max_outliers", 0))) if has_outliers else 1
            k_out_pad = 1 << max(0, (k_out - 1).bit_length())
            has_hot_out_13 = has_outliers and (
                (getattr(bank, "hot_w13_out_idx", None) is not None)
                and (getattr(bank, "hot_w13_out_w", None) is not None)
            )
            has_cold_out_13 = has_outliers and (
                (getattr(bank, "cold_w13_out_idx", None) is not None)
                and (getattr(bank, "cold_w13_out_w", None) is not None)
            )
            has_hot_out_2 = has_outliers and (
                (getattr(bank, "hot_w2_out_idx", None) is not None)
                and (getattr(bank, "hot_w2_out_w", None) is not None)
            )
            has_cold_out_2 = has_outliers and (
                (getattr(bank, "cold_w2_out_idx", None) is not None)
                and (getattr(bank, "cold_w2_out_w", None) is not None)
            )

            hw13 = bank.hot_w13 if bank.hot_w13 is not None else bank.cold_w13
            hs13 = bank.hot_s13 if bank.hot_s13 is not None else bank.cold_s13
            hz13 = bank.hot_z13 if bank.hot_z13 is not None else bank.cold_z13
            hw2 = bank.hot_w2 if bank.hot_w2 is not None else bank.cold_w2
            hs2 = bank.hot_s2 if bank.hot_s2 is not None else bank.cold_s2
            hz2 = bank.hot_z2 if bank.hot_z2 is not None else bank.cold_z2
            cw13 = bank.cold_w13 if bank.cold_w13 is not None else hw13
            cs13 = bank.cold_s13 if bank.cold_s13 is not None else hs13
            cz13 = bank.cold_z13 if bank.cold_z13 is not None else hz13
            cw2 = bank.cold_w2 if bank.cold_w2 is not None else hw2
            cs2 = bank.cold_s2 if bank.cold_s2 is not None else hs2
            cz2 = bank.cold_z2 if bank.cold_z2 is not None else hz2
            cmid13 = bank.cold_mid_w13 if has_cold_mid else cw13
            cmid2 = bank.cold_mid_w2 if has_cold_mid else cw2

            hw13_oi = bank.hot_w13_out_idx if has_hot_out_13 else hw13
            hw13_ow = bank.hot_w13_out_w if has_hot_out_13 else hs13
            hw2_oi = bank.hot_w2_out_idx if has_hot_out_2 else hw2
            hw2_ow = bank.hot_w2_out_w if has_hot_out_2 else hs2
            cw13_oi = bank.cold_w13_out_idx if has_cold_out_13 else hw13_oi
            cw13_ow = bank.cold_w13_out_w if has_cold_out_13 else hw13_ow
            cw2_oi = bank.cold_w2_out_idx if has_cold_out_2 else hw2_oi
            cw2_ow = bank.cold_w2_out_w if has_cold_out_2 else hw2_ow

            _monomoe_fused_smem_kernel[(u_max,)](
                x,
                self.hot_u_slot,
                self.hot_tmask,
                self.hot_uslots,
                self.hot_uscores,
                hw13,
                hs13,
                hz13,
                hw2,
                hs2,
                hz2,
                cw13,
                cs13,
                cz13,
                cmid13,
                cw2,
                cs2,
                cz2,
                cmid2,
                hw13_oi,
                hw13_ow,
                hw2_oi,
                hw2_ow,
                cw13_oi,
                cw13_ow,
                cw2_oi,
                cw2_ow,
                smem_out,
                m_tok,
                INTER=inter,
                K=k_dim,
                N_INTER_GROUPS=n_inter_groups,
                N_INTER_GROUPS_PAD=n_inter_groups_pad,
                BLOCK_N2=64 if k_dim >= 64 else 32,
                K_OUT=k_out,
                K_OUT_PAD=k_out_pad,
                HAS_COLD_MID=has_cold_mid,
                USE_GAUSSIAN_LUT=use_gaussian_lut,
                HAS_HOT_OUT_13=has_hot_out_13,
                HAS_COLD_OUT_13=has_cold_out_13,
                HAS_HOT_OUT_2=has_hot_out_2,
                HAS_COLD_OUT_2=has_cold_out_2,
                WRITE_SLOTS=write_slots,
                USE_BF16=use_bf16,
                num_warps=8,
                num_stages=2,
            )
            self.last_kernel_kind = "monomoe_smem"
            if return_slots:
                return smem_out
            if write_slots:
                return smem_out.view(m_tok, top_k, k_dim).sum(dim=1).to(x.dtype)
            return smem_out.to(x.dtype)

        can_monomoe = _CUDA_USE_MONOMOE and is_mix_hbm and (not has_v2_features) and inter >= 64 and k_dim >= 64

        # Per-Slot Warp-Coalesced GEMV Fast Path (`M=1`, deterministic `M=1..16`, v2 UVA offload, or `top_lo_k`):
        if deterministic and force_per_slot is None:
            use_per_slot = True
        elif m_tok == 1 or (use_nested and eff_top_lo < top_k) or (has_v2_features and (not is_hbm_resident)):
            use_per_slot = True
        elif force_per_slot is not None:
            use_per_slot = bool(force_per_slot)
        elif m_tok in self.per_slot_m_buckets or m_tok in _CUDA_BUCKET_PER_SLOT:
            use_per_slot = m_tok in self.per_slot_m_buckets or _CUDA_BUCKET_PER_SLOT.get(m_tok, False)
        else:
            sm_maj = (
                int(torch.cuda.get_device_capability(x.device)[0])
                if (x.is_cuda and torch.cuda.is_available())
                else 8
            )
            use_per_slot = (
                select_moe_bucket_kernel_deterministic(m_tok, num_e, top_k, inter, sm_maj) == "per_slot_gemv"
            )
        if use_per_slot and (deterministic or num_slots <= self.max_slots):
            if (
                self._scratch_slot_out is None
                or self._scratch_slot_out.shape[0] < num_slots
                or self._scratch_slot_out.shape[1] != k_dim
            ):
                self._scratch_slot_out = torch.empty(
                    (max(num_slots, self.max_slots), k_dim), device=x.device, dtype=torch.float32
                )
            m1_slot_out = self._scratch_slot_out[:num_slots]
            if not (run_hot and run_cold):
                m1_slot_out.zero_()

            hot_gs13 = _select_hot_gstep(k_dim // 64)
            hot_gs2 = _select_hot_gstep(inter // 64)
            m1_bn = 16 if inter >= 512 else 8
            m1_bn_w2 = 16 if k_dim >= 512 else 8

            use_2s_m1 = two_stream_overlap and run_hot and run_cold and (self.cold_stream is not None)
            main_s = torch.cuda.current_stream(x.device)

            if bank.skip_lo_plane:
                has_cache_m1 = False
                has_stage_m1 = False
            elif use_nested:
                has_cache_m1 = (bank.cache_map is not None) and (bank.cache_lo_w13 is not None)
                has_stage_m1 = stage_override is not None
            else:
                has_cache_m1 = (bank.cache_map is not None) and (bank.cache_w13 is not None)
                has_stage_m1 = stage_override is not None

            cm_m1 = bank.cache_map if has_cache_m1 else bank.tier_map
            cw13_m1 = bank.cache_w13 if (has_cache_m1 and not use_nested) else bank.cold_w13
            cs13_m1 = bank.cache_s13 if (has_cache_m1 and not use_nested) else bank.cold_s13
            cz13_m1 = bank.cache_z13 if (has_cache_m1 and not use_nested) else bank.cold_z13
            cw2_m1 = bank.cache_w2 if (has_cache_m1 and not use_nested) else bank.cold_w2
            cs2_m1 = bank.cache_s2 if (has_cache_m1 and not use_nested) else bank.cold_s2
            cz2_m1 = bank.cache_z2 if (has_cache_m1 and not use_nested) else bank.cold_z2

            if has_stage_m1 and stage_override is not None:
                sm_m1, sw13_m1, ss13_m1, sz13_m1, sw2_m1, ss2_m1, sz2_m1 = stage_override
            else:
                sm_m1 = bank.tier_map
                sw13_m1, ss13_m1, sz13_m1 = bank.cold_w13, bank.cold_s13, bank.cold_z13
                sw2_m1, ss2_m1, sz2_m1 = bank.cold_w2, bank.cold_s2, bank.cold_z2

            clo13_m1 = bank.cold_lo_w13 if use_nested else bank.cold_w13
            clo2_m1 = bank.cold_lo_w2 if use_nested else bank.cold_w2
            c_lo13_m1 = bank.cache_lo_w13 if (use_nested and has_cache_m1) else clo13_m1
            c_lo2_m1 = bank.cache_lo_w2 if (use_nested and has_cache_m1) else clo2_m1
            s_lo13_m1 = sw13_m1 if (use_nested and has_stage_m1) else clo13_m1
            s_lo2_m1 = sw2_m1 if (use_nested and has_stage_m1) else clo2_m1

            def _launch_m1_cold(zero_unmapped: bool) -> None:
                _cold2_m1_gemv_w13_swiglu_kernel[(num_slots, triton.cdiv(inter, m1_bn))](
                    x,
                    e_flat,
                    sc_flat,
                    bank.tier_map,
                    bank.cold_w13,
                    bank.cold_s13,
                    bank.cold_z13,
                    cm_m1,
                    cw13_m1,
                    cs13_m1,
                    cz13_m1,
                    sm_m1,
                    sw13_m1,
                    ss13_m1,
                    sz13_m1,
                    clo13_m1,
                    c_lo13_m1,
                    s_lo13_m1,
                    v2_cmid13,
                    v2_cw13_oi,
                    v2_cw13_ow,
                    inter_buf,
                    num_e,
                    eff_top_lo,
                    INTER=inter,
                    K=k_dim,
                    TOP_K=top_k,
                    BLOCK_N=m1_bn,
                    GSTEP=gstep_13_m1,
                    USE_BF16=use_bf16,
                    HAS_CACHE=has_cache_m1,
                    HAS_STAGE=has_stage_m1,
                    HAS_LO=use_nested,
                    HAS_COLD_MID=v2_has_cold_mid,
                    USE_GAUSSIAN_LUT=v2_use_gaussian_lut,
                    HAS_OUTLIERS=v2_has_cold_out13,
                    K_OUT=v2_k_out,
                )
                _cold2_m1_gemv_w2_kernel[(num_slots, triton.cdiv(k_dim, m1_bn_w2))](
                    inter_buf,
                    e_flat,
                    sc_flat,
                    bank.tier_map,
                    bank.cold_w2,
                    bank.cold_s2,
                    bank.cold_z2,
                    cm_m1,
                    cw2_m1,
                    cs2_m1,
                    cz2_m1,
                    sm_m1,
                    sw2_m1,
                    ss2_m1,
                    sz2_m1,
                    clo2_m1,
                    c_lo2_m1,
                    s_lo2_m1,
                    v2_cmid2,
                    v2_cw2_oi,
                    v2_cw2_ow,
                    m1_slot_out,
                    num_e,
                    eff_top_lo,
                    N=k_dim,
                    K=inter,
                    TOP_K=top_k,
                    BLOCK_N=m1_bn_w2,
                    GSTEP=gstep_2_m1,
                    ZERO_UNMAPPED=zero_unmapped,
                    HAS_CACHE=has_cache_m1,
                    HAS_STAGE=has_stage_m1,
                    HAS_LO=use_nested,
                    HAS_COLD_MID=v2_has_cold_mid,
                    USE_GAUSSIAN_LUT=v2_use_gaussian_lut,
                    HAS_OUTLIERS=v2_has_cold_out2,
                    K_OUT=v2_k_out,
                )

            if run_cold:
                if use_2s_m1:
                    self.fork_ev.record(main_s)
                    with torch.cuda.stream(self.cold_stream):
                        self.cold_stream.wait_event(self.fork_ev)
                        _launch_m1_cold(False)
                        self.join_ev.record(self.cold_stream)
                else:
                    _launch_m1_cold(not run_hot)

            if run_hot:
                _hot4_m1_gemv_w13_swiglu_kernel[(num_slots, triton.cdiv(inter, m1_bn))](
                    x,
                    e_flat,
                    sc_flat,
                    bank.tier_map,
                    bank.hot_w13,
                    bank.hot_s13,
                    bank.hot_z13,
                    v2_hw13_oi,
                    v2_hw13_ow,
                    inter_buf,
                    num_e,
                    INTER=inter,
                    K=k_dim,
                    TOP_K=top_k,
                    BLOCK_N=m1_bn,
                    GSTEP=hot_gs13,
                    USE_BF16=use_bf16,
                    HAS_OUTLIERS=v2_has_hot_out13,
                    K_OUT=v2_k_out,
                )
                _hot4_m1_gemv_w2_kernel[(num_slots, triton.cdiv(k_dim, m1_bn_w2))](
                    inter_buf,
                    e_flat,
                    sc_flat,
                    bank.tier_map,
                    bank.hot_w2,
                    bank.hot_s2,
                    bank.hot_z2,
                    v2_hw2_oi,
                    v2_hw2_ow,
                    m1_slot_out,
                    num_e,
                    N=k_dim,
                    K=inter,
                    BLOCK_N=m1_bn_w2,
                    GSTEP=hot_gs2,
                    ZERO_UNMAPPED=True,
                    HAS_OUTLIERS=v2_has_hot_out2,
                    K_OUT=v2_k_out,
                )

            if use_2s_m1:
                main_s.wait_event(self.join_ev)
            self.last_kernel_kind = "per_slot_gemv"
            if return_slots:
                return m1_slot_out
            out_m1 = torch.empty((m_tok, k_dim), device=x.device, dtype=x.dtype)
            _det_slot_sum_kernel[(m_tok, triton.cdiv(k_dim, 256))](
                m1_slot_out, out_m1, N=k_dim, TOP_K=top_k, BLOCK_N=256, USE_BF16=use_bf16, num_warps=4
            )
            return out_m1

        if is_mix_hbm or (has_v2_features and is_hbm_resident):
            if (
                self._scratch_slot_out is None
                or self._scratch_slot_out.shape[0] < num_slots
                or self._scratch_slot_out.shape[1] != k_dim
            ):
                self._scratch_slot_out = torch.empty(
                    (max(num_slots, self.max_slots), k_dim), device=x.device, dtype=torch.float32
                )
            mix_slot_out = self._scratch_slot_out[:num_slots]
            mix_slot_out.zero_()

            _build_mix_hbm_bitmask_kernel[(1,)](
                e_flat,
                sc_flat,
                bank.tier_map,
                self.hot_u_slot,
                self.hot_tmask,
                self.hot_uslots,
                self.hot_uscores,
                num_slots,
                m_tok,
                num_e,
                u_max,
                top_k,
                MAX_SLOTS=max_pow2,
                ALLOW_HOT=run_hot,
                ALLOW_COLD=run_cold,
            )
            if can_monomoe:
                wm_bn13 = 64 if inter >= 64 else 32
                wm_bn2 = 64 if k_dim >= 64 else 32
                _monomoe_wm_w13_kernel[(u_max, triton.cdiv(inter, wm_bn13))](
                    x,
                    self.hot_u_slot,
                    self.hot_tmask,
                    self.hot_uslots,
                    bank.hot_w13,
                    bank.hot_s13,
                    bank.hot_z13,
                    bank.cold_w13,
                    bank.cold_s13,
                    bank.cold_z13,
                    inter_buf,
                    m_tok,
                    INTER=inter,
                    K=k_dim,
                    BLOCK_N=wm_bn13,
                    USE_BF16=use_bf16,
                    num_warps=4,
                    num_stages=2,
                )
                _monomoe_wm_w2_slot_kernel[(u_max, triton.cdiv(k_dim, wm_bn2))](
                    inter_buf,
                    self.hot_u_slot,
                    self.hot_tmask,
                    self.hot_uslots,
                    self.hot_uscores,
                    bank.hot_w2,
                    bank.hot_s2,
                    bank.hot_z2,
                    bank.cold_w2,
                    bank.cold_s2,
                    bank.cold_z2,
                    mix_slot_out,
                    m_tok,
                    N=k_dim,
                    K=inter,
                    BLOCK_N=wm_bn2,
                    USE_BF16=use_bf16,
                    num_warps=4,
                    num_stages=2,
                )
            else:
                mix_bn13 = 64 if inter >= 64 else 32
                mix_bn2 = 128 if k_dim >= 128 else (64 if k_dim >= 64 else 32)
                _mix_hbm_tc_w13_swiglu_kernel[(u_max, triton.cdiv(inter, mix_bn13))](
                    x,
                    self.hot_u_slot,
                    self.hot_tmask,
                    self.hot_uslots,
                    v2_hw13,
                    v2_hs13,
                    v2_hz13,
                    v2_cw13,
                    v2_cs13,
                    v2_cz13,
                    v2_cmid13,
                    v2_hw13_oi,
                    v2_hw13_ow,
                    v2_cw13_oi,
                    v2_cw13_ow,
                    inter_buf,
                    m_tok,
                    INTER=inter,
                    K=k_dim,
                    BLOCK_N=mix_bn13,
                    USE_BF16=use_bf16,
                    HAS_COLD_MID=v2_has_cold_mid,
                    USE_GAUSSIAN_LUT=v2_use_gaussian_lut,
                    HAS_HOT_OUT=v2_has_hot_out13,
                    HAS_COLD_OUT=v2_has_cold_out13,
                    K_OUT=v2_k_out,
                    num_warps=4,
                    num_stages=2,
                )
                _mix_hbm_tc_w2_reduce_kernel[(u_max, triton.cdiv(k_dim, mix_bn2))](
                    inter_buf,
                    self.hot_u_slot,
                    self.hot_tmask,
                    self.hot_uslots,
                    self.hot_uscores,
                    v2_hw2,
                    v2_hs2,
                    v2_hz2,
                    v2_cw2,
                    v2_cs2,
                    v2_cz2,
                    v2_cmid2,
                    v2_hw2_oi,
                    v2_hw2_ow,
                    v2_cw2_oi,
                    v2_cw2_ow,
                    mix_slot_out,
                    m_tok,
                    N=k_dim,
                    K=inter,
                    BLOCK_N=mix_bn2,
                    DETERMINISTIC=True,
                    USE_BF16=use_bf16,
                    HAS_COLD_MID=v2_has_cold_mid,
                    USE_GAUSSIAN_LUT=v2_use_gaussian_lut,
                    HAS_HOT_OUT=v2_has_hot_out2,
                    HAS_COLD_OUT=v2_has_cold_out2,
                    K_OUT=v2_k_out,
                    num_warps=4,
                )
            self.last_kernel_kind = "monomoe_wm" if can_monomoe else "dedup_tc"
            if return_slots:
                return mix_slot_out
            out_det = torch.empty((m_tok, k_dim), device=x.device, dtype=x.dtype)
            _det_slot_sum_kernel[(m_tok, triton.cdiv(k_dim, 256))](
                mix_slot_out, out_det, N=k_dim, TOP_K=top_k, BLOCK_N=256, USE_BF16=use_bf16, num_warps=4
            )
            return out_det

        use_slot_buf = deterministic or return_slots
        if use_slot_buf:
            if (
                self._scratch_slot_out is None
                or self._scratch_slot_out.shape[0] < num_slots
                or self._scratch_slot_out.shape[1] != k_dim
            ):
                self._scratch_slot_out = torch.empty(
                    (max(num_slots, self.max_slots), k_dim), device=x.device, dtype=torch.float32
                )
            slot_out = self._scratch_slot_out[:num_slots]
            slot_out.zero_()
            hot_out = slot_out
            cold_out = slot_out
        else:
            if run_hot:
                if self._scratch_hot_out is None or self._scratch_hot_out.shape[1] != k_dim:
                    self._scratch_hot_out = torch.empty((16, k_dim), device=x.device, dtype=torch.float32)
                hot_out = self._scratch_hot_out[:m_tok]
                hot_out.zero_()
            else:
                hot_out = None
            if run_cold:
                if self._scratch_cold_out is None or self._scratch_cold_out.shape[1] != k_dim:
                    self._scratch_cold_out = torch.empty((16, k_dim), device=x.device, dtype=torch.float32)
                cold_out = self._scratch_cold_out[:m_tok]
                cold_out.zero_()
            else:
                cold_out = None

        use_2s = two_stream_overlap and run_hot and run_cold and (self.cold_stream is not None)
        main_stream = torch.cuda.current_stream(x.device)

        if bank.skip_lo_plane:
            has_cache = False
            has_stage = False
        elif use_nested:
            has_cache = (bank.cache_map is not None) and (bank.cache_lo_w13 is not None)
            has_stage = stage_override is not None
        else:
            has_cache = (bank.cache_map is not None) and (bank.cache_w13 is not None)
            has_stage = stage_override is not None

        cm_ptr = bank.cache_map if has_cache else bank.tier_map
        cw13_ptr = bank.cache_w13 if (has_cache and not use_nested) else bank.cold_w13
        cs13_ptr = bank.cache_s13 if (has_cache and not use_nested) else bank.cold_s13
        cz13_ptr = bank.cache_z13 if (has_cache and not use_nested) else bank.cold_z13
        cw2_ptr = bank.cache_w2 if (has_cache and not use_nested) else bank.cold_w2
        cs2_ptr = bank.cache_s2 if (has_cache and not use_nested) else bank.cold_s2
        cz2_ptr = bank.cache_z2 if (has_cache and not use_nested) else bank.cold_z2

        if has_stage and stage_override is not None:
            sm_ptr, sw13_ptr, ss13_ptr, sz13_ptr, sw2_ptr, ss2_ptr, sz2_ptr = stage_override
        else:
            sm_ptr = bank.tier_map
            sw13_ptr, ss13_ptr, sz13_ptr = bank.cold_w13, bank.cold_s13, bank.cold_z13
            sw2_ptr, ss2_ptr, sz2_ptr = bank.cold_w2, bank.cold_s2, bank.cold_z2

        clo13_ptr = bank.cold_lo_w13 if use_nested else bank.cold_w13
        clo2_ptr = bank.cold_lo_w2 if use_nested else bank.cold_w2
        c_lo13_ptr = bank.cache_lo_w13 if (use_nested and has_cache) else clo13_ptr
        c_lo2_ptr = bank.cache_lo_w2 if (use_nested and has_cache) else clo2_ptr
        s_lo13_ptr = sw13_ptr if (use_nested and has_stage) else clo13_ptr
        s_lo2_ptr = sw2_ptr if (use_nested and has_stage) else clo2_ptr

        def _launch_cold2() -> None:
            _build_tier_bitmask_kernel[(1,)](
                e_flat,
                sc_flat,
                bank.tier_map,
                self.cold_u_slot,
                self.cold_tmask,
                self.cold_uslots,
                self.cold_uscores,
                num_slots,
                m_tok,
                num_e,
                u_max,
                top_k,
                SELECT_HOT=False,
                MAX_SLOTS=max_pow2,
            )
            if m_tok <= 12 or use_nested:
                c_mcap = 4 if m_tok <= 4 else (8 if m_tok <= 8 else 16)
                c_bn = 16
                _cold2_128b_act_w13_swiglu_kernel[(u_max, triton.cdiv(inter, c_bn))](
                    x,
                    self.cold_u_slot,
                    self.cold_tmask,
                    self.cold_uslots,
                    bank.cold_w13,
                    bank.cold_s13,
                    bank.cold_z13,
                    cm_ptr,
                    cw13_ptr,
                    cs13_ptr,
                    cz13_ptr,
                    sm_ptr,
                    sw13_ptr,
                    ss13_ptr,
                    sz13_ptr,
                    clo13_ptr,
                    c_lo13_ptr,
                    s_lo13_ptr,
                    inter_buf,
                    m_tok,
                    INTER=inter,
                    K=k_dim,
                    BLOCK_N=c_bn,
                    GSTEP=gstep_13,
                    M_CAP=c_mcap,
                    USE_BF16=use_bf16,
                    HAS_CACHE=has_cache,
                    HAS_STAGE=has_stage,
                    HAS_LO=use_nested,
                    num_warps=2,
                )
                _cold2_128b_act_w2_reduce_kernel[(u_max, triton.cdiv(k_dim, c_bn))](
                    inter_buf,
                    self.cold_u_slot,
                    self.cold_tmask,
                    self.cold_uslots,
                    self.cold_uscores,
                    bank.cold_w2,
                    bank.cold_s2,
                    bank.cold_z2,
                    cm_ptr,
                    cw2_ptr,
                    cs2_ptr,
                    cz2_ptr,
                    sm_ptr,
                    sw2_ptr,
                    ss2_ptr,
                    sz2_ptr,
                    clo2_ptr,
                    c_lo2_ptr,
                    s_lo2_ptr,
                    cold_out,
                    m_tok,
                    N=k_dim,
                    K=inter,
                    BLOCK_N=c_bn,
                    GSTEP=gstep_2,
                    M_CAP=c_mcap,
                    DETERMINISTIC=use_slot_buf,
                    HAS_CACHE=has_cache,
                    HAS_STAGE=has_stage,
                    HAS_LO=use_nested,
                    num_warps=2,
                )
            else:
                _cold2_128b_uva_w13_swiglu_kernel[(u_max, triton.cdiv(inter, block_n))](
                    x,
                    self.cold_u_slot,
                    self.cold_tmask,
                    self.cold_uslots,
                    bank.cold_w13,
                    bank.cold_s13,
                    bank.cold_z13,
                    cm_ptr,
                    cw13_ptr,
                    cs13_ptr,
                    cz13_ptr,
                    sm_ptr,
                    sw13_ptr,
                    ss13_ptr,
                    sz13_ptr,
                    inter_buf,
                    m_tok,
                    INTER=inter,
                    K=k_dim,
                    BLOCK_N=block_n,
                    GSTEP=gstep_13,
                    USE_BF16=use_bf16,
                    HAS_CACHE=has_cache,
                    HAS_STAGE=has_stage,
                )
                _cold2_128b_uva_w2_reduce_kernel[(u_max, triton.cdiv(k_dim, block_n))](
                    inter_buf,
                    self.cold_u_slot,
                    self.cold_tmask,
                    self.cold_uslots,
                    self.cold_uscores,
                    bank.cold_w2,
                    bank.cold_s2,
                    bank.cold_z2,
                    cm_ptr,
                    cw2_ptr,
                    cs2_ptr,
                    cz2_ptr,
                    sm_ptr,
                    sw2_ptr,
                    ss2_ptr,
                    sz2_ptr,
                    cold_out,
                    m_tok,
                    N=k_dim,
                    K=inter,
                    BLOCK_N=block_n,
                    GSTEP=gstep_2,
                    DETERMINISTIC=use_slot_buf,
                    USE_BF16=use_bf16,
                    HAS_CACHE=has_cache,
                    HAS_STAGE=has_stage,
                )

        if run_cold:
            if use_2s:
                self.fork_ev.record(main_stream)
                with torch.cuda.stream(self.cold_stream):
                    self.cold_stream.wait_event(self.fork_ev)
                    _launch_cold2()
                    self.join_ev.record(self.cold_stream)
            else:
                _launch_cold2()

        if run_hot:
            _build_tier_bitmask_kernel[(1,)](
                e_flat,
                sc_flat,
                bank.tier_map,
                self.hot_u_slot,
                self.hot_tmask,
                self.hot_uslots,
                self.hot_uscores,
                num_slots,
                m_tok,
                num_e,
                u_max,
                top_k,
                SELECT_HOT=True,
                MAX_SLOTS=max_pow2,
            )
            if (m_tok <= 8 or deterministic) and (k_dim // 64) >= 4 and (inter // 64) >= 4:
                h_mcap = 4 if m_tok <= 4 else (8 if m_tok <= 8 else 16)
                h_gs13 = _select_hot_gstep(k_dim // 64)
                h_gs2 = _select_hot_gstep(inter // 64)
                h_bn = 16
                _hot4_128b_w13_swiglu_kernel[(u_max, triton.cdiv(inter, h_bn))](
                    x,
                    self.hot_u_slot,
                    self.hot_tmask,
                    self.hot_uslots,
                    bank.hot_w13,
                    bank.hot_s13,
                    bank.hot_z13,
                    inter_buf,
                    m_tok,
                    INTER=inter,
                    K=k_dim,
                    BLOCK_N=h_bn,
                    GSTEP=h_gs13,
                    M_CAP=h_mcap,
                    USE_BF16=use_bf16,
                    num_warps=2,
                )
                _hot4_128b_w2_reduce_kernel[(u_max, triton.cdiv(k_dim, h_bn))](
                    inter_buf,
                    self.hot_u_slot,
                    self.hot_tmask,
                    self.hot_uslots,
                    self.hot_uscores,
                    bank.hot_w2,
                    bank.hot_s2,
                    bank.hot_z2,
                    hot_out,
                    m_tok,
                    N=k_dim,
                    K=inter,
                    BLOCK_N=h_bn,
                    GSTEP=h_gs2,
                    M_CAP=h_mcap,
                    DETERMINISTIC=use_slot_buf,
                    num_warps=2,
                )
            else:
                hot_bn13 = 64 if inter >= 64 else 32
                hot_bn2 = 64 if k_dim >= 64 else 32
                _hot4_tc_w13_swiglu_kernel[(u_max, triton.cdiv(inter, hot_bn13))](
                    x,
                    self.hot_u_slot,
                    self.hot_tmask,
                    self.hot_uslots,
                    bank.hot_w13,
                    bank.hot_s13,
                    bank.hot_z13,
                    inter_buf,
                    m_tok,
                    INTER=inter,
                    K=k_dim,
                    BLOCK_N=hot_bn13,
                    GSTEP=1,
                    USE_BF16=use_bf16,
                    num_warps=4,
                )
                _hot4_tc_w2_reduce_kernel[(u_max, triton.cdiv(k_dim, hot_bn2))](
                    inter_buf,
                    self.hot_u_slot,
                    self.hot_tmask,
                    self.hot_uslots,
                    self.hot_uscores,
                    bank.hot_w2,
                    bank.hot_s2,
                    bank.hot_z2,
                    hot_out,
                    m_tok,
                    N=k_dim,
                    K=inter,
                    BLOCK_N=hot_bn2,
                    GSTEP=1,
                    DETERMINISTIC=use_slot_buf,
                    USE_BF16=use_bf16,
                    num_warps=4,
                )

        if use_2s:
            main_stream.wait_event(self.join_ev)

        self.last_kernel_kind = "two_stream"
        if return_slots:
            return slot_out
        if use_slot_buf:
            out_det = torch.empty((m_tok, k_dim), device=x.device, dtype=x.dtype)
            _det_slot_sum_kernel[(m_tok, triton.cdiv(k_dim, 256))](
                slot_out, out_det, N=k_dim, TOP_K=top_k, BLOCK_N=256, USE_BF16=use_bf16, num_warps=4
            )
            return out_det
        if run_hot and run_cold:
            assert hot_out is not None and cold_out is not None
            return (hot_out + cold_out).to(x.dtype)
        if run_hot:
            assert hot_out is not None
            return hot_out.to(x.dtype)
        assert cold_out is not None
        return cold_out.to(x.dtype)
