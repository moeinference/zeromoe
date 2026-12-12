"""Single-Launch SRAM-Resident CUDA Triton `GatedDeltaNet` Recurrent Scan Kernel."""

from __future__ import annotations

from typing import Any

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


if HAS_TRITON:

    @triton.jit
    def _gdn_recurrent_scan_triton_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        alphas_ptr,
        betas_ptr,
        state_in_ptr,
        y_out_ptr,
        state_out_ptr,
        ring_out_ptr,
        parent_idx_ptr,
        T_len,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SAVE_RING: tl.constexpr,
        IS_TREE: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_k = tl.arange(0, BLOCK_K)
        mask_v = offs_v < DV
        mask_k = offs_k < DK
        mask_vk = mask_v[:, None] & mask_k[None, :]

        st_base = (pid_h * DV + offs_v[:, None]) * DK + offs_k[None, :]
        st = tl.load(state_in_ptr + st_base, mask=mask_vk, other=0.0).to(tl.float32)

        for t in range(T_len):
            if IS_TREE and t > 0:
                p = tl.load(parent_idx_ptr + t)
                if p != t - 1:
                    if p < 0:
                        st = tl.load(state_in_ptr + st_base, mask=mask_vk, other=0.0).to(tl.float32)
                    else:
                        p_off = (((p * H + pid_h) * DV + offs_v[:, None]) * DK) + offs_k[None, :]
                        st = tl.load(ring_out_ptr + p_off, mask=mask_vk, other=0.0).to(tl.float32)

            th = t * H + pid_h
            alpha = tl.load(alphas_ptr + th).to(tl.float32)
            beta = tl.load(betas_ptr + th).to(tl.float32)
            kt = tl.load(k_ptr + th * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            qt = tl.load(q_ptr + th * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            vt = tl.load(v_ptr + th * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)

            st = st * alpha
            pred = tl.sum(st * kt[None, :], axis=1)
            delta = beta * (vt - pred)
            st = st + delta[:, None] * kt[None, :]
            ot = tl.sum(st * qt[None, :], axis=1)

            tl.store(y_out_ptr + th * DV + offs_v, ot, mask=mask_v)
            if SAVE_RING:
                ring_off = ((th * DV + offs_v[:, None]) * DK) + offs_k[None, :]
                tl.store(ring_out_ptr + ring_off, st.to(ring_out_ptr.dtype.element_ty), mask=mask_vk)

        tl.store(state_out_ptr + st_base, st, mask=mask_vk)


def triton_gdn_recurrent_scan(
    q_norm: Any,
    k_norm: Any,
    v_all: Any,
    alphas: Any,
    betas: Any,
    state_in: Any,
    *,
    save_ring: bool = False,
    in_place_state: bool = False,
    ring_dst: Any | None = None,
    tree_parent_idx: Any | None = None,
) -> tuple[Any, Any, Any | None]:
    """Single-launch SRAM-resident CUDA Triton `GatedDeltaNet` scan (linear or arbitrary tree, CUDA-Graph safe)."""
    t_len, num_h, dk = int(q_norm.shape[0]), int(q_norm.shape[1]), int(q_norm.shape[2])
    dv = int(v_all.shape[2])
    q_c = q_norm.contiguous()
    k_c = k_norm.contiguous()
    v_c = v_all.contiguous()
    a_c = alphas.reshape(t_len, num_h).contiguous()
    b_c = betas.reshape(t_len, num_h).contiguous()
    st_c = state_in if (in_place_state and state_in.is_contiguous()) else state_in.contiguous()

    is_tree = tree_parent_idx is not None
    eff_save_ring = bool(save_ring or is_tree)
    y_out = torch.empty((t_len, num_h, dv), device=q_c.device, dtype=torch.float32)
    st_out = st_c if in_place_state else torch.empty_like(st_c)
    if eff_save_ring:
        ring_out = (
            ring_dst
            if (ring_dst is not None and ring_dst.is_contiguous())
            else torch.empty((t_len, num_h, dv, dk), device=q_c.device, dtype=torch.float32)
        )
    else:
        ring_out = st_out
    p_arg = tree_parent_idx if is_tree else st_out

    block_v = min(32, triton.next_power_of_2(dv))
    block_k = triton.next_power_of_2(dk)
    grid = (triton.cdiv(dv, block_v), num_h)
    _gdn_recurrent_scan_triton_kernel[grid](
        q_c,
        k_c,
        v_c,
        a_c,
        b_c,
        st_c,
        y_out,
        st_out,
        ring_out,
        p_arg,
        t_len,
        H=num_h,
        DK=dk,
        DV=dv,
        BLOCK_V=block_v,
        BLOCK_K=block_k,
        SAVE_RING=eff_save_ring,
        IS_TREE=is_tree,
    )
    return y_out, st_out, (ring_out if eff_save_ring else None)
