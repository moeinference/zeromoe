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
            if IS_TREE:
                if t > 0:
                    p = tl.load(parent_idx_ptr + t).to(tl.int32)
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

    @triton.jit
    def _gdn_wy_tree_scan_triton_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        alphas_ptr,
        betas_ptr,
        state_in_ptr,
        y_out_ptr,
        u_out_ptr,
        parent_idx_ptr,
        T_len,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        IS_TREE: tl.constexpr,
    ):
        """TreeWY (arXiv:2608.20961): state-free speculative tree scan keeping `S_0` read-only in registers."""
        pid_v = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_k = tl.arange(0, BLOCK_K)
        mask_v = offs_v < DV
        mask_k = offs_k < DK
        mask_vk = mask_v[:, None] & mask_k[None, :]

        st_base = (pid_h * DV + offs_v[:, None]) * DK + offs_k[None, :]
        st0 = tl.load(state_in_ptr + st_base, mask=mask_vk, other=0.0).to(tl.float32)

        for t in range(T_len):
            th = t * H + pid_h
            alpha_t = tl.load(alphas_ptr + th).to(tl.float32)
            beta_t = tl.load(betas_ptr + th).to(tl.float32)
            kt = tl.load(k_ptr + th * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            qt = tl.load(q_ptr + th * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            vt = tl.load(v_ptr + th * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)

            curr = tl.load(parent_idx_ptr + t).to(tl.int32) if IS_TREE else (t - 1)
            decay = alpha_t
            pred_wy = tl.zeros((BLOCK_V,), dtype=tl.float32)
            out_wy = tl.zeros((BLOCK_V,), dtype=tl.float32)

            while curr >= 0:
                ah = curr * H + pid_h
                ka = tl.load(k_ptr + ah * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                ua = tl.load(u_out_ptr + ah * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)
                alpha_a = tl.load(alphas_ptr + ah).to(tl.float32)
                kk = tl.sum(ka * kt, axis=0)
                kq = tl.sum(ka * qt, axis=0)
                pred_wy += (decay * kk) * ua
                out_wy += (decay * kq) * ua
                decay = decay * alpha_a
                curr = tl.load(parent_idx_ptr + curr).to(tl.int32) if IS_TREE else (curr - 1)

            s0_k = tl.sum(st0 * kt[None, :], axis=1)
            s0_q = tl.sum(st0 * qt[None, :], axis=1)
            k_dot_q = tl.sum(kt * qt, axis=0)

            pred = decay * s0_k + pred_wy
            ut = beta_t * (vt - pred)
            ot = decay * s0_q + out_wy + ut * k_dot_q

            tl.store(u_out_ptr + th * DV + offs_v, ut, mask=mask_v)
            tl.store(y_out_ptr + th * DV + offs_v, ot, mask=mask_v)
            tl.debug_barrier()

    @triton.jit
    def _gdn_wy_commit_triton_kernel(
        state_ptr,
        u_ptr,
        k_ptr,
        alphas_ptr,
        path_ptr,
        n_acc,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """O(accepted_len) in-place rank-1 WY update of `S_0` along winning tree path `path_ptr[0..n_acc-1]`."""
        pid_v = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_k = tl.arange(0, BLOCK_K)
        mask_v = offs_v < DV
        mask_k = offs_k < DK
        mask_vk = mask_v[:, None] & mask_k[None, :]

        st_base = (pid_h * DV + offs_v[:, None]) * DK + offs_k[None, :]
        st = tl.load(state_ptr + st_base, mask=mask_vk, other=0.0).to(tl.float32)

        for step_i in range(n_acc):
            node = tl.load(path_ptr + step_i).to(tl.int32)
            nh = node * H + pid_h
            alpha = tl.load(alphas_ptr + nh).to(tl.float32)
            ut = tl.load(u_ptr + nh * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            kt = tl.load(k_ptr + nh * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            st = st * alpha + ut[:, None] * kt[None, :]

        tl.store(state_ptr + st_base, st, mask=mask_vk)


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


def triton_gdn_wy_tree_scan(
    q_norm: Any,
    k_norm: Any,
    v_all: Any,
    alphas: Any,
    betas: Any,
    state_in: Any,
    *,
    tree_parent_idx: Any | None = None,
    u_dst: Any | None = None,
) -> tuple[Any, Any]:
    """State-free `TreeWY` GDN scan (`arXiv:2608.20961`): keeps `state_in` untouched, outputs `(y_out, u_out)`."""
    t_len, num_h, dk = int(q_norm.shape[0]), int(q_norm.shape[1]), int(q_norm.shape[2])
    dv = int(v_all.shape[2])
    a_2d = alphas.reshape(t_len, num_h)
    b_2d = betas.reshape(t_len, num_h)

    if not (HAS_TORCH and HAS_TRITON and q_norm.is_cuda):
        q_f = q_norm.to(torch.float32)
        k_f = k_norm.to(torch.float32)
        v_f = v_all.to(torch.float32)
        a_f = a_2d.to(torch.float32)
        b_f = b_2d.to(torch.float32)
        st0 = state_in.to(torch.float32)
        par_list = (
            [int(v) for v in tree_parent_idx.detach().cpu().tolist()]
            if tree_parent_idx is not None
            else [-1, *range(t_len - 1)]
        )
        u_out = (
            u_dst
            if u_dst is not None
            else torch.empty((t_len, num_h, dv), device=q_norm.device, dtype=torch.float32)
        )
        y_out = torch.empty((t_len, num_h, dv), device=q_norm.device, dtype=torch.float32)
        for t in range(t_len):
            kt = k_f[t]
            qt = q_f[t]
            vt = v_f[t]
            decay = a_f[t]
            pred_wy = torch.zeros((num_h, dv), device=q_norm.device, dtype=torch.float32)
            out_wy = torch.zeros((num_h, dv), device=q_norm.device, dtype=torch.float32)
            curr = par_list[t]
            while curr >= 0:
                ka = k_f[curr]
                ua = u_out[curr]
                kk = (ka * kt).sum(dim=-1)
                kq = (ka * qt).sum(dim=-1)
                pred_wy = pred_wy + (decay * kk).unsqueeze(-1) * ua
                out_wy = out_wy + (decay * kq).unsqueeze(-1) * ua
                decay = decay * a_f[curr]
                curr = par_list[curr]
            s0_k = torch.bmm(st0, kt.unsqueeze(-1)).squeeze(-1)
            s0_q = torch.bmm(st0, qt.unsqueeze(-1)).squeeze(-1)
            k_dot_q = (kt * qt).sum(dim=-1)
            pred = decay.unsqueeze(-1) * s0_k + pred_wy
            ut = b_f[t].unsqueeze(-1) * (vt - pred)
            ot = decay.unsqueeze(-1) * s0_q + out_wy + ut * k_dot_q.unsqueeze(-1)
            u_out[t].copy_(ut)
            y_out[t].copy_(ot)
        return y_out, u_out

    q_c = q_norm.contiguous()
    k_c = k_norm.contiguous()
    v_c = v_all.contiguous()
    a_c = a_2d.contiguous()
    b_c = b_2d.contiguous()
    st_c = state_in.contiguous()
    is_tree = tree_parent_idx is not None
    y_out = torch.empty((t_len, num_h, dv), device=q_c.device, dtype=torch.float32)
    u_out = (
        u_dst
        if (u_dst is not None and u_dst.is_contiguous())
        else torch.empty((t_len, num_h, dv), device=q_c.device, dtype=torch.float32)
    )
    p_arg = tree_parent_idx if is_tree else st_c
    block_v = min(16, triton.next_power_of_2(dv))
    block_k = triton.next_power_of_2(dk)
    grid = (triton.cdiv(dv, block_v), num_h)
    _gdn_wy_tree_scan_triton_kernel[grid](
        q_c,
        k_c,
        v_c,
        a_c,
        b_c,
        st_c,
        y_out,
        u_out,
        p_arg,
        t_len,
        H=num_h,
        DK=dk,
        DV=dv,
        BLOCK_V=block_v,
        BLOCK_K=block_k,
        IS_TREE=is_tree,
    )
    return y_out, u_out


def triton_gdn_wy_commit(
    state: Any,
    u_wy: Any,
    k_wy: Any,
    alphas_wy: Any,
    accepted_path_dev: Any,
    n_accepted: int,
) -> None:
    """Apply `n_accepted` (`<= 16`) rank-1 WY updates in-place to `state [H, DV, DK]` (`0` work if `n_accepted==0`)."""
    n_acc = int(n_accepted)
    if n_acc <= 0:
        return
    num_h, dv, dk = int(state.shape[0]), int(state.shape[1]), int(state.shape[2])
    if not (HAS_TORCH and HAS_TRITON and state.is_cuda):
        path_list = [int(v) for v in accepted_path_dev[:n_acc].detach().cpu().tolist()]
        a_2d = alphas_wy.reshape(-1, num_h).to(torch.float32)
        st = state.to(torch.float32)
        for node in path_list:
            st = st * a_2d[node, :, None, None] + u_wy[node].to(torch.float32).unsqueeze(-1) * k_wy[node].to(
                torch.float32
            ).unsqueeze(1)
        state.copy_(st)
        return

    block_v = min(32, triton.next_power_of_2(dv))
    block_k = triton.next_power_of_2(dk)
    grid = (triton.cdiv(dv, block_v), num_h)
    _gdn_wy_commit_triton_kernel[grid](
        state,
        u_wy.contiguous(),
        k_wy.contiguous(),
        alphas_wy.contiguous(),
        accepted_path_dev.contiguous(),
        n_acc,
        H=num_h,
        DK=dk,
        DV=dv,
        BLOCK_V=block_v,
        BLOCK_K=block_k,
    )
