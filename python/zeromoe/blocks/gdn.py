"""Recurrent `GatedDeltaNetMixer` (`Qwen3.6`, `Qwen3.8-Flash-Next`, `Qwen4`) with O(1) Ring-Buffer Rollback."""

from __future__ import annotations

from typing import Any

import numpy as np

from zeromoe.blocks.linear_norm import (
    MLXDenseLinear,
    RMSNorm,
    SequenceMixer,
    TorchDenseLinear,
    preferred_torch_dtype,
)
from zeromoe.kernels import (
    HAS_MLX,
    HAS_TORCH,
    HAS_TRITON,
    metal_gdn_recurrent_scan,
    triton_gdn_recurrent_scan,
)
from zeromoe.kernels.cuda_gdn_scan import triton_gdn_wy_commit, triton_gdn_wy_tree_scan

if HAS_MLX:
    import mlx.core as mx

    from zeromoe.kernels.apple_metal_moe import metal_gdn_wy_commit, metal_gdn_wy_tree_scan

_COMPILED_GDN_PRE_CACHE: dict[tuple[int, ...], Any] = {}
_COMPILED_GDN_POST_CACHE: dict[tuple[int, str, bool, float], Any] = {}
_USE_TREE_WY: bool = True


def set_gdn_tree_wy_enabled(enabled: bool) -> None:
    """Enable or disable state-free `TreeWY` speculative GDN scan (for A/B ablation benchmarking)."""
    global _USE_TREE_WY
    _USE_TREE_WY = bool(enabled)

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

try:
    from zeromoe.kernels.cuda_fused_ops import (
        HAS_FUSED_TRITON,
        triton_gdn_out_norm_silu,
        triton_gdn_pre_scan,
    )
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False


class GatedDeltaNetMixer(SequenceMixer):
    """Recurrent GatedDeltaNet sequence mixer (`Qwen3.6`, `Qwen3.8-Flash-Next`, `Qwen4`) with O(1) ring-buffer rollback.

    During speculative verification (`_spec_active == True`), stores per-step `(S_t, conv_t)` snapshots
    in `_ring_states[0..T]`. When `commit_speculative(n_accepted, T)` runs, restoring `n_accepted < T`
    selects `_ring_states[n_accepted]` directly in O(1) with zero recurrent replay and `0.0` numerical drift.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        in_proj_w: Any,
        conv_w: np.ndarray,
        out_norm_w: np.ndarray,
        out_proj_w: Any,
        num_k_heads: int | None = None,
        dt_bias: np.ndarray | None = None,
        a_log: np.ndarray | None = None,
        conv_kernel: int = 4,
        rms_norm_eps: float = 1e-6,
        output_gate_type: str = "silu",
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads  # num_v_heads
        self.num_k_heads = int(num_k_heads) if num_k_heads is not None else num_heads
        self.dk = head_k_dim
        self.dv = head_v_dim
        self.conv_kernel = conv_kernel
        self.output_gate_type = str(output_gate_type).lower()
        self.backend = backend
        self.device = device
        self.kv_rep = self.num_heads // self.num_k_heads
        self.per_head_out_norm = int(out_norm_w.shape[0]) == head_v_dim

        self.k_total = self.num_k_heads * head_k_dim
        self.qkv_dim = 2 * self.k_total + self.num_heads * head_v_dim
        self.z_dim = self.num_heads * head_v_dim
        expected_in = self.qkv_dim + self.z_dim + 2 * self.num_heads
        if in_proj_w.shape != (expected_in, hidden_dim):
            raise ValueError(f"GatedDeltaNet in_proj expected {(expected_in, hidden_dim)}, got {in_proj_w.shape}")

        dt_b = np.zeros((num_heads,), dtype=np.float32) if dt_bias is None else dt_bias.astype(np.float32)
        a_lg = np.zeros((num_heads,), dtype=np.float32) if a_log is None else a_log.astype(np.float32)

        if backend == "mlx":
            self.in_proj_lin: Any = MLXDenseLinear(in_proj_w)
            self.conv_w = mx.array(conv_w.reshape(self.qkv_dim, conv_kernel).astype(np.float16))
            self.conv_wt_mlx = mx.array(np.ascontiguousarray(conv_w.reshape(self.qkv_dim, conv_kernel).T, np.float16))
            self.out_norm = RMSNorm(out_norm_w, eps=rms_norm_eps, backend="mlx")
            self.out_proj_lin: Any = MLXDenseLinear(out_proj_w)
            self.dt_bias = mx.array(dt_b)
            self.neg_exp_a = mx.array(-np.exp(a_lg))
            self._compiled_pre_mlx = self._build_compiled_pre_mlx()
            self._compiled_post_mlx = self._build_compiled_post_mlx()
        else:
            dt = preferred_torch_dtype(device)
            self._torch_dtype = dt
            self.in_proj_lin = TorchDenseLinear(in_proj_w, device=device)
            self.conv_w = torch.as_tensor(conv_w.reshape(self.qkv_dim, conv_kernel), device=device, dtype=dt)
            self.conv_wt_th = self.conv_w.T.contiguous()
            self.out_norm = RMSNorm(out_norm_w, eps=rms_norm_eps, backend="torch", device=device)
            self.out_proj_lin = TorchDenseLinear(out_proj_w, device=device)
            self.dt_bias = torch.as_tensor(dt_b, device=device, dtype=torch.float32)
            self.neg_exp_a = torch.as_tensor(-np.exp(a_lg), device=device, dtype=torch.float32)
            self._compiled_pre_mlx = None
            self._compiled_post_mlx = None

        self._spec_active = False
        self._ring_states: list[tuple[Any, Any, int]] = []
        self._wy_pending: tuple[Any, Any, Any, list[Any], int] | None = None
        self._cg_ring_cap: int = 0
        self._cg_ring_state: Any = None
        self._cg_wy_u: Any = None
        self._cg_wy_k: Any = None
        self._cg_wy_alpha: Any = None
        self._cg_ring_conv: Any = None
        self._cg_spec_base_pos: int = 0
        self._tree_meta: dict[str, Any] | None = None
        self.use_tree_wy: bool = bool(_USE_TREE_WY)
        self.reset_state()

    def set_use_tree_wy(self, enabled: bool) -> bool:
        """Enable/disable `TreeWY` vs sequential recurrent ring scan (updates static spec buffers if allocated)."""
        val = bool(enabled)
        prev = self.use_tree_wy
        self.use_tree_wy = val
        if prev != val and self.backend == "torch" and self._cg_ring_cap > 0:
            self.enable_static_spec_ring(self._cg_ring_cap)
        return prev != val

    def enable_static_spec_ring(self, max_m: int = 12) -> None:
        """Pre-allocate compact `TreeWY` static GPU buffers (or sequential ring when `use_tree_wy` is disabled)."""
        if self.backend != "torch" or max_m <= 0:
            return
        cap = int(max_m)
        if not (_USE_TREE_WY and self.use_tree_wy):
            self._cg_wy_u = None
            self._cg_wy_k = None
            self._cg_wy_alpha = None
            if self._cg_ring_cap != cap or self._cg_ring_state is None:
                self._cg_ring_state = torch.zeros(
                    (cap + 1, self.num_heads, self.dv, self.dk), device=self.device, dtype=torch.float32
                )
                self._cg_ring_conv = torch.zeros(
                    (cap + 1, self.conv_kernel - 1, self.qkv_dim), device=self.device, dtype=self._torch_dtype
                )
            self._cg_ring_cap = cap
            return
        if self._cg_ring_cap == cap and self._cg_wy_u is not None and self._cg_ring_state is None:
            return
        self._cg_ring_state = None
        self._cg_wy_u = torch.zeros((cap, self.num_heads, self.dv), device=self.device, dtype=torch.float32)
        self._cg_wy_k = torch.zeros((cap, self.num_heads, self.dk), device=self.device, dtype=torch.float32)
        self._cg_wy_alpha = torch.zeros((cap, self.num_heads), device=self.device, dtype=torch.float32)
        self._cg_ring_conv = torch.zeros(
            (cap + 1, self.conv_kernel - 1, self.qkv_dim), device=self.device, dtype=self._torch_dtype
        )
        self._cg_ring_cap = cap

    def reset_state(self) -> None:
        self._pos = 0
        self._ring_states.clear()
        self._wy_pending = None
        self._spec_active = False
        if self.backend == "mlx":
            self._state = mx.zeros((self.num_heads, self.dv, self.dk), dtype=mx.float32)
            self._conv_buf = mx.zeros((self.conv_kernel - 1, self.qkv_dim), dtype=mx.float16)
        else:
            dev_type = torch.device(self.device).type if self.device is not None else "cpu"
            if hasattr(self, "_state") and self._state is not None and self._state.device.type == dev_type:
                self._state.zero_()
                self._conv_buf.zero_()
            else:
                self._state = torch.zeros((self.num_heads, self.dv, self.dk), device=self.device, dtype=torch.float32)
                self._conv_buf = torch.zeros(
                    (self.conv_kernel - 1, self.qkv_dim), device=self.device, dtype=self._torch_dtype
                )

    def seq_len(self) -> int:
        return self._pos

    def _clone_pair(self) -> tuple[Any, Any, int]:
        if self.backend == "mlx":
            return (self._state, self._conv_buf, self._pos)
        return (self._state.clone(), self._conv_buf.clone(), self._pos)

    def begin_speculative(self, save_base_state: bool = True) -> None:
        self._spec_active = True
        self._wy_pending = None
        if self.backend == "torch" and self._cg_ring_cap > 0 and (
            self._cg_wy_u is not None or self._cg_ring_state is not None
        ):
            self._cg_spec_base_pos = self._pos
            if save_base_state:
                if self._cg_ring_state is not None:
                    self._cg_ring_state[0].copy_(self._state)
                self._cg_ring_conv[0].copy_(self._conv_buf)
            self._ring_states.clear()
            return
        self._ring_states = [self._clone_pair()]

    def set_tree_metadata(self, meta: dict[str, Any] | None) -> None:
        self._tree_meta = meta

    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        if not self._spec_active:
            return
        if n_accepted < 0 or n_accepted > total_verified:
            raise ValueError(f"Invalid n_accepted={n_accepted} vs total_verified={total_verified}")
        path = list(range(int(n_accepted)))
        self.commit_speculative_tree(path, total_verified)

    def commit_speculative_tree(self, accepted_path: list[int], total_verified: int) -> None:
        """O(accepted_len) state-free `TreeWY` commit along winning speculative path `[0, c_1, ..., win_node]`."""
        if not self._spec_active:
            return
        n_acc = len(accepted_path)
        if (
            self.backend == "torch"
            and self._cg_ring_cap > 0
            and self._cg_ring_state is not None
            and total_verified <= self._cg_ring_cap
            and not self._ring_states
            and self._wy_pending is None
        ):
            slot = (int(accepted_path[-1]) + 1) if n_acc > 0 else 0
            self._state.copy_(self._cg_ring_state[slot])
            self._conv_buf.copy_(self._cg_ring_conv[slot])
            self._pos = self._cg_spec_base_pos + n_acc
            self._spec_active = False
            return

        if (
            self.backend == "torch"
            and self._cg_ring_cap > 0
            and self._cg_wy_u is not None
            and total_verified <= self._cg_ring_cap
            and not self._ring_states
            and self._wy_pending is None
        ):
            if n_acc > 0:
                win_node = int(accepted_path[-1])
                path_dev = torch.tensor(accepted_path, device=self.device, dtype=torch.int32)
                triton_gdn_wy_commit(self._state, self._cg_wy_u, self._cg_wy_k, self._cg_wy_alpha, path_dev, n_acc)
                self._conv_buf.copy_(self._cg_ring_conv[win_node + 1])
            else:
                self._conv_buf.copy_(self._cg_ring_conv[0])
            self._pos = self._cg_spec_base_pos + n_acc
            self._spec_active = False
            return

        if self._wy_pending is not None:
            wy_u, wy_k, wy_a, post_cbs, base_pos = self._wy_pending
            self._wy_pending = None
            if n_acc > 0:
                win_node = int(accepted_path[-1])
                if self.backend == "mlx":
                    self._state = metal_gdn_wy_commit(
                        self._state, wy_u, wy_k, wy_a, mx.array(accepted_path, dtype=mx.int32), n_acc
                    )
                    self._conv_buf = post_cbs[win_node + 1]
                else:
                    path_dev = torch.tensor(accepted_path, device=self._state.device, dtype=torch.int32)
                    triton_gdn_wy_commit(self._state, wy_u, wy_k, wy_a, path_dev, n_acc)
                    self._conv_buf.copy_(post_cbs[win_node + 1])
            else:
                if self.backend == "mlx":
                    self._conv_buf = post_cbs[0]
                else:
                    self._conv_buf.copy_(post_cbs[0])
            self._pos = base_pos + n_acc
            self._ring_states.clear()
            self._spec_active = False
            return

        if not accepted_path:
            if self._ring_states:
                st0, cb0, pos0 = self._ring_states[0]
                if self.backend == "mlx":
                    self._state, self._conv_buf, self._pos = st0, cb0, pos0
                else:
                    self._state.copy_(st0)
                    self._conv_buf.copy_(cb0)
                    self._pos = pos0
            self._ring_states.clear()
            self._spec_active = False
            return
        win_node = int(accepted_path[-1])
        slot = win_node + 1
        if 0 <= slot < len(self._ring_states):
            st, cb, _ = self._ring_states[slot]
            base_pos = self._ring_states[0][2]
            if self.backend == "mlx":
                self._state, self._conv_buf, self._pos = st, cb, base_pos + n_acc
            else:
                self._state.copy_(st)
                self._conv_buf.copy_(cb)
                self._pos = base_pos + n_acc
        self._ring_states.clear()
        self._spec_active = False

    def export_state(self, cursor_only: bool = False) -> Any:
        _ = cursor_only
        if self.backend == "torch" and str(self.device).startswith("cuda"):
            return (
                self._state.detach().to("cpu").clone(),
                self._conv_buf.detach().to("cpu").clone(),
                self._pos,
            )
        return self._clone_pair()

    def import_state(self, state: Any) -> None:
        st, cb, pos = state
        if self.backend == "mlx":
            self._state, self._conv_buf, self._pos = st, cb, int(pos)
        else:
            self._state.copy_(st)
            self._conv_buf.copy_(cb)
            self._pos = int(pos)
        self._ring_states.clear()
        self._spec_active = False

    def forward(self, x: Any) -> Any:
        t_len = int(x.shape[0])
        if self.backend == "mlx":
            return self._forward_mlx(x, t_len)
        return self._forward_torch(x, t_len)

    def _build_compiled_pre_mlx(self) -> Any:
        key = (
            self.qkv_dim,
            self.z_dim,
            self.num_heads,
            self.num_k_heads,
            self.dk,
            self.dv,
            self.k_total,
            self.kv_rep,
            self.conv_kernel,
        )
        cached = _COMPILED_GDN_PRE_CACHE.get(key)
        if cached is not None:
            return cached
        qkv_d, z_d, num_h, num_kh, dk, dv, k_tot, kv_rep, conv_k = key
        inv_sqrt_dk = dk**-0.5

        def _pre_fn(proj: Any, conv_buf: Any, cw_t: Any, dt_bias: Any, neg_exp_a: Any) -> tuple[Any, ...]:
            t_l = proj.shape[0]
            qkv_raw = proj[:, :qkv_d]
            z_gate = proj[:, qkv_d : qkv_d + z_d].reshape(t_l, num_h, dv)
            ab = proj[:, qkv_d + z_d :].astype(mx.float32)
            a_raw = ab[:, :num_h]
            b_raw = ab[:, num_h:]

            padded = mx.concatenate([conv_buf, qkv_raw], axis=0)
            qkv_conv = padded[0:t_l] * cw_t[0]
            for k_tap in range(1, conv_k):
                qkv_conv = qkv_conv + padded[k_tap : k_tap + t_l] * cw_t[k_tap]
            qkv_act = (qkv_conv * mx.sigmoid(qkv_conv)).astype(mx.float32)

            q_all = qkv_act[:, :k_tot].reshape(t_l, num_kh, dk)
            k_all = qkv_act[:, k_tot : 2 * k_tot].reshape(t_l, num_kh, dk)
            v_all = qkv_act[:, 2 * k_tot :].reshape(t_l, num_h, dv)

            q_norm = q_all * mx.rsqrt(mx.sum(q_all * q_all, axis=-1, keepdims=True) + 1e-6) * inv_sqrt_dk
            k_norm = k_all * mx.rsqrt(mx.sum(k_all * k_all, axis=-1, keepdims=True) + 1e-6)
            if kv_rep > 1:
                q_norm = mx.repeat(q_norm, kv_rep, axis=1)
                k_norm = mx.repeat(k_norm, kv_rep, axis=1)

            sp = mx.logaddexp(mx.zeros_like(a_raw), a_raw + dt_bias[None, :])
            alphas_2d = mx.exp(neg_exp_a[None, :] * sp)
            betas_2d = mx.sigmoid(b_raw)
            return q_norm, k_norm, v_all, alphas_2d, betas_2d, z_gate, padded

        compiled = mx.compile(_pre_fn)
        _COMPILED_GDN_PRE_CACHE[key] = compiled
        return compiled

    def _build_compiled_post_mlx(self) -> Any:
        key = (self.z_dim, self.output_gate_type, self.per_head_out_norm, float(self.out_norm.eps))
        cached = _COMPILED_GDN_POST_CACHE.get(key)
        if cached is not None:
            return cached
        z_d, gate_type, per_head, eps_v = key

        def _post_fn(y_f32: Any, z_gate: Any, norm_w: Any) -> Any:
            y = y_f32.astype(z_gate.dtype)
            z_act = mx.sigmoid(z_gate) if gate_type == "sigmoid" else (z_gate * mx.sigmoid(z_gate))
            if per_head:
                return (mx.fast.rms_norm(y, norm_w, eps_v) * z_act).reshape(y.shape[0], z_d)
            return mx.fast.rms_norm((y * z_act).reshape(y.shape[0], z_d), norm_w, eps_v)

        compiled = mx.compile(_post_fn)
        _COMPILED_GDN_POST_CACHE[key] = compiled
        return compiled

    def _forward_mlx(self, x: Any, t_len: int) -> Any:
        if self._tree_meta is not None and t_len >= 2 and self._spec_active:
            proj = self.in_proj_lin(x)
            qkv_raw = proj[:, : self.qkv_dim]
            z_gate = proj[:, self.qkv_dim : self.qkv_dim + self.z_dim].reshape(t_len, self.num_heads, self.dv)
            ab = proj[:, self.qkv_dim + self.z_dim :].astype(mx.float32)
            a_raw = ab[:, : self.num_heads]
            b_raw = ab[:, self.num_heads :]
            k_m1 = self.conv_kernel - 1
            parent_list: list[int] = self._tree_meta["parent_list"]
            conv_src_list: list[list[int]] = self._tree_meta["conv_src_list"]
            cw_t = self.conv_wt_mlx

            qkv_convs = []
            post_cbs = []
            for t in range(t_len):
                taps = conv_src_list[t]
                acc_c = None
                rows_for_cb = []
                for tap_i, s_val in enumerate(taps):
                    row = self._conv_buf[k_m1 + s_val] if s_val < 0 else qkv_raw[s_val]
                    if tap_i >= 1:
                        rows_for_cb.append(row)
                    term = row * cw_t[tap_i]
                    acc_c = term if acc_c is None else (acc_c + term)
                qkv_convs.append(acc_c)
                post_cbs.append(mx.stack(rows_for_cb, axis=0))
            qkv_conv = mx.stack(qkv_convs, axis=0)
            qkv_act = (qkv_conv * mx.sigmoid(qkv_conv)).astype(mx.float32)
            q_all = qkv_act[:, : self.k_total].reshape(t_len, self.num_k_heads, self.dk)
            k_all = qkv_act[:, self.k_total : 2 * self.k_total].reshape(t_len, self.num_k_heads, self.dk)
            v_all = qkv_act[:, 2 * self.k_total :].reshape(t_len, self.num_heads, self.dv)
            q_norm = q_all * mx.rsqrt(mx.sum(q_all * q_all, axis=-1, keepdims=True) + 1e-6) * (self.dk**-0.5)
            k_norm = k_all * mx.rsqrt(mx.sum(k_all * k_all, axis=-1, keepdims=True) + 1e-6)
            if self.kv_rep > 1:
                q_norm = mx.repeat(q_norm, self.kv_rep, axis=1)
                k_norm = mx.repeat(k_norm, self.kv_rep, axis=1)
            sp = mx.logaddexp(mx.zeros_like(a_raw), a_raw + self.dt_bias[None, :])
            alphas_2d = mx.exp(self.neg_exp_a[None, :] * sp)
            betas_2d = mx.sigmoid(b_raw)

            if _USE_TREE_WY and self.dk <= 256 and t_len <= 16 and self._wy_pending is None:
                y_f32, u_wy = metal_gdn_wy_tree_scan(
                    q_norm,
                    k_norm,
                    v_all,
                    alphas_2d,
                    betas_2d,
                    self._state,
                    tree_parent_idx=mx.array(parent_list, dtype=mx.int32),
                )
                self._wy_pending = (u_wy, k_norm, alphas_2d, [self._conv_buf, *post_cbs], self._pos)
                self._pos += t_len
                if self._compiled_post_mlx is not None:
                    y_gated = self._compiled_post_mlx(y_f32, z_gate, self.out_norm.weight)
                    return self.out_proj_lin(y_gated)
                y = y_f32.astype(x.dtype)
            else:
                alphas = alphas_2d[:, :, None, None]
                betas = betas_2d[:, :, None, None]
                node_states: list[Any] = []
                outs = []
                base_pos = self._pos
                for t in range(t_len):
                    p = parent_list[t]
                    st_prev = self._state if p < 0 else node_states[p]
                    decayed = alphas[t] * st_prev
                    kt = k_norm[t]
                    qt = q_norm[t]
                    vt = v_all[t]
                    pred_v = mx.matmul(decayed, kt[..., None]).squeeze(-1)
                    delta_v = vt - pred_v
                    st_cur = decayed + betas[t] * delta_v[..., None] * kt[:, None, :]
                    ot = mx.matmul(st_cur, qt[..., None]).squeeze(-1)
                    node_states.append(st_cur)
                    outs.append(ot)
                    self._ring_states.append((st_cur, post_cbs[t], base_pos + t + 1))
                y = mx.stack(outs, axis=0).astype(x.dtype)
            z_act = mx.sigmoid(z_gate) if self.output_gate_type == "sigmoid" else (z_gate * mx.sigmoid(z_gate))
            if self.per_head_out_norm:
                y_gated = (self.out_norm(y) * z_act).reshape(t_len, self.z_dim)
            else:
                y_gated = self.out_norm((y * z_act).reshape(t_len, self.z_dim))
            return self.out_proj_lin(y_gated)
        proj = self.in_proj_lin(x)
        if self.dk <= 256 and self._compiled_pre_mlx is not None and self._compiled_post_mlx is not None:
            q_norm, k_norm, v_all, alphas_2d, betas_2d, z_gate, padded = self._compiled_pre_mlx(
                proj, self._conv_buf, self.conv_wt_mlx, self.dt_bias, self.neg_exp_a
            )
            if (
                _USE_TREE_WY
                and self._spec_active
                and 2 <= t_len <= 16
                and len(self._ring_states) == 1
                and self._wy_pending is None
            ):
                y_f32, u_wy = metal_gdn_wy_tree_scan(q_norm, k_norm, v_all, alphas_2d, betas_2d, self._state)
                cbs = [self._conv_buf, *(padded[t + 1 : t + self.conv_kernel] for t in range(t_len))]
                self._wy_pending = (u_wy, k_norm, alphas_2d, cbs, self._pos)
                self._pos += t_len
                y_gated = self._compiled_post_mlx(y_f32, z_gate, self.out_norm.weight)
                return self.out_proj_lin(y_gated)
            y_f32, st_out, ring_out = metal_gdn_recurrent_scan(
                q_norm,
                k_norm,
                v_all,
                alphas_2d,
                betas_2d,
                self._state,
                save_ring=self._spec_active,
            )
            if self._spec_active:
                base_pos = self._pos
                for t in range(t_len):
                    cb_t = padded[t + 1 : t + self.conv_kernel]
                    self._ring_states.append((ring_out[t], cb_t, base_pos + t + 1))
            self._pos += t_len
            self._state = st_out
            self._conv_buf = padded[t_len : t_len + self.conv_kernel - 1]
            y_gated = self._compiled_post_mlx(y_f32, z_gate, self.out_norm.weight)
            return self.out_proj_lin(y_gated)

        qkv_raw = proj[:, : self.qkv_dim]
        z_gate = proj[:, self.qkv_dim : self.qkv_dim + self.z_dim].reshape(t_len, self.num_heads, self.dv)
        ab = proj[:, self.qkv_dim + self.z_dim :].astype(mx.float32)
        a_raw = ab[:, : self.num_heads]
        b_raw = ab[:, self.num_heads :]

        padded = mx.concatenate([self._conv_buf, qkv_raw], axis=0)
        cw_t = self.conv_w.T
        qkv_conv = padded[0:t_len] * cw_t[0]
        for k_tap in range(1, self.conv_kernel):
            qkv_conv = qkv_conv + padded[k_tap : k_tap + t_len] * cw_t[k_tap]
        qkv_act = qkv_conv * mx.sigmoid(qkv_conv)

        qk_split = self.k_total
        q_all = qkv_act[:, :qk_split].reshape(t_len, self.num_k_heads, self.dk).astype(mx.float32)
        k_all = qkv_act[:, qk_split : 2 * qk_split].reshape(t_len, self.num_k_heads, self.dk).astype(mx.float32)
        v_all = qkv_act[:, 2 * qk_split :].reshape(t_len, self.num_heads, self.dv).astype(mx.float32)

        q_norm = q_all * mx.rsqrt(mx.sum(q_all * q_all, axis=-1, keepdims=True) + 1e-6) * (self.dk**-0.5)
        k_norm = k_all * mx.rsqrt(mx.sum(k_all * k_all, axis=-1, keepdims=True) + 1e-6)
        if self.kv_rep > 1:
            q_norm = mx.repeat(q_norm, self.kv_rep, axis=1)
            k_norm = mx.repeat(k_norm, self.kv_rep, axis=1)

        sp = mx.logaddexp(mx.zeros_like(a_raw), a_raw + self.dt_bias[None, :])
        alphas_2d = mx.exp(self.neg_exp_a[None, :] * sp)
        betas_2d = mx.sigmoid(b_raw)

        if self.dk <= 256:
            y_f32, st_out, ring_out = metal_gdn_recurrent_scan(
                q_norm,
                k_norm,
                v_all,
                alphas_2d,
                betas_2d,
                self._state,
                save_ring=self._spec_active,
            )
            if self._spec_active:
                base_pos = self._pos
                for t in range(t_len):
                    cb_t = padded[t + 1 : t + self.conv_kernel]
                    self._ring_states.append((ring_out[t], cb_t, base_pos + t + 1))
            self._pos += t_len
            self._state = st_out
            self._conv_buf = padded[t_len : t_len + self.conv_kernel - 1]
            y = y_f32.astype(x.dtype)
        else:
            alphas = alphas_2d[:, :, None, None]
            betas = betas_2d[:, :, None, None]
            st = self._state
            outs = []
            for t in range(t_len):
                decayed = alphas[t] * st
                kt = k_norm[t]
                qt = q_norm[t]
                vt = v_all[t]
                pred_v = mx.matmul(decayed, kt[..., None]).squeeze(-1)
                delta_v = vt - pred_v
                st = decayed + betas[t] * delta_v[..., None] * kt[:, None, :]
                ot = mx.matmul(st, qt[..., None]).squeeze(-1)
                outs.append(ot)
                self._pos += 1
                if self._spec_active:
                    cb_t = padded[t + 1 : t + self.conv_kernel]
                    self._ring_states.append((st, cb_t, self._pos))
            self._state = st
            self._conv_buf = padded[t_len : t_len + self.conv_kernel - 1]
            y = mx.stack(outs, axis=0).astype(x.dtype)

        z_act = mx.sigmoid(z_gate) if self.output_gate_type == "sigmoid" else (z_gate * mx.sigmoid(z_gate))
        if self.per_head_out_norm:
            y_gated = (self.out_norm(y) * z_act).reshape(t_len, self.z_dim)
        else:
            y_gated = self.out_norm((y * z_act).reshape(t_len, self.z_dim))
        return self.out_proj_lin(y_gated)

    def _forward_torch(self, x: Any, t_len: int) -> Any:
        proj = self.in_proj_lin(x)
        use_fused_gdn = (
            HAS_FUSED_TRITON
            and HAS_TRITON
            and x.is_cuda
            and self.conv_kernel == 4
            and self.dk <= 256
            and self.dv > 0
            and (self.dv & (self.dv - 1)) == 0
            and self.per_head_out_norm
            and self.output_gate_type in ("silu", "sigmoid")
            and ((not self._spec_active) or (t_len >= 2 and self._cg_ring_cap > 0 and t_len <= self._cg_ring_cap))
        )
        if use_fused_gdn:
            t_meta = self._tree_meta if (self._spec_active and t_len >= 2) else None
            t_conv_dev = t_meta.get("conv_src_dev") if t_meta is not None else None
            t_par_dev = t_meta.get("parent_dev") if t_meta is not None else None
            ring_cb = self._cg_ring_conv if (self._spec_active and self._cg_ring_cap > 0) else None
            q_norm, k_norm, v_all, alphas_2d, betas_2d = triton_gdn_pre_scan(
                proj,
                self._conv_buf,
                self.conv_wt_th,
                self.dt_bias,
                self.neg_exp_a,
                num_heads=self.num_heads,
                num_k_heads=self.num_k_heads,
                dk=self.dk,
                dv=self.dv,
                conv_kernel=self.conv_kernel,
                ring_conv=ring_cb,
                tree_conv_src=t_conv_dev,
            )
            if self._spec_active and self.use_tree_wy and self._cg_wy_u is not None and t_len <= self._cg_ring_cap:
                self._cg_wy_k[:t_len].copy_(k_norm)
                self._cg_wy_alpha[:t_len].copy_(alphas_2d)
                y_f32, _ = triton_gdn_wy_tree_scan(
                    q_norm,
                    k_norm,
                    v_all,
                    alphas_2d,
                    betas_2d,
                    self._state,
                    tree_parent_idx=t_par_dev,
                    u_dst=self._cg_wy_u[:t_len],
                )
            elif self._spec_active and self._cg_ring_state is not None and t_len <= self._cg_ring_cap:
                self._cg_ring_state[0].copy_(self._state)
                y_f32, _st_out, _ = triton_gdn_recurrent_scan(
                    q_norm,
                    k_norm,
                    v_all,
                    alphas_2d,
                    betas_2d,
                    self._state,
                    save_ring=True,
                    ring_dst=self._cg_ring_state[1 : t_len + 1],
                    tree_parent_idx=t_par_dev,
                    in_place_state=False,
                )
            else:
                y_f32, _st_out, _ = triton_gdn_recurrent_scan(
                    q_norm,
                    k_norm,
                    v_all,
                    alphas_2d,
                    betas_2d,
                    self._state,
                    save_ring=False,
                    in_place_state=True,
                )
            self._pos += t_len
            y_gated = triton_gdn_out_norm_silu(
                y_f32,
                proj,
                self.out_norm.weight,
                self.out_norm.eps,
                self.qkv_dim,
                self.num_heads,
                self.dv,
                output_gate_type=self.output_gate_type,
            )
            return self.out_proj_lin(y_gated)

        use_static_wy = (
            self._spec_active
            and self.use_tree_wy
            and t_len >= 2
            and self._cg_ring_cap > 0
            and t_len <= self._cg_ring_cap
            and self._cg_wy_u is not None
        )
        use_static_ring = (
            self._spec_active
            and t_len >= 2
            and self._cg_ring_cap > 0
            and t_len <= self._cg_ring_cap
            and self._cg_ring_state is not None
        )
        if self._spec_active and (not use_static_wy) and (not use_static_ring) and not self._ring_states:
            # Ensure base snapshot `(S_0, conv_0, pos_0)` is at slot 0 whenever falling back from `_cg_ring_cap`
            # (e.g. sequential `t_len == 1` RSS/BitPlane-Hi self-drafting or `t_len > _cg_ring_cap`).
            self._ring_states.append(self._clone_pair())

        qkv_raw = proj[:, : self.qkv_dim]
        z_gate = proj[:, self.qkv_dim : self.qkv_dim + self.z_dim].reshape(t_len, self.num_heads, self.dv)
        ab = proj[:, self.qkv_dim + self.z_dim :].to(torch.float32)
        a_raw = ab[:, : self.num_heads]
        b_raw = ab[:, self.num_heads :]

        t_meta = self._tree_meta if (self._spec_active and t_len >= 2) else None
        if t_meta is not None and "conv_src_list" in t_meta:
            k_m1 = self.conv_kernel - 1
            cw_t = self.conv_w.T
            conv_src_list: list[list[int]] = t_meta["conv_src_list"]
            parent_list: list[int] = t_meta["parent_list"]
            qkv_convs = []
            post_cbs = []
            for t in range(t_len):
                taps = conv_src_list[t]
                acc_c = torch.zeros((self.qkv_dim,), device=x.device, dtype=x.dtype)
                rows_cb = []
                for tap_i, s_val in enumerate(taps):
                    row = self._conv_buf[k_m1 + s_val] if s_val < 0 else qkv_raw[s_val]
                    if tap_i >= 1:
                        rows_cb.append(row)
                    term = row * cw_t[tap_i]
                    acc_c = term if tap_i == 0 else (acc_c + term)
                qkv_convs.append(acc_c)
                post_cbs.append(torch.stack(rows_cb, dim=0))
            qkv_conv = torch.stack(qkv_convs, dim=0)
            qkv_act = F.silu(qkv_conv)
            qk_split = self.k_total
            q_all = qkv_act[:, :qk_split].reshape(t_len, self.num_k_heads, self.dk).to(torch.float32)
            k_all = qkv_act[:, qk_split : 2 * qk_split].reshape(t_len, self.num_k_heads, self.dk).to(torch.float32)
            v_all = qkv_act[:, 2 * qk_split :].reshape(t_len, self.num_heads, self.dv).to(torch.float32)
            q_norm = F.normalize(q_all, p=2.0, dim=-1, eps=1e-6) * (self.dk**-0.5)
            k_norm = F.normalize(k_all, p=2.0, dim=-1, eps=1e-6)
            if self.kv_rep > 1:
                q_norm = q_norm.repeat_interleave(self.kv_rep, dim=1)
                k_norm = k_norm.repeat_interleave(self.kv_rep, dim=1)
            sp = F.softplus(a_raw + self.dt_bias[None, :])
            alphas_2d_t = torch.exp(self.neg_exp_a[None, :] * sp)
            betas_2d_t = torch.sigmoid(b_raw)
            if use_static_wy:
                t_par_dev = t_meta.get("parent_dev")
                if t_par_dev is None:
                    t_par_dev = torch.tensor(parent_list, device=x.device, dtype=torch.int32)
                self._cg_wy_k[:t_len].copy_(k_norm)
                self._cg_wy_alpha[:t_len].copy_(alphas_2d_t)
                y_f32, _ = triton_gdn_wy_tree_scan(
                    q_norm,
                    k_norm,
                    v_all,
                    alphas_2d_t,
                    betas_2d_t,
                    self._state,
                    tree_parent_idx=t_par_dev,
                    u_dst=self._cg_wy_u[:t_len],
                )
                for t in range(t_len):
                    self._cg_ring_conv[t + 1].copy_(post_cbs[t])
                self._pos += t_len
                y = y_f32.to(x.dtype)
            else:
                alphas = alphas_2d_t[:, :, None, None]
                betas = betas_2d_t[:, :, None, None]
                node_states: list[Any] = []
                outs = []
                base_pos = self._pos
                for t in range(t_len):
                    p = parent_list[t]
                    st_prev = self._state if p < 0 else node_states[p]
                    decayed = alphas[t] * st_prev
                    kt = k_norm[t]
                    qt = q_norm[t]
                    vt = v_all[t]
                    pred_v = torch.bmm(decayed, kt.unsqueeze(-1)).squeeze(-1)
                    delta_v = vt - pred_v
                    st_cur = decayed + betas[t] * delta_v.unsqueeze(-1) * kt.unsqueeze(1)
                    ot = torch.bmm(st_cur, qt.unsqueeze(-1)).squeeze(-1)
                    node_states.append(st_cur)
                    outs.append(ot)
                    if use_static_ring:
                        self._cg_ring_state[t + 1].copy_(st_cur)
                        self._cg_ring_conv[t + 1].copy_(post_cbs[t])
                    else:
                        self._ring_states.append((st_cur.clone(), post_cbs[t].clone(), base_pos + t + 1))
                self._pos += t_len
                y = torch.stack(outs, dim=0).to(x.dtype)
            z_act = torch.sigmoid(z_gate) if self.output_gate_type == "sigmoid" else F.silu(z_gate)
            if self.per_head_out_norm:
                y_gated = (self.out_norm(y) * z_act).reshape(t_len, self.z_dim)
            else:
                y_gated = self.out_norm((y * z_act).reshape(t_len, self.z_dim))
            return self.out_proj_lin(y_gated)

        padded = torch.cat([self._conv_buf, qkv_raw], dim=0)
        cw_t = self.conv_w.T
        qkv_conv = padded[0:t_len] * cw_t[0]
        for k_tap in range(1, self.conv_kernel):
            qkv_conv = qkv_conv + padded[k_tap : k_tap + t_len] * cw_t[k_tap]
        qkv_act = F.silu(qkv_conv)

        qk_split = self.k_total
        q_all = qkv_act[:, :qk_split].reshape(t_len, self.num_k_heads, self.dk).to(torch.float32)
        k_all = qkv_act[:, qk_split : 2 * qk_split].reshape(t_len, self.num_k_heads, self.dk).to(torch.float32)
        v_all = qkv_act[:, 2 * qk_split :].reshape(t_len, self.num_heads, self.dv).to(torch.float32)

        q_norm = F.normalize(q_all, p=2.0, dim=-1, eps=1e-6) * (self.dk**-0.5)
        k_norm = F.normalize(k_all, p=2.0, dim=-1, eps=1e-6)
        if self.kv_rep > 1:
            q_norm = q_norm.repeat_interleave(self.kv_rep, dim=1)
            k_norm = k_norm.repeat_interleave(self.kv_rep, dim=1)

        sp = F.softplus(a_raw + self.dt_bias[None, :])
        alphas_2d = torch.exp(self.neg_exp_a[None, :] * sp)
        betas_2d = torch.sigmoid(b_raw)

        if use_static_wy:
            self._cg_wy_k[:t_len].copy_(k_norm)
            self._cg_wy_alpha[:t_len].copy_(alphas_2d)
            y_f32, _ = triton_gdn_wy_tree_scan(
                q_norm,
                k_norm,
                v_all,
                alphas_2d,
                betas_2d,
                self._state,
                u_dst=self._cg_wy_u[:t_len],
            )
            for t in range(t_len):
                self._cg_ring_conv[t + 1].copy_(padded[t + 1 : t + self.conv_kernel])
            self._pos += t_len
            y = y_f32.to(x.dtype)
        elif HAS_TRITON and x.is_cuda and self.dk <= 256:
            y_f32, st_out, ring_out = triton_gdn_recurrent_scan(
                q_norm,
                k_norm,
                v_all,
                alphas_2d,
                betas_2d,
                self._state,
                save_ring=self._spec_active,
            )
            if self._spec_active and ring_out is not None:
                if use_static_ring:
                    self._cg_ring_state[1 : t_len + 1].copy_(ring_out)
                    for t in range(t_len):
                        self._cg_ring_conv[t + 1].copy_(padded[t + 1 : t + self.conv_kernel])
                else:
                    base_pos = self._pos
                    for t in range(t_len):
                        cb_t = padded[t + 1 : t + self.conv_kernel].clone()
                        self._ring_states.append((ring_out[t], cb_t, base_pos + t + 1))
            self._pos += t_len
            if not use_static_ring:
                self._state.copy_(st_out)
                self._conv_buf.copy_(padded[t_len : t_len + self.conv_kernel - 1])
            y = y_f32.to(x.dtype)
        else:
            alphas = alphas_2d[:, :, None, None]
            betas = betas_2d[:, :, None, None]
            st = self._state
            outs = []
            for t in range(t_len):
                decayed = alphas[t] * st
                kt = k_norm[t]
                qt = q_norm[t]
                vt = v_all[t]
                pred_v = torch.bmm(decayed, kt.unsqueeze(-1)).squeeze(-1)
                delta_v = vt - pred_v
                st = decayed + betas[t] * delta_v.unsqueeze(-1) * kt.unsqueeze(1)
                ot = torch.bmm(st, qt.unsqueeze(-1)).squeeze(-1)
                outs.append(ot)
                self._pos += 1
                if self._spec_active:
                    cb_t = padded[t + 1 : t + self.conv_kernel].clone()
                    if use_static_ring:
                        self._cg_ring_state[t + 1].copy_(st)
                        self._cg_ring_conv[t + 1].copy_(cb_t)
                    else:
                        self._ring_states.append((st.clone(), cb_t, self._pos))
            if not use_static_ring:
                self._state = st
                self._conv_buf = padded[t_len : t_len + self.conv_kernel - 1].clone()
            y = torch.stack(outs, dim=0).to(x.dtype)

        z_act = torch.sigmoid(z_gate) if self.output_gate_type == "sigmoid" else F.silu(z_gate)
        if self.per_head_out_norm:
            y_gated = (self.out_norm(y) * z_act).reshape(t_len, self.z_dim)
        else:
            y_gated = self.out_norm((y * z_act).reshape(t_len, self.z_dim))
        return self.out_proj_lin(y_gated)
