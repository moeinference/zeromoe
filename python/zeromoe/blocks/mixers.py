"""Composable Sequence Mixers (`GatedDeltaNet`, `QwenSparseAttention` / `QSA`, `StandardGQA`).

Supports both Apple Silicon (`mlx`) and CUDA/CPU (`torch`) backends with a unified
zero-replay speculative ring-buffer rollback and `HybridStateCache` snapshot protocol.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from zeromoe.kernels import (
    HAS_MLX,
    HAS_TORCH,
    HAS_TRITON,
    metal_gdn_recurrent_scan,
    triton_gdn_recurrent_scan,
)

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch
    import torch.nn.functional as F


def preferred_torch_dtype(device: Any = None) -> Any:
    """Return `torch.bfloat16` on CUDA `sm_80+` (prevents 400B FP16 overflow at 0 speed cost), else `float16`."""
    if not HAS_TORCH:
        return None
    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            return torch.bfloat16
    return torch.float16


class MLXDenseLinear:
    """Fast MLX linear layer auto-using 4-bit `mx.quantized_matmul` on real models (`in_dim >= 512`)."""

    def __init__(
        self,
        weight: np.ndarray | None = None,
        *,
        prepacked: tuple[Any, Any, Any] | None = None,
    ) -> None:
        if prepacked is not None:
            self.is_quant = True
            self.qw, self.scales, self.biases = prepacked
            self.wt = None
            return
        assert weight is not None
        out_d, in_d = weight.shape
        if in_d >= 512 and (in_d % 64 == 0) and out_d >= 64:
            self.is_quant = True
            w_mx = mx.array(weight.astype(np.float16))
            self.qw, self.scales, self.biases = mx.quantize(w_mx, group_size=64, bits=4)
            mx.eval(self.qw, self.scales, self.biases)
            self.wt = None
        else:
            self.is_quant = False
            self.wt = mx.array(weight.T.astype(np.float16))
            self.qw = self.scales = self.biases = None

    def __call__(self, x: Any) -> Any:
        if self.is_quant:
            return mx.quantized_matmul(
                x,
                self.qw,
                self.scales,
                self.biases,
                transpose=True,
                group_size=64,
                bits=4,
            )
        return mx.matmul(x, self.wt)

    def take_rows(self, row_ids: Any) -> MLXDenseLinear:
        if self.is_quant:
            sub_q = mx.take(self.qw, row_ids, axis=0)
            sub_s = mx.take(self.scales, row_ids, axis=0)
            sub_b = mx.take(self.biases, row_ids, axis=0)
            mx.eval(sub_q, sub_s, sub_b)
            return MLXDenseLinear(prepacked=(sub_q, sub_s, sub_b))
        sub_wt = mx.take(self.wt, row_ids, axis=1)
        mx.eval(sub_wt)
        inst = MLXDenseLinear.__new__(MLXDenseLinear)
        inst.is_quant = False
        inst.wt = sub_wt
        inst.qw = inst.scales = inst.biases = None
        return inst


class RMSNorm:
    """Backend-agnostic RMSNorm supporting standard (`w * norm(x)`) and Qwen (`(1 + w) * norm(x)`)."""

    def __init__(
        self,
        weight: np.ndarray,
        *,
        eps: float = 1e-6,
        unit_offset: bool = False,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.eps = float(eps)
        self.unit_offset = unit_offset
        self.backend = backend
        w_f32 = weight.astype(np.float32)
        if unit_offset and float(np.mean(w_f32)) < 0.35:
            w_f32 = w_f32 + 1.0
        self.weight_np = w_f32
        if backend == "mlx":
            self.weight = mx.array(w_f32.astype(np.float16))
        else:
            self.weight = torch.as_tensor(w_f32, device=device, dtype=preferred_torch_dtype(device))

    def __call__(self, x: Any) -> Any:
        if self.backend == "mlx":
            return mx.fast.rms_norm(x, self.weight, self.eps)
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + self.eps)
        return normed.to(x.dtype) * self.weight


def _apply_rope_1d_mlx(
    x: Any,
    positions: Any,
    head_dim: int,
    theta: float = 1000000.0,
    rotary_dim: int | None = None,
) -> Any:
    """Apply 1D RoPE to `[T, H, D]` in MLX (supports partial rotary_dim <= head_dim)."""
    r_dim = head_dim if rotary_dim is None else int(rotary_dim)
    half = r_dim // 2
    freqs = mx.exp(-math.log(theta) * (mx.arange(0, half, dtype=mx.float32) / float(half)))
    angles = positions[:, None].astype(mx.float32) * freqs[None, :]  # [T, half]
    cos = mx.cos(angles)[:, None, :].astype(x.dtype)
    sin = mx.sin(angles)[:, None, :].astype(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out_rot = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    if 2 * half < head_dim:
        return mx.concatenate([out_rot, x[..., 2 * half :]], axis=-1)
    return out_rot


def _apply_rope_1d_torch(
    x: Any,
    positions: Any,
    head_dim: int,
    theta: float = 1000000.0,
    rotary_dim: int | None = None,
) -> Any:
    """Apply 1D RoPE to `[T, H, D]` in PyTorch (supports partial rotary_dim <= head_dim)."""
    r_dim = head_dim if rotary_dim is None else int(rotary_dim)
    half = r_dim // 2
    inv_freq = torch.exp(-math.log(theta) * (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    angles = positions[:, None].to(torch.float32) * inv_freq[None, :]
    cos = torch.cos(angles)[:, None, :].to(x.dtype)
    sin = torch.sin(angles)[:, None, :].to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    if 2 * half < head_dim:
        return torch.cat([out_rot, x[..., 2 * half :]], dim=-1)
    return out_rot


class SequenceMixer(ABC):
    """Abstract base interface for `GatedDeltaNetMixer`, `QwenSparseAttentionMixer`, and `StandardGQAMixer`."""

    backend: str

    @abstractmethod
    def reset_state(self) -> None:
        """Clear recurrent or KV cache state."""

    @abstractmethod
    def seq_len(self) -> int:
        """Current committed sequence position."""

    @abstractmethod
    def begin_speculative(self) -> None:
        """Mark start of an `M`-token speculative verify step (`1 <= M <= 16`)."""

    @abstractmethod
    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        """Commit `0 <= n_accepted <= total_verified` tokens in O(1) without MoE or mixer replay."""

    @abstractmethod
    def export_state(self) -> Any:
        """Clone/reference state for `HybridStateCache` prefix checkpointing."""

    @abstractmethod
    def import_state(self, state: Any) -> None:
        """Restore state from `HybridStateCache` prefix checkpoint."""

    @abstractmethod
    def forward(self, x: Any) -> Any:
        """Process `[T, hidden_dim]` and advance internal state by `T` tokens."""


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
        in_proj_w: np.ndarray,
        conv_w: np.ndarray,
        out_norm_w: np.ndarray,
        out_proj_w: np.ndarray,
        num_k_heads: int | None = None,
        dt_bias: np.ndarray | None = None,
        a_log: np.ndarray | None = None,
        conv_kernel: int = 4,
        rms_norm_eps: float = 1e-6,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads  # num_v_heads
        self.num_k_heads = int(num_k_heads) if num_k_heads is not None else num_heads
        self.dk = head_k_dim
        self.dv = head_v_dim
        self.conv_kernel = conv_kernel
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
            self.in_proj_lin = MLXDenseLinear(in_proj_w)
            self.conv_w = mx.array(conv_w.reshape(self.qkv_dim, conv_kernel).astype(np.float16))
            self.out_norm = RMSNorm(out_norm_w, eps=rms_norm_eps, backend="mlx")
            self.out_proj_lin = MLXDenseLinear(out_proj_w)
            self.dt_bias = mx.array(dt_b)
            self.neg_exp_a = mx.array(-np.exp(a_lg))
        else:
            dt = preferred_torch_dtype(device)
            self._torch_dtype = dt
            self.in_proj_wt = torch.as_tensor(in_proj_w.T, device=device, dtype=dt)
            self.conv_w = torch.as_tensor(conv_w.reshape(self.qkv_dim, conv_kernel), device=device, dtype=dt)
            self.out_norm = RMSNorm(out_norm_w, eps=rms_norm_eps, backend="torch", device=device)
            self.out_proj_wt = torch.as_tensor(out_proj_w.T, device=device, dtype=dt)
            self.dt_bias = torch.as_tensor(dt_b, device=device, dtype=torch.float32)
            self.neg_exp_a = torch.as_tensor(-np.exp(a_lg), device=device, dtype=torch.float32)

        self._spec_active = False
        self._ring_states: list[tuple[Any, Any, int]] = []
        self.reset_state()

    def reset_state(self) -> None:
        self._pos = 0
        self._ring_states.clear()
        self._spec_active = False
        if self.backend == "mlx":
            self._state = mx.zeros((self.num_heads, self.dv, self.dk), dtype=mx.float32)
            self._conv_buf = mx.zeros((self.conv_kernel - 1, self.qkv_dim), dtype=mx.float16)
        else:
            if hasattr(self, "_state") and self._state is not None and self._state.device == self.device:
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
            # mx.array is immutable on functional ops -> O(1) zero-copy reference!
            return (self._state, self._conv_buf, self._pos)
        return (self._state.clone(), self._conv_buf.clone(), self._pos)

    def begin_speculative(self) -> None:
        self._spec_active = True
        self._ring_states = [self._clone_pair()]

    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        if not self._spec_active:
            return
        if n_accepted < 0 or n_accepted > total_verified:
            raise ValueError(f"Invalid n_accepted={n_accepted} vs total_verified={total_verified}")
        if n_accepted < total_verified and n_accepted < len(self._ring_states):
            st, cb, pos = self._ring_states[n_accepted]
            if self.backend == "mlx":
                self._state, self._conv_buf, self._pos = st, cb, pos
            else:
                self._state.copy_(st)
                self._conv_buf.copy_(cb)
                self._pos = pos
        self._ring_states.clear()
        self._spec_active = False

    def export_state(self) -> Any:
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

    def _forward_mlx(self, x: Any, t_len: int) -> Any:
        proj = self.in_proj_lin(x)  # [T, qkv + z + 2H]
        qkv_raw = proj[:, : self.qkv_dim]
        z_gate = proj[:, self.qkv_dim : self.qkv_dim + self.z_dim].reshape(t_len, self.num_heads, self.dv)
        ab = proj[:, self.qkv_dim + self.z_dim :].astype(mx.float32)
        a_raw = ab[:, : self.num_heads]
        b_raw = ab[:, self.num_heads :]

        # Vectorized zero-loop causal depthwise conv1d + SiLU over [conv_buf; qkv_raw]
        padded = mx.concatenate([self._conv_buf, qkv_raw], axis=0)  # [K-1 + T, qkv_dim]
        cw_t = self.conv_w.T  # [K, qkv_dim]
        qkv_conv = padded[0:t_len] * cw_t[0]
        for k_tap in range(1, self.conv_kernel):
            qkv_conv = qkv_conv + padded[k_tap : k_tap + t_len] * cw_t[k_tap]
        qkv_act = qkv_conv * mx.sigmoid(qkv_conv)

        # Split q, k, v and L2-normalize q, k
        qk_split = self.k_total
        q_all = qkv_act[:, :qk_split].reshape(t_len, self.num_k_heads, self.dk).astype(mx.float32)
        k_all = qkv_act[:, qk_split : 2 * qk_split].reshape(t_len, self.num_k_heads, self.dk).astype(mx.float32)
        v_all = qkv_act[:, 2 * qk_split :].reshape(t_len, self.num_heads, self.dv).astype(mx.float32)

        q_norm = q_all * mx.rsqrt(mx.sum(q_all * q_all, axis=-1, keepdims=True) + 1e-6) * (self.dk**-0.5)
        k_norm = k_all * mx.rsqrt(mx.sum(k_all * k_all, axis=-1, keepdims=True) + 1e-6)
        if self.kv_rep > 1:
            q_norm = mx.repeat(q_norm, self.kv_rep, axis=1)
            k_norm = mx.repeat(k_norm, self.kv_rep, axis=1)

        # Decay alpha = exp(-exp(A_log) * softplus(a + dt_bias)), update rate beta = sigmoid(b)
        sp = mx.logaddexp(mx.zeros_like(a_raw), a_raw + self.dt_bias[None, :])
        alphas_2d = mx.exp(self.neg_exp_a[None, :] * sp)  # [T, H]
        betas_2d = mx.sigmoid(b_raw)  # [T, H]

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

        z_silu = z_gate * mx.sigmoid(z_gate)
        if self.per_head_out_norm:
            y_gated = (self.out_norm(y) * z_silu).reshape(t_len, self.z_dim)
        else:
            y_gated = self.out_norm((y * z_silu).reshape(t_len, self.z_dim))
        return self.out_proj_lin(y_gated)

    def _forward_torch(self, x: Any, t_len: int) -> Any:
        proj = x @ self.in_proj_wt
        qkv_raw = proj[:, : self.qkv_dim]
        z_gate = proj[:, self.qkv_dim : self.qkv_dim + self.z_dim].reshape(t_len, self.num_heads, self.dv)
        ab = proj[:, self.qkv_dim + self.z_dim :].to(torch.float32)
        a_raw = ab[:, : self.num_heads]
        b_raw = ab[:, self.num_heads :]

        padded = torch.cat([self._conv_buf, qkv_raw], dim=0)
        cw_t = self.conv_w.T  # [K, qkv_dim]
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

        if HAS_TRITON and x.is_cuda and self.dk <= 256:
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
                base_pos = self._pos
                for t in range(t_len):
                    cb_t = padded[t + 1 : t + self.conv_kernel].clone()
                    self._ring_states.append((ring_out[t], cb_t, base_pos + t + 1))
            self._pos += t_len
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
                    self._ring_states.append((st.clone(), cb_t, self._pos))
            self._state = st
            self._conv_buf = padded[t_len : t_len + self.conv_kernel - 1].clone()
            y = torch.stack(outs, dim=0).to(x.dtype)

        if self.per_head_out_norm:
            y_gated = (self.out_norm(y) * F.silu(z_gate)).reshape(t_len, self.z_dim)
        else:
            y_gated = self.out_norm((y * F.silu(z_gate)).reshape(t_len, self.z_dim))
        return y_gated @ self.out_proj_wt


class StandardGQAMixer(SequenceMixer):
    """Grouped-Query Attention (`Qwen3`, `Qwen3.6`, `MiMo` SW+Full, `OLMoE`) with O(1) KV cursor trim."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        q_proj_w: np.ndarray,
        k_proj_w: np.ndarray,
        v_proj_w: np.ndarray,
        o_proj_w: np.ndarray,
        q_norm_w: np.ndarray | None = None,
        k_norm_w: np.ndarray | None = None,
        has_output_gate: bool = False,
        sliding_window: int | None = None,
        rope_theta: float = 1000000.0,
        rotary_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        unit_offset_rmsnorm: bool = False,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.has_output_gate = has_output_gate
        self.sliding_window = sliding_window
        self.rope_theta = float(rope_theta)
        self.rotary_dim = rotary_dim
        self.scale = head_dim**-0.5
        self.backend = backend
        self.device = device
        self.q_norm_flat = q_norm_w is not None and int(q_norm_w.shape[0]) == num_q_heads * head_dim
        self.k_norm_flat = k_norm_w is not None and int(k_norm_w.shape[0]) == num_kv_heads * head_dim

        if backend == "mlx":
            self.q_lin = MLXDenseLinear(q_proj_w)
            self.k_lin = MLXDenseLinear(k_proj_w)
            self.v_lin = MLXDenseLinear(v_proj_w)
            self.o_lin = MLXDenseLinear(o_proj_w)
            self.q_norm = (
                RMSNorm(q_norm_w, eps=rms_norm_eps, unit_offset=unit_offset_rmsnorm, backend="mlx")
                if q_norm_w is not None
                else None
            )
            self.k_norm = (
                RMSNorm(k_norm_w, eps=rms_norm_eps, unit_offset=unit_offset_rmsnorm, backend="mlx")
                if k_norm_w is not None
                else None
            )
            self._inv_freq: Any = None
        else:
            dt = preferred_torch_dtype(device)
            self._torch_dtype = dt
            self.q_wt = torch.as_tensor(q_proj_w.T, device=device, dtype=dt)
            self.k_wt = torch.as_tensor(k_proj_w.T, device=device, dtype=dt)
            self.v_wt = torch.as_tensor(v_proj_w.T, device=device, dtype=dt)
            self.o_wt = torch.as_tensor(o_proj_w.T, device=device, dtype=dt)
            self.q_norm = (
                RMSNorm(q_norm_w, eps=rms_norm_eps, unit_offset=unit_offset_rmsnorm, backend="torch", device=device)
                if q_norm_w is not None
                else None
            )
            self.k_norm = (
                RMSNorm(k_norm_w, eps=rms_norm_eps, unit_offset=unit_offset_rmsnorm, backend="torch", device=device)
                if k_norm_w is not None
                else None
            )
            r_dim = head_dim if rotary_dim is None else int(rotary_dim)
            half = r_dim // 2
            self._inv_freq = torch.exp(
                -math.log(self.rope_theta) * (torch.arange(0, half, device=device, dtype=torch.float32) / float(half))
            )

        self._static_kv_cap: int = 0
        self._kv_pos_gpu: Any = None
        self._k_idx_static: Any = None
        self._spec_start_len: int | None = None
        self.reset_state()

    def reset_state(self) -> None:
        if self._static_kv_cap > 0 and self.backend == "torch":
            if self._k_cache is not None:
                self._k_cache.zero_()
                self._v_cache.zero_()
            if self._kv_pos_gpu is not None:
                self._kv_pos_gpu.zero_()
        else:
            self._k_cache: Any = None
            self._v_cache: Any = None
        self._kv_len = 0
        self._spec_start_len = None

    def enable_static_kv(self, max_seq_len: int) -> None:
        """Pre-allocate fixed-address KV cache + GPU cursor for zero-sync Whole-Model `CUDAGraph` replay."""
        if self.backend != "torch":
            return
        cap = int(max_seq_len)
        nk = torch.zeros((cap, self.num_kv_heads, self.head_dim), device=self.device, dtype=self._torch_dtype)
        nv = torch.zeros((cap, self.num_kv_heads, self.head_dim), device=self.device, dtype=self._torch_dtype)
        if self._k_cache is not None and self._kv_len > 0:
            n_copy = min(self._kv_len, cap)
            nk[:n_copy].copy_(self._k_cache[:n_copy])
            nv[:n_copy].copy_(self._v_cache[:n_copy])
        self._k_cache = nk
        self._v_cache = nv
        self._static_kv_cap = cap
        self._kv_pos_gpu = torch.tensor([self._kv_len], device=self.device, dtype=torch.int64)
        self._k_idx_static = torch.arange(cap, device=self.device, dtype=torch.int64)[None, :]

    def seq_len(self) -> int:
        return self._kv_len

    def begin_speculative(self) -> None:
        self._spec_start_len = self._kv_len

    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        if self._spec_start_len is None:
            return
        self._kv_len = self._spec_start_len + n_accepted
        if self._kv_pos_gpu is not None:
            self._kv_pos_gpu.fill_(self._kv_len)
        self._spec_start_len = None

    def export_state(self) -> Any:
        if self._kv_len == 0 or self._k_cache is None:
            return (None, None, 0)
        if self.backend == "mlx":
            return (self._k_cache[: self._kv_len] * 1, self._v_cache[: self._kv_len] * 1, self._kv_len)
        return (self._k_cache[: self._kv_len].clone(), self._v_cache[: self._kv_len].clone(), self._kv_len)

    def import_state(self, state: Any) -> None:
        k_c, v_c, kv_len = state
        if kv_len == 0 or k_c is None:
            self.reset_state()
            return
        if self.backend == "mlx":
            cap = max(int(kv_len) + 64, 256)
            nk = mx.zeros((cap, self.num_kv_heads, self.head_dim), dtype=k_c.dtype)
            nv = mx.zeros((cap, self.num_kv_heads, self.head_dim), dtype=v_c.dtype)
            nk[: int(kv_len)] = k_c
            nv[: int(kv_len)] = v_c
            self._k_cache = nk
            self._v_cache = nv
        else:
            if self._static_kv_cap > 0 and int(kv_len) <= self._static_kv_cap:
                self._k_cache[: int(kv_len)].copy_(k_c)
                self._v_cache[: int(kv_len)].copy_(v_c)
                if self._kv_pos_gpu is not None:
                    self._kv_pos_gpu.fill_(int(kv_len))
            else:
                self._k_cache = k_c.clone()
                self._v_cache = v_c.clone()
                self._static_kv_cap = 0
                self._kv_pos_gpu = None
                self._k_idx_static = None
        self._kv_len = int(kv_len)
        self._spec_start_len = None

    def _append_kv_mlx(self, k_new: Any, v_new: Any) -> tuple[Any, Any, int]:
        start = self._kv_len
        t_len = int(k_new.shape[0])
        need = start + t_len
        if self._k_cache is None or int(self._k_cache.shape[0]) < need:
            cur_cap = 0 if self._k_cache is None else int(self._k_cache.shape[0])
            cap = max(need + 64, 256 if cur_cap == 0 else cur_cap * 2)
            nk = mx.zeros((cap, self.num_kv_heads, self.head_dim), dtype=k_new.dtype)
            nv = mx.zeros((cap, self.num_kv_heads, self.head_dim), dtype=v_new.dtype)
            if self._k_cache is not None and start > 0:
                nk[:start] = self._k_cache[:start]
                nv[:start] = self._v_cache[:start]
            self._k_cache, self._v_cache = nk, nv
        self._k_cache[start:need] = k_new
        self._v_cache[start:need] = v_new
        self._kv_len = need
        return self._k_cache[:need], self._v_cache[:need], start

    def _append_kv_torch(self, k_new: Any, v_new: Any) -> tuple[Any, Any, int]:
        start = self._kv_len
        t_len = int(k_new.shape[0])
        need = start + t_len
        if self._k_cache is None or self._k_cache.shape[0] < need:
            cap = max(need, 256 if self._k_cache is None else self._k_cache.shape[0] * 2)
            nk = torch.empty((cap, self.num_kv_heads, self.head_dim), device=self.device, dtype=k_new.dtype)
            nv = torch.empty((cap, self.num_kv_heads, self.head_dim), device=self.device, dtype=v_new.dtype)
            if self._k_cache is not None and start > 0:
                nk[:start].copy_(self._k_cache[:start])
                nv[:start].copy_(self._v_cache[:start])
            self._k_cache, self._v_cache = nk, nv
        self._k_cache[start:need].copy_(k_new)
        self._v_cache[start:need].copy_(v_new)
        self._kv_len = need
        return self._k_cache[:need], self._v_cache[:need], start

    def forward(self, x: Any) -> Any:
        t_len = int(x.shape[0])
        if self.backend == "mlx":
            q_raw = self.q_lin(x)
            if self.has_output_gate:
                qg = q_raw.reshape(t_len, self.num_q_heads, 2 * self.head_dim)
                q = qg[..., : self.head_dim]
                gate = qg[..., self.head_dim :]
            else:
                if self.q_norm is not None and self.q_norm_flat:
                    q_raw = self.q_norm(q_raw)
                q = q_raw.reshape(t_len, self.num_q_heads, self.head_dim)
                gate = None
            k_raw = self.k_lin(x)
            if self.k_norm is not None and self.k_norm_flat:
                k_raw = self.k_norm(k_raw)
            k = k_raw.reshape(t_len, self.num_kv_heads, self.head_dim)
            v = self.v_lin(x).reshape(t_len, self.num_kv_heads, self.head_dim)
            if self.q_norm is not None and not self.q_norm_flat:
                q = self.q_norm(q)
            if self.k_norm is not None and not self.k_norm_flat:
                k = self.k_norm(k)

            # Fused Metal C++ RoPE (`mx.fast.rope` expects [B, H, T, D])
            r_dim = self.head_dim if self.rotary_dim is None else int(self.rotary_dim)
            q_b = mx.fast.rope(
                mx.transpose(q, (1, 0, 2))[None, ...],
                dims=r_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=self._kv_len,
            )
            k_rot = mx.fast.rope(
                mx.transpose(k, (1, 0, 2))[None, ...],
                dims=r_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=self._kv_len,
            )
            k = mx.transpose(k_rot[0], (1, 0, 2))
            k_all, v_all, start = self._append_kv_mlx(k, v)
            total_s = self._kv_len

            if self.sliding_window is not None and total_s > self.sliding_window + t_len:
                win_start = max(0, start - self.sliding_window + 1)
                k_all = k_all[win_start:]
                v_all = v_all[win_start:]
            else:
                win_start = 0

            # Shapes for fast SDPA: [1, H, T, D] and [1, H_kv, S, D]
            k_b = mx.transpose(k_all, (1, 0, 2))[None, ...]
            v_b = mx.transpose(v_all, (1, 0, 2))[None, ...]

            if t_len == 1 and self.sliding_window is None:
                attn = mx.fast.scaled_dot_product_attention(q_b, k_b, v_b, scale=self.scale)
            else:
                q_idx = mx.arange(start, start + t_len)[:, None]
                k_idx = mx.arange(win_start, total_s)[None, :]
                valid = k_idx <= q_idx
                if self.sliding_window is not None:
                    valid = valid & ((q_idx - k_idx) < self.sliding_window)
                mask = mx.where(valid, mx.array(0.0, dtype=q.dtype), mx.array(-1e4, dtype=q.dtype))
                attn = mx.fast.scaled_dot_product_attention(q_b, k_b, v_b, scale=self.scale, mask=mask[None, None])

            out = mx.transpose(attn[0], (1, 0, 2))  # [T, H, D]
            if gate is not None:
                out = out * mx.sigmoid(gate)
            return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

        # PyTorch backend
        q_raw = x @ self.q_wt
        if self.has_output_gate:
            qg = q_raw.reshape(t_len, self.num_q_heads, 2 * self.head_dim)
            q = qg[..., : self.head_dim]
            gate = qg[..., self.head_dim :]
        else:
            if self.q_norm is not None and self.q_norm_flat:
                q_raw = self.q_norm(q_raw)
            q = q_raw.reshape(t_len, self.num_q_heads, self.head_dim)
            gate = None
        k_raw = x @ self.k_wt
        if self.k_norm is not None and self.k_norm_flat:
            k_raw = self.k_norm(k_raw)
        k = k_raw.reshape(t_len, self.num_kv_heads, self.head_dim)
        v = (x @ self.v_wt).reshape(t_len, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None and not self.q_norm_flat:
            q = self.q_norm(q)
        if self.k_norm is not None and not self.k_norm_flat:
            k = self.k_norm(k)

        if self._static_kv_cap > 0 and (self._kv_len + t_len) <= self._static_kv_cap and self._kv_pos_gpu is not None:
            # 100% Static-Shape CUDAGraph-Safe RoPE + KV scatter + masked SDPA!
            pos = self._kv_pos_gpu + torch.arange(t_len, device=self.device, dtype=torch.int64)
            angles = pos[:, None].to(torch.float32) * self._inv_freq[None, :]
            cos = torch.cos(angles)[:, None, :].to(q.dtype)
            sin = torch.sin(angles)[:, None, :].to(q.dtype)
            half = self._inv_freq.shape[0]
            q1, q2 = q[..., :half], q[..., half : 2 * half]
            k1, k2 = k[..., :half], k[..., half : 2 * half]
            q_rot = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
            k_rot = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
            if 2 * half < self.head_dim:
                q = torch.cat([q_rot, q[..., 2 * half :]], dim=-1)
                k = torch.cat([k_rot, k[..., 2 * half :]], dim=-1)
            else:
                q, k = q_rot, k_rot
            self._k_cache.index_copy_(0, pos, k)
            self._v_cache.index_copy_(0, pos, v)
            self._kv_pos_gpu.add_(t_len)
            self._kv_len += t_len

            rep = self.num_q_heads // self.num_kv_heads
            k_exp = self._k_cache.repeat_interleave(rep, dim=1) if rep > 1 else self._k_cache
            v_exp = self._v_cache.repeat_interleave(rep, dim=1) if rep > 1 else self._v_cache
            q_b = q.permute(1, 0, 2).unsqueeze(0)
            k_b = k_exp.permute(1, 0, 2).unsqueeze(0)
            v_b = v_exp.permute(1, 0, 2).unsqueeze(0)
            valid = self._k_idx_static <= pos[:, None]
            if self.sliding_window is not None:
                valid = valid & ((pos[:, None] - self._k_idx_static) < self.sliding_window)
            attn = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=valid[None, None], scale=self.scale)
            out = attn[0].permute(1, 0, 2)
            if gate is not None:
                out = out * torch.sigmoid(gate)
            return out.reshape(t_len, self.num_q_heads * self.head_dim) @ self.o_wt

        pos = torch.arange(self._kv_len, self._kv_len + t_len, device=self.device, dtype=torch.int64)
        q = _apply_rope_1d_torch(q, pos, self.head_dim, self.rope_theta, self.rotary_dim)
        k = _apply_rope_1d_torch(k, pos, self.head_dim, self.rope_theta, self.rotary_dim)
        k_all, v_all, start = self._append_kv_torch(k, v)
        total_s = self._kv_len

        rep = self.num_q_heads // self.num_kv_heads
        k_exp = k_all.repeat_interleave(rep, dim=1) if rep > 1 else k_all
        v_exp = v_all.repeat_interleave(rep, dim=1) if rep > 1 else v_all

        q_b = q.permute(1, 0, 2).unsqueeze(0)
        k_b = k_exp.permute(1, 0, 2).unsqueeze(0)
        v_b = v_exp.permute(1, 0, 2).unsqueeze(0)

        q_idx = torch.arange(start, start + t_len, device=self.device)[:, None]
        k_idx = torch.arange(0, total_s, device=self.device)[None, :]
        valid = k_idx <= q_idx
        if self.sliding_window is not None:
            valid = valid & ((q_idx - k_idx) < self.sliding_window)
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=valid[None, None], scale=self.scale)
        out = attn[0].permute(1, 0, 2)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return out.reshape(t_len, self.num_q_heads * self.head_dim) @ self.o_wt


class QwenSparseAttentionMixer(StandardGQAMixer):
    """Qwen Sparse Attention (`QSA`, `Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`).

    Combines 2 FP16 KV heads with a 4-token block-pooled 128-d indexer that selects the top-`max_selected_blocks`
    (`128 * 4 = 512` tokens) plus the mandatory local causal tail (`local_tail = 128` tokens) so KV bandwidth
    stays bounded at O(640) tokens even at 64K–256K agentic contexts, while preserving O(1) cursor rollback.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_q_heads: int,
        head_dim: int,
        q_proj_w: np.ndarray,
        k_proj_w: np.ndarray,
        v_proj_w: np.ndarray,
        o_proj_w: np.ndarray,
        idx_q_w: np.ndarray,
        idx_k_w: np.ndarray,
        q_norm_w: np.ndarray | None = None,
        k_norm_w: np.ndarray | None = None,
        num_kv_heads: int = 2,
        block_size: int = 4,
        max_selected_blocks: int = 128,
        local_tail_tokens: int = 128,
        has_output_gate: bool = True,
        rope_theta: float = 1000000.0,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_proj_w=q_proj_w,
            k_proj_w=k_proj_w,
            v_proj_w=v_proj_w,
            o_proj_w=o_proj_w,
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            has_output_gate=has_output_gate,
            sliding_window=None,
            rope_theta=rope_theta,
            backend=backend,
            device=device,
        )
        self.block_size = block_size
        self.max_selected_blocks = max_selected_blocks
        self.local_tail_tokens = local_tail_tokens
        self.index_dim = int(idx_k_w.shape[0])

        if backend == "mlx":
            self.idx_q_wt = mx.array(idx_q_w.T.astype(np.float16))
            self.idx_k_wt = mx.array(idx_k_w.T.astype(np.float16))
        else:
            dt = preferred_torch_dtype(device)
            self.idx_q_wt = torch.as_tensor(idx_q_w.T, device=device, dtype=dt)
            self.idx_k_wt = torch.as_tensor(idx_k_w.T, device=device, dtype=dt)
        self._idx_k_cache: Any = None

    def reset_state(self) -> None:
        super().reset_state()
        self._idx_k_cache = None

    def export_state(self) -> Any:
        base = super().export_state()
        if self._kv_len == 0 or self._idx_k_cache is None:
            return (*base, None)
        if self.backend == "mlx":
            return (*base, self._idx_k_cache[: self._kv_len])
        return (*base, self._idx_k_cache[: self._kv_len].clone())

    def import_state(self, state: Any) -> None:
        k_c, v_c, kv_len, idx_c = state
        super().import_state((k_c, v_c, kv_len))
        if kv_len > 0 and idx_c is not None:
            self._idx_k_cache = idx_c if self.backend == "mlx" else idx_c.clone()
        else:
            self._idx_k_cache = None

    def forward(self, x: Any) -> Any:
        t_len = int(x.shape[0])
        sparse_budget = self.max_selected_blocks * self.block_size + self.local_tail_tokens
        start = self._kv_len

        # Maintain pre-allocated 128-d indexer key cache alongside KV cache
        need_ik = start + t_len
        if self.backend == "mlx":
            ik_new = mx.matmul(x, self.idx_k_wt)
            if self._idx_k_cache is None or int(self._idx_k_cache.shape[0]) < need_ik:
                cur_c = 0 if self._idx_k_cache is None else int(self._idx_k_cache.shape[0])
                cap_ik = max(need_ik + 64, 256 if cur_c == 0 else cur_c * 2)
                nik = mx.zeros((cap_ik, self.index_dim), dtype=ik_new.dtype)
                if self._idx_k_cache is not None and start > 0:
                    nik[:start] = self._idx_k_cache[:start]
                self._idx_k_cache = nik
            self._idx_k_cache[start:need_ik] = ik_new
        else:
            ik_new = x @ self.idx_k_wt
            if self._idx_k_cache is None or int(self._idx_k_cache.shape[0]) < need_ik:
                cur_c = 0 if self._idx_k_cache is None else int(self._idx_k_cache.shape[0])
                cap_ik = max(need_ik + 64, 256 if cur_c == 0 else cur_c * 2)
                nik = torch.empty((cap_ik, self.index_dim), device=self.device, dtype=ik_new.dtype)
                if self._idx_k_cache is not None and start > 0:
                    nik[:start].copy_(self._idx_k_cache[:start])
                self._idx_k_cache = nik
            self._idx_k_cache[start:need_ik].copy_(ik_new)

        # Short-context fast path: when total sequence fits inside sparse_budget, QSA == exact GQA!
        if start + t_len <= sparse_budget:
            return super().forward(x)

        # Long-context sparse selection: pool prefix into 4-token blocks, score with idx_q, select top blocks + tail
        prefix_end = max(0, (start + t_len - self.local_tail_tokens) // self.block_size) * self.block_size
        n_blocks = prefix_end // self.block_size
        if n_blocks <= self.max_selected_blocks:
            return super().forward(x)

        if self.backend == "mlx":
            iq = mx.mean(mx.matmul(x, self.idx_q_wt).astype(mx.float32), axis=0)  # [index_dim]
            ik_blk = mx.mean(
                self._idx_k_cache[:prefix_end].reshape(n_blocks, self.block_size, self.index_dim).astype(mx.float32),
                axis=1,
            )  # [n_blocks, index_dim]
            scores = mx.matmul(ik_blk, iq)
            top_blk = mx.sort(mx.argpartition(-scores, self.max_selected_blocks - 1)[: self.max_selected_blocks])
            blk_offsets = top_blk[:, None] * self.block_size + mx.arange(self.block_size)[None, :]
            tail_idx = mx.arange(prefix_end, start + t_len, dtype=mx.int32)
            sel_idx = mx.concatenate([blk_offsets.reshape(-1), tail_idx], axis=0)

            # Append full KV normally so future tokens see full history, then gather only selected KV!
            q_raw = self.q_lin(x)
            if self.has_output_gate:
                qg = q_raw.reshape(t_len, self.num_q_heads, 2 * self.head_dim)
                q, gate = qg[..., : self.head_dim], qg[..., self.head_dim :]
            else:
                q, gate = q_raw.reshape(t_len, self.num_q_heads, self.head_dim), None
            k = self.k_lin(x).reshape(t_len, self.num_kv_heads, self.head_dim)
            v = self.v_lin(x).reshape(t_len, self.num_kv_heads, self.head_dim)
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.k_norm is not None:
                k = self.k_norm(k)
            pos = mx.arange(start, start + t_len, dtype=mx.int32)
            q = _apply_rope_1d_mlx(q, pos, self.head_dim, self.rope_theta)
            k = _apply_rope_1d_mlx(k, pos, self.head_dim, self.rope_theta)
            k_all, v_all, _ = self._append_kv_mlx(k, v)

            k_sel = k_all[sel_idx]
            v_sel = v_all[sel_idx]
            q_b = mx.transpose(q, (1, 0, 2))[None, ...]
            k_b = mx.transpose(k_sel, (1, 0, 2))[None, ...]
            v_b = mx.transpose(v_sel, (1, 0, 2))[None, ...]
            valid = sel_idx[None, :] <= pos[:, None]
            mask = mx.where(valid, mx.array(0.0, dtype=q.dtype), mx.array(-1e4, dtype=q.dtype))
            attn = mx.fast.scaled_dot_product_attention(q_b, k_b, v_b, scale=self.scale, mask=mask[None, None])
            out = mx.transpose(attn[0], (1, 0, 2))
            if gate is not None:
                out = out * mx.sigmoid(gate)
            return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

        # PyTorch sparse path
        iq = (x @ self.idx_q_wt).to(torch.float32).mean(dim=0)
        ik_shaped = self._idx_k_cache[:prefix_end].reshape(n_blocks, self.block_size, self.index_dim)
        ik_blk = ik_shaped.to(torch.float32).mean(dim=1)
        scores = ik_blk @ iq
        top_blk = torch.topk(scores, k=self.max_selected_blocks).indices.sort().values
        blk_offsets = top_blk[:, None] * self.block_size + torch.arange(self.block_size, device=self.device)[None, :]
        tail_idx = torch.arange(prefix_end, start + t_len, device=self.device)
        sel_idx = torch.cat([blk_offsets.reshape(-1), tail_idx], dim=0)

        q_raw = x @ self.q_wt
        if self.has_output_gate:
            qg = q_raw.reshape(t_len, self.num_q_heads, 2 * self.head_dim)
            q, gate = qg[..., : self.head_dim], qg[..., self.head_dim :]
        else:
            q, gate = q_raw.reshape(t_len, self.num_q_heads, self.head_dim), None
        k = (x @ self.k_wt).reshape(t_len, self.num_kv_heads, self.head_dim)
        v = (x @ self.v_wt).reshape(t_len, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        pos = torch.arange(start, start + t_len, device=self.device, dtype=torch.int64)
        q = _apply_rope_1d_torch(q, pos, self.head_dim, self.rope_theta)
        k = _apply_rope_1d_torch(k, pos, self.head_dim, self.rope_theta)
        k_all, v_all, _ = self._append_kv_torch(k, v)

        k_sel = k_all[sel_idx]
        v_sel = v_all[sel_idx]
        rep = self.num_q_heads // self.num_kv_heads
        k_exp = k_sel.repeat_interleave(rep, dim=1) if rep > 1 else k_sel
        v_exp = v_sel.repeat_interleave(rep, dim=1) if rep > 1 else v_sel

        q_b = q.permute(1, 0, 2).unsqueeze(0)
        k_b = k_exp.permute(1, 0, 2).unsqueeze(0)
        v_b = v_exp.permute(1, 0, 2).unsqueeze(0)
        valid = sel_idx[None, :] <= pos[:, None]
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=valid[None, None], scale=self.scale)
        out = attn[0].permute(1, 0, 2)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return out.reshape(t_len, self.num_q_heads * self.head_dim) @ self.o_wt
