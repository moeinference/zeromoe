"""Grouped-Query Attention (`StandardGQAMixer`) with O(1) Cursor KV Rollback & Triton Flash-Decoding."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from zeromoe.blocks.linear_norm import (
    MLXDenseLinear,
    RMSNorm,
    SequenceMixer,
    TorchDenseLinear,
    _apply_rope_1d_torch,
    preferred_torch_dtype,
)
from zeromoe.kernels import HAS_MLX, HAS_TORCH, HAS_TRITON

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

try:
    from zeromoe.kernels.cuda_decode_attn import (
        DecodeAttnWorkspace,
        triton_gqa_decode_attention,
        triton_gqa_prefill_attention,
    )

    HAS_DECODE_ATTN = HAS_TRITON
except ImportError:  # pragma: no cover
    HAS_DECODE_ATTN = False

try:
    from zeromoe.kernels.cuda_fused_ops import (
        HAS_FUSED_TRITON,
        triton_gqa_qk_norm_rope_kv_write,
        triton_gqa_sigmoid_gate,
    )
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False


def _sdpa_gqa(q: Any, k: Any, v: Any, valid: Any, scale: float) -> Any:
    """GQA attention without materializing K/V per query head. q [T,Hq,D], k/v [S,Hkv,D] -> [T,Hq,D]."""
    q_b = q.permute(1, 0, 2).unsqueeze(0)
    k_b = k.permute(1, 0, 2).unsqueeze(0)
    v_b = v.permute(1, 0, 2).unsqueeze(0)
    rep = int(q.shape[1]) // int(k.shape[1])
    try:
        attn = F.scaled_dot_product_attention(
            q_b, k_b, v_b, attn_mask=valid[None, None], scale=scale, enable_gqa=rep > 1
        )
    except TypeError:  # torch < 2.5
        if rep > 1:
            k_b = k_b.repeat_interleave(rep, dim=1)
            v_b = v_b.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=valid[None, None], scale=scale)
    return attn[0].permute(1, 0, 2)


def _sdpa_prefill(q: Any, k: Any, v: Any, start: int, scale: float, window: int | None, q_block: int = 256) -> Any:
    """Long-context prefill attention without expanding K/V to every query head."""
    t_len, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if HAS_DECODE_ATTN and q.is_cuda and d in (64, 128, 256):
        return triton_gqa_prefill_attention(q, k, v, start, scale=scale, window=int(window or 0))
    hkv = int(k.shape[1])
    rep = hq // hkv
    s_len = int(k.shape[0])
    k_idx = torch.arange(s_len, device=q.device)[None, :]
    out = torch.empty_like(q)
    for b0 in range(0, t_len, q_block):
        b1 = min(t_len, b0 + q_block)
        tb = b1 - b0
        q_pos = torch.arange(start + b0, start + b1, device=q.device)[:, None]
        valid = k_idx <= q_pos
        if window is not None:
            valid = valid & ((q_pos - k_idx) < window)
        bias = torch.zeros(valid.shape, device=q.device, dtype=q.dtype).masked_fill_(~valid, float("-inf"))
        bias_rep = bias.repeat(rep, 1)[None, None]
        for hk in range(hkv):
            q_h = q[b0:b1, hk * rep : (hk + 1) * rep].permute(1, 0, 2).reshape(1, 1, rep * tb, d)
            k_h = k[:, hk].reshape(1, 1, s_len, d)
            v_h = v[:, hk].reshape(1, 1, s_len, d)
            o = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=bias_rep, scale=scale)
            out[b0:b1, hk * rep : (hk + 1) * rep] = o.reshape(rep, tb, d).permute(1, 0, 2)
    return out


class StandardGQAMixer(SequenceMixer):
    """Grouped-Query Attention (`Qwen3`, `Qwen3.6`, `MiMo` SW+Full, `OLMoE`) with O(1) KV cursor trim."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        q_proj_w: Any,
        k_proj_w: Any,
        v_proj_w: Any,
        o_proj_w: Any,
        q_norm_w: np.ndarray | None = None,
        k_norm_w: np.ndarray | None = None,
        has_output_gate: bool = False,
        sliding_window: int | None = None,
        rope_theta: float = 1000000.0,
        rotary_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        unit_offset_rmsnorm: bool = False,
        force_unit_offset_rmsnorm: bool = False,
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
            self.q_lin: Any = MLXDenseLinear(q_proj_w)
            self.k_lin: Any = MLXDenseLinear(k_proj_w)
            self.v_lin: Any = MLXDenseLinear(v_proj_w)
            self.o_lin: Any = MLXDenseLinear(o_proj_w)
            self.q_norm = (
                RMSNorm(
                    q_norm_w,
                    eps=rms_norm_eps,
                    unit_offset=unit_offset_rmsnorm,
                    force_unit_offset=force_unit_offset_rmsnorm,
                    backend="mlx",
                )
                if q_norm_w is not None
                else None
            )
            self.k_norm = (
                RMSNorm(
                    k_norm_w,
                    eps=rms_norm_eps,
                    unit_offset=unit_offset_rmsnorm,
                    force_unit_offset=force_unit_offset_rmsnorm,
                    backend="mlx",
                )
                if k_norm_w is not None
                else None
            )
            self._inv_freq: Any = None
        else:
            dt = preferred_torch_dtype(device)
            self._torch_dtype = dt
            self.q_lin = TorchDenseLinear(q_proj_w, device=device)
            self.k_lin = TorchDenseLinear(k_proj_w, device=device)
            self.v_lin = TorchDenseLinear(v_proj_w, device=device)
            self.o_lin = TorchDenseLinear(o_proj_w, device=device)
            self.q_norm = (
                RMSNorm(
                    q_norm_w,
                    eps=rms_norm_eps,
                    unit_offset=unit_offset_rmsnorm,
                    force_unit_offset=force_unit_offset_rmsnorm,
                    backend="torch",
                    device=device,
                )
                if q_norm_w is not None
                else None
            )
            self.k_norm = (
                RMSNorm(
                    k_norm_w,
                    eps=rms_norm_eps,
                    unit_offset=unit_offset_rmsnorm,
                    force_unit_offset=force_unit_offset_rmsnorm,
                    backend="torch",
                    device=device,
                )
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
        self._dec_ws: Any = None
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
        self._dec_ws = None
        if HAS_DECODE_ATTN and str(self.device).startswith("cuda") and self.head_dim in (64, 128, 256):
            self._dec_ws = DecodeAttnWorkspace(
                cap=cap,
                hq=self.num_q_heads,
                hkv=self.num_kv_heads,
                d=self.head_dim,
                max_t=16,
                device=self.device,
            )

    def seq_len(self) -> int:
        return self._kv_len

    def begin_speculative(self) -> None:
        self._spec_start_len = self._kv_len

    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        _ = total_verified
        if self._spec_start_len is None:
            return
        self._kv_len = self._spec_start_len + n_accepted
        if self._kv_pos_gpu is not None:
            self._kv_pos_gpu.fill_(self._kv_len)
        self._spec_start_len = None

    def export_state(self, cursor_only: bool = False) -> Any:
        if self._kv_len == 0 or self._k_cache is None:
            return (None, None, 0)
        if cursor_only:
            return ("cursor", None, self._kv_len)
        if self.backend == "mlx":
            return (self._k_cache[: self._kv_len] * 1, self._v_cache[: self._kv_len] * 1, self._kv_len)
        return (self._k_cache[: self._kv_len].clone(), self._v_cache[: self._kv_len].clone(), self._kv_len)

    def import_state(self, state: Any) -> None:
        k_c, v_c, kv_len = state
        if isinstance(k_c, str) and k_c == "cursor":
            if self._k_cache is None or int(self._k_cache.shape[0]) < int(kv_len):
                raise RuntimeError("cursor KV snapshot is no longer backed by the cache buffer")
            self._kv_len = int(kv_len)
            if self._kv_pos_gpu is not None:
                self._kv_pos_gpu.fill_(int(kv_len))
            self._spec_start_len = None
            return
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

            out = mx.transpose(attn[0], (1, 0, 2))
            if gate is not None:
                out = out * mx.sigmoid(gate)
            return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

        q_raw = self.q_lin(x)
        k_raw = self.k_lin(x)
        v_raw = self.v_lin(x)

        use_fused_gqa = (
            HAS_FUSED_TRITON
            and x.is_cuda
            and self._static_kv_cap > 0
            and (self._kv_len + t_len) <= self._static_kv_cap
            and self._kv_pos_gpu is not None
            and not self.q_norm_flat
            and not self.k_norm_flat
        )
        if use_fused_gqa:
            q, gate = triton_gqa_qk_norm_rope_kv_write(
                q_raw,
                k_raw,
                v_raw,
                self.q_norm.weight if self.q_norm is not None else None,
                self.k_norm.weight if self.k_norm is not None else None,
                self._inv_freq,
                self._kv_pos_gpu,
                self._k_cache,
                self._v_cache,
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                has_gate=self.has_output_gate,
                eps=self.q_norm.eps if self.q_norm is not None else 1e-6,
            )
            self._kv_pos_gpu.add_(t_len)
            self._kv_len += t_len
            if self._dec_ws is not None and t_len <= 16:
                out = triton_gqa_decode_attention(
                    q,
                    self._k_cache,
                    self._v_cache,
                    self._kv_pos_gpu,
                    self._dec_ws,
                    scale=self.scale,
                    window=int(self.sliding_window or 0),
                )
            elif t_len > 16:
                total_s = self._kv_len
                start = total_s - t_len
                out = _sdpa_prefill(
                    q, self._k_cache[:total_s], self._v_cache[:total_s], start, self.scale, self.sliding_window
                )
            else:
                pos = (self._kv_pos_gpu - t_len) + torch.arange(t_len, device=self.device, dtype=torch.int64)
                valid = self._k_idx_static <= pos[:, None]
                if self.sliding_window is not None:
                    valid = valid & ((pos[:, None] - self._k_idx_static) < self.sliding_window)
                out = _sdpa_gqa(q, self._k_cache, self._v_cache, valid, self.scale)
            if gate is not None:
                out = triton_gqa_sigmoid_gate(out, gate)
            return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

        if self.has_output_gate:
            qg = q_raw.reshape(t_len, self.num_q_heads, 2 * self.head_dim)
            q = qg[..., : self.head_dim]
            gate = qg[..., self.head_dim :]
        else:
            if self.q_norm is not None and self.q_norm_flat:
                q_raw = self.q_norm(q_raw)
            q = q_raw.reshape(t_len, self.num_q_heads, self.head_dim)
            gate = None
        if self.k_norm is not None and self.k_norm_flat:
            k_raw = self.k_norm(k_raw)
        k = k_raw.reshape(t_len, self.num_kv_heads, self.head_dim)
        v = v_raw.reshape(t_len, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None and not self.q_norm_flat:
            q = self.q_norm(q)
        if self.k_norm is not None and not self.k_norm_flat:
            k = self.k_norm(k)

        if self._static_kv_cap > 0 and (self._kv_len + t_len) <= self._static_kv_cap and self._kv_pos_gpu is not None:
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

            if self._dec_ws is not None and t_len <= 16:
                out = triton_gqa_decode_attention(
                    q,
                    self._k_cache,
                    self._v_cache,
                    self._kv_pos_gpu,
                    self._dec_ws,
                    scale=self.scale,
                    window=int(self.sliding_window or 0),
                )
                if gate is not None:
                    out = out * torch.sigmoid(gate)
                return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

            if t_len > 16:
                total_s = self._kv_len
                start = total_s - t_len
                out = _sdpa_prefill(
                    q, self._k_cache[:total_s], self._v_cache[:total_s], start, self.scale, self.sliding_window
                )
                if gate is not None:
                    out = out * torch.sigmoid(gate)
                return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

            valid = self._k_idx_static <= pos[:, None]
            if self.sliding_window is not None:
                valid = valid & ((pos[:, None] - self._k_idx_static) < self.sliding_window)
            out = _sdpa_gqa(q, self._k_cache, self._v_cache, valid, self.scale)
            if gate is not None:
                out = out * torch.sigmoid(gate)
            return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

        pos = torch.arange(self._kv_len, self._kv_len + t_len, device=self.device, dtype=torch.int64)
        q = _apply_rope_1d_torch(q, pos, self.head_dim, self.rope_theta, self.rotary_dim)
        k = _apply_rope_1d_torch(k, pos, self.head_dim, self.rope_theta, self.rotary_dim)
        k_all, v_all, start = self._append_kv_torch(k, v)
        total_s = self._kv_len

        if t_len > 16:
            out = _sdpa_prefill(q, k_all, v_all, start, self.scale, self.sliding_window)
            if gate is not None:
                out = out * torch.sigmoid(gate)
            return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

        q_idx = torch.arange(start, start + t_len, device=self.device)[:, None]
        k_idx = torch.arange(0, total_s, device=self.device)[None, :]
        valid = k_idx <= q_idx
        if self.sliding_window is not None:
            valid = valid & ((q_idx - k_idx) < self.sliding_window)
        out = _sdpa_gqa(q, k_all, v_all, valid, self.scale)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))
