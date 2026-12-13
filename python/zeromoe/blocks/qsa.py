"""Qwen Sparse Attention (`QwenSparseAttentionMixer` / `QSA`) for `Qwen3.8-Flash-Next` & `Qwen4`."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from zeromoe.blocks.attention import StandardGQAMixer
from zeromoe.blocks.linear_norm import (
    RMSNorm,
    _apply_rope_1d_mlx,
    _apply_rope_1d_torch,
    preferred_torch_dtype,
)
from zeromoe.checkpoints import PrepackedInt4Weight
from zeromoe.kernels import HAS_MLX, HAS_TORCH

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

try:
    from zeromoe.kernels.cuda_fused_ops import HAS_FUSED_TRITON, triton_batch_invariant_linear
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False


class QwenSparseAttentionMixer(StandardGQAMixer):
    """Qwen Sparse Attention (`QSA`, `Qwen3.8-Flash-Next` / `qwen4_exp_text` & `Qwen4-35B-A3B`).

    Supports BOTH the official `qwen4_exp_text` fused `indexer.index_qk_proj` (`(IQ + 1) * ID` with `q_layernorm`,
    `k_layernorm`, partial RoPE, group-start block RoPE `b * R`, and multi-head ReLU block scoring) AND standalone
    `idx_q_w` / `idx_k_w` projections, while preserving O(1) speculative and prefix-cache cursor rollback.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_q_heads: int,
        head_dim: int,
        q_proj_w: Any,
        k_proj_w: Any,
        v_proj_w: Any,
        o_proj_w: Any,
        idx_q_w: np.ndarray | None = None,
        idx_k_w: np.ndarray | None = None,
        index_qk_proj_w: Any = None,
        idx_q_norm_w: np.ndarray | None = None,
        idx_k_norm_w: np.ndarray | None = None,
        indexer_n_heads: int = 4,
        indexer_head_dim: int = 128,
        indexer_budget: int = 2048,
        q_norm_w: np.ndarray | None = None,
        k_norm_w: np.ndarray | None = None,
        num_kv_heads: int = 2,
        block_size: int = 4,
        max_selected_blocks: int = 128,
        local_tail_tokens: int = 128,
        has_output_gate: bool = True,
        rope_theta: float = 1000000.0,
        rotary_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        unit_offset_rmsnorm: bool = False,
        force_unit_offset_rmsnorm: bool = False,
        incremental_pool: bool = True,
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
            rotary_dim=rotary_dim,
            rms_norm_eps=rms_norm_eps,
            unit_offset_rmsnorm=unit_offset_rmsnorm,
            force_unit_offset_rmsnorm=force_unit_offset_rmsnorm,
            backend=backend,
            device=device,
        )
        self.block_size = int(block_size)
        self.is_q38_indexer = index_qk_proj_w is not None
        if self.is_q38_indexer:
            self.idx_q_heads = int(indexer_n_heads)
            self.index_dim = int(indexer_head_dim)
            self.max_selected_blocks = int(indexer_budget) // self.block_size
            self.local_tail_tokens = 0
            w_arr = (
                index_qk_proj_w.dequantize_f32()
                if isinstance(index_qk_proj_w, PrepackedInt4Weight)
                else index_qk_proj_w
            )
            if backend == "mlx":
                self.idx_qk_wt = mx.array(w_arr.T.astype(np.float16))
                self.idx_k_only_wt: Any = mx.array(
                    np.ascontiguousarray(w_arr[self.idx_q_heads * self.index_dim :].T, dtype=np.float16)
                )
                mx.eval(self.idx_qk_wt, self.idx_k_only_wt)
            else:
                dt_idx = preferred_torch_dtype(device)
                self.idx_qk_wt = torch.as_tensor(w_arr.T, device=device, dtype=dt_idx)
                self.idx_k_only_wt = self.idx_qk_wt[:, self.idx_q_heads * self.index_dim :].contiguous()
                is_cuda_idx = str(device).startswith("cuda")
                self.idx_qk_nk: Any = (
                    torch.as_tensor(w_arr, device=device, dtype=dt_idx).contiguous() if is_cuda_idx else None
                )
                self.idx_k_only_nk: Any = (
                    self.idx_qk_nk[self.idx_q_heads * self.index_dim :].contiguous() if is_cuda_idx else None
                )
            self.idx_q_norm = (
                RMSNorm(
                    idx_q_norm_w,
                    eps=rms_norm_eps,
                    unit_offset=unit_offset_rmsnorm,
                    force_unit_offset=force_unit_offset_rmsnorm,
                    backend=backend,
                    device=device,
                )
                if idx_q_norm_w is not None
                else None
            )
            self.idx_k_norm = (
                RMSNorm(
                    idx_k_norm_w,
                    eps=rms_norm_eps,
                    unit_offset=unit_offset_rmsnorm,
                    force_unit_offset=force_unit_offset_rmsnorm,
                    backend=backend,
                    device=device,
                )
                if idx_k_norm_w is not None
                else None
            )
            self.idx_q_wt = self.idx_k_wt = None
        else:
            assert idx_q_w is not None and idx_k_w is not None
            self.idx_q_heads = 1
            self.max_selected_blocks = int(max_selected_blocks)
            self.local_tail_tokens = int(local_tail_tokens)
            self.index_dim = int(idx_k_w.shape[0])
            self.idx_qk_wt = self.idx_k_only_wt = self.idx_q_norm = self.idx_k_norm = None
            if backend == "mlx":
                self.idx_q_wt = mx.array(idx_q_w.T.astype(np.float16))
                self.idx_k_wt = mx.array(idx_k_w.T.astype(np.float16))
            else:
                dt = preferred_torch_dtype(device)
                self.idx_q_wt = torch.as_tensor(idx_q_w.T, device=device, dtype=dt)
                self.idx_k_wt = torch.as_tensor(idx_k_w.T, device=device, dtype=dt)
                is_cuda_idx = str(device).startswith("cuda")
                self.idx_q_nk: Any = (
                    torch.as_tensor(idx_q_w, device=device, dtype=dt).contiguous() if is_cuda_idx else None
                )
                self.idx_k_nk: Any = (
                    torch.as_tensor(idx_k_w, device=device, dtype=dt).contiguous() if is_cuda_idx else None
                )
                self.idx_qk_nk = self.idx_k_only_nk = None
        self.incremental_pool = bool(incremental_pool)
        self._idx_k_cache: Any = None
        self._pooled_idx_k: Any = None
        self._pooled_blocks_valid: int = 0
        self._blk_idx_static: Any = None
        self._blk_offs_static: Any = None
        if backend != "mlx":
            r_dim_idx = self.index_dim if self.rotary_dim is None else int(self.rotary_dim)
            half_idx = r_dim_idx // 2
            self._idx_inv_freq: Any = torch.exp(
                -math.log(self.rope_theta)
                * (torch.arange(0, half_idx, device=device, dtype=torch.float32) / float(half_idx))
            )
        else:
            self._idx_inv_freq = None

    @property
    def sparse_budget(self) -> int:
        return self.max_selected_blocks * self.block_size + self.local_tail_tokens

    def _apply_idx_rope_torch(self, x: Any, positions: Any) -> Any:
        r_dim = self.index_dim if self.rotary_dim is None else int(self.rotary_dim)
        half = r_dim // 2
        angles = positions[:, None].to(torch.float32) * self._idx_inv_freq[None, :]
        cos = torch.cos(angles)[:, None, :].to(x.dtype)
        sin = torch.sin(angles)[:, None, :].to(x.dtype)
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        if 2 * half < self.index_dim:
            return torch.cat([out_rot, x[..., 2 * half :]], dim=-1)
        return out_rot

    def _ensure_pooled_capacity(self, need_blocks: int) -> None:
        if need_blocks <= 0:
            return
        if self._pooled_idx_k is not None and int(self._pooled_idx_k.shape[0]) >= need_blocks:
            return
        cur_c = 0 if self._pooled_idx_k is None else int(self._pooled_idx_k.shape[0])
        cap_b = max(need_blocks + 16, 64 if cur_c == 0 else cur_c * 2)
        if self.backend == "mlx":
            npool = mx.zeros((cap_b, self.index_dim), dtype=mx.float32)
            if self._pooled_idx_k is not None and self._pooled_blocks_valid > 0:
                npool[: self._pooled_blocks_valid] = self._pooled_idx_k[: self._pooled_blocks_valid]
            self._pooled_idx_k = npool
        else:
            npool = torch.empty((cap_b, self.index_dim), device=self.device, dtype=torch.float32)
            if self._pooled_idx_k is not None and self._pooled_blocks_valid > 0:
                npool[: self._pooled_blocks_valid].copy_(self._pooled_idx_k[: self._pooled_blocks_valid])
            self._pooled_idx_k = npool

    def _update_pooled_blocks(self, b0: int, b1: int) -> None:
        """Pool completed `[b0, b1)` key blocks into `_pooled_idx_k` in O(b1 - b0) work."""
        nb = int(b1) - int(b0)
        if nb <= 0:
            return
        self._ensure_pooled_capacity(int(b1))
        bs = self.block_size
        raw = self._idx_k_cache[int(b0) * bs : int(b1) * bs]
        if self.backend == "mlx":
            if self.is_q38_indexer:
                ik_blk = mx.mean(raw.reshape(nb, bs, self.index_dim).astype(mx.float32), axis=1).astype(raw.dtype)
                if self.idx_k_norm is not None:
                    ik_blk = self.idx_k_norm(ik_blk)
                blk_pos = mx.arange(int(b0), int(b1), dtype=mx.int32) * bs
                pool = _apply_rope_1d_mlx(
                    ik_blk[:, None, :], blk_pos, self.index_dim, self.rope_theta, self.rotary_dim
                )[:, 0, :].astype(mx.float32)
            else:
                pool = mx.mean(raw.reshape(nb, bs, self.index_dim).astype(mx.float32), axis=1)
            self._pooled_idx_k[int(b0) : int(b1)] = pool
            return

        if self.is_q38_indexer:
            ik_blk = raw.reshape(nb, bs, self.index_dim).to(torch.float32).mean(dim=1).to(raw.dtype)
            if self.idx_k_norm is not None:
                ik_blk = self.idx_k_norm(ik_blk)
            blk_pos = torch.arange(int(b0), int(b1), device=self.device, dtype=torch.int64) * bs
            pool = self._apply_idx_rope_torch(ik_blk.unsqueeze(1), blk_pos)[:, 0, :].to(torch.float32)
        else:
            pool = raw.reshape(nb, bs, self.index_dim).to(torch.float32).mean(dim=1)
        self._pooled_idx_k[int(b0) : int(b1)].copy_(pool)

    def _update_pooled_blocks_static_torch(self, kv_pos_start: Any, t_len: int) -> None:
        """CUDAGraph-safe fixed-shape O(1) update for up to `1 + (t_len - 1) // block_size` completed blocks."""
        bs = self.block_size
        cap_blocks = self._static_kv_cap // bs
        if cap_blocks <= 0:
            return
        start_blk = kv_pos_start // bs
        end_blk = (kv_pos_start + t_len) // bs
        max_new = 1 + (t_len - 1) // bs
        k_offs = torch.arange(max_new, device=self.device, dtype=torch.int64)
        cand_blk = (end_blk - max_new) + k_offs
        valid_blk = (cand_blk >= start_blk) & (cand_blk >= 0) & (cand_blk < cap_blocks)
        safe_blk = cand_blk % cap_blocks
        tok_idx = (safe_blk[:, None] * bs + self._blk_offs_static[None, :]).reshape(-1)
        raw = self._idx_k_cache[tok_idx].reshape(max_new, bs, self.index_dim)
        if self.is_q38_indexer:
            ik_blk = raw.to(torch.float32).mean(dim=1).to(raw.dtype)
            if self.idx_k_norm is not None:
                ik_blk = self.idx_k_norm(ik_blk)
            blk_pos = safe_blk * bs
            pool = self._apply_idx_rope_torch(ik_blk.unsqueeze(1), blk_pos)[:, 0, :].to(torch.float32)
        else:
            pool = raw.to(torch.float32).mean(dim=1)
        cur_vals = self._pooled_idx_k[safe_blk]
        new_vals = torch.where(valid_blk[:, None], pool, cur_vals)
        self._pooled_idx_k.index_copy_(0, safe_blk, new_vals)

    def enable_static_kv(self, max_seq_len: int) -> None:
        """Pre-allocate fixed-address KV + QSA indexer & pooled-block caches for Whole-Model `CUDAGraph` replay."""
        super().enable_static_kv(max_seq_len)
        if self.backend != "torch":
            return
        cap = int(max_seq_len)
        nik = torch.zeros((cap, self.index_dim), device=self.device, dtype=self._torch_dtype)
        if self._idx_k_cache is not None and self._kv_len > 0:
            n_copy = min(self._kv_len, cap)
            nik[:n_copy].copy_(self._idx_k_cache[:n_copy])
        self._idx_k_cache = nik

        cap_blocks = cap // self.block_size
        self._blk_idx_static = torch.arange(cap_blocks, device=self.device, dtype=torch.int64)
        self._blk_offs_static = torch.arange(self.block_size, device=self.device, dtype=torch.int64)
        if self.incremental_pool and cap_blocks > 0:
            npool = torch.zeros((cap_blocks, self.index_dim), device=self.device, dtype=torch.float32)
            if self._pooled_idx_k is not None and self._pooled_blocks_valid > 0:
                nb_copy = min(self._pooled_blocks_valid, cap_blocks)
                npool[:nb_copy].copy_(self._pooled_idx_k[:nb_copy])
                self._pooled_idx_k = npool
                self._pooled_blocks_valid = nb_copy
            else:
                self._pooled_idx_k = npool
                nb_exist = min(self._kv_len // self.block_size, cap_blocks)
                if nb_exist > 0:
                    self._update_pooled_blocks(0, nb_exist)
                self._pooled_blocks_valid = nb_exist
        else:
            self._pooled_idx_k = None
            self._pooled_blocks_valid = 0

    def reset_state(self) -> None:
        old_len = getattr(self, "_kv_len", 0)
        super().reset_state()
        self._pooled_blocks_valid = 0
        if self._static_kv_cap > 0 and self.backend == "torch":
            if self._idx_k_cache is not None and old_len > 0:
                self._idx_k_cache[: min(int(old_len), self._static_kv_cap)].zero_()
            if getattr(self, "_pooled_idx_k", None) is not None and old_len > 0:
                bs = getattr(self, "block_size", 4)
                n_blk_z = min((int(old_len) // bs) + 1, int(self._pooled_idx_k.shape[0]))
                self._pooled_idx_k[:n_blk_z].zero_()
        else:
            self._idx_k_cache = None
            self._pooled_idx_k = None

    def export_state(self, cursor_only: bool = False) -> Any:
        base = super().export_state(cursor_only=cursor_only)
        if self._kv_len == 0 or self._idx_k_cache is None:
            return (*base, None)
        if cursor_only:
            return (*base, "cursor")
        if self.backend == "mlx":
            return (*base, self._idx_k_cache[: self._kv_len] * 1)
        if self._static_kv_cap > 0 and str(self.device).startswith("cuda"):
            return (*base, self._idx_k_cache[: self._kv_len].detach().to("cpu").clone())
        return (*base, self._idx_k_cache[: self._kv_len].clone())

    def import_state(self, state: Any) -> None:
        k_c, v_c, kv_len, idx_c = state
        super().import_state((k_c, v_c, kv_len))
        if isinstance(idx_c, str) and idx_c == "cursor":
            if self._idx_k_cache is None or int(self._idx_k_cache.shape[0]) < int(kv_len):
                raise RuntimeError("cursor QSA index cache snapshot is no longer backed by the buffer")
            new_complete = int(kv_len) // self.block_size
            self._pooled_blocks_valid = min(self._pooled_blocks_valid, new_complete)
            if self.incremental_pool and new_complete > self._pooled_blocks_valid:
                self._update_pooled_blocks(self._pooled_blocks_valid, new_complete)
                self._pooled_blocks_valid = new_complete
            return
        self._pooled_blocks_valid = 0
        if kv_len > 0 and idx_c is not None:
            if self.backend == "mlx":
                cap = max(int(kv_len) + 64, 256)
                nik = mx.zeros((cap, self.index_dim), dtype=idx_c.dtype)
                nik[: int(kv_len)] = idx_c
                self._idx_k_cache = nik
            elif self._static_kv_cap > 0 and self._idx_k_cache is not None and int(kv_len) <= self._static_kv_cap:
                self._idx_k_cache[: int(kv_len)].copy_(idx_c.to(self.device))
            else:
                self._idx_k_cache = idx_c.to(self.device).clone()
            new_complete = int(kv_len) // self.block_size
            if self.incremental_pool and new_complete > 0:
                self._update_pooled_blocks(0, new_complete)
                self._pooled_blocks_valid = new_complete
        elif self._static_kv_cap == 0:
            self._idx_k_cache = None
            self._pooled_idx_k = None

    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        super().commit_speculative(n_accepted, total_verified)
        self._pooled_blocks_valid = min(self._pooled_blocks_valid, self._kv_len // self.block_size)

    def commit_speculative_tree(
        self,
        accepted_path: list[int],
        total_verified: int,
        *,
        shared_idx_th: Any | None = None,
    ) -> None:
        base = self._spec_start_len
        n_acc = len(accepted_path)
        reordered = n_acc > 0 and accepted_path != list(range(n_acc))
        if base is not None and self._idx_k_cache is not None and reordered:
            if self.backend == "mlx":
                idx_mx = mx.array([base + int(p) for p in accepted_path], dtype=mx.int32)
                self._idx_k_cache[base : base + n_acc] = self._idx_k_cache[idx_mx]
            else:
                idx_th = (
                    shared_idx_th
                    if shared_idx_th is not None
                    else torch.tensor([base + int(p) for p in accepted_path], device=self.device, dtype=torch.int64)
                )
                self._idx_k_cache[base : base + n_acc].copy_(self._idx_k_cache.index_select(0, idx_th).clone())
        super().commit_speculative_tree(accepted_path, total_verified, shared_idx_th=shared_idx_th)
        if base is not None and self.incremental_pool:
            dirty_blk = (base // self.block_size) if reordered else (self._kv_len // self.block_size)
            self._pooled_blocks_valid = min(self._pooled_blocks_valid, dirty_blk)
            new_complete = self._kv_len // self.block_size
            if new_complete > self._pooled_blocks_valid and self._idx_k_cache is not None:
                self._update_pooled_blocks(self._pooled_blocks_valid, new_complete)
                self._pooled_blocks_valid = new_complete

    def forward(self, x: Any) -> Any:
        t_len = int(x.shape[0])
        sparse_budget = self.sparse_budget
        start = self._kv_len
        need_ik = start + t_len
        if (
            self.force_single_split
            and self.backend == "torch"
            and 1 < t_len <= 16
            and need_ik > sparse_budget
            and (self._tree_meta is None or self._spec_start_len is None)
        ):
            return torch.cat([self.forward(x[i : i + 1]) for i in range(t_len)], dim=0)

        iq_proj: Any = None
        ceil_blocks = (need_ik + self.block_size - 1) // self.block_size
        use_full_dense_window = (need_ik <= sparse_budget) or (ceil_blocks <= self.max_selected_blocks)
        is_static = (
            self.backend != "mlx"
            and self._static_kv_cap > 0
            and self._kv_pos_gpu is not None
            and self._idx_k_cache is not None
            and need_ik <= self._static_kv_cap
        )
        if self.backend == "mlx":
            from zeromoe.blocks import linear_norm as _ln

            det_mx = bool(_ln._MLX_DENSE_DETERMINISTIC and 1 < t_len <= 16)
            if self.is_q38_indexer:
                if use_full_dense_window:
                    ik_new = (
                        mx.concatenate([mx.matmul(x[i : i + 1], self.idx_k_only_wt) for i in range(t_len)], axis=0)
                        if det_mx
                        else mx.matmul(x, self.idx_k_only_wt)
                    )
                else:
                    ip = (
                        mx.concatenate([mx.matmul(x[i : i + 1], self.idx_qk_wt) for i in range(t_len)], axis=0)
                        if det_mx
                        else mx.matmul(x, self.idx_qk_wt)
                    )
                    iq_proj = ip[:, : self.idx_q_heads * self.index_dim]
                    ik_new = ip[:, self.idx_q_heads * self.index_dim :]
            else:
                ik_new = (
                    mx.concatenate([mx.matmul(x[i : i + 1], self.idx_k_wt) for i in range(t_len)], axis=0)
                    if det_mx
                    else mx.matmul(x, self.idx_k_wt)
                )
            if self._idx_k_cache is None or int(self._idx_k_cache.shape[0]) < need_ik:
                cur_c = 0 if self._idx_k_cache is None else int(self._idx_k_cache.shape[0])
                cap_ik = max(need_ik + 64, 256 if cur_c == 0 else cur_c * 2)
                nik = mx.zeros((cap_ik, self.index_dim), dtype=ik_new.dtype)
                if self._idx_k_cache is not None and start > 0:
                    nik[:start] = self._idx_k_cache[:start]
                self._idx_k_cache = nik
            self._idx_k_cache[start:need_ik] = ik_new
            if self.incremental_pool:
                b_end = need_ik // self.block_size
                if b_end > self._pooled_blocks_valid:
                    self._update_pooled_blocks(self._pooled_blocks_valid, b_end)
                    self._pooled_blocks_valid = b_end
        else:
            use_bi = HAS_FUSED_TRITON and x.is_cuda and 1 <= t_len <= 16
            if self.is_q38_indexer:
                if use_full_dense_window:
                    ik_new = (
                        triton_batch_invariant_linear(x, self.idx_k_only_nk)
                        if (use_bi and self.idx_k_only_nk is not None)
                        else (x @ self.idx_k_only_wt)
                    )
                else:
                    ip = (
                        triton_batch_invariant_linear(x, self.idx_qk_nk)
                        if (use_bi and self.idx_qk_nk is not None)
                        else (x @ self.idx_qk_wt)
                    )
                    iq_proj = ip[:, : self.idx_q_heads * self.index_dim]
                    ik_new = ip[:, self.idx_q_heads * self.index_dim :]
            else:
                ik_new = (
                    triton_batch_invariant_linear(x, getattr(self, "idx_k_nk", None))
                    if (use_bi and getattr(self, "idx_k_nk", None) is not None)
                    else (x @ self.idx_k_wt)
                )

            if is_static:
                # Zero-sync GPU-cursor scatter + O(1) incremental block pooling (100% CUDAGraph-capturable!)
                pos_idx = self._kv_pos_gpu + torch.arange(t_len, device=self.device, dtype=torch.int64)
                self._idx_k_cache.index_copy_(0, pos_idx, ik_new)
                if self.incremental_pool and self._pooled_idx_k is not None:
                    if t_len <= 16:
                        self._update_pooled_blocks_static_torch(self._kv_pos_gpu, t_len)
                    else:
                        b_end = need_ik // self.block_size
                        if b_end > self._pooled_blocks_valid:
                            self._update_pooled_blocks(self._pooled_blocks_valid, b_end)
                    self._pooled_blocks_valid = need_ik // self.block_size
                if use_full_dense_window:
                    return super().forward(x)
            else:
                if self._idx_k_cache is None or int(self._idx_k_cache.shape[0]) < need_ik:
                    cur_c = 0 if self._idx_k_cache is None else int(self._idx_k_cache.shape[0])
                    cap_ik = max(need_ik + 64, 256 if cur_c == 0 else cur_c * 2)
                    nik = torch.empty((cap_ik, self.index_dim), device=self.device, dtype=ik_new.dtype)
                    if self._idx_k_cache is not None and start > 0:
                        nik[:start].copy_(self._idx_k_cache[:start])
                    self._idx_k_cache = nik
                self._idx_k_cache[start:need_ik].copy_(ik_new)
                if self.incremental_pool:
                    b_end = need_ik // self.block_size
                    if b_end > self._pooled_blocks_valid:
                        self._update_pooled_blocks(self._pooled_blocks_valid, b_end)
                        self._pooled_blocks_valid = b_end

        if use_full_dense_window:
            return super().forward(x)

        prefix_end = max(0, (need_ik - self.local_tail_tokens) // self.block_size) * self.block_size
        n_blocks = prefix_end // self.block_size
        if (not is_static) and n_blocks <= self.max_selected_blocks:
            return super().forward(x)

        t_meta = self._tree_meta if (self._spec_start_len is not None and t_len >= 2) else None

        if self.backend == "mlx":
            if t_meta is not None and "depth_list" in t_meta:
                pos = start + mx.array(t_meta["depth_list"], dtype=mx.int32)
            else:
                pos = mx.arange(start, start + t_len, dtype=mx.int32)
            if self.is_q38_indexer:
                assert iq_proj is not None
                qh = iq_proj.reshape(t_len, self.idx_q_heads, self.index_dim)
                if self.idx_q_norm is not None:
                    qh = self.idx_q_norm(qh)
                qh = _apply_rope_1d_mlx(qh, pos, self.index_dim, self.rope_theta, self.rotary_dim).astype(mx.float32)

                if self.incremental_pool:
                    pool = self._pooled_idx_k[:n_blocks]
                else:
                    ik_blk = mx.mean(
                        self._idx_k_cache[:prefix_end]
                        .reshape(n_blocks, self.block_size, self.index_dim)
                        .astype(mx.float32),
                        axis=1,
                    ).astype(x.dtype)
                    if self.idx_k_norm is not None:
                        ik_blk = self.idx_k_norm(ik_blk)
                    blk_pos = mx.arange(0, n_blocks, dtype=mx.int32) * self.block_size
                    pool = _apply_rope_1d_mlx(
                        ik_blk[:, None, :], blk_pos, self.index_dim, self.rope_theta, self.rotary_dim
                    )[:, 0, :].astype(mx.float32)
                raw_dots = mx.matmul(qh.reshape(t_len * self.idx_q_heads, self.index_dim), pool.T)
                scores = mx.sum(mx.maximum(raw_dots, 0.0).reshape(t_len, self.idx_q_heads, n_blocks), axis=(0, 1))
            else:
                iq = mx.mean(mx.matmul(x, self.idx_q_wt).astype(mx.float32), axis=0)
                if self.incremental_pool:
                    ik_blk = self._pooled_idx_k[:n_blocks]
                else:
                    ik_blk = mx.mean(
                        self._idx_k_cache[:prefix_end]
                        .reshape(n_blocks, self.block_size, self.index_dim)
                        .astype(mx.float32),
                        axis=1,
                    )
                scores = mx.matmul(ik_blk, iq)

            scores_tie = mx.where(scores == 0.0, -1e-20 * (mx.arange(n_blocks, dtype=mx.float32) + 1.0), scores)
            top_blk = mx.sort(mx.argpartition(-scores_tie, self.max_selected_blocks - 1)[: self.max_selected_blocks])
            blk_offsets = top_blk[:, None] * self.block_size + mx.arange(self.block_size)[None, :]
            tail_idx = mx.arange(prefix_end, start + t_len, dtype=mx.int32)
            sel_idx = mx.concatenate([blk_offsets.reshape(-1), tail_idx], axis=0)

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
            q = _apply_rope_1d_mlx(q, pos, self.head_dim, self.rope_theta, self.rotary_dim)
            k = _apply_rope_1d_mlx(k, pos, self.head_dim, self.rope_theta, self.rotary_dim)
            k_b_new = mx.transpose(k, (1, 0, 2))[None, ...]
            v_b_new = mx.transpose(v, (1, 0, 2))[None, ...]
            k_b_all, v_b_all, _ = self._append_kv_mlx(k_b_new, v_b_new)

            q_b = mx.transpose(q, (1, 0, 2))[None, ...]
            k_b = mx.take(k_b_all, sel_idx, axis=2)
            v_b = mx.take(v_b_all, sel_idx, axis=2)
            if t_meta is not None and "anc_mask_list" in t_meta:
                anc_arr = mx.array(t_meta["anc_mask_list"], dtype=mx.int32)[:, None]
                is_pref = sel_idx[None, :] < start
                k_loc = mx.maximum(sel_idx[None, :] - start, 0)
                in_rng = (sel_idx[None, :] >= start) & (sel_idx[None, :] < (start + t_len))
                tree_ok = (((anc_arr >> mx.minimum(k_loc, t_len - 1)) & 1) != 0) & in_rng
                valid = is_pref | tree_ok
            else:
                valid = sel_idx[None, :] <= pos[:, None]
            mask = mx.where(valid, mx.array(0.0, dtype=q.dtype), mx.array(-1e4, dtype=q.dtype))
            attn = mx.fast.scaled_dot_product_attention(q_b, k_b, v_b, scale=self.scale, mask=mask[None, None])
            out = mx.transpose(attn[0], (1, 0, 2))
            if gate is not None:
                out = out * mx.sigmoid(gate)
            return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

        if is_static and self._pooled_idx_k is not None:
            # 100% static-shape CUDAGraph-safe sparse block scoring, top-B gather, and attention!
            bs = self.block_size
            cap = self._static_kv_cap
            cap_blocks = int(self._pooled_idx_k.shape[0])
            kv_slots = self._kv_pos_gpu + torch.arange(t_len, device=self.device, dtype=torch.int64)
            if t_meta is not None and "depth_dev" in t_meta:
                pos = self._kv_pos_gpu + t_meta["depth_dev"].to(torch.int64)
            elif t_meta is not None and "depth_list" in t_meta:
                pos = self._kv_pos_gpu + torch.tensor(t_meta["depth_list"], device=self.device, dtype=torch.int64)
            else:
                pos = kv_slots
            cur_total = self._kv_pos_gpu + t_len
            prefix_end_t = (torch.clamp(cur_total - self.local_tail_tokens, min=0) // bs) * bs
            n_blocks_t = prefix_end_t // bs
            if self.is_q38_indexer:
                assert iq_proj is not None
                qh = iq_proj.reshape(t_len, self.idx_q_heads, self.index_dim)
                if self.idx_q_norm is not None:
                    qh = self.idx_q_norm(qh)
                qh = self._apply_idx_rope_torch(qh, pos).to(torch.float32)
                raw_dots = qh.reshape(t_len * self.idx_q_heads, self.index_dim) @ self._pooled_idx_k.T
                scores_all = F.relu(raw_dots).reshape(t_len, self.idx_q_heads, cap_blocks).sum(dim=(0, 1))
            else:
                iq = (x @ self.idx_q_wt).to(torch.float32).mean(dim=0)
                scores_all = self._pooled_idx_k @ iq
            blk_valid = self._blk_idx_static < n_blocks_t
            scores_tie = torch.where(
                scores_all == 0.0, -1e-20 * (self._blk_idx_static.to(torch.float32) + 1.0), scores_all
            )
            scores_masked = scores_tie.masked_fill(~blk_valid, -1e30)
            top_blk = torch.topk(scores_masked, k=self.max_selected_blocks).indices.sort().values
            blk_tok_idx = (top_blk[:, None] * bs + self._blk_offs_static[None, :]).reshape(-1)
            max_tail = self.local_tail_tokens + bs - 1
            tail_idx = prefix_end_t + torch.arange(max_tail, device=self.device, dtype=torch.int64)
            sel_idx_mask = torch.cat([blk_tok_idx, tail_idx], dim=0)
            sel_idx_safe = torch.cat([blk_tok_idx, tail_idx.clamp(max=cap - 1)], dim=0)

            q_raw = self.q_lin(x)
            if self.has_output_gate:
                qg = q_raw.reshape(t_len, self.num_q_heads, 2 * self.head_dim)
                q, gate = qg[..., : self.head_dim], qg[..., self.head_dim :]
            else:
                if self.q_norm is not None and self.q_norm_flat:
                    q_raw = self.q_norm(q_raw)
                q, gate = q_raw.reshape(t_len, self.num_q_heads, self.head_dim), None
            k_raw = self.k_lin(x)
            if self.k_norm is not None and self.k_norm_flat:
                k_raw = self.k_norm(k_raw)
            k = k_raw.reshape(t_len, self.num_kv_heads, self.head_dim)
            v = self.v_lin(x).reshape(t_len, self.num_kv_heads, self.head_dim)
            if self.q_norm is not None and not self.q_norm_flat:
                q = self.q_norm(q)
            if self.k_norm is not None and not self.k_norm_flat:
                k = self.k_norm(k)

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

            self._k_cache.index_copy_(0, kv_slots, k)
            self._v_cache.index_copy_(0, kv_slots, v)
            cur_start_t = self._kv_pos_gpu.clone()
            self._kv_pos_gpu.add_(t_len)
            self._kv_len += t_len

            k_sel = self._k_cache[sel_idx_safe]
            v_sel = self._v_cache[sel_idx_safe]
            rep = self.num_q_heads // self.num_kv_heads
            k_exp = k_sel.repeat_interleave(rep, dim=1) if rep > 1 else k_sel
            v_exp = v_sel.repeat_interleave(rep, dim=1) if rep > 1 else v_sel
            q_b = q.permute(1, 0, 2).unsqueeze(0)
            k_b = k_exp.permute(1, 0, 2).unsqueeze(0)
            v_b = v_exp.permute(1, 0, 2).unsqueeze(0)
            if t_meta is not None and ("anc_mask_dev" in t_meta or "anc_mask_list" in t_meta):
                anc_t = (
                    t_meta["anc_mask_dev"].to(torch.int64)
                    if "anc_mask_dev" in t_meta
                    else torch.tensor(t_meta["anc_mask_list"], device=self.device, dtype=torch.int64)
                )
                is_pref = sel_idx_mask[None, :] < cur_start_t
                k_loc = torch.clamp(sel_idx_mask[None, :] - cur_start_t, min=0)
                in_rng = (sel_idx_mask[None, :] >= cur_start_t) & (sel_idx_mask[None, :] < (cur_start_t + t_len))
                tree_ok = (((anc_t[:, None] >> torch.clamp(k_loc, max=t_len - 1)) & 1) != 0) & in_rng
                valid = is_pref | tree_ok
            else:
                valid = sel_idx_mask[None, :] <= pos[:, None]
            attn = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=valid[None, None], scale=self.scale)
            out = attn[0].permute(1, 0, 2)
            if gate is not None:
                out = out * torch.sigmoid(gate)
            return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))

        if t_meta is not None and "depth_list" in t_meta:
            pos = start + torch.tensor(t_meta["depth_list"], device=self.device, dtype=torch.int64)
        else:
            pos = torch.arange(start, start + t_len, device=self.device, dtype=torch.int64)

        if self.is_q38_indexer:
            assert iq_proj is not None
            qh = iq_proj.reshape(t_len, self.idx_q_heads, self.index_dim)
            if self.idx_q_norm is not None:
                qh = self.idx_q_norm(qh)
            qh = _apply_rope_1d_torch(qh, pos, self.index_dim, self.rope_theta, self.rotary_dim).to(torch.float32)

            if self.incremental_pool:
                pool = self._pooled_idx_k[:n_blocks]
            else:
                ik_blk = (
                    self._idx_k_cache[:prefix_end]
                    .reshape(n_blocks, self.block_size, self.index_dim)
                    .to(torch.float32)
                    .mean(dim=1)
                    .to(x.dtype)
                )
                if self.idx_k_norm is not None:
                    ik_blk = self.idx_k_norm(ik_blk)
                blk_pos = torch.arange(0, n_blocks, device=self.device, dtype=torch.int64) * self.block_size
                pool = _apply_rope_1d_torch(
                    ik_blk.unsqueeze(1), blk_pos, self.index_dim, self.rope_theta, self.rotary_dim
                )[:, 0, :].to(torch.float32)
            raw_dots = qh.reshape(t_len * self.idx_q_heads, self.index_dim) @ pool.T
            scores = F.relu(raw_dots).reshape(t_len, self.idx_q_heads, n_blocks).sum(dim=(0, 1))
        else:
            iq = (x @ self.idx_q_wt).to(torch.float32).mean(dim=0)
            if self.incremental_pool:
                ik_blk = self._pooled_idx_k[:n_blocks]
            else:
                ik_shaped = self._idx_k_cache[:prefix_end].reshape(n_blocks, self.block_size, self.index_dim)
                ik_blk = ik_shaped.to(torch.float32).mean(dim=1)
            scores = ik_blk @ iq

        blk_idx_e = torch.arange(n_blocks, device=self.device, dtype=torch.float32)
        scores_tie = torch.where(scores == 0.0, -1e-20 * (blk_idx_e + 1.0), scores)
        top_blk = torch.topk(scores_tie, k=self.max_selected_blocks).indices.sort().values
        blk_offsets = top_blk[:, None] * self.block_size + torch.arange(self.block_size, device=self.device)[None, :]
        tail_idx = torch.arange(prefix_end, start + t_len, device=self.device)
        sel_idx = torch.cat([blk_offsets.reshape(-1), tail_idx], dim=0)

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
        q = _apply_rope_1d_torch(q, pos, self.head_dim, self.rope_theta, self.rotary_dim)
        k = _apply_rope_1d_torch(k, pos, self.head_dim, self.rope_theta, self.rotary_dim)
        k_all, v_all, _ = self._append_kv_torch(k, v)

        k_sel = k_all[sel_idx]
        v_sel = v_all[sel_idx]
        rep = self.num_q_heads // self.num_kv_heads
        k_exp = k_sel.repeat_interleave(rep, dim=1) if rep > 1 else k_sel
        v_exp = v_sel.repeat_interleave(rep, dim=1) if rep > 1 else v_sel

        q_b = q.permute(1, 0, 2).unsqueeze(0)
        k_b = k_exp.permute(1, 0, 2).unsqueeze(0)
        v_b = v_exp.permute(1, 0, 2).unsqueeze(0)
        if t_meta is not None and "anc_mask_list" in t_meta:
            anc_t = torch.tensor(t_meta["anc_mask_list"], device=self.device, dtype=torch.int64)
            is_pref = sel_idx[None, :] < start
            k_loc = torch.clamp(sel_idx[None, :] - start, min=0)
            in_rng = (sel_idx[None, :] >= start) & (sel_idx[None, :] < (start + t_len))
            tree_ok = (((anc_t[:, None] >> torch.clamp(k_loc, max=t_len - 1)) & 1) != 0) & in_rng
            valid = is_pref | tree_ok
        else:
            valid = sel_idx[None, :] <= pos[:, None]
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=valid[None, None], scale=self.scale)
        out = attn[0].permute(1, 0, 2)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_lin(out.reshape(t_len, self.num_q_heads * self.head_dim))
