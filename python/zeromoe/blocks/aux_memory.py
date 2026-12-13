"""Zero-VRAM Memory-Mapped PLE / Engram Auxiliary Lookup Layer (`Qwen4-35B-A3B` 20B & `Qwen3.8-Flash-Next` 51B)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from zeromoe._rs import PyPleMmapTable
from zeromoe.blocks.mixers import MLXDenseLinear, TorchDenseLinear, preferred_torch_dtype
from zeromoe.kernels import HAS_MLX, HAS_TORCH

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

try:
    from zeromoe.kernels.cuda_fused_ops import HAS_FUSED_TRITON, triton_ple_gate_and_norm
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False


class PLEEngramLayer:
    """Zero-VRAM OS-paged N-gram lookup table backed by Rust `PyPleMmapTable` (`MADV_RANDOM`).

    Gathers `num_heads` hashed trigram rows (`(prev2, prev1, cur, head)`) from `ple_ngram.bin`,
    casts `int8` rows to `float16` scaled by `row_scale`, and projects into `[M, hidden_dim]`.
    """

    def __init__(
        self,
        ple_bin_path: str | Path,
        *,
        row_bytes: int,
        num_heads: int,
        proj_w: np.ndarray,
        ple_scale: float = 1.0,
        row_scale: float = 1.0 / 127.0,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.table = PyPleMmapTable(str(ple_bin_path), int(row_bytes))
        self.row_bytes = int(row_bytes)
        self.num_heads = int(num_heads)
        self.feat_dim = self.num_heads * self.row_bytes
        self.ple_scale = float(ple_scale)
        self.row_scale = float(row_scale)
        self.backend = backend
        self.device = device

        if proj_w.shape[1] != self.feat_dim:
            raise ValueError(f"PLE proj_w expected in_dim={self.feat_dim}, got {proj_w.shape}")

        scaled_out_in = (proj_w.astype(np.float32) * (self.ple_scale * self.row_scale)).astype(np.float16)
        if backend == "mlx":
            self.proj_lin: Any = MLXDenseLinear(scaled_out_in)
            self.proj_wt = None
        else:
            self.proj_lin = None
            self._torch_dtype = preferred_torch_dtype(device)
            self.proj_wt = torch.as_tensor(
                np.ascontiguousarray(scaled_out_in.T), device=device, dtype=self._torch_dtype
            )

    def gather_features_cpu(
        self,
        context_before: list[int],
        token_ids: list[int],
        *,
        tree_plan: Any | None = None,
    ) -> np.ndarray:
        """Gather `[M, feat_dim]` float16 N-gram features on CPU (supports both linear and branching trees)."""
        m_count = len(token_ids)
        if m_count == 0:
            return np.zeros((0, self.feat_dim), dtype=np.float16)
        ctx_tail = [int(t) for t in context_before[-2:]]
        is_tree = tree_plan is not None and m_count >= 2 and not bool(getattr(tree_plan, "is_linear", True))
        if is_tree:
            p_list: list[int] = list(tree_plan.parent_idx)
            node_tails: list[list[int]] = []
            chunks: list[np.ndarray] = []
            for i in range(m_count):
                p = p_list[i] if i < len(p_list) else 0
                prev_t = ctx_tail if p < 0 else node_tails[p]
                win = [*prev_t, int(token_ids[i])]
                raw_i = self.table.gather_batch_ngram_rows([t & 0xFFFFFFFF for t in win], 1, self.num_heads)
                chunks.append(np.frombuffer(raw_i, dtype=np.int8).reshape(1, self.feat_dim).astype(np.float16))
                node_tails.append(win[-2:])
            return np.ascontiguousarray(np.concatenate(chunks, axis=0))

        tail_window = [t & 0xFFFFFFFF for t in (*ctx_tail, *(int(x) for x in token_ids))]
        raw = self.table.gather_batch_ngram_rows(tail_window, m_count, self.num_heads)
        return np.frombuffer(raw, dtype=np.int8).reshape(m_count, self.feat_dim).astype(np.float16)

    def forward_from_feat_gpu(self, feat_t: Any) -> Any:
        """Pure-device `CUDAGraph`-capturable projection `[M, feat_dim] -> [M, hidden_dim]`."""
        if self.backend == "mlx":
            return self.proj_lin(feat_t)
        return feat_t @ self.proj_wt

    def prefetch_draft_tokens_async(
        self,
        draft_tokens_or_2d: Any,
        *,
        cur_tok: int | None = None,
        context_tail: list[int] | None = None,
        tree_plan: Any | None = None,
    ) -> int:
        """Warm `PleDirectClockTable` N-gram rows on the Rust background worker during speculative drafting."""
        ctx = [int(t) & 0xFFFFFFFF for t in (context_tail[-2:] if context_tail else [])]
        row_ids: list[int] = []
        if tree_plan is not None:
            toks = [int(t) & 0xFFFFFFFF for t in tree_plan.tokens]
            p_list = list(tree_plan.parent_idx)
            node_tails: list[list[int]] = []
            for i, tok in enumerate(toks):
                p = p_list[i] if i < len(p_list) else 0
                prev_t = ctx if p < 0 else node_tails[p]
                win = [*prev_t, tok]
                row_ids.extend(self.table.compute_ngram_row_ids(win, 1, self.num_heads))
                node_tails.append(win[-2:])
        elif draft_tokens_or_2d and isinstance(draft_tokens_or_2d[0], list | tuple):
            cur_ctx = list(ctx)
            if cur_tok is not None:
                t0 = int(cur_tok) & 0xFFFFFFFF
                win0 = [*cur_ctx, t0]
                row_ids.extend(self.table.compute_ngram_row_ids(win0, 1, self.num_heads))
                cur_ctx = win0[-2:]
            for depth_cands in draft_tokens_or_2d:
                if not depth_cands:
                    break
                for cand in depth_cands:
                    tc = int(cand) & 0xFFFFFFFF
                    row_ids.extend(self.table.compute_ngram_row_ids([*cur_ctx, tc], 1, self.num_heads))
                cur_ctx = [*cur_ctx, int(depth_cands[0]) & 0xFFFFFFFF][-2:]
        else:
            seq = list(ctx)
            m_cnt = 0
            if cur_tok is not None:
                seq.append(int(cur_tok) & 0xFFFFFFFF)
                m_cnt += 1
            for tok in draft_tokens_or_2d or ():
                seq.append(int(tok) & 0xFFFFFFFF)
                m_cnt += 1
            if m_cnt > 0:
                row_ids.extend(self.table.compute_ngram_row_ids(seq, m_cnt, self.num_heads))

        if not row_ids:
            return 0
        dedup = list(dict.fromkeys(int(r) for r in row_ids))
        self.table.prefetch_rows_async(dedup)
        return len(dedup)

    def forward(self, context_plus_tokens: list[int], m_count: int, *, tree_plan: Any | None = None) -> Any:
        """Gather N-gram memory features for the trailing `m_count` tokens in O(m_count) time."""
        m = int(m_count)
        ctx_before = context_plus_tokens[:-m][-2:] if m < len(context_plus_tokens) else []
        tok_ids = context_plus_tokens[-m:] if m > 0 else []
        rows_f16 = self.gather_features_cpu(ctx_before, tok_ids, tree_plan=tree_plan)
        if self.backend == "mlx":
            return self.proj_lin(mx.array(rows_f16))
        return torch.as_tensor(rows_f16, device=self.device, dtype=self._torch_dtype) @ self.proj_wt


class Qwen38PLELayer:
    """Exact `qwen4_exp_text` (`Qwen3.8-Flash-Next` 51B) Per-Layer Embedding (`PLE`) N-gram block (`0 GiB` VRAM).

    Executes at 0-based `layer_idx` (`ple_layer_ids[0] - 1 = 1`):
    1. Gathers `16` hashed bigram/trigram 160-d rows (`2560`-d total) from `ple_ngram.bin` (`100` bytes/row `q4_g32`)
       via zero-GIL Rust `PyPleMmapTable.gather_qwen38_q4_g32_f16` (`MADV_RANDOM`, `eos_id` history reset).
    2. Projects `[S, 2560]` through `key_proj -> [S, 4, H]` and `value_proj -> [S, H]`.
    3. Per stream `b in 0..3`: `dot = sum(rms0(key_b) * rms0(hyper_b)) / sqrt(H)`,
       `shaped = copysign(sqrt(max(|dot|, 1e-6)), dot)`, `g = sigmoid(shaped)`, `gated_b = g * value`.
    4. Applies `rms0(gated_b, norm_conv_b)` + causal stride-`ngram_size` (`3`) depthwise `conv1d` (`K=4`, ring `9`),
       returning `ple_out = gated + silu(conv_out)` (`[S, 4, H]`), added directly to `hyper` with O(1) spec rollback!
    """

    def __init__(
        self,
        ple_bin_path: str | Path,
        *,
        row_bytes: int,
        hidden_dim: int,
        num_streams: int,
        ngram_size: int,
        heads_per_ngram: int,
        conv_kernel: int,
        eos_id: int,
        multipliers: np.ndarray,
        head_vocab: np.ndarray,
        head_offset: np.ndarray,
        key_proj_w: Any,
        value_proj_w: Any,
        norm_key_w: np.ndarray,
        norm_query_w: np.ndarray,
        norm_conv_w: np.ndarray,
        conv_w: np.ndarray,
        rms_norm_eps: float = 1e-6,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.table = PyPleMmapTable(str(ple_bin_path), int(row_bytes))
        self.hidden_dim = int(hidden_dim)
        self.num_streams = int(num_streams)
        self.width = self.num_streams * self.hidden_dim
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.num_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim = int(norm_value_dim := (key_proj_w.shape[1] // self.num_heads))
        del norm_value_dim
        self.ple_dim = self.num_heads * self.head_dim
        self.conv_kernel = int(conv_kernel)
        self.ring_len = (self.conv_kernel - 1) * self.ngram_size  # (4 - 1) * 3 = 9
        self.eos_id = int(eos_id)
        self.eps = float(rms_norm_eps)
        self.backend = backend
        self.device = device
        self.inv_sqrt_h = self.hidden_dim**-0.5

        self.multipliers_list = [int(v) for v in np.asarray(multipliers, dtype=np.int64).reshape(-1)]
        self.head_vocab_list = [int(v) for v in np.asarray(head_vocab, dtype=np.int64).reshape(-1)]
        self.head_offset_list = [int(v) for v in np.asarray(head_offset, dtype=np.int64).reshape(-1)]

        nk_f32 = (norm_key_w.astype(np.float32) + 1.0).reshape(self.num_streams, self.hidden_dim)
        nq_f32 = (norm_query_w.astype(np.float32) + 1.0).reshape(self.num_streams, self.hidden_dim)
        nc_f32 = (norm_conv_w.astype(np.float32) + 1.0).reshape(self.num_streams, self.hidden_dim)
        cw_2d = np.ascontiguousarray(conv_w.reshape(self.width, self.conv_kernel).T, dtype=np.float32)  # [K, W]

        if backend == "mlx":
            self.key_lin: Any = MLXDenseLinear(key_proj_w)
            self.val_lin: Any = MLXDenseLinear(value_proj_w)
            self.norm_key_w = mx.array(nk_f32.astype(np.float16))
            self.norm_query_w = mx.array(nq_f32.astype(np.float16))
            self.norm_conv_w = mx.array(nc_f32.astype(np.float16))
            self.conv_wt = mx.array(cw_2d.astype(np.float16))
            self._torch_dtype = None
        else:
            dt = preferred_torch_dtype(device)
            self._torch_dtype = dt
            self.key_lin = TorchDenseLinear(key_proj_w, device=device)
            self.val_lin = TorchDenseLinear(value_proj_w, device=device)
            self.norm_key_w = torch.as_tensor(nk_f32, device=device, dtype=dt)
            self.norm_query_w = torch.as_tensor(nq_f32, device=device, dtype=dt)
            self.norm_conv_w = torch.as_tensor(nc_f32, device=device, dtype=dt)
            self.conv_wt = torch.as_tensor(cw_2d, device=device, dtype=dt)

        self._history: list[int] = []
        self._ring: Any = None
        self._spec_active = False
        self._spec_snaps: list[tuple[list[int], Any]] = []
        self._cg_ring_cap: int = 0
        self._cg_ring_buf: Any = None
        self._cg_hist_snaps: list[list[int]] = []
        self.reset_state()

    def enable_static_spec_ring(self, max_spec_m: int) -> None:
        """Pre-allocate static GPU conv-ring snapshot buffer `[max_spec_m + 1, 9, W]` for `CUDAGraph` replay."""
        if self.backend != "torch" or not HAS_TORCH:
            return
        cap = max(1, int(max_spec_m))
        self._cg_ring_cap = cap
        self._cg_ring_buf = torch.zeros(
            (cap + 1, self.ring_len, self.width), device=self.device, dtype=self._torch_dtype
        )

    def reset_state(self) -> None:
        self._history = []
        self._spec_active = False
        self._spec_snaps.clear()
        self._cg_hist_snaps.clear()
        if self.backend == "mlx":
            self._ring = mx.zeros((self.ring_len, self.width), dtype=mx.float16)
        elif self._ring is not None and self._cg_ring_cap > 0:
            self._ring.zero_()
        else:
            self._ring = torch.zeros((self.ring_len, self.width), device=self.device, dtype=self._torch_dtype)

    def _clone_snap(self) -> tuple[list[int], Any]:
        if self.backend == "mlx":
            return (list(self._history), self._ring)
        return (list(self._history), self._ring.clone())

    def begin_speculative(self) -> None:
        self._spec_active = True
        if self._cg_ring_cap > 0 and self._cg_ring_buf is not None:
            self._spec_snaps.clear()
            self._cg_hist_snaps = [list(self._history)]
        else:
            self._spec_snaps = [self._clone_snap()]

    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        if not self._spec_active:
            return
        if self._cg_ring_cap > 0 and self._cg_ring_buf is not None and not self._spec_snaps:
            slot = int(n_accepted)
            if 0 <= slot < len(self._cg_hist_snaps):
                self._history = list(self._cg_hist_snaps[slot])
            if 0 <= slot <= self._cg_ring_cap:
                self._ring.copy_(self._cg_ring_buf[slot])
            self._cg_hist_snaps.clear()
            self._spec_active = False
            return
        if n_accepted < len(self._spec_snaps):
            hist, rg = self._spec_snaps[n_accepted]
            self._history = list(hist)
            if self.backend == "mlx":
                self._ring = rg
            else:
                self._ring.copy_(rg)
        self._spec_snaps.clear()
        self._spec_active = False

    def commit_speculative_tree(self, accepted_path: list[int], total_verified: int) -> None:
        """O(1) lossless PLE N-gram + conv-ring commit along a winning speculative tree path."""
        if not self._spec_active:
            return
        slot = (int(accepted_path[-1]) + 1) if accepted_path else 0
        if self._cg_ring_cap > 0 and self._cg_ring_buf is not None and not self._spec_snaps:
            if 0 <= slot < len(self._cg_hist_snaps):
                self._history = list(self._cg_hist_snaps[slot])
            if 0 <= slot <= self._cg_ring_cap:
                self._ring.copy_(self._cg_ring_buf[slot])
            self._cg_hist_snaps.clear()
            self._spec_active = False
            return
        if 0 <= slot < len(self._spec_snaps):
            hist, rg = self._spec_snaps[slot]
            self._history = list(hist)
            if self.backend == "mlx":
                self._ring = rg
            else:
                self._ring.copy_(rg)
        self._spec_snaps.clear()
        self._spec_active = False

    def export_state(self) -> Any:
        return self._clone_snap()

    def import_state(self, state: Any) -> None:
        hist, rg = state
        self._history = list(hist)
        if self.backend == "mlx":
            self._ring = rg
        else:
            self._ring.copy_(rg)
        self._spec_snaps.clear()
        self._spec_active = False

    def _step_history_list(self, init_hist: list[int], tok_ids: list[int]) -> list[list[int]]:
        cur = list(init_hist)
        snaps: list[list[int]] = []
        for t in tok_ids:
            if t == self.eos_id:
                cur = []
            elif len(cur) < 2:
                cur.append(t)
            else:
                cur = [cur[1], t]
            snaps.append(list(cur))
        return snaps

    def _compute_token_rows(self, tok: int, hist: list[int]) -> tuple[list[int], list[int]]:
        u64_mask = (1 << 64) - 1
        sign_bit = 1 << 63
        p1 = hist[-1] if hist else self.eos_id
        p2 = hist[-2] if len(hist) >= 2 else self.eos_id
        m0 = self.multipliers_list[0] & u64_mask
        m1 = self.multipliers_list[1] & u64_mask
        m2 = self.multipliers_list[2] & u64_mask
        t_u = int(tok) & u64_mask
        p1_u = int(p1) & u64_mask
        p2_u = int(p2) & u64_mask
        n_rows = self.table.num_rows()
        rows: list[int] = []
        for h_i in range(self.num_heads):
            x = ((t_u * m0) ^ (p1_u * m1)) & u64_mask
            if h_i >= self.heads_per_ngram:
                x = (x ^ (p2_u * m2)) & u64_mask
            sx = (x - (1 << 64)) if (x & sign_bit) else x
            mv = self.head_vocab_list[h_i]
            rem = sx % mv
            rows.append((self.head_offset_list[h_i] + rem) % n_rows)
        t_int = int(tok)
        if t_int == self.eos_id:
            next_h: list[int] = []
        elif len(hist) < 2:
            next_h = [*hist, t_int]
        else:
            next_h = [hist[1], t_int]
        return rows, next_h

    def prefetch_draft_tokens_async(
        self,
        draft_tokens_or_2d: Any,
        *,
        cur_tok: int | None = None,
        init_history: list[int] | None = None,
        tree_plan: Any | None = None,
    ) -> int:
        """Warm `PleDirectClockTable` N-gram rows asynchronously in Rust without mutating `self._history`."""
        base_hist = list(self._history if init_history is None else init_history)[:2]
        row_ids: list[int] = []
        if tree_plan is not None:
            p_list = list(tree_plan.parent_idx)
            node_hists: list[list[int]] = []
            for i, raw_t in enumerate(tree_plan.tokens):
                p = p_list[i] if i < len(p_list) else 0
                ph = base_hist if p < 0 else node_hists[p]
                r_i, nh_i = self._compute_token_rows(int(raw_t), ph)
                row_ids.extend(r_i)
                node_hists.append(nh_i)
        elif draft_tokens_or_2d and isinstance(draft_tokens_or_2d[0], list | tuple):
            cur_h = base_hist
            if cur_tok is not None:
                r0, cur_h = self._compute_token_rows(int(cur_tok), cur_h)
                row_ids.extend(r0)
            for depth_cands in draft_tokens_or_2d:
                if not depth_cands:
                    break
                next_h = cur_h
                for idx_c, cand in enumerate(depth_cands):
                    rc, nh = self._compute_token_rows(int(cand), cur_h)
                    row_ids.extend(rc)
                    if idx_c == 0:
                        next_h = nh
                cur_h = next_h
        else:
            cur_h = base_hist
            if cur_tok is not None:
                r0, cur_h = self._compute_token_rows(int(cur_tok), cur_h)
                row_ids.extend(r0)
            for raw_t in draft_tokens_or_2d or ():
                rt, cur_h = self._compute_token_rows(int(raw_t), cur_h)
                row_ids.extend(rt)

        if not row_ids:
            return 0
        dedup = list(dict.fromkeys(int(r) for r in row_ids))
        self.table.prefetch_rows_async(dedup)
        return len(dedup)

    def forward(self, token_ids: list[int], hyper: Any, *, tree_plan: Any | None = None) -> Any:
        """Compute `ple_out [S, 4, H]` and advance N-gram history + stride-3 conv ring (linear or tree)."""
        s_len = len(token_ids)
        ids_i64 = [int(t) for t in token_ids]
        init_h = list(self._history)
        is_tree = (
            tree_plan is not None
            and (not getattr(tree_plan, "is_linear", False))
            and s_len >= 2
            and self._spec_active
        )

        if is_tree:
            parent_list: list[int] = list(tree_plan.parent_idx)
            node_hists: list[list[int]] = []
            emb_rows: list[np.ndarray] = []
            for i in range(s_len):
                p = parent_list[i]
                p_hist = init_h if p < 0 else node_hists[p]
                raw_i, nh_i = self.table.gather_qwen38_q4_g32_f16(
                    [ids_i64[i]],
                    p_hist,
                    self.eos_id,
                    self.heads_per_ngram,
                    self.head_dim,
                    self.multipliers_list,
                    self.head_vocab_list,
                    self.head_offset_list,
                )
                emb_rows.append(np.frombuffer(raw_i, dtype=np.float16).reshape(1, self.ple_dim))
                node_hists.append([int(x) for x in nh_i])
            embs_np = np.concatenate(emb_rows, axis=0)
            hist_snaps = node_hists
        else:
            raw_f16, new_hist = self.table.gather_qwen38_q4_g32_f16(
                ids_i64,
                init_h,
                self.eos_id,
                self.heads_per_ngram,
                self.head_dim,
                self.multipliers_list,
                self.head_vocab_list,
                self.head_offset_list,
            )
            embs_np = np.frombuffer(raw_f16, dtype=np.float16).reshape(s_len, self.ple_dim)
            hist_snaps = self._step_history_list(init_h, ids_i64) if self._spec_active else []
            self._history = [int(x) for x in new_hist]

        c, h = self.num_streams, self.hidden_dim
        if self.backend == "mlx":
            emb = mx.array(embs_np).astype(hyper.dtype)
            keys = self.key_lin(emb).reshape(s_len, c, h)
            val = self.val_lin(emb)  # [S, H]

            kf = keys.astype(mx.float32)
            kn = (kf * mx.rsqrt(mx.mean(kf * kf, axis=-1, keepdims=True) + self.eps)) * self.norm_key_w[
                None, :, :
            ].astype(mx.float32)
            qf = hyper.astype(mx.float32)
            qn = (qf * mx.rsqrt(mx.mean(qf * qf, axis=-1, keepdims=True) + self.eps)) * self.norm_query_w[
                None, :, :
            ].astype(mx.float32)

            dot = mx.sum(kn * qn, axis=-1, keepdims=True) * self.inv_sqrt_h  # [S, 4, 1]
            sign = mx.where(dot < 0.0, -1.0, 1.0)
            shaped = sign * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6))
            g = mx.sigmoid(shaped)
            gated = (g * val[:, None, :].astype(mx.float32)).astype(hyper.dtype)  # [S, 4, H]

            gf = gated.astype(mx.float32)
            norm_c = (
                (gf * mx.rsqrt(mx.mean(gf * gf, axis=-1, keepdims=True) + self.eps)).astype(hyper.dtype)
                * self.norm_conv_w[None, :, :]
            ).reshape(s_len, self.width)

            if is_tree:
                parent_list = list(tree_plan.parent_idx)
                node_rings: list[Any] = []
                conv_rows: list[Any] = []
                for s_i in range(s_len):
                    p = parent_list[s_i]
                    prev_r = self._ring if p < 0 else node_rings[p]
                    pad_i = mx.concatenate([prev_r, norm_c[s_i : s_i + 1]], axis=0)
                    acc_i = pad_i[0] * self.conv_wt[0]
                    for k_tap in range(1, self.conv_kernel):
                        acc_i = acc_i + pad_i[k_tap * self.ngram_size] * self.conv_wt[k_tap]
                    conv_rows.append(acc_i)
                    next_r = pad_i[1 : 1 + self.ring_len]
                    node_rings.append(next_r)
                    self._spec_snaps.append((hist_snaps[s_i], next_r))
                conv_acc = mx.stack(conv_rows, axis=0)
                conv_silu = (conv_acc * mx.sigmoid(conv_acc)).reshape(s_len, c, h)
                return gated + conv_silu

            padded = mx.concatenate([self._ring, norm_c], axis=0)  # [9 + S, W]
            conv_acc = padded[0:s_len] * self.conv_wt[0]
            for k_tap in range(1, self.conv_kernel):
                off = k_tap * self.ngram_size
                conv_acc = conv_acc + padded[off : off + s_len] * self.conv_wt[k_tap]
            conv_silu = (conv_acc * mx.sigmoid(conv_acc)).reshape(s_len, c, h)

            if self._spec_active:
                for s_i in range(s_len):
                    self._spec_snaps.append((hist_snaps[s_i], padded[s_i + 1 : s_i + 1 + self.ring_len]))
            self._ring = padded[s_len : s_len + self.ring_len]
            return gated + conv_silu

        emb_t = torch.as_tensor(embs_np.copy(), device=self.device, dtype=hyper.dtype)
        keys = self.key_lin(emb_t).reshape(s_len, c, h)
        val = self.val_lin(emb_t)

        if HAS_FUSED_TRITON and hyper.is_cuda and h <= 8192:
            gated, norm_c = triton_ple_gate_and_norm(
                keys,
                hyper,
                val,
                self.norm_key_w,
                self.norm_query_w,
                self.norm_conv_w,
                eps=self.eps,
                inv_sqrt_h=self.inv_sqrt_h,
            )
        else:
            kf = keys.to(torch.float32)
            nk_w = self.norm_key_w.unsqueeze(0).to(torch.float32)
            kn = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + self.eps)) * nk_w
            qf = hyper.to(torch.float32)
            nq_w = self.norm_query_w.unsqueeze(0).to(torch.float32)
            qn = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + self.eps)) * nq_w

            dot = (kn * qn).sum(dim=-1, keepdim=True) * self.inv_sqrt_h
            shaped = torch.copysign(torch.sqrt(torch.clamp(dot.abs(), min=1e-6)), dot)
            g = torch.sigmoid(shaped)
            gated = (g * val.unsqueeze(1).to(torch.float32)).to(hyper.dtype)

            gf = gated.to(torch.float32)
            norm_c = (
                (gf * torch.rsqrt(gf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(hyper.dtype)
                * self.norm_conv_w.unsqueeze(0)
            ).reshape(s_len, self.width)

        if is_tree:
            parent_list = list(tree_plan.parent_idx)
            node_rings_t: list[Any] = []
            conv_rows_t: list[Any] = []
            for s_i in range(s_len):
                p = parent_list[s_i]
                prev_r = self._ring if p < 0 else node_rings_t[p]
                pad_i = torch.cat([prev_r, norm_c[s_i : s_i + 1]], dim=0)
                acc_i = pad_i[0] * self.conv_wt[0]
                for k_tap in range(1, self.conv_kernel):
                    acc_i = acc_i + pad_i[k_tap * self.ngram_size] * self.conv_wt[k_tap]
                conv_rows_t.append(acc_i)
                next_r = pad_i[1 : 1 + self.ring_len].clone()
                node_rings_t.append(next_r)
                self._spec_snaps.append((hist_snaps[s_i], next_r))
            conv_acc = torch.stack(conv_rows_t, dim=0)
            conv_silu = F.silu(conv_acc).reshape(s_len, c, h)
            return gated + conv_silu

        padded = torch.cat([self._ring, norm_c], dim=0)
        conv_acc = padded[0:s_len] * self.conv_wt[0]
        for k_tap in range(1, self.conv_kernel):
            off = k_tap * self.ngram_size
            conv_acc = conv_acc + padded[off : off + s_len] * self.conv_wt[k_tap]
        conv_silu = F.silu(conv_acc).reshape(s_len, c, h)

        if self._spec_active:
            for s_i in range(s_len):
                self._spec_snaps.append((hist_snaps[s_i], padded[s_i + 1 : s_i + 1 + self.ring_len].clone()))
        self._ring.copy_(padded[s_len : s_len + self.ring_len])
        return gated + conv_silu

    def gather_embeddings_cpu(self, token_ids: list[int], *, tree_plan: Any | None = None) -> np.ndarray:
        """Host-side zero-GIL Rust mmap gather + N-gram history update prior to `CUDAGraph` replay."""
        s_len = len(token_ids)
        ids_i64 = [int(t) for t in token_ids]
        init_h = list(self._history)
        is_tree = (
            tree_plan is not None
            and (not getattr(tree_plan, "is_linear", False))
            and s_len >= 2
            and self._spec_active
        )

        if is_tree:
            p_list: list[int] = list(tree_plan.parent_idx)
            node_hists: list[list[int]] = []
            emb_rows: list[np.ndarray] = []
            for i in range(s_len):
                p = p_list[i] if i < len(p_list) else 0
                p_hist = init_h if p < 0 else node_hists[p]
                raw_i, nh_i = self.table.gather_qwen38_q4_g32_f16(
                    [ids_i64[i]],
                    p_hist,
                    self.eos_id,
                    self.heads_per_ngram,
                    self.head_dim,
                    self.multipliers_list,
                    self.head_vocab_list,
                    self.head_offset_list,
                )
                emb_rows.append(np.frombuffer(raw_i, dtype=np.float16).reshape(1, self.ple_dim))
                node_hists.append([int(x) for x in nh_i])
            embs_np = np.concatenate(emb_rows, axis=0)
            self._cg_hist_snaps = [init_h, *node_hists]
            return np.ascontiguousarray(embs_np)

        raw_f16, new_hist = self.table.gather_qwen38_q4_g32_f16(
            ids_i64,
            init_h,
            self.eos_id,
            self.heads_per_ngram,
            self.head_dim,
            self.multipliers_list,
            self.head_vocab_list,
            self.head_offset_list,
        )
        embs_np = np.frombuffer(raw_f16, dtype=np.float16).reshape(s_len, self.ple_dim).copy()
        if self._spec_active:
            self._cg_hist_snaps = [init_h, *self._step_history_list(init_h, ids_i64)]
        else:
            self._history = [int(x) for x in new_hist]
        return embs_np

    def forward_from_emb_gpu(
        self,
        emb_t: Any,
        hyper: Any,
        *,
        is_spec: bool,
        parent_dev: Any | None = None,
    ) -> Any:
        """Pure-GPU `CUDAGraph`-capturable PLE gating + stride-3 depthwise conv (`M=1` or speculative linear/tree)."""
        s_len = int(emb_t.shape[0])
        c, h = self.num_streams, self.hidden_dim
        keys = self.key_lin(emb_t).reshape(s_len, c, h)
        val = self.val_lin(emb_t)

        if HAS_FUSED_TRITON and hyper.is_cuda and h <= 8192:
            gated, norm_c = triton_ple_gate_and_norm(
                keys,
                hyper,
                val,
                self.norm_key_w,
                self.norm_query_w,
                self.norm_conv_w,
                eps=self.eps,
                inv_sqrt_h=self.inv_sqrt_h,
            )
        else:
            kf = keys.to(torch.float32)
            nk_w = self.norm_key_w.unsqueeze(0).to(torch.float32)
            kn = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + self.eps)) * nk_w
            qf = hyper.to(torch.float32)
            nq_w = self.norm_query_w.unsqueeze(0).to(torch.float32)
            qn = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + self.eps)) * nq_w

            dot = (kn * qn).sum(dim=-1, keepdim=True) * self.inv_sqrt_h
            shaped = torch.copysign(torch.sqrt(torch.clamp(dot.abs(), min=1e-6)), dot)
            g = torch.sigmoid(shaped)
            gated = (g * val.unsqueeze(1).to(torch.float32)).to(hyper.dtype)

            gf = gated.to(torch.float32)
            norm_c = (
                (gf * torch.rsqrt(gf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(hyper.dtype)
                * self.norm_conv_w.unsqueeze(0)
            ).reshape(s_len, self.width)

        if not is_spec:
            padded = torch.cat([self._ring, norm_c], dim=0)
            conv_acc = padded[0:s_len] * self.conv_wt[0]
            for k_tap in range(1, self.conv_kernel):
                off = k_tap * self.ngram_size
                conv_acc = conv_acc + padded[off : off + s_len] * self.conv_wt[k_tap]
            conv_silu = F.silu(conv_acc).reshape(s_len, c, h)
            self._ring.copy_(padded[s_len : s_len + self.ring_len])
            return gated + conv_silu

        assert self._cg_ring_buf is not None
        self._cg_ring_buf[0].copy_(self._ring)
        conv_rows: list[Any] = []
        for s_i in range(s_len):
            if parent_dev is not None:
                p_slot = (parent_dev[s_i : s_i + 1] + 1).to(torch.int64)
                prev_r = self._cg_ring_buf.index_select(0, p_slot).squeeze(0)
            else:
                prev_r = self._cg_ring_buf[s_i]
            pad_i = torch.cat([prev_r, norm_c[s_i : s_i + 1]], dim=0)
            acc_i = pad_i[0] * self.conv_wt[0]
            for k_tap in range(1, self.conv_kernel):
                acc_i = acc_i + pad_i[k_tap * self.ngram_size] * self.conv_wt[k_tap]
            conv_rows.append(acc_i)
            self._cg_ring_buf[s_i + 1].copy_(pad_i[1 : 1 + self.ring_len])
        conv_acc = torch.stack(conv_rows, dim=0)
        conv_silu = F.silu(conv_acc).reshape(s_len, c, h)
        return gated + conv_silu
