"""1-Pass Parallel Block-Diffusion `DFlashRunner` & `DFlash 2` (`CUDA` + `Apple MLX`, O(1) KV & Conv Rollback)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from zeromoe.blocks.linear_norm import MLXDenseLinear, RMSNorm, TorchDenseLinear, preferred_torch_dtype
from zeromoe.kernels import HAS_MLX, HAS_TORCH, HAS_TRITON
from zeromoe.speculate.mtp_dflash import FRVocabHead

if HAS_MLX:
    import mlx.core as mx
if HAS_TORCH:
    import torch
    import torch.nn.functional as F
if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _dflash_kv_scatter_kernel(
        k_in_ptr,
        v_in_ptr,
        k_buf_ptr,
        v_buf_ptr,
        mask_ptr,
        meta_ptr,
        N_KV: tl.constexpr,
        HD: tl.constexpr,
        MAX_CTX: tl.constexpr,
        B_SZ: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        WRITE_MASK: tl.constexpr,
    ) -> None:
        """Zero-sync ring-buffer KV + 2D causal/sliding-window bool-mask scatter for fused CUDAGraph DFlash."""
        t = tl.program_id(0)
        h = tl.program_id(1)
        pos0 = tl.load(meta_ptr + 0)
        n_valid = tl.load(meta_ptr + 1)
        if t >= n_valid:
            return
        cur_pos = pos0 + t
        dst_slot = cur_pos % MAX_CTX
        offs_d = tl.arange(0, HD)
        src_off = (t * N_KV + h) * HD + offs_d
        dst_off = (h * (MAX_CTX + B_SZ) + dst_slot) * HD + offs_d
        kv = tl.load(k_in_ptr + src_off)
        vv = tl.load(v_in_ptr + src_off)
        tl.store(k_buf_ptr + dst_off, kv)
        tl.store(v_buf_ptr + dst_off, vv)
        if WRITE_MASK and h == 0:
            mask_stride = MAX_CTX + B_SZ
            for q_r in tl.static_range(B_SZ):
                tl.store(mask_ptr + q_r * mask_stride + dst_slot, True)
            if SLIDING_WINDOW > 0 and SLIDING_WINDOW < MAX_CTX:
                if cur_pos >= SLIDING_WINDOW:
                    exp_slot = (cur_pos - SLIDING_WINDOW) % MAX_CTX
                    for q_r in tl.static_range(B_SZ):
                        tl.store(mask_ptr + q_r * mask_stride + exp_slot, False)


@dataclass(frozen=True)
class DFlashConfig:
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    layer_types: tuple[str, ...]
    is_dflash2: bool = False
    is_causal: bool = False
    conv_kernel_size: int = 0
    conv_group_size: int = 0
    selector_rank: int = 0
    selector_top_k: int = 0
    vocab_size: int = 0


@dataclass(frozen=True)
class DFlashProposal:
    """Output of a single `DFlash` / `DFlash 2` block proposal step."""

    token_ids: list[int]
    probs: list[float]
    topk_token_ids: list[list[int]]
    topk_probs: list[list[float]]


class _ExactMLXLinear:
    """Exact unquantized MLX linear layer preserving FP16/FP32 precision for sensitive conv/selector projections."""

    def __init__(self, weight: np.ndarray, *, target_dtype: Any | None = None) -> None:
        if target_dtype is not None:
            dt = target_dtype
        elif weight.dtype == np.float32:
            dt = mx.float32
        else:
            dt = mx.float16
        self.wt = mx.array(weight.T).astype(dt)
        mx.eval(self.wt)

    def __call__(self, x: Any) -> Any:
        if x.dtype != self.wt.dtype:
            return mx.matmul(x.astype(self.wt.dtype), self.wt).astype(x.dtype)
        return mx.matmul(x, self.wt)


def _load_linear(
    raw: dict[str, np.ndarray],
    stem: str,
    *,
    backend: str,
    device: Any,
    dtype: Any | None = None,
    allow_auto_int4: bool = True,
) -> Any:
    qw_k = f"{stem}.qweight"
    if qw_k in raw:
        qw = raw[qw_k]
        sc = raw[f"{stem}.scales"]
        zr = raw[f"{stem}.biases"]
        if backend == "mlx":
            return MLXDenseLinear(prepacked=(mx.array(qw), mx.array(sc), mx.array(zr)))
        return TorchDenseLinear(
            prepacked=(
                torch.as_tensor(qw.view(np.int32), device=device, dtype=torch.int32),
                torch.as_tensor(sc, device=device, dtype=torch.bfloat16),
                torch.as_tensor(zr, device=device, dtype=torch.bfloat16),
            ),
            device=device,
        )
    w = raw[f"{stem}.weight"]
    if backend == "mlx":
        if not allow_auto_int4:
            return _ExactMLXLinear(w)
        return MLXDenseLinear(w)
    lin = TorchDenseLinear(w, device=device, allow_auto_int4=allow_auto_int4)
    if (not lin.is_quant) and dtype is not None and lin.wt.dtype != dtype:
        lin.wt = lin.wt.to(dtype)
        if lin.wt_nk is not None:
            lin.wt_nk = lin.wt_nk.to(dtype)
    return lin


def _make_rmsnorm(
    weight: np.ndarray,
    *,
    eps: float,
    backend: str,
    device: Any,
    dtype: Any | None = None,
) -> RMSNorm:
    rn = RMSNorm(weight, eps=eps, backend=backend, device=device)
    if backend == "torch" and dtype is not None and rn.weight.dtype != dtype:
        rn.weight = rn.weight.to(dtype)
    return rn


class GroupedDynamicCausalConv:
    """DFlash 2 grouped dynamic causal depthwise convolution (`prepare` before sublayer, `finish` after).

    Given `base_kernel [2, K, H]` and `kernel_projection [2 * K * n_groups, H]` (`n_groups = H // group_size`),
    computes input-dependent per-group kernel deltas broadcast across `group_size` channels:
    - `prepare(x)` applies `base_kernel[0] + delta[0]` causally over `x` (zero-padded at position 0) and returns
      `(out_prep, k_fin)` where `k_fin = base_kernel[1] + delta[1]`.
    - `finish(sub_out, k_fin)` applies `k_fin` causally over `sub_out` (zero-padded at position 0).
    """

    def __init__(
        self,
        *,
        base_kernel: np.ndarray,
        proj_raw: dict[str, np.ndarray],
        proj_stem: str,
        hidden_size: int,
        kernel_size: int = 2,
        group_size: int = 16,
        backend: str = "torch",
        device: Any = None,
        dtype: Any | None = None,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.kernel_size = max(1, int(kernel_size))
        self.group_size = max(1, int(group_size))
        if self.hidden_size % self.group_size != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be divisible by conv_group_size={self.group_size}"
            )
        self.n_groups = self.hidden_size // self.group_size
        self.backend = backend
        self.device = device

        bk = np.asarray(base_kernel, dtype=np.float32)
        if bk.shape != (2, self.kernel_size, self.hidden_size):
            raise ValueError(
                f"Expected base_kernel shape (2, {self.kernel_size}, {self.hidden_size}), got {bk.shape}"
            )
        self.proj = _load_linear(
            proj_raw,
            proj_stem,
            backend=backend,
            device=device,
            dtype=dtype,
            allow_auto_int4=False,
        )
        if backend == "mlx":
            self.base_k0 = mx.array(bk[0])
            self.base_k1 = mx.array(bk[1])
            mx.eval(self.base_k0, self.base_k1)
        else:
            self.base_k0 = torch.as_tensor(bk[0], device=device, dtype=torch.float32)
            self.base_k1 = torch.as_tensor(bk[1], device=device, dtype=torch.float32)

    def _apply_causal_conv(self, seq: Any, kernel: Any) -> Any:
        """Apply causal depthwise kernel `[B, K, H]` over `seq [B, H]` with zero-padding at t < 0."""
        b_len = int(seq.shape[0])
        if self.backend == "mlx":
            sf = seq.astype(mx.float32)
            kf = kernel.astype(mx.float32)
            out = kf[:, 0, :] * sf
            for tap in range(1, min(self.kernel_size, b_len)):
                out[tap:] = out[tap:] + kf[tap:, tap, :] * sf[:-tap]
            return out.astype(seq.dtype)

        sf = seq.to(torch.float32)
        kf = kernel.to(torch.float32)
        out = kf[:, 0, :] * sf
        for tap in range(1, min(self.kernel_size, b_len)):
            shifted = torch.cat(
                [torch.zeros((tap, self.hidden_size), device=sf.device, dtype=torch.float32), sf[:-tap]],
                dim=0,
            )
            out = out + kf[:, tap, :] * shifted
        return out.to(seq.dtype)

    def prepare(self, x: Any) -> tuple[Any, Any]:
        """Compute dynamic pre-sublayer conv output and `finish` kernel state `[B, K, H]`."""
        b_len = int(x.shape[0])
        if self.backend == "mlx":
            delta_g = self.proj(x).astype(mx.float32).reshape(b_len, 2, self.kernel_size, self.n_groups, 1)
            delta = mx.broadcast_to(
                delta_g, (b_len, 2, self.kernel_size, self.n_groups, self.group_size)
            ).reshape(b_len, 2, self.kernel_size, self.hidden_size)
            k_prep = self.base_k0[None, :, :] + delta[:, 0, :, :]
            k_fin = self.base_k1[None, :, :] + delta[:, 1, :, :]
            return self._apply_causal_conv(x, k_prep), k_fin

        if not self.proj.is_quant and self.proj.wt.dtype != x.dtype:
            x_proj = x.to(self.proj.wt.dtype)
        else:
            x_proj = x
        delta_g = self.proj(x_proj).to(torch.float32).reshape(b_len, 2, self.kernel_size, self.n_groups, 1)
        delta = delta_g.expand(b_len, 2, self.kernel_size, self.n_groups, self.group_size).reshape(
            b_len, 2, self.kernel_size, self.hidden_size
        )
        k_prep = self.base_k0.unsqueeze(0) + delta[:, 0, :, :]
        k_fin = self.base_k1.unsqueeze(0) + delta[:, 1, :, :]
        return self._apply_causal_conv(x, k_prep), k_fin

    def finish(self, sub_out: Any, fin_state: Any) -> Any:
        """Apply dynamic post-sublayer causal conv using `fin_state` from `prepare`."""
        return self._apply_causal_conv(sub_out, fin_state)


class DFlash2CandidateSelector:
    """Rank-256 bilinear Viterbi/beam candidate selector avoiding full `K x V` softmax."""

    def __init__(
        self,
        raw: dict[str, np.ndarray],
        *,
        rank: int = 256,
        top_k: int = 16,
        backend: str = "torch",
        device: Any = None,
        dtype: Any | None = None,
        stem: str = "candidate_selector",
    ) -> None:
        self.rank = int(rank)
        self.top_k = max(1, int(top_k))
        self.backend = backend
        self.device = device
        self.hidden_proj = _load_linear(
            raw,
            f"{stem}.hidden_projection",
            backend=backend,
            device=device,
            dtype=dtype,
            allow_auto_int4=False,
        )

        pred_np = raw[f"{stem}.predecessor_codebook"]
        succ_np = raw[f"{stem}.successor_codebook"]
        pred_scale_np = raw.get(f"{stem}.predecessor_codebook.scale")
        succ_scale_np = raw.get(f"{stem}.successor_codebook.scale")
        self.cb_vocab = int(pred_np.shape[0])
        self.rank = int(pred_np.shape[1])

        if backend == "mlx":
            self.pred_cb = mx.array(pred_np)
            self.succ_cb = mx.array(succ_np)
            self.pred_scale = mx.array(pred_scale_np) if pred_scale_np is not None else None
            self.succ_scale = mx.array(succ_scale_np) if succ_scale_np is not None else None
            if self.pred_scale is not None and self.succ_scale is not None:
                mx.eval(self.pred_cb, self.succ_cb, self.pred_scale, self.succ_scale)
            else:
                mx.eval(self.pred_cb, self.succ_cb)
        else:
            self.pred_cb = torch.as_tensor(pred_np, device=device)
            self.succ_cb = torch.as_tensor(succ_np, device=device)
            self.pred_scale = torch.as_tensor(pred_scale_np, device=device) if pred_scale_np is not None else None
            self.succ_scale = torch.as_tensor(succ_scale_np, device=device) if succ_scale_np is not None else None

    def _gather_cb(self, cb: Any, scale: Any | None, ids_arr: Any) -> Any:
        if self.backend == "mlx":
            rows = cb[ids_arr].astype(mx.float32)
            if scale is not None:
                rows = rows * scale[ids_arr].astype(mx.float32)[..., None]
            return rows
        flat = ids_arr.reshape(-1)
        rows = cb.index_select(0, flat).reshape(*ids_arr.shape, self.rank).to(torch.float32)
        if scale is not None:
            sc = scale.index_select(0, flat).reshape(*ids_arr.shape, 1).to(torch.float32)
            rows = rows * sc
        return rows

    def select_topk_tensors(
        self,
        unary_logits: Any,
        hidden_states: Any,
        *,
        anchor_token: int,
        top_b: int = 4,
        active_ids: np.ndarray | None = None,
    ) -> tuple[Any, Any]:
        """GPU-native PyTorch Viterbi selector returning `(cand_toks [K, B], cand_probs [K, B])` with 0 CPU syncs."""
        k_pos = int(unary_logits.shape[0])
        v_sub = int(unary_logits.shape[1])
        dev = unary_logits.device
        if k_pos == 0 or v_sub == 0:
            return (
                torch.empty((0, 0), device=dev, dtype=torch.int32),
                torch.empty((0, 0), device=dev, dtype=torch.float32),
            )
        b_use = max(1, min(v_sub, int(top_b)))
        pool_k = max(b_use, min(v_sub, self.top_k))
        safe_anchor = max(0, min(self.cb_vocab - 1, int(anchor_token)))

        if not self.hidden_proj.is_quant and self.hidden_proj.wt.dtype != hidden_states.dtype:
            h_in = hidden_states.to(self.hidden_proj.wt.dtype)
        else:
            h_in = hidden_states
        g = self.hidden_proj(h_in).to(torch.float32)  # [K, R]
        lf = unary_logits.to(torch.float32)
        top_v, part_idx = torch.topk(lf, k=pool_k, dim=-1)
        if active_ids is None:
            pool_toks_t = part_idx.to(torch.int64)
        else:
            lut_t = torch.as_tensor(active_ids, device=dev, dtype=torch.int64)
            pool_toks_t = lut_t[part_idx]

        clamped_toks = pool_toks_t.clamp(0, self.cb_vocab - 1)
        p_anc = self._gather_cb(
            self.pred_cb, self.pred_scale, torch.tensor([safe_anchor], device=dev, dtype=torch.int64)
        )[0]
        p_vecs = self._gather_cb(self.pred_cb, self.pred_scale, clamped_toks)
        s_vecs = self._gather_cb(self.succ_cb, self.succ_scale, clamped_toks)

        step0_pair = torch.mv(s_vecs[0], g[0] * p_anc)
        dp_cur = top_v[0] + step0_pair
        bp_list: list[Any] = []
        trans_mats: Any = None
        if k_pos > 1:
            gated_p = g[1:].unsqueeze(1) * p_vecs[:-1]
            trans_mats = torch.bmm(gated_p, s_vecs[1:].transpose(1, 2))
            for t in range(1, k_pos):
                cand_scores = dp_cur.unsqueeze(1) + trans_mats[t - 1] + top_v[t].unsqueeze(0)
                dp_cur, best_prev = torch.max(cand_scores, dim=0)
                bp_list.append(best_prev)

        best_path: list[Any] = [None] * k_pos
        cur_s = torch.argmax(dp_cur)
        for t in range(k_pos - 1, -1, -1):
            best_path[t] = cur_s
            if t > 0:
                cur_s = bp_list[t - 1][cur_s]

        row_scores_list = [top_v[0] + step0_pair]
        if trans_mats is not None:
            for t in range(1, k_pos):
                row_scores_list.append(top_v[t] + trans_mats[t - 1, best_path[t - 1]])
        row_scores = torch.stack(row_scores_list, dim=0)
        probs_all = torch.softmax(row_scores, dim=-1)

        best_path_t = torch.stack(best_path, dim=0)
        sort_key = row_scores.clone()
        sort_key[torch.arange(k_pos, device=dev, dtype=torch.int64), best_path_t] = 1.0e9
        order = torch.topk(sort_key, k=b_use, dim=-1).indices
        chosen_toks = torch.gather(pool_toks_t, 1, order).to(torch.int32)
        chosen_probs = torch.gather(probs_all, 1, order)
        return chosen_toks, chosen_probs

    def select_topk(
        self,
        unary_logits: Any,
        hidden_states: Any,
        *,
        anchor_token: int,
        top_b: int = 4,
        active_ids: np.ndarray | None = None,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Select top-`B` candidates per position using rank-`R` Viterbi transition chaining."""
        k_pos = int(unary_logits.shape[0])
        v_sub = int(unary_logits.shape[1])
        if k_pos == 0 or v_sub == 0:
            return [], []
        b_use = max(1, min(v_sub, int(top_b)))
        pool_k = max(b_use, min(v_sub, self.top_k))
        safe_anchor = max(0, min(self.cb_vocab - 1, int(anchor_token)))

        if self.backend != "mlx":
            chosen_toks, chosen_probs = self.select_topk_tensors(
                unary_logits,
                hidden_states,
                anchor_token=anchor_token,
                top_b=b_use,
                active_ids=active_ids,
            )
            return chosen_toks.detach().cpu().tolist(), chosen_probs.detach().cpu().tolist()

        g = self.hidden_proj(hidden_states).astype(mx.float32)  # [K, R]
        lf = unary_logits.astype(mx.float32)
        if pool_k < v_sub:
            part_idx = mx.argpartition(-lf, pool_k - 1, axis=-1)[:, :pool_k]
            top_v = mx.take_along_axis(lf, part_idx, axis=-1)
        else:
            part_idx = mx.broadcast_to(mx.arange(v_sub, dtype=mx.int32)[None, :], (k_pos, v_sub))
            top_v = lf

        if active_ids is None:
            pool_toks_m = part_idx.astype(mx.int32)
        else:
            lut_m = mx.array(active_ids.astype(np.int32))
            pool_toks_m = lut_m[part_idx]

        clamped_toks = mx.clip(pool_toks_m, 0, self.cb_vocab - 1)
        p_anc = self._gather_cb(self.pred_cb, self.pred_scale, mx.array([safe_anchor], dtype=mx.int32))[0]
        p_vecs = self._gather_cb(self.pred_cb, self.pred_scale, clamped_toks)  # [K, P, R]
        s_vecs = self._gather_cb(self.succ_cb, self.succ_scale, clamped_toks)  # [K, P, R]

        step0_pair = mx.matmul(s_vecs[0], (g[0] * p_anc)[:, None])[:, 0]  # [P]
        if k_pos > 1:
            gated_p = g[1:, None, :] * p_vecs[:-1]  # [K-1, P, R]
            trans_mats = mx.matmul(gated_p, mx.transpose(s_vecs[1:], (0, 2, 1)))  # [K-1, P, P]
            mx.eval(top_v, pool_toks_m, step0_pair, trans_mats)
            trans_np = np.asarray(trans_mats, dtype=np.float32)
        else:
            mx.eval(top_v, pool_toks_m, step0_pair)
            trans_np = np.zeros((0, pool_k, pool_k), dtype=np.float32)

        unary_np = np.asarray(top_v, dtype=np.float32)
        toks_np = np.asarray(pool_toks_m, dtype=np.int64)
        step0_np = np.asarray(step0_pair, dtype=np.float32)

        # Exact Viterbi DP over the top-`pool_k` candidate lattice [K, P]
        dp = np.empty((k_pos, pool_k), dtype=np.float32)
        bp = np.zeros((k_pos, pool_k), dtype=np.int32)
        dp[0] = unary_np[0] + step0_np
        for t in range(1, k_pos):
            cand_scores = dp[t - 1, :, None] + trans_np[t - 1] + unary_np[t, None, :]
            best_prev = np.argmax(cand_scores, axis=0)
            bp[t] = best_prev
            dp[t] = cand_scores[best_prev, np.arange(pool_k)]

        best_path = [0] * k_pos
        cur_s = int(np.argmax(dp[-1]))
        for t in range(k_pos - 1, -1, -1):
            best_path[t] = cur_s
            cur_s = int(bp[t, cur_s])

        out_toks: list[list[int]] = []
        out_probs: list[list[float]] = []
        for t in range(k_pos):
            win_j = best_path[t]
            if t == 0:
                row_scores = unary_np[0] + step0_np
            else:
                row_scores = unary_np[t] + trans_np[t - 1, best_path[t - 1]]
            s_shift = row_scores - float(np.max(row_scores))
            exp_s = np.exp(np.clip(s_shift, -30.0, 0.0))
            probs_row = exp_s / max(1e-12, float(np.sum(exp_s)))

            order = np.argsort(-row_scores).tolist()
            if order[0] != win_j:
                order = [win_j, *[idx for idx in order if idx != win_j]]
            chosen = order[:b_use]
            out_toks.append([int(toks_np[t, j]) for j in chosen])
            out_probs.append([float(probs_row[j]) for j in chosen])

        return out_toks, out_probs


class _DFlashLayer:
    """Single non-causal cross-context + bidirectional block-diffusion layer (`DFlash` & `DFlash 2`)."""

    def __init__(
        self,
        idx: int,
        raw: dict[str, np.ndarray],
        cfg: DFlashConfig,
        *,
        backend: str,
        device: Any,
        torch_dtype: Any | None = None,
    ) -> None:
        self.idx = idx
        self.cfg = cfg
        self.backend = backend
        self.device = device
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.kv_rep = self.n_q // self.n_kv
        is_sw = (
            cfg.sliding_window > 0
            and idx < len(cfg.layer_types)
            and "sliding" in cfg.layer_types[idx].lower()
        )
        self.sliding_window = cfg.sliding_window if is_sw else 0

        pfx = f"layers.{idx}"
        self.in_norm = _make_rmsnorm(
            raw[f"{pfx}.input_layernorm.weight"],
            eps=cfg.rms_norm_eps,
            backend=backend,
            device=device,
            dtype=torch_dtype,
        )
        self.post_norm = _make_rmsnorm(
            raw[f"{pfx}.post_attention_layernorm.weight"],
            eps=cfg.rms_norm_eps,
            backend=backend,
            device=device,
            dtype=torch_dtype,
        )
        self.q_norm = _make_rmsnorm(
            raw[f"{pfx}.self_attn.q_norm.weight"],
            eps=cfg.rms_norm_eps,
            backend=backend,
            device=device,
            dtype=torch_dtype,
        )
        self.k_norm = _make_rmsnorm(
            raw[f"{pfx}.self_attn.k_norm.weight"],
            eps=cfg.rms_norm_eps,
            backend=backend,
            device=device,
            dtype=torch_dtype,
        )
        self.q_proj = _load_linear(raw, f"{pfx}.self_attn.q_proj", backend=backend, device=device, dtype=torch_dtype)
        self.k_proj = _load_linear(raw, f"{pfx}.self_attn.k_proj", backend=backend, device=device, dtype=torch_dtype)
        self.v_proj = _load_linear(raw, f"{pfx}.self_attn.v_proj", backend=backend, device=device, dtype=torch_dtype)
        self.o_proj = _load_linear(raw, f"{pfx}.self_attn.o_proj", backend=backend, device=device, dtype=torch_dtype)
        self.gate_proj = _load_linear(raw, f"{pfx}.mlp.gate_proj", backend=backend, device=device, dtype=torch_dtype)
        self.up_proj = _load_linear(raw, f"{pfx}.mlp.up_proj", backend=backend, device=device, dtype=torch_dtype)
        self.down_proj = _load_linear(raw, f"{pfx}.mlp.down_proj", backend=backend, device=device, dtype=torch_dtype)

        k_sz = cfg.conv_kernel_size if cfg.conv_kernel_size > 0 else 2
        g_sz = cfg.conv_group_size if cfg.conv_group_size > 0 else 16
        self.attention_conv: GroupedDynamicCausalConv | None = None
        self.mlp_conv: GroupedDynamicCausalConv | None = None
        if f"{pfx}.attention_conv.base_kernel" in raw:
            self.attention_conv = GroupedDynamicCausalConv(
                base_kernel=raw[f"{pfx}.attention_conv.base_kernel"],
                proj_raw=raw,
                proj_stem=f"{pfx}.attention_conv.kernel_projection",
                hidden_size=cfg.hidden_size,
                kernel_size=int(raw[f"{pfx}.attention_conv.base_kernel"].shape[1]),
                group_size=g_sz,
                backend=backend,
                device=device,
                dtype=torch_dtype,
            )
        if f"{pfx}.mlp_conv.base_kernel" in raw:
            self.mlp_conv = GroupedDynamicCausalConv(
                base_kernel=raw[f"{pfx}.mlp_conv.base_kernel"],
                proj_raw=raw,
                proj_stem=f"{pfx}.mlp_conv.kernel_projection",
                hidden_size=cfg.hidden_size,
                kernel_size=int(raw[f"{pfx}.mlp_conv.base_kernel"].shape[1]),
                group_size=g_sz,
                backend=backend,
                device=device,
                dtype=torch_dtype,
            )
        _ = k_sz

        # Context KV cache: [seq, n_kv, hd] (dynamic path) or static ring [1, n_kv, max_ctx + block_size, hd]
        self._k_ctx: Any = None
        self._v_ctx: Any = None
        self._ctx_len: int = 0
        self._static_k: Any = None
        self._static_v: Any = None
        self._static_max_ctx: int = 0

    def enable_static_kv(self, max_ctx: int, block_size: int, dtype: Any) -> None:
        self._static_max_ctx = int(max_ctx)
        total_cap = self._static_max_ctx + int(block_size)
        if self.backend == "mlx":
            self._static_k = mx.zeros((1, self.n_kv, total_cap, self.hd), dtype=dtype)
            self._static_v = mx.zeros((1, self.n_kv, total_cap, self.hd), dtype=dtype)
            mx.eval(self._static_k, self._static_v)
            return
        if not HAS_TORCH:
            return
        self._static_k = torch.zeros((1, self.n_kv, total_cap, self.hd), device=self.device, dtype=dtype)
        self._static_v = torch.zeros((1, self.n_kv, total_cap, self.hd), device=self.device, dtype=dtype)

    def reset_cache(self) -> None:
        self._k_ctx = None
        self._v_ctx = None
        self._ctx_len = 0

    def trim_cache(self, new_len: int) -> None:
        n = max(0, int(new_len))
        if n == 0:
            self.reset_cache()
            return
        if self._static_k is not None:
            self._ctx_len = min(self._ctx_len, n)
            return
        if self._k_ctx is not None and n < self._ctx_len:
            self._k_ctx = self._k_ctx[:n]
            self._v_ctx = self._v_ctx[:n]
            self._ctx_len = n

    def _write_mlx_ring_kv(self, k_c: Any, v_c: Any, p0: int) -> None:
        """Write `[t_len, n_kv, hd]` context KV into static ring `[1, n_kv, cap + block, hd]` with 0 concat."""
        cap = self._static_max_ctx
        t_len = int(k_c.shape[0])
        if t_len == 0:
            return
        if t_len >= cap:
            take = cap
            p_start = p0 + (t_len - cap)
            k_src = mx.transpose(k_c[-take:], (1, 0, 2))
            v_src = mx.transpose(v_c[-take:], (1, 0, 2))
        else:
            take = t_len
            p_start = p0
            k_src = mx.transpose(k_c, (1, 0, 2))
            v_src = mx.transpose(v_c, (1, 0, 2))

        slot0 = p_start % cap
        first = min(take, cap - slot0)
        self._static_k[0, :, slot0 : slot0 + first, :] = k_src[:, :first, :]
        self._static_v[0, :, slot0 : slot0 + first, :] = v_src[:, :first, :]
        rem = take - first
        if rem > 0:
            self._static_k[0, :, 0:rem, :] = k_src[:, first:, :]
            self._static_v[0, :, 0:rem, :] = v_src[:, first:, :]
        self._ctx_len = min(cap, p0 + t_len)

    def append_context_kv(
        self, target_hidden: Any, cos: Any, sin: Any, *, pos_start: int | None = None
    ) -> None:
        t_len = int(target_hidden.shape[0])
        if t_len == 0:
            return
        k_c = self.k_norm(self.k_proj(target_hidden).reshape(t_len, self.n_kv, self.hd))
        if self.backend == "mlx" and self._static_k is not None:
            p0 = self._ctx_len if pos_start is None else int(pos_start)
            k_m = mx.fast.rope(
                mx.transpose(k_c, (1, 0, 2))[None, :, :, :],
                self.hd,
                traditional=False,
                base=self.cfg.rope_theta,
                scale=1.0,
                offset=p0,
            )
            k_c = mx.transpose(k_m[0], (1, 0, 2))
            v_c = self.v_proj(target_hidden).reshape(t_len, self.n_kv, self.hd)
            self._write_mlx_ring_kv(k_c, v_c, p0)
            return

        k_c = _apply_rope(k_c, cos, sin, backend=self.backend)
        v_c = self.v_proj(target_hidden).reshape(t_len, self.n_kv, self.hd)
        if self._static_k is not None:
            cap = self._static_max_ctx
            p0 = self._ctx_len if pos_start is None else int(pos_start)
            end_pos = p0 + t_len
            if end_pos <= cap:
                self._static_k[0, :, p0:end_pos, :] = k_c.transpose(0, 1)
                self._static_v[0, :, p0:end_pos, :] = v_c.transpose(0, 1)
                self._ctx_len = end_pos
                return
            take = min(t_len, cap)
            ring_p0 = end_pos - take
            slots = torch.arange(ring_p0, end_pos, device=self.device, dtype=torch.int64) % cap
            self._static_k[0, :, slots, :] = k_c[-take:].transpose(0, 1)
            self._static_v[0, :, slots, :] = v_c[-take:].transpose(0, 1)
            self._ctx_len = cap
            return
        if self._k_ctx is None:
            self._k_ctx = k_c
            self._v_ctx = v_c
        elif self.backend == "mlx":
            self._k_ctx = mx.concatenate([self._k_ctx, k_c], axis=0)
            self._v_ctx = mx.concatenate([self._v_ctx, v_c], axis=0)
        else:
            self._k_ctx = torch.cat([self._k_ctx, k_c], dim=0)
            self._v_ctx = torch.cat([self._v_ctx, v_c], dim=0)
        self._ctx_len = int(self._k_ctx.shape[0])

    def _torch_mlp(self, h: Any) -> Any:
        h2 = self.post_norm(h)
        mlp_state = None
        if self.mlp_conv is not None:
            h2, mlp_state = self.mlp_conv.prepare(h2)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        if self.mlp_conv is not None:
            mlp_out = self.mlp_conv.finish(mlp_out, mlp_state)
        return h + mlp_out

    def _mlx_mlp(self, h: Any) -> Any:
        h2 = self.post_norm(h)
        mlp_state = None
        if self.mlp_conv is not None:
            h2, mlp_state = self.mlp_conv.prepare(h2)
        g = self.gate_proj(h2)
        u = self.up_proj(h2)
        mlp_out = self.down_proj((g * mx.sigmoid(g)) * u)
        if self.mlp_conv is not None:
            mlp_out = self.mlp_conv.finish(mlp_out, mlp_state)
        return h + mlp_out

    def forward_block_fused_kv(
        self,
        h: Any,
        ctx_h: Any,
        cos_ing: Any,
        sin_ing: Any,
        cos_blk: Any,
        sin_blk: Any,
        attn_mask: Any,
        step_meta: Any,
        *,
        write_mask: bool,
    ) -> Any:
        """SpecMoE fused `x_kv = concat([ctx_h, x])`: runs `k_proj`/`v_proj` ONCE for both context & proposal block."""
        s_len = int(ctx_h.shape[0])
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        attn_state = None
        if self.attention_conv is not None:
            x, attn_state = self.attention_conv.prepare(x)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        q = _apply_rope(q, cos_blk, sin_blk, backend="torch")

        x_kv = torch.cat([ctx_h, x], dim=0)
        k_all = self.k_norm(self.k_proj(x_kv).reshape(s_len + b_len, self.n_kv, self.hd))
        v_all = self.v_proj(x_kv).reshape(s_len + b_len, self.n_kv, self.hd)
        k_c = _apply_rope(k_all[:s_len], cos_ing, sin_ing, backend="torch").contiguous()
        v_c = v_all[:s_len].contiguous()
        k_n = _apply_rope(k_all[s_len:], cos_blk, sin_blk, backend="torch")
        v_n = v_all[s_len:]

        _dflash_kv_scatter_kernel[(s_len, self.n_kv)](
            k_c,
            v_c,
            self._static_k,
            self._static_v,
            attn_mask,
            step_meta,
            N_KV=self.n_kv,
            HD=self.hd,
            MAX_CTX=self._static_max_ctx,
            B_SZ=self.cfg.block_size,
            SLIDING_WINDOW=self.cfg.sliding_window,
            WRITE_MASK=write_mask,
        )

        base = self._static_max_ctx
        self._static_k[0, :, base : base + b_len, :] = k_n.transpose(0, 1)
        self._static_v[0, :, base : base + b_len, :] = v_n.transpose(0, 1)

        q_t = q.transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(
            q_t,
            self._static_k,
            self._static_v,
            attn_mask=attn_mask[:, :, :b_len, :],
            is_causal=False,
            scale=self.hd**-0.5,
            enable_gqa=True,
        )
        attn_out = self.o_proj(attn_out.squeeze(0).transpose(0, 1).contiguous().reshape(b_len, self.n_q * self.hd))
        if self.attention_conv is not None:
            attn_out = self.attention_conv.finish(attn_out, attn_state)
        h = h + attn_out
        return self._torch_mlp(h)

    def forward_block_static(self, h: Any, cos_blk: Any, sin_blk: Any, attn_mask: Any) -> Any:
        """Zero-alloc CUDAGraph-safe block-diffusion layer over static KV buffer."""
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        attn_state = None
        if self.attention_conv is not None:
            x, attn_state = self.attention_conv.prepare(x)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        k_n = self.k_norm(self.k_proj(x).reshape(b_len, self.n_kv, self.hd))
        q = _apply_rope(q, cos_blk, sin_blk, backend="torch")
        k_n = _apply_rope(k_n, cos_blk, sin_blk, backend="torch")
        v_n = self.v_proj(x).reshape(b_len, self.n_kv, self.hd)

        base = self._static_max_ctx
        self._static_k[0, :, base : base + b_len, :] = k_n.transpose(0, 1)
        self._static_v[0, :, base : base + b_len, :] = v_n.transpose(0, 1)

        q_t = q.transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(
            q_t,
            self._static_k,
            self._static_v,
            attn_mask=attn_mask[:, :, :b_len, :],
            is_causal=False,
            scale=self.hd**-0.5,
            enable_gqa=True,
        )
        attn_out = self.o_proj(attn_out.squeeze(0).transpose(0, 1).contiguous().reshape(b_len, self.n_q * self.hd))
        if self.attention_conv is not None:
            attn_out = self.attention_conv.finish(attn_out, attn_state)
        h = h + attn_out
        return self._torch_mlp(h)

    def forward_block_mlx_static(self, h: Any, pos_blk: int, attn_mask: Any) -> Any:
        """Zero-concat MLX bidirectional block-diffusion layer over static circular ring KV."""
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        attn_state = None
        if self.attention_conv is not None:
            x, attn_state = self.attention_conv.prepare(x)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        k_n = self.k_norm(self.k_proj(x).reshape(b_len, self.n_kv, self.hd))
        v_n = self.v_proj(x).reshape(b_len, self.n_kv, self.hd)

        q_m = mx.fast.rope(
            mx.transpose(q, (1, 0, 2))[None, :, :, :],
            self.hd,
            traditional=False,
            base=self.cfg.rope_theta,
            scale=1.0,
            offset=pos_blk,
        )
        k_nm = mx.fast.rope(
            mx.transpose(k_n, (1, 0, 2))[None, :, :, :],
            self.hd,
            traditional=False,
            base=self.cfg.rope_theta,
            scale=1.0,
            offset=pos_blk,
        )
        base = self._static_max_ctx
        self._static_k[0, :, base : base + b_len, :] = k_nm[0]
        self._static_v[0, :, base : base + b_len, :] = mx.transpose(v_n, (1, 0, 2))

        attn_out = mx.fast.scaled_dot_product_attention(
            q_m, self._static_k, self._static_v, scale=self.hd**-0.5, mask=attn_mask[:, :, :b_len, :]
        )[0]
        attn_out = self.o_proj(mx.transpose(attn_out, (1, 0, 2)).reshape(b_len, self.n_q * self.hd))
        if self.attention_conv is not None:
            attn_out = self.attention_conv.finish(attn_out, attn_state)
        h = h + attn_out
        return self._mlx_mlp(h)

    def forward_block_mlx_fused_kv_static(
        self, h: Any, ctx_h: Any, pos_ing: int, pos_blk: int, attn_mask: Any
    ) -> Any:
        """Zero-concat MLX fused context-KV ingest + static circular ring block forward."""
        s_len = int(ctx_h.shape[0])
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        attn_state = None
        if self.attention_conv is not None:
            x, attn_state = self.attention_conv.prepare(x)

        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        q_m = mx.fast.rope(
            mx.transpose(q, (1, 0, 2))[None, :, :, :],
            self.hd,
            traditional=False,
            base=self.cfg.rope_theta,
            scale=1.0,
            offset=pos_blk,
        )

        # Project context & block KV without `mx.concatenate`
        k_c = self.k_norm(self.k_proj(ctx_h).reshape(s_len, self.n_kv, self.hd))
        k_cm = mx.fast.rope(
            mx.transpose(k_c, (1, 0, 2))[None, :, :, :],
            self.hd,
            traditional=False,
            base=self.cfg.rope_theta,
            scale=1.0,
            offset=pos_ing,
        )
        v_c = self.v_proj(ctx_h).reshape(s_len, self.n_kv, self.hd)
        self._write_mlx_ring_kv(mx.transpose(k_cm[0], (1, 0, 2)), v_c, pos_ing)

        k_n = self.k_norm(self.k_proj(x).reshape(b_len, self.n_kv, self.hd))
        k_nm = mx.fast.rope(
            mx.transpose(k_n, (1, 0, 2))[None, :, :, :],
            self.hd,
            traditional=False,
            base=self.cfg.rope_theta,
            scale=1.0,
            offset=pos_blk,
        )
        v_n = self.v_proj(x).reshape(b_len, self.n_kv, self.hd)
        base = self._static_max_ctx
        self._static_k[0, :, base : base + b_len, :] = k_nm[0]
        self._static_v[0, :, base : base + b_len, :] = mx.transpose(v_n, (1, 0, 2))

        attn_out = mx.fast.scaled_dot_product_attention(
            q_m, self._static_k, self._static_v, scale=self.hd**-0.5, mask=attn_mask[:, :, :b_len, :]
        )[0]
        attn_out = self.o_proj(mx.transpose(attn_out, (1, 0, 2)).reshape(b_len, self.n_q * self.hd))
        if self.attention_conv is not None:
            attn_out = self.attention_conv.finish(attn_out, attn_state)
        h = h + attn_out
        return self._mlx_mlp(h)

    def forward_block_mlx_fused_kv(self, h: Any, ctx_h: Any, cos_all: Any, sin_all: Any) -> Any:
        """SpecMoE fused `x_kv = concat([ctx_h, x])` on MLX (legacy dynamic-KV compatibility path)."""
        s_len = int(ctx_h.shape[0])
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        attn_state = None
        if self.attention_conv is not None:
            x, attn_state = self.attention_conv.prepare(x)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        q = _apply_rope(q, cos_all[s_len:], sin_all[s_len:], backend="mlx")

        x_kv = mx.concatenate([ctx_h, x], axis=0)
        k_new = self.k_norm(self.k_proj(x_kv).reshape(s_len + b_len, self.n_kv, self.hd))
        k_new = _apply_rope(k_new, cos_all, sin_all, backend="mlx")
        v_new = self.v_proj(x_kv).reshape(s_len + b_len, self.n_kv, self.hd)

        k_c = k_new[:s_len]
        v_c = v_new[:s_len]
        if self._k_ctx is None:
            self._k_ctx = k_c
            self._v_ctx = v_c
        else:
            self._k_ctx = mx.concatenate([self._k_ctx, k_c], axis=0)
            self._v_ctx = mx.concatenate([self._v_ctx, v_c], axis=0)
        self._ctx_len = int(self._k_ctx.shape[0])

        k_hist = self._k_ctx
        v_hist = self._v_ctx
        if self.sliding_window > 0 and self._ctx_len > self.sliding_window:
            k_hist = k_hist[-self.sliding_window :]
            v_hist = v_hist[-self.sliding_window :]
        k_all = mx.concatenate([k_hist, k_new[s_len:]], axis=0)
        v_all = mx.concatenate([v_hist, v_new[s_len:]], axis=0)

        scale = self.hd**-0.5
        q_m = mx.transpose(q, (1, 0, 2))[None, :, :, :]
        k_m = mx.transpose(k_all, (1, 0, 2))[None, :, :, :]
        v_m = mx.transpose(v_all, (1, 0, 2))[None, :, :, :]
        eff_mask = None
        if self.cfg.is_causal:
            ctx_n = int(k_hist.shape[0])
            m_np = np.ones((1, 1, b_len, ctx_n + b_len), dtype=np.bool_)
            m_np[0, 0, :, ctx_n:] = np.tril(np.ones((b_len, b_len), dtype=np.bool_))
            eff_mask = mx.array(m_np)
        attn_out = mx.fast.scaled_dot_product_attention(q_m, k_m, v_m, scale=scale, mask=eff_mask)[0]
        attn_out = self.o_proj(mx.transpose(attn_out, (1, 0, 2)).reshape(b_len, self.n_q * self.hd))
        if self.attention_conv is not None:
            attn_out = self.attention_conv.finish(attn_out, attn_state)
        h = h + attn_out
        return self._mlx_mlp(h)

    def forward_block(self, h: Any, cos_blk: Any, sin_blk: Any) -> Any:
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        attn_state = None
        if self.attention_conv is not None:
            x, attn_state = self.attention_conv.prepare(x)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        k_n = self.k_norm(self.k_proj(x).reshape(b_len, self.n_kv, self.hd))
        q = _apply_rope(q, cos_blk, sin_blk, backend=self.backend)
        k_n = _apply_rope(k_n, cos_blk, sin_blk, backend=self.backend)
        v_n = self.v_proj(x).reshape(b_len, self.n_kv, self.hd)

        if self._k_ctx is not None and self._ctx_len > 0:
            k_hist = self._k_ctx
            v_hist = self._v_ctx
            if self.sliding_window > 0 and self._ctx_len > self.sliding_window:
                k_hist = k_hist[-self.sliding_window :]
                v_hist = v_hist[-self.sliding_window :]
            if self.backend == "mlx":
                k_all = mx.concatenate([k_hist, k_n], axis=0)
                v_all = mx.concatenate([v_hist, v_n], axis=0)
            else:
                k_all = torch.cat([k_hist, k_n], dim=0)
                v_all = torch.cat([v_hist, v_n], dim=0)
        else:
            k_all, v_all = k_n, v_n

        scale = self.hd**-0.5
        eff_mask_np: np.ndarray | None = None
        if self.cfg.is_causal:
            ctx_n = int(k_all.shape[0]) - b_len
            eff_mask_np = np.ones((1, 1, b_len, ctx_n + b_len), dtype=np.bool_)
            eff_mask_np[0, 0, :, ctx_n:] = np.tril(np.ones((b_len, b_len), dtype=np.bool_))
        if self.backend == "mlx":
            q_m = mx.transpose(q, (1, 0, 2))[None, :, :, :]
            k_m = mx.transpose(k_all, (1, 0, 2))[None, :, :, :]
            v_m = mx.transpose(v_all, (1, 0, 2))[None, :, :, :]
            eff_mask = mx.array(eff_mask_np) if eff_mask_np is not None else None
            attn_out = mx.fast.scaled_dot_product_attention(q_m, k_m, v_m, scale=scale, mask=eff_mask)[0]
            attn_out = self.o_proj(mx.transpose(attn_out, (1, 0, 2)).reshape(b_len, self.n_q * self.hd))
            if self.attention_conv is not None:
                attn_out = self.attention_conv.finish(attn_out, attn_state)
            h = h + attn_out
            return self._mlx_mlp(h)

        q_t = q.transpose(0, 1).unsqueeze(0)
        k_t = k_all.transpose(0, 1).unsqueeze(0)
        v_t = v_all.transpose(0, 1).unsqueeze(0)
        if self.kv_rep > 1:
            k_t = k_t.repeat_interleave(self.kv_rep, dim=1)
            v_t = v_t.repeat_interleave(self.kv_rep, dim=1)
        eff_mask_t = torch.as_tensor(eff_mask_np, device=q_t.device) if eff_mask_np is not None else None
        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=eff_mask_t, is_causal=False, scale=scale)
        attn_out = self.o_proj(attn_out.squeeze(0).transpose(0, 1).contiguous().reshape(b_len, self.n_q * self.hd))
        if self.attention_conv is not None:
            attn_out = self.attention_conv.finish(attn_out, attn_state)
        h = h + attn_out
        return self._torch_mlp(h)


def _rope_cos_sin(
    pos_start: int, length: int, head_dim: int, theta: float, *, backend: str, device: Any
) -> tuple[Any, Any]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / float(head_dim)))
    positions = np.arange(pos_start, pos_start + length, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)
    cos_np = np.cos(freqs).astype(np.float32)
    sin_np = np.sin(freqs).astype(np.float32)
    if backend == "mlx":
        return mx.array(cos_np)[:, None, :], mx.array(sin_np)[:, None, :]
    return (
        torch.as_tensor(cos_np, device=device, dtype=torch.float32).unsqueeze(1),
        torch.as_tensor(sin_np, device=device, dtype=torch.float32).unsqueeze(1),
    )


def _apply_rope(x: Any, cos: Any, sin: Any, *, backend: str) -> Any:
    hd = int(x.shape[-1])
    half = hd // 2
    if backend == "mlx":
        xf = x.astype(mx.float32)
        x1, x2 = xf[..., :half], xf[..., half:]
        out = mx.zeros_like(xf)
        out[..., :half] = x1 * cos - x2 * sin
        out[..., half:] = x2 * cos + x1 * sin
        return out.astype(x.dtype)
    xf = x.to(torch.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


class DFlashRunner:
    """1-pass parallel Block-Diffusion drafter (`DFlash` & `DFlash 2` on CUDA + Apple MLX)."""

    def __init__(
        self,
        model: Any,
        slab_dir: str | Path,
        *,
        fr_vocab_size: int = 49152,
        static_max_ctx: int = 4096,
    ) -> None:
        sdir = Path(slab_dir)
        cfg_p = sdir / "dflash_config.json"
        st_p = sdir / "dflash.safetensors"
        if not (cfg_p.exists() and st_p.exists()):
            raise FileNotFoundError(f"DFlash files not found in {sdir}")

        raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        raw_t: dict[str, np.ndarray] = {}
        with safe_open(str(st_p), framework="numpy") as sf:
            for k in sf.keys():
                raw_t[k] = np.asarray(sf.get_tensor(k))

        has_df2_tensors = any(
            "attention_conv." in k or "candidate_selector." in k for k in raw_t
        )
        is_df2 = bool(raw_cfg.get("is_dflash2", False)) or has_df2_tensors
        raw_is_causal = raw_cfg.get("is_causal")
        is_causal = bool(is_df2 if raw_is_causal is None else raw_is_causal)

        self.cfg = DFlashConfig(
            block_size=int(raw_cfg["block_size"]),
            mask_token_id=int(raw_cfg["mask_token_id"]),
            target_layer_ids=tuple(int(i) for i in raw_cfg["target_layer_ids"]),
            num_hidden_layers=int(raw_cfg["num_hidden_layers"]),
            hidden_size=int(raw_cfg["hidden_size"]),
            intermediate_size=int(raw_cfg["intermediate_size"]),
            num_attention_heads=int(raw_cfg["num_attention_heads"]),
            num_key_value_heads=int(raw_cfg["num_key_value_heads"]),
            head_dim=int(raw_cfg["head_dim"]),
            rms_norm_eps=float(raw_cfg["rms_norm_eps"]),
            rope_theta=float(raw_cfg["rope_theta"]),
            sliding_window=int(raw_cfg.get("sliding_window", 0)),
            layer_types=tuple(str(x) for x in raw_cfg.get("layer_types", [])),
            is_dflash2=is_df2,
            is_causal=is_causal,
            conv_kernel_size=int(raw_cfg.get("conv_kernel_size", 2 if is_df2 else 0)),
            conv_group_size=int(raw_cfg.get("conv_group_size", 16 if is_df2 else 0)),
            selector_rank=int(raw_cfg.get("selector_rank", 256 if is_df2 else 0)),
            selector_top_k=int(raw_cfg.get("selector_top_k", 16 if is_df2 else 0)),
            vocab_size=int(raw_cfg.get("vocab_size", 0) or getattr(model, "vocab_size", 0) or 0),
        )
        self.model = model
        self.backend = model.backend
        self.device = getattr(model, "device", None)
        self._torch_dtype = (
            getattr(model, "_torch_dtype", None) or preferred_torch_dtype(self.device)
            if self.backend == "torch"
            else None
        )

        self.fc = _load_linear(raw_t, "fc", backend=self.backend, device=self.device, dtype=self._torch_dtype)
        self.hidden_norm = _make_rmsnorm(
            raw_t["hidden_norm.weight"],
            eps=self.cfg.rms_norm_eps,
            backend=self.backend,
            device=self.device,
            dtype=self._torch_dtype,
        )
        self.norm = _make_rmsnorm(
            raw_t["norm.weight"],
            eps=self.cfg.rms_norm_eps,
            backend=self.backend,
            device=self.device,
            dtype=self._torch_dtype,
        )
        self.layers = [
            _DFlashLayer(
                i,
                raw_t,
                self.cfg,
                backend=self.backend,
                device=self.device,
                torch_dtype=self._torch_dtype,
            )
            for i in range(self.cfg.num_hidden_layers)
        ]

        self.candidate_selector: DFlash2CandidateSelector | None = None
        if (
            "candidate_selector.hidden_projection.weight" in raw_t
            or "candidate_selector.hidden_projection.qweight" in raw_t
        ):
            self.candidate_selector = DFlash2CandidateSelector(
                raw_t,
                rank=max(1, self.cfg.selector_rank or 256),
                top_k=max(1, self.cfg.selector_top_k or 16),
                backend=self.backend,
                device=self.device,
                dtype=self._torch_dtype,
            )

        self.fr_head = FRVocabHead(model, max_subset_vocab=fr_vocab_size)
        self._ctx_pos = 0

        # Static ring KV state (CUDA CUDAGraph & MLX zero-concat)
        self._cg_enabled = False
        self._cg_max_ctx = 0
        self._cg_graph: Any = None
        self._cg_rope_cos: Any = None
        self._cg_rope_sin: Any = None
        self._cg_blk_emb: Any = None
        self._cg_cos_b: Any = None
        self._cg_sin_b: Any = None
        self._cg_attn_mask: Any = None
        self._cg_out_idx: Any = None
        self._cg_out_probs: Any = None
        self._cg_out_h: Any = None
        self._cg_out_logits: Any = None
        self._cg_mask_emb: Any = None
        self._cg_max_step: int = 12
        self._cg_step_graph: Any = None
        self._cg_ing_buf: Any = None
        self._cg_ing_cos: Any = None
        self._cg_ing_sin: Any = None
        self._cg_step_meta: Any = None
        self._cg_step_out_idx: Any = None
        self._cg_step_out_probs: Any = None
        self._cg_step_out_h: Any = None
        self._cg_step_out_logits: Any = None

        self._mlx_static_enabled = False
        self._mlx_max_ctx = 0
        self._mlx_attn_mask: Any = None
        self._mlx_ing_buf: Any = None

        eff_max_ctx = max(16, int(static_max_ctx)) if int(static_max_ctx) > 0 else 0
        if self.backend == "torch" and HAS_TORCH and str(self.device).startswith("cuda") and torch.cuda.is_available():
            self._init_cuda_static_graph(max_ctx=eff_max_ctx or 4096)
        elif self.backend == "mlx" and HAS_MLX and eff_max_ctx > 0:
            self._init_mlx_static_ring(max_ctx=eff_max_ctx)

    def _build_block_mask_2d_np(self, b_sz: int, b_act: int) -> np.ndarray:
        blk = np.zeros((b_sz, b_sz), dtype=np.bool_)
        if self.cfg.is_causal:
            blk[:b_act, :b_act] = np.tril(np.ones((b_act, b_act), dtype=np.bool_))
        else:
            blk[:, :b_act] = True
        return blk

    def _init_mlx_static_ring(self, max_ctx: int = 4096) -> None:
        """Preallocate static circular ring KV buffers on MLX (`0` `mx.concatenate` during decode)."""
        b_sz = self.cfg.block_size
        self._mlx_max_ctx = int(max_ctx)
        for layer in self.layers:
            layer.enable_static_kv(self._mlx_max_ctx, b_sz, mx.float16)
        n_cap = max(1, len(self.cfg.target_layer_ids))
        self._mlx_ing_buf = mx.zeros((max(32, b_sz * 2), n_cap * self.cfg.hidden_size), dtype=mx.float16)
        mask_np = np.zeros((1, 1, b_sz, self._mlx_max_ctx + b_sz), dtype=np.bool_)
        mask_np[0, 0, :, self._mlx_max_ctx :] = self._build_block_mask_2d_np(b_sz, b_sz)
        self._mlx_attn_mask = mx.array(mask_np)
        mx.eval(self._mlx_ing_buf, self._mlx_attn_mask)
        self._mlx_static_enabled = True

    def _init_cuda_static_graph(self, max_ctx: int = 4096) -> None:
        """Preallocate GPU RoPE table, static KV cache, and capture buffers for 1-launch CUDAGraph drafting."""
        dtype = getattr(self.model, "_torch_dtype", torch.bfloat16)
        b_sz = self.cfg.block_size
        self._cg_max_ctx = int(max_ctx)
        for layer in self.layers:
            layer.enable_static_kv(self._cg_max_ctx, b_sz, dtype)
        max_pos = max(32768, self._cg_max_ctx + b_sz + 128)
        cos_all, sin_all = _rope_cos_sin(
            0, max_pos, self.cfg.head_dim, self.cfg.rope_theta, backend="torch", device=self.device
        )
        self._cg_rope_cos = cos_all
        self._cg_rope_sin = sin_all
        self._cg_blk_emb = torch.zeros((b_sz, self.cfg.hidden_size), device=self.device, dtype=dtype)
        self._cg_cos_b = torch.zeros((b_sz, 1, self.cfg.head_dim // 2), device=self.device, dtype=torch.float32)
        self._cg_sin_b = torch.zeros((b_sz, 1, self.cfg.head_dim // 2), device=self.device, dtype=torch.float32)
        self._cg_attn_mask = torch.zeros((1, 1, b_sz, self._cg_max_ctx + b_sz), device=self.device, dtype=torch.bool)
        blk_t = torch.as_tensor(self._build_block_mask_2d_np(b_sz, b_sz), device=self.device, dtype=torch.bool)
        self._cg_attn_mask[0, 0, :, self._cg_max_ctx :] = blk_t
        lookup_fn = getattr(self.model, "lookup_token_embeddings", self.model.embed_tokens)
        self._cg_mask_emb = lookup_fn([self.cfg.mask_token_id])[0].to(dtype)
        n_cap = max(1, len(self.cfg.target_layer_ids))
        self._cg_ing_buf = torch.zeros(
            (self._cg_max_step, n_cap * self.cfg.hidden_size), device=self.device, dtype=dtype
        )
        self._cg_ing_cos = torch.zeros(
            (self._cg_max_step, 1, self.cfg.head_dim // 2), device=self.device, dtype=torch.float32
        )
        self._cg_ing_sin = torch.zeros(
            (self._cg_max_step, 1, self.cfg.head_dim // 2), device=self.device, dtype=torch.float32
        )
        self._cg_step_meta = torch.zeros((2,), device=self.device, dtype=torch.int32)
        self._cg_step_meta_cpu = torch.zeros((2,), dtype=torch.int32).pin_memory()
        self._cg_blk_emb[1:].copy_(self._cg_mask_emb.unsqueeze(0).expand(b_sz - 1, -1))
        self._cg_enabled = True

    def _update_static_mask(self, active_blk_len: int | None = None) -> None:
        b_sz = self.cfg.block_size
        b_act = b_sz if active_blk_len is None else min(b_sz, max(1, int(active_blk_len)))
        if self._mlx_static_enabled:
            cap = self._mlx_max_ctx
            sw = self.cfg.sliding_window
            eff_win = min(cap, sw) if sw > 0 else cap
            n_vis = min(self._ctx_pos, eff_win)
            mask_np = np.zeros((1, 1, b_sz, cap + b_sz), dtype=np.bool_)
            if n_vis > 0:
                p_start = self._ctx_pos - n_vis
                slots = np.arange(p_start, self._ctx_pos, dtype=np.int64) % cap
                mask_np[0, 0, :, slots] = True
            mask_np[0, 0, :, cap:] = self._build_block_mask_2d_np(b_sz, b_act)
            self._mlx_attn_mask = mx.array(mask_np)
            return

        if not self._cg_enabled:
            return
        cap = self._cg_max_ctx
        sw = self.cfg.sliding_window
        eff_win = min(cap, sw) if sw > 0 else cap
        n_vis = min(self._ctx_pos, eff_win)
        self._cg_attn_mask[0, 0, :, :cap].zero_()
        if n_vis > 0:
            p_start = self._ctx_pos - n_vis
            if self._ctx_pos <= cap and p_start == 0:
                self._cg_attn_mask[0, 0, :, :n_vis] = True
            else:
                slots = torch.arange(p_start, self._ctx_pos, device=self.device, dtype=torch.int64) % cap
                self._cg_attn_mask[0, 0, :, slots] = True
        blk_t = torch.as_tensor(self._build_block_mask_2d_np(b_sz, b_act), device=self.device, dtype=torch.bool)
        self._cg_attn_mask[0, 0, :, cap:] = blk_t

    def _capture_draft_graph(self) -> None:
        """Capture entire DFlash/DFlash2 forward + FRVocabHead into one static CUDAGraph."""
        b_sz = self.cfg.block_size
        k_end = min(12, b_sz)
        top_k_cg = max(4, self.cfg.selector_top_k if self.cfg.is_dflash2 else 4)

        def _body() -> tuple[Any, Any, Any, Any]:
            h = self._cg_blk_emb
            for layer in self.layers:
                h = layer.forward_block_static(h, self._cg_cos_b, self._cg_sin_b, self._cg_attn_mask)
            h_out = self.norm(h[1:k_end])
            logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
            lf = logits.to(torch.float32)
            lse = torch.logsumexp(lf, dim=-1, keepdim=True)
            top_v, idx = torch.topk(lf, k=min(top_k_cg, int(lf.shape[-1])), dim=-1)
            probs = torch.exp(top_v - lse)
            return idx, probs, h_out, lf

        self._cg_blk_emb[1:].copy_(self._cg_mask_emb.unsqueeze(0).expand(b_sz - 1, -1))
        for _ in range(2):
            _ = _body()
        import gc

        gc.collect()
        torch.cuda.synchronize()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_idx, out_probs, out_h, out_logits = _body()
        finally:
            if gc_was_enabled:
                gc.enable()
        self._cg_graph = g
        self._cg_out_idx = out_idx
        self._cg_out_probs = out_probs
        self._cg_out_h = out_h
        self._cg_out_logits = out_logits

    def _capture_fused_step_graph(self) -> None:
        """Capture SpecMoE fused-KV `ingest` + `draft_block` + `FRVocabHead` into 1 CUDAGraph."""
        b_sz = self.cfg.block_size
        k_end = min(12, b_sz)
        top_k_cg = max(4, self.cfg.selector_top_k if self.cfg.is_dflash2 else 4)

        def _body() -> tuple[Any, Any, Any, Any]:
            ctx_h = self.hidden_norm(self.fc(self._cg_ing_buf))
            h = self._cg_blk_emb
            for idx, layer in enumerate(self.layers):
                h = layer.forward_block_fused_kv(
                    h,
                    ctx_h,
                    self._cg_ing_cos,
                    self._cg_ing_sin,
                    self._cg_cos_b,
                    self._cg_sin_b,
                    self._cg_attn_mask,
                    self._cg_step_meta,
                    write_mask=(idx == 0),
                )
            h_out = self.norm(h[1:k_end])
            logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
            lf = logits.to(torch.float32)
            lse = torch.logsumexp(lf, dim=-1, keepdim=True)
            top_v, idx = torch.topk(lf, k=min(top_k_cg, int(lf.shape[-1])), dim=-1)
            probs = torch.exp(top_v - lse)
            return idx, probs, h_out, lf

        saved_meta = self._cg_step_meta.clone()
        self._cg_step_meta.zero_()
        self._cg_blk_emb[1:].copy_(self._cg_mask_emb.unsqueeze(0).expand(b_sz - 1, -1))
        for _ in range(2):
            _ = _body()
        import gc

        gc.collect()
        torch.cuda.synchronize()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_idx, out_probs, out_h, out_logits = _body()
        finally:
            if gc_was_enabled:
                gc.enable()
        self._cg_step_meta.copy_(saved_meta)
        self._cg_step_graph = g
        self._cg_step_out_idx = out_idx
        self._cg_step_out_probs = out_probs
        self._cg_step_out_h = out_h
        self._cg_step_out_logits = out_logits

    def export_state(self) -> Any:
        """Export DFlash context KV cache for `HybridStateCache` Radix prefix sharing."""
        if self._cg_enabled:
            n_keep = min(self._ctx_pos, self._cg_max_ctx)
            kv = [
                (
                    layer._static_k[0, :, :n_keep, :].detach().to("cpu").clone(),
                    layer._static_v[0, :, :n_keep, :].detach().to("cpu").clone(),
                )
                for layer in self.layers
            ]
            return (int(self._ctx_pos), True, kv)
        if self._mlx_static_enabled:
            n_keep = min(self._ctx_pos, self._mlx_max_ctx)
            kv_mlx = [
                (
                    mx.array(np.array(layer._static_k[0, :, :n_keep, :])),
                    mx.array(np.array(layer._static_v[0, :, :n_keep, :])),
                )
                for layer in self.layers
            ]
            return (int(self._ctx_pos), True, kv_mlx)
        kv_dyn = [
            (
                None if layer._k_ctx is None else (layer._k_ctx if self.backend == "mlx" else layer._k_ctx.clone()),
                None if layer._v_ctx is None else (layer._v_ctx if self.backend == "mlx" else layer._v_ctx.clone()),
            )
            for layer in self.layers
        ]
        return (int(self._ctx_pos), False, kv_dyn)

    def import_state(self, state: Any) -> None:
        """Restore DFlash context KV cache from a `HybridStateCache` Radix snapshot."""
        if state is None:
            self.reset_state()
            return
        ctx_pos, is_static, kv = state
        self._ctx_pos = int(ctx_pos)
        if is_static and self._cg_enabled:
            for layer, (k_s, v_s) in zip(self.layers, kv, strict=True):
                n_s = int(k_s.shape[1])
                if n_s > 0:
                    layer._static_k[0, :, :n_s, :].copy_(k_s)
                    layer._static_v[0, :, :n_s, :].copy_(v_s)
                layer._ctx_len = n_s
            self._update_static_mask()
        elif is_static and self._mlx_static_enabled:
            for layer, (k_s, v_s) in zip(self.layers, kv, strict=True):
                n_s = int(k_s.shape[1])
                if n_s > 0:
                    layer._static_k[0, :, :n_s, :] = k_s
                    layer._static_v[0, :, :n_s, :] = v_s
                layer._ctx_len = n_s
            self._update_static_mask()
        else:
            for layer, (k_s, v_s) in zip(self.layers, kv, strict=True):
                layer._k_ctx = k_s if (k_s is None or self.backend == "mlx") else k_s.clone()
                layer._v_ctx = v_s if (v_s is None or self.backend == "mlx") else v_s.clone()
                layer._ctx_len = 0 if k_s is None else int(k_s.shape[0])

    def _combine_captured_layers(self, captured_layers: list[Any], n_valid: int | None = None) -> Any:
        """Combine `[T, H]` per-layer target captures into `[t_len, n_cap * H]` with ZERO `mx.concatenate`."""
        t_len = int(captured_layers[0].shape[0])
        if n_valid is not None:
            t_len = min(t_len, int(n_valid))
        if t_len <= 0:
            return None
        if len(captured_layers) == 1:
            return captured_layers[0][:t_len]
        if self.backend == "mlx":
            h_dim = self.cfg.hidden_size
            n_cap = len(captured_layers)
            if self._mlx_ing_buf is not None and t_len <= int(self._mlx_ing_buf.shape[0]):
                cat = self._mlx_ing_buf[:t_len]
            else:
                cat = mx.zeros((t_len, n_cap * h_dim), dtype=captured_layers[0].dtype)
            for j, t in enumerate(captured_layers):
                cat[:, j * h_dim : (j + 1) * h_dim] = t[:t_len]
            return cat
        cat = torch.cat(captured_layers, dim=-1)
        return cat[:t_len]

    def _select_tensors_from_logits(
        self,
        logits: Any,
        h_out: Any,
        *,
        anchor_token: int,
        top_b: int,
    ) -> tuple[Any, Any]:
        """GPU-native PyTorch selection returning `(cand_ids_dev [K, B], cand_probs_dev [K, B])` with 0 CPU syncs."""
        id_lut = self.fr_head._active_ids_np
        if self.candidate_selector is not None:
            return self.candidate_selector.select_topk_tensors(
                logits,
                h_out,
                anchor_token=anchor_token,
                top_b=top_b,
                active_ids=id_lut,
            )
        lf = logits.to(torch.float32)
        p_all = torch.softmax(lf, dim=-1)
        b_eff = min(top_b, int(p_all.shape[-1]))
        probs, idx = torch.topk(p_all, k=b_eff, dim=-1)
        lut_t = torch.as_tensor(id_lut, device=idx.device, dtype=torch.int32)
        return lut_t[idx], probs

    def _select_from_logits(
        self,
        logits: Any,
        h_out: Any,
        *,
        anchor_token: int,
        top_b: int,
    ) -> tuple[list[list[int]], list[list[float]]]:
        id_lut = self.fr_head._active_ids_np
        if self.backend != "mlx":
            ids_t, probs_t = self._select_tensors_from_logits(
                logits,
                h_out,
                anchor_token=anchor_token,
                top_b=top_b,
            )
            return ids_t.detach().cpu().tolist(), probs_t.detach().cpu().tolist()
        if self.candidate_selector is not None:
            return self.candidate_selector.select_topk(
                logits,
                h_out,
                anchor_token=anchor_token,
                top_b=top_b,
                active_ids=id_lut,
            )
        lf = logits.astype(mx.float32)
        lse = mx.logsumexp(lf, axis=-1, keepdims=True)
        probs_all = mx.exp(lf - lse)
        mx.eval(probs_all)
        p_np = np.asarray(probs_all, dtype=np.float32)
        b_eff = min(top_b, p_np.shape[-1])
        part = np.argpartition(-p_np, b_eff - 1, axis=-1)[:, :b_eff]
        row_idx = np.arange(p_np.shape[0])[:, None]
        order = np.argsort(-p_np[row_idx, part], axis=-1)
        top_ids = part[row_idx, order]
        top_ps = p_np[row_idx, top_ids]
        return (
            [[int(id_lut[i]) for i in row] for row in top_ids.tolist()],
            [[float(p) for p in row] for row in top_ps.tolist()],
        )

    def step_and_draft_topk_gpu(
        self,
        captured_layers: list[Any],
        n_valid: int,
        anchor_token: int,
        *,
        max_k: int | None = None,
        top_b: int = 4,
        path_indices: list[int] | None = None,
    ) -> tuple[Any, Any]:
        """Fused Torch/CUDA `ingest` + `draft_block` returning `(cand_ids_dev [K, B], cand_probs_dev [K, B])`."""
        max_cg_k = min(11, self.cfg.block_size - 1) if self._cg_enabled else (self.cfg.block_size - 1)
        k_want = min(max_cg_k, int(max_k)) if max_k is not None else max_cg_k
        max_b = max(4, self.cfg.selector_top_k or 16)
        b_use = max(1, min(max_b, int(top_b)))
        eff_n = len(path_indices) if path_indices is not None else int(n_valid)
        if (
            self._cg_enabled
            and HAS_TRITON
            and captured_layers
            and 1 <= eff_n <= self._cg_max_step
            and k_want > 0
            and (self._ctx_pos + eff_n + self.cfg.block_size) <= self._cg_rope_cos.shape[0]
            and self.cfg.block_size in (8, 16)
        ):
            pos0 = self._ctx_pos
            h_dim = self.cfg.hidden_size
            if path_indices is not None and path_indices != list(range(eff_n)):
                idx_t = torch.tensor(path_indices, device=self.device, dtype=torch.int64)
                for j, t in enumerate(captured_layers):
                    self._cg_ing_buf[:eff_n, j * h_dim : (j + 1) * h_dim].copy_(t.index_select(0, idx_t))
            else:
                for j, t in enumerate(captured_layers):
                    self._cg_ing_buf[:eff_n, j * h_dim : (j + 1) * h_dim].copy_(t[:eff_n])
            self._cg_ing_cos.copy_(self._cg_rope_cos[pos0 : pos0 + self._cg_max_step])
            self._cg_ing_sin.copy_(self._cg_rope_sin[pos0 : pos0 + self._cg_max_step])
            self._cg_step_meta_cpu[0] = pos0
            self._cg_step_meta_cpu[1] = eff_n
            self._cg_step_meta.copy_(self._cg_step_meta_cpu, non_blocking=True)

            pos_blk = pos0 + eff_n
            b_sz = self.cfg.block_size
            anchor_emb = self.model.lookup_token_embeddings([int(anchor_token)])[0]
            self._cg_blk_emb[0].copy_(anchor_emb)
            self._cg_cos_b.copy_(self._cg_rope_cos[pos_blk : pos_blk + b_sz])
            self._cg_sin_b.copy_(self._cg_rope_sin[pos_blk : pos_blk + b_sz])

            if self._cg_step_graph is None:
                self._capture_fused_step_graph()
            self._cg_step_graph.replay()

            self._ctx_pos = pos_blk
            for layer in self.layers:
                layer._ctx_len = min(self._ctx_pos, self._cg_max_ctx)
            if self.candidate_selector is not None:
                return self.candidate_selector.select_topk_tensors(
                    self._cg_step_out_logits[:k_want],
                    self._cg_step_out_h[:k_want],
                    anchor_token=anchor_token,
                    top_b=b_use,
                    active_ids=self.fr_head._active_ids_np,
                )
            lut_t = torch.as_tensor(self.fr_head._active_ids_np, device=self.device, dtype=torch.int32)
            return (
                lut_t[self._cg_step_out_idx[:k_want, :b_use]],
                self._cg_step_out_probs[:k_want, :b_use],
            )

        if path_indices is not None and captured_layers and path_indices != list(range(eff_n)):
            idx_t = torch.tensor(path_indices, device=captured_layers[0].device, dtype=torch.int64)
            sel_caps = [t.index_select(0, idx_t) for t in captured_layers]
            self.ingest_target_features(sel_caps, n_valid=eff_n)
        else:
            self.ingest_target_features(captured_layers, n_valid=eff_n)
        return self.draft_block_topk_gpu(anchor_token, max_k=max_k, top_b=b_use)

    def step_and_draft_topk(
        self,
        captured_layers: list[Any],
        n_valid: int,
        anchor_token: int,
        *,
        max_k: int | None = None,
        top_b: int = 4,
        path_indices: list[int] | None = None,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Fused `ingest_target_features` + `draft_block` returning `[K, B]` top-B candidates."""
        max_cg_k = min(11, self.cfg.block_size - 1) if self._cg_enabled else (self.cfg.block_size - 1)
        k_want = min(max_cg_k, int(max_k)) if max_k is not None else max_cg_k
        max_b = max(4, self.cfg.selector_top_k or 16)
        b_use = max(1, min(max_b, int(top_b)))
        eff_n = len(path_indices) if path_indices is not None else int(n_valid)
        if self.backend != "mlx":
            if k_want <= 0:
                self.ingest_target_features(captured_layers, n_valid=eff_n)
                return [], []
            ids_t, probs_t = self.step_and_draft_topk_gpu(
                captured_layers,
                n_valid,
                anchor_token,
                max_k=max_k,
                top_b=b_use,
                path_indices=path_indices,
            )
            return ids_t.detach().cpu().tolist(), probs_t.detach().cpu().tolist()

        if self.backend == "mlx" and captured_layers and eff_n > 0:
            max_cg_k = self.cfg.block_size - 1
            k_want = min(max_cg_k, int(max_k)) if max_k is not None else max_cg_k
            if k_want <= 0:
                self.ingest_target_features(captured_layers, n_valid=eff_n)
                return [], []
            if path_indices is not None and path_indices != list(range(eff_n)):
                idx_m = mx.array(path_indices, dtype=mx.int32)
                sel_caps = [t[idx_m] for t in captured_layers]
                cat = self._combine_captured_layers(sel_caps, n_valid=eff_n)
            else:
                cat = self._combine_captured_layers(captured_layers, n_valid=eff_n)
            assert cat is not None
            s_len = int(cat.shape[0])
            ctx_h = self.hidden_norm(self.fc(cat))
            b_len = k_want + 1
            blk_ids = [int(anchor_token)] + [self.cfg.mask_token_id] * k_want
            lookup_fn = getattr(self.model, "lookup_token_embeddings", self.model.embed_tokens)
            h = lookup_fn(blk_ids)

            if self._mlx_static_enabled:
                pos_ing = self._ctx_pos
                pos_blk = pos_ing + s_len
                self._ctx_pos = pos_blk
                self._update_static_mask(active_blk_len=b_len)
                for layer in self.layers:
                    h = layer.forward_block_mlx_fused_kv_static(h, ctx_h, pos_ing, pos_blk, self._mlx_attn_mask)
            else:
                cos_all, sin_all = _rope_cos_sin(
                    self._ctx_pos,
                    s_len + b_len,
                    self.cfg.head_dim,
                    self.cfg.rope_theta,
                    backend="mlx",
                    device=self.device,
                )
                for layer in self.layers:
                    h = layer.forward_block_mlx_fused_kv(h, ctx_h, cos_all, sin_all)
                self._ctx_pos += s_len

            h_out = self.norm(h[1:])
            logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
            return self._select_from_logits(logits, h_out, anchor_token=anchor_token, top_b=b_use)

        return self.draft_block_topk(anchor_token, max_k=max_k, top_b=b_use)

    def step_and_draft(
        self,
        captured_layers: list[Any],
        n_valid: int,
        anchor_token: int,
        *,
        max_k: int | None = None,
    ) -> tuple[list[int], list[float]]:
        """Fused `ingest_target_features(n_valid)` + `draft_block(anchor_token)`."""
        toks_2d, probs_2d = self.step_and_draft_topk(
            captured_layers, n_valid, anchor_token, max_k=max_k, top_b=1
        )
        return [r[0] for r in toks_2d], [r[0] for r in probs_2d]

    @classmethod
    def try_load(
        cls,
        model: Any,
        slab_dir: str | Path,
        *,
        fr_vocab_size: int = 49152,
        static_max_ctx: int = 4096,
    ) -> DFlashRunner | None:
        sdir = Path(slab_dir)
        if not ((sdir / "dflash_config.json").exists() and (sdir / "dflash.safetensors").exists()):
            return None
        return cls(model, sdir, fr_vocab_size=fr_vocab_size, static_max_ctx=static_max_ctx)

    def reset_state(self) -> None:
        self._ctx_pos = 0
        for layer in self.layers:
            layer.reset_cache()
        self._update_static_mask()

    def trim_state(self, new_len: int) -> None:
        self._ctx_pos = max(0, int(new_len))
        for layer in self.layers:
            layer.trim_cache(self._ctx_pos)
        self._update_static_mask()

    def rollback_to(self, ctx_len: int) -> None:
        """Rollback accepted context KV & conv boundary cleanly (`Review Focus #4`)."""
        self.trim_state(ctx_len)

    def ingest_accepted(
        self,
        captured_layers: list[Any],
        *,
        accepted_ids: list[int] | None = None,
        n_valid: int | None = None,
    ) -> None:
        """Ingest verified target hidden features into DFlash context KV cache."""
        eff_n = len(accepted_ids) if (n_valid is None and accepted_ids is not None) else n_valid
        self.ingest_target_features(captured_layers, n_valid=eff_n)

    def propose_block(
        self,
        anchor_id: int,
        *,
        anchor_feat: list[Any] | None = None,
        max_k: int | None = None,
        top_b: int = 4,
    ) -> DFlashProposal:
        """Ingest `anchor_feat` (if supplied) and run 1 parallel `DFlash` / `DFlash 2` block proposal."""
        if anchor_feat is not None and anchor_feat:
            n_feat = int(anchor_feat[0].shape[0])
            toks_2d, probs_2d = self.step_and_draft_topk(
                anchor_feat, n_feat, anchor_id, max_k=max_k, top_b=top_b
            )
        else:
            toks_2d, probs_2d = self.draft_block_topk(anchor_id, max_k=max_k, top_b=top_b)
        return DFlashProposal(
            token_ids=[r[0] for r in toks_2d],
            probs=[r[0] for r in probs_2d],
            topk_token_ids=toks_2d,
            topk_probs=probs_2d,
        )

    def prepare_prompt(self, prompt_tokens: list[int]) -> None:
        old_wt = self.fr_head._subset_wt
        self.fr_head.refresh_with_prompt(prompt_tokens)
        if self.fr_head._subset_wt is not old_wt:
            self._cg_graph = None
            self._cg_step_graph = None
        self.reset_state()

    def ingest_target_features(self, captured_layers: list[Any], *, n_valid: int | None = None) -> None:
        """Project target hidden states from `target_layer_ids` and append to DFlash context KV cache."""
        if not captured_layers:
            return
        cat = self._combine_captured_layers(captured_layers, n_valid=n_valid)
        if cat is None:
            return
        t_len = int(cat.shape[0])
        ctx_h = self.hidden_norm(self.fc(cat))

        if self._mlx_static_enabled:
            for layer in self.layers:
                layer.append_context_kv(ctx_h, None, None, pos_start=self._ctx_pos)
            self._ctx_pos += t_len
            self._update_static_mask()
            return

        if self._cg_enabled and self._ctx_pos + t_len <= self._cg_rope_cos.shape[0]:
            cos = self._cg_rope_cos[self._ctx_pos : self._ctx_pos + t_len]
            sin = self._cg_rope_sin[self._ctx_pos : self._ctx_pos + t_len]
        else:
            cos, sin = _rope_cos_sin(
                self._ctx_pos, t_len, self.cfg.head_dim, self.cfg.rope_theta, backend=self.backend, device=self.device
            )
        for layer in self.layers:
            layer.append_context_kv(ctx_h, cos, sin, pos_start=self._ctx_pos)
        self._ctx_pos += t_len
        self._update_static_mask()

    def draft_block_topk_gpu(
        self,
        anchor_token: int,
        *,
        max_k: int | None = None,
        top_b: int = 4,
    ) -> tuple[Any, Any]:
        """Run 1 Torch/CUDA block-diffusion pass returning `(cand_ids_dev [K, B], cand_probs_dev [K, B])`."""
        max_cg_k = min(11, self.cfg.block_size - 1) if self._cg_enabled else (self.cfg.block_size - 1)
        k_want = min(max_cg_k, int(max_k)) if max_k is not None else max_cg_k
        max_b = max(4, self.cfg.selector_top_k or 16)
        b_use = max(1, min(max_b, int(top_b)))
        if k_want <= 0:
            return (
                torch.empty((0, b_use), device=self.device, dtype=torch.int32),
                torch.empty((0, b_use), device=self.device, dtype=torch.float32),
            )

        if self._cg_enabled and (self._ctx_pos + self.cfg.block_size) <= self._cg_rope_cos.shape[0]:
            b_sz = self.cfg.block_size
            anchor_emb = self.model.lookup_token_embeddings([int(anchor_token)])[0]
            self._cg_blk_emb[0].copy_(anchor_emb)
            self._cg_blk_emb[1:].copy_(self._cg_mask_emb.unsqueeze(0).expand(b_sz - 1, -1))
            self._cg_cos_b.copy_(self._cg_rope_cos[self._ctx_pos : self._ctx_pos + b_sz])
            self._cg_sin_b.copy_(self._cg_rope_sin[self._ctx_pos : self._ctx_pos + b_sz])
            if self._cg_graph is None:
                self._capture_draft_graph()
            self._cg_graph.replay()
            if self.candidate_selector is not None:
                return self.candidate_selector.select_topk_tensors(
                    self._cg_out_logits[:k_want],
                    self._cg_out_h[:k_want],
                    anchor_token=anchor_token,
                    top_b=b_use,
                    active_ids=self.fr_head._active_ids_np,
                )
            lut_t = torch.as_tensor(self.fr_head._active_ids_np, device=self.device, dtype=torch.int32)
            return lut_t[self._cg_out_idx[:k_want, :b_use]], self._cg_out_probs[:k_want, :b_use]

        b_len = k_want + 1
        blk_ids = [int(anchor_token)] + [self.cfg.mask_token_id] * k_want
        lookup_fn = getattr(self.model, "lookup_token_embeddings", self.model.embed_tokens)
        h = lookup_fn(blk_ids)
        cos_b, sin_b = _rope_cos_sin(
            self._ctx_pos, b_len, self.cfg.head_dim, self.cfg.rope_theta, backend=self.backend, device=self.device
        )
        for layer in self.layers:
            h = layer.forward_block(h, cos_b, sin_b)
        h_out = self.norm(h[1:])
        logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
        return self._select_tensors_from_logits(logits, h_out, anchor_token=anchor_token, top_b=b_use)

    def draft_block_topk(
        self,
        anchor_token: int,
        *,
        max_k: int | None = None,
        top_b: int = 4,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Run 1 parallel block-diffusion pass returning `[K, B]` `(cand_tokens, cand_probs)`."""
        max_cg_k = min(11, self.cfg.block_size - 1) if self._cg_enabled else (self.cfg.block_size - 1)
        k_want = min(max_cg_k, int(max_k)) if max_k is not None else max_cg_k
        max_b = max(4, self.cfg.selector_top_k or 16)
        b_use = max(1, min(max_b, int(top_b)))
        if k_want <= 0:
            return [], []

        if self.backend != "mlx":
            ids_t, probs_t = self.draft_block_topk_gpu(anchor_token, max_k=max_k, top_b=b_use)
            return ids_t.detach().cpu().tolist(), probs_t.detach().cpu().tolist()

        b_len = k_want + 1
        blk_ids = [int(anchor_token)] + [self.cfg.mask_token_id] * k_want
        lookup_fn = getattr(self.model, "lookup_token_embeddings", self.model.embed_tokens)
        h = lookup_fn(blk_ids)

        if self._mlx_static_enabled:
            self._update_static_mask(active_blk_len=b_len)
            for layer in self.layers:
                h = layer.forward_block_mlx_static(h, self._ctx_pos, self._mlx_attn_mask)
        else:
            cos_b, sin_b = _rope_cos_sin(
                self._ctx_pos, b_len, self.cfg.head_dim, self.cfg.rope_theta, backend=self.backend, device=self.device
            )
            for layer in self.layers:
                h = layer.forward_block(h, cos_b, sin_b)
        h_out = self.norm(h[1:])  # [k_want, H]
        logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
        return self._select_from_logits(logits, h_out, anchor_token=anchor_token, top_b=b_use)

    def draft_block(self, anchor_token: int, *, max_k: int | None = None) -> tuple[list[int], list[float]]:
        """Run 1 parallel block-diffusion pass returning `(draft_tokens, top1_probs)` for `K` positions."""
        toks_2d, probs_2d = self.draft_block_topk(anchor_token, max_k=max_k, top_b=1)
        return [r[0] for r in toks_2d], [r[0] for r in probs_2d]
