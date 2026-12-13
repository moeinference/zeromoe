"""Universal MoE Router, Always-Active Shared Expert FFN, and Gated HyperConnection Residuals."""

from __future__ import annotations

from typing import Any

import numpy as np

from zeromoe.blocks import linear_norm
from zeromoe.blocks.linear_norm import MLXDenseLinear, TorchDenseLinear, preferred_torch_dtype
from zeromoe.kernels import HAS_MLX, HAS_TORCH

if HAS_MLX:
    import mlx.core as mx

    @mx.compile
    def _mlx_hc_read_inj(hyper: Any, hc_norm_w: Any, down_inj_wt: Any, up_wt: Any, eps_arr: Any) -> tuple[Any, Any]:
        c = hc_norm_w.shape[0]
        hf = hyper.astype(mx.float32)
        r = mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + eps_arr)
        norm = (hf * r).astype(hyper.dtype) * hc_norm_w[None, :, :]
        norm_flat = norm.reshape(hyper.shape[0], -1)
        di = mx.matmul(norm_flat, down_inj_wt)
        low_pre = di[:, :-c]
        inj_pre = di[:, -c:]
        low = low_pre * mx.sigmoid(low_pre)
        mix = mx.matmul(low, up_wt).reshape(hyper.shape)
        mixed = mx.mean(mx.sigmoid(mix.astype(mx.float32)) * norm.astype(mx.float32), axis=1).astype(hyper.dtype)
        inj = (2.0 * mx.sigmoid(inj_pre.astype(mx.float32))).astype(hyper.dtype)
        return mixed, inj

    @mx.compile
    def _mlx_hc_read_no_inj(hyper: Any, hc_norm_w: Any, down_wt: Any, up_wt: Any, eps_arr: Any) -> Any:
        hf = hyper.astype(mx.float32)
        r = mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + eps_arr)
        norm = (hf * r).astype(hyper.dtype) * hc_norm_w[None, :, :]
        norm_flat = norm.reshape(hyper.shape[0], -1)
        low_pre = mx.matmul(norm_flat, down_wt)
        low = low_pre * mx.sigmoid(low_pre)
        mix = mx.matmul(low, up_wt).reshape(hyper.shape)
        return mx.mean(mx.sigmoid(mix.astype(mx.float32)) * norm.astype(mx.float32), axis=1).astype(hyper.dtype)

    @mx.compile
    def _mlx_hc_apply(hyper: Any, block_out: Any, inject: Any) -> Any:
        return hyper + inject[:, :, None] * block_out[:, None, :]

    @mx.compile
    def _mlx_hc_apply_and_read_inj(
        hyper: Any,
        block_out: Any,
        inject: Any,
        next_hc_norm_w: Any,
        next_down_inj_wt: Any,
        next_up_wt: Any,
        next_eps_arr: Any,
    ) -> tuple[Any, Any, Any]:
        h_next = hyper + inject[:, :, None] * block_out[:, None, :]
        c = next_hc_norm_w.shape[0]
        hf = h_next.astype(mx.float32)
        r = mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + next_eps_arr)
        norm = (hf * r).astype(h_next.dtype) * next_hc_norm_w[None, :, :]
        norm_flat = norm.reshape(h_next.shape[0], -1)
        di = mx.matmul(norm_flat, next_down_inj_wt)
        low_pre = di[:, :-c]
        inj_pre = di[:, -c:]
        low = low_pre * mx.sigmoid(low_pre)
        mix = mx.matmul(low, next_up_wt).reshape(h_next.shape)
        mixed = mx.mean(mx.sigmoid(mix.astype(mx.float32)) * norm.astype(mx.float32), axis=1).astype(h_next.dtype)
        nxt_inj = (2.0 * mx.sigmoid(inj_pre.astype(mx.float32))).astype(h_next.dtype)
        return h_next, mixed, nxt_inj

    @mx.compile
    def _mlx_hc_apply_and_read_no_inj(
        hyper: Any,
        block_out: Any,
        inject: Any,
        next_hc_norm_w: Any,
        next_down_wt: Any,
        next_up_wt: Any,
        next_eps_arr: Any,
    ) -> tuple[Any, Any]:
        h_next = hyper + inject[:, :, None] * block_out[:, None, :]
        hf = h_next.astype(mx.float32)
        r = mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + next_eps_arr)
        norm = (hf * r).astype(h_next.dtype) * next_hc_norm_w[None, :, :]
        norm_flat = norm.reshape(h_next.shape[0], -1)
        low_pre = mx.matmul(norm_flat, next_down_wt)
        low = low_pre * mx.sigmoid(low_pre)
        mix = mx.matmul(low, next_up_wt).reshape(h_next.shape)
        mixed = mx.mean(mx.sigmoid(mix.astype(mx.float32)) * norm.astype(mx.float32), axis=1).astype(h_next.dtype)
        return h_next, mixed

    @mx.compile
    def _mlx_gated_scale(out: Any, gate_logits: Any) -> Any:
        return out * mx.sigmoid(gate_logits)

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

try:
    from zeromoe.kernels.cuda_fused_ops import (
        HAS_FUSED_TRITON,
        triton_batch_invariant_linear,
        triton_hc_apply,
        triton_hc_apply_and_rmsnorm,
        triton_hc_mix_mean,
        triton_hc_norm_read_fused,
        triton_hc_rmsnorm,
        triton_hc_silu_inj,
        triton_router_softmax_topk,
        triton_shared_gate_add,
        triton_swiglu_mul,
    )
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False


class MoERouter:
    """Universal top-k MoE router supporting `softmax` & `sigmoid` scoring, bias, and group-limited top-k."""

    def __init__(
        self,
        weight: np.ndarray,
        *,
        top_k: int,
        scoring: str = "softmax",
        renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
        score_bias: np.ndarray | None = None,
        n_group: int = 1,
        topk_group: int = 1,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        if scoring not in ("softmax", "sigmoid"):
            raise ValueError(f"Unsupported router scoring={scoring}")
        self.num_experts, self.hidden_dim = weight.shape
        self.top_k = int(top_k)
        self.scoring = scoring
        self.renormalize = renormalize
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.backend = backend
        self.device = device
        self.draft_mask: Any = None
        self.draft_mode: str = "drop"
        self.record: list[Any] | None = None
        self.trace_gpu_dst: Any = None
        self.lfu_hist_dst: Any = None
        self.lfu_pair_dst: Any = None
        self.lfu_ones_src: Any = None

        if backend == "mlx":
            self.wt = mx.array(weight.T.astype(np.float16))
            self.wt_nk: Any = None
            self.bias = mx.array(score_bias.astype(np.float32)) if score_bias is not None else None
        else:
            dt = preferred_torch_dtype(device)
            self.wt = torch.as_tensor(weight.T, device=device, dtype=dt)
            self.wt_nk = (
                torch.as_tensor(weight, device=device, dtype=dt).contiguous()
                if str(device).startswith("cuda")
                else None
            )
            self.bias = (
                torch.as_tensor(score_bias.astype(np.float32), device=device) if score_bias is not None else None
            )

    def __call__(self, x: Any, *, resident_mask: Any | None = None) -> tuple[Any, Any]:
        """Return `(topk_ids [M, top_k] int32, topk_weights [M, top_k] fp16)`."""
        if self.backend == "mlx":
            m_x = int(x.shape[0])
            if linear_norm._MLX_DENSE_DETERMINISTIC and 1 < m_x <= 16:
                raw_mm = mx.concatenate([mx.matmul(x[i : i + 1], self.wt) for i in range(m_x)], axis=0)
            else:
                raw_mm = mx.matmul(x, self.wt)
            logits = raw_mm.astype(mx.float32)
            probs = mx.softmax(logits, axis=-1) if self.scoring == "softmax" else mx.sigmoid(logits)
            sel_scores = probs + self.bias[None, :] if self.bias is not None else probs

            if self.n_group > 1 and self.topk_group < self.n_group:
                m_tok = int(x.shape[0])
                epg = self.num_experts // self.n_group
                grp = sel_scores.reshape(m_tok, self.n_group, epg)
                grp_max = mx.max(grp, axis=-1)
                keep_g = mx.argpartition(-grp_max, self.topk_group - 1, axis=-1)[:, : self.topk_group]
                g_idx = mx.arange(self.n_group)[None, :, None]
                keep_mask = mx.any(g_idx == keep_g[:, None, :], axis=-1)
                sel_scores = mx.where(keep_mask[:, :, None], grp, mx.array(-1e9, dtype=mx.float32)).reshape(
                    m_tok, self.num_experts
                )

            if resident_mask is not None and self.num_experts > self.top_k + 2:
                cand_m = min(self.num_experts, max(self.top_k + 4, self.top_k * 3))
                top_j = min(2, self.top_k)
                j_vals = mx.sort(sel_scores, axis=-1)[:, -top_j : -top_j + 1]
                m_vals = mx.sort(sel_scores, axis=-1)[:, -cand_m : -cand_m + 1]
                in_top_j = sel_scores >= j_vals
                in_cand = sel_scores >= m_vals
                boost = mx.where(in_top_j, 2.0, mx.where(in_cand & resident_mask[None, :], 1.0, 0.0))
                eff_scores = sel_scores + boost
                topk_ids = mx.argpartition(-eff_scores, self.top_k - 1, axis=-1)[:, : self.top_k].astype(mx.int32)
            else:
                topk_ids = mx.argpartition(-sel_scores, self.top_k - 1, axis=-1)[:, : self.top_k].astype(mx.int32)

            if self.record is not None:
                self.record.append(topk_ids)
            if self.draft_mask is not None and self.draft_mode == "substitute":
                masked = mx.where(self.draft_mask[None, :], sel_scores, mx.array(-1e9, dtype=mx.float32))
                topk_ids = mx.argpartition(-masked, self.top_k - 1, axis=-1)[:, : self.top_k].astype(mx.int32)
            topk_w = mx.take_along_axis(probs, topk_ids, axis=-1)
            if self.renormalize:
                topk_w = topk_w / (mx.sum(topk_w, axis=-1, keepdims=True) + 1e-9)
            if self.draft_mask is not None and self.draft_mode == "drop":
                # Watch Your Norms (arXiv:2612.13386): preserve token-alpha < 1.0 instead of inflating kept experts
                topk_w = topk_w * self.draft_mask[topk_ids].astype(topk_w.dtype)
            if self.routed_scaling_factor != 1.0:
                topk_w = topk_w * self.routed_scaling_factor
            return topk_ids, topk_w.astype(x.dtype)

        if HAS_FUSED_TRITON and x.is_cuda and self.wt_nk is not None and 1 <= int(x.shape[0]) <= 16:
            logits_raw = triton_batch_invariant_linear(x, self.wt_nk)
        elif (not x.is_cuda) and 1 < int(x.shape[0]) <= 16:
            from zeromoe.kernels import cuda_dense_int4

            if cuda_dense_int4._DENSE_DETERMINISTIC_FP32:
                logits_raw = torch.cat([x[i : i + 1] @ self.wt for i in range(int(x.shape[0]))], dim=0)
            else:
                logits_raw = x @ self.wt
        else:
            logits_raw = x @ self.wt
        if (
            HAS_FUSED_TRITON
            and x.is_cuda
            and self.scoring == "softmax"
            and self.n_group == 1
            and self.bias is None
            and resident_mask is None
            and self.draft_mask is None
            and self.num_experts <= 512
            and self.top_k <= 16
            and int(x.shape[0]) <= 16
        ):
            topk_ids, topk_w = triton_router_softmax_topk(
                logits_raw,
                self.top_k,
                renormalize=self.renormalize,
                routed_scaling_factor=self.routed_scaling_factor,
            )
            if self.record is not None:
                self.record.append(topk_ids.detach().clone())
            if self.trace_gpu_dst is not None and int(topk_ids.shape[0]) == 1:
                self.trace_gpu_dst.copy_(topk_ids[0])
            self._record_gpu_lfu(topk_ids)
            return topk_ids, topk_w
        logits = logits_raw.to(torch.float32)
        probs = torch.softmax(logits, dim=-1) if self.scoring == "softmax" else torch.sigmoid(logits)
        sel_scores = probs + self.bias[None, :] if self.bias is not None else probs

        if self.n_group > 1 and self.topk_group < self.n_group:
            m_tok = int(x.shape[0])
            epg = self.num_experts // self.n_group
            grp = sel_scores.reshape(m_tok, self.n_group, epg)
            grp_max = grp.max(dim=-1).values
            keep_g = torch.topk(grp_max, k=self.topk_group, dim=-1).indices
            mask = torch.zeros_like(grp_max, dtype=torch.bool)
            mask.scatter_(1, keep_g, True)
            sel_scores = grp.masked_fill(~mask.unsqueeze(-1), -1e9).reshape(m_tok, self.num_experts)

        if resident_mask is not None and self.num_experts > self.top_k + 2:
            cand_m = min(self.num_experts, max(self.top_k + 4, self.top_k * 3))
            top_j = min(2, self.top_k)
            cand_vals, _ = torch.topk(sel_scores, k=cand_m, dim=-1)
            j_thresh = cand_vals[:, top_j - 1 : top_j]
            m_thresh = cand_vals[:, cand_m - 1 : cand_m]
            in_top_j = sel_scores >= j_thresh
            in_cand = sel_scores >= m_thresh
            eff_scores = sel_scores + torch.where(
                in_top_j,
                2.0,
                torch.where(in_cand & resident_mask[None, :], 1.0, 0.0),
            )
            topk_ids = torch.topk(eff_scores, k=self.top_k, dim=-1).indices.to(torch.int32)
        else:
            topk_ids = torch.topk(sel_scores, k=self.top_k, dim=-1).indices.to(torch.int32)

        if self.record is not None:
            self.record.append(topk_ids.detach().clone())
        if self.trace_gpu_dst is not None and int(topk_ids.shape[0]) == 1:
            self.trace_gpu_dst.copy_(topk_ids[0])
        self._record_gpu_lfu(topk_ids)
        if self.draft_mask is not None and self.draft_mode == "substitute":
            masked = sel_scores.masked_fill(~self.draft_mask[None, :], -1e9)
            topk_ids = torch.topk(masked, k=self.top_k, dim=-1).indices.to(torch.int32)
        topk_w = torch.gather(probs, dim=-1, index=topk_ids.to(torch.int64))
        if self.renormalize:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)
        if self.draft_mask is not None and self.draft_mode == "drop":
            # Watch Your Norms (arXiv:2612.13386): preserve token-alpha < 1.0 instead of inflating kept experts
            topk_w = topk_w * self.draft_mask[topk_ids.to(torch.int64)].to(topk_w.dtype)
        if self.routed_scaling_factor != 1.0:
            topk_w = topk_w * self.routed_scaling_factor
        return topk_ids, topk_w.to(x.dtype)

    def _record_gpu_lfu(self, topk_ids: Any) -> None:
        """CUDAGraph-safe static-pointer histogram (`scatter_add_`) + `t -> t+1` Markov pair update (`0` D2H syncs)."""
        if self.lfu_hist_dst is None or self.draft_mask is not None:
            return
        m_rows = int(topk_ids.shape[0])
        if not (1 <= m_rows <= 16):
            return
        flat_idx = topk_ids.reshape(-1).clamp(0, self.num_experts - 1).to(torch.int64)
        n_el = int(flat_idx.numel())
        ones = (
            self.lfu_ones_src[:n_el]
            if (self.lfu_ones_src is not None and int(self.lfu_ones_src.numel()) >= n_el)
            else torch.ones((n_el,), device=topk_ids.device, dtype=torch.int32)
        )
        self.lfu_hist_dst.scatter_add_(0, flat_idx, ones)
        if self.lfu_pair_dst is not None:
            if m_rows == 1:
                self.lfu_pair_dst[0].copy_(self.lfu_pair_dst[1])
                self.lfu_pair_dst[1].copy_(topk_ids[0])
            else:
                self.lfu_pair_dst[0].copy_(topk_ids[0])
                self.lfu_pair_dst[1].copy_(topk_ids[1])

    def predict_top_m(self, x: Any, top_m: int = 6) -> Any:
        """Fast monotonic top-`m` highest-weight expert ID lookahead (`l -> l+1` recall up to `94%+` at `m=12`)."""
        eff_m = max(1, min(int(top_m), self.num_experts))
        if self.backend == "mlx":
            if self.bias is None and self.n_group == 1:
                logits = mx.matmul(x, self.wt)
                return mx.argpartition(-logits, eff_m - 1, axis=-1)[:, :eff_m].astype(mx.int32)
            t_ids, t_w = self(x)
            ord_idx = mx.argsort(-t_w, axis=-1)[:, : min(eff_m, self.top_k)]
            return mx.take_along_axis(t_ids, ord_idx, axis=-1)
        if self.bias is None and self.n_group == 1:
            if HAS_FUSED_TRITON and x.is_cuda and self.wt_nk is not None and 1 <= int(x.shape[0]) <= 16:
                r_lg = triton_batch_invariant_linear(x, self.wt_nk)
            else:
                r_lg = x @ self.wt
            return torch.topk(r_lg, k=eff_m, dim=-1).indices.to(torch.int32)
        t_ids, t_w = self(x)
        ord_idx = torch.argsort(t_w, dim=-1, descending=True)[:, : min(eff_m, self.top_k)]
        return torch.gather(t_ids, dim=-1, index=ord_idx)


class SharedExpertFFN:
    """Always-active resident SwiGLU Shared Expert (`Qwen3.6`, `Qwen3.8-Flash-Next`, `Qwen4`)."""

    def __init__(
        self,
        w13: Any,
        w2: Any,
        *,
        gate_w: np.ndarray | None = None,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.inter_dim = w13.shape[0] // 2
        self.backend = backend
        if backend == "mlx":
            self.w13_lin: Any = MLXDenseLinear(w13)
            self.w2_lin: Any = MLXDenseLinear(w2)
            self.gate_wt = mx.array(gate_w.T.astype(np.float16)) if gate_w is not None else None
            inter = self.inter_dim

            def _swiglu(gu: Any) -> Any:
                g, u = gu[:, :inter], gu[:, inter:]
                return (g * mx.sigmoid(g)) * u

            self._swiglu_mlx: Any = mx.compile(_swiglu)
        else:
            dt = preferred_torch_dtype(device)
            self.w13_lin = TorchDenseLinear(w13, device=device)
            self.w2_lin = TorchDenseLinear(w2, device=device)
            self.gate_wt = torch.as_tensor(gate_w.T, device=device, dtype=dt) if gate_w is not None else None
            self.gate_wt_nk: Any = (
                torch.as_tensor(gate_w, device=device, dtype=dt).contiguous()
                if (gate_w is not None and str(device).startswith("cuda"))
                else None
            )
            self._swiglu_mlx = None

    def __call__(self, x: Any) -> Any:
        if self.backend == "mlx":
            gu = self.w13_lin(x)
            out = self.w2_lin(self._swiglu_mlx(gu))
            if self.gate_wt is not None:
                out = _mlx_gated_scale(out, mx.matmul(x, self.gate_wt))
            return out
        gu = self.w13_lin(x)
        if HAS_FUSED_TRITON and x.is_cuda:
            act = triton_swiglu_mul(gu, self.inter_dim)
            out = self.w2_lin(act)
            if self.gate_wt is not None:
                g_lg = (
                    triton_batch_invariant_linear(x, self.gate_wt_nk)
                    if (self.gate_wt_nk is not None and 1 <= int(x.shape[0]) <= 16)
                    else (x @ self.gate_wt)
                )
                out = out * torch.sigmoid(g_lg)
            return out
        g, u = gu[:, : self.inter_dim], gu[:, self.inter_dim :]
        act_f32 = F.silu(g.to(torch.float32)) * u.to(torch.float32)
        if x.dtype == torch.float16:
            act_f32 = act_f32.clamp(-65000.0, 65000.0)
        out = self.w2_lin(act_f32.to(x.dtype))
        if self.gate_wt is not None:
            from zeromoe.kernels import cuda_dense_int4

            if cuda_dense_int4._DENSE_DETERMINISTIC_FP32 and (not x.is_cuda) and 1 < int(x.shape[0]) <= 16:
                g_lg = torch.cat([x[i : i + 1] @ self.gate_wt for i in range(int(x.shape[0]))], dim=0)
            else:
                g_lg = x @ self.gate_wt
            out = out * torch.sigmoid(g_lg)
        return out

    def compute_gate_weight_torch(self, x: Any) -> Any | None:
        """Return `sigmoid(gate_logit)` (`[M, 1]` float32) for PyTorch/CUDA, or `None` if ungated."""
        if self.gate_wt is None:
            return None
        if HAS_FUSED_TRITON and x.is_cuda and self.gate_wt_nk is not None and 1 <= int(x.shape[0]) <= 16:
            g_lg = triton_batch_invariant_linear(x, self.gate_wt_nk)
        else:
            g_lg = _det_cpu_mm(x, self.gate_wt)
        return torch.sigmoid(g_lg.to(torch.float32))

    def forward_ungated_with_logit(self, x: Any) -> tuple[Any, Any | None]:
        """Return `(shared_raw, gate_logit)` so caller can fuse `sigmoid(gate_logit)` into slot-sum + residual/HC."""
        if self.backend == "mlx":
            shared_raw = self.w2_lin(self._swiglu_mlx(self.w13_lin(x)))
            g_lg = mx.matmul(x, self.gate_wt) if self.gate_wt is not None else None
            return shared_raw, g_lg
        if not (HAS_FUSED_TRITON and x.is_cuda):
            return self(x), None
        gu = self.w13_lin(x)
        act = triton_swiglu_mul(gu, self.inter_dim)
        shared_raw = self.w2_lin(act)
        if self.gate_wt is None:
            return shared_raw, None
        g_lg = (
            triton_batch_invariant_linear(x, self.gate_wt_nk)
            if (self.gate_wt_nk is not None and 1 <= int(x.shape[0]) <= 16)
            else (x @ self.gate_wt)
        )
        return shared_raw, g_lg

    def forward_and_add_cuda(self, x: Any, routed_out: Any) -> Any:
        """Fused SharedExpert SwiGLU + sigmoid-gated residual add into `routed_out`."""
        gu = self.w13_lin(x)
        act = triton_swiglu_mul(gu, self.inter_dim)
        shared_out = self.w2_lin(act)
        if self.gate_wt is not None:
            g_lg = (
                triton_batch_invariant_linear(x, self.gate_wt_nk)
                if (self.gate_wt_nk is not None and 1 <= int(x.shape[0]) <= 16)
                else (x @ self.gate_wt)
            )
            return triton_shared_gate_add(routed_out, shared_out, g_lg)
        return routed_out + shared_out


_USE_FUSED_MHC: bool = True


def set_fused_mhc_enabled(enabled: bool) -> None:
    """Enable or disable fused 4-stream `mHC` `apply_and_read_next` (for A/B ablation benchmarking)."""
    global _USE_FUSED_MHC
    _USE_FUSED_MHC = bool(enabled)


def _det_cpu_mm(a: Any, b: Any) -> Any:
    """Evaluate `a @ b` row-by-row on CPU when deterministic FP32 mode is active for `2 <= M <= 16`."""
    from zeromoe.kernels import cuda_dense_int4

    if cuda_dense_int4._DENSE_DETERMINISTIC_FP32 and (not a.is_cuda) and 1 < int(a.shape[0]) <= 16:
        return torch.cat([a[i : i + 1] @ b for i in range(int(a.shape[0]))], dim=0)
    return a @ b


class FourStreamGatedResidual:
    """Exact 4-stream `GatedResidual` (`hyper_connection`, `Qwen3.8-Flash-Next` / `qwen4_exp_text`)."""

    def __init__(
        self,
        *,
        hc_norm_w: np.ndarray,
        input_mix_down_w: Any,
        input_mix_up_w: Any,
        block_inject_w: Any = None,
        num_streams: int = 4,
        rms_norm_eps: float = 1e-6,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.num_streams = int(num_streams)
        self.width = int(hc_norm_w.shape[0])
        self.hidden_dim = self.width // self.num_streams
        self.eps = float(rms_norm_eps)
        self.backend = backend
        self.device = device

        w_f32 = (hc_norm_w.astype(np.float32) + 1.0).reshape(self.num_streams, self.hidden_dim)
        down_arr = (
            input_mix_down_w.dequantize_f32() if hasattr(input_mix_down_w, "dequantize_f32") else input_mix_down_w
        )
        up_arr = input_mix_up_w.dequantize_f32() if hasattr(input_mix_up_w, "dequantize_f32") else input_mix_up_w
        inj_arr = (
            block_inject_w.dequantize_f32()
            if (block_inject_w is not None and hasattr(block_inject_w, "dequantize_f32"))
            else block_inject_w
        )

        if backend == "mlx":
            self.hc_norm_w = mx.array(w_f32.astype(np.float16))
            self.down_wt = mx.array((down_arr.astype(np.float32) / float(self.num_streams)).T.astype(np.float16))
            self.up_wt = mx.array(up_arr.T.astype(np.float16))
            self.inj_wt = (
                mx.array((inj_arr.astype(np.float32) / float(self.num_streams)).T.astype(np.float16))
                if inj_arr is not None
                else None
            )
            self._down_inj_wt = (
                mx.concatenate([self.down_wt, self.inj_wt], axis=1) if self.inj_wt is not None else None
            )
            self._eps_mlx = mx.array(self.eps, dtype=mx.float32)
            if self._down_inj_wt is not None:
                mx.eval(self.hc_norm_w, self._down_inj_wt, self.up_wt, self._eps_mlx)
            else:
                mx.eval(self.hc_norm_w, self.down_wt, self.up_wt, self._eps_mlx)
        else:
            self._eps_mlx = None
            dt = preferred_torch_dtype(device)
            self.hc_norm_w = torch.as_tensor(w_f32, device=device, dtype=dt)
            self.down_wt = torch.as_tensor(
                (down_arr.astype(np.float32) / float(self.num_streams)).T, device=device, dtype=dt
            )
            self.up_wt = torch.as_tensor(up_arr.T, device=device, dtype=dt)
            self.inj_wt = (
                torch.as_tensor((inj_arr.astype(np.float32) / float(self.num_streams)).T, device=device, dtype=dt)
                if inj_arr is not None
                else None
            )
            self._down_inj_wt = (
                torch.cat([self.down_wt, self.inj_wt], dim=1).contiguous() if self.inj_wt is not None else None
            )
            is_cu = str(device).startswith("cuda")
            self.down_nk: Any = self.down_wt.t().contiguous() if is_cu else None
            self.up_nk: Any = self.up_wt.t().contiguous() if is_cu else None
            self.inj_nk: Any = (self.inj_wt.t().contiguous() if self.inj_wt is not None else None) if is_cu else None
            self._down_inj_nk: Any = (
                (self._down_inj_wt.t().contiguous() if self._down_inj_wt is not None else None) if is_cu else None
            )

    def read_reference(self, hyper: Any) -> tuple[Any, Any | None]:
        """Exact unfused reference for `read()` (`[S, 4, H] -> (mixed [S, H], inject [S, 4] | None)`)."""
        if self.backend == "mlx":
            s_m = int(hyper.shape[0])
            if linear_norm._MLX_DENSE_DETERMINISTIC and 1 < s_m <= 16:
                parts = [self.read_reference(hyper[i : i + 1]) for i in range(s_m)]
                mx_cat = mx.concatenate([p[0] for p in parts], axis=0)
                inj_cat = mx.concatenate([p[1] for p in parts], axis=0) if parts[0][1] is not None else None
                return mx_cat, inj_cat
            if self._down_inj_wt is not None:
                return _mlx_hc_read_inj(hyper, self.hc_norm_w, self._down_inj_wt, self.up_wt, self._eps_mlx)
            mixed = _mlx_hc_read_no_inj(hyper, self.hc_norm_w, self.down_wt, self.up_wt, self._eps_mlx)
            return mixed, None

        s_len = int(hyper.shape[0])
        c, h = self.num_streams, self.hidden_dim
        hf = hyper.to(torch.float32)
        r = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        norm = (hf * r).to(hyper.dtype) * self.hc_norm_w.unsqueeze(0)
        norm_flat = norm.reshape(s_len, c * h)
        if self._down_inj_wt is not None:
            di = _det_cpu_mm(norm_flat, self._down_inj_wt)
            low = F.silu(di[:, :-c].to(torch.float32)).to(hyper.dtype)
            inj = (2.0 * torch.sigmoid(di[:, -c:].to(torch.float32))).to(hyper.dtype)
            mix = _det_cpu_mm(low, self.up_wt).reshape(s_len, c, h)
            mixed = (torch.sigmoid(mix.to(torch.float32)) * norm.to(torch.float32)).mean(dim=1).to(hyper.dtype)
            return mixed, inj
        low = F.silu(_det_cpu_mm(norm_flat, self.down_wt).to(torch.float32)).to(hyper.dtype)
        mix = _det_cpu_mm(low, self.up_wt).reshape(s_len, c, h)
        mixed = (torch.sigmoid(mix.to(torch.float32)) * norm.to(torch.float32)).mean(dim=1).to(hyper.dtype)
        if self.inj_wt is None:
            return mixed, None
        inj = (2.0 * torch.sigmoid(_det_cpu_mm(norm_flat, self.inj_wt).to(torch.float32))).to(hyper.dtype)
        return mixed, inj

    def read(self, hyper: Any) -> tuple[Any, Any | None]:
        """Compute `(mixed [S, H], inject [S, 4] | None)` from `hyper [S, 4, H]`."""
        if self.backend == "mlx":
            return self.read_reference(hyper)

        s_len = int(hyper.shape[0])
        c, h = self.num_streams, self.hidden_dim
        if HAS_FUSED_TRITON and hyper.is_cuda and c <= 8 and h <= 4096:
            if 1 <= s_len <= 16 and self.up_nk is not None:
                if self._down_inj_wt is not None and self._down_inj_nk is not None:
                    return triton_hc_norm_read_fused(
                        hyper, self.hc_norm_w, self._down_inj_nk, self.up_nk, self.eps, has_inj=True
                    )
                if self.inj_wt is None and self.down_nk is not None:
                    return triton_hc_norm_read_fused(
                        hyper, self.hc_norm_w, self.down_nk, self.up_nk, self.eps, has_inj=False
                    )
            norm = triton_hc_rmsnorm(hyper, self.hc_norm_w, self.eps)
            return self.read_from_normed(norm)

        return self.read_reference(hyper)

    def read_from_normed(self, norm: Any) -> tuple[Any, Any | None]:
        """Finish `FourStreamGatedResidual.read` from pre-normalized `norm [S, C, H]` (`mHC` fusion target)."""
        s_len = int(norm.shape[0])
        c, h = self.num_streams, self.hidden_dim
        norm_flat = norm.reshape(s_len, c * h)
        if HAS_FUSED_TRITON and norm.is_cuda and c <= 8 and h <= 4096:
            if 1 <= s_len <= 16 and self.up_nk is not None:
                if self._down_inj_wt is not None and self._down_inj_nk is not None:
                    return triton_hc_norm_read_fused(
                        norm,
                        self.hc_norm_w,
                        self._down_inj_nk,
                        self.up_nk,
                        self.eps,
                        has_inj=True,
                        already_normed=True,
                    )
                if self.inj_wt is None and self.down_nk is not None:
                    return triton_hc_norm_read_fused(
                        norm,
                        self.hc_norm_w,
                        self.down_nk,
                        self.up_nk,
                        self.eps,
                        has_inj=False,
                        already_normed=True,
                    )
            use_bi = 1 <= s_len <= 16
            if self._down_inj_wt is not None:
                di = (
                    triton_batch_invariant_linear(norm_flat, self._down_inj_nk)
                    if (use_bi and self._down_inj_nk is not None)
                    else (norm_flat @ self._down_inj_wt)
                )
                low, inj = triton_hc_silu_inj(di, c)
                mix_flat = (
                    triton_batch_invariant_linear(low, self.up_nk)
                    if (use_bi and self.up_nk is not None)
                    else (low @ self.up_wt)
                )
                mixed = triton_hc_mix_mean(mix_flat.reshape(s_len, c, h), norm)
                return mixed, inj
            d_out = (
                triton_batch_invariant_linear(norm_flat, self.down_nk)
                if (use_bi and self.down_nk is not None)
                else (norm_flat @ self.down_wt)
            )
            low = F.silu(d_out.to(torch.float32)).to(norm.dtype)
            mix_flat = (
                triton_batch_invariant_linear(low, self.up_nk)
                if (use_bi and self.up_nk is not None)
                else (low @ self.up_wt)
            )
            mixed = triton_hc_mix_mean(mix_flat.reshape(s_len, c, h), norm)
            if self.inj_wt is None:
                return mixed, None
            i_out = (
                triton_batch_invariant_linear(norm_flat, self.inj_nk)
                if (use_bi and self.inj_nk is not None)
                else (norm_flat @ self.inj_wt)
            )
            inj = (2.0 * torch.sigmoid(i_out.to(torch.float32))).to(norm.dtype)
            return mixed, inj

        if self._down_inj_wt is not None:
            di = _det_cpu_mm(norm_flat, self._down_inj_wt)
            low = F.silu(di[:, :-c].to(torch.float32)).to(norm.dtype)
            inj = (2.0 * torch.sigmoid(di[:, -c:].to(torch.float32))).to(norm.dtype)
            mix = _det_cpu_mm(low, self.up_wt).reshape(s_len, c, h)
            mixed = (torch.sigmoid(mix.to(torch.float32)) * norm.to(torch.float32)).mean(dim=1).to(norm.dtype)
            return mixed, inj
        low = F.silu(_det_cpu_mm(norm_flat, self.down_wt).to(torch.float32)).to(norm.dtype)
        mix = _det_cpu_mm(low, self.up_wt).reshape(s_len, c, h)
        mixed = (torch.sigmoid(mix.to(torch.float32)) * norm.to(torch.float32)).mean(dim=1).to(norm.dtype)
        if self.inj_wt is None:
            return mixed, None
        inj = (2.0 * torch.sigmoid(_det_cpu_mm(norm_flat, self.inj_wt).to(torch.float32))).to(norm.dtype)
        return mixed, inj

    def apply(self, hyper: Any, block_out: Any, inject: Any) -> Any:
        """Update `hyper [S, 4, H] += inject[:, :, None] * block_out[:, None, :]`."""
        if self.backend == "mlx":
            return _mlx_hc_apply(hyper, block_out, inject)
        if HAS_FUSED_TRITON and hyper.is_cuda and self.num_streams <= 8:
            return triton_hc_apply(hyper, block_out, inject)
        return hyper + inject[:, :, None] * block_out[:, None, :]

    def apply_and_read_next(
        self,
        hyper: Any,
        block_out: Any,
        inject: Any,
        next_gr: FourStreamGatedResidual,
    ) -> tuple[Any, Any, Any | None]:
        """Single-pass `mHC` (`arXiv:2512.24880`): fuse `self.apply` + `next_gr.read` without re-reading `[S, 4, H]`."""
        if not _USE_FUSED_MHC:
            h_next = self.apply(hyper, block_out, inject)
            mixed, nxt_inj = next_gr.read(h_next)
            return h_next, mixed, nxt_inj
        if self.backend == "mlx":
            s_m = int(hyper.shape[0])
            if linear_norm._MLX_DENSE_DETERMINISTIC and 1 < s_m <= 16:
                parts = [
                    self.apply_and_read_next(hyper[i : i + 1], block_out[i : i + 1], inject[i : i + 1], next_gr)
                    for i in range(s_m)
                ]
                h_cat = mx.concatenate([p[0] for p in parts], axis=0)
                m_cat = mx.concatenate([p[1] for p in parts], axis=0)
                i_cat = mx.concatenate([p[2] for p in parts], axis=0) if parts[0][2] is not None else None
                return h_cat, m_cat, i_cat
            if next_gr._down_inj_wt is not None:
                return _mlx_hc_apply_and_read_inj(
                    hyper,
                    block_out,
                    inject,
                    next_gr.hc_norm_w,
                    next_gr._down_inj_wt,
                    next_gr.up_wt,
                    next_gr._eps_mlx,
                )
            h_next, mixed = _mlx_hc_apply_and_read_no_inj(
                hyper, block_out, inject, next_gr.hc_norm_w, next_gr.down_wt, next_gr.up_wt, next_gr._eps_mlx
            )
            return h_next, mixed, None

        if HAS_FUSED_TRITON and hyper.is_cuda and self.num_streams <= 8 and self.hidden_dim <= 4096:
            h_next, norm_next = triton_hc_apply_and_rmsnorm(hyper, block_out, inject, next_gr.hc_norm_w, next_gr.eps)
            mixed, nxt_inj = next_gr.read_from_normed(norm_next)
            return h_next, mixed, nxt_inj

        h_next = hyper + inject[:, :, None] * block_out[:, None, :]
        hf = h_next.to(torch.float32)
        r = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + next_gr.eps)
        norm_next = (hf * r).to(hyper.dtype) * next_gr.hc_norm_w.unsqueeze(0)
        mixed, nxt_inj = next_gr.read_from_normed(norm_next)
        return h_next, mixed, nxt_inj


class HyperConnectionResidual:
    """Optional `B`-branch gated residual stream (identity residual `x + sublayer_out` when `alpha_w` is `None`)."""

    def __init__(self, alpha_w: np.ndarray | None = None, *, backend: str = "mlx", device: Any = None) -> None:
        self.backend = backend
        if alpha_w is None:
            self.scale = None
        elif backend == "mlx":
            self.scale = mx.array(alpha_w.astype(np.float16))
        else:
            self.scale = torch.as_tensor(alpha_w, device=device, dtype=preferred_torch_dtype(device))

    def apply(self, residual: Any, sublayer_out: Any) -> Any:
        if self.scale is None:
            return residual + sublayer_out
        return residual + sublayer_out * self.scale
