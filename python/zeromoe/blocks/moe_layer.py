"""Universal Composable `TieredMoELayer` (`Router` + `3-Tier 2+2 Pool` + `SharedExpert` + `HyperConnection`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from zeromoe.blocks.mixers import MLXDenseLinear, preferred_torch_dtype
from zeromoe.kernels import (
    HAS_MLX,
    HAS_TORCH,
    Cuda2Plus2LayerBank,
    CudaTwoStreamMoERunner,
    Metal2Plus2LayerBank,
    build_metal_bank_from_numpy,
    get_uva_tensor_view,
    metal_moe_2plus2_forward,
)
from zeromoe.runtime.expert_pool import TIER_SSD_SENTINEL, TieredExpertPool
from zeromoe.slab_format import UnpackedHiExpert, UnpackedHot4Expert

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch
    import torch.nn.functional as F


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

        if backend == "mlx":
            self.wt = mx.array(weight.T.astype(np.float16))
            self.bias = mx.array(score_bias.astype(np.float32)) if score_bias is not None else None
        else:
            dt = preferred_torch_dtype(device)
            self.wt = torch.as_tensor(weight.T, device=device, dtype=dt)
            self.bias = (
                torch.as_tensor(score_bias.astype(np.float32), device=device) if score_bias is not None else None
            )

    def __call__(self, x: Any, *, resident_mask: Any | None = None) -> tuple[Any, Any]:
        """Return `(topk_ids [M, top_k] int32, topk_weights [M, top_k] fp16)`."""
        if self.backend == "mlx":
            logits = mx.matmul(x, self.wt).astype(mx.float32)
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
                # SpecMoE Cache-Aware Top-M Routing: true top-2 preserved unconditionally;
                # inside the top-(3 * top_k) candidate window, resident Hot/Warm experts win tail slots.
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

            topk_w = mx.take_along_axis(probs, topk_ids, axis=-1)
            if self.renormalize:
                topk_w = topk_w / (mx.sum(topk_w, axis=-1, keepdims=True) + 1e-9)
            if self.routed_scaling_factor != 1.0:
                topk_w = topk_w * self.routed_scaling_factor
            return topk_ids, topk_w.astype(x.dtype)

        # PyTorch backend
        logits = (x @ self.wt).to(torch.float32)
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

        topk_w = torch.gather(probs, dim=-1, index=topk_ids.to(torch.int64))
        if self.renormalize:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)
        if self.routed_scaling_factor != 1.0:
            topk_w = topk_w * self.routed_scaling_factor
        return topk_ids, topk_w.to(x.dtype)


class SharedExpertFFN:
    """Always-active resident SwiGLU Shared Expert (`Qwen3.6`, `Qwen3.8-Flash-Next`, `Qwen4`)."""

    def __init__(
        self,
        w13: np.ndarray,
        w2: np.ndarray,
        *,
        gate_w: np.ndarray | None = None,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.inter_dim = w13.shape[0] // 2
        self.backend = backend
        if backend == "mlx":
            self.w13_lin = MLXDenseLinear(w13)
            self.w2_lin = MLXDenseLinear(w2)
            self.gate_wt = mx.array(gate_w.T.astype(np.float16)) if gate_w is not None else None
        else:
            dt = preferred_torch_dtype(device)
            self.w13_t = torch.as_tensor(w13.T, device=device, dtype=dt)
            self.w2_t = torch.as_tensor(w2.T, device=device, dtype=dt)
            self.gate_wt = torch.as_tensor(gate_w.T, device=device, dtype=dt) if gate_w is not None else None

    def __call__(self, x: Any) -> Any:
        if self.backend == "mlx":
            gu = self.w13_lin(x)
            g, u = gu[:, : self.inter_dim], gu[:, self.inter_dim :]
            out = self.w2_lin((g * mx.sigmoid(g)) * u)
            if self.gate_wt is not None:
                out = out * mx.sigmoid(mx.matmul(x, self.gate_wt))
            return out
        gu = x @ self.w13_t
        g, u = gu[:, : self.inter_dim], gu[:, self.inter_dim :]
        act_f32 = F.silu(g.to(torch.float32)) * u.to(torch.float32)
        if x.dtype == torch.float16:
            act_f32 = act_f32.clamp(-65000.0, 65000.0)
        out = act_f32.to(x.dtype) @ self.w2_t
        if self.gate_wt is not None:
            out = out * torch.sigmoid(x @ self.gate_wt)
        return out


class HyperConnectionResidual:
    """Optional `B`-branch gated residual stream (`Qwen3.8-Flash-Next` / `Qwen4` 4-branch hyper-connections).

    When `alpha_w` is `None`, acts as a zero-overhead standard identity residual `x + sublayer_out`.
    """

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


class TieredMoELayer:
    """Universal 3-Tier `2+2` Bit-Plane MoE Layer (`Mode A` Pure Device Graph & `Mode B` Cold NVMe SSD)."""

    def __init__(
        self,
        *,
        layer_idx: int,
        router: MoERouter,
        pool: TieredExpertPool,
        shared_expert: SharedExpertFFN | None = None,
        backend: str = "mlx",
        device: Any = None,
        use_cuda_uva_for_warm: bool = False,
        cuda_runner: CudaTwoStreamMoERunner | None = None,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.router = router
        self.pool = pool
        self.shared_expert = shared_expert
        self.backend = backend
        self.device = device
        self.use_cuda_uva_for_warm = use_cuda_uva_for_warm
        self.num_experts = pool.num_experts
        self.hidden_dim = pool.layout.hidden_dim
        self.inter_dim = pool.layout.inter_dim

        self.is_mode_a = (pool.hot_cap + pool.warm_cap) >= pool.num_experts
        self.metal_bank: Metal2Plus2LayerBank | None = None
        self.cuda_bank: Cuda2Plus2LayerBank | None = None
        self._resident_mask_dev: Any = None
        self.cuda_runner = cuda_runner
        if backend == "torch" and self.cuda_runner is None:
            self.cuda_runner = CudaTwoStreamMoERunner(device=device)

        self.sync_resident_device_bank()

    def sync_resident_device_bank(self) -> None:
        """Upload or refresh resident `Tier 0 (4-bit)` + `Tier 1 (2-bit)` layer banks from `TieredExpertPool`."""
        tmap_np = self.pool.tier_map[self.layer_idx]
        hot_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for s in range(self.pool.hot_cap):
            he = self.pool.hot_bank[self.layer_idx][s]
            assert he is not None
            hot_items.append((he.w13_q4, he.w13_scale, he.w13_zero, he.w2_q4, he.w2_scale, he.w2_zero))

        cold_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for u in range(self.pool.warm_cap):
            ce = self.pool.warm_bank[self.layer_idx][u]
            assert ce is not None
            cold_items.append((ce.w13_q_hi, ce.w13_scale, ce.w13_zero, ce.w2_q_hi, ce.w2_scale, ce.w2_zero))

        k, n = self.hidden_dim, self.inter_dim
        if self.backend == "mlx":
            is_hot_lut = (tmap_np >= 0).astype(np.uint32)
            slot_lut = np.zeros((self.num_experts,), dtype=np.uint32)
            for e in range(self.num_experts):
                c = int(tmap_np[e])
                if c >= 0:
                    slot_lut[e] = c
                elif c <= -2:
                    slot_lut[e] = -(c + 2)

            def _mx_stk(items: list[Any], idx: int, shape: tuple[int, ...], dt: Any) -> Any:
                if not items:
                    return mx.zeros((1, *shape), dtype=dt)
                return mx.array(np.stack([it[idx] for it in items], axis=0))

            bank = Metal2Plus2LayerBank(
                is_hot_lut=mx.array(is_hot_lut),
                slot_lut=mx.array(slot_lut),
                hot_w13=_mx_stk(hot_items, 0, (2 * n, k // 8), mx.uint32),
                hot_s13=_mx_stk(hot_items, 1, (2 * n, k // 64), mx.float16),
                hot_z13=_mx_stk(hot_items, 2, (2 * n, k // 64), mx.float16),
                hot_w2=_mx_stk(hot_items, 3, (k, n // 8), mx.uint32),
                hot_s2=_mx_stk(hot_items, 4, (k, n // 64), mx.float16),
                hot_z2=_mx_stk(hot_items, 5, (k, n // 64), mx.float16),
                cold_w13=_mx_stk(cold_items, 0, (2 * n, k // 16), mx.uint32),
                cold_s13=_mx_stk(cold_items, 1, (2 * n, k // 64), mx.float16),
                cold_z13=_mx_stk(cold_items, 2, (2 * n, k // 64), mx.float16),
                cold_w2=_mx_stk(cold_items, 3, (k, n // 16), mx.uint32),
                cold_s2=_mx_stk(cold_items, 4, (k, n // 64), mx.float16),
                cold_z2=_mx_stk(cold_items, 5, (k, n // 64), mx.float16),
                hidden_dim=k,
                inter_dim=n,
            )
            mx.eval(bank.is_hot_lut, bank.slot_lut, bank.hot_w13, bank.cold_w13, bank.hot_w2, bank.cold_w2)
            self.metal_bank = bank
            self.is_mode_a = bool(np.all(tmap_np != TIER_SSD_SENTINEL))
            self._resident_mask_dev = mx.array(tmap_np != TIER_SSD_SENTINEL)
            return

        # PyTorch / CUDA backend
        dev = self.device

        def _th_stk(items: list[Any], idx: int, shape: tuple[int, ...], dt: Any, *, uva: bool = False) -> Any:
            if not items:
                arr = np.zeros((1, *shape), dtype=np.int32 if dt == torch.int32 else np.float16)
            else:
                arr = np.stack([it[idx] for it in items], axis=0)
                if dt == torch.int32:
                    arr = arr.view(np.int32)
            if uva and torch.cuda.is_available() and str(dev).startswith("cuda"):
                cpu_t = torch.from_numpy(arr.copy()).to(dt).pin_memory()
                return get_uva_tensor_view(cpu_t, device=dev)
            return torch.as_tensor(arr, device=dev, dtype=dt).contiguous()

        if (
            self.cuda_bank is not None
            and self.cuda_bank.tier_map.shape == tmap_np.shape
            and self.cuda_bank.hot_w13.shape[0] == max(1, len(hot_items))
            and self.cuda_bank.cold_w13.shape[0] == max(1, len(cold_items))
        ):
            # In-place update preserves CUDAGraph pointer addresses when hot/cold caps match!
            self.cuda_bank.tier_map.copy_(torch.as_tensor(tmap_np, dtype=torch.int32))
            if hot_items:
                self.cuda_bank.hot_w13.copy_(_th_stk(hot_items, 0, (2 * n, k // 8), torch.int32))
                self.cuda_bank.hot_s13.copy_(_th_stk(hot_items, 1, (2 * n, k // 64), torch.float16))
                self.cuda_bank.hot_z13.copy_(_th_stk(hot_items, 2, (2 * n, k // 64), torch.float16))
                self.cuda_bank.hot_w2.copy_(_th_stk(hot_items, 3, (k, n // 8), torch.int32))
                self.cuda_bank.hot_s2.copy_(_th_stk(hot_items, 4, (k, n // 64), torch.float16))
                self.cuda_bank.hot_z2.copy_(_th_stk(hot_items, 5, (k, n // 64), torch.float16))
        else:
            use_uva = self.use_cuda_uva_for_warm
            self.cuda_bank = Cuda2Plus2LayerBank(
                tier_map=torch.as_tensor(tmap_np, device=dev, dtype=torch.int32),
                hot_w13=_th_stk(hot_items, 0, (2 * n, k // 8), torch.int32),
                hot_s13=_th_stk(hot_items, 1, (2 * n, k // 64), torch.float16),
                hot_z13=_th_stk(hot_items, 2, (2 * n, k // 64), torch.float16),
                hot_w2=_th_stk(hot_items, 3, (k, n // 8), torch.int32),
                hot_s2=_th_stk(hot_items, 4, (k, n // 64), torch.float16),
                hot_z2=_th_stk(hot_items, 5, (k, n // 64), torch.float16),
                cold_w13=_th_stk(cold_items, 0, (2 * n, k // 16), torch.int32, uva=use_uva),
                cold_s13=_th_stk(cold_items, 1, (2 * n, k // 64), torch.float16, uva=use_uva),
                cold_z13=_th_stk(cold_items, 2, (2 * n, k // 64), torch.float16, uva=use_uva),
                cold_w2=_th_stk(cold_items, 3, (k, n // 16), torch.int32, uva=use_uva),
                cold_s2=_th_stk(cold_items, 4, (k, n // 64), torch.float16, uva=use_uva),
                cold_z2=_th_stk(cold_items, 5, (k, n // 64), torch.float16, uva=use_uva),
                hidden_dim=k,
                inter_dim=n,
                has_hot=bool(hot_items),
                has_cold=bool(cold_items),
            )
        self.is_mode_a = bool(np.all(tmap_np != TIER_SSD_SENTINEL))
        self._resident_mask_dev = torch.as_tensor(tmap_np != TIER_SSD_SENTINEL, device=dev, dtype=torch.bool)

    def apply_warm_slot_updates(self, swapped_slots: list[tuple[int, UnpackedHiExpert]]) -> None:
        """In-place update of promoted `Tier 1 Warm-2bit` slots (zero reallocation, UVA/HBM & CUDAGraph safe)."""
        if not swapped_slots:
            return
        tmap_np = self.pool.tier_map[self.layer_idx]
        if self.backend == "mlx":
            self.sync_resident_device_bank()
            return

        assert self.cuda_bank is not None
        dev = self.device
        for w_slot, ce in swapped_slots:
            self.cuda_bank.cold_w13[w_slot].copy_(torch.from_numpy(ce.w13_q_hi.view(np.int32)))
            self.cuda_bank.cold_s13[w_slot].copy_(torch.from_numpy(ce.w13_scale))
            self.cuda_bank.cold_z13[w_slot].copy_(torch.from_numpy(ce.w13_zero))
            self.cuda_bank.cold_w2[w_slot].copy_(torch.from_numpy(ce.w2_q_hi.view(np.int32)))
            self.cuda_bank.cold_s2[w_slot].copy_(torch.from_numpy(ce.w2_scale))
            self.cuda_bank.cold_z2[w_slot].copy_(torch.from_numpy(ce.w2_zero))
        self.cuda_bank.tier_map.copy_(torch.as_tensor(tmap_np, device=dev, dtype=torch.int32))
        self._resident_mask_dev = torch.as_tensor(tmap_np != TIER_SSD_SENTINEL, device=dev, dtype=torch.bool)

    def predict_expert_ids(self, normed_x: Any) -> list[int]:
        """Lightweight router lookahead used by `HybridMoEModel` (`l -> l+1` async NVMe `F_RDADVISE`)."""
        topk_ids, _ = self.router(normed_x)
        if self.backend == "mlx":
            mx.eval(topk_ids)
            return np.array(topk_ids, dtype=np.int32).reshape(-1).tolist()
        return topk_ids.detach().cpu().numpy().reshape(-1).tolist()

    def forward(
        self,
        x: Any,
        *,
        next_pred_ids_dev: Any | None = None,
        next_layer_idx: int | None = None,
    ) -> Any:
        use_cache_route = (not self.is_mode_a) and (self.pool.policy == "turbo")
        topk_ids, topk_weights = self.router(
            x,
            resident_mask=self._resident_mask_dev if use_cache_route else None,
        )

        if self.is_mode_a:
            # Mode A Fast Path: 100% resident in HBM + Warm UVA -> ZERO host syncs, FULL CUDA Graph / Metal ready!
            if self.backend == "mlx":
                assert self.metal_bank is not None
                routed_out = metal_moe_2plus2_forward(x, topk_ids, topk_weights, self.metal_bank)
            else:
                assert self.cuda_bank is not None and self.cuda_runner is not None
                routed_out = self.cuda_runner.forward(x, topk_ids, topk_weights, self.cuda_bank)
        else:
            routed_out = self._forward_mode_b_with_nvme_stage(
                x,
                topk_ids,
                topk_weights,
                next_pred_ids_dev=next_pred_ids_dev,
                next_layer_idx=next_layer_idx,
            )

        if self.shared_expert is not None:
            routed_out = routed_out + self.shared_expert(x)
        return routed_out

    def _forward_mode_b_with_nvme_stage(
        self,
        x: Any,
        topk_ids: Any,
        topk_weights: Any,
        *,
        next_pred_ids_dev: Any | None = None,
        next_layer_idx: int | None = None,
    ) -> Any:
        """Mode B: resolve resident hits + batch-pread `Tier 2` NVMe SSD misses via Rust `TieredExpertPool`."""
        if self.backend == "mlx":
            if next_pred_ids_dev is not None and next_layer_idx is not None:
                # Single fused GPU barrier for BOTH layer l router AND layer l+1 lookahead (halves Metal stalls!)
                mx.eval(topk_ids, topk_weights, next_pred_ids_dev)
                pred_eids = np.array(next_pred_ids_dev, dtype=np.int32).reshape(-1).tolist()
                self.pool.prefetch_layer_hints(next_layer_idx, pred_eids)
            else:
                mx.eval(topk_ids, topk_weights)
            ids_np = np.array(topk_ids, dtype=np.int32)
            w_np = np.array(topk_weights, dtype=np.float32)
        else:
            if next_pred_ids_dev is not None and next_layer_idx is not None:
                pred_eids = next_pred_ids_dev.detach().cpu().numpy().reshape(-1).tolist()
                self.pool.prefetch_layer_hints(next_layer_idx, pred_eids)
            ids_np = topk_ids.detach().cpu().numpy().astype(np.int32)
            w_np = topk_weights.detach().float().cpu().numpy()

        res_ids, res_w, staged = self.pool.resolve_step_experts(self.layer_idx, ids_np, w_np)
        tmap_np = self.pool.tier_map[self.layer_idx]

        # Vectorized split into resident slots vs staged SSD slots (`-1` sentinel masks out the other partition!)
        staged_eids = sorted(staged.keys())
        is_ssd_lut = tmap_np == TIER_SSD_SENTINEL
        stage_lut = np.full((self.num_experts,), -1, dtype=np.int32)
        for idx, eid in enumerate(staged_eids):
            stage_lut[eid] = idx

        valid = res_ids >= 0
        clipped = np.clip(res_ids, 0, self.num_experts - 1)
        ssd_mask = valid & is_ssd_lut[clipped]
        resident_ids = np.where(ssd_mask, -1, res_ids)
        stage_local_ids = np.where(ssd_mask, stage_lut[clipped], -1)

        if self.backend == "mlx":
            assert self.metal_bank is not None
            out = mx.zeros_like(x)
            if np.any(resident_ids >= 0):
                out = out + metal_moe_2plus2_forward(
                    x,
                    mx.array(resident_ids),
                    mx.array(res_w.astype(np.float16)),
                    self.metal_bank,
                )
            if staged_eids:
                s_is_hot = np.array([isinstance(staged[e], UnpackedHot4Expert) for e in staged_eids])
                s_hot, s_cold = [], []
                for e in staged_eids:
                    obj = staged[e]
                    if isinstance(obj, UnpackedHot4Expert):
                        s_hot.append((obj.w13_q4, obj.w13_scale, obj.w13_zero, obj.w2_q4, obj.w2_scale, obj.w2_zero))
                    else:
                        assert isinstance(obj, UnpackedHiExpert)
                        s_cold.append(
                            (obj.w13_q_hi, obj.w13_scale, obj.w13_zero, obj.w2_q_hi, obj.w2_scale, obj.w2_zero)
                        )
                stage_bank = build_metal_bank_from_numpy(
                    s_is_hot, s_hot, s_cold, self.hidden_dim, self.inter_dim, sync_eval=False
                )
                out = out + metal_moe_2plus2_forward(
                    x,
                    mx.array(stage_local_ids),
                    mx.array(res_w.astype(np.float16)),
                    stage_bank,
                )
            return out

        # PyTorch / CUDA Mode B
        assert self.cuda_bank is not None and self.cuda_runner is not None
        dev = self.device
        out = torch.zeros_like(x)
        w_th = torch.as_tensor(res_w, device=dev, dtype=x.dtype)
        if np.any(resident_ids >= 0):
            out = out + self.cuda_runner.forward(
                x,
                torch.as_tensor(resident_ids, device=dev, dtype=torch.int32),
                w_th,
                self.cuda_bank,
            )
        if staged_eids:
            k, n = self.hidden_dim, self.inter_dim
            s_tmap = []
            s_hot, s_cold = [], []
            for e in staged_eids:
                obj = staged[e]
                if isinstance(obj, UnpackedHot4Expert):
                    s_tmap.append(len(s_hot))
                    s_hot.append((obj.w13_q4, obj.w13_scale, obj.w13_zero, obj.w2_q4, obj.w2_scale, obj.w2_zero))
                else:
                    assert isinstance(obj, UnpackedHiExpert)
                    s_tmap.append(-(len(s_cold) + 2))
                    s_cold.append((obj.w13_q_hi, obj.w13_scale, obj.w13_zero, obj.w2_q_hi, obj.w2_scale, obj.w2_zero))

            def _s_stk(lst: list[Any], idx: int, shape: tuple[int, ...], dt: Any) -> Any:
                if not lst:
                    arr = np.zeros((1, *shape), dtype=np.int32 if dt == torch.int32 else np.float16)
                else:
                    arr = np.stack([it[idx] for it in lst], axis=0)
                    if dt == torch.int32:
                        arr = arr.view(np.int32)
                return torch.as_tensor(arr, device=dev, dtype=dt).contiguous()

            stage_cbank = Cuda2Plus2LayerBank(
                tier_map=torch.tensor(s_tmap, device=dev, dtype=torch.int32),
                hot_w13=_s_stk(s_hot, 0, (2 * n, k // 8), torch.int32),
                hot_s13=_s_stk(s_hot, 1, (2 * n, k // 64), torch.float16),
                hot_z13=_s_stk(s_hot, 2, (2 * n, k // 64), torch.float16),
                hot_w2=_s_stk(s_hot, 3, (k, n // 8), torch.int32),
                hot_s2=_s_stk(s_hot, 4, (k, n // 64), torch.float16),
                hot_z2=_s_stk(s_hot, 5, (k, n // 64), torch.float16),
                cold_w13=_s_stk(s_cold, 0, (2 * n, k // 16), torch.int32),
                cold_s13=_s_stk(s_cold, 1, (2 * n, k // 64), torch.float16),
                cold_z13=_s_stk(s_cold, 2, (2 * n, k // 64), torch.float16),
                cold_w2=_s_stk(s_cold, 3, (k, n // 16), torch.int32),
                cold_s2=_s_stk(s_cold, 4, (k, n // 64), torch.float16),
                cold_z2=_s_stk(s_cold, 5, (k, n // 64), torch.float16),
                hidden_dim=k,
                inter_dim=n,
                has_hot=bool(s_hot),
                has_cold=bool(s_cold),
            )
            out = out + self.cuda_runner.forward(
                x,
                torch.as_tensor(stage_local_ids, device=dev, dtype=torch.int32),
                w_th,
                stage_cbank,
            )
        return out
