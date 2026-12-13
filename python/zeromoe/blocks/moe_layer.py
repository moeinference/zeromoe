"""Universal Composable `TieredMoELayer` (`Router` + `3-Tier 2+2 Pool` + `SharedExpert` + `HyperConnection`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from zeromoe.blocks.router_residual import (
    FourStreamGatedResidual,
    HyperConnectionResidual,
    MoERouter,
    SharedExpertFFN,
)
from zeromoe.checkpoints import UnpackedHiExpert, UnpackedHot4Expert
from zeromoe.kernels import (
    HAS_MLX,
    HAS_TORCH,
    Cuda2Plus2LayerBank,
    CudaTwoStreamMoERunner,
    Metal2Plus2LayerBank,
    build_metal_bank_from_numpy,
    get_uva_tensor_view,
    metal_moe_2plus2_arena_forward,
    metal_moe_2plus2_forward,
)
from zeromoe.runtime.expert_pool import TIER_SSD_SENTINEL, TieredExpertPool

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch

try:
    from zeromoe.kernels.cuda_fused_ops import HAS_FUSED_TRITON
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False

__all__ = [
    "FourStreamGatedResidual",
    "HyperConnectionResidual",
    "MoERouter",
    "SharedExpertFFN",
    "TieredMoELayer",
]


def _next_stage_bucket(n_items: int, cap: int) -> int:
    b = 4
    while b < n_items and b < cap:
        b *= 2
    return min(b, cap)


_STATIC_STAGE_META_MLX: dict[tuple[int, int, int], tuple[Any, ...]] = {}


def _get_static_stage_meta_mlx(n_pad: int, k: int, n: int) -> tuple[Any, ...]:
    key = (n_pad, k, n)
    cached = _STATIC_STAGE_META_MLX.get(key)
    if cached is None:
        is_hot = mx.zeros((n_pad,), dtype=mx.uint32)
        slot_lut = mx.arange(n_pad, dtype=mx.uint32)
        hw13 = mx.zeros((1, 2 * n, k // 8), dtype=mx.uint32)
        hs13 = mx.zeros((1, 2 * n, k // 64), dtype=mx.float16)
        hz13 = mx.zeros((1, 2 * n, k // 64), dtype=mx.float16)
        hw2 = mx.zeros((1, k, n // 8), dtype=mx.uint32)
        hs2 = mx.zeros((1, k, n // 64), dtype=mx.float16)
        hz2 = mx.zeros((1, k, n // 64), dtype=mx.float16)
        mx.eval(is_hot, slot_lut, hw13, hs13, hz13, hw2, hs2, hz2)
        cached = (is_hot, slot_lut, hw13, hs13, hz13, hw2, hs2, hz2)
        _STATIC_STAGE_META_MLX[key] = cached
    return cached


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
        direct_arena_mx: Any = None,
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

        h_cap_l = pool.layer_hot_cap(layer_idx) if hasattr(pool, "layer_hot_cap") else pool.hot_cap
        w_cap_l = pool.layer_warm_cap(layer_idx) if hasattr(pool, "layer_warm_cap") else pool.warm_cap
        self.is_mode_a = (h_cap_l + w_cap_l) >= pool.num_experts
        self.expert_budget: int = 0
        self.spec_verify_active: bool = False
        self.resident_bonus: float = 0.25
        self.metal_bank: Metal2Plus2LayerBank | None = None
        self.cuda_bank: Cuda2Plus2LayerBank | None = None
        self._resident_mask_dev: Any = None
        self._prev_mlx_topk_ids: Any = None
        self._last_mlx_topk_ids: Any = None
        self._direct_arena_mx: Any = direct_arena_mx
        self._meta_ring_mx: Any = None
        self._cached_arena_enc_ver: int = -1
        self._cached_arena_enc_lut_mx: Any = None
        if backend == "mlx" and HAS_MLX and getattr(pool, "use_direct_arena", False):
            if self._direct_arena_mx is None:
                shared_ar = getattr(pool, "_mlx_direct_arena_array", None)
                if shared_ar is None:
                    shared_ar = mx.from_dlpack(pool.direct_arena_u32_view)
                    pool._mlx_direct_arena_array = shared_ar  # type: ignore[attr-defined]
                self._direct_arena_mx = shared_ar
            if getattr(pool, "arena_meta_u32_view", None) is not None:
                shared_mr = getattr(pool, "_mlx_arena_meta_array", None)
                if shared_mr is None:
                    shared_mr = mx.from_dlpack(pool.arena_meta_u32_view)
                    pool._mlx_arena_meta_array = shared_mr  # type: ignore[attr-defined]
                self._meta_ring_mx = shared_mr
        self.cuda_runner = cuda_runner
        if backend == "torch" and self.cuda_runner is None:
            self.cuda_runner = CudaTwoStreamMoERunner(device=device)
        self.has_folded_shared: bool = False
        self.folded_shared_expert_id: int = -1
        self.folded_shared_hot_slot: int = -1
        self._folded_eid_buf: Any = None
        self._folded_one_buf: Any = None

        self.sync_resident_device_bank()

    def can_fold_shared_expert(self) -> bool:
        """Return True when `shared_expert` matches `inter_dim` and is Group-64 INT4 quantized."""
        if self.backend != "torch" or self.shared_expert is None:
            return False
        if int(self.shared_expert.inter_dim) != int(self.inter_dim):
            return False
        if self.hidden_dim < 64 or (self.hidden_dim % 64) != 0 or self.inter_dim < 64 or (self.inter_dim % 64) != 0:
            return False
        w13_lin = getattr(self.shared_expert, "w13_lin", None)
        w2_lin = getattr(self.shared_expert, "w2_lin", None)
        if w13_lin is None or w2_lin is None:
            return False
        both_dev_q = bool(getattr(w13_lin, "is_quant", False) and getattr(w2_lin, "is_quant", False))
        both_pre_q = bool(
            getattr(w13_lin, "prepacked_int4", None) is not None
            and getattr(w2_lin, "prepacked_int4", None) is not None
        )
        return both_dev_q or both_pre_q

    def _extract_shared_int4_tensors(self, dev: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        assert self.shared_expert is not None
        w13_lin = self.shared_expert.w13_lin
        w2_lin = self.shared_expert.w2_lin
        if w13_lin.is_quant and w2_lin.is_quant:
            return (
                w13_lin.qw,
                w13_lin.scales,
                w13_lin.biases,
                w2_lin.qw,
                w2_lin.scales,
                w2_lin.biases,
            )
        p13 = w13_lin.prepacked_int4
        p2 = w2_lin.prepacked_int4
        assert p13 is not None and p2 is not None
        return (
            torch.as_tensor(p13.qweight.view(np.int32), device=dev, dtype=torch.int32).contiguous(),
            torch.as_tensor(p13.scales, device=dev, dtype=torch.float16).contiguous(),
            torch.as_tensor(p13.biases, device=dev, dtype=torch.float16).contiguous(),
            torch.as_tensor(p2.qweight.view(np.int32), device=dev, dtype=torch.int32).contiguous(),
            torch.as_tensor(p2.scales, device=dev, dtype=torch.float16).contiguous(),
            torch.as_tensor(p2.biases, device=dev, dtype=torch.float16).contiguous(),
        )

    def _append_folded_shared_slot(self, x: Any, topk_ids: Any, topk_weights: Any) -> tuple[Any, Any]:
        """Append virtual expert `num_experts` at `slot = top_k` with weight `sigmoid(gate_logit)` or `1.0`."""
        assert self.shared_expert is not None
        m_tok = int(x.shape[0])
        if (
            self._folded_eid_buf is None
            or self._folded_eid_buf.device != topk_ids.device
            or self._folded_eid_buf.dtype != topk_ids.dtype
        ):
            self._folded_eid_buf = torch.full(
                (16, 1), self.folded_shared_expert_id, device=topk_ids.device, dtype=topk_ids.dtype
            )
        eid_col = (
            self._folded_eid_buf[:m_tok]
            if m_tok <= 16
            else torch.full((m_tok, 1), self.folded_shared_expert_id, device=topk_ids.device, dtype=topk_ids.dtype)
        )
        sh_w = self.shared_expert.compute_gate_weight_torch(x)
        if sh_w is None:
            if (
                self._folded_one_buf is None
                or self._folded_one_buf.device != topk_weights.device
                or self._folded_one_buf.dtype != topk_weights.dtype
            ):
                self._folded_one_buf = torch.ones((16, 1), device=topk_weights.device, dtype=topk_weights.dtype)
            w_col = (
                self._folded_one_buf[:m_tok]
                if m_tok <= 16
                else torch.ones((m_tok, 1), device=topk_weights.device, dtype=topk_weights.dtype)
            )
        else:
            w_col = sh_w.to(topk_weights.dtype)
        return torch.cat([topk_ids, eid_col], dim=1), torch.cat([topk_weights, w_col], dim=1)

    def sync_resident_device_bank(self) -> None:
        """Upload or refresh resident `Tier 0 (4-bit)` + `Tier 1 (2-bit)` layer banks from `TieredExpertPool`."""
        tmap_np = self.pool.tier_map[self.layer_idx]
        hot_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        h_cap_l = self.pool.layer_hot_cap(self.layer_idx) if hasattr(self.pool, "layer_hot_cap") else self.pool.hot_cap
        w_cap_l = (
            self.pool.layer_warm_cap(self.layer_idx) if hasattr(self.pool, "layer_warm_cap") else self.pool.warm_cap
        )
        for s in range(h_cap_l):
            he = self.pool.hot_bank[self.layer_idx][s]
            assert he is not None
            hot_items.append((he.w13_q4, he.w13_scale, he.w13_zero, he.w2_q4, he.w2_scale, he.w2_zero))

        cold_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        lo_items: list[tuple[np.ndarray, np.ndarray]] = []
        mid_items: list[tuple[np.ndarray, np.ndarray]] = []
        eff_hi_only = bool(getattr(self.pool, "_eff_hi_only", self.pool.manifest.hi_only))
        is_v2 = bool(getattr(self.pool, "is_v2", False))
        v2_prof = str(getattr(self.pool, "profile", self.pool.manifest.profile))
        is_nested = self.pool.policy in ("nested-4bit", "strict-int4") and not eff_hi_only
        has_warm_mid = (
            is_v2
            and (not eff_hi_only)
            and hasattr(self.pool, "warm_mid_bank")
            and w_cap_l > 0
            and self.pool.warm_mid_bank[self.layer_idx][0] is not None
        )
        for u in range(w_cap_l):
            ce = self.pool.warm_bank[self.layer_idx][u]
            assert ce is not None
            cold_items.append((ce.w13_q_hi, ce.w13_scale, ce.w13_zero, ce.w2_q_hi, ce.w2_scale, ce.w2_zero))
            if is_nested:
                le = self.pool.warm_lo_bank[self.layer_idx][u]
                assert le is not None
                lo_items.append((le.w13_q_lo, le.w2_q_lo))
            if has_warm_mid:
                me = self.pool.warm_mid_bank[self.layer_idx][u]
                assert me is not None
                mid_items.append((me.w13_q_bit1, me.w2_q_bit1))

        outlier_tbl = (
            self.pool.get_layer_outlier_tables(self.layer_idx)
            if is_v2 and hasattr(self.pool, "get_layer_outlier_tables")
            else None
        )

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

            lo_slot_map_mx = (
                mx.array(np.where(tmap_np <= -2, -(tmap_np + 2), -1).astype(np.int32), dtype=mx.int32)
                if lo_items
                else None
            )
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
                has_nested_lo=bool(lo_items),
                cold_lo_w13=_mx_stk(lo_items, 0, (2 * n, k // 16), mx.uint32) if lo_items else None,
                cold_lo_w2=_mx_stk(lo_items, 1, (k, n // 16), mx.uint32) if lo_items else None,
                lo_slot_map=lo_slot_map_mx,
                is_v2=is_v2,
                v2_profile=v2_prof,
                cold_mid_w13=_mx_stk(mid_items, 0, (2 * n, k // 32), mx.uint32) if mid_items else None,
                cold_mid_w2=_mx_stk(mid_items, 1, (k, n // 32), mx.uint32) if mid_items else None,
                out13_idx=mx.array(outlier_tbl[0]) if outlier_tbl is not None else None,
                out13_w=mx.array(outlier_tbl[1]) if outlier_tbl is not None else None,
                out13_cnt=mx.array(outlier_tbl[2]) if outlier_tbl is not None else None,
                out2_idx=mx.array(outlier_tbl[3]) if outlier_tbl is not None else None,
                out2_w=mx.array(outlier_tbl[4]) if outlier_tbl is not None else None,
                out2_cnt=mx.array(outlier_tbl[5]) if outlier_tbl is not None else None,
            )
            eval_list = [bank.is_hot_lut, bank.slot_lut, bank.hot_w13, bank.cold_w13, bank.hot_w2, bank.cold_w2]
            if bank.lo_slot_map is not None and bank.cold_lo_w13 is not None and bank.cold_lo_w2 is not None:
                eval_list.extend([bank.lo_slot_map, bank.cold_lo_w13, bank.cold_lo_w2])
            mx.eval(*eval_list)
            self.metal_bank = bank
            self.is_mode_a = bool(np.all(tmap_np != TIER_SSD_SENTINEL))
            self._resident_mask_dev = mx.array(tmap_np != TIER_SSD_SENTINEL)
            return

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

        fold_shared = self.can_fold_shared_expert()
        if fold_shared:
            v_hot_slot = len(hot_items)
            eff_tmap_np = np.empty((self.num_experts + 1,), dtype=np.int32)
            eff_tmap_np[: self.num_experts] = tmap_np
            eff_tmap_np[self.num_experts] = v_hot_slot
            expected_hot_count = len(hot_items) + 1
            self.has_folded_shared = True
            self.folded_shared_expert_id = self.num_experts
            self.folded_shared_hot_slot = v_hot_slot
        else:
            eff_tmap_np = tmap_np
            expected_hot_count = max(1, len(hot_items))
            self.has_folded_shared = False
            self.folded_shared_expert_id = -1
            self.folded_shared_hot_slot = -1

        if (
            self.cuda_bank is not None
            and self.cuda_bank.tier_map.shape == eff_tmap_np.shape
            and self.cuda_bank.hot_w13.shape[0] == expected_hot_count
            and self.cuda_bank.cold_w13.shape[0] == max(1, len(cold_items))
            and self.cuda_bank.has_nested_lo == bool(lo_items)
        ):
            self.cuda_bank.tier_map.copy_(torch.as_tensor(eff_tmap_np, dtype=torch.int32))
            if hot_items:
                n_h = len(hot_items)
                self.cuda_bank.hot_w13[:n_h].copy_(_th_stk(hot_items, 0, (2 * n, k // 8), torch.int32))
                self.cuda_bank.hot_s13[:n_h].copy_(_th_stk(hot_items, 1, (2 * n, k // 64), torch.float16))
                self.cuda_bank.hot_z13[:n_h].copy_(_th_stk(hot_items, 2, (2 * n, k // 64), torch.float16))
                self.cuda_bank.hot_w2[:n_h].copy_(_th_stk(hot_items, 3, (k, n // 8), torch.int32))
                self.cuda_bank.hot_s2[:n_h].copy_(_th_stk(hot_items, 4, (k, n // 64), torch.float16))
                self.cuda_bank.hot_z2[:n_h].copy_(_th_stk(hot_items, 5, (k, n // 64), torch.float16))
        else:
            # In Profile N (`is_nested`), ALL Hi-2.5b planes stay in fast HBM (`uva=False`) while ONLY Lo-2.0b
            # refinement planes (`0.75 MiB`/expert) live in pinned host UVA (`uva=self.use_cuda_uva_for_warm`)!
            hi_uva = self.use_cuda_uva_for_warm and (not is_nested)
            lo_uva = self.use_cuda_uva_for_warm
            hw13 = _th_stk(hot_items, 0, (2 * n, k // 8), torch.int32)
            hs13 = _th_stk(hot_items, 1, (2 * n, k // 64), torch.float16)
            hz13 = _th_stk(hot_items, 2, (2 * n, k // 64), torch.float16)
            hw2 = _th_stk(hot_items, 3, (k, n // 8), torch.int32)
            hs2 = _th_stk(hot_items, 4, (k, n // 64), torch.float16)
            hz2 = _th_stk(hot_items, 5, (k, n // 64), torch.float16)
            if fold_shared:
                sw13_q, sw13_s, sw13_z, sw2_q, sw2_s, sw2_z = self._extract_shared_int4_tensors(dev)
                if hot_items:
                    hw13 = torch.cat([hw13, sw13_q.unsqueeze(0)], dim=0).contiguous()
                    hs13 = torch.cat([hs13, sw13_s.unsqueeze(0)], dim=0).contiguous()
                    hz13 = torch.cat([hz13, sw13_z.unsqueeze(0)], dim=0).contiguous()
                    hw2 = torch.cat([hw2, sw2_q.unsqueeze(0)], dim=0).contiguous()
                    hs2 = torch.cat([hs2, sw2_s.unsqueeze(0)], dim=0).contiguous()
                    hz2 = torch.cat([hz2, sw2_z.unsqueeze(0)], dim=0).contiguous()
                else:
                    hw13 = sw13_q.unsqueeze(0).contiguous()
                    hs13 = sw13_s.unsqueeze(0).contiguous()
                    hz13 = sw13_z.unsqueeze(0).contiguous()
                    hw2 = sw2_q.unsqueeze(0).contiguous()
                    hs2 = sw2_s.unsqueeze(0).contiguous()
                    hz2 = sw2_z.unsqueeze(0).contiguous()
            self.cuda_bank = Cuda2Plus2LayerBank(
                tier_map=torch.as_tensor(eff_tmap_np, device=dev, dtype=torch.int32),
                hot_w13=hw13,
                hot_s13=hs13,
                hot_z13=hz13,
                hot_w2=hw2,
                hot_s2=hs2,
                hot_z2=hz2,
                cold_w13=_th_stk(cold_items, 0, (2 * n, k // 16), torch.int32, uva=hi_uva),
                cold_s13=_th_stk(cold_items, 1, (2 * n, k // 64), torch.float16, uva=hi_uva),
                cold_z13=_th_stk(cold_items, 2, (2 * n, k // 64), torch.float16, uva=hi_uva),
                cold_w2=_th_stk(cold_items, 3, (k, n // 16), torch.int32, uva=hi_uva),
                cold_s2=_th_stk(cold_items, 4, (k, n // 64), torch.float16, uva=hi_uva),
                cold_z2=_th_stk(cold_items, 5, (k, n // 64), torch.float16, uva=hi_uva),
                hidden_dim=k,
                inter_dim=n,
                has_hot=bool(hot_items) or fold_shared,
                has_cold=bool(cold_items),
                has_nested_lo=bool(lo_items),
                cold_lo_w13=_th_stk(lo_items, 0, (2 * n, k // 16), torch.int32, uva=lo_uva) if lo_items else None,
                cold_lo_w2=_th_stk(lo_items, 1, (k, n // 16), torch.int32, uva=lo_uva) if lo_items else None,
                is_v2=is_v2,
                v2_profile=v2_prof,
                cold_mid_w13=_th_stk(mid_items, 0, (2 * n, k // 32), torch.int32, uva=hi_uva) if mid_items else None,
                cold_mid_w2=_th_stk(mid_items, 1, (k, n // 32), torch.int32, uva=hi_uva) if mid_items else None,
                out13_idx=torch.as_tensor(outlier_tbl[0], device=dev, dtype=torch.int32)
                if outlier_tbl is not None
                else None,
                out13_w=torch.as_tensor(outlier_tbl[1], device=dev, dtype=torch.float16)
                if outlier_tbl is not None
                else None,
                out13_cnt=torch.as_tensor(outlier_tbl[2], device=dev, dtype=torch.int32)
                if outlier_tbl is not None
                else None,
                out2_idx=torch.as_tensor(outlier_tbl[3], device=dev, dtype=torch.int32)
                if outlier_tbl is not None
                else None,
                out2_w=torch.as_tensor(outlier_tbl[4], device=dev, dtype=torch.float16)
                if outlier_tbl is not None
                else None,
                out2_cnt=torch.as_tensor(outlier_tbl[5], device=dev, dtype=torch.int32)
                if outlier_tbl is not None
                else None,
            )
        self.is_mode_a = bool(np.all(tmap_np != TIER_SSD_SENTINEL))
        self._resident_mask_dev = torch.as_tensor(tmap_np != TIER_SSD_SENTINEL, device=dev, dtype=torch.bool)

    def apply_warm_slot_updates(self, swapped_slots: list[tuple[int, UnpackedHiExpert]]) -> None:
        """In-place update of promoted `Tier 1 Warm-2bit` slots."""
        if not swapped_slots:
            return
        tmap_np = self.pool.tier_map[self.layer_idx]
        if self.backend == "mlx":
            assert self.metal_bank is not None
            for w_slot, ce in swapped_slots:
                self.metal_bank.cold_w13[w_slot] = mx.array(ce.w13_q_hi)
                self.metal_bank.cold_s13[w_slot] = mx.array(ce.w13_scale)
                self.metal_bank.cold_z13[w_slot] = mx.array(ce.w13_zero)
                self.metal_bank.cold_w2[w_slot] = mx.array(ce.w2_q_hi)
                self.metal_bank.cold_s2[w_slot] = mx.array(ce.w2_scale)
                self.metal_bank.cold_z2[w_slot] = mx.array(ce.w2_zero)
            is_hot_lut = (tmap_np >= 0).astype(np.uint32)
            slot_lut = np.where(tmap_np >= 0, tmap_np, np.where(tmap_np <= -2, -(tmap_np + 2), 0)).astype(np.uint32)
            self.metal_bank.is_hot_lut = mx.array(is_hot_lut)
            self.metal_bank.slot_lut = mx.array(slot_lut)
            self._resident_mask_dev = mx.array(tmap_np != TIER_SSD_SENTINEL)
            mx.eval(
                self.metal_bank.cold_w13,
                self.metal_bank.cold_s13,
                self.metal_bank.cold_z13,
                self.metal_bank.cold_w2,
                self.metal_bank.cold_s2,
                self.metal_bank.cold_z2,
                self.metal_bank.is_hot_lut,
                self.metal_bank.slot_lut,
                self._resident_mask_dev,
            )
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
        self.cuda_bank.tier_map[: self.num_experts].copy_(torch.as_tensor(tmap_np, device=dev, dtype=torch.int32))
        new_mask = torch.as_tensor(tmap_np != TIER_SSD_SENTINEL, device=dev, dtype=torch.bool)
        if self._resident_mask_dev is not None and self._resident_mask_dev.shape == new_mask.shape:
            self._resident_mask_dev.copy_(new_mask)
        else:
            self._resident_mask_dev = new_mask

    def apply_hot_warm_swaps(
        self,
        deltas: list[tuple[int, UnpackedHot4Expert, int | None, UnpackedHiExpert | None]],
        *,
        already_synced: bool = False,
    ) -> None:
        """Patch swapped Hot-4bit / Warm-2bit slots in-place without reallocating VRAM or breaking CUDAGraphs."""
        if not deltas:
            return
        tmap_np = self.pool.tier_map[self.layer_idx]
        if self.backend == "mlx":
            assert self.metal_bank is not None
            for hot_slot, he, w_slot, ce in deltas:
                self.metal_bank.hot_w13[hot_slot] = mx.array(he.w13_q4)
                self.metal_bank.hot_s13[hot_slot] = mx.array(he.w13_scale)
                self.metal_bank.hot_z13[hot_slot] = mx.array(he.w13_zero)
                self.metal_bank.hot_w2[hot_slot] = mx.array(he.w2_q4)
                self.metal_bank.hot_s2[hot_slot] = mx.array(he.w2_scale)
                self.metal_bank.hot_z2[hot_slot] = mx.array(he.w2_zero)
                if w_slot is not None and ce is not None:
                    self.metal_bank.cold_w13[w_slot] = mx.array(ce.w13_q_hi)
                    self.metal_bank.cold_s13[w_slot] = mx.array(ce.w13_scale)
                    self.metal_bank.cold_z13[w_slot] = mx.array(ce.w13_zero)
                    self.metal_bank.cold_w2[w_slot] = mx.array(ce.w2_q_hi)
                    self.metal_bank.cold_s2[w_slot] = mx.array(ce.w2_scale)
                    self.metal_bank.cold_z2[w_slot] = mx.array(ce.w2_zero)
            is_hot_lut = (tmap_np >= 0).astype(np.uint32)
            slot_lut = np.where(tmap_np >= 0, tmap_np, np.where(tmap_np <= -2, -(tmap_np + 2), 0)).astype(np.uint32)
            self.metal_bank.is_hot_lut[:] = mx.array(is_hot_lut)
            self.metal_bank.slot_lut[:] = mx.array(slot_lut)
            if self._resident_mask_dev is not None:
                self._resident_mask_dev[:] = mx.array(tmap_np != TIER_SSD_SENTINEL)
            else:
                self._resident_mask_dev = mx.array(tmap_np != TIER_SSD_SENTINEL)
            mx.eval(
                self.metal_bank.hot_w13,
                self.metal_bank.hot_s13,
                self.metal_bank.hot_z13,
                self.metal_bank.hot_w2,
                self.metal_bank.hot_s2,
                self.metal_bank.hot_z2,
                self.metal_bank.cold_w13,
                self.metal_bank.cold_s13,
                self.metal_bank.cold_z13,
                self.metal_bank.cold_w2,
                self.metal_bank.cold_s2,
                self.metal_bank.cold_z2,
                self.metal_bank.is_hot_lut,
                self.metal_bank.slot_lut,
                self._resident_mask_dev,
            )
            return
        assert self.cuda_bank is not None
        dev = self.device
        has_uva_cold_write = any(w_slot is not None and ce is not None for _, _, w_slot, ce in deltas) and hasattr(
            self.cuda_bank.cold_w13, "_zmoe_host"
        )
        if has_uva_cold_write and str(dev).startswith("cuda") and torch.cuda.is_available():
            if not already_synced:
                torch.cuda.current_stream(dev).synchronize()
            if self.cuda_runner is not None and self.cuda_runner.cold_stream is not None:
                self.cuda_runner.cold_stream.synchronize()
        for hot_slot, he, w_slot, ce in deltas:
            self.cuda_bank.hot_w13[hot_slot].copy_(torch.from_numpy(he.w13_q4.view(np.int32)), non_blocking=True)
            self.cuda_bank.hot_s13[hot_slot].copy_(torch.from_numpy(he.w13_scale), non_blocking=True)
            self.cuda_bank.hot_z13[hot_slot].copy_(torch.from_numpy(he.w13_zero), non_blocking=True)
            self.cuda_bank.hot_w2[hot_slot].copy_(torch.from_numpy(he.w2_q4.view(np.int32)), non_blocking=True)
            self.cuda_bank.hot_s2[hot_slot].copy_(torch.from_numpy(he.w2_scale), non_blocking=True)
            self.cuda_bank.hot_z2[hot_slot].copy_(torch.from_numpy(he.w2_zero), non_blocking=True)
            if w_slot is not None and ce is not None:
                c_w13 = getattr(self.cuda_bank.cold_w13, "_zmoe_host", self.cuda_bank.cold_w13)
                c_s13 = getattr(self.cuda_bank.cold_s13, "_zmoe_host", self.cuda_bank.cold_s13)
                c_z13 = getattr(self.cuda_bank.cold_z13, "_zmoe_host", self.cuda_bank.cold_z13)
                c_w2 = getattr(self.cuda_bank.cold_w2, "_zmoe_host", self.cuda_bank.cold_w2)
                c_s2 = getattr(self.cuda_bank.cold_s2, "_zmoe_host", self.cuda_bank.cold_s2)
                c_z2 = getattr(self.cuda_bank.cold_z2, "_zmoe_host", self.cuda_bank.cold_z2)
                c_w13[w_slot].copy_(torch.from_numpy(ce.w13_q_hi.view(np.int32)))
                c_s13[w_slot].copy_(torch.from_numpy(ce.w13_scale))
                c_z13[w_slot].copy_(torch.from_numpy(ce.w13_zero))
                c_w2[w_slot].copy_(torch.from_numpy(ce.w2_q_hi.view(np.int32)))
                c_s2[w_slot].copy_(torch.from_numpy(ce.w2_scale))
                c_z2[w_slot].copy_(torch.from_numpy(ce.w2_zero))
        self.cuda_bank.tier_map[: self.num_experts].copy_(torch.as_tensor(tmap_np, device=dev, dtype=torch.int32))
        if self.cuda_bank.cache_map is not None:
            self.cuda_bank.cache_map.fill_(-1)
        new_mask = torch.as_tensor(tmap_np != TIER_SSD_SENTINEL, device=dev, dtype=torch.bool)
        if self._resident_mask_dev is not None and self._resident_mask_dev.shape == new_mask.shape:
            self._resident_mask_dev.copy_(new_mask)
        else:
            self._resident_mask_dev = new_mask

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
        stage_override: tuple[Any, ...] | None = None,
        precomputed_shared_out: Any | None = None,
    ) -> Any:
        use_cache_route = (not self.is_mode_a) and (self.pool.policy == "turbo")
        topk_ids, topk_weights = self.router(
            x,
            resident_mask=self._resident_mask_dev if use_cache_route else None,
        )

        is_rss_draft = self.router.draft_mask is not None
        if (
            self.expert_budget > 0
            and self.spec_verify_active
            and (not is_rss_draft)
            and self.backend == "torch"
            and int(x.shape[0]) >= 2
            and int(x.shape[0]) <= 16
        ):
            from zeromoe.speculate.expert_budget import apply_expert_budget_torch

            res_mask = (self.cuda_bank.tier_map[: self.num_experts] >= 0) if self.cuda_bank is not None else None
            topk_ids, topk_weights = apply_expert_budget_torch(
                topk_ids,
                topk_weights,
                self.num_experts,
                self.expert_budget,
                resident_mask=res_mask,
                resident_bonus=self.resident_bonus,
            )
        if (
            self.is_mode_a
            and (not is_rss_draft)
            and self.pool.hot_cap > 0
            and self.pool.warm_cap > 0
        ):
            if int(x.shape[0]) > 16:
                eids_list = (
                    np.array(topk_ids, dtype=np.int32).reshape(-1).tolist()
                    if self.backend == "mlx"
                    else topk_ids.detach().cpu().numpy().reshape(-1).tolist()
                )
                self.pool.lfu.record_layer(self.layer_idx, eids_list)
            elif self.backend == "mlx":
                self._prev_mlx_topk_ids = self._last_mlx_topk_ids
                self._last_mlx_topk_ids = topk_ids
        folded_active = False
        if self.is_mode_a or is_rss_draft:
            if self.backend == "mlx":
                assert self.metal_bank is not None
                sh_raw: Any = None
                sh_gate: Any = None
                if precomputed_shared_out is not None:
                    sh_raw = precomputed_shared_out
                elif self.shared_expert is not None:
                    sh_raw, sh_gate = self.shared_expert.forward_ungated_with_logit(x)
                return metal_moe_2plus2_forward(
                    x,
                    topk_ids,
                    topk_weights,
                    self.metal_bank,
                    shared_out=sh_raw,
                    shared_gate_logit=sh_gate,
                )
            else:
                assert self.cuda_bank is not None and self.cuda_runner is not None
                skip_cold = is_rss_draft and self.use_cuda_uva_for_warm
                eff_ids, eff_weights = topk_ids, topk_weights
                if self.has_folded_shared and precomputed_shared_out is None:
                    eff_ids, eff_weights = self._append_folded_shared_slot(x, topk_ids, topk_weights)
                    folded_active = True
                routed_out = self.cuda_runner.forward(
                    x,
                    eff_ids,
                    eff_weights,
                    self.cuda_bank,
                    skip_cold=skip_cold,
                    stage_override=stage_override,
                )
        elif self.backend == "mlx" and self._direct_arena_mx is not None:
            return self._forward_mode_b_mlx_direct_arena(
                x,
                topk_ids,
                topk_weights,
                next_pred_ids_dev=next_pred_ids_dev,
                next_layer_idx=next_layer_idx,
                precomputed_shared_out=precomputed_shared_out,
            )
        else:
            routed_out = self._forward_mode_b_with_nvme_stage(
                x,
                topk_ids,
                topk_weights,
                next_pred_ids_dev=next_pred_ids_dev,
                next_layer_idx=next_layer_idx,
            )

        if precomputed_shared_out is not None:
            routed_out = routed_out + precomputed_shared_out
        elif (not folded_active) and self.shared_expert is not None:
            if HAS_FUSED_TRITON and self.backend == "torch" and x.is_cuda:
                routed_out = self.shared_expert.forward_and_add_cuda(x, routed_out)
            else:
                routed_out = routed_out + self.shared_expert(x)
        return routed_out

    def forward_slots(
        self,
        x: Any,
        *,
        stage_override: tuple[Any, ...] | None = None,
        precomputed_shared_out: Any | None = None,
        return_gate_logit: bool = False,
    ) -> Any:
        """Mode A PyTorch/CUDA fast path returning unreduced `slot_out [M * eff_top_k, H]` + shared expert output.

        Lets `cuda_graph.py` fuse fixed-order `eff_top_k` slot summation + gated SharedExpert directly into
        `triton_slot_sum_hc_apply` (4-stream) or `triton_slot_sum_residual_add_rmsnorm` (1-stream) with `0` atomics.
        """
        assert self.backend == "torch" and self.cuda_bank is not None and self.cuda_runner is not None
        topk_ids, topk_weights = self.router(x)
        is_rss_draft = self.router.draft_mask is not None
        if (
            self.expert_budget > 0
            and self.spec_verify_active
            and (not is_rss_draft)
            and 2 <= int(x.shape[0]) <= 16
        ):
            from zeromoe.speculate.expert_budget import apply_expert_budget_torch

            res_mask = self.cuda_bank.tier_map[: self.num_experts] >= 0
            topk_ids, topk_weights = apply_expert_budget_torch(
                topk_ids,
                topk_weights,
                self.num_experts,
                self.expert_budget,
                resident_mask=res_mask,
                resident_bonus=self.resident_bonus,
            )
        skip_cold = is_rss_draft and self.use_cuda_uva_for_warm
        eff_ids, eff_weights = topk_ids, topk_weights
        folded_active = False
        if self.has_folded_shared and precomputed_shared_out is None:
            eff_ids, eff_weights = self._append_folded_shared_slot(x, topk_ids, topk_weights)
            folded_active = True
        slot_out = self.cuda_runner.forward(
            x,
            eff_ids,
            eff_weights,
            self.cuda_bank,
            skip_cold=skip_cold,
            stage_override=stage_override,
            return_slots=True,
        )
        if precomputed_shared_out is not None:
            return (slot_out, precomputed_shared_out, None) if return_gate_logit else (slot_out, precomputed_shared_out)
        if folded_active or self.shared_expert is None:
            return (slot_out, None, None) if return_gate_logit else (slot_out, None)
        if return_gate_logit:
            sh_raw, sh_gate = self.shared_expert.forward_ungated_with_logit(x)
            return slot_out, sh_raw, sh_gate
        return slot_out, self.shared_expert(x)

    def _forward_mode_b_mlx_direct_arena(
        self,
        x: Any,
        topk_ids: Any,
        topk_weights: Any,
        *,
        next_pred_ids_dev: Any | None = None,
        next_layer_idx: int | None = None,
        precomputed_shared_out: Any | None = None,
    ) -> Any:
        """Zero-copy Apple Metal Mode B: zero-eval 100%-resident GPU fast path + shared-ring miss path."""
        assert self.metal_bank is not None and self._direct_arena_mx is not None
        stride_u32 = self.pool.direct_arena_stride_u32
        m_tok = int(x.shape[0])

        sh_raw: Any = None
        sh_gate: Any = None
        if precomputed_shared_out is not None:
            sh_raw = precomputed_shared_out
        elif self.shared_expert is not None:
            sh_raw, sh_gate = self.shared_expert.forward_ungated_with_logit(x)

        if self.pool.layer_is_fully_arena_resident(self.layer_idx):
            ver = self.pool._direct_layer_ver[self.layer_idx]
            if self._cached_arena_enc_lut_mx is None or self._cached_arena_enc_ver != ver:
                self._cached_arena_enc_lut_mx = mx.array(
                    self.pool.get_direct_arena_enc_lut(self.layer_idx),
                    dtype=mx.int32,
                )
                self._cached_arena_enc_ver = ver
            self.pool._direct_active_slots = self.pool.get_layer_direct_slots(self.layer_idx)
            if (
                next_pred_ids_dev is not None
                and next_layer_idx is not None
                and not self.pool.layer_is_fully_arena_resident(next_layer_idx)
            ):
                mx.eval(next_pred_ids_dev)
                pred_eids = np.array(next_pred_ids_dev, dtype=np.int32).reshape(-1).tolist()
                self.pool.submit_direct_prefetch(next_layer_idx, pred_eids)
            clipped_ids = mx.clip(topk_ids, 0, self.num_experts - 1)
            enc_ids_mx = mx.where(topk_ids >= 0, self._cached_arena_enc_lut_mx[clipped_ids], -1)
            return metal_moe_2plus2_arena_forward(
                x,
                enc_ids_mx,
                topk_weights,
                self.metal_bank,
                self._direct_arena_mx,
                stride_u32,
                shared_out=sh_raw,
                shared_gate_logit=sh_gate,
            )

        if next_pred_ids_dev is not None and next_layer_idx is not None:
            mx.eval(topk_ids, topk_weights, next_pred_ids_dev)
            pred_eids = np.array(next_pred_ids_dev, dtype=np.int32).reshape(-1).tolist()
        else:
            mx.eval(topk_ids, topk_weights)
            pred_eids = None
        if sh_raw is not None:
            mx.async_eval(sh_raw)
        ids_np = np.array(topk_ids, dtype=np.int32)
        w_np = np.array(topk_weights, dtype=np.float32)
        enc_ids_np, res_w_np = self.pool.resolve_step_experts_direct_arena(
            self.layer_idx,
            ids_np,
            w_np,
            is_prefill=(m_tok > 16),
        )
        if pred_eids is not None and next_layer_idx is not None:
            self.pool.submit_direct_prefetch(next_layer_idx, pred_eids)
        if m_tok <= 512:
            return metal_moe_2plus2_arena_forward(
                x,
                enc_ids_np,
                res_w_np,
                self.metal_bank,
                self._direct_arena_mx,
                stride_u32,
                meta_ring=self.pool.arena_meta_ring,
                meta_ring_mx=self._meta_ring_mx,
                layer_idx=self.layer_idx,
                shared_out=sh_raw,
                shared_gate_logit=sh_gate,
            )
        parts = [
            metal_moe_2plus2_arena_forward(
                x[s : s + 512],
                enc_ids_np[s : s + 512],
                res_w_np[s : s + 512],
                self.metal_bank,
                self._direct_arena_mx,
                stride_u32,
                shared_out=sh_raw[s : s + 512] if sh_raw is not None else None,
                shared_gate_logit=sh_gate[s : s + 512] if sh_gate is not None else None,
            )
            for s in range(0, m_tok, 512)
        ]
        return mx.concatenate(parts, axis=0)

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
        m_tok = int(x.shape[0])
        max_chunk = max(1, self.pool.stage_cap // max(1, int(topk_ids.shape[1])))
        if m_tok > max_chunk:
            parts = [
                self._forward_mode_b_with_nvme_stage(
                    x[s : s + max_chunk],
                    topk_ids[s : s + max_chunk],
                    topk_weights[s : s + max_chunk],
                    next_pred_ids_dev=next_pred_ids_dev if s == 0 else None,
                    next_layer_idx=next_layer_idx if s == 0 else None,
                )
                for s in range(0, m_tok, max_chunk)
            ]
            return mx.concatenate(parts, axis=0) if self.backend == "mlx" else torch.cat(parts, dim=0)
        if self.backend == "mlx":
            if next_pred_ids_dev is not None and next_layer_idx is not None:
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

        if self.pool.stage_packer is not None and self.pool.policy != "strict-int4":
            res_ids, res_w, staged_eids = self.pool.resolve_step_experts_packed(self.layer_idx, ids_np, w_np)
            tmap_np = self.pool.tier_map[self.layer_idx]
            is_ssd_lut = tmap_np == TIER_SSD_SENTINEL
            stage_lut = np.full((self.num_experts,), -1, dtype=np.int32)
            if staged_eids:
                stage_lut[np.asarray(staged_eids, dtype=np.int32)] = np.arange(len(staged_eids), dtype=np.int32)

            valid = res_ids >= 0
            clipped = np.clip(res_ids, 0, self.num_experts - 1)
            ssd_mask = valid & is_ssd_lut[clipped]
            resident_ids = np.where(ssd_mask, -1, res_ids)
            stage_local_ids = np.where(ssd_mask, stage_lut[clipped], -1)

            k, n = self.hidden_dim, self.inter_dim
            if self.backend == "mlx":
                assert self.metal_bank is not None
                out = mx.zeros_like(x)
                w_mx = mx.array(res_w.astype(np.float16))
                if np.any(resident_ids >= 0):
                    out = out + metal_moe_2plus2_forward(x, mx.array(resident_ids), w_mx, self.metal_bank)
                if staged_eids:
                    n_pad = _next_stage_bucket(len(staged_eids), self.pool.stage_cap)
                    is_hot_m, slot_m, hw13, hs13, hz13, hw2, hs2, hz2 = _get_static_stage_meta_mlx(n_pad, k, n)
                    assert (
                        self.pool.stage_w13_q is not None
                        and self.pool.stage_w13_s is not None
                        and self.pool.stage_w13_z is not None
                        and self.pool.stage_w2_q is not None
                        and self.pool.stage_w2_s is not None
                        and self.pool.stage_w2_z is not None
                    )
                    stage_bank = Metal2Plus2LayerBank(
                        is_hot_lut=is_hot_m,
                        slot_lut=slot_m,
                        hot_w13=hw13,
                        hot_s13=hs13,
                        hot_z13=hz13,
                        hot_w2=hw2,
                        hot_s2=hs2,
                        hot_z2=hz2,
                        cold_w13=mx.array(self.pool.stage_w13_q[:n_pad]),
                        cold_s13=mx.array(self.pool.stage_w13_s[:n_pad]),
                        cold_z13=mx.array(self.pool.stage_w13_z[:n_pad]),
                        cold_w2=mx.array(self.pool.stage_w2_q[:n_pad]),
                        cold_s2=mx.array(self.pool.stage_w2_s[:n_pad]),
                        cold_z2=mx.array(self.pool.stage_w2_z[:n_pad]),
                        hidden_dim=k,
                        inter_dim=n,
                    )
                    self._attach_v2_staged_meta(stage_bank, staged_eids, is_mlx=True)
                    out = out + metal_moe_2plus2_forward(x, mx.array(stage_local_ids), w_mx, stage_bank)
                return out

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
                n_st = len(staged_eids)
                assert (
                    self.pool.stage_w13_q is not None
                    and self.pool.stage_w13_s is not None
                    and self.pool.stage_w13_z is not None
                    and self.pool.stage_w2_q is not None
                    and self.pool.stage_w2_s is not None
                    and self.pool.stage_w2_z is not None
                )
                s_tmap = -(np.arange(n_st, dtype=np.int32) + 2)
                dummy_h13 = torch.empty((1, 2 * n, k // 8), device=dev, dtype=torch.int32)
                dummy_hs13 = torch.empty((1, 2 * n, k // 64), device=dev, dtype=torch.float16)
                dummy_h2 = torch.empty((1, k, n // 8), device=dev, dtype=torch.int32)
                dummy_hs2 = torch.empty((1, k, n // 64), device=dev, dtype=torch.float16)
                stage_cbank = Cuda2Plus2LayerBank(
                    tier_map=torch.as_tensor(s_tmap, device=dev, dtype=torch.int32),
                    hot_w13=dummy_h13,
                    hot_s13=dummy_hs13,
                    hot_z13=dummy_hs13,
                    hot_w2=dummy_h2,
                    hot_s2=dummy_hs2,
                    hot_z2=dummy_hs2,
                    cold_w13=torch.as_tensor(
                        self.pool.stage_w13_q[:n_st].view(np.int32), device=dev, dtype=torch.int32
                    ),
                    cold_s13=torch.as_tensor(self.pool.stage_w13_s[:n_st], device=dev, dtype=torch.float16),
                    cold_z13=torch.as_tensor(self.pool.stage_w13_z[:n_st], device=dev, dtype=torch.float16),
                    cold_w2=torch.as_tensor(self.pool.stage_w2_q[:n_st].view(np.int32), device=dev, dtype=torch.int32),
                    cold_s2=torch.as_tensor(self.pool.stage_w2_s[:n_st], device=dev, dtype=torch.float16),
                    cold_z2=torch.as_tensor(self.pool.stage_w2_z[:n_st], device=dev, dtype=torch.float16),
                    hidden_dim=k,
                    inter_dim=n,
                    has_hot=False,
                    has_cold=True,
                )
                self._attach_v2_staged_meta(stage_cbank, staged_eids, is_mlx=False)
                out = out + self.cuda_runner.forward(
                    x,
                    torch.as_tensor(stage_local_ids, device=dev, dtype=torch.int32),
                    w_th,
                    stage_cbank,
                )
            return out

        res_ids, res_w, staged = self.pool.resolve_step_experts(self.layer_idx, ids_np, w_np)
        tmap_np = self.pool.tier_map[self.layer_idx]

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
                self._attach_v2_staged_meta(stage_bank, staged_eids, is_mlx=True)
                out = out + metal_moe_2plus2_forward(
                    x,
                    mx.array(stage_local_ids),
                    mx.array(res_w.astype(np.float16)),
                    stage_bank,
                )
            return out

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
            self._attach_v2_staged_meta(stage_cbank, staged_eids, is_mlx=False)
            out = out + self.cuda_runner.forward(
                x,
                torch.as_tensor(stage_local_ids, device=dev, dtype=torch.int32),
                w_th,
                stage_cbank,
            )
        return out

    def _attach_v2_staged_meta(self, bank: Any, staged_eids: list[int], *, is_mlx: bool) -> None:
        if not getattr(self.pool, "is_v2", False) or not staged_eids:
            return
        bank.is_v2 = True
        bank.v2_profile = str(getattr(self.pool, "profile", "M"))
        tbl = (
            self.pool.get_layer_outlier_tables(self.layer_idx)
            if hasattr(self.pool, "get_layer_outlier_tables")
            else None
        )
        if tbl is None:
            return
        idx_arr = np.asarray(staged_eids, dtype=np.int64)
        o13_i, o13_w, o13_c, o2_i, o2_w, o2_c = (arr[idx_arr] for arr in tbl)
        if is_mlx:
            bank.out13_idx = mx.array(o13_i)
            bank.out13_w = mx.array(o13_w)
            bank.out13_cnt = mx.array(o13_c)
            bank.out2_idx = mx.array(o2_i)
            bank.out2_w = mx.array(o2_w)
            bank.out2_cnt = mx.array(o2_c)
        else:
            dev = self.device
            bank.out13_idx = torch.as_tensor(o13_i, device=dev, dtype=torch.int32)
            bank.out13_w = torch.as_tensor(o13_w, device=dev, dtype=torch.float16)
            bank.out13_cnt = torch.as_tensor(o13_c, device=dev, dtype=torch.int32)
            bank.out2_idx = torch.as_tensor(o2_i, device=dev, dtype=torch.int32)
            bank.out2_w = torch.as_tensor(o2_w, device=dev, dtype=torch.float16)
            bank.out2_cnt = torch.as_tensor(o2_c, device=dev, dtype=torch.int32)
