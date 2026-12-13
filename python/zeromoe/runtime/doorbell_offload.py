"""Desktop DDR5 Doorbell CPU+GPU Cold-Expert Offload & Opt-In `--defer-cold-tail` (`Task 17`)."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from zeromoe._rs import DoorbellCpuMoePool
from zeromoe.hw_profile import (
    HardwareProfile,
    PcieCpuSplitPlan,
    compute_pcie_cpu_cold_split,
    is_doorbell_offload_eligible,
)

__all__ = [
    "ColdTailDeferralResult",
    "DoorbellCpuMoePool",
    "DoorbellOffloadCoordinator",
    "PcieCpuSplitPlan",
    "apply_cold_tail_deferral",
    "compute_pcie_cpu_cold_split",
    "is_doorbell_offload_eligible",
]


class ColdTailDeferralResult(NamedTuple):
    topk_ids: Any
    topk_weights: Any


def apply_cold_tail_deferral(
    topk_ids: Any,
    topk_weights: Any,
    cold_miss_mask: Any | None = None,
    *,
    max_defer_k: int = 0,
    tier_map: Any | None = None,
    min_keep_experts: int = 1,
) -> ColdTailDeferralResult:
    """Defer up to `max_defer_k` lowest-weight non-resident cold-miss experts per token.

    - `max_defer_k == 0` (default): lossless pass-through returning copies without modifying any routing slot.
    - `max_defer_k > 0`: sets deferred slots to sentinel ID `-1` and weight `0.0` while ALWAYS protecting
      at least `min_keep_experts` (>= 1, including each token's highest-weight valid expert).
    - **Watch Your Norms (`arXiv:2612.13386`):** Remaining weights are NEVER renormalized, so their sum
      remains strictly `< 1.0` whenever a positive-weight cold tail expert is deferred.
    """
    defer_k = max(0, int(max_defer_k))
    is_torch = not isinstance(topk_ids, np.ndarray) and hasattr(topk_ids, "detach")

    if defer_k == 0:
        if is_torch:
            return ColdTailDeferralResult(topk_ids.clone(), topk_weights.clone())
        return ColdTailDeferralResult(np.array(topk_ids, copy=True), np.array(topk_weights, copy=True))

    if is_torch:
        import torch

        orig_dev = topk_ids.device
        orig_id_dt = topk_ids.dtype
        orig_w_dt = topk_weights.dtype
        ids_np = topk_ids.detach().cpu().numpy()
        w_np = topk_weights.detach().to(torch.float32).cpu().numpy()
        miss_np = cold_miss_mask.detach().cpu().numpy() if cold_miss_mask is not None else None
        tmap_np = tier_map.detach().cpu().numpy() if tier_map is not None else None
        res_ids, res_w = apply_cold_tail_deferral(
            ids_np,
            w_np,
            miss_np,
            max_defer_k=defer_k,
            tier_map=tmap_np,
            min_keep_experts=min_keep_experts,
        )
        return ColdTailDeferralResult(
            torch.as_tensor(res_ids, device=orig_dev, dtype=orig_id_dt),
            torch.as_tensor(res_w, device=orig_dev, dtype=orig_w_dt),
        )

    ids_arr = np.array(topk_ids, copy=True)
    w_arr = np.array(topk_weights, copy=True)
    was_1d = ids_arr.ndim == 1
    if was_1d:
        ids_2d = ids_arr[None, :]
        w_2d = w_arr[None, :]
    elif ids_arr.ndim == 2:
        ids_2d = ids_arr
        w_2d = w_arr
    else:
        raise ValueError(f"Expected 1D or 2D topk_ids, got shape {ids_arr.shape}")

    if w_2d.shape != ids_2d.shape:
        raise ValueError(f"topk_weights shape {w_2d.shape} does not match topk_ids shape {ids_2d.shape}")

    if cold_miss_mask is not None:
        miss_arr = np.asarray(cold_miss_mask, dtype=bool)
        if was_1d and miss_arr.ndim == 1:
            miss_2d = miss_arr[None, :]
        else:
            miss_2d = miss_arr
        if miss_2d.shape != ids_2d.shape:
            raise ValueError(f"cold_miss_mask shape {miss_2d.shape} does not match topk_ids shape {ids_2d.shape}")
    elif tier_map is not None:
        tmap = np.asarray(tier_map)
        valid = (ids_2d >= 0) & (ids_2d < tmap.shape[0])
        safe = np.clip(ids_2d, 0, max(0, tmap.shape[0] - 1))
        miss_2d = valid & (tmap[safe] == -1)
    else:
        raise ValueError("apply_cold_tail_deferral requires `cold_miss_mask` or `tier_map` when max_defer_k > 0")

    min_keep = max(1, int(min_keep_experts))
    n_rows, n_cols = ids_2d.shape
    for r in range(n_rows):
        valid_cols = [c for c in range(n_cols) if int(ids_2d[r, c]) >= 0]
        if len(valid_cols) <= min_keep:
            continue
        argmax_col = max(valid_cols, key=lambda c: (float(w_2d[r, c]), -c))
        cold_cols = [c for c in valid_cols if bool(miss_2d[r, c]) and c != argmax_col]
        if not cold_cols:
            continue
        cold_cols.sort(key=lambda c: (float(w_2d[r, c]), c))
        max_drop = min(defer_k, len(valid_cols) - min_keep, len(cold_cols))
        for c in cold_cols[:max_drop]:
            ids_2d[r, c] = -1
            w_2d[r, c] = 0.0

    if was_1d:
        return ColdTailDeferralResult(ids_2d[0], w_2d[0])
    return ColdTailDeferralResult(ids_2d, w_2d)


class DoorbellOffloadCoordinator:
    """Coordinates hardware-gated DDR5 CPU+GPU cold-expert splitting, H2D DMA pause, and cold-tail deferral."""

    def __init__(
        self,
        hw: HardwareProfile,
        *,
        num_threads: int = 0,
        defer_cold_tail: int = 0,
        cpu_efficiency: float = 0.75,
        force_enable: bool | None = None,
    ) -> None:
        self.hw = hw
        self.defer_cold_tail = max(0, int(defer_cold_tail))
        self.cpu_efficiency = float(cpu_efficiency)
        if force_enable is None:
            self.enabled = is_doorbell_offload_eligible(
                hw.host_dram_gbps,
                hw.physical_cores,
                is_unified_memory=hw.is_unified_memory,
            )
        else:
            self.enabled = bool(force_enable)
        self.pool: DoorbellCpuMoePool | None = DoorbellCpuMoePool(num_threads) if self.enabled else None

    def plan_cold_split(self, n_cold: int) -> PcieCpuSplitPlan:
        if not self.enabled:
            n_c = max(0, int(n_cold))
            return PcieCpuSplitPlan(
                enabled=False,
                cpu_experts=0,
                gpu_experts=n_c,
                cpu_bw_eff_gbps=0.0,
                pcie_bw_gbps=max(0.0, float(self.hw.pcie_h2d_gbps)),
                reason="doorbell_disabled",
            )
        return compute_pcie_cpu_cold_split(
            n_cold,
            host_dram_gbps=self.hw.host_dram_gbps,
            physical_cores=self.hw.physical_cores,
            pcie_gbps=self.hw.pcie_h2d_gbps,
            is_unified_memory=False,
            cpu_efficiency=self.cpu_efficiency,
        )

    def is_dma_paused(self) -> bool:
        return bool(self.pool.is_dma_paused()) if self.pool is not None else False

    def can_launch_h2d_dma(self) -> bool:
        """Gate for async H2D `ClassLRU` PCIe promotions (`ik #3095` non-overlap invariant)."""
        return not self.is_dma_paused()

    def apply_tail_deferral(
        self,
        topk_ids: Any,
        topk_weights: Any,
        cold_miss_mask: Any | None = None,
        *,
        tier_map: Any | None = None,
    ) -> ColdTailDeferralResult:
        return apply_cold_tail_deferral(
            topk_ids,
            topk_weights,
            cold_miss_mask,
            max_defer_k=self.defer_cold_tail,
            tier_map=tier_map,
        )

    def partition_cold_assignments(
        self,
        token_indices: list[int],
        expert_indices: list[int],
        router_weights: list[float],
    ) -> tuple[tuple[list[int], list[int], list[float]], tuple[list[int], list[int], list[float]]]:
        """Split cold-miss assignments into `(cpu_assignments, gpu_assignments)` by unique expert count."""
        unique_experts: list[int] = []
        seen: set[int] = set()
        for e in expert_indices:
            if e not in seen:
                seen.add(e)
                unique_experts.append(e)
        split = self.plan_cold_split(len(unique_experts))
        if not split.enabled or split.cpu_experts <= 0:
            return ([], [], []), (list(token_indices), list(expert_indices), list(router_weights))

        cpu_set = set(unique_experts[: split.cpu_experts])
        cpu_t: list[int] = []
        cpu_e: list[int] = []
        cpu_w: list[float] = []
        gpu_t: list[int] = []
        gpu_e: list[int] = []
        gpu_w: list[float] = []
        for t, e, w in zip(token_indices, expert_indices, router_weights, strict=True):
            if e in cpu_set:
                cpu_t.append(t)
                cpu_e.append(e)
                cpu_w.append(w)
            else:
                gpu_t.append(t)
                gpu_e.append(e)
                gpu_w.append(w)
        return (cpu_t, cpu_e, cpu_w), (gpu_t, gpu_e, gpu_w)

    def run_cpu_split(
        self,
        x_f32: np.ndarray,
        token_indices: list[int],
        expert_indices: list[int],
        router_weights: list[float],
        *,
        hidden_dim: int,
        inter_dim: int,
        num_experts: int,
        bits: int,
        w13_q: np.ndarray,
        w13_s: np.ndarray,
        w13_z: np.ndarray,
        w2_q: np.ndarray,
        w2_s: np.ndarray,
        w2_z: np.ndarray,
        w13_mid: np.ndarray | None = None,
        w2_mid: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.pool is None:
            raise RuntimeError("DoorbellCpuMoePool is not enabled on this hardware profile")
        return self.pool.run_cold_experts(
            np.ascontiguousarray(x_f32, dtype=np.float32),
            token_indices,
            expert_indices,
            router_weights,
            hidden_dim,
            inter_dim,
            num_experts,
            bits,
            np.ascontiguousarray(w13_q),
            np.ascontiguousarray(w13_s),
            np.ascontiguousarray(w13_z),
            np.ascontiguousarray(w2_q),
            np.ascontiguousarray(w2_s),
            np.ascontiguousarray(w2_z),
            np.ascontiguousarray(w13_mid) if w13_mid is not None else None,
            np.ascontiguousarray(w2_mid) if w2_mid is not None else None,
        )
