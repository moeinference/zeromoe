"""Draft-Overlapped PCIe UVA Selective Cold Expert Prefetch Mixin for `HybridMoEModel`."""

from __future__ import annotations

from typing import Any

from zeromoe.kernels import HAS_TORCH

if HAS_TORCH:
    import torch


class ColdPrefetchMixin:
    """Manages per-layer HBM staging caches and async CUDA stream DMA copies for predicted cold UVA experts."""

    backend: str
    device: Any
    blocks: list[Any]
    pool: Any
    _cg_enabled: bool
    _cg_pool: Any
    _cg_graphs: dict[Any, Any]
    _cold_cache_enabled: bool
    _cold_cache_cap: int
    _cold_prefetch_stream: Any
    _rss_trace_gpu: Any
    _cold_cache_map_cpu: list[Any]
    _cold_cache_owner: list[list[int]]
    _cold_cache_tick: list[list[int]]
    _cold_cache_step: int
    _cold_cache_win_start: int

    @property
    def has_selective_cold_cache(self) -> bool:
        return self._cold_cache_enabled

    def enable_selective_cold_cache(self, cache_cap: int = 24) -> bool:
        """Allocate per-layer HBM staging cache for draft-overlapped PCIe bulk DMA of predicted cold experts."""
        if not (HAS_TORCH and self.backend == "torch" and self.blocks):
            return False
        if not any(bool(getattr(b.moe, "use_cuda_uva_for_warm", False)) for b in self.blocks):
            return False
        cap = max(4, int(cache_cap))
        n_layers = len(self.blocks)
        top_k = self.blocks[0].moe.router.top_k
        self._rss_trace_gpu = torch.zeros((n_layers, top_k), device=self.device, dtype=torch.int32)
        self._cold_prefetch_stream = torch.cuda.Stream(device=self.device)
        self._cold_cache_map_cpu = []
        self._cold_cache_owner = []
        self._cold_cache_tick = []
        enabled_any = False
        for i, blk in enumerate(self.blocks):
            bank = blk.moe.cuda_bank
            if bank is not None and bank.enable_cold_cache(cap):
                enabled_any = True
                n_cold = int(bank.cold_lo_w13.shape[0] if bank.has_nested_lo else bank.cold_w13.shape[0])
                c_cap = int(bank.cache_lo_w13.shape[0] if bank.has_nested_lo else bank.cache_w13.shape[0])
                self._cold_cache_map_cpu.append(torch.full((n_cold,), -1, dtype=torch.int32, pin_memory=True))
                self._cold_cache_owner.append([-1] * c_cap)
                self._cold_cache_tick.append([0] * c_cap)
                blk.moe.router.trace_gpu_dst = self._rss_trace_gpu[i]
            else:
                self._cold_cache_map_cpu.append(None)
                self._cold_cache_owner.append([])
                self._cold_cache_tick.append([])
        if enabled_any:
            self._cold_cache_enabled = True
            self._cold_cache_cap = cap
            self._cold_cache_step = 0
            self._cold_cache_win_start = 0
            self._cg_graphs.clear()
            if self._cg_enabled and HAS_TORCH:
                self._cg_pool = torch.cuda.graphs.graph_pool_handle()
        return enabled_any

    def reset_selective_cold_cache(self) -> None:
        if not self._cold_cache_enabled:
            return
        for i, blk in enumerate(self.blocks):
            cm_cpu = self._cold_cache_map_cpu[i]
            if cm_cpu is not None and blk.moe.cuda_bank is not None and blk.moe.cuda_bank.cache_map is not None:
                cm_cpu.fill_(-1)
                blk.moe.cuda_bank.cache_map.fill_(-1)
                self._cold_cache_owner[i] = [-1] * len(self._cold_cache_owner[i])
                self._cold_cache_tick[i] = [0] * len(self._cold_cache_tick[i])
        self._cold_cache_step = 0
        self._cold_cache_win_start = 0

    def begin_cold_prefetch_window(self) -> None:
        """Mark the start of an RSS draft+verify window so experts prefetched in this window aren't evicted."""
        self._cold_cache_step += 1
        self._cold_cache_win_start = self._cold_cache_step

    def prefetch_cold_experts_by_layer(self, layer_to_eids: dict[int, list[int]]) -> int:
        """Enqueue async PCIe bulk DMA copies on `_cold_prefetch_stream` for explicit per-layer expert lists."""
        if not self._cold_cache_enabled or not layer_to_eids:
            return 0
        self._cold_cache_step += 1
        cur_step = self._cold_cache_step
        win_start = self._cold_cache_win_start
        copied = 0
        stream = self._cold_prefetch_stream
        stream.synchronize()
        with torch.cuda.stream(stream):
            for l_idx, eids in layer_to_eids.items():
                if not (0 <= l_idx < len(self.blocks)):
                    continue
                cm_cpu = self._cold_cache_map_cpu[l_idx]
                if cm_cpu is None:
                    continue
                bank = self.blocks[l_idx].moe.cuda_bank
                assert bank is not None
                tmap = self.pool.tier_map[l_idx]
                owners = self._cold_cache_owner[l_idx]
                ticks = self._cold_cache_tick[l_idx]
                c_cap = len(owners)
                dirty = False
                for eid in eids:
                    e = int(eid)
                    if e < 0 or e >= tmap.shape[0]:
                        continue
                    code = int(tmap[e])
                    if code > -2:
                        continue
                    l_slot = -(code + 2)
                    c_slot = int(cm_cpu[l_slot].item())
                    if c_slot >= 0:
                        ticks[c_slot] = cur_step
                        continue
                    best_s = -1
                    best_t = 1 << 60
                    evict_guard = win_start if win_start > 0 else cur_step
                    warm_owners = self.pool.warm_slot_owner[l_idx]
                    lfu = self.pool.lfu
                    for s in range(c_cap):
                        ow = owners[s]
                        if ow < 0:
                            best_s = s
                            break
                        ow_eid = warm_owners[ow] if ow < len(warm_owners) else -1
                        if ow_eid >= 0 and lfu.is_belady_pinned(l_idx, ow_eid):
                            continue
                        if ticks[s] < evict_guard and ticks[s] < best_t:
                            best_t = ticks[s]
                            best_s = s
                    if best_s < 0:
                        continue
                    old_ls = owners[best_s]
                    if old_ls >= 0:
                        cm_cpu[old_ls] = -1
                    owners[best_s] = l_slot
                    ticks[best_s] = cur_step
                    cm_cpu[l_slot] = best_s
                    if bank.has_nested_lo and bank.cache_lo_w13 is not None:
                        bank.cache_lo_w13[best_s].copy_(bank.cold_lo_w13._zmoe_host[l_slot], non_blocking=True)
                        bank.cache_lo_w2[best_s].copy_(bank.cold_lo_w2._zmoe_host[l_slot], non_blocking=True)
                    else:
                        bank.cache_w13[best_s].copy_(bank.cold_w13._zmoe_host[l_slot], non_blocking=True)
                        bank.cache_s13[best_s].copy_(bank.cold_s13._zmoe_host[l_slot], non_blocking=True)
                        bank.cache_z13[best_s].copy_(bank.cold_z13._zmoe_host[l_slot], non_blocking=True)
                        bank.cache_w2[best_s].copy_(bank.cold_w2._zmoe_host[l_slot], non_blocking=True)
                        bank.cache_s2[best_s].copy_(bank.cold_s2._zmoe_host[l_slot], non_blocking=True)
                        bank.cache_z2[best_s].copy_(bank.cold_z2._zmoe_host[l_slot], non_blocking=True)
                    dirty = True
                    copied += 1
                if dirty:
                    bank.cache_map.copy_(cm_cpu, non_blocking=True)
        return copied

    def prefetch_predicted_cold_from_trace(self) -> int:
        """Enqueue async PCIe bulk DMA copies on `_cold_prefetch_stream` for cold experts predicted by the draft."""
        if not self._cold_cache_enabled or self._rss_trace_gpu is None:
            return 0
        trace_np = self._rss_trace_gpu.detach().cpu().numpy()
        return self.prefetch_cold_experts_by_layer(
            {l_idx: [int(x) for x in trace_np[l_idx]] for l_idx in range(len(self.blocks))}
        )

    def maybe_warm_selective_cold_cache(self, step_idx: int) -> int:
        """Session-adaptive LRU warming of HBM `SelectiveColdCache` during 1-tok and NativeMTP decode."""
        if not self._cold_cache_enabled:
            return 0
        if step_idx <= 12 or (step_idx % 8) == 0:
            return self.prefetch_predicted_cold_from_trace()
        return 0

    def sync_cold_prefetch(self) -> None:
        """Make the compute stream wait for overlapped cold-expert bulk DMA copies before Verify starts."""
        if self._cold_cache_enabled and self._cold_prefetch_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._cold_prefetch_stream)
