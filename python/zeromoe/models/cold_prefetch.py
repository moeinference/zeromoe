"""Draft-Overlapped PCIe UVA Selective Cold Expert Prefetch Mixin for `HybridMoEModel`."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

from zeromoe.kernels import HAS_TORCH

if HAS_TORCH:
    import torch


class ClassLruColdCache:
    """8-class logarithmic CRF (`Combined Recency and Frequency`) cache with O(1) intra-bucket LRU eviction."""

    def __init__(
        self,
        num_layers: int,
        capacity_per_layer: int | Sequence[int],
        *,
        half_life: float = 128.0,
        num_classes: int = 8,
    ) -> None:
        self.num_layers = max(1, int(num_layers))
        if isinstance(capacity_per_layer, int):
            caps = [max(1, int(capacity_per_layer)) for _ in range(self.num_layers)]
        else:
            caps = [max(0, int(c)) for c in capacity_per_layer]
            if len(caps) != self.num_layers:
                raise ValueError(f"capacity_per_layer length {len(caps)} != num_layers {self.num_layers}")
        self.capacities = caps
        self.half_life = max(1e-6, float(half_life))
        self.num_classes = max(1, int(num_classes))

        self._buckets: list[list[OrderedDict[int, int]]] = [
            [OrderedDict() for _ in range(self.num_classes)] for _ in range(self.num_layers)
        ]
        self._resident: list[dict[int, tuple[int, int]]] = [{} for _ in range(self.num_layers)]
        self._slot_owner: list[list[int]] = [[-1] * cap for cap in self.capacities]
        self._free_slots: list[list[int]] = [list(range(cap - 1, -1, -1)) for cap in self.capacities]
        self._crf: list[dict[int, tuple[float, int]]] = [{} for _ in range(self.num_layers)]

    def _crf_to_class(self, crf: float) -> int:
        if crf <= 1.0:
            return 0
        return min(self.num_classes - 1, max(0, int(math.log2(crf) * 2.0)))

    def expert_class(self, layer: int, expert_id: int, step: int | None = None) -> int:
        """Return the (optionally time-decayed) logarithmic CRF class `0..num_classes-1` for `(layer, expert_id)`."""
        rec = self._crf[layer].get(int(expert_id))
        if rec is None:
            return 0
        score, last_step = rec
        if step is not None and int(step) > last_step:
            score *= 0.5 ** ((float(int(step)) - float(last_step)) / self.half_life)
        return self._crf_to_class(score)

    def is_resident(self, layer: int, expert_id: int) -> bool:
        return int(expert_id) in self._resident[layer]

    def slot_of(self, layer: int, expert_id: int) -> int:
        entry = self._resident[layer].get(int(expert_id))
        return entry[0] if entry is not None else -1

    def reset(self, *, keep_crf: bool = False) -> None:
        for l_idx, cap in enumerate(self.capacities):
            for b in self._buckets[l_idx]:
                b.clear()
            self._resident[l_idx].clear()
            self._slot_owner[l_idx] = [-1] * cap
            self._free_slots[l_idx] = list(range(cap - 1, -1, -1))
            if not keep_crf:
                self._crf[l_idx].clear()

    def _pick_victim(
        self,
        layer: int,
        cur_step: int,
        is_protected: Callable[[int, int], bool] | None,
    ) -> tuple[int, int, int]:
        """Select `(class_idx, victim_id, victim_slot)` in O(1) across 8 CRF classes, respecting protection."""
        buckets = self._buckets[layer]
        res = self._resident[layer]
        crf_map = self._crf[layer]

        # Lazily demote stale heads from higher classes (amortized O(1), bounded per eviction)
        for c in range(self.num_classes - 1, 0, -1):
            bucket = buckets[c]
            demoted = 0
            while bucket and demoted < 4:
                cand_id, cand_slot = next(iter(bucket.items()))
                decayed_c = self.expert_class(layer, cand_id, cur_step)
                if decayed_c >= c:
                    break
                del bucket[cand_id]
                dst_bucket = buckets[decayed_c]
                cand_step = crf_map[cand_id][1] if cand_id in crf_map else 0
                put_front = False
                if dst_bucket:
                    head_id = next(iter(dst_bucket))
                    head_step = crf_map[head_id][1] if head_id in crf_map else 0
                    put_front = cand_step <= head_step
                dst_bucket[cand_id] = cand_slot
                if put_front:
                    dst_bucket.move_to_end(cand_id, last=False)
                res[cand_id] = (cand_slot, decayed_c)
                demoted += 1

        for c in range(self.num_classes):
            bucket = buckets[c]
            for cand_id, cand_slot in bucket.items():
                if is_protected is not None and is_protected(cand_id, cand_slot):
                    continue
                return c, cand_id, cand_slot
        return -1, -1, -1

    def touch_and_allocate(
        self,
        layer: int,
        expert_id: int,
        step: int,
        *,
        is_protected: Callable[[int, int], bool] | None = None,
    ) -> tuple[int, int, bool]:
        """Update CRF for `(layer, expert_id)` and return `(slot, evicted_id, was_hit)`."""
        if self.capacities[layer] <= 0:
            return -1, -1, False
        eid = int(expert_id)
        cur_step = int(step)
        prev = self._crf[layer].get(eid)
        if prev is None:
            new_crf = 1.0
        else:
            old_crf, last_step = prev
            dt = max(0.0, float(cur_step - last_step))
            new_crf = 1.0 + old_crf * (0.5 ** (dt / self.half_life))
        self._crf[layer][eid] = (new_crf, cur_step)
        new_cls = self._crf_to_class(new_crf)

        res = self._resident[layer]
        buckets = self._buckets[layer]
        if eid in res:
            slot, old_cls = res[eid]
            if old_cls == new_cls:
                buckets[old_cls].move_to_end(eid)
            else:
                del buckets[old_cls][eid]
                buckets[new_cls][eid] = slot
                res[eid] = (slot, new_cls)
            return slot, -1, True

        free = self._free_slots[layer]
        if free:
            slot = free.pop()
            res[eid] = (slot, new_cls)
            buckets[new_cls][eid] = slot
            self._slot_owner[layer][slot] = eid
            return slot, -1, False

        v_cls, victim_id, victim_slot = self._pick_victim(layer, cur_step, is_protected)
        if victim_slot < 0:
            return -1, -1, False

        del buckets[v_cls][victim_id]
        del res[victim_id]
        res[eid] = (victim_slot, new_cls)
        buckets[new_cls][eid] = victim_slot
        self._slot_owner[layer][victim_slot] = eid
        return victim_slot, victim_id, False

    def record_access(self, layer: int, expert_id: int, step: int) -> int:
        """Record an access to `(layer, expert_id)` at `step`, returning its assigned cache slot."""
        slot, _evicted, _hit = self.touch_and_allocate(layer, expert_id, step)
        return slot


class ColdPrefetchMixin:
    """Manages per-layer HBM staging caches and zero-sync async CUDA stream DMA copies for cold UVA experts."""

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
    _cold_class_lru: ClassLruColdCache | None
    _cold_pending_promotions: list[tuple[Any, dict[int, list[tuple[int, int]]]]]
    _cold_pending_lslots: list[dict[int, int]]
    _cold_pending_cslots: list[set[int]]
    _cold_win_lslots: list[set[int]]
    _cuda_event_factory: Any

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
        layer_caps: list[int] = []
        enabled_any = False
        use_pin = str(self.device).startswith("cuda") and torch.cuda.is_available()
        for i, blk in enumerate(self.blocks):
            bank = blk.moe.cuda_bank
            if bank is not None and bank.enable_cold_cache(cap):
                enabled_any = True
                n_cold = int(bank.cold_lo_w13.shape[0] if bank.has_nested_lo else bank.cold_w13.shape[0])
                c_cap = int(bank.cache_lo_w13.shape[0] if bank.has_nested_lo else bank.cache_w13.shape[0])
                self._cold_cache_map_cpu.append(torch.full((n_cold,), -1, dtype=torch.int32, pin_memory=use_pin))
                self._cold_cache_owner.append([-1] * c_cap)
                self._cold_cache_tick.append([0] * c_cap)
                layer_caps.append(c_cap)
                blk.moe.router.trace_gpu_dst = self._rss_trace_gpu[i]
            else:
                self._cold_cache_map_cpu.append(None)
                self._cold_cache_owner.append([])
                self._cold_cache_tick.append([])
                layer_caps.append(0)
        if enabled_any:
            self._cold_cache_enabled = True
            self._cold_cache_cap = cap
            self._cold_cache_step = 0
            self._cold_cache_win_start = 0
            self._cold_class_lru = ClassLruColdCache(
                num_layers=n_layers,
                capacity_per_layer=layer_caps,
                half_life=128.0,
                num_classes=8,
            )
            self._cold_pending_promotions = []
            self._cold_pending_lslots = [{} for _ in range(n_layers)]
            self._cold_pending_cslots = [set() for _ in range(n_layers)]
            self._cold_win_lslots = [set() for _ in range(n_layers)]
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
        if getattr(self, "_cold_class_lru", None) is not None:
            assert self._cold_class_lru is not None
            self._cold_class_lru.reset(keep_crf=True)
        self._cold_pending_promotions = []
        self._cold_pending_lslots = [{} for _ in range(len(self.blocks))]
        self._cold_pending_cslots = [set() for _ in range(len(self.blocks))]
        self._cold_win_lslots = [set() for _ in range(len(self.blocks))]

    def begin_cold_prefetch_window(self) -> None:
        """Mark the start of an RSS draft+verify window so experts prefetched in this window aren't evicted."""
        self._cold_cache_step += 1
        self._cold_cache_win_start = self._cold_cache_step
        if hasattr(self, "_cold_win_lslots"):
            for s in self._cold_win_lslots:
                s.clear()

    def poll_ready_cold_promotions(self) -> int:
        """Non-blocking `cudaEvent.query()` publication of completed cold-expert H2D promotions (`0` host sync)."""
        if not self._cold_cache_enabled or not getattr(self, "_cold_pending_promotions", None):
            return 0
        still_pending: list[tuple[Any, dict[int, list[tuple[int, int]]]]] = []
        dirty_layers: set[int] = set()
        published = 0
        for ev, layer_pairs in self._cold_pending_promotions:
            if bool(ev.query()):
                for l_idx, pairs in layer_pairs.items():
                    cm_cpu = self._cold_cache_map_cpu[l_idx]
                    p_lslots = self._cold_pending_lslots[l_idx]
                    p_cslots = self._cold_pending_cslots[l_idx]
                    for l_slot, c_slot in pairs:
                        if p_lslots.get(l_slot) == c_slot:
                            del p_lslots[l_slot]
                            p_cslots.discard(c_slot)
                            if cm_cpu is not None:
                                cm_cpu[l_slot] = c_slot
                                dirty_layers.add(l_idx)
                            published += 1
            else:
                still_pending.append((ev, layer_pairs))
        self._cold_pending_promotions = still_pending
        for l_idx in dirty_layers:
            bank = self.blocks[l_idx].moe.cuda_bank
            cm_cpu = self._cold_cache_map_cpu[l_idx]
            if bank is not None and bank.cache_map is not None and cm_cpu is not None:
                bank.cache_map.copy_(cm_cpu, non_blocking=True)
        return published

    def prefetch_cold_experts_by_layer(self, layer_to_eids: dict[int, list[int]]) -> int:
        """Enqueue async PCIe bulk DMA copies on `_cold_prefetch_stream` with zero host sync and lazy publication."""
        if not self._cold_cache_enabled or not layer_to_eids:
            return 0
        self.poll_ready_cold_promotions()
        self._cold_cache_step += 1
        cur_step = self._cold_cache_step
        win_active = self._cold_cache_win_start > 0
        copied = 0
        stream = self._cold_prefetch_stream
        class_lru = self._cold_class_lru
        assert class_lru is not None

        stream.wait_stream(torch.cuda.current_stream(self.device))
        promoted_by_layer: dict[int, list[tuple[int, int]]] = {}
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
                p_lslots = self._cold_pending_lslots[l_idx]
                p_cslots = self._cold_pending_cslots[l_idx]
                win_lslots = self._cold_win_lslots[l_idx]
                warm_owners = self.pool.warm_slot_owner[l_idx]
                lfu = self.pool.lfu
                evicted_dirty = False
                layer_pairs: list[tuple[int, int]] = []

                def _is_protected(
                    cand_ls: int,
                    cand_cs: int,
                    *,
                    _p_cs: set[int] = p_cslots,
                    _w_own: list[int] = warm_owners,
                    _lfu: Any = lfu,
                    _li: int = l_idx,
                    _win_ls: set[int] = win_lslots,
                    _win_on: bool = win_active,
                ) -> bool:
                    if cand_cs in _p_cs:
                        return True
                    if cand_ls < len(_w_own):
                        ow_eid = _w_own[cand_ls]
                        if ow_eid >= 0 and _lfu.is_belady_pinned(_li, ow_eid):
                            return True
                    return _win_on and cand_ls in _win_ls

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
                        class_lru.touch_and_allocate(l_idx, l_slot, cur_step)
                        ticks[c_slot] = cur_step
                        win_lslots.add(l_slot)
                        continue
                    if l_slot in p_lslots:
                        class_lru.touch_and_allocate(l_idx, l_slot, cur_step)
                        win_lslots.add(l_slot)
                        continue

                    best_s, old_ls, _ = class_lru.touch_and_allocate(
                        l_idx, l_slot, cur_step, is_protected=_is_protected
                    )
                    if best_s < 0:
                        continue
                    win_lslots.add(l_slot)
                    if old_ls >= 0:
                        cm_cpu[old_ls] = -1
                        evicted_dirty = True
                    owners[best_s] = l_slot
                    ticks[best_s] = cur_step
                    p_lslots[l_slot] = best_s
                    p_cslots.add(best_s)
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
                    layer_pairs.append((l_slot, best_s))
                    copied += 1

                if evicted_dirty and bank.cache_map is not None:
                    bank.cache_map.copy_(cm_cpu, non_blocking=True)
                if layer_pairs:
                    promoted_by_layer[l_idx] = layer_pairs

            if promoted_by_layer:
                ev_factory = getattr(self, "_cuda_event_factory", None)
                ev = ev_factory() if ev_factory is not None else torch.cuda.Event(enable_timing=False)
                ev.record(stream)
                self._cold_pending_promotions.append((ev, promoted_by_layer))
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
        """Session-adaptive LRU warming of HBM `ClassLruColdCache` during 1-tok and NativeMTP decode."""
        if not self._cold_cache_enabled:
            return 0
        if step_idx <= 12 or (step_idx % 8) == 0:
            return self.prefetch_predicted_cold_from_trace()
        return 0

    def sync_cold_prefetch(self) -> None:
        """Make the compute stream wait for overlapped cold-expert bulk DMA copies before Verify starts."""
        if self._cold_cache_enabled and self._cold_prefetch_stream is not None:
            self.poll_ready_cold_promotions()
            torch.cuda.current_stream(self.device).wait_stream(self._cold_prefetch_stream)
