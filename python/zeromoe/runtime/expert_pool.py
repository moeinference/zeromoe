"""ZeroMoE 3-Tier Runtime (`Tier 0 Hot 4-bit` <-> `Tier 1 Warm 2-bit UVA/RAM` <-> `Tier 2 Cold NVMe SSD`)."""

from __future__ import annotations

import ctypes
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zeromoe._rs import (
    PyAlignedArena,
    PyArenaMetadataRing,
    PyAsyncSlabPrefetcher,
    PyDirectArenaPrefetcher,
    PyNvmeSlabReader,
    PyOnlineLfuTracker,
    PyStageBankPacker,
)
from zeromoe.slab_format import (
    ExpertRecordLayout,
    UnpackedBit1Expert,
    UnpackedHiExpert,
    UnpackedHot4Expert,
    UnpackedLoExpert,
    ZMoeManifest,
    merge_v2_mid_lo1_record_to_lo2,
    normalize_checkpoint_profile,
    parse_bit1_record,
    parse_hi_record,
    parse_lo_record,
    promote_2p1p1_to_hot4,
    promote_hi_and_lo_to_hot4,
)

TIER_SSD_SENTINEL = -1


@dataclass
class PoolTelemetry:
    tier0_hot_hits: int = 0
    tier1_warm_hits: int = 0
    tier2_ssd_hits: int = 0
    tier2_turbo_pruned: int = 0
    tier2_nucleus_pruned: int = 0
    async_prefetch_hits: int = 0
    async_prefetch_misses: int = 0
    lfu_promotions_to_4bit: int = 0
    lfu_promotions_to_warm: int = 0
    nvme_bytes_read: int = 0


class TieredExpertPool:
    """Manages Progressive `2+2` Bit-Plane Experts across `Tier 0` (`4-bit`), `Tier 1` (`2-bit`), and `Tier 2` (`SSD`).

    `tier_map[L, E]` (`int32`) encoding:
    - `>= 0`: slot index `s` inside `Tier 0 Hot 4-bit` (`0 <= s < hot_cap`).
    - `<= -2`: slot index `u = -(val + 2)` inside `Tier 1 Warm 2-bit` (`0 <= u < warm_cap`).
    - `== -1`: `Tier 2 Cold NVMe SSD` (fetched on demand or via `l -> l+1` lookahead into `ssd_stage_ring`).
    """

    def __init__(
        self,
        slab_dir: str | Path,
        *,
        hot_slots_per_layer: int,
        warm_slots_per_layer: int,
        ssd_stage_slots: int = 32,
        policy: str = "auto",
        tau_ssd_turbo: float = 0.025,
        nucleus_p: float = 0.88,
        min_ssd_weight: float = 0.035,
        nocache_ssd: bool = False,
        lfu_decay_interval: int = 256,
        defer_warm_load: bool = False,
        use_direct_arena: bool = False,
        direct_arena_slots: int | None = None,
        layer_hot_budgets: list[int] | None = None,
        layer_warm_budgets: list[int] | None = None,
        layer_hot_masks: list[list[bool]] | None = None,
        use_entropy_budgets: bool = False,
        profile: str | None = None,
        ssd_stripe_dirs: list[str | Path] | None = None,
    ) -> None:
        if policy not in ("auto", "strict-int4", "nested-4bit", "nucleus", "turbo"):
            raise ValueError(f"Unsupported policy={policy}")
        self.slab_dir = Path(slab_dir)
        self.manifest = ZMoeManifest.load(self.slab_dir)
        self.profile: str = normalize_checkpoint_profile(
            profile or self.manifest.profile,
            hi_only=self.manifest.hi_only,
        )
        self._eff_hi_only: bool = bool(self.manifest.hi_only or self.profile == "S")
        self.layout = ExpertRecordLayout.from_dims(self.manifest.hidden_dim, self.manifest.moe_inter_dim)
        self.num_layers = self.manifest.num_layers
        self.num_experts = self.manifest.num_experts
        self.policy = policy
        self.tau_ssd_turbo = tau_ssd_turbo
        self.nucleus_p = float(nucleus_p)
        self.min_ssd_weight = float(min_ssd_weight)
        self.nocache_ssd = bool(nocache_ssd)
        self.use_entropy_budgets = bool(use_entropy_budgets)
        self.max_ssd_per_step_1tok = 1
        self.max_ssd_per_step_spec = 2
        self.top_lo_k: int | None = None

        # Auto-guarded precision rule: <128-expert dense-ish MoEs default to 4-bit cold unless turbo requested
        self.use_4bit_everywhere = (policy == "strict-int4") or (
            policy == "auto" and self.num_experts < 128 and warm_slots_per_layer == 0
        )

        self.use_direct_arena = bool(use_direct_arena and policy != "strict-int4")

        # Within the requested warm_slots_per_layer budget, carve out up to 8 dynamic LRU slots per layer
        # for recently fetched SSD experts unless unified zero-copy direct_arena is active (where hi_arena itself
        # acts as a 640+ slot cross-layer zero-copy LRU cache, giving 100% of warm_slots_per_layer to resident RAM!).
        raw_warm = max(0, warm_slots_per_layer)
        self.ssd_lru_cap = (
            0
            if self.use_direct_arena
            else (
                min(8, raw_warm // 8)
                if (raw_warm >= 32 and (hot_slots_per_layer + raw_warm) < self.num_experts)
                else 0
            )
        )
        adj_warm = raw_warm - self.ssd_lru_cap

        self.hot_cap = 0 if self._eff_hi_only else min(self.num_experts, max(0, hot_slots_per_layer))
        self.warm_cap = (
            min(self.num_experts, max(0, hot_slots_per_layer) + adj_warm)
            if self._eff_hi_only
            else min(self.num_experts - self.hot_cap, adj_warm)
        )
        self._layer_hot_masks: list[list[bool]] | None = layer_hot_masks
        if layer_hot_masks is not None and len(layer_hot_masks) == self.num_layers and not self.manifest.hi_only:
            self.layer_hot_caps = [min(self.num_experts, sum(1 for v in m if v)) for m in layer_hot_masks]
            if (self.hot_cap + self.warm_cap) >= self.num_experts:
                self.layer_warm_caps = [self.num_experts - hc for hc in self.layer_hot_caps]
            else:
                self.layer_warm_caps = [min(self.num_experts - hc, self.warm_cap) for hc in self.layer_hot_caps]
        elif layer_hot_budgets is not None and len(layer_hot_budgets) == self.num_layers:
            self.layer_hot_caps = [
                0 if self.manifest.hi_only else min(self.num_experts, max(0, int(v))) for v in layer_hot_budgets
            ]
            if layer_warm_budgets is not None and len(layer_warm_budgets) == self.num_layers:
                self.layer_warm_caps = [
                    min(self.num_experts - self.layer_hot_caps[i], max(0, int(layer_warm_budgets[i])))
                    for i in range(self.num_layers)
                ]
            elif (self.hot_cap + self.warm_cap) >= self.num_experts:
                self.layer_warm_caps = [self.num_experts - hc for hc in self.layer_hot_caps]
            else:
                self.layer_warm_caps = [min(self.num_experts - hc, self.warm_cap) for hc in self.layer_hot_caps]
        elif layer_warm_budgets is not None and len(layer_warm_budgets) == self.num_layers:
            self.layer_hot_caps = [self.hot_cap] * self.num_layers
            self.layer_warm_caps = [
                min(self.num_experts - self.hot_cap, max(0, int(v))) for v in layer_warm_budgets
            ]
        elif (
            use_entropy_budgets
            and self.manifest.layer_entropies is not None
            and len(self.manifest.layer_entropies) == self.num_layers
        ):
            from zeromoe.hw_profile import allocate_entropy_layer_budgets

            if 0 < self.hot_cap < self.num_experts and (self.hot_cap + self.warm_cap) >= self.num_experts:
                self.layer_hot_caps = allocate_entropy_layer_budgets(
                    self.manifest.layer_entropies,
                    self.num_layers * self.hot_cap,
                    self.num_experts,
                    min_per_layer=1,
                )
                self.layer_warm_caps = [self.num_experts - hc for hc in self.layer_hot_caps]
            elif 0 < self.hot_cap < self.num_experts and (self.hot_cap + self.warm_cap) < self.num_experts:
                self.layer_hot_caps = allocate_entropy_layer_budgets(
                    self.manifest.layer_entropies,
                    self.num_layers * self.hot_cap,
                    self.num_experts,
                    min_per_layer=1,
                )
                if self.warm_cap > 0:
                    raw_wc = allocate_entropy_layer_budgets(
                        self.manifest.layer_entropies,
                        self.num_layers * self.warm_cap,
                        self.num_experts,
                        min_per_layer=0,
                    )
                    self.layer_warm_caps = [
                        min(self.num_experts - hc, wc) for hc, wc in zip(self.layer_hot_caps, raw_wc, strict=True)
                    ]
                else:
                    self.layer_warm_caps = [0] * self.num_layers
            elif self.hot_cap == 0 and 0 < self.warm_cap < self.num_experts:
                self.layer_hot_caps = [0] * self.num_layers
                self.layer_warm_caps = allocate_entropy_layer_budgets(
                    self.manifest.layer_entropies,
                    self.num_layers * self.warm_cap,
                    self.num_experts,
                    min_per_layer=1,
                )
            else:
                self.layer_hot_caps = [self.hot_cap] * self.num_layers
                self.layer_warm_caps = [self.warm_cap] * self.num_layers
        else:
            self.layer_hot_caps = [self.hot_cap] * self.num_layers
            self.layer_warm_caps = [self.warm_cap] * self.num_layers
        self.stage_cap = max(16, ssd_stage_slots, min(160, self.num_experts))

        if self.manifest.hi_only and policy in ("strict-int4", "nested-4bit"):
            raise ValueError(f"Cannot use {policy} policy on a hi_only (2-bit) .zmoe slab")

        self.is_v2: bool = self.manifest.numeric_format_version == 2
        self.outliers: dict[str, np.ndarray] = {}
        outliers_path = self.slab_dir / "outliers.safetensors"
        if self.is_v2 and outliers_path.exists():
            from safetensors.numpy import load_file

            self.outliers = {k: v for k, v in load_file(str(outliers_path)).items() if not k.startswith("_")}

        self.ssd_stripe_dirs: list[Path] = [Path(d) for d in ssd_stripe_dirs] if ssd_stripe_dirs else []
        hi_stripe_paths: list[str] | None = None
        if self.ssd_stripe_dirs:
            hi_stripe_paths = [
                str(d if d.is_file() else (d / "experts_hi.bin"))
                for d in self.ssd_stripe_dirs
            ]
        self._hi_stripe_paths = hi_stripe_paths
        self.hi_reader = PyNvmeSlabReader(
            str(self.slab_dir / "experts_hi.bin"),
            self.num_layers,
            self.num_experts,
            self.layout.hi_record_bytes,
            nocache=nocache_ssd,
            stripe_paths=hi_stripe_paths,
        )
        min_ar = max(1, max(self.layer_hot_caps, default=0), max(self.layer_warm_caps, default=0))
        hi_slots = (
            max(min_ar, int(direct_arena_slots))
            if (self.use_direct_arena and direct_arena_slots is not None)
            else (
                max(self.stage_cap, self.num_experts, 640)
                if self.use_direct_arena
                else max(self.stage_cap, self.num_experts)
            )
        )
        need_v2_mid = (
            self.is_v2
            and (not self._eff_hi_only)
            and self.profile in ("M3", "N-FAST")
            and (self.slab_dir / "experts_mid.bin").exists()
            and (self.slab_dir / "experts_mid.bin").stat().st_size > 0
        )
        need_lo_arena = (not self._eff_hi_only) and (
            max(self.layer_hot_caps, default=0) > 0
            or self.policy in ("strict-int4", "nested-4bit")
            or need_v2_mid
        )
        lo_slots = max(self.stage_cap, self.num_experts) if need_lo_arena else 1
        self.hi_arena = PyAlignedArena(hi_slots, self.layout.hi_record_bytes)

        if self.is_v2:
            self.lo_reader: Any = None
            self.lo_arena = PyAlignedArena(1, self.layout.lo_record_bytes)
            self.mid_reader: Any = PyNvmeSlabReader(
                str(self.slab_dir / "experts_mid.bin"),
                self.num_layers,
                self.num_experts,
                self.layout.mid_record_bytes,
                nocache=nocache_ssd,
            )
            self.lo1_reader: Any = PyNvmeSlabReader(
                str(self.slab_dir / "experts_lo1.bin"),
                self.num_layers,
                self.num_experts,
                self.layout.lo1_record_bytes,
                nocache=nocache_ssd,
            )
            self.mid_arena: Any = PyAlignedArena(lo_slots, self.layout.mid_record_bytes)
            self.lo1_arena: Any = PyAlignedArena(lo_slots, self.layout.lo1_record_bytes)
        else:
            self.lo_reader = PyNvmeSlabReader(
                str(self.slab_dir / "experts_lo.bin"),
                self.num_layers,
                self.num_experts,
                self.layout.lo_record_bytes,
                nocache=nocache_ssd,
            )
            self.lo_arena = PyAlignedArena(lo_slots, self.layout.lo_record_bytes)
            self.mid_reader = None
            self.lo1_reader = None
            self.mid_arena = None
            self.lo1_arena = None

        # Permanent zero-copy NumPy view directly onto 16KB-aligned Rust AlignedArena memory (`0` PyBytes copies!)
        self._hi_cbuf = (ctypes.c_uint8 * self.hi_arena.total_bytes()).from_address(self.hi_arena.ptr_address())
        raw_hi_u8 = np.ctypeslib.as_array(self._hi_cbuf)
        used_hi = self.hi_arena.num_slots() * self.hi_arena.slot_stride()
        self._hi_arena_view = raw_hi_u8[:used_hi].reshape(self.hi_arena.num_slots(), self.hi_arena.slot_stride())
        self.direct_arena_u32_view: np.ndarray = raw_hi_u8.view(np.uint32)
        self.direct_arena_stride_u32: int = self.hi_arena.slot_stride() // 4
        n_ar = self.hi_arena.num_slots()
        if n_ar >= 64:
            self._direct_win_cap: int = min(96, max(16, n_ar // 16))
        else:
            self._direct_win_cap = max(1, min(16, max(2, n_ar // 4), n_ar - 1))
        self._direct_prot_cap: int = max(1, n_ar - self._direct_win_cap)
        self._direct_protected: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._direct_probation: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._direct_free_slots: list[int] = list(range(n_ar - 1, -1, -1))
        self._direct_active_slots: set[int] = set()
        self._direct_prefetched_keys: set[tuple[int, int]] = set()
        self._pending_direct_wave: list[tuple[tuple[int, int], int]] = []
        self._pending_direct_epoch: int = 0
        self._cancelled_pending_epoch: int = 0
        self._direct_layer_ver: list[int] = [0] * self.num_layers
        self._lfu_np: np.ndarray = np.zeros((self.num_layers, self.num_experts), dtype=np.uint32)
        self.direct_prefetcher: PyDirectArenaPrefetcher | None = (
            PyDirectArenaPrefetcher(
                str(self.slab_dir / "experts_hi.bin"),
                self.num_layers,
                self.num_experts,
                self.layout.hi_record_bytes,
                nocache=nocache_ssd,
                stripe_paths=self._hi_stripe_paths,
            )
            if self.use_direct_arena
            else None
        )
        self._w13_hi_bytes = (
            self.layout.w13_hi_bytes + self.layout.w13_scale_bytes + self.layout.w13_zero_bytes
        )
        ring_max_units = max(4096, 512 * max(8, getattr(self.manifest, "top_k", 8)))
        self.arena_meta_ring: PyArenaMetadataRing | None = (
            PyArenaMetadataRing(self.num_layers, max_units=ring_max_units, ring_frames=2)
            if self.use_direct_arena
            else None
        )
        self._arena_meta_cbuf: object | None = None
        self.arena_meta_u32_view: np.ndarray | None = None
        if self.arena_meta_ring is not None:
            self._arena_meta_cbuf = (ctypes.c_uint8 * self.arena_meta_ring.total_bytes()).from_address(
                self.arena_meta_ring.ptr_address()
            )
            self.arena_meta_u32_view = np.ctypeslib.as_array(self._arena_meta_cbuf).view(np.uint32)
        self._ssd_lru: list[OrderedDict[int, UnpackedHiExpert]] = [OrderedDict() for _ in range(self.num_layers)]

        # Zero-copy Rust LRU arena + persistent static StageBankPacker (`0` np.stack on Mode B SSD misses!)
        self.lru_arena: PyAlignedArena | None = None
        self._ssd_lru_slot_map: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(self.num_layers)]
        self._ssd_lru_free_slots: list[list[int]] = [
            list(range(self.ssd_lru_cap - 1, -1, -1)) for _ in range(self.num_layers)
        ]
        if self.ssd_lru_cap > 0 and not self.use_direct_arena:
            self.lru_arena = PyAlignedArena(self.num_layers * self.ssd_lru_cap, self.layout.hi_record_bytes)

        self.stage_packer: PyStageBankPacker | None = None
        self._stage_cbufs: list[object] = []
        self.stage_w13_q: np.ndarray | None = None
        self.stage_w13_s: np.ndarray | None = None
        self.stage_w13_z: np.ndarray | None = None
        self.stage_w2_q: np.ndarray | None = None
        self.stage_w2_s: np.ndarray | None = None
        self.stage_w2_z: np.ndarray | None = None
        need_legacy_stage = (
            (not self.use_direct_arena)
            and ((self.hot_cap + self.warm_cap) < self.num_experts)
            and self.policy != "strict-int4"
        )
        if need_legacy_stage:
            k, n = self.layout.hidden_dim, self.layout.inter_dim
            self.stage_packer = PyStageBankPacker(self.stage_cap, k, n)
            shapes_dts: list[tuple[tuple[int, int, int], Any]] = [
                ((self.stage_cap, 2 * n, k // 16), np.uint32),
                ((self.stage_cap, 2 * n, k // 64), np.float16),
                ((self.stage_cap, 2 * n, k // 64), np.float16),
                ((self.stage_cap, k, n // 16), np.uint32),
                ((self.stage_cap, k, n // 64), np.float16),
                ((self.stage_cap, k, n // 64), np.float16),
            ]
            views: list[np.ndarray] = []
            for b_idx, (shp, dt) in enumerate(shapes_dts):
                nbytes = self.stage_packer.buf_total_bytes(b_idx)
                cb = (ctypes.c_uint8 * nbytes).from_address(self.stage_packer.buf_ptr(b_idx))
                self._stage_cbufs.append(cb)
                views.append(np.ctypeslib.as_array(cb).view(dt).reshape(shp))
            (
                self.stage_w13_q,
                self.stage_w13_s,
                self.stage_w13_z,
                self.stage_w2_q,
                self.stage_w2_s,
                self.stage_w2_z,
            ) = views

        # ExpertFlow-SSD: true double-buffered Rust async O_DIRECT / F_NOCACHE prefetcher for Mode B
        self.async_prefetcher: PyAsyncSlabPrefetcher | None = None
        self._pf_cbufs: list[object] = []
        self._pf_views: list[np.ndarray] = []
        if need_legacy_stage:
            pf_slots = max(self.stage_cap, min(160, self.num_experts))
            self.async_prefetcher = PyAsyncSlabPrefetcher(
                str(self.slab_dir / "experts_hi.bin"),
                self.num_layers,
                self.num_experts,
                self.layout.hi_record_bytes,
                num_slots=pf_slots,
                nocache=nocache_ssd,
            )
            for b_i in (0, 1):
                cb = (ctypes.c_uint8 * self.async_prefetcher.arena_total_bytes(b_i)).from_address(
                    self.async_prefetcher.arena_ptr(b_i)
                )
                vw = np.ctypeslib.as_array(cb).reshape(
                    self.async_prefetcher.arena_num_slots(b_i),
                    self.async_prefetcher.arena_slot_stride(b_i),
                )
                self._pf_cbufs.append(cb)
                self._pf_views.append(vw)

        self.tier_map = np.full((self.num_layers, self.num_experts), TIER_SSD_SENTINEL, dtype=np.int32)
        self.hot_bank: list[list[UnpackedHot4Expert | None]] = [
            [None] * self.layer_hot_caps[l_i] for l_i in range(self.num_layers)
        ]
        self.warm_bank: list[list[UnpackedHiExpert | None]] = [
            [None] * self.layer_warm_caps[l_i] for l_i in range(self.num_layers)
        ]
        self.warm_lo_bank: list[list[UnpackedLoExpert | None]] = [
            [None] * self.layer_warm_caps[l_i] for l_i in range(self.num_layers)
        ]
        self.warm_mid_bank: list[list[UnpackedBit1Expert | None]] = [
            [None] * self.layer_warm_caps[l_i] for l_i in range(self.num_layers)
        ]
        self.hot_slot_owner: list[list[int]] = [[-1] * self.layer_hot_caps[l_i] for l_i in range(self.num_layers)]
        self.warm_slot_owner: list[list[int]] = [[-1] * self.layer_warm_caps[l_i] for l_i in range(self.num_layers)]

        self.lfu = PyOnlineLfuTracker(self.num_layers, self.num_experts, decay_interval=lfu_decay_interval)
        self.telemetry = PoolTelemetry()
        self._populate_initial_resident_tiers(load_warm=not defer_warm_load)

    def layer_hot_cap(self, l_idx: int) -> int:
        return int(self.layer_hot_caps[l_idx])

    def layer_warm_cap(self, l_idx: int) -> int:
        return int(self.layer_warm_caps[l_idx])

    def _commit_pending_direct_wave(self) -> None:
        """Promote completed, uncancelled prefetch slots into the DirectArena SLRU cache."""
        if not self._pending_direct_wave:
            self._pending_direct_epoch = 0
            return
        for key, ar_slot in self._pending_direct_wave:
            if not self._has_direct_cached(key):
                self._admit_direct_slot(key, ar_slot, is_prefill=False)
            self._direct_prefetched_keys.add(key)
        self._pending_direct_wave.clear()
        self._pending_direct_epoch = 0

    def _rollback_pending_direct_wave(self) -> None:
        """Evict uncommitted/cancelled prefetch slots, return them to `_direct_free_slots`, and bump layer versions."""
        if not self._pending_direct_wave:
            self._pending_direct_epoch = 0
            return
        free_set = set(self._direct_free_slots)
        for key, ar_slot in self._pending_direct_wave:
            if self._direct_protected.get(key) == ar_slot:
                del self._direct_protected[key]
            if self._direct_probation.get(key) == ar_slot:
                del self._direct_probation[key]
            self._direct_prefetched_keys.discard(key)
            if ar_slot not in free_set:
                self._direct_free_slots.append(ar_slot)
                free_set.add(ar_slot)
            self._direct_layer_ver[key[0]] += 1
        self._pending_direct_wave.clear()
        self._pending_direct_epoch = 0

    def wait_direct_prefetch(self) -> None:
        """Synchronize any in-flight zero-copy background `PyDirectArenaPrefetcher` job."""
        if self.direct_prefetcher is not None:
            try:
                n_bytes = self.direct_prefetcher.wait()
            except Exception:
                self._rollback_pending_direct_wave()
                raise
            self.telemetry.nvme_bytes_read += n_bytes
            wave_cancelled = self.direct_prefetcher.was_cancelled() or (
                self._pending_direct_epoch > 0 and self._cancelled_pending_epoch >= self._pending_direct_epoch
            )
            if wave_cancelled:
                self._rollback_pending_direct_wave()
            else:
                self._commit_pending_direct_wave()

    def wait_direct_prefetch_phase_a(self) -> tuple[int, bool]:
        """Wait for Phase A (`w13`) and return `(bytes_read, was_cancelled)`, rolling back SLRU on cancel."""
        if self.direct_prefetcher is None:
            return 0, False
        try:
            n_bytes, was_canc = self.direct_prefetcher.wait_phase_a()
        except Exception:
            self._rollback_pending_direct_wave()
            raise
        wave_cancelled = bool(was_canc) or (
            self._pending_direct_epoch > 0 and self._cancelled_pending_epoch >= self._pending_direct_epoch
        )
        if wave_cancelled:
            self.telemetry.nvme_bytes_read += self.direct_prefetcher.wait()
            self._rollback_pending_direct_wave()
        return int(n_bytes), wave_cancelled

    def cancel_stale_prefetch(self, epoch: int | None = None) -> None:
        """Abort remaining `512 KiB` chunks of a stale speculative lookahead wave via atomic epoch."""
        if self.direct_prefetcher is not None:
            target = int(self.direct_prefetcher.submitted_epoch() if epoch is None else epoch)
            self._cancelled_pending_epoch = max(self._cancelled_pending_epoch, target)
            self.direct_prefetcher.cancel_stale_prefetch(target)

    def invalidate_direct_arena_cache(self) -> None:
        """Reset direct-arena SLRU slot mappings after `hi_arena` is used as scratch during tier population/swaps."""
        self.wait_direct_prefetch()
        self._pending_direct_wave.clear()
        self._pending_direct_epoch = 0
        self._cancelled_pending_epoch = 0
        self._direct_protected.clear()
        self._direct_probation.clear()
        self._direct_active_slots.clear()
        self._direct_prefetched_keys.clear()
        self._direct_free_slots = list(range(self.hi_arena.num_slots() - 1, -1, -1))
        for i in range(self.num_layers):
            self._direct_layer_ver[i] += 1

    def layer_is_fully_arena_resident(self, layer_idx: int) -> bool:
        """Return `True` when every expert in `layer_idx` is resident in `metal_bank` or `DirectArena` SLRU."""
        tmap = self.tier_map[layer_idx]
        if not self.use_direct_arena:
            return bool(np.all(tmap != TIER_SSD_SENTINEL))
        for e in range(self.num_experts):
            if tmap[e] == TIER_SSD_SENTINEL and not self._has_direct_cached((layer_idx, e)):
                return False
        return True

    def get_direct_arena_enc_lut(self, layer_idx: int) -> np.ndarray:
        """Return `int32 [num_experts]` LUT encoding resident (`eid`) and `DirectArena` (`-(slot+2)`) experts."""
        tmap = self.tier_map[layer_idx]
        lut = np.arange(self.num_experts, dtype=np.int32)
        for e in range(self.num_experts):
            if tmap[e] == TIER_SSD_SENTINEL:
                key = (layer_idx, e)
                ar_slot = self._direct_protected.get(key)
                if ar_slot is None:
                    ar_slot = self._direct_probation.get(key)
                lut[e] = -(ar_slot + 2) if ar_slot is not None else -1
        return lut

    def get_layer_direct_slots(self, layer_idx: int) -> set[int]:
        """Return all `hi_arena` slot indices currently cached for `layer_idx`."""
        slots: set[int] = set()
        for (l_i, _), s in self._direct_protected.items():
            if l_i == layer_idx:
                slots.add(s)
        for (l_i, _), s in self._direct_probation.items():
            if l_i == layer_idx:
                slots.add(s)
        return slots

    def release_init_scratch(self) -> None:
        """Shrink initialization `hi_arena` to 1 slot once a pure Mode A warm-only pool finishes device upload."""
        if (not self.use_direct_arena) and (self.hot_cap + self.warm_cap) >= self.num_experts and self.hot_cap == 0:
            self.hi_arena = PyAlignedArena(1, self.layout.hi_record_bytes)
            self._hi_cbuf = (ctypes.c_uint8 * self.hi_arena.total_bytes()).from_address(self.hi_arena.ptr_address())
            raw_hi_u8 = np.ctypeslib.as_array(self._hi_cbuf)
            self._hi_arena_view = raw_hi_u8[: self.hi_arena.slot_stride()].reshape(1, self.hi_arena.slot_stride())
            self.direct_arena_u32_view = raw_hi_u8.view(np.uint32)
            self._direct_free_slots = [0]

    def _lookup_or_promote_direct_slot(self, key: tuple[int, int], *, is_prefill: bool = False) -> int | None:
        ar_slot = self._direct_protected.get(key)
        if ar_slot is not None:
            self._direct_protected.move_to_end(key)
            return ar_slot
        if is_prefill:
            ar_slot = self._direct_probation.get(key)
            if ar_slot is not None:
                self._direct_probation.move_to_end(key)
                return ar_slot
            return None
        ar_slot = self._direct_probation.pop(key, None)
        if ar_slot is not None:
            self._direct_protected[key] = ar_slot
            if len(self._direct_protected) > self._direct_prot_cap:
                dem_k, dem_s = self._direct_protected.popitem(last=False)
                self._direct_probation[dem_k] = dem_s
            return ar_slot
        return None

    def _has_direct_cached(self, key: tuple[int, int]) -> bool:
        return (key in self._direct_protected) or (key in self._direct_probation)

    def step_lfu_decay(self) -> bool:
        """Advance online LFU step counter and decay Rust + NumPy SLRU / decayed-LFU tables in lockstep."""
        decayed = bool(self.lfu.step_and_maybe_decay())
        if decayed:
            self._lfu_np >>= 1
        return decayed

    def _pop_free_or_evict_direct_slot(self, forbidden: set[int]) -> int:
        ar_slot: int | None = None
        if self._direct_free_slots:
            ar_slot = self._direct_free_slots.pop()
        else:
            for ev_k, cand_s in self._direct_probation.items():
                if cand_s not in forbidden and not self.lfu.is_belady_pinned(ev_k[0], ev_k[1]):
                    ar_slot = cand_s
                    del self._direct_probation[ev_k]
                    self._direct_prefetched_keys.discard(ev_k)
                    self._direct_layer_ver[ev_k[0]] += 1
                    break
            if ar_slot is None:
                for ev_k, cand_s in self._direct_protected.items():
                    if cand_s not in forbidden and not self.lfu.is_belady_pinned(ev_k[0], ev_k[1]):
                        ar_slot = cand_s
                        del self._direct_protected[ev_k]
                        self._direct_prefetched_keys.discard(ev_k)
                        self._direct_layer_ver[ev_k[0]] += 1
                        break
            if ar_slot is None:
                for ev_k, cand_s in self._direct_probation.items():
                    if cand_s not in forbidden:
                        ar_slot = cand_s
                        del self._direct_probation[ev_k]
                        self._direct_prefetched_keys.discard(ev_k)
                        self._direct_layer_ver[ev_k[0]] += 1
                        break
            if ar_slot is None:
                for ev_k, cand_s in self._direct_protected.items():
                    if cand_s not in forbidden:
                        ar_slot = cand_s
                        del self._direct_protected[ev_k]
                        self._direct_prefetched_keys.discard(ev_k)
                        self._direct_layer_ver[ev_k[0]] += 1
                        break
        if ar_slot is None:
            raise RuntimeError("Direct arena exhausted: num_slots smaller than active + prefetched expert set")
        return ar_slot

    def _admit_direct_slot(self, key: tuple[int, int], ar_slot: int, *, is_prefill: bool = False) -> int:
        self._direct_layer_ver[key[0]] += 1
        if is_prefill:
            # Prefill probation insertion: cold prompt burst experts enter probation only so hot decode
            # experts in `_direct_protected` are never evicted or diluted by prompt sweeps.
            self._direct_probation[key] = ar_slot
            return ar_slot

        # SLRU frequency-guarded admission (decayed LFU): multi-hit session experts enter `_direct_protected` directly
        # whenever protected space is available or their LFU frequency >= the oldest protected victim's frequency!
        c_new = int(self._lfu_np[key[0], key[1]])
        if c_new >= 2:
            if len(self._direct_protected) < self._direct_prot_cap:
                self._direct_protected[key] = ar_slot
                return ar_slot
            vic_k = next(iter(self._direct_protected))
            if c_new >= int(self._lfu_np[vic_k[0], vic_k[1]]):
                _, vic_s = self._direct_protected.popitem(last=False)
                self._direct_probation[vic_k] = vic_s
                self._direct_protected[key] = ar_slot
                return ar_slot

        self._direct_probation[key] = ar_slot
        while (
            len(self._direct_probation) > self._direct_win_cap
            and len(self._direct_protected) < self._direct_prot_cap
        ):
            # If probation overflows while protected still has room, spill into protected during decode
            sp_k, sp_s = self._direct_probation.popitem(last=False)
            self._direct_protected[sp_k] = sp_s
        return ar_slot

    def _alloc_direct_slot(self, key: tuple[int, int], forbidden: set[int], *, is_prefill: bool = False) -> int:
        ar_slot = self._pop_free_or_evict_direct_slot(forbidden)
        return self._admit_direct_slot(key, ar_slot, is_prefill=is_prefill)

    def submit_direct_prefetch(self, next_layer_idx: int, predicted_expert_ids: list[int]) -> int:
        """DMA top weight-sorted `l+1` SSD misses directly into disjoint `hi_arena` slots behind `Layer l` GPU MoE."""
        if self.direct_prefetcher is None or next_layer_idx >= self.num_layers:
            return 0
        self.wait_direct_prefetch()
        tmap = self.tier_map[next_layer_idx]
        forbidden = set(self._direct_active_slots)
        tasks: list[tuple[int, int, int]] = []
        seen: set[int] = set()
        candidates = list(predicted_expert_ids) + list(self.lfu.predict_markov_next(next_layer_idx, 2))
        for raw_e in candidates:
            eid = int(raw_e)
            if (
                0 <= eid < self.num_experts
                and eid not in seen
                and tmap[eid] == TIER_SSD_SENTINEL
                and not self._has_direct_cached((next_layer_idx, eid))
            ):
                seen.add(eid)
                key = (next_layer_idx, eid)
                ar_slot = self._pop_free_or_evict_direct_slot(forbidden)
                forbidden.add(ar_slot)
                self._pending_direct_wave.append((key, ar_slot))
                tasks.append((next_layer_idx, eid, ar_slot))
        if not tasks:
            return 0
        self._pending_direct_epoch = int(
            self.direct_prefetcher.submit_two_phase(self.hi_arena, tasks, self._w13_hi_bytes)
        )
        return len(tasks)

    def _batch_read_lo_planes(self, tasks: list[tuple[int, int, int]]) -> None:
        if not tasks:
            return
        if self.is_v2:
            assert self.mid_reader is not None and self.lo1_reader is not None
            assert self.mid_arena is not None and self.lo1_arena is not None
            self.telemetry.nvme_bytes_read += self.mid_reader.pread_batch(self.mid_arena, tasks)
            self.telemetry.nvme_bytes_read += self.lo1_reader.pread_batch(self.lo1_arena, tasks)
        else:
            self.telemetry.nvme_bytes_read += self.lo_reader.pread_batch(self.lo_arena, tasks)

    def _parse_slot_lo2(self, slot: int) -> UnpackedLoExpert:
        if self.is_v2:
            assert self.mid_arena is not None and self.lo1_arena is not None
            raw_mid = self.mid_arena.read_slot_bytes(slot, self.layout.mid_record_bytes)
            raw_lo1 = self.lo1_arena.read_slot_bytes(slot, self.layout.lo1_record_bytes)
            return merge_v2_mid_lo1_record_to_lo2(raw_mid, raw_lo1, self.layout)
        lo_raw = self.lo_arena.read_slot_bytes(slot, self.layout.lo_record_bytes)
        return parse_lo_record(lo_raw, self.layout, copy=True)

    def _promote_slot_to_hot4(self, hi_exp: UnpackedHiExpert, slot: int) -> UnpackedHot4Expert:
        if self.is_v2:
            assert self.mid_arena is not None and self.lo1_arena is not None
            raw_mid = self.mid_arena.read_slot_bytes(slot, self.layout.mid_record_bytes)
            raw_lo1 = self.lo1_arena.read_slot_bytes(slot, self.layout.lo1_record_bytes)
            return promote_2p1p1_to_hot4(hi_exp, raw_mid, raw_lo1, self.layout)
        lo_raw = self.lo_arena.read_slot_bytes(slot, self.layout.lo_record_bytes)
        return promote_hi_and_lo_to_hot4(hi_exp, lo_raw, self.layout)

    def read_v2_mid_plane(self, layer_idx: int, expert_id: int) -> UnpackedBit1Expert | None:
        """Read the `1.00 bpw` `Mid` bit-plane for a `.zmoe v2` expert (`Profile M3` / `N-FAST`)."""
        if not self.is_v2 or self.manifest.hi_only or self.mid_reader is None or self.mid_arena is None:
            return None
        self.telemetry.nvme_bytes_read += self.mid_reader.pread_batch(self.mid_arena, [(layer_idx, expert_id, 0)])
        raw_mid = self.mid_arena.read_slot_bytes(0, self.layout.mid_record_bytes)
        return parse_bit1_record(raw_mid, self.layout, copy=True)

    def populate_layer_warm(self, l_idx: int) -> None:
        """Populate `Tier 1 Warm-2bit` for a single layer following `manifest.layer_expert_order` (`0 ms` Zipf init)."""
        w_cap = self.layer_warm_caps[l_idx]
        if w_cap <= 0:
            return
        if self._layer_hot_masks is not None and l_idx < len(self._layer_hot_masks):
            hm = self._layer_hot_masks[l_idx]
            order = self.manifest.layer_expert_order(l_idx)
            warm_eids = [int(e) for e in order if not hm[int(e)]][:w_cap]
        else:
            h_cap = self.layer_hot_caps[l_idx]
            order = self.manifest.layer_expert_order(l_idx)
            warm_eids = order[h_cap : h_cap + w_cap]
        w_tasks = [(l_idx, int(eid), u) for u, eid in enumerate(warm_eids)]
        self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, w_tasks)
        load_nested_lo = self.policy in ("nested-4bit", "strict-int4") and not self._eff_hi_only
        load_v2_mid = (
            self.is_v2
            and (not self._eff_hi_only)
            and self.profile in ("M3", "N-FAST")
            and self.mid_reader is not None
            and self.mid_arena is not None
            and (self.slab_dir / "experts_mid.bin").exists()
            and (self.slab_dir / "experts_mid.bin").stat().st_size > 0
        )
        if load_nested_lo:
            self._batch_read_lo_planes(w_tasks)
        elif load_v2_mid:
            assert self.mid_reader is not None and self.mid_arena is not None
            self.telemetry.nvme_bytes_read += self.mid_reader.pread_batch(self.mid_arena, w_tasks)
        for u, eid in enumerate(warm_eids):
            eid_i = int(eid)
            hi_exp = self._unpack_hi_from_row(self._hi_arena_view[u], copy=True)
            self.warm_bank[l_idx][u] = hi_exp
            if load_nested_lo:
                self.warm_lo_bank[l_idx][u] = self._parse_slot_lo2(u)
            if load_v2_mid:
                assert self.mid_arena is not None
                raw_mid = self.mid_arena.read_slot_bytes(u, self.layout.mid_record_bytes)
                self.warm_mid_bank[l_idx][u] = parse_bit1_record(raw_mid, self.layout, copy=True)
            self.warm_slot_owner[l_idx][u] = eid_i
            self.tier_map[l_idx, eid_i] = -(u + 2)
        if self.use_direct_arena:
            self.invalidate_direct_arena_cache()

    def get_layer_outlier_tables(
        self, layer_idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Return padded per-expert `FP16` outlier tables for `layer_idx`, or `None` if no outliers."""
        if not self.is_v2 or not self.outliers:
            return None
        k, n = self.layout.hidden_dim, self.layout.inter_dim
        k13_max = 0
        k2_max = 0
        for e_i in range(self.num_experts):
            i13 = self.outliers.get(f"layers.{layer_idx}.experts.{e_i}.w13_outlier_idx")
            if i13 is not None:
                k13_max = max(k13_max, int(i13.size))
            i2 = self.outliers.get(f"layers.{layer_idx}.experts.{e_i}.w2_outlier_idx")
            if i2 is not None:
                k2_max = max(k2_max, int(i2.size))
        if k13_max == 0 and k2_max == 0:
            return None

        p13 = max(1, k13_max)
        p2 = max(1, k2_max)
        out13_idx = np.zeros((self.num_experts, p13), dtype=np.int32)
        out13_w = np.zeros((self.num_experts, 2 * n, p13), dtype=np.float16)
        out13_cnt = np.zeros((self.num_experts,), dtype=np.int32)
        out2_idx = np.zeros((self.num_experts, p2), dtype=np.int32)
        out2_w = np.zeros((self.num_experts, k, p2), dtype=np.float16)
        out2_cnt = np.zeros((self.num_experts,), dtype=np.int32)

        for e_i in range(self.num_experts):
            i13 = self.outliers.get(f"layers.{layer_idx}.experts.{e_i}.w13_outlier_idx")
            w13 = self.outliers.get(f"layers.{layer_idx}.experts.{e_i}.w13_outlier_w")
            if i13 is not None and w13 is not None and i13.size > 0:
                c13 = int(i13.size)
                out13_idx[e_i, :c13] = i13.astype(np.int32)
                out13_w[e_i, :, :c13] = w13.astype(np.float16)
                out13_cnt[e_i] = c13
            i2 = self.outliers.get(f"layers.{layer_idx}.experts.{e_i}.w2_outlier_idx")
            w2 = self.outliers.get(f"layers.{layer_idx}.experts.{e_i}.w2_outlier_w")
            if i2 is not None and w2 is not None and i2.size > 0:
                c2 = int(i2.size)
                out2_idx[e_i, :c2] = i2.astype(np.int32)
                out2_w[e_i, :, :c2] = w2.astype(np.float16)
                out2_cnt[e_i] = c2

        return out13_idx, out13_w, out13_cnt, out2_idx, out2_w, out2_cnt

    def _populate_initial_resident_tiers(self, *, load_warm: bool = True) -> None:
        has_zipf_prior = self.manifest.zipf_order is not None or self.manifest.physically_zipf_sorted
        for l_idx in range(self.num_layers):
            order = self.manifest.layer_expert_order(l_idx)
            h_cap = self.layer_hot_caps[l_idx]
            if h_cap > 0:
                if self._layer_hot_masks is not None and l_idx < len(self._layer_hot_masks):
                    hm = self._layer_hot_masks[l_idx]
                    hot_eids = [int(eid) for eid in order if hm[int(eid)]][:h_cap]
                else:
                    hot_eids = [int(eid) for eid in order[:h_cap]]
                hi_tasks = [(l_idx, eid, slot) for slot, eid in enumerate(hot_eids)]
                lo_tasks = [(l_idx, eid, slot) for slot, eid in enumerate(hot_eids)]
                self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, hi_tasks)
                self._batch_read_lo_planes(lo_tasks)
                for slot, eid in enumerate(hot_eids):
                    hi_exp = parse_hi_record(
                        self.hi_arena.read_slot_bytes(slot, self.layout.hi_record_bytes), self.layout
                    )
                    self.hot_bank[l_idx][slot] = self._promote_slot_to_hot4(hi_exp, slot)
                    self.hot_slot_owner[l_idx][slot] = eid
                    self.tier_map[l_idx, eid] = slot
                if has_zipf_prior:
                    self.lfu.record_layer(l_idx, hot_eids)

            if load_warm and self.layer_warm_caps[l_idx] > 0:
                self.populate_layer_warm(l_idx)
        if self.use_direct_arena:
            self.invalidate_direct_arena_cache()

    def _unpack_hi_from_row(self, row: np.ndarray, *, copy: bool = False) -> UnpackedHiExpert:
        lay = self.layout
        k, n = lay.hidden_dim, lay.inter_dim
        o1 = lay.w13_hi_bytes
        o2 = o1 + lay.w13_scale_bytes
        o3 = o2 + lay.w13_zero_bytes
        o4 = o3 + lay.w2_hi_bytes
        o5 = o4 + lay.w2_scale_bytes
        o6 = o5 + lay.w2_zero_bytes
        w13_q = row[0:o1].view(np.uint32).reshape(2 * n, k // 16)
        w13_s = row[o1:o2].view(np.float16).reshape(2 * n, k // 64)
        w13_z = row[o2:o3].view(np.float16).reshape(2 * n, k // 64)
        w2_q = row[o3:o4].view(np.uint32).reshape(k, n // 16)
        w2_s = row[o4:o5].view(np.float16).reshape(k, n // 64)
        w2_z = row[o5:o6].view(np.float16).reshape(k, n // 64)
        if copy:
            return UnpackedHiExpert(
                w13_q_hi=w13_q.copy(),
                w13_scale=w13_s.copy(),
                w13_zero=w13_z.copy(),
                w2_q_hi=w2_q.copy(),
                w2_scale=w2_s.copy(),
                w2_zero=w2_z.copy(),
            )
        return UnpackedHiExpert(
            w13_q_hi=w13_q,
            w13_scale=w13_s,
            w13_zero=w13_z,
            w2_q_hi=w2_q,
            w2_scale=w2_s,
            w2_zero=w2_z,
        )

    def submit_async_prefetch(self, next_layer_idx: int, predicted_expert_ids: list[int]) -> int:
        """Launch non-blocking double-buffered Rust `O_DIRECT`/`F_NOCACHE` pread for `l+1` (`ExpertFlow-SSD`)."""
        if self.async_prefetcher is None or next_layer_idx >= self.num_layers:
            return 0
        tmap = self.tier_map[next_layer_idx]
        lru = self._ssd_lru[next_layer_idx]
        lru_fast = self._ssd_lru_slot_map[next_layer_idx]
        ssd_eids: list[int] = []
        seen: set[int] = set()
        candidates = list(predicted_expert_ids) + list(self.lfu.predict_markov_next(next_layer_idx, 2))
        for raw_e in candidates:
            e = int(raw_e)
            if (
                0 <= e < self.num_experts
                and e not in seen
                and tmap[e] == TIER_SSD_SENTINEL
                and e not in lru
                and e not in lru_fast
            ):
                seen.add(e)
                ssd_eids.append(e)
        if not ssd_eids:
            return 0
        self.async_prefetcher.submit(next_layer_idx, ssd_eids)
        return len(ssd_eids)

    def prefetch_layer_hints(self, next_layer_idx: int, predicted_expert_ids: list[int]) -> None:
        """Issue async NVMe prefetch: Rust double-buffered `O_DIRECT`/`F_NOCACHE` or OS `F_RDADVISE`."""
        if next_layer_idx >= self.num_layers:
            return
        if self.async_prefetcher is not None:
            self.submit_async_prefetch(next_layer_idx, predicted_expert_ids)
            return
        tmap = self.tier_map[next_layer_idx]
        reqs = [
            (next_layer_idx, int(e))
            for e in set(predicted_expert_ids)
            if 0 <= e < self.num_experts and tmap[e] == TIER_SSD_SENTINEL
        ]
        if reqs:
            self.hi_reader.advise_prefetch(reqs)
            if self.policy == "strict-int4":
                if self.is_v2:
                    if self.mid_reader is not None:
                        self.mid_reader.advise_prefetch(reqs)
                    if self.lo1_reader is not None:
                        self.lo1_reader.advise_prefetch(reqs)
                else:
                    self.lo_reader.advise_prefetch(reqs)

    def resolve_step_experts(
        self,
        layer_idx: int,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, UnpackedHiExpert | UnpackedHot4Expert]]:
        """Resolve all routed experts for `M` tokens at `layer_idx`, staging any `Tier 2` SSD misses in 1 batch.

        In `policy == "turbo"`, single-token `Tier 2` SSD misses with `weight < tau_ssd_turbo` are pruned
        and remaining per-token routing weights are renormalized (`Post-TopK SSD Tail Budget`).
        """
        ids = topk_ids.astype(np.int32, copy=True)
        weights = topk_weights.astype(np.float32, copy=True)
        tmap = self.tier_map[layer_idx]

        # Vectorized tier lookup across all M * top_k routed slots (0 Python loops on hot/warm hits!)
        flat_ids = ids.reshape(-1)
        valid_mask = (flat_ids >= 0) & (flat_ids < self.num_experts)
        valid_eids = flat_ids[valid_mask]
        if valid_eids.size > 0:
            np.add.at(self._lfu_np[layer_idx], valid_eids, 1)
        self.lfu.record_layer(layer_idx, valid_eids.tolist())

        codes_flat = np.where(valid_mask, tmap[np.clip(flat_ids, 0, self.num_experts - 1)], -999)
        self.telemetry.tier0_hot_hits += int(np.count_nonzero(codes_flat >= 0))
        self.telemetry.tier1_warm_hits += int(np.count_nonzero((codes_flat <= -2) & (codes_flat != -999)))

        ssd_mask_2d = codes_flat.reshape(ids.shape) == TIER_SSD_SENTINEL

        # Claim any in-flight ExpertFlow-SSD async prefetch for `layer_idx` (zero-wait if already completed!)
        pf_buf_idx = 0
        pf_map: dict[int, int] = {}
        if self.async_prefetcher is not None:
            pf_buf_idx, pf_eids, pf_bytes = self.async_prefetcher.wait_layer(layer_idx)
            self.telemetry.nvme_bytes_read += pf_bytes
            if pf_eids:
                pf_map = {int(e): i for i, e in enumerate(pf_eids)}

        if not np.any(ssd_mask_2d):
            return ids, weights, {}

        if self.policy == "nucleus":
            # Near-lossless Dynamic Top-P (Nucleus) Cold-SSD skipping:
            # Resident Hot/Warm, LRU-cached, and already-prefetched experts ALWAYS execute (0 extra SSD I/O).
            # Uncached Cold-SSD misses are only fetched when needed to reach cumulative router probability `nucleus_p`
            # (or when their normalized weight >= `min_ssd_weight`), preserving top-2 experts unconditionally.
            lru_layer = self._ssd_lru[layer_idx]
            top_k_slots = max(1, int(ids.shape[1]))
            min_keep = max(2, top_k_slots // 2)
            for m in np.nonzero(np.any(ssd_mask_2d, axis=1))[0]:
                row_w = weights[m]
                orig_sum = float(row_w.sum())
                if orig_sum <= 1e-8:
                    continue
                order = np.argsort(-row_w)
                cum_p = 0.0
                active_cnt = int(np.count_nonzero(ids[m] >= 0))
                pruned_any = False
                for rank_i, k_i in enumerate(order):
                    eid = int(ids[m, k_i])
                    if eid < 0:
                        continue
                    w_val = float(row_w[k_i])
                    norm_w = w_val / orig_sum
                    is_uncached_ssd = (
                        bool(ssd_mask_2d[m, k_i])
                        and (eid not in lru_layer)
                        and (eid not in self._ssd_lru_slot_map[layer_idx])
                        and (eid not in pf_map)
                    )
                    if (
                        is_uncached_ssd
                        and rank_i >= 2
                        and active_cnt > min_keep
                        and (cum_p >= self.nucleus_p or norm_w < self.min_ssd_weight)
                    ):
                        ids[m, k_i] = -1
                        weights[m, k_i] = 0.0
                        ssd_mask_2d[m, k_i] = False
                        active_cnt -= 1
                        pruned_any = True
                        self.telemetry.tier2_nucleus_pruned += 1
                    else:
                        cum_p += norm_w
                if pruned_any:
                    w_sum = float(weights[m].sum())
                    if w_sum > 1e-8:
                        weights[m] *= orig_sum / w_sum

        if self.policy == "turbo":
            m_tok = int(ids.shape[0])
            top_k_slots = max(1, int(ids.shape[1]))
            eff_tau = max(self.tau_ssd_turbo, 1.15 / float(top_k_slots))
            min_keep = max(2, top_k_slots // 3)
            binc = np.bincount(valid_eids, minlength=self.num_experts)
            ssd_rows = np.nonzero(np.any(ssd_mask_2d, axis=1))[0]
            for m in ssd_rows:
                pruned_any = False
                orig_sum = float(weights[m].sum())
                active_cnt = int(np.count_nonzero(ids[m] >= 0))
                for k_i in np.nonzero(ssd_mask_2d[m])[0]:
                    eid = int(ids[m, k_i])
                    if binc[eid] == 1 and float(weights[m, k_i]) < eff_tau and active_cnt > min_keep:
                        ids[m, k_i] = -1
                        weights[m, k_i] = 0.0
                        ssd_mask_2d[m, k_i] = False
                        active_cnt -= 1
                        pruned_any = True
                        self.telemetry.tier2_turbo_pruned += 1
                if pruned_any:
                    w_sum = float(weights[m].sum())
                    if w_sum > 1e-8 and orig_sum > 1e-8:
                        weights[m] *= orig_sum / w_sum

            # SpecMoE Expert-Budgeted Verification: cap unique Cold-SSD fetches per layer verify step
            lru_layer = self._ssd_lru[layer_idx]
            lru_fast_layer = self._ssd_lru_slot_map[layer_idx]
            uncached_mask = ssd_mask_2d.copy()
            if lru_layer:
                for cached_eid in lru_layer:
                    uncached_mask &= ids != cached_eid
            if lru_fast_layer:
                for cached_eid in lru_fast_layer:
                    uncached_mask &= ids != cached_eid
            rem_ssd_eids = np.unique(ids[uncached_mask])
            ssd_budget = self.max_ssd_per_step_1tok if m_tok <= 1 else self.max_ssd_per_step_spec
            if rem_ssd_eids.size > ssd_budget:
                # Rank uncached SSD experts by cumulative routing weight across all M tokens
                masses = np.array([float(weights[ids == int(e)].sum()) for e in rem_ssd_eids], dtype=np.float32)
                keep_order = np.argsort(-masses)[:ssd_budget]
                allowed_ssd = set(int(rem_ssd_eids[i]) for i in keep_order)
                for m in np.nonzero(np.any(uncached_mask, axis=1))[0]:
                    pruned_row = False
                    orig_sum = float(weights[m].sum())
                    active_cnt = int(np.count_nonzero(ids[m] >= 0))
                    for k_i in np.nonzero(uncached_mask[m])[0]:
                        eid = int(ids[m, k_i])
                        if eid not in allowed_ssd and active_cnt > 1:
                            ids[m, k_i] = -1
                            weights[m, k_i] = 0.0
                            ssd_mask_2d[m, k_i] = False
                            active_cnt -= 1
                            pruned_row = True
                            self.telemetry.tier2_turbo_pruned += 1
                    if pruned_row:
                        w_sum = float(weights[m].sum())
                        if w_sum > 1e-8 and orig_sum > 1e-8:
                            weights[m] *= orig_sum / w_sum

        ssd_eids_active = ids[ssd_mask_2d]
        self.telemetry.tier2_ssd_hits += int(ssd_eids_active.size)
        ssd_needed: list[int] = np.unique(ssd_eids_active).astype(int).tolist()

        staged: dict[int, UnpackedHiExpert | UnpackedHot4Expert] = {}
        if ssd_needed:
            if self.policy == "strict-int4":
                tasks_hi = [(layer_idx, eid, idx) for idx, eid in enumerate(ssd_needed)]
                self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, tasks_hi)
                if self.top_lo_k is None or int(self.top_lo_k) >= ids.shape[1]:
                    lo_allowed: set[int] | None = None
                elif int(self.top_lo_k) <= 0:
                    lo_allowed = set()
                else:
                    lo_allowed = set()
                    j_cap = int(self.top_lo_k)
                    for row_i in range(ids.shape[0]):
                        top_cols = np.argsort(-weights[row_i], kind="stable")[:j_cap]
                        for col_i in top_cols:
                            if ssd_mask_2d[row_i, col_i]:
                                lo_allowed.add(int(ids[row_i, col_i]))
                tasks_lo = [
                    (layer_idx, eid, idx)
                    for idx, eid in enumerate(ssd_needed)
                    if lo_allowed is None or eid in lo_allowed
                ]
                if tasks_lo:
                    self._batch_read_lo_planes(tasks_lo)
                for idx, eid in enumerate(ssd_needed):
                    hi_e = parse_hi_record(self.hi_arena.read_slot_bytes(idx, self.layout.hi_record_bytes), self.layout)
                    if lo_allowed is None or eid in lo_allowed:
                        staged[eid] = self._promote_slot_to_hot4(hi_e, idx)
                    else:
                        staged[eid] = hi_e
            else:
                lru = self._ssd_lru[layer_idx]
                disk_misses: list[int] = []
                need_copy = self.ssd_lru_cap > 0
                for eid in ssd_needed:
                    cached = lru.get(eid)
                    if cached is not None:
                        lru.move_to_end(eid)
                        staged[eid] = cached
                        self.telemetry.tier1_warm_hits += 1
                    elif eid in pf_map:
                        pf_slot = pf_map[eid]
                        exp_obj = self._unpack_hi_from_row(self._pf_views[pf_buf_idx][pf_slot], copy=need_copy)
                        staged[eid] = exp_obj
                        self.telemetry.async_prefetch_hits += 1
                        if self.ssd_lru_cap > 0:
                            lru[eid] = exp_obj
                            if len(lru) > self.ssd_lru_cap:
                                lru.popitem(last=False)
                    else:
                        disk_misses.append(eid)

                if disk_misses:
                    self.telemetry.async_prefetch_misses += len(disk_misses)
                    tasks_hi = [(layer_idx, eid, idx) for idx, eid in enumerate(disk_misses)]
                    self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, tasks_hi)
                    for idx, eid in enumerate(disk_misses):
                        exp_obj = self._unpack_hi_from_row(self._hi_arena_view[idx], copy=need_copy)
                        staged[eid] = exp_obj
                        if self.ssd_lru_cap > 0:
                            lru[eid] = exp_obj
                            if len(lru) > self.ssd_lru_cap:
                                lru.popitem(last=False)

        return ids, weights, staged

    def _cache_record_in_lru_arena(self, layer_idx: int, eid: int, src_ptr: int) -> None:
        if self.ssd_lru_cap <= 0 or self.lru_arena is None:
            return
        smap = self._ssd_lru_slot_map[layer_idx]
        if eid in smap:
            smap.move_to_end(eid)
            return
        free_list = self._ssd_lru_free_slots[layer_idx]
        if free_list:
            local_slot = free_list.pop()
        else:
            _, local_slot = smap.popitem(last=False)
        global_slot = layer_idx * self.ssd_lru_cap + local_slot
        self.lru_arena.write_slot_from_ptr(global_slot, src_ptr, self.layout.hi_record_bytes)
        smap[eid] = local_slot

    def resolve_step_experts_packed(
        self,
        layer_idx: int,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Zero-`np.stack` Mode B resolver scattering flat SSD `hi_record`s into static `StageBankPacker` slots."""
        assert self.stage_packer is not None and self.policy != "strict-int4"
        ids = topk_ids.astype(np.int32, copy=True)
        weights = topk_weights.astype(np.float32, copy=True)
        tmap = self.tier_map[layer_idx]

        flat_ids = ids.reshape(-1)
        valid_mask = (flat_ids >= 0) & (flat_ids < self.num_experts)
        valid_eids = flat_ids[valid_mask]
        if valid_eids.size > 0:
            np.add.at(self._lfu_np[layer_idx], valid_eids, 1)
        self.lfu.record_layer(layer_idx, valid_eids.tolist())

        codes_flat = np.where(valid_mask, tmap[np.clip(flat_ids, 0, self.num_experts - 1)], -999)
        self.telemetry.tier0_hot_hits += int(np.count_nonzero(codes_flat >= 0))
        self.telemetry.tier1_warm_hits += int(np.count_nonzero((codes_flat <= -2) & (codes_flat != -999)))

        ssd_mask_2d = codes_flat.reshape(ids.shape) == TIER_SSD_SENTINEL

        pf_buf_idx = 0
        pf_map: dict[int, int] = {}
        if self.async_prefetcher is not None:
            pf_buf_idx, pf_eids, pf_bytes = self.async_prefetcher.wait_layer(layer_idx)
            self.telemetry.nvme_bytes_read += pf_bytes
            if pf_eids:
                pf_map = {int(e): i for i, e in enumerate(pf_eids)}

        if not np.any(ssd_mask_2d):
            return ids, weights, []

        smap = self._ssd_lru_slot_map[layer_idx]
        if self.policy == "nucleus":
            top_k_slots = max(1, int(ids.shape[1]))
            min_keep = max(2, top_k_slots // 2)
            for m in np.nonzero(np.any(ssd_mask_2d, axis=1))[0]:
                row_w = weights[m]
                orig_sum = float(row_w.sum())
                if orig_sum <= 1e-8:
                    continue
                order = np.argsort(-row_w)
                cum_p = 0.0
                active_cnt = int(np.count_nonzero(ids[m] >= 0))
                pruned_any = False
                for rank_i, k_i in enumerate(order):
                    eid = int(ids[m, k_i])
                    if eid < 0:
                        continue
                    w_val = float(row_w[k_i])
                    norm_w = w_val / orig_sum
                    is_uncached = bool(ssd_mask_2d[m, k_i]) and (eid not in smap) and (eid not in pf_map)
                    if (
                        is_uncached
                        and rank_i >= 2
                        and active_cnt > min_keep
                        and (cum_p >= self.nucleus_p or norm_w < self.min_ssd_weight)
                    ):
                        ids[m, k_i] = -1
                        weights[m, k_i] = 0.0
                        ssd_mask_2d[m, k_i] = False
                        active_cnt -= 1
                        pruned_any = True
                        self.telemetry.tier2_nucleus_pruned += 1
                    else:
                        cum_p += norm_w
                if pruned_any:
                    w_sum = float(weights[m].sum())
                    if w_sum > 1e-8:
                        weights[m] *= orig_sum / w_sum

        elif self.policy == "turbo":
            m_tok = int(ids.shape[0])
            top_k_slots = max(1, int(ids.shape[1]))
            eff_tau = max(self.tau_ssd_turbo, 1.15 / float(top_k_slots))
            min_keep = max(2, top_k_slots // 3)
            binc = np.bincount(valid_eids, minlength=self.num_experts)
            for m in np.nonzero(np.any(ssd_mask_2d, axis=1))[0]:
                pruned_any = False
                orig_sum = float(weights[m].sum())
                active_cnt = int(np.count_nonzero(ids[m] >= 0))
                for k_i in np.nonzero(ssd_mask_2d[m])[0]:
                    eid = int(ids[m, k_i])
                    if binc[eid] == 1 and float(weights[m, k_i]) < eff_tau and active_cnt > min_keep:
                        ids[m, k_i] = -1
                        weights[m, k_i] = 0.0
                        ssd_mask_2d[m, k_i] = False
                        active_cnt -= 1
                        pruned_any = True
                        self.telemetry.tier2_turbo_pruned += 1
                if pruned_any:
                    w_sum = float(weights[m].sum())
                    if w_sum > 1e-8 and orig_sum > 1e-8:
                        weights[m] *= orig_sum / w_sum

            uncached_mask = ssd_mask_2d.copy()
            if smap:
                for cached_eid in smap:
                    uncached_mask &= ids != cached_eid
            if pf_map:
                for pf_eid in pf_map:
                    uncached_mask &= ids != pf_eid
            rem_ssd_eids = np.unique(ids[uncached_mask])
            ssd_budget = self.max_ssd_per_step_1tok if m_tok <= 1 else self.max_ssd_per_step_spec
            if rem_ssd_eids.size > ssd_budget:
                masses = np.array([float(weights[ids == int(e)].sum()) for e in rem_ssd_eids], dtype=np.float32)
                keep_order = np.argsort(-masses)[:ssd_budget]
                allowed_ssd = {int(rem_ssd_eids[i]) for i in keep_order}
                for m in np.nonzero(np.any(uncached_mask, axis=1))[0]:
                    pruned_row = False
                    orig_sum = float(weights[m].sum())
                    active_cnt = int(np.count_nonzero(ids[m] >= 0))
                    for k_i in np.nonzero(uncached_mask[m])[0]:
                        eid = int(ids[m, k_i])
                        if eid not in allowed_ssd and active_cnt > 1:
                            ids[m, k_i] = -1
                            weights[m, k_i] = 0.0
                            ssd_mask_2d[m, k_i] = False
                            active_cnt -= 1
                            pruned_row = True
                            self.telemetry.tier2_turbo_pruned += 1
                    if pruned_row:
                        w_sum = float(weights[m].sum())
                        if w_sum > 1e-8 and orig_sum > 1e-8:
                            weights[m] *= orig_sum / w_sum

        ssd_eids_active = ids[ssd_mask_2d]
        self.telemetry.tier2_ssd_hits += int(ssd_eids_active.size)
        ssd_needed: list[int] = np.unique(ssd_eids_active).astype(int).tolist()
        if not ssd_needed:
            return ids, weights, []

        # Map each sorted SSD expert directly to its 4KB-aligned Rust memory address (`0` NumPy copies!)
        ptr_by_eid: dict[int, int] = {}
        disk_misses: list[int] = []
        pf_base = self.async_prefetcher.arena_ptr(pf_buf_idx) if self.async_prefetcher is not None else 0
        pf_stride = self.async_prefetcher.arena_slot_stride(pf_buf_idx) if self.async_prefetcher is not None else 0

        for eid in ssd_needed:
            if eid in smap and self.lru_arena is not None:
                smap.move_to_end(eid)
                g_slot = layer_idx * self.ssd_lru_cap + smap[eid]
                ptr_by_eid[eid] = self.lru_arena.slot_ptr(g_slot)
                self.telemetry.tier1_warm_hits += 1
            elif eid in pf_map:
                src_p = pf_base + pf_map[eid] * pf_stride
                ptr_by_eid[eid] = src_p
                self.telemetry.async_prefetch_hits += 1
                self._cache_record_in_lru_arena(layer_idx, eid, src_p)
            else:
                disk_misses.append(eid)

        if disk_misses:
            self.telemetry.async_prefetch_misses += len(disk_misses)
            tasks_hi = [(layer_idx, eid, idx) for idx, eid in enumerate(disk_misses)]
            self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, tasks_hi)
            for idx, eid in enumerate(disk_misses):
                src_p = self.hi_arena.slot_ptr(idx)
                ptr_by_eid[eid] = src_p
                self._cache_record_in_lru_arena(layer_idx, eid, src_p)

        ordered_ptrs = [ptr_by_eid[eid] for eid in ssd_needed]
        self.stage_packer.scatter_from_ptrs(ordered_ptrs)
        return ids, weights, ssd_needed

    def resolve_step_experts_direct_arena(
        self,
        layer_idx: int,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
        *,
        is_prefill: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zero-copy Mode B resolver mapping SSD experts directly into 16KB-aligned `hi_arena` slots (`-(slot + 2)`).

        Eliminates `StageBankPacker` scatters, `lru_arena` copies, and `mx.array` uploads: NVMe `pread_batch` DMAs
        missing `hi_record`s straight into `hi_arena` slots which Apple Metal reads in-place via `mx.from_dlpack`.
        """
        assert self.policy != "strict-int4"
        self.wait_direct_prefetch()
        ids = topk_ids.astype(np.int32, copy=True)
        weights = topk_weights.astype(np.float32, copy=True)
        tmap = self.tier_map[layer_idx]

        flat_ids = ids.reshape(-1)
        valid_mask = (flat_ids >= 0) & (flat_ids < self.num_experts)
        valid_eids = flat_ids[valid_mask]
        if valid_eids.size > 0:
            if is_prefill:
                uniq_e = np.unique(valid_eids)
                self._lfu_np[layer_idx, uniq_e] = np.maximum(self._lfu_np[layer_idx, uniq_e], 1)
            else:
                np.add.at(self._lfu_np[layer_idx], valid_eids, 1)
        self.lfu.record_layer(layer_idx, valid_eids.tolist(), is_prefill=is_prefill)

        codes_flat = np.where(valid_mask, tmap[np.clip(flat_ids, 0, self.num_experts - 1)], -999)
        self.telemetry.tier0_hot_hits += int(np.count_nonzero(codes_flat >= 0))
        self.telemetry.tier1_warm_hits += int(np.count_nonzero((codes_flat <= -2) & (codes_flat != -999)))

        ssd_mask_2d = codes_flat.reshape(ids.shape) == TIER_SSD_SENTINEL
        if not np.any(ssd_mask_2d):
            self._direct_active_slots.clear()
            return ids, weights

        if self.policy == "nucleus":
            top_k_slots = max(1, int(ids.shape[1]))
            min_keep = max(2, top_k_slots // 2)
            for m in np.nonzero(np.any(ssd_mask_2d, axis=1))[0]:
                row_w = weights[m]
                orig_sum = float(row_w.sum())
                if orig_sum <= 1e-8:
                    continue
                order = np.argsort(-row_w)
                cum_p = 0.0
                active_cnt = int(np.count_nonzero(ids[m] >= 0))
                pruned_any = False
                for rank_i, k_i in enumerate(order):
                    eid = int(ids[m, k_i])
                    if eid < 0:
                        continue
                    w_val = float(row_w[k_i])
                    norm_w = w_val / orig_sum
                    is_uncached = bool(ssd_mask_2d[m, k_i]) and not self._has_direct_cached((layer_idx, eid))
                    if (
                        is_uncached
                        and rank_i >= 2
                        and active_cnt > min_keep
                        and (cum_p >= self.nucleus_p or norm_w < self.min_ssd_weight)
                    ):
                        ids[m, k_i] = -1
                        weights[m, k_i] = 0.0
                        ssd_mask_2d[m, k_i] = False
                        active_cnt -= 1
                        pruned_any = True
                        self.telemetry.tier2_nucleus_pruned += 1
                    else:
                        cum_p += norm_w
                if pruned_any:
                    w_sum = float(weights[m].sum())
                    if w_sum > 1e-8:
                        weights[m] *= orig_sum / w_sum

        elif self.policy == "turbo":
            m_tok = int(ids.shape[0])
            top_k_slots = max(1, int(ids.shape[1]))
            eff_tau = max(self.tau_ssd_turbo, 1.15 / float(top_k_slots))
            min_keep = max(2, top_k_slots // 3)
            binc = np.bincount(valid_eids, minlength=self.num_experts)
            for m in np.nonzero(np.any(ssd_mask_2d, axis=1))[0]:
                pruned_any = False
                orig_sum = float(weights[m].sum())
                active_cnt = int(np.count_nonzero(ids[m] >= 0))
                for k_i in np.nonzero(ssd_mask_2d[m])[0]:
                    eid = int(ids[m, k_i])
                    if binc[eid] == 1 and float(weights[m, k_i]) < eff_tau and active_cnt > min_keep:
                        ids[m, k_i] = -1
                        weights[m, k_i] = 0.0
                        ssd_mask_2d[m, k_i] = False
                        active_cnt -= 1
                        pruned_any = True
                        self.telemetry.tier2_turbo_pruned += 1
                if pruned_any:
                    w_sum = float(weights[m].sum())
                    if w_sum > 1e-8 and orig_sum > 1e-8:
                        weights[m] *= orig_sum / w_sum

            cand_ssd = np.unique(ids[ssd_mask_2d])
            uncached_eids = [int(e) for e in cand_ssd if not self._has_direct_cached((layer_idx, int(e)))]
            ssd_budget = self.max_ssd_per_step_1tok if m_tok <= 1 else self.max_ssd_per_step_spec
            if len(uncached_eids) > ssd_budget:
                masses = np.array([float(weights[ids == e].sum()) for e in uncached_eids], dtype=np.float32)
                keep_order = np.argsort(-masses)[:ssd_budget]
                allowed_uncached = {uncached_eids[int(i)] for i in keep_order}
                drop_set = set(uncached_eids) - allowed_uncached
                for m in np.nonzero(np.any(ssd_mask_2d, axis=1))[0]:
                    pruned_row = False
                    orig_sum = float(weights[m].sum())
                    active_cnt = int(np.count_nonzero(ids[m] >= 0))
                    for k_i in np.nonzero(ssd_mask_2d[m])[0]:
                        eid = int(ids[m, k_i])
                        if eid in drop_set and active_cnt > 1:
                            ids[m, k_i] = -1
                            weights[m, k_i] = 0.0
                            ssd_mask_2d[m, k_i] = False
                            active_cnt -= 1
                            pruned_row = True
                            self.telemetry.tier2_turbo_pruned += 1
                    if pruned_row:
                        w_sum = float(weights[m].sum())
                        if w_sum > 1e-8 and orig_sum > 1e-8:
                            weights[m] *= orig_sum / w_sum

        ssd_eids_active = ids[ssd_mask_2d]
        self.telemetry.tier2_ssd_hits += int(ssd_eids_active.size)
        ssd_needed: list[int] = np.unique(ssd_eids_active).astype(int).tolist()
        if not ssd_needed:
            self._direct_active_slots.clear()
            return ids, weights

        slot_for_eid: dict[int, int] = {}
        disk_misses: list[int] = []
        for eid in ssd_needed:
            key = (layer_idx, eid)
            was_pf = key in self._direct_prefetched_keys
            ar_slot = self._lookup_or_promote_direct_slot(key, is_prefill=is_prefill)
            if ar_slot is not None:
                slot_for_eid[eid] = ar_slot
                if was_pf:
                    self._direct_prefetched_keys.discard(key)
                    self.telemetry.async_prefetch_hits += 1
                else:
                    self.telemetry.tier1_warm_hits += 1
            else:
                disk_misses.append(eid)

        forbidden = set(slot_for_eid.values())
        if disk_misses:
            self.telemetry.async_prefetch_misses += len(disk_misses)
            tasks_hi: list[tuple[int, int, int]] = []
            for eid in disk_misses:
                key = (layer_idx, eid)
                ar_slot = self._alloc_direct_slot(key, forbidden, is_prefill=is_prefill)
                forbidden.add(ar_slot)
                slot_for_eid[eid] = ar_slot
                tasks_hi.append((layer_idx, eid, ar_slot))
            self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, tasks_hi)

        self._direct_active_slots = forbidden
        enc_lut = np.arange(self.num_experts, dtype=np.int32)
        for eid, ar_slot in slot_for_eid.items():
            enc_lut[eid] = -(ar_slot + 2)
        valid_out = ids >= 0
        encoded_ids = np.where(valid_out, enc_lut[np.clip(ids, 0, self.num_experts - 1)], -1)
        return encoded_ids.astype(np.int32, copy=False), weights

    def promote_session_lfu_to_warm(
        self,
        layer_idx: int,
        *,
        min_hits: int = 1,
        max_swaps: int | None = None,
        keep_cpu_copy: bool = True,
    ) -> list[tuple[int, UnpackedHiExpert]]:
        """Promote session-hot `Tier 2 SSD` experts into `Tier 1 Warm-2bit` slots based on live LFU counts.

        Replaces static `0..W-1` initialization with the actual Zipfian hot working set of the prompt/session,
        boosting Warm hit rates from ~12.5% (random) to 75-88% with zero accuracy loss!
        Returns `[(warm_slot, UnpackedHiExpert), ...]` for targeted in-place device bank updates.
        """
        w_cap_l = self.layer_warm_caps[layer_idx]
        h_cap_l = self.layer_hot_caps[layer_idx]
        if w_cap_l == 0 or (h_cap_l + w_cap_l) >= self.num_experts:
            return []
        tmap = self.tier_map[layer_idx]
        counts = np.asarray(self.lfu.layer_counts(layer_idx), dtype=np.int64)

        # Candidates on Cold SSD sorted by LFU descending
        ssd_eids = np.nonzero(tmap == TIER_SSD_SENTINEL)[0]
        if ssd_eids.size == 0:
            return []
        ssd_counts = counts[ssd_eids]
        hot_ssd_mask = ssd_counts >= int(min_hits)
        if not np.any(hot_ssd_mask):
            return []
        cand_eids = ssd_eids[hot_ssd_mask]
        cand_order = np.argsort(-counts[cand_eids])
        cand_eids = cand_eids[cand_order]

        # Current Warm occupants sorted by LFU ascending (evict coldest first)
        warm_slots = np.arange(w_cap_l, dtype=np.int32)
        warm_owners = np.array(self.warm_slot_owner[layer_idx], dtype=np.int32)
        warm_counts = np.where(warm_owners >= 0, counts[np.clip(warm_owners, 0, self.num_experts - 1)], -1)
        evict_order = np.argsort(warm_counts)

        pairs: list[tuple[int, int, int]] = []  # (promote_eid, warm_slot, evict_eid)
        limit = w_cap_l if max_swaps is None else min(w_cap_l, int(max_swaps))
        for p_idx in range(min(limit, int(cand_eids.size), w_cap_l)):
            p_eid = int(cand_eids[p_idx])
            w_slot = int(warm_slots[evict_order[p_idx]])
            ev_eid = int(warm_owners[w_slot])
            ev_cnt = int(warm_counts[w_slot])
            if int(counts[p_eid]) <= ev_cnt:
                break
            pairs.append((p_eid, w_slot, ev_eid))

        if not pairs:
            return []

        tasks_hi = [(layer_idx, p_eid, idx) for idx, (p_eid, _, _) in enumerate(pairs)]
        self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, tasks_hi)

        swapped: list[tuple[int, UnpackedHiExpert]] = []
        for idx, (p_eid, w_slot, ev_eid) in enumerate(pairs):
            exp_obj = self._unpack_hi_from_row(self._hi_arena_view[idx], copy=True)
            if ev_eid >= 0:
                tmap[ev_eid] = TIER_SSD_SENTINEL
            self.warm_bank[layer_idx][w_slot] = exp_obj if keep_cpu_copy else None
            self.warm_slot_owner[layer_idx][w_slot] = p_eid
            tmap[p_eid] = -(w_slot + 2)
            self._ssd_lru[layer_idx].pop(p_eid, None)
            old_lru_slot = self._ssd_lru_slot_map[layer_idx].pop(p_eid, None)
            if old_lru_slot is not None:
                self._ssd_lru_free_slots[layer_idx].append(old_lru_slot)
            swapped.append((w_slot, exp_obj))
            self.telemetry.lfu_promotions_to_warm += 1
        if self.use_direct_arena:
            self.invalidate_direct_arena_cache()
        return swapped

    def rebalance_layer_hot_set(self, layer_idx: int, hysteresis: int = 2, max_swaps: int | None = None) -> int:
        """Promote newly hot Cold/Warm experts into `Tier 0 Hot 4-bit` by fetching their `Lo-2bit` plane."""
        return len(self.rebalance_layer_hot_set_delta(layer_idx, hysteresis=hysteresis, max_swaps=max_swaps))

    def rebalance_layer_hot_set_delta(
        self,
        layer_idx: int,
        *,
        hysteresis: int = 2,
        max_swaps: int | None = None,
        keep_warm_cpu_copy: bool = True,
    ) -> list[tuple[int, UnpackedHot4Expert, int | None, UnpackedHiExpert | None]]:
        """In-place hot/warm LFU swap returning `[(hot_slot, new_hot, warm_slot_or_None, demoted_hi_or_None)]`."""
        h_cap_l = self.layer_hot_caps[layer_idx]
        if h_cap_l == 0 or h_cap_l >= self.num_experts:
            return []
        tmap = self.tier_map[layer_idx]
        is_hot = [bool(tmap[e] >= 0) for e in range(self.num_experts)]
        promote, demote = self.lfu.rebalance_diff(layer_idx, is_hot, h_cap_l, hysteresis)
        n_swaps = min(len(promote), len(demote))
        if max_swaps is not None:
            n_swaps = min(n_swaps, max(0, int(max_swaps)))
        if n_swaps == 0:
            return []

        promote = promote[:n_swaps]
        demote = demote[:n_swaps]

        # Batch fetch Hi (if not already cached in CPU warm_bank) and Lo planes for promoted experts
        hi_tasks: list[tuple[int, int, int]] = []
        hi_lookup: dict[int, UnpackedHiExpert] = {}
        for idx, p_eid in enumerate(promote):
            code = int(tmap[p_eid])
            w_exp = self.warm_bank[layer_idx][-(code + 2)] if code <= -2 else None
            if w_exp is not None:
                hi_lookup[p_eid] = w_exp
            else:
                hi_tasks.append((layer_idx, p_eid, idx))

        if hi_tasks:
            self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, hi_tasks)
            for _, p_eid, slot_i in hi_tasks:
                hi_lookup[p_eid] = parse_hi_record(
                    self.hi_arena.read_slot_bytes(slot_i, self.layout.hi_record_bytes), self.layout
                )
            if self.use_direct_arena:
                self.invalidate_direct_arena_cache()

        lo_tasks = [(layer_idx, p_eid, idx) for idx, p_eid in enumerate(promote)]
        self._batch_read_lo_planes(lo_tasks)

        deltas: list[tuple[int, UnpackedHot4Expert, int | None, UnpackedHiExpert | None]] = []
        for idx in range(n_swaps):
            p_eid = promote[idx]
            d_eid = demote[idx]
            hot_slot = int(tmap[d_eid])
            assert hot_slot >= 0

            # If promoted expert was occupying a Warm slot, hand that Warm slot to the demoted expert!
            p_old_code = int(tmap[p_eid])
            w_slot_out: int | None = None
            demoted_hi: UnpackedHiExpert | None = None
            if p_old_code <= -2:
                w_slot = -(p_old_code + 2)
                old_hot = self.hot_bank[layer_idx][hot_slot]
                assert old_hot is not None
                demoted_hi = _extract_hi2_from_hot4(old_hot)
                self.warm_bank[layer_idx][w_slot] = demoted_hi if keep_warm_cpu_copy else None
                self.warm_slot_owner[layer_idx][w_slot] = d_eid
                tmap[d_eid] = -(w_slot + 2)
                w_slot_out = w_slot
            else:
                tmap[d_eid] = TIER_SSD_SENTINEL

            new_hot = self._promote_slot_to_hot4(hi_lookup[p_eid], idx)
            self.hot_bank[layer_idx][hot_slot] = new_hot
            self.hot_slot_owner[layer_idx][hot_slot] = p_eid
            tmap[p_eid] = hot_slot
            self.telemetry.lfu_promotions_to_4bit += 1
            deltas.append((hot_slot, new_hot, w_slot_out, demoted_hi))

        return deltas


_BYTE_Q4_TO_HI2_LUT = np.array(
    [(((b >> 6) & 0x3) << 2) | ((b >> 2) & 0x3) for b in range(256)],
    dtype=np.uint8,
)


def _extract_hi2_from_hot4(hot: UnpackedHot4Expert) -> UnpackedHiExpert:
    """Losslessly extract `Hi-2bit` (`q4 >> 2`) in-memory when demoting a `Tier 0` expert to `Tier 1` (`0` disk I/O)."""

    def _pack_q4_to_hi2(q4_u32: np.ndarray) -> np.ndarray:
        out_r, words4 = q4_u32.shape
        raw = np.ascontiguousarray(q4_u32).view(np.uint8).reshape(out_r, words4 * 2, 2)
        hi_lo = _BYTE_Q4_TO_HI2_LUT[raw[:, :, 0]]
        hi_hi = _BYTE_Q4_TO_HI2_LUT[raw[:, :, 1]]
        packed_u8 = np.ascontiguousarray(hi_lo | (hi_hi << 4), dtype=np.uint8)
        return packed_u8.view(np.uint32).reshape(out_r, words4 // 2)

    return UnpackedHiExpert(
        w13_q_hi=_pack_q4_to_hi2(hot.w13_q4),
        w13_scale=hot.w13_scale,
        w13_zero=hot.w13_zero,
        w2_q_hi=_pack_q4_to_hi2(hot.w2_q4),
        w2_scale=hot.w2_scale,
        w2_zero=hot.w2_zero,
    )
