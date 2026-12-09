"""ZeroMoE 3-Tier Runtime (`Tier 0 Hot 4-bit` <-> `Tier 1 Warm 2-bit UVA/RAM` <-> `Tier 2 Cold NVMe SSD`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from zeromoe._rs import PyAlignedArena, PyNvmeSlabReader, PyOnlineLfuTracker
from zeromoe.slab_format import (
    ExpertRecordLayout,
    UnpackedHiExpert,
    UnpackedHot4Expert,
    ZMoeManifest,
    parse_hi_record,
    promote_hi_and_lo_to_hot4,
)

TIER_SSD_SENTINEL = -1


@dataclass
class PoolTelemetry:
    tier0_hot_hits: int = 0
    tier1_warm_hits: int = 0
    tier2_ssd_hits: int = 0
    tier2_turbo_pruned: int = 0
    lfu_promotions_to_4bit: int = 0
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
        nocache_ssd: bool = False,
        lfu_decay_interval: int = 256,
    ) -> None:
        if policy not in ("auto", "strict-int4", "turbo"):
            raise ValueError(f"Unsupported policy={policy}")
        self.slab_dir = Path(slab_dir)
        self.manifest = ZMoeManifest.load(self.slab_dir)
        self.layout = ExpertRecordLayout.from_dims(self.manifest.hidden_dim, self.manifest.moe_inter_dim)
        self.num_layers = self.manifest.num_layers
        self.num_experts = self.manifest.num_experts
        self.policy = policy
        self.tau_ssd_turbo = tau_ssd_turbo

        # Auto-guarded precision rule: <128-expert dense-ish MoEs default to 4-bit cold unless turbo requested
        self.use_4bit_everywhere = (policy == "strict-int4") or (
            policy == "auto" and self.num_experts < 128 and warm_slots_per_layer == 0
        )

        self.hot_cap = min(self.num_experts, max(0, hot_slots_per_layer))
        self.warm_cap = min(self.num_experts - self.hot_cap, max(0, warm_slots_per_layer))
        self.stage_cap = max(8, ssd_stage_slots)

        self.hi_reader = PyNvmeSlabReader(
            str(self.slab_dir / "experts_hi.bin"),
            self.num_layers,
            self.num_experts,
            self.layout.hi_record_bytes,
            nocache=nocache_ssd,
        )
        self.lo_reader = PyNvmeSlabReader(
            str(self.slab_dir / "experts_lo.bin"),
            self.num_layers,
            self.num_experts,
            self.layout.lo_record_bytes,
            nocache=nocache_ssd,
        )
        self.hi_arena = PyAlignedArena(max(self.stage_cap, self.num_experts), self.layout.hi_record_bytes)
        self.lo_arena = PyAlignedArena(max(16, self.hot_cap, 1), self.layout.lo_record_bytes)

        self.tier_map = np.full((self.num_layers, self.num_experts), TIER_SSD_SENTINEL, dtype=np.int32)
        self.hot_bank: list[list[UnpackedHot4Expert | None]] = [[None] * self.hot_cap for _ in range(self.num_layers)]
        self.warm_bank: list[list[UnpackedHiExpert | None]] = [[None] * self.warm_cap for _ in range(self.num_layers)]
        self.hot_slot_owner: list[list[int]] = [[-1] * self.hot_cap for _ in range(self.num_layers)]
        self.warm_slot_owner: list[list[int]] = [[-1] * self.warm_cap for _ in range(self.num_layers)]

        self.lfu = PyOnlineLfuTracker(self.num_layers, self.num_experts, decay_interval=lfu_decay_interval)
        self.telemetry = PoolTelemetry()
        self._populate_initial_resident_tiers()

    def _populate_initial_resident_tiers(self) -> None:
        for l_idx in range(self.num_layers):
            if self.hot_cap > 0:
                hi_tasks = [(l_idx, e, e) for e in range(self.hot_cap)]
                lo_tasks = [(l_idx, e, e) for e in range(self.hot_cap)]
                self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, hi_tasks)
                self.telemetry.nvme_bytes_read += self.lo_reader.pread_batch(self.lo_arena, lo_tasks)
                for e in range(self.hot_cap):
                    hi_exp = parse_hi_record(self.hi_arena.read_slot_bytes(e, self.layout.hi_record_bytes), self.layout)
                    lo_raw = self.lo_arena.read_slot_bytes(e, self.layout.lo_record_bytes)
                    self.hot_bank[l_idx][e] = promote_hi_and_lo_to_hot4(hi_exp, lo_raw, self.layout)
                    self.hot_slot_owner[l_idx][e] = e
                    self.tier_map[l_idx, e] = e

            if self.warm_cap > 0:
                start_e = self.hot_cap
                w_tasks = [(l_idx, start_e + u, u) for u in range(self.warm_cap)]
                self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, w_tasks)
                for u in range(self.warm_cap):
                    eid = start_e + u
                    hi_exp = parse_hi_record(self.hi_arena.read_slot_bytes(u, self.layout.hi_record_bytes), self.layout)
                    self.warm_bank[l_idx][u] = hi_exp
                    self.warm_slot_owner[l_idx][u] = eid
                    self.tier_map[l_idx, eid] = -(u + 2)

    def prefetch_layer_hints(self, next_layer_idx: int, predicted_expert_ids: list[int]) -> None:
        """Issue async OS kernel NVMe `F_RDADVISE` / `POSIX_FADV_WILLNEED` for uncached experts at `l+1`."""
        if next_layer_idx >= self.num_layers:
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

        # Count occurrences across the M-token speculative batch
        flat_ids = ids.reshape(-1)
        valid_mask = (flat_ids >= 0) & (flat_ids < self.num_experts)
        self.lfu.record_layer(layer_idx, flat_ids[valid_mask].tolist())

        occ_counts: dict[int, int] = {}
        for eid in flat_ids[valid_mask]:
            ie = int(eid)
            occ_counts[ie] = occ_counts.get(ie, 0) + 1

        ssd_needed: list[int] = []
        for m in range(ids.shape[0]):
            pruned_any = False
            for k_i in range(ids.shape[1]):
                eid = int(ids[m, k_i])
                if eid < 0 or eid >= self.num_experts:
                    continue
                code = int(tmap[eid])
                if code >= 0:
                    self.telemetry.tier0_hot_hits += 1
                elif code <= -2:
                    self.telemetry.tier1_warm_hits += 1
                else:
                    # Tier 2 Cold NVMe SSD
                    if (
                        self.policy == "turbo"
                        and occ_counts.get(eid, 0) == 1
                        and float(weights[m, k_i]) < self.tau_ssd_turbo
                        and np.count_nonzero(ids[m] >= 0) > 1
                    ):
                        ids[m, k_i] = -1
                        weights[m, k_i] = 0.0
                        pruned_any = True
                        self.telemetry.tier2_turbo_pruned += 1
                    else:
                        self.telemetry.tier2_ssd_hits += 1
                        if eid not in ssd_needed:
                            ssd_needed.append(eid)
            if pruned_any:
                w_sum = float(weights[m].sum())
                if w_sum > 1e-8:
                    weights[m] /= w_sum

        staged: dict[int, UnpackedHiExpert | UnpackedHot4Expert] = {}
        if ssd_needed:
            tasks_hi = [(layer_idx, eid, idx) for idx, eid in enumerate(ssd_needed)]
            self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, tasks_hi)
            if self.policy == "strict-int4":
                tasks_lo = [(layer_idx, eid, idx) for idx, eid in enumerate(ssd_needed)]
                self.telemetry.nvme_bytes_read += self.lo_reader.pread_batch(self.lo_arena, tasks_lo)
                for idx, eid in enumerate(ssd_needed):
                    hi_e = parse_hi_record(self.hi_arena.read_slot_bytes(idx, self.layout.hi_record_bytes), self.layout)
                    lo_raw = self.lo_arena.read_slot_bytes(idx, self.layout.lo_record_bytes)
                    staged[eid] = promote_hi_and_lo_to_hot4(hi_e, lo_raw, self.layout)
            else:
                for idx, eid in enumerate(ssd_needed):
                    staged[eid] = parse_hi_record(
                        self.hi_arena.read_slot_bytes(idx, self.layout.hi_record_bytes), self.layout
                    )

        return ids, weights, staged

    def rebalance_layer_hot_set(self, layer_idx: int, hysteresis: int = 2) -> int:
        """Promote newly hot Cold/Warm experts into `Tier 0 Hot 4-bit` by fetching their `Lo-2bit` plane."""
        if self.hot_cap == 0 or self.hot_cap >= self.num_experts:
            return 0
        tmap = self.tier_map[layer_idx]
        is_hot = [bool(tmap[e] >= 0) for e in range(self.num_experts)]
        promote, demote = self.lfu.rebalance_diff(layer_idx, is_hot, self.hot_cap, hysteresis)
        n_swaps = min(len(promote), len(demote))
        if n_swaps == 0:
            return 0

        promote = promote[:n_swaps]
        demote = demote[:n_swaps]

        # Batch fetch Hi (if not already in Warm) and Lo planes for promoted experts
        hi_tasks: list[tuple[int, int, int]] = []
        hi_lookup: dict[int, UnpackedHiExpert] = {}
        for idx, p_eid in enumerate(promote):
            code = int(tmap[p_eid])
            if code <= -2:
                w_slot = -(code + 2)
                w_exp = self.warm_bank[layer_idx][w_slot]
                assert w_exp is not None
                hi_lookup[p_eid] = w_exp
            else:
                hi_tasks.append((layer_idx, p_eid, idx))

        if hi_tasks:
            self.telemetry.nvme_bytes_read += self.hi_reader.pread_batch(self.hi_arena, hi_tasks)
            for _, p_eid, slot_i in hi_tasks:
                hi_lookup[p_eid] = parse_hi_record(
                    self.hi_arena.read_slot_bytes(slot_i, self.layout.hi_record_bytes), self.layout
                )

        lo_tasks = [(layer_idx, p_eid, idx) for idx, p_eid in enumerate(promote)]
        self.telemetry.nvme_bytes_read += self.lo_reader.pread_batch(self.lo_arena, lo_tasks)

        for idx in range(n_swaps):
            p_eid = promote[idx]
            d_eid = demote[idx]
            hot_slot = int(tmap[d_eid])
            assert hot_slot >= 0

            # If promoted expert was occupying a Warm slot, hand that Warm slot to the demoted expert!
            p_old_code = int(tmap[p_eid])
            if p_old_code <= -2:
                w_slot = -(p_old_code + 2)
                # Extract Hi-2bit from the demoted 4-bit hot expert without reading disk!
                old_hot = self.hot_bank[layer_idx][hot_slot]
                assert old_hot is not None
                demoted_hi = _extract_hi2_from_hot4(old_hot)
                self.warm_bank[layer_idx][w_slot] = demoted_hi
                self.warm_slot_owner[layer_idx][w_slot] = d_eid
                tmap[d_eid] = -(w_slot + 2)
            else:
                tmap[d_eid] = TIER_SSD_SENTINEL

            lo_raw = self.lo_arena.read_slot_bytes(idx, self.layout.lo_record_bytes)
            self.hot_bank[layer_idx][hot_slot] = promote_hi_and_lo_to_hot4(hi_lookup[p_eid], lo_raw, self.layout)
            self.hot_slot_owner[layer_idx][hot_slot] = p_eid
            tmap[p_eid] = hot_slot
            self.telemetry.lfu_promotions_to_4bit += 1

        return n_swaps


def _extract_hi2_from_hot4(hot: UnpackedHot4Expert) -> UnpackedHiExpert:
    """Losslessly extract `Hi-2bit` (`q4 >> 2`) in-memory when demoting a `Tier 0` expert to `Tier 1` (`0` disk I/O)."""

    def _pack_q4_to_hi2(q4_u32: np.ndarray) -> np.ndarray:
        out_r, words4 = q4_u32.shape
        pair = q4_u32.reshape(out_r, words4 // 2, 2)
        w0, w1 = pair[:, :, 0], pair[:, :, 1]
        acc = np.zeros((out_r, words4 // 2), dtype=np.uint32)
        for j in range(8):
            acc |= (((w0 >> (4 * j + 2)) & 0x3) << (2 * j)).astype(np.uint32)
            acc |= (((w1 >> (4 * j + 2)) & 0x3) << (16 + 2 * j)).astype(np.uint32)
        return acc

    return UnpackedHiExpert(
        w13_q_hi=_pack_q4_to_hi2(hot.w13_q4),
        w13_scale=hot.w13_scale,
        w13_zero=hot.w13_zero,
        w2_q_hi=_pack_q4_to_hi2(hot.w2_q4),
        w2_scale=hot.w2_scale,
        w2_zero=hot.w2_zero,
    )
