"""Multi-Step `ExpertLookaheadBuffer` (`ELB`): `Specter` (2511.14102) + `CCAMoE` (2611.13101) + `RIVET` (2612.01990).

Co-designs draft-to-verify transition across tiered memory (`pcie_uva` and `nvme_ssd`):
1. `Specter` early-layer multi-step cold expert prediction: projects draft token embeddings through early-layer
   routers + Markov `t -> t+1` transitions to prefetch Layer 0..L_early cold misses *before* target verification.
2. `CCAMoE` Belady pin mask: pins predicted upcoming cold experts in `OnlineLfuTracker`, `DirectArena` SLRU, and
   CUDA `SelectiveColdCache` so imminent verification targets cannot be evicted during draft/prefetch.
3. `RIVET` importance-gated MoE layer skipping: tracks exponential moving average of layer importance and skips
   the lowest-impact interior MoE banks during `RSS` self-drafting while keeping target verification 100% exact.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from zeromoe.kernels import HAS_MLX
from zeromoe.runtime.expert_pool import TIER_SSD_SENTINEL

if HAS_MLX:
    import mlx.core as mx


class ExpertLookaheadBuffer:
    """Multi-step draft-overlapped cold expert lookahead, Belady cache pinning, and RIVET RSS skip controller."""

    def __init__(
        self,
        model: Any,
        *,
        lookahead_layers: int = 3,
        top_m_per_token: int = 4,
        ema_decay: float = 0.85,
    ) -> None:
        self.model = model
        self.num_layers = len(model.blocks)
        self.lookahead_layers = max(1, min(int(lookahead_layers), self.num_layers)) if self.num_layers > 0 else 0
        self.top_m_per_token = max(1, int(top_m_per_token))
        self.ema_decay = float(ema_decay)
        self._pins_active: bool = False

        # Initialize layer importance EMA from manifest layer_entropies (lower entropy -> more peaked/critical)
        # or uniform 1.0 when entropies are absent.
        ents = getattr(model.manifest, "layer_entropies", None)
        if ents is not None and len(ents) == self.num_layers:
            arr = np.asarray(ents, dtype=np.float32)
            max_e = float(np.max(arr)) if arr.size > 0 else 1.0
            # Higher concentration (lower entropy) -> slightly higher initial importance weight
            self.layer_importance_ema = np.clip(1.2 - 0.5 * (arr / max(1e-6, max_e)), 0.2, 1.5).astype(np.float32)
        else:
            self.layer_importance_ema = np.ones((max(1, self.num_layers),), dtype=np.float32)

    def update_layer_importance(self, layer_idx: int, score: float) -> None:
        """Update exponential moving average of layer `layer_idx`'s MoE residual importance (`RIVET`)."""
        if 0 <= layer_idx < self.num_layers:
            cur = float(self.layer_importance_ema[layer_idx])
            self.layer_importance_ema[layer_idx] = self.ema_decay * cur + (1.0 - self.ema_decay) * float(score)

    def select_rss_skip_layers(self, skip_ratio: float) -> set[int]:
        """Select lowest-importance interior MoE layers (`1..L-2`) to bypass during `RSS` self-drafting."""
        ratio = max(0.0, min(0.5, float(skip_ratio)))
        if ratio <= 0.0 or self.num_layers <= 2:
            return set()
        n_skip = min(self.num_layers - 2, max(1, int(round(self.num_layers * ratio))))
        interior = list(range(1, self.num_layers - 1))
        interior.sort(key=lambda idx: (float(self.layer_importance_ema[idx]), idx))
        return set(interior[:n_skip])

    def _is_cold_expert(self, layer_idx: int, eid: int) -> bool:
        tmap = self.model.pool.tier_map[layer_idx]
        if eid < 0 or eid >= tmap.shape[0]:
            return False
        code = int(tmap[eid])
        if not self.model.is_mode_a:
            return code == TIER_SSD_SENTINEL
        return code <= -2

    def predict_upcoming_cold_experts(
        self,
        candidate_tokens: list[int],
        *,
        extra_hints: dict[int, list[int]] | None = None,
    ) -> dict[int, list[int]]:
        """Predict cold experts for early layers `0..lookahead_layers-1` across draft tokens `t+1..t+k`."""
        if self.num_layers == 0 or (not candidate_tokens and not extra_hints):
            return {}

        out: dict[int, list[int]] = {}
        seen_by_l: dict[int, set[int]] = {}

        def _add(l_i: int, raw_e: int) -> None:
            e = int(raw_e)
            if not self._is_cold_expert(l_i, e):
                return
            s = seen_by_l.setdefault(l_i, set())
            if e not in s:
                s.add(e)
                out.setdefault(l_i, []).append(e)

        if extra_hints:
            for l_i, eids in extra_hints.items():
                if 0 <= l_i < self.num_layers:
                    for e in eids:
                        _add(l_i, e)

        if candidate_tokens and self.lookahead_layers > 0:
            toks = [int(t) for t in candidate_tokens[:16]]
            emb = self.model.lookup_token_embeddings(toks)
            if getattr(self.model, "final_gr", None) is not None:
                c = int(self.model.num_streams)
                if self.model.backend == "mlx":
                    h_approx = mx.broadcast_to(emb[:, None, :], (len(toks), c, self.model.hidden_dim))
                else:
                    h_approx = emb.unsqueeze(1).expand(len(toks), c, self.model.hidden_dim)
            else:
                h_approx = emb

            # Project Layer 0 (and Layer 1 residual approximation) directly through target routers
            proj_layers = min(2, self.lookahead_layers)
            for l_i in range(proj_layers):
                blk = self.model.blocks[l_i]
                rin = blk.prepare_moe_router_input(h_approx)
                pred_dev = blk.moe.router.predict_top_m(rin, top_m=self.top_m_per_token)
                if self.model.backend == "mlx":
                    mx.eval(pred_dev)
                    pred_list = np.array(pred_dev, dtype=np.int32).reshape(-1).tolist()
                else:
                    pred_list = pred_dev.detach().cpu().numpy().reshape(-1).tolist()
                for e in pred_list:
                    _add(l_i, e)

            # Augment early layers with Markov `t -> t+1` high-probability transition targets
            for l_i in range(self.lookahead_layers):
                for m_e in self.model.pool.lfu.predict_markov_next(l_i, 4):
                    _add(l_i, int(m_e))

        return out

    def arm_belady_pins_and_prefetch(
        self,
        candidate_tokens: list[int],
        *,
        extra_hints: dict[int, list[int]] | None = None,
        enable_ssd_prefetch: bool = True,
    ) -> dict[int, list[int]]:
        """Pin predicted upcoming cold experts (Belady protection) and launch async PCIe/NVMe DMA prefetch."""
        upcoming = self.predict_upcoming_cold_experts(candidate_tokens, extra_hints=extra_hints)
        if not upcoming:
            return {}

        lfu = self.model.pool.lfu
        for l_i, eids in upcoming.items():
            lfu.set_belady_pins(l_i, [int(e) for e in eids])
        self._pins_active = True

        if getattr(self.model, "has_selective_cold_cache", False):
            self.model.prefetch_cold_experts_by_layer(upcoming)
        elif (not self.model.is_mode_a) and enable_ssd_prefetch:
            pool = self.model.pool
            if pool.direct_prefetcher is not None:
                if 0 in upcoming:
                    pool.submit_direct_prefetch(0, upcoming[0])
            elif pool.async_prefetcher is not None:
                if 0 in upcoming:
                    pool.submit_async_prefetch(0, upcoming[0])
            else:
                for l_m in range(min(8, self.num_layers)):
                    if l_m in upcoming:
                        pool.prefetch_layer_hints(l_m, upcoming[l_m])
        return upcoming

    def release_belady_pins(self) -> None:
        """Clear Belady eviction pins once speculative verification completes."""
        if self._pins_active:
            self.model.pool.lfu.clear_belady_pins()
            self._pins_active = False
