"""Prefill-to-Speculation Routing Memoization (`RoutingMemoTable`) for Tiered MoE Decoding.

Records compact `(prev_token, cur_token) -> uint16 [num_layers, top_m]` expert routing signatures observed
during prefill (and verified turns). When `SuffixAutomaton` or a neural drafter proposes tokens whose
bigrams already appeared in the prompt/file context, `lookup_tree_cold_experts` predicts the offloaded
experts across *all* `L` layers before verification starts — enabling upfront PCIe `Lo-2.0b` / `Hi-2.5b`
DMA into `SelectiveColdCache` on CUDA and Layer-0 NVMe SSD prefetch on Apple Silicon.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np


def compute_routing_jaccard(pred_experts: set[int] | list[int], actual_experts: set[int] | list[int]) -> float:
    """Compute exact Jaccard similarity `|A cap B| / |A cup B|` between two expert sets."""
    a = {int(x) for x in pred_experts if int(x) >= 0}
    b = {int(x) for x in actual_experts if int(x) >= 0}
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / float(len(union)) if union else 1.0


class RoutingMemoTable:
    """Bounded LRU `(prev_tok, cur_tok) -> uint16 [L, top_m]` MoE routing memoization table (`< 2 MiB` RAM)."""

    def __init__(self, num_layers: int, *, top_m: int = 4, max_bigrams: int = 4096) -> None:
        self.num_layers = max(1, int(num_layers))
        self.top_m = max(1, int(top_m))
        self.max_bigrams = max(64, int(max_bigrams))
        self._table: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self.total_queries: int = 0
        self.total_hits: int = 0

    @property
    def size(self) -> int:
        return len(self._table)

    def clear(self) -> None:
        self._table.clear()
        self.total_queries = 0
        self.total_hits = 0

    def record_bigram(self, prev_tok: int, cur_tok: int, layer_experts: np.ndarray) -> None:
        """Insert or refresh `(prev_tok, cur_tok)` with `uint16 [L, top_m]` routed expert IDs."""
        key = (int(prev_tok), int(cur_tok))
        arr = np.ascontiguousarray(layer_experts[:, : self.top_m], dtype=np.uint16)
        if key in self._table:
            self._table.move_to_end(key)
            self._table[key] = arr
            return
        self._table[key] = arr
        if len(self._table) > self.max_bigrams:
            self._table.popitem(last=False)

    def record_trace_sequence(
        self,
        prev_tok: int,
        tokens: list[int],
        layer_traces: list[list[Any]],
    ) -> int:
        """Extract `[T, L, top_m]` routed experts from prefill `router.record` traces and memoize bigrams."""
        t_len = len(tokens)
        if t_len == 0 or len(layer_traces) < self.num_layers:
            return 0
        per_layer_np: list[np.ndarray] = []
        for l_idx in range(self.num_layers):
            tr = layer_traces[l_idx]
            if not tr:
                return 0
            chunks: list[np.ndarray] = []
            for item in tr:
                if hasattr(item, "detach"):
                    arr = item.detach().cpu().numpy()
                else:
                    arr = np.asarray(item)
                chunks.append(np.asarray(arr, dtype=np.int32).reshape(-1, arr.shape[-1]))
            cat = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
            if cat.shape[0] < t_len:
                return 0
            per_layer_np.append(cat[-t_len:, : self.top_m])

        # Shape: [T, L, k_eff]
        stacked = np.stack(per_layer_np, axis=1)
        k_eff = stacked.shape[2]
        if k_eff < self.top_m:
            pad = np.zeros((t_len, self.num_layers, self.top_m - k_eff), dtype=np.int32)
            stacked = np.concatenate([stacked, pad], axis=2)
        u16 = np.clip(stacked, 0, 65535).astype(np.uint16)

        recorded = 0
        p_tok = int(prev_tok)
        for i, tok in enumerate(tokens):
            c_tok = int(tok)
            if p_tok >= 0:
                self.record_bigram(p_tok, c_tok, u16[i])
                recorded += 1
            p_tok = c_tok
        return recorded

    def lookup_bigram(self, prev_tok: int, cur_tok: int) -> np.ndarray | None:
        """Return `uint16 [L, top_m]` memoized routed experts for `(prev_tok, cur_tok)` if present."""
        return self._table.get((int(prev_tok), int(cur_tok)))

    def lookup_tree_cold_experts(
        self,
        prev_tok: int,
        tree_plan: Any,
        tier_map: np.ndarray,
        *,
        max_per_layer: int = 16,
    ) -> tuple[dict[int, list[int]], int, int]:
        """Predict deduplicated offloaded (`tier_map < 0`) experts per layer across all nodes of `tree_plan`."""
        if not self._table or tree_plan is None or tree_plan.num_nodes == 0:
            return {}, 0, 0

        tokens = tree_plan.tokens
        parents = tree_plan.parent_idx
        hit_matrices: list[np.ndarray] = []
        queries = 0
        hits = 0

        for idx, tok in enumerate(tokens):
            p_idx = int(parents[idx])
            p_tok = int(prev_tok) if p_idx < 0 else int(tokens[p_idx])
            if p_tok < 0:
                continue
            queries += 1
            mat = self._table.get((p_tok, int(tok)))
            if mat is not None:
                hits += 1
                hit_matrices.append(mat)

        self.total_queries += queries
        self.total_hits += hits
        if not hit_matrices:
            return {}, queries, 0

        # [H, L, top_m]
        all_hits = np.stack(hit_matrices, axis=0)
        num_e = int(tier_map.shape[1])
        cold_by_layer: dict[int, list[int]] = {}
        for l_idx in range(min(self.num_layers, int(tier_map.shape[0]))):
            tmap_l = tier_map[l_idx]
            seen: set[int] = set()
            out_l: list[int] = []
            for raw_e in all_hits[:, l_idx, :].reshape(-1):
                e = int(raw_e)
                if 0 <= e < num_e and e not in seen and int(tmap_l[e]) < 0:
                    seen.add(e)
                    out_l.append(e)
                    if len(out_l) >= max_per_layer:
                        break
            if out_l:
                cold_by_layer[l_idx] = out_l
        return cold_by_layer, queries, hits
