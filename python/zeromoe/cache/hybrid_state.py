"""`HybridStateCache`: Block-Aligned Radix Prefix Cache for Joint `QSA/GQA KV` + `GatedDeltaNet` Matrix State."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from zeromoe._rs import PyHybridRadixIndex
from zeromoe.models.registry import HybridMoEModel


@dataclass
class RadixTelemetry:
    queries: int = 0
    matched_tokens: int = 0
    computed_tokens: int = 0
    saved_snapshots: int = 0


class HybridStateCache:
    """Multi-branch agentic prefix cache pairing Rust `PyHybridRadixIndex` with hybrid recurrent+KV snapshots.

    Unlike single-slot prefix caches that reset to `0` whenever an agent branches or forks a subagent,
    `HybridStateCache` stores joint `(QSA/GQA KV, GatedDeltaNet S_t + conv_buf, boundary logits/hidden)`
    checkpoints at every `block_size`-token boundary with automatic LRU leaf eviction.
    """

    def __init__(self, *, block_size: int = 64, max_slots: int = 512) -> None:
        self.block_size = int(block_size)
        self.max_slots = int(max_slots)
        self.radix = PyHybridRadixIndex(block_size=self.block_size, max_slots=self.max_slots)
        self._snapshots: dict[int, tuple[tuple[list[int], list[Any]], Any, Any]] = {}
        self.telemetry = RadixTelemetry()

    def clear(self) -> None:
        self.radix = PyHybridRadixIndex(block_size=self.block_size, max_slots=self.max_slots)
        self._snapshots.clear()

    def prefill(
        self,
        model: HybridMoEModel,
        prompt_tokens: list[int],
    ) -> tuple[Any, Any, int]:
        """Prefill `model` up to `prompt_tokens`, restoring the longest cached hybrid block boundary in O(1).

        Returns `(last_token_logits [1, V], last_token_hidden [1, H], matched_prefix_tokens)`.
        """
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")

        self.telemetry.queries += 1
        u32_toks = [int(t) for t in prompt_tokens]
        slot_ids, matched_len = self.radix.match_prefix(u32_toks)

        # Verify snapshot availability (if LRU evicted a slot externally, fall back safely)
        while slot_ids and int(slot_ids[-1]) not in self._snapshots:
            slot_ids.pop()
            matched_len = len(slot_ids) * self.block_size

        if matched_len > 0 and slot_ids:
            last_slot = int(slot_ids[-1])
            prefix_state, snap_logits, snap_hidden = self._snapshots[last_slot]
            model.import_prefix_state(prefix_state)
            self.telemetry.matched_tokens += matched_len
            if matched_len == len(u32_toks):
                return snap_logits, snap_hidden, matched_len
        else:
            model.reset_cache()
            matched_len = 0

        # Compute remaining suffix chunk-by-chunk at `block_size` boundaries so intermediate blocks get cached!
        cur = matched_len
        total = len(u32_toks)
        last_logits: Any = None
        last_hidden: Any = None

        while cur < total:
            next_boundary = ((cur // self.block_size) + 1) * self.block_size
            end = min(total, next_boundary)
            chunk = u32_toks[cur:end]
            logits_chunk, hidden_chunk = model.forward_with_hidden(chunk)
            self.telemetry.computed_tokens += len(chunk)
            last_logits = logits_chunk[-1:]
            last_hidden = hidden_chunk[-1:]
            cur = end

            if cur % self.block_size == 0:
                allocs = self.radix.insert_prefix(u32_toks[:cur], pin=False)
                if allocs:
                    slot_id, is_new = allocs[-1]
                    self._snapshots[int(slot_id)] = (model.export_prefix_state(), last_logits, last_hidden)
                    if is_new:
                        self.telemetry.saved_snapshots += 1

        assert last_logits is not None and last_hidden is not None
        return last_logits, last_hidden, matched_len
