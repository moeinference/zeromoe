"""`HybridStateCache`: radix prefix cache for joint attention KV + GatedDeltaNet recurrent state.

Designed for single-session agentic coding with long contexts (batch 1, append-mostly conversations):

- Prefill runs in large chunks (`prefill_chunk`, default 2048) instead of tiny blocks, so long tool
  results are processed at full GEMM efficiency.
- Snapshots are sparse: one at the last block boundary of every prompt (the turn boundary an agent comes
  back to) plus optional checkpoints every `snapshot_every` tokens for branch points.
- Attention KV is snapshotted by cursor (O(1)), not cloned: the KV buffer is append-only, so a prefix of
  length L stays valid until a shorter prefix is restored and the tail is overwritten. On every restore we
  invalidate deeper snapshots on the abandoned branch. Only the small recurrent states are copied.
- The number of live snapshots is bounded (`max_snapshots`), so memory stays flat at 64k+ contexts.
"""

from __future__ import annotations

from collections import OrderedDict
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
    invalidated_snapshots: int = 0


class HybridStateCache:
    def __init__(
        self,
        *,
        block_size: int = 64,
        max_slots: int = 16384,
        prefill_chunk: int = 2048,
        snapshot_every: int = 8192,
        max_snapshots: int = 12,
        cursor_kv: bool = True,
    ) -> None:
        self.block_size = int(block_size)
        self.max_slots = int(max_slots)
        self.prefill_chunk = max(self.block_size, (int(prefill_chunk) // self.block_size) * self.block_size)
        self.snapshot_every = max(self.block_size, (int(snapshot_every) // self.block_size) * self.block_size)
        self.max_snapshots = max(1, int(max_snapshots))
        self.cursor_kv = bool(cursor_kv)
        self.radix = PyHybridRadixIndex(block_size=self.block_size, max_slots=self.max_slots)
        # slot_id -> (length, prefix_state, logits, hidden); insertion order == LRU order
        self._snapshots: OrderedDict[int, tuple[int, Any, Any, Any]] = OrderedDict()
        self.telemetry = RadixTelemetry()

    def clear(self) -> None:
        self.radix = PyHybridRadixIndex(block_size=self.block_size, max_slots=self.max_slots)
        self._snapshots.clear()

    def _invalidate_deeper_than(self, length: int) -> None:
        """Drop snapshots whose cursor-KV tail is about to be overwritten (abandoned branch)."""
        if not self.cursor_kv:
            return
        dead = [sid for sid, snap in self._snapshots.items() if snap[0] > length]
        for sid in dead:
            del self._snapshots[sid]
        self.telemetry.invalidated_snapshots += len(dead)

    def _save(self, model: HybridMoEModel, tokens: list[int], length: int, logits: Any, hidden: Any) -> None:
        allocs = self.radix.insert_prefix(tokens[:length], pin=False)
        if not allocs:
            return
        slot_id, _ = allocs[-1]
        sid = int(slot_id)
        self._snapshots.pop(sid, None)
        self._snapshots[sid] = (length, model.export_prefix_state(cursor_kv=self.cursor_kv), logits, hidden)
        self.telemetry.saved_snapshots += 1
        while len(self._snapshots) > self.max_snapshots:
            self._snapshots.popitem(last=False)

    def prefill(self, model: HybridMoEModel, prompt_tokens: list[int]) -> tuple[Any, Any, int]:
        """Bring `model` to the end of `prompt_tokens`, reusing the deepest valid snapshot.

        Returns `(last_token_logits [1, V], last_token_hidden [1, H], matched_prefix_tokens)`.
        """
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        self.telemetry.queries += 1
        toks = [int(t) for t in prompt_tokens]
        total = len(toks)

        slot_ids, _ = self.radix.match_prefix(toks)
        matched_len = 0
        restored = None
        for depth in range(len(slot_ids), 0, -1):
            snap = self._snapshots.get(int(slot_ids[depth - 1]))
            if snap is not None and snap[0] <= total:
                restored = snap
                matched_len = snap[0]
                self._snapshots.move_to_end(int(slot_ids[depth - 1]))
                break

        if restored is not None:
            try:
                model.import_prefix_state(restored[1])
                self.telemetry.matched_tokens += matched_len
                self._invalidate_deeper_than(matched_len)
                if matched_len == total:
                    return restored[2], restored[3], matched_len
            except RuntimeError:
                matched_len = 0
                model.reset_cache()
                self._invalidate_deeper_than(0)
        else:
            model.reset_cache()
            self._invalidate_deeper_than(0)

        # Snapshot targets: periodic checkpoints and the last block boundary of this prompt (turn boundary).
        targets = set(
            range(((matched_len // self.snapshot_every) + 1) * self.snapshot_every, total + 1, self.snapshot_every)
        )
        last_boundary = (total // self.block_size) * self.block_size
        if last_boundary > matched_len:
            targets.add(last_boundary)

        cur = matched_len
        last_logits: Any = None
        last_hidden: Any = None
        while cur < total:
            end = min(total, cur + self.prefill_chunk)
            nxt = [t for t in targets if cur < t <= end]
            if nxt:
                end = min(nxt)
            logits_chunk, hidden_chunk = model.forward_with_hidden(toks[cur:end], last_logits_only=True)
            if getattr(model, "_dflash_observer", None) is not None:
                model._dflash_observer.ingest_target_features(model._dflash_captured_layers)
            self.telemetry.computed_tokens += end - cur
            last_logits = logits_chunk[-1:]
            last_hidden = hidden_chunk[-1:]
            cur = end
            if cur in targets:
                self._save(model, toks, cur, last_logits, last_hidden)

        assert last_logits is not None and last_hidden is not None
        return last_logits, last_hidden, matched_len
