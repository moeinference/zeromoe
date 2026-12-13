"""Offline Zipf Expert Rank Calibration & Physical `.zmoe` Disk Reordering (`0 ms` Cold Start)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

from zeromoe.checkpoints.manifest import ExpertRecordLayout, ZMoeManifest
from zeromoe.hw_profile import allocate_entropy_layer_budgets


def compute_shannon_entropy_nats(probs_or_counts: np.ndarray) -> float:
    """Compute empirical Shannon entropy `H = -sum_e p_e log(p_e)` in nats over non-zero routing frequencies."""
    arr = np.asarray(probs_or_counts, dtype=np.float64).reshape(-1)
    tot = float(np.sum(arr))
    if tot <= 0.0:
        return float(np.log(max(1, arr.size)))
    p = arr[arr > 0.0] / tot
    return float(-np.sum(p * np.log(p)))

DEFAULT_CALIBRATION_TEXT = """\
def merge_k_sorted_lists(lists: list[list[int]]) -> list[int]:
    import heapq
    heap: list[tuple[int, int, int]] = []
    for list_idx, arr in enumerate(lists):
        if arr:
            heapq.heappush(heap, (arr[0], list_idx, 0))
    merged: list[int] = []
    while heap:
        val, list_idx, elem_idx = heapq.heappop(heap)
        merged.append(val)
        nxt = elem_idx + 1
        if nxt < len(lists[list_idx]):
            heapq.heappush(heap, (lists[list_idx][nxt], list_idx, nxt))
    return merged

// Rust 16KB Metal-aligned zero-copy NVMe pread worker
pub fn align_metal_page(n: usize) -> usize {
    (n + 16383) & !16383
}

export async function streamChatCompletion(url: string, prompt: string): Promise<string> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: "zeromoe", messages: [{ role: "user", content: prompt }], stream: true }),
  });
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
  return await res.text();
}

Theorem: For a sparse Mixture-of-Experts layer with E experts and top-k routing under a Zipf(alpha) prior,
the expected unique expert union across M verification tokens is E - sum_{e=1}^E (1 - p_e)^M. Because hot
experts absorb the majority of routing probability mass, resident warm caching captures superlinear hits while
only the cold tail touches NVMe bandwidth.

User: Explain why cursor-based KV rollback avoids recomputing prefill states during speculative verification.
Assistant: During an M-token verification step, sequence mixers append K and V projections at positions
[L, L + M) without overwriting prefix slots [0, L). If k < M draft tokens match the target distribution,
committing L + k + 1 simply truncates the logical cursor in O(1) time with zero tensor copies or drift.

Tool call: {"name": "edit_file", "arguments": {"path": "src/engine.py", "start_line": 42, "replacement": "return ok"}}
SELECT user_id, COUNT(*) AS active_sessions FROM events WHERE created_at >= NOW() - INTERVAL '7 days' GROUP BY 1;
"""


def calibrate_slab_zipf(
    slab_dir: str | Path,
    *,
    model: Any | None = None,
    calibration_tokens: list[int] | None = None,
    physically_reorder: bool = False,
    memory_budget_gb: float | None = None,
    backend: str | None = None,
) -> list[list[int]]:
    """Measure per-layer expert routing frequency on a calibration pass and persist `zipf_order` in `manifest.json`.

    When `physically_reorder=True`, permutes `experts_hi.bin`, `experts_lo.bin`, and `layers.{l}.moe.router.*` rows on
    disk so expert `0` is physically the hottest expert (`[0 .. E-1]` contiguous sequential layout for `mmap`/`pread`).
    """
    sdir = Path(slab_dir)
    manifest = ZMoeManifest.load(sdir)

    if model is None:
        from zeromoe.models.registry import HybridMoEModel

        model = HybridMoEModel.from_zmoe(
            sdir,
            memory_budget_gb=memory_budget_gb,
            backend=backend,
        )

    if calibration_tokens is None:
        tok_file = sdir / "tokenizer.json"
        if tok_file.exists():
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tok_file))
            calibration_tokens = list(tok.encode(DEFAULT_CALIBRATION_TEXT).ids)[:512]
        else:
            v_lim = max(16, int(getattr(model, "vocab_size", 64)))
            calibration_tokens = [int((i * 7 + 3) % v_lim) for i in range(min(128, v_lim * 2))]

    model.reset_cache()
    traces = model.set_router_record(True)
    try:
        chunk_sz = 256
        for off in range(0, len(calibration_tokens), chunk_sz):
            chunk = calibration_tokens[off : off + chunk_sz]
            if chunk:
                _ = model.forward_with_hidden(chunk, last_logits_only=True)
    finally:
        model.set_router_record(False)

    num_e = manifest.num_experts
    zipf_order: list[list[int]] = []
    entropies: list[float] = []
    for l_idx in range(manifest.num_layers):
        counts = np.zeros((num_e,), dtype=np.int64)
        for batch_ids in traces[l_idx]:
            if hasattr(batch_ids, "detach"):
                arr = batch_ids.detach().cpu().numpy().astype(np.int64).reshape(-1)
            else:
                arr = np.asarray(batch_ids, dtype=np.int64).reshape(-1)
            valid = arr[(arr >= 0) & (arr < num_e)]
            if valid.size > 0:
                np.add.at(counts, valid, 1)
        entropies.append(round(compute_shannon_entropy_nats(counts), 5))
        # Stable sort descending by hit count so ties preserve original expert index determinism
        ranked = sorted(range(num_e), key=lambda e: (-int(counts[e]), e))
        zipf_order.append(ranked)

    default_hot_tot = manifest.num_layers * max(1, int(round(num_e * 0.25)))
    hot_budgets = allocate_entropy_layer_budgets(entropies, default_hot_tot, num_e, min_per_layer=1)

    if physically_reorder:
        physically_reorder_slab_experts(sdir, zipf_order)
        identity = [list(range(num_e)) for _ in range(manifest.num_layers)]
        manifest = ZMoeManifest.load(sdir)
        manifest.zipf_order = identity
        manifest.physically_zipf_sorted = True
        manifest.layer_entropies = entropies
        manifest.layer_hot_budgets = hot_budgets
        manifest.save(sdir)
        return identity

    manifest.zipf_order = zipf_order
    manifest.layer_entropies = entropies
    manifest.layer_hot_budgets = hot_budgets
    manifest.save(sdir)
    return zipf_order


def physically_reorder_slab_experts(slab_dir: str | Path, zipf_order: list[list[int]]) -> None:
    """Physically permute `experts_hi/lo.bin` and router rows so expert `0..E-1` follows `zipf_order`."""
    sdir = Path(slab_dir)
    manifest = ZMoeManifest.load(sdir)
    layout = ExpertRecordLayout(**manifest.layout)
    num_l = manifest.num_layers
    num_e = manifest.num_experts
    if len(zipf_order) != num_l or any(len(r) != num_e for r in zipf_order):
        raise ValueError(f"Expected [{num_l}][{num_e}] zipf_order permutation")

    def _permute_bin(bin_path: Path, stride: int) -> None:
        if not bin_path.exists() or bin_path.stat().st_size == 0:
            return
        tmp_p = bin_path.with_suffix(".bin.tmp")
        layer_bytes = num_e * stride
        with open(bin_path, "rb") as f_in, open(tmp_p, "wb") as f_out:
            for l_i in range(num_l):
                f_in.seek(l_i * layer_bytes)
                raw_layer = memoryview(f_in.read(layer_bytes))
                for old_e in zipf_order[l_i]:
                    start = int(old_e) * stride
                    f_out.write(raw_layer[start : start + stride])
            f_out.flush()
        os.replace(tmp_p, bin_path)

    _permute_bin(sdir / "experts_hi.bin", layout.hi_stride_bytes)
    if not manifest.hi_only:
        _permute_bin(sdir / "experts_lo.bin", layout.lo_stride_bytes)

    dense_p = sdir / "dense.safetensors"
    raw_dense = dict(load_file(str(dense_p)))
    for l_i in range(num_l):
        perm = np.asarray(zipf_order[l_i], dtype=np.int64)
        rk = f"layers.{l_i}.moe.router.weight"
        if rk in raw_dense:
            raw_dense[rk] = np.ascontiguousarray(raw_dense[rk][perm])
        bk = f"layers.{l_i}.moe.router.score_bias"
        if bk in raw_dense:
            raw_dense[bk] = np.ascontiguousarray(raw_dense[bk][perm])
    tmp_d = dense_p.with_suffix(".safetensors.tmp")
    save_file(raw_dense, str(tmp_d))
    os.replace(tmp_d, dense_p)
