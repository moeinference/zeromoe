"""Offline Zipf Expert Rank Calibration & Physical `.zmoe` Disk Reordering (`0 ms` Cold Start)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

from zeromoe.checkpoints.manifest import ExpertRecordLayout, ZMoeManifest
from zeromoe.hw_profile import allocate_entropy_layer_budgets


def _build_lo_byte_inner_lut() -> np.ndarray:
    lut = np.zeros((256,), dtype=np.uint8)
    for b in range(256):
        cnt = 0
        for shift in (0, 2, 4, 6):
            q = (b >> shift) & 0x3
            if q in (1, 2):
                cnt += 1
        lut[b] = cnt
    return lut


_LO_BYTE_INNER_LUT = _build_lo_byte_inner_lut()


def compute_slab_projection_quant_err_sq(slab_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(err_w13_sq, err_w2_sq)` (`[L, E]` float64 each) across `.zmoe v1` (`2+2`) or `.zmoe v2` (`2+1+1`)."""
    sdir = Path(slab_dir)
    manifest = ZMoeManifest.load(sdir)
    layout = ExpertRecordLayout(**manifest.layout)
    num_l = manifest.num_layers
    num_e = manifest.num_experts
    err13_sq = np.zeros((num_l, num_e), dtype=np.float64)
    err2_sq = np.zeros((num_l, num_e), dtype=np.float64)

    hi_path = sdir / "experts_hi.bin"
    lo_path = sdir / "experts_lo.bin"
    mid_path = sdir / "experts_mid.bin"
    lo1_path = sdir / "experts_lo1.bin"
    is_v2 = manifest.numeric_format_version == 2
    has_lo_v1 = (not is_v2) and (not manifest.hi_only) and lo_path.exists() and lo_path.stat().st_size >= (
        num_l * num_e * layout.lo_stride_bytes
    )

    off_s13 = layout.w13_hi_bytes
    end_s13 = off_s13 + layout.w13_scale_bytes
    off_s2 = layout.w13_hi_bytes + layout.w13_scale_bytes + layout.w13_zero_bytes + layout.w2_hi_bytes
    end_s2 = off_s2 + layout.w2_scale_bytes
    n_g13 = layout.w13_scale_bytes // 2
    n_g2 = layout.w2_scale_bytes // 2

    hi_layer_bytes = num_e * layout.hi_stride_bytes
    lo_layer_bytes = num_e * layout.lo_stride_bytes

    with open(hi_path, "rb") as f_hi:
        f_lo = open(lo_path, "rb") if has_lo_v1 else None
        try:
            for l_i in range(num_l):
                hi_buf = np.frombuffer(f_hi.read(hi_layer_bytes), dtype=np.uint8).reshape(num_e, layout.hi_stride_bytes)
                s13 = (
                    hi_buf[:, off_s13:end_s13]
                    .copy()
                    .view(np.float16)
                    .reshape(num_e, n_g13)
                    .astype(np.float64)
                )
                s2 = (
                    hi_buf[:, off_s2:end_s2]
                    .copy()
                    .view(np.float16)
                    .reshape(num_e, n_g2)
                    .astype(np.float64)
                )
                if f_lo is not None:
                    lo_buf = np.frombuffer(f_lo.read(lo_layer_bytes), dtype=np.uint8).reshape(
                        num_e, layout.lo_stride_bytes
                    )
                    lo13 = lo_buf[:, : layout.w13_lo_bytes].reshape(num_e, n_g13, 16)
                    lo2 = lo_buf[:, layout.w13_lo_bytes : layout.w13_lo_bytes + layout.w2_lo_bytes].reshape(
                        num_e, n_g2, 16
                    )
                    in13 = _LO_BYTE_INNER_LUT[lo13].sum(axis=-1, dtype=np.float64)
                    in2 = _LO_BYTE_INNER_LUT[lo2].sum(axis=-1, dtype=np.float64)
                    err13_sq[l_i] = np.sum((s13 * s13) * (144.0 - 2.0 * in13), axis=-1)
                    err2_sq[l_i] = np.sum((s2 * s2) * (144.0 - 2.0 * in2), axis=-1)
                else:
                    # Expected variance under uniform `q_lo in {0, 1, 2, 3}`: `64 * 1.25 = 80.0` per group;
                    # for v2 (`M3` has `Mid` plane when present), scale by 0.25 if `experts_mid.bin` exists.
                    mult = 20.0 if (is_v2 and mid_path.exists() and lo1_path.exists()) else 80.0
                    err13_sq[l_i] = mult * np.sum(s13 * s13, axis=-1)
                    err2_sq[l_i] = mult * np.sum(s2 * s2, axis=-1)
        finally:
            if f_lo is not None:
                f_lo.close()
    return err13_sq, err2_sq


def compute_slab_expert_quant_err_sq(slab_dir: str | Path) -> np.ndarray:
    """Compute `||W_4b - W_cold||_F^2` (`[L, E]` float64) across `w13` + `w2` from `.zmoe` bit-planes."""
    e13, e2 = compute_slab_projection_quant_err_sq(slab_dir)
    return e13 + e2


def solve_gemq_bit_allocation(
    freq: np.ndarray,
    quant_err_sq: np.ndarray,
    byte_budget: int,
    hot_bytes: int,
    warm_bytes: int,
    *,
    min_hot_per_layer: int = 1,
) -> list[list[bool]]:
    """Exact LP-optimal `GEMQ` (`arXiv:2605.23078`) 4-bit/2-bit expert bit-allocation across all `(l, e)` pairs.

    Minimizes `sum_{l,e} (1 - x_{l,e}) * freq[l, e] * quant_err_sq[l, e]` subject to total expert memory
    `sum_{l,e} (x_{l,e} * hot_bytes + (1 - x_{l,e}) * warm_bytes) <= byte_budget` and per-layer lower bound
    `sum_e x_{l,e} >= min_hot_per_layer`. Because every `(l, e)` upgrade has identical marginal byte cost
    `hot_bytes - warm_bytes`, greedy ranking by `gain = freq * quant_err_sq` is the exact LP & integer optimum.
    """
    f_arr = np.asarray(freq, dtype=np.float64)
    e_arr = np.asarray(quant_err_sq, dtype=np.float64)
    if f_arr.shape != e_arr.shape or f_arr.ndim != 2:
        raise ValueError(f"Expected matching 2D [L, E] shapes for freq {f_arr.shape} and quant_err_sq {e_arr.shape}")
    num_l, num_e = f_arr.shape
    total_e = num_l * num_e
    base_warm_bytes = total_e * max(0, int(warm_bytes))
    upgrade_bytes = max(1, int(hot_bytes) - max(0, int(warm_bytes)))
    k_max = min(total_e, max(0, (int(byte_budget) - base_warm_bytes) // upgrade_bytes))

    mask = np.zeros((num_l, num_e), dtype=bool)
    if k_max <= 0:
        return mask.tolist()

    gains = np.maximum(0.0, f_arr) * np.maximum(0.0, e_arr)
    eff_min = min(num_e, max(0, int(min_hot_per_layer)))
    selected = 0
    if eff_min > 0 and k_max >= num_l * eff_min:
        for l_i in range(num_l):
            # Deterministic tie-break: higher gain -> higher freq -> lower expert index
            order_l = sorted(range(num_e), key=lambda e: (-float(gains[l_i, e]), -float(f_arr[l_i, e]), e))
            for e_i in order_l[:eff_min]:
                mask[l_i, e_i] = True
                selected += 1

    rem = k_max - selected
    if rem > 0:
        candidates = [
            (l_i, e_i)
            for l_i in range(num_l)
            for e_i in range(num_e)
            if not mask[l_i, e_i]
        ]
        candidates.sort(key=lambda le: (-float(gains[le[0], le[1]]), -float(f_arr[le[0], le[1]]), le[0], le[1]))
        for l_i, e_i in candidates[:rem]:
            mask[l_i, e_i] = True

    return mask.tolist()


def solve_rco_mid_allocation(
    freq: np.ndarray,
    err_w13: np.ndarray,
    err_w2: np.ndarray,
    mid_budget_bytes: int,
    w2_mid_bytes: int,
    w13_mid_bytes: int,
    *,
    w2_priority_weight: float = 2.0,
) -> tuple[list[list[bool]], list[list[bool]]]:
    """RCO `w2 > w13` `Mid`-plane priority allocator for `.zmoe v2`.

    Because `w2` (`down_proj`) writes directly into the residual stream without SiLU gating attenuation and costs
    half as many bytes as `w13` (`gate_up_proj`), `w2` `Mid`-planes receive `w2_priority_weight` (`>=2x`) priority
    per byte under a bounded `Mid`-plane memory budget.
    """
    f_arr = np.asarray(freq, dtype=np.float64)
    e13_arr = np.asarray(err_w13, dtype=np.float64)
    e2_arr = np.asarray(err_w2, dtype=np.float64)
    if f_arr.shape != e13_arr.shape or f_arr.shape != e2_arr.shape or f_arr.ndim != 2:
        raise ValueError("freq, err_w13, err_w2 must have identical 2D [L, E] shapes")

    num_l, num_e = f_arr.shape
    w2_b = max(1, int(w2_mid_bytes))
    w13_b = max(1, int(w13_mid_bytes))
    w2_mask = np.zeros((num_l, num_e), dtype=bool)
    w13_mask = np.zeros((num_l, num_e), dtype=bool)

    candidates: list[tuple[float, int, int, int, int]] = []
    for l_i in range(num_l):
        for e_i in range(num_e):
            f_val = max(0.0, float(f_arr[l_i, e_i]))
            s2 = float(w2_priority_weight) * f_val * max(0.0, float(e2_arr[l_i, e_i])) / float(w2_b)
            s13 = f_val * max(0.0, float(e13_arr[l_i, e_i])) / float(w13_b)
            # Kind 0 = w2 (higher priority on ties), Kind 1 = w13
            candidates.append((s2, 0, w2_b, l_i, e_i))
            candidates.append((s13, 1, w13_b, l_i, e_i))

    candidates.sort(key=lambda item: (-item[0], item[1], item[3], item[4]))
    rem_bytes = max(0, int(mid_budget_bytes))
    for _, kind, cost, l_i, e_i in candidates:
        if cost <= rem_bytes:
            rem_bytes -= cost
            if kind == 0:
                w2_mask[l_i, e_i] = True
            else:
                w13_mask[l_i, e_i] = True

    return w2_mask.tolist(), w13_mask.tolist()


NARIQ_CALIBRATION_DOMAINS: tuple[str, ...] = (
    # 1. Multi-turn coding (Python, Rust, CUDA/Triton)
    (
        "def binary_search_lower(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n\n"
        "pub fn merge_2p1p1(hi: u32, mid: u32, lo1: u32) -> u32 {\n"
        "    (hi << 2) | (mid << 1) | lo1\n"
        "}\n"
    ),
    # 2. JSON tool-calling & agentic traces
    (
        '{"tool_call": {"name": "read_file", "arguments": {"path": "crates/zeromoe-rs/src/bitplane_simd.rs", '
        '"start_line": 1, "end_line": 120}}}\n'
        '{"tool_result": {"status": "ok", "bytes": 4096, "summary": "Packed 2+1+1 bitplanes with FP16 outliers"}}\n'
        '{"tool_call": {"name": "run_command", "arguments": {"CommandLine": "cargo test --release"}}}\n'
    ),
    # 3. RU/EN bilingual technical reasoning
    (
        "Архитектура .zmoe v2 разделяет 4-битные веса экспертов на три битовые плоскости (2+1+1): "
        "Hi (2.5 bpw с гауссовой LUT {2.45, 5.85, 9.15, 12.55}), Mid (1.0 bpw для Profile M3) и "
        "Lo1 (1.0 bpw для точного 4-битного восстановления), дополненные FP16-колонками выбросов.\n"
        "In RCO ordering, W2 down-projection Mid-planes take strict priority over W13 gate/up planes "
        "because W2 injects directly into the residual stream without SiLU attenuation.\n"
    ),
    # 4. Formal math & probability derivations
    (
        "Theorem (MSE-Optimal Clipping): Given activation scales a_j = sqrt(E[x_j^2]), minimizing "
        "|| (W - W_4) diag(a) ||_F^2 + 0.5 || (W - W_3) diag(a) ||_F^2 over gamma in [0.76, 1.00] "
        "balances 4-bit hot fidelity against 3-bit Profile M3 cold reconstruction error.\n"
    ),
)


def build_nariq_calibration_tokens(
    tokenizer: Any | None,
    *,
    target_tokens: int = 102400,
    vocab_size: int = 32000,
) -> list[int]:
    """Generate a deterministic `NariQ` multi-domain token sequence (`target_tokens`, streaming-friendly)."""
    n_target = max(16, int(target_tokens))
    if tokenizer is not None:
        domain_ids: list[list[int]] = []
        for dom in NARIQ_CALIBRATION_DOMAINS:
            enc = tokenizer.encode(dom)
            ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
            if ids:
                domain_ids.append([int(t) for t in ids])
        if domain_ids:
            out: list[int] = []
            d_idx = 0
            while len(out) < n_target:
                chunk = domain_ids[d_idx % len(domain_ids)]
                need = min(len(chunk), n_target - len(out))
                out.extend(chunk[:need])
                d_idx += 1
            return out

    # Fallback deterministic multi-domain synthetic token mixer when no tokenizer.json is bundled
    v_lim = max(16, int(vocab_size))
    out_syn: list[int] = []
    for idx in range(n_target):
        dom = idx % 4
        base = ((idx * 17 + dom * 31 + 5) % max(4, v_lim - 4)) + 2
        out_syn.append(int(base))
    return out_syn


def calibrate_nariq_slab(
    slab_dir: str | Path,
    *,
    model: Any | None = None,
    target_tokens: int = 102400,
    chunk_size: int = 512,
    physically_reorder: bool = False,
    memory_budget_gb: float | None = None,
    backend: str | None = None,
    mid_budget_ratio: float = 0.5,
) -> dict[str, Any]:
    """Run streaming `NariQ` multi-domain calibration + RCO `w2 > w13` `Mid`-plane priority allocation."""
    sdir = Path(slab_dir)
    manifest = ZMoeManifest.load(sdir)
    if model is None:
        from zeromoe.models.registry import HybridMoEModel

        model = HybridMoEModel.from_zmoe(
            sdir,
            memory_budget_gb=memory_budget_gb,
            backend=backend,
        )

    tok = None
    tok_file = sdir / "tokenizer.json"
    if tok_file.exists():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_file))

    tokens = build_nariq_calibration_tokens(
        tok,
        target_tokens=target_tokens,
        vocab_size=int(getattr(model, "vocab_size", 32000)),
    )

    num_l = manifest.num_layers
    num_e = manifest.num_experts
    counts = np.zeros((num_l, num_e), dtype=np.int64)
    act_accum = np.zeros((num_l, manifest.hidden_dim), dtype=np.float64)
    act_count = 0

    step_chunk = max(32, int(chunk_size))
    model.reset_cache()
    traces = model.set_router_record(True)
    try:
        for off in range(0, len(tokens), step_chunk):
            if off > 0 and (off % 4096) == 0:
                model.reset_cache()
            chunk = tokens[off : off + step_chunk]
            if not chunk:
                continue
            _, hidden = model.forward_with_hidden(chunk, last_logits_only=False)
            if hasattr(hidden, "detach"):
                h_np = hidden.detach().cpu().float().numpy()
            else:
                h_np = np.asarray(hidden, dtype=np.float32)
            if h_np.ndim == 2 and h_np.shape[-1] == manifest.hidden_dim:
                act_accum += np.sum(np.abs(h_np), axis=0)[None, :]
                act_count += int(h_np.shape[0])
            for l_idx in range(num_l):
                for batch_ids in traces[l_idx]:
                    arr = (
                        batch_ids.detach().cpu().numpy().astype(np.int64).reshape(-1)
                        if hasattr(batch_ids, "detach")
                        else np.asarray(batch_ids, dtype=np.int64).reshape(-1)
                    )
                    valid = arr[(arr >= 0) & (arr < num_e)]
                    if valid.size > 0:
                        np.add.at(counts[l_idx], valid, 1)
                traces[l_idx].clear()
    finally:
        model.set_router_record(False)

    zipf_order: list[list[int]] = []
    entropies: list[float] = []
    freq_mat = np.zeros((num_l, num_e), dtype=np.float64)
    for l_idx in range(num_l):
        c_sum = float(np.sum(counts[l_idx]))
        freq_mat[l_idx] = (counts[l_idx].astype(np.float64) + 1e-3) / (c_sum + 1e-3 * num_e)
        entropies.append(round(compute_shannon_entropy_nats(counts[l_idx]), 5))
        zipf_order.append(sorted(range(num_e), key=lambda e: (-int(counts[l_idx, e]), e)))

    default_hot_tot = num_l * max(1, int(round(num_e * 0.25)))
    hot_budgets = allocate_entropy_layer_budgets(entropies, default_hot_tot, num_e, min_per_layer=1)

    err13, err2 = compute_slab_projection_quant_err_sq(sdir)
    layout = ExpertRecordLayout(**manifest.layout)
    w2_b = layout.w2_mid_bytes or ((manifest.hidden_dim * manifest.moe_inter_dim) // 8)
    w13_b = layout.w13_mid_bytes or ((2 * manifest.moe_inter_dim * manifest.hidden_dim) // 8)
    total_mid_bytes = num_l * num_e * (w2_b + w13_b)
    mid_budget = int(round(total_mid_bytes * max(0.0, min(1.0, float(mid_budget_ratio)))))
    rco_w2_mask, rco_w13_mask = solve_rco_mid_allocation(
        freq_mat,
        err13,
        err2,
        mid_budget_bytes=mid_budget,
        w2_mid_bytes=w2_b,
        w13_mid_bytes=w13_b,
        w2_priority_weight=2.0,
    )

    if physically_reorder:
        physically_reorder_slab_experts(sdir, zipf_order)
        manifest = ZMoeManifest.load(sdir)
        manifest.zipf_order = [list(range(num_e)) for _ in range(num_l)]
        manifest.physically_zipf_sorted = True
    else:
        manifest.zipf_order = zipf_order

    manifest.layer_entropies = entropies
    manifest.layer_hot_budgets = hot_budgets
    manifest.entropy_calibration_tokens = len(tokens)
    manifest.calibration_corpus = "nariq"
    manifest.rco_w2_mid_mask = rco_w2_mask
    manifest.rco_w13_mid_mask = rco_w13_mask
    manifest.save(sdir)

    act_scales = (act_accum / max(1, act_count)).astype(np.float32)
    return {
        "tokens": len(tokens),
        "zipf_order": manifest.zipf_order,
        "entropies": entropies,
        "rco_w2_mid_mask": rco_w2_mask,
        "rco_w13_mid_mask": rco_w13_mask,
        "act_scales": act_scales,
    }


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
    gemq: bool = False,
    gemq_hot_ratio: float = 0.25,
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
    freq_mat = np.zeros((manifest.num_layers, num_e), dtype=np.float64)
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
        c_sum = float(np.sum(counts))
        # Laplace smoothing (`+ 1e-3`) keeps unseen tail experts strictly ordered by weight MSE if needed
        freq_mat[l_idx] = (counts.astype(np.float64) + 1e-3) / (c_sum + 1e-3 * num_e)
        entropies.append(round(compute_shannon_entropy_nats(counts), 5))
        # Stable sort descending by hit count so ties preserve original expert index determinism
        ranked = sorted(range(num_e), key=lambda e: (-int(counts[e]), e))
        zipf_order.append(ranked)

    default_hot_tot = manifest.num_layers * max(1, int(round(num_e * 0.25)))
    hot_budgets = allocate_entropy_layer_budgets(entropies, default_hot_tot, num_e, min_per_layer=1)

    gemq_mask: list[list[bool]] | None = None
    if gemq and not manifest.hi_only:
        err_sq = compute_slab_expert_quant_err_sq(sdir)
        hot_b = int(manifest.layout["hot_4bit_expert_bytes"])
        warm_b = int(manifest.layout["hi_record_bytes"])
        target_hot = manifest.num_layers * max(1, min(num_e, int(round(num_e * float(gemq_hot_ratio)))))
        total_e = manifest.num_layers * num_e
        byte_budget = target_hot * hot_b + (total_e - target_hot) * warm_b
        gemq_mask = solve_gemq_bit_allocation(freq_mat, err_sq, byte_budget, hot_b, warm_b, min_hot_per_layer=1)

    if physically_reorder:
        physically_reorder_slab_experts(sdir, zipf_order)
        identity = [list(range(num_e)) for _ in range(manifest.num_layers)]
        manifest = ZMoeManifest.load(sdir)
        manifest.zipf_order = identity
        manifest.physically_zipf_sorted = True
        manifest.layer_entropies = entropies
        manifest.layer_hot_budgets = hot_budgets
        manifest.entropy_calibration_tokens = len(calibration_tokens)
        if gemq_mask is not None:
            manifest.gemq_hot_mask = [
                [bool(gemq_mask[l_i][old_e]) for old_e in zipf_order[l_i]] for l_i in range(manifest.num_layers)
            ]
        else:
            manifest.gemq_hot_mask = None
        manifest.save(sdir)
        return identity

    manifest.zipf_order = zipf_order
    manifest.layer_entropies = entropies
    manifest.layer_hot_budgets = hot_budgets
    manifest.entropy_calibration_tokens = len(calibration_tokens)
    manifest.gemq_hot_mask = gemq_mask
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
        if manifest.numeric_format_version == 2:
            if layout.mid_stride_bytes > 0:
                _permute_bin(sdir / "experts_mid.bin", layout.mid_stride_bytes)
            if layout.lo1_stride_bytes > 0:
                _permute_bin(sdir / "experts_lo1.bin", layout.lo1_stride_bytes)
        else:
            _permute_bin(sdir / "experts_lo.bin", layout.lo_stride_bytes)

    outliers_p = sdir / "outliers.safetensors"
    if manifest.numeric_format_version == 2 and outliers_p.exists():
        raw_out = dict(load_file(str(outliers_p)))
        new_out: dict[str, np.ndarray] = {}
        for l_i in range(num_l):
            for new_e, old_e in enumerate(zipf_order[l_i]):
                for suf in ("w13_outlier_idx", "w13_outlier_w", "w2_outlier_idx", "w2_outlier_w"):
                    old_k = f"layers.{l_i}.experts.{old_e}.{suf}"
                    if old_k in raw_out:
                        new_out[f"layers.{l_i}.experts.{new_e}.{suf}"] = raw_out[old_k]
        if not new_out and "_outlier_empty" in raw_out:
            new_out["_outlier_empty"] = raw_out["_outlier_empty"]
        elif not new_out:
            new_out["_outlier_empty"] = np.zeros((0,), dtype=np.uint16)
        tmp_o = outliers_p.with_suffix(".safetensors.tmp")
        save_file(new_out, str(tmp_o))
        os.replace(tmp_o, outliers_p)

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

    # Keep manifest metadata aligned with the new physical expert slot layout
    if manifest.gemq_hot_mask is not None and len(manifest.gemq_hot_mask) == num_l:
        manifest.gemq_hot_mask = [
            [bool(manifest.gemq_hot_mask[l_i][old_e]) for old_e in zipf_order[l_i]] for l_i in range(num_l)
        ]
    if manifest.rco_w2_mid_mask is not None and len(manifest.rco_w2_mid_mask) == num_l:
        manifest.rco_w2_mid_mask = [
            [bool(manifest.rco_w2_mid_mask[l_i][old_e]) for old_e in zipf_order[l_i]] for l_i in range(num_l)
        ]
    if manifest.rco_w13_mid_mask is not None and len(manifest.rco_w13_mid_mask) == num_l:
        manifest.rco_w13_mid_mask = [
            [bool(manifest.rco_w13_mid_mask[l_i][old_e]) for old_e in zipf_order[l_i]] for l_i in range(num_l)
        ]
    manifest.zipf_order = [list(range(num_e)) for _ in range(num_l)]
    manifest.physically_zipf_sorted = True
    manifest.save(sdir)
