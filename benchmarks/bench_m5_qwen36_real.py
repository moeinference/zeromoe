#!/usr/bin/env python3
"""Real `Qwen3.6-35B-A3B` (40L x 256E top-8) Local Apple Silicon M5 Benchmark (`Mode A` & `ExpertFlow-SSD`)."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx

from benchmarks.bench_m5_live import LRU_SOURCE_CODE, WIKI_EVAL_PROSE
from zeromoe.cache import HybridStateCache
from zeromoe.cli import compute_sequence_ppl
from zeromoe.models import HybridMoEModel
from zeromoe.runtime.expert_pool import TieredExpertPool
from zeromoe.serve import SlabTokenizer
from zeromoe.slab_format import pull_and_build_hf_slab
from zeromoe.speculate import CascadedSpecEngine

SLAB_DIR = Path("/Users/igor/Projects/zeromoe/qwen36_35b_m5.zmoe")
OUT_JSON = Path("/Users/igor/Projects/zeromoe/results/m5_qwen36_real.json")

PROMPT_USER = (
    "Refactor the Python `LRUCache` module below to add `hits` and `misses` counters and a "
    "`stats()` method returning a dict with hits, misses, and current size, keeping `Node` "
    "and all existing methods intact:\n\n"
    f"```python\n{LRU_SOURCE_CODE}\n```"
)


def main() -> None:
    if (SLAB_DIR / "manifest.json").exists():
        print(f"[M5 Qwen3.6] Reusing existing {SLAB_DIR}", flush=True)
        pack_s = 0.0
    else:
        print("[M5 Qwen3.6] Stream-pulling & packing mlx-community/Qwen3.6-35B-A3B-4bit -> .zmoe 2+2...", flush=True)
        t0 = time.perf_counter()
        pull_and_build_hf_slab("mlx-community/Qwen3.6-35B-A3B-4bit", SLAB_DIR, delete_shards_after_pack=True)
        pack_s = round(time.perf_counter() - t0, 2)
        print(f"[M5 Qwen3.6] Packed in {pack_s}s", flush=True)

    chat_formatted = f"<|im_start|>user\n{PROMPT_USER}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n"
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": "Apple Silicon M5 (24 GB Unified Memory, F_NOCACHE NVMe)",
        "model_id": "mlx-community/Qwen3.6-35B-A3B-4bit",
        "pack_seconds": pack_s,
    }

    # --- 1) Mode A: 100% resident in M5 24 GB Unified Memory (`16 Hot-4b + 240 Warm-2b = 256/256`, ~12.6 GiB) ---
    print("[M5 Qwen3.6] Loading Mode A (16 Hot-4bit + 240 Warm-2bit = 256/256, ~12.6 GiB, zero swap)...", flush=True)
    m_a = HybridMoEModel.from_zmoe(SLAB_DIR, cold_ssd=True, policy="auto", backend="mlx")
    gc.collect()
    m_a.pool = TieredExpertPool(
        SLAB_DIR, hot_slots_per_layer=16, warm_slots_per_layer=240, policy="auto", defer_warm_load=True
    )
    for b in m_a.blocks:
        m_a.pool.populate_layer_warm(b.layer_idx)
        b.moe.pool = m_a.pool
        b.moe.sync_resident_device_bank()
        m_a.pool.hot_bank[b.layer_idx] = [None] * m_a.pool.hot_cap
        m_a.pool.warm_bank[b.layer_idx] = [None] * m_a.pool.warm_cap
    gc.collect()

    tok = SlabTokenizer(SLAB_DIR, vocab_size=m_a.vocab_size)
    eval_ids = tok.encode(WIKI_EVAL_PROSE)[:256]
    ppl_a = compute_sequence_ppl(m_a, eval_ids)
    print(f"[M5 Qwen3.6] Mode A PPL (16 Hot-4b + 240 Warm-2b) = {ppl_a:.4f}", flush=True)

    p_ids = tok.encode(chat_formatted)
    seed_ids = tok.encode(LRU_SOURCE_CODE)

    eng_1 = CascadedSpecEngine(m_a, max_draft_tokens=0)
    _ = eng_1.generate(p_ids[:16], max_new_tokens=4, use_radix_cache=False)
    mx.synchronize()
    res_1tok = eng_1.generate(p_ids, max_new_tokens=128, use_radix_cache=False)
    print(f"[M5 Qwen3.6] Mode A 1-tok: {res_1tok.tok_per_sec} tok/s | prefill={res_1tok.prefill_ms:.1f} ms", flush=True)

    cache_a = HybridStateCache(block_size=64, max_slots=128)
    eng_s = CascadedSpecEngine(m_a, state_cache=cache_a, max_draft_tokens=15)
    res_spec = eng_s.generate(p_ids, max_new_tokens=128, seed_reference_tokens=seed_ids)
    exact_match = res_spec.output_tokens == res_1tok.output_tokens
    sample_code = tok.decode(res_spec.output_tokens)
    print(
        f"[M5 Qwen3.6] Mode A Spec: {res_spec.tok_per_sec} tok/s | tok/verify={res_spec.mean_tokens_per_verify} "
        f"| exact100={exact_match}",
        flush=True,
    )
    print(f"[M5 Qwen3.6] Sample Python:\n{sample_code[:350]}\n", flush=True)

    fork_ids = [*p_ids, *tok.encode("\nNow add `clear(self) -> None`:\n")]
    res_fork = eng_s.generate(fork_ids, max_new_tokens=64, seed_reference_tokens=seed_ids)

    report["mode_a_m5_24gb"] = {
        "hot_4bit_per_layer": 16,
        "warm_2bit_per_layer": 240,
        "perplexity": ppl_a,
        "1tok": asdict(res_1tok),
        "cascaded_spec": {
            **asdict(res_spec),
            "greedy_exact_match_100pct": exact_match,
            "generated_code": sample_code,
        },
        "multiturn_fork_ttft_ms": res_fork.prefill_ms,
        "multiturn_fork_matched_tokens": res_fork.prefill_matched_tokens,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    del m_a, eng_1, eng_s, cache_a
    gc.collect()
    mx.clear_cache()

    # --- 2) Mode B: Cold-SSD F_NOCACHE (`16 Hot-4bit + 48 Warm-2bit = 64/256` resident, 75% on Cold NVMe SSD!) ---
    print(
        "[M5 Qwen3.6] Loading Mode B Cold-SSD F_NOCACHE (16 Hot-4b + 48 Warm-2b + ExpertFlow-SSD + nucleus p=0.88)...",
        flush=True,
    )
    m_b = HybridMoEModel.from_zmoe(SLAB_DIR, cold_ssd=True, policy="nucleus", nocache_ssd=True, backend="mlx")
    m_b.pool = TieredExpertPool(
        SLAB_DIR,
        hot_slots_per_layer=16,
        warm_slots_per_layer=48,
        policy="nucleus",
        nucleus_p=0.88,
        min_ssd_weight=0.035,
        nocache_ssd=True,
    )
    for b in m_b.blocks:
        b.moe.pool = m_b.pool
        b.moe.sync_resident_device_bank()

    ppl_b = compute_sequence_ppl(m_b, eval_ids[:128])
    m_b.pool.telemetry.nvme_bytes_read = 0
    eng_b = CascadedSpecEngine(m_b, state_cache=HybridStateCache(block_size=64, max_slots=64), max_draft_tokens=15)
    res_b = eng_b.generate(p_ids, max_new_tokens=128, seed_reference_tokens=seed_ids)
    nvme_mib = m_b.pool.telemetry.nvme_bytes_read / (1024**2)
    tele_b = {
        "tier0_hot_hits": m_b.pool.telemetry.tier0_hot_hits,
        "tier1_warm_hits": m_b.pool.telemetry.tier1_warm_hits,
        "tier2_ssd_hits": m_b.pool.telemetry.tier2_ssd_hits,
        "async_prefetch_hits": m_b.pool.telemetry.async_prefetch_hits,
        "async_prefetch_misses": m_b.pool.telemetry.async_prefetch_misses,
        "lfu_promotions_to_warm": m_b.pool.telemetry.lfu_promotions_to_warm,
        "tier2_nucleus_pruned": m_b.pool.telemetry.tier2_nucleus_pruned,
    }
    print(
        f"[M5 Qwen3.6] Mode B Cold-SSD F_NOCACHE (nucleus p=0.88): {res_b.tok_per_sec} tok/s "
        f"| PPL={ppl_b:.2f} | nvme={nvme_mib / max(1, len(res_b.output_tokens)):.2f} MiB/tok | tele={tele_b}",
        flush=True,
    )

    report["mode_b_m5_cold_ssd_fnocache_nucleus"] = {
        "hot_4bit_per_layer": 16,
        "warm_2bit_per_layer": 48,
        "perplexity": ppl_b,
        "nvme_mib_per_tok": round(nvme_mib / max(1, len(res_b.output_tokens)), 2),
        "telemetry": tele_b,
        **asdict(res_b),
        "generated_code": tok.decode(res_b.output_tokens),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[M5 Qwen3.6] COMPLETE! Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
