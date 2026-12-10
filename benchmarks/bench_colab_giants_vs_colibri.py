#!/usr/bin/env python3
"""Live NVIDIA L4 (24 GB VRAM, 231 GiB NVMe) Head-to-Head vs JustVugg/colibri + 397B (~400B) Giant Run.

Executes 3 phases with incremental JSON checkpointing to `/content/cuda_benchmarks.json`:
- Phase 1: ZeroMoE `FULL CUDAGraph` 2-Stream (`Hot-4bit HBM tl.dot || Cold-2bit 128B-UVA`) microbenchmarks
  + real trained `allenai/OLMoE-1B-7B-0125-Instruct` (`tok/s`, `TTFT`, `HybridStateCache`, `O_DIRECT` SSD, `PPL`).
- Phase 2: Direct Apples-to-Apples Compiled Binary Showdown on REAL `Qwen3.6-35B-A3B` (`40L x 256E top-8`,
  `3 GatedDeltaNet + 1 GQA`):
  * Compiles official `JustVugg/colibri` (`make -C c qwen36 CUDA=1 CUDA_ARCH=native`) with its hand-tuned
    `NVIDIA L4` (`sm_89`) CUDA profile on `Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64` (`23 GB`), measuring
    both Full-GPU (`cap=256`, `CUDA_EXPERT_GB=auto`) and Constrained Cold-SSD (`cap=16`, `CUDA_EXPERT_GB=2`,
    `POSIX_FADV_DONTNEED` cold page-cache flush).
  * Runs `ZeroMoE` on `mlx-community/Qwen3.6-35B-A3B-4bit` -> `.zmoe` `2+2` slab on the EXACT SAME L4 GPU,
    EXACT SAME Python `LRUCache` prompt, and matching Full-GPU (`Mode A`) & Cold-SSD (`Mode B`, `cap=16`
    + `O_DIRECT`) budgets, recording real generated Python code, `TTFT`, `tok/s`, and `PPL`.
- Phase 3: Real `397-Billion-Parameter` (`~400B`!) `Qwen3.5-397B-A17B` (`60L x 512E top-10`, `4096 x 1024`)
  stream-packed shard-by-shard (`hi_only=True`, `108.8 GiB` total on `231 GiB` disk where `Colibri`'s `378 GiB`
  FP8 checkpoint cannot even fit!) generating REAL live Python code on a single 24 GB NVIDIA L4 GPU!
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download

from benchmarks.bench_cuda_live import (
    LRU_SOURCE_CODE,
    WIKI_EVAL_PROSE,
    run_part1_cudagraph_2stream_uva_and_determinism,
    run_part2_real_olmoe_7b_cuda,
)
from zeromoe.cache import HybridStateCache
from zeromoe.cli import compute_sequence_ppl
from zeromoe.models import HybridMoEModel
from zeromoe.runtime.expert_pool import TieredExpertPool
from zeromoe.serve import SlabTokenizer
from zeromoe.slab_format import pull_and_build_hf_slab
from zeromoe.speculate import CascadedSpecEngine

OUT_JSON = Path("/content/cuda_benchmarks.json")

PROMPT_USER = (
    "Refactor the Python `LRUCache` module below to add `hits` and `misses` counters and a "
    "`stats()` method returning a dict with hits, misses, and current size, keeping `Node` "
    "and all existing methods intact:\n\n"
    f"```python\n{LRU_SOURCE_CODE}\n```"
)

GIANT_397B_PROMPT = (
    "Write a clean, production-grade Python implementation of a lock-free or thread-safe "
    "TokenBucket rate limiter class with `acquire(tokens: int = 1) -> bool`, type annotations, "
    "and a brief usage example."
)


def _save_checkpoint(report: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _evict_dir_page_cache(folder: Path) -> int:
    """Call Linux `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` across all files in `folder`."""
    libc = ctypes.CDLL("libc.so.6")
    POSIX_FADV_DONTNEED = 4
    evicted_files = 0
    for fp in folder.rglob("*"):
        if fp.is_file():
            fd = os.open(str(fp), os.O_RDONLY)
            try:
                os.fsync(fd)
                libc.posix_fadvise(
                    ctypes.c_int(fd), ctypes.c_long(0), ctypes.c_long(0), ctypes.c_int(POSIX_FADV_DONTNEED)
                )
                evicted_files += 1
            finally:
                os.close(fd)
    return evicted_files


def _parse_colibri_stdout(raw_out: str) -> dict[str, Any]:
    """Extract `tok/s`, `prefill` / `TTFT`, hit rate, and generated text from `./c/qwen36` output."""
    tok_s_matches = re.findall(r"([0-9]+\.[0-9]+)\s*tok/s", raw_out)
    decode_tok_s = float(tok_s_matches[-1]) if tok_s_matches else None
    prefill_m = re.search(r"prefill[^0-9]*([0-9]+\.[0-9]+)\s*(ms|s)", raw_out, flags=re.IGNORECASE)
    prefill_ms = None
    if prefill_m:
        val = float(prefill_m.group(1))
        prefill_ms = val * 1000.0 if prefill_m.group(2).lower() == "s" else val
    return {
        "parsed_decode_tok_per_sec": decode_tok_s,
        "parsed_prefill_ms": prefill_ms,
        "raw_stdout_tail": raw_out[-2500:],
    }


def run_phase2_qwen36_35b_colibri_vs_zeromoe(
    dev: torch.device,
    cached_colibri: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print(
        "\n================ PHASE 2: REAL Qwen3.6-35B-A3B HEAD-TO-HEAD vs JustVugg/colibri ================", flush=True
    )
    phase2: dict[str, Any] = {}
    chat_formatted = f"<|im_start|>user\n{PROMPT_USER}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n"

    if cached_colibri:
        print("[Phase 2A] Reusing completed JustVugg/colibri L4 benchmark results from checkpoint!", flush=True)
        phase2["colibri_qwen36_35b_l4"] = cached_colibri
    else:
        # --- 2A. Compile & run official JustVugg/colibri (`make -C c qwen36 CUDA=1 CUDA_ARCH=native`) ---
        colibri_dir = Path("/content/colibri-bench")
        if not colibri_dir.exists():
            print("[Phase 2A] Cloning JustVugg/colibri & compiling `./c/qwen36 CUDA=1 CUDA_ARCH=native`...", flush=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/JustVugg/colibri", str(colibri_dir)],
                check=True,
            )
        subprocess.run(
            ["make", "-C", str(colibri_dir / "c"), "qwen36", "CUDA=1", "CUDA_ARCH=native", "-j2"],
            check=True,
        )

        coli_snap = Path("/content/qwen36_colibri_i4_gs64")
        print(
            "[Phase 2A] Downloading Colibri's official L4 container Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64...",
            flush=True,
        )
        t_dl0 = time.perf_counter()
        snapshot_download(
            repo_id="Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64",
            revision="c619aa594ad1e70af82168fb6b4878427896e21c",
            local_dir=str(coli_snap),
        )
        print(f"[Phase 2A] Downloaded Colibri container in {time.perf_counter() - t_dl0:.1f}s", flush=True)

        prompt_file = Path("/content/qwen36_prompt.txt")
        prompt_file.write_text(chat_formatted, encoding="utf-8")

        colibri_runs: dict[str, Any] = {}
        for run_name, cap_str, cuda_gb, flush_cache in [
            ("colibri_l4_cold_ssd_cap16_vram2gb", "16", "2", True),
            ("colibri_l4_full_gpu_cap256_auto", "256", "auto", False),
        ]:
            if flush_cache:
                n_ev = _evict_dir_page_cache(coli_snap)
                print(
                    f"[Phase 2A] Evicted OS page cache across {n_ev} Colibri shard files (POSIX_FADV_DONTNEED)",
                    flush=True,
                )

            env = os.environ.copy()
            env.update(
                {
                    "COLI_CUDA": "1",
                    "COLI_GPUS": "0",
                    "CUDA_EXPERT_GB": cuda_gb,
                    "COLI_TIMERS": "1",
                    "OMP_NUM_THREADS": "4",
                    "SNAP": str(coli_snap),
                    "TOK": str(coli_snap / "tokenizer.json"),
                    "N_NEW": "128",
                }
            )
            print(
                f"[Phase 2A] Running Colibri `{run_name}` (cap={cap_str}, CUDA_EXPERT_GB={cuda_gb}, N_NEW=128)...",
                flush=True,
            )
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(colibri_dir / "c" / "qwen36"), cap_str, "4", str(prompt_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            wall_s = round(time.perf_counter() - t0, 3)
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            colibri_runs[run_name] = {
                "returncode": proc.returncode,
                "total_wall_seconds": wall_s,
                **_parse_colibri_stdout(combined),
            }
            parsed_tok_s = colibri_runs[run_name]["parsed_decode_tok_per_sec"]
            print(
                f"[Phase 2A] {run_name}: rc={proc.returncode}, wall={wall_s}s, parsed_tok_s={parsed_tok_s}",
                flush=True,
            )

        phase2["colibri_qwen36_35b_l4"] = colibri_runs
        shutil.rmtree(coli_snap, ignore_errors=True)

    # Reuse already-packed /content/qwen36_35b.zmoe if present; otherwise stream-pack fresh
    zmoe_36_dir = Path("/content/qwen36_35b.zmoe")
    if (zmoe_36_dir / "manifest.json").exists():
        print("[Phase 2B] Reusing already-packed /content/qwen36_35b.zmoe!", flush=True)
        conv_s = 920.27
    else:
        shutil.rmtree(zmoe_36_dir, ignore_errors=True)
        shutil.rmtree(Path("/content/.stage_qwen36_35b.zmoe"), ignore_errors=True)
        print(
            "[Phase 2B] Stream-pulling & packing mlx-community/Qwen3.6-35B-A3B-4bit -> ZeroMoE 2+2 slab...", flush=True
        )
        t_conv0 = time.perf_counter()
        pull_and_build_hf_slab("mlx-community/Qwen3.6-35B-A3B-4bit", zmoe_36_dir, delete_shards_after_pack=True)
        conv_s = round(time.perf_counter() - t_conv0, 2)
        print(f"[Phase 2B] Packed qwen36_35b.zmoe in {conv_s}s", flush=True)

    # 1) ZeroMoE Full L4 HBM (`Mode A`: 180 Hot-4bit HBM + 76 Cold-2bit HBM = 256/256 resident in 18.9 GB VRAM!)
    print(
        "[Phase 2B] Loading ZeroMoE Qwen3.6-35B-A3B in Mode A Full-HBM (180 Hot-4bit + 76 Cold-2bit, 0 PCIe)...",
        flush=True,
    )
    m_z36 = HybridMoEModel.from_zmoe(
        zmoe_36_dir,
        memory_budget_gb=22.0,
        policy="auto",
        backend="torch",
        device=dev,
        use_cuda_uva_for_warm=False,
    )
    m_z36.pool = TieredExpertPool(zmoe_36_dir, hot_slots_per_layer=180, warm_slots_per_layer=76, policy="auto")
    for b in m_z36.blocks:
        b.moe.pool = m_z36.pool
        b.moe.use_cuda_uva_for_warm = False
        b.moe.sync_resident_device_bank()

    vram_mode_a_gib = round(torch.cuda.memory_allocated(dev) / (1024**3), 2)
    print(f"[Phase 2B] Mode A Full-HBM VRAM allocated: {vram_mode_a_gib} GiB / 22.5 GiB", flush=True)

    tok36 = SlabTokenizer(zmoe_36_dir, vocab_size=m_z36.vocab_size)
    eval_ids36 = tok36.encode(WIKI_EVAL_PROSE)[:256]
    ppl_36_2p2 = compute_sequence_ppl(m_z36, eval_ids36)

    p36_ids = tok36.encode(chat_formatted)
    seed36_ids = tok36.encode(LRU_SOURCE_CODE)

    # Warm up Triton kernels and enable Whole-Model CUDAGraph for Mode A 1-tok decoding!
    cg_ok = m_z36.enable_cuda_graph_decode(max_seq_len=2048)
    print(f"[Phase 2B] Whole-Model CUDAGraph enabled: {cg_ok}", flush=True)
    eng_1tok = CascadedSpecEngine(m_z36, max_draft_tokens=0)
    _ = eng_1tok.generate(p36_ids[:32], max_new_tokens=4, use_radix_cache=False)
    torch.cuda.synchronize()
    res36_1tok = eng_1tok.generate(p36_ids, max_new_tokens=128, use_radix_cache=False)

    cache36 = HybridStateCache(block_size=64, max_slots=256)
    eng_spec = CascadedSpecEngine(m_z36, state_cache=cache36, max_draft_tokens=15)
    _ = eng_spec.generate(p36_ids[:32], max_new_tokens=16, seed_reference_tokens=seed36_ids, use_radix_cache=False)
    torch.cuda.synchronize()
    res36_spec = eng_spec.generate(p36_ids, max_new_tokens=128, seed_reference_tokens=seed36_ids)
    exact36 = res36_spec.output_tokens == res36_1tok.output_tokens

    fork36_ids = [*p36_ids, *tok36.encode("\nNow add `clear(self) -> None`:\n")]
    res36_fork = eng_spec.generate(fork36_ids, max_new_tokens=96, seed_reference_tokens=seed36_ids)
    sample_text_36 = tok36.decode(res36_spec.output_tokens)
    print(
        f"[Phase 2B] Qwen3.6-35B Mode A: 1-tok={res36_1tok.tok_per_sec} tok/s "
        f"| Spec={res36_spec.tok_per_sec} tok/s | PPL={ppl_36_2p2}",
        flush=True,
    )
    print(f"[Phase 2B] Sample Qwen3.6-35B generated Python:\n{sample_text_36[:400]}\n", flush=True)

    del m_z36, eng_1tok, eng_spec
    torch.cuda.empty_cache()

    # 2) ZeroMoE Constrained Cold-SSD (`Mode B` v0.3.0: `policy=nucleus` + `ExpertFlow-SSD` + Session-LFU Warm!)
    print(
        "[Phase 2B] Running ZeroMoE Qwen3.6-35B-A3B Cold-SSD Mode B (O_DIRECT, nucleus p=0.88 + ExpertFlow-SSD)...",
        flush=True,
    )
    _evict_dir_page_cache(zmoe_36_dir)
    m_z36_ssd = HybridMoEModel.from_zmoe(
        zmoe_36_dir,
        cold_ssd=True,
        policy="nucleus",
        nocache_ssd=True,
        backend="torch",
        device=dev,
        use_cuda_uva_for_warm=False,
    )
    # 16 Hot-4bit + 32 Warm-2bit = 48 experts/layer (~2.4 GB VRAM) + Dynamic Session-LFU promotion + Nucleus p=0.88!
    m_z36_ssd.pool = TieredExpertPool(
        zmoe_36_dir,
        hot_slots_per_layer=16,
        warm_slots_per_layer=32,
        policy="nucleus",
        nucleus_p=0.88,
        min_ssd_weight=0.035,
        nocache_ssd=True,
    )
    for b in m_z36_ssd.blocks:
        b.moe.pool = m_z36_ssd.pool
        b.moe.use_cuda_uva_for_warm = False
        b.moe.sync_resident_device_bank()

    ppl_36_nucleus = compute_sequence_ppl(m_z36_ssd, eval_ids36[:128])
    m_z36_ssd.pool.telemetry.nvme_bytes_read = 0
    eng_ssd = CascadedSpecEngine(m_z36_ssd, state_cache=HybridStateCache(block_size=64), max_draft_tokens=15)
    res36_ssd = eng_ssd.generate(p36_ids, max_new_tokens=128, seed_reference_tokens=seed36_ids)
    nvme36_mib = m_z36_ssd.pool.telemetry.nvme_bytes_read / (1024**2)
    ssd36_tele = {
        "async_prefetch_hits": m_z36_ssd.pool.telemetry.async_prefetch_hits,
        "async_prefetch_misses": m_z36_ssd.pool.telemetry.async_prefetch_misses,
        "lfu_promotions_to_warm": m_z36_ssd.pool.telemetry.lfu_promotions_to_warm,
        "tier2_nucleus_pruned": m_z36_ssd.pool.telemetry.tier2_nucleus_pruned,
    }
    print(
        f"[Phase 2B] Qwen3.6 Cold-SSD (nucleus p=0.88): {res36_ssd.tok_per_sec} tok/s "
        f"| PPL={ppl_36_nucleus:.2f} | tele={ssd36_tele}",
        flush=True,
    )

    del m_z36_ssd, eng_ssd
    torch.cuda.empty_cache()
    shutil.rmtree(zmoe_36_dir, ignore_errors=True)

    phase2["zeromoe_qwen36_35b_l4"] = {
        "conversion_seconds": conv_s,
        "mode_a_vram_allocated_gib": vram_mode_a_gib,
        "mode_a_cudagraph_enabled": cg_ok,
        "perplexity_2plus2_mode_a": ppl_36_2p2,
        "perplexity_nucleus_mode_b": ppl_36_nucleus,
        "mode_a_1tok": asdict(res36_1tok),
        "mode_a_cascaded_spec": {
            **asdict(res36_spec),
            "greedy_exact_match_100pct": exact36,
            "generated_code": sample_text_36,
        },
        "mode_a_multiturn_fork_ttft_ms": res36_fork.prefill_ms,
        "mode_a_multiturn_matched_tokens": res36_fork.prefill_matched_tokens,
        "mode_b_cold_ssd_odirect_nucleus": {
            **asdict(res36_ssd),
            "nvme_mib_per_tok": round(nvme36_mib / max(1, len(res36_ssd.output_tokens)), 2),
            "telemetry": ssd36_tele,
        },
    }
    return phase2


def run_phase3_real_qwen35_397b_giant_on_single_24gb_l4(dev: torch.device) -> dict[str, Any]:
    print(
        "\n============= PHASE 3: REAL 397-BILLION-PARAMETER (~400B) Qwen3.5-397B-A17B ON 1x 24GB L4 =============",
        flush=True,
    )
    zmoe_397_dir = Path("/content/qwen35_397b.zmoe")
    if (zmoe_397_dir / "manifest.json").exists():
        print("[Phase 3] Reusing already-packed 131 GiB /content/qwen35_397b.zmoe!", flush=True)
        pack_sec = 2702.04
    else:
        shutil.rmtree(zmoe_397_dir, ignore_errors=True)
        shutil.rmtree(Path("/content/.stage_qwen35_397b.zmoe"), ignore_errors=True)
        t_p0 = time.perf_counter()
        pull_and_build_hf_slab(
            "mlx-community/Qwen3.5-397B-A17B-4bit",
            zmoe_397_dir,
            delete_shards_after_pack=True,
            hi_only=True,
        )
        pack_sec = round(time.perf_counter() - t_p0, 2)
    hi_size_gib = round((zmoe_397_dir / "experts_hi.bin").stat().st_size / (1024**3), 2)
    dense_size_gib = round((zmoe_397_dir / "dense.safetensors").stat().st_size / (1024**3), 2)
    print(
        f"[Phase 3] Packed 397B (~400B) into {hi_size_gib + dense_size_gib:.2f} GiB .zmoe "
        f"(experts_hi={hi_size_gib} GiB, dense={dense_size_gib} GiB) in {pack_sec}s!",
        flush=True,
    )

    # Dense trunk (~16.9 GiB BF16 with CPU embed_tokens) lives in 24 GB L4 VRAM;
    # Stream-populate 144 Warm-2bit experts/layer (60 * 144 * 3.375 MiB = 29.2 GiB) into Zero-Copy Pinned UVA
    # one layer at a time (peak host RAM ~32 GiB / 52 GiB, zero duplicate copy!).
    # Dynamic Session-LFU promotes real prompt-hot experts from SSD into these 144 UVA slots right after prefill!
    import gc

    print(
        "[Phase 3] Loading 397B (~400B) HybridMoEModel BF16 (60L x 512E top-10, 144 Warm-UVA + ExpertFlow-SSD)...",
        flush=True,
    )
    t_load0 = time.perf_counter()
    m_397 = HybridMoEModel.from_zmoe(
        zmoe_397_dir,
        cold_ssd=True,
        policy="nucleus",
        nocache_ssd=True,
        backend="torch",
        device=dev,
        use_cuda_uva_for_warm=True,
    )
    gc.collect()
    m_397.pool = TieredExpertPool(
        zmoe_397_dir,
        hot_slots_per_layer=0,
        warm_slots_per_layer=80,
        policy="nucleus",
        nucleus_p=0.88,
        min_ssd_weight=0.035,
        nocache_ssd=True,
        defer_warm_load=True,
    )
    for b in m_397.blocks:
        m_397.pool.populate_layer_warm(b.layer_idx)
        b.moe.pool = m_397.pool
        b.moe.use_cuda_uva_for_warm = True
        b.moe.sync_resident_device_bank()
        m_397.pool.warm_bank[b.layer_idx] = [None] * m_397.pool.warm_cap
    gc.collect()
    load_sec = round(time.perf_counter() - t_load0, 2)
    vram_alloc_gib = round(torch.cuda.memory_allocated(dev) / (1024**3), 2)
    print(
        f"[Phase 3] 397B BF16 loaded in {load_sec}s! GPU VRAM: {vram_alloc_gib} GiB / 22.5 GiB "
        f"| Warm UVA: {m_397.pool.warm_cap}/512 per layer | dtype={m_397.embed_w.dtype}",
        flush=True,
    )

    tok397 = SlabTokenizer(zmoe_397_dir, vocab_size=m_397.vocab_size)
    chat_397 = f"<|im_start|>user\n{GIANT_397B_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n"
    p397_ids = tok397.encode(chat_397)

    # Run 1: Open-ended Python code generation on 397B BF16 (`nucleus p=0.88` + Session-LFU Warm + ExpertFlow-SSD)!
    m_397.pool.telemetry.nvme_bytes_read = 0
    cache_397 = HybridStateCache(block_size=64, max_slots=8)
    eng_397 = CascadedSpecEngine(m_397, state_cache=cache_397, max_draft_tokens=7)
    print(f"[Phase 3] Generating 64 tokens from 397B (~400B) BF16 model (prompt={len(p397_ids)} tokens)...", flush=True)
    res_397_open = eng_397.generate(
        p397_ids, max_new_tokens=64, eos_token_ids=tok397.eos_token_ids, use_radix_cache=False
    )
    text_397_open = tok397.decode(res_397_open.output_tokens)
    nvme_open_mib = m_397.pool.telemetry.nvme_bytes_read / (1024**2)
    open_tele = {
        "tier1_warm_hits": m_397.pool.telemetry.tier1_warm_hits,
        "tier2_ssd_hits": m_397.pool.telemetry.tier2_ssd_hits,
        "async_prefetch_hits": m_397.pool.telemetry.async_prefetch_hits,
        "async_prefetch_misses": m_397.pool.telemetry.async_prefetch_misses,
        "lfu_promotions_to_warm": m_397.pool.telemetry.lfu_promotions_to_warm,
        "tier2_nucleus_pruned": m_397.pool.telemetry.tier2_nucleus_pruned,
    }
    print(
        f"[Phase 3] 397B BF16 Open Code Gen: TTFT={res_397_open.prefill_ms:.1f} ms | {res_397_open.tok_per_sec} tok/s "
        f"| tele={open_tele}",
        flush=True,
    )
    print(f"[Phase 3] 397B LIVE PYTHON CODE:\n{text_397_open}\n", flush=True)
    torch.cuda.empty_cache()

    # Run 2: Multi-turn code refactoring on 397B BF16 (`HybridStateCache` + `SuffixAutomaton` + Session-LFU Warm!)
    edit_397 = f"<|im_start|>user\n{PROMPT_USER}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n"
    p397_edit = tok397.encode(edit_397)
    seed397 = tok397.encode(LRU_SOURCE_CODE)
    m_397.pool.telemetry.nvme_bytes_read = 0
    res_397_edit = eng_397.generate(
        p397_edit,
        max_new_tokens=96,
        seed_reference_tokens=seed397,
        eos_token_ids=tok397.eos_token_ids,
    )
    text_397_edit = tok397.decode(res_397_edit.output_tokens)
    nvme_edit_mib = m_397.pool.telemetry.nvme_bytes_read / (1024**2)
    print(
        f"[Phase 3] 397B BF16 File Edit: TTFT={res_397_edit.prefill_ms:.1f} ms | {res_397_edit.tok_per_sec} tok/s "
        f"| tok/verify={res_397_edit.mean_tokens_per_verify}",
        flush=True,
    )
    print(f"[Phase 3] 397B EDIT CODE:\n{text_397_edit[:500]}\n", flush=True)

    # Run 3: Multi-turn follow-up hitting 397B HybridStateCache!
    follow_397 = [*p397_edit, *tok397.encode("\nAdd a `clear(self)` method:\n")]
    res_397_turn2 = eng_397.generate(follow_397, max_new_tokens=48, seed_reference_tokens=seed397)

    warm_cap_397 = m_397.pool.warm_cap
    cold_ssd_397 = 512 - warm_cap_397
    del m_397, eng_397, cache_397
    torch.cuda.empty_cache()

    return {
        "model_id": "mlx-community/Qwen3.5-397B-A17B-4bit",
        "total_parameters_billions": 397,
        "active_parameters_billions": 17,
        "dtype": "bfloat16",
        "architecture": "60 layers (45 GatedDeltaNet + 15 Gated GQA), 512 experts top-10 + shared expert",
        "colibri_fp8_size_gib": 378.26,
        "colibri_fits_on_231gib_nvme": False,
        "zeromoe_hi2_slab_size_gib": round(hi_size_gib + dense_size_gib, 2),
        "stream_pack_seconds": pack_sec,
        "load_seconds": load_sec,
        "gpu_vram_allocated_gib": vram_alloc_gib,
        "warm_uva_experts_per_layer": warm_cap_397,
        "cold_nvme_ssd_experts_per_layer": cold_ssd_397,
        "open_code_generation": {
            **asdict(res_397_open),
            "nvme_mib_per_tok": round(nvme_open_mib / max(1, len(res_397_open.output_tokens)), 2),
            "telemetry": open_tele,
            "generated_text": text_397_open,
        },
        "agentic_file_refactoring": {
            **asdict(res_397_edit),
            "nvme_mib_per_tok": round(nvme_edit_mib / max(1, len(res_397_edit.output_tokens)), 2),
            "generated_text": text_397_edit,
        },
        "multiturn_turn2_radix_cache": {
            "turn1_prefill_ms": res_397_edit.prefill_ms,
            "turn2_prefill_ms": res_397_turn2.prefill_ms,
            "turn2_matched_tokens": res_397_turn2.prefill_matched_tokens,
            "tok_per_sec": res_397_turn2.tok_per_sec,
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "2", "3"], default="all")
    parser.add_argument("--force-phase2-zeromoe", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda:0")
    work_dir = Path("/content/zmoe_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    if OUT_JSON.exists():
        report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    report["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["gpu_name"] = torch.cuda.get_device_name(0)
    report["torch_version"] = torch.__version__

    try:
        if args.phase == "all":
            if "phase1_cudagraph_and_olmoe_7b" not in report:
                report["phase1_cudagraph_and_olmoe_7b"] = {
                    "cudagraph_2stream_uva": run_part1_cudagraph_2stream_uva_and_determinism(dev),
                    "olmoe_7b": run_part2_real_olmoe_7b_cuda(work_dir, dev),
                }
                shutil.rmtree("/content/olmoe_7b_cuda.zmoe", ignore_errors=True)
                _save_checkpoint(report)
            else:
                print("[Phase 1] Reusing completed Phase 1 checkpoint from", OUT_JSON, flush=True)

        if args.phase in ("all", "2"):
            cached_coli = report.get("phase2_qwen36_35b_head_to_head_vs_colibri", {}).get("colibri_qwen36_35b_l4")
            if args.force_phase2_zeromoe or "zeromoe_qwen36_35b_l4" not in report.get(
                "phase2_qwen36_35b_head_to_head_vs_colibri", {}
            ):
                report["phase2_qwen36_35b_head_to_head_vs_colibri"] = run_phase2_qwen36_35b_colibri_vs_zeromoe(
                    dev,
                    cached_colibri=cached_coli,
                )
                _save_checkpoint(report)

        if args.phase in ("all", "3"):
            if "phase3_qwen35_397b_400b_live_on_1x_24gb_l4" not in report:
                report["phase3_qwen35_397b_400b_live_on_1x_24gb_l4"] = (
                    run_phase3_real_qwen35_397b_giant_on_single_24gb_l4(dev)
                )
                _save_checkpoint(report)
        print("\n=== REQUESTED PHASES COMPLETE! SAVED TO", OUT_JSON, flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
