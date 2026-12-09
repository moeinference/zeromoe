# ZeroMoE Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and benchmark `ZeroMoE` (`zeromoe` / `zmoe`), a standalone hybrid Rust (`PyO3`/`maturin`) + Python OOP + CUDA Triton + Apple Silicon Metal MoE inference engine uniting Progressive `2+2` Bit-Planes, 3-Tier `VRAM/UVA/NVMe` streaming, Hybrid `Radix + GatedDeltaNet` state trees, and Cascaded `Suffix-Automaton + MTP/DFlash2` Zero-Permutation verification.

**Architecture:** `crates/zeromoe-rs` implements zero-GIL SIMD `2+2` bit-plane packing/splicing, 4KB-aligned `O_DIRECT`/`F_NOCACHE` parallel NVMe `pread`, $O(1)$ incremental `TokenSuffixAutomaton`, `memmap2` PLE N-gram hashed gather, and 64-token `HybridRadixIndex` + `OnlineLfuTracker`. `python/zeromoe` composes `SequenceMixer` (`GatedDeltaNet`, `QSA`, `StandardGQA`), `TieredMoELayer`, `TieredExpertPool`, dual-mode whole-model/per-layer compiled graphs, `CascadedSpecEngine`, and thin `/v1` + `MCP stdio` transports.

**Tech Stack:** Rust 1.95 (`pyo3`, `rayon`, `memmap2`, `libc`), Python 3.12+, `maturin`, Apple `mlx` (`metal_kernel`), PyTorch + `triton` (`tl.dot` + `CUDAGraph`), `safetensors`, `tokenizers`, `jinja2`.

**Spec:** `docs/superpowers/specs/2026-12-09-zeromoe-design.md`

## Global Constraints

- Zero runtime dependency on `vllm` or external legacy packages (`expertflow`, `mixmoe-runtime`, `specmoe`).
- Quantization group size fixed at `G = 64` (`fp16` `s4` + `fp16` `z` quantized against already-rounded `f16` values; `Hi-2bit` unbiased midpoint `(z + 1.5*s4) + 4*s4*q_hi`; `Hot 4-bit` `(q_hi << 2) | q_lo` packed 8 nibbles per `uint32`).
- Kernel token window invariant: `B_active * M <= 16`.
- `v0.1.0` scope is strictly text/code-only (`visual.*` and `audio_tokenizer.*` skipped during `zmoe pull`; `/v1/chat/completions` returns HTTP `400` on image content blocks).
- `0` regex/XML/JSON per-family parsers for `tool_calls` or `<think>`.

## Review Focus

- Container / tmpfs filesystems (e.g. Docker `overlayfs` on Colab) rejecting `O_DIRECT` with `EINVAL`: `NvmeSlabReader` must detect `EINVAL` on `open(O_DIRECT)` and fall back transparently to `O_RDONLY` + `posix_fadvise` without crashing.
- Odd or tail suffix queries in `TokenSuffixAutomaton` where matched `first_endpos` sits near the end of `tokens`: must clamp continuation slice to `tokens.len()` and never return self-overlapping degenerate loops when `min_match` is not met.
- `f32 -> f16` scale/zero drift in `2+2` packing: `q4` must be rounded using the `f16`-rounded `(s4_f16, z_f16)` so `(hi << 2) | lo` matches dequantized `INT4` bit-for-bit on GPU/Metal.
- `HybridRadixIndex` eviction safety: pinned active request blocks (`ref_count > 0`) must never be evicted by `evict_lru`.
- Mode B (`Tier 2 > 0` cold NVMe SSD) greedy exactness: uncached routed experts missed by `l -> l+1` lookahead must be fetched synchronously into `ssd_stage_ring` before launching `TieredMoELayer` (unless `--turbo` explicitly enables tail pruning).

---

### Task 1: Rust Systems Core (`crates/zeromoe-rs`)
- [ ] Implement `bitplane_simd.rs`, `nvme_pool.rs`, `suffix_automaton.rs`, `ple_mmap.rs`, `lfu_radix.rs`, and PyO3 bindings in `lib.rs`.
- [ ] Verify with `cargo test` and `maturin develop --release` + `pytest tests/test_rust_core.py`.

### Task 2: `.zmoe` Streaming Slab Builder, Hardware Planner & 3-Tier Expert Pool
- [ ] Implement `hw_profile.py`, `slab_format.py`, and `runtime/expert_pool.py` (supporting `auto`, `strict-int4`, and `turbo` policies + `--memory-budget-gb`).
- [ ] Verify with `pytest tests/test_slab_and_pool.py`.

### Task 3: Zero-Permutation `2+2` Kernels (`Apple Metal` & `CUDA Triton`)
- [ ] Implement `kernels/apple_metal_moe.py` (`inline_quad` 2+2 `G=64`) and `kernels/cuda_triton_moe.py` (1-CTA tier bitmask + 2-stream `Hot-4bit tl.dot || Cold-2bit 128B-UVA` + `deterministic=True`).
- [ ] Verify with `pytest tests/test_kernels_parity.py`.

### Task 4: Composable OOP Block Graph (`GatedDeltaNet`, `QSA`, `GQA`, `PLE`) & Model Registry
- [ ] Implement `blocks/mixers.py`, `blocks/moe_layer.py`, `blocks/aux_memory.py`, `models/specs.py`, and `models/registry.py`.
- [ ] Verify with `pytest tests/test_blocks_and_models.py`.

### Task 5: Hybrid Radix+DeltaNet State Cache, Cascaded Speculator & Thin Wire (`CLI`, `/v1`, `MCP`)
- [ ] Implement `cache/hybrid_state.py`, `speculate/cascade_engine.py`, `serve/raw_http.py`, `serve/mcp_stdio.py`, and `cli.py`.
- [ ] Verify with `pytest tests/test_spec_and_serve.py`.

### Task 6: Live Apple M5 Benchmarks (Agentic Coding `tok/s` + Cold NVMe SSD vs `JustVugg/colibri`)
- [ ] Run end-to-end quality (`WikiText-2` PPL + Python `pass@1`) and throughput benchmarks on Apple M5 24GB (including compiled `JustVugg/colibri` comparison).

### Task 7: Colab NVIDIA GPU Verification (`CUDA Graph`, `128B UVA`, `NVMe SSD`) & GitHub Publication
- [ ] Run full GPU `pytest` + live MoE benchmarks on Colab NVIDIA GPU, stop Colab session immediately, run `anti-slop-check` on `README.md`, and publish `Isk4R1oT/zeromoe`.
