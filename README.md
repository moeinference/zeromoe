# ZeroMoE

ZeroMoE is a standalone Mixture-of-Experts inference engine built for single-device coding agents (24 GB Apple Silicon Macs and 24 GB NVIDIA CUDA GPUs) as well as cold NVMe SSD offloading. It runs on a Rust systems core (`PyO3`) paired with custom Apple Metal and CUDA Triton kernels, so it has no runtime dependency on `vLLM` or `mlx-lm`.

## Why this exists

When you try to run modern sparse MoE models (`Qwen3.6-35B-A3B`, `Qwen3.8-Flash-Next-176B`, `Qwen4-35B-A3B`, or `OLMoE-1B-7B`) on a single 24 GB workstation, two practical bottlenecks show up almost immediately.

First, standard speculative decoding tends to slow down on sparse MoE layers because verifying `M` draft tokens activates the union of `M * top_k` experts, which multiplies memory bandwidth traffic across the bus. At the same time, recurrent `GatedDeltaNet` layers in newer Qwen models do not support O(1) state rollback when a draft token gets rejected, so engines either disable speculation or replay the prefix.

Second, when a 176B–400B model exceeds host RAM and has to stream experts from a cold NVMe SSD, existing engines keep each expert in a single 4-bit or FP8 slab and read roughly 1 GB per token from disk. For example, `JustVugg/colibri` measures `1.18 tok/s` on `Qwen3.8-Flash-Next-176B` at 16.6 GiB RSS, and `0.56 tok/s` on `Qwen3.6-35B-A3B` when constrained to 2 GB of expert VRAM and `cap=16` on an NVIDIA L4.

ZeroMoE solves both bottlenecks by storing every expert in a progressive `2+2` bit-plane `.zmoe` format (`experts_hi.bin` and `experts_lo.bin` at `group_size=64`). The top 2 bits and `(scale, zero)` metadata live in `experts_hi.bin` (`2.50 bits/weight`), while the bottom 2 refinement bits live in `experts_lo.bin` (`2.00 bits/weight`). Whenever a cold SSD miss or a warm RAM/UVA slot is read, the kernel only fetches `experts_hi.bin` and reconstructs the unbiased midpoint `(z + 1.5*s) + (4*s)*q_hi` in registers. If Online-LFU decides to promote that expert to exact 4-bit (`Tier 0`), the runtime only reads `experts_lo.bin` and merges the two planes in Rust SIMD without keeping duplicate copies on disk.

On top of that storage layout, the execution engine combines three runtime pieces:

- Custom Apple Metal (`QUAD` W13+W2) and CUDA Triton (`2-Stream Hot 4-bit HBM || Cold 2-bit 128B-UVA`, `FULL CUDAGraph`-safe) kernels that coalesce unique experts across `M <= 16` verification tokens without permuting activations, plus single-launch register-resident `GatedDeltaNet` recurrent scan kernels on both backends.
- A cascaded speculative loop (`Rust SuffixAutomaton` into optional `NativeMTP` into bitmask-coalesced verification) with O(1) ring-buffer rollback for `GatedDeltaNet`, cursor trimming for `GQA`/`QSA`, and a `HybridStateCache` radix tree for multi-turn agentic branching.
- Cache-aware `turbo` SSD verification (`Mode B`), which keeps each token's top-2 router choices unconditionally while preferring resident `Hot`/`Warm` experts inside the top-`3 * top_k` candidate window and capping cold NVMe fetches per verification step.

## Architecture overview

```
                         zmoe pull <hf-repo> (1-shard streaming, direct MLX 4b -> 2+2 split)
                                                   |
                                                   v
  +------------------------------------------------------------------------------------------+
  | .zmoe/ Slab Directory: dense.safetensors | experts_hi.bin (4KB) | experts_lo.bin (4KB)   |
  +------------------------------------------------------------------------------------------+
                                                   |
          +----------------------------------------+------------------------------------+
          | Mode A (fits in HBM / Unified RAM)     | Mode B (exceeds RAM -> Cold NVMe)  |
          v                                        v                                    |
  Tier 0: Hot 4-bit (HBM / Metal)          Tier 0: Hot 4-bit + Tier 1: Warm 2-bit LRU   |
  Tier 1: Warm 2-bit (HBM / 128B UVA)      Tier 2: Rust O_DIRECT / F_NOCACHE pread      |
          |                                        |                                    |
          +-------------------+--------------------+                                    |
                              v                                                         |
  Fused Metal / Triton GatedDeltaNet + QSA/GQA (O(1) rollback, HybridStateCache Radix)  |
  Zero-Permutation Bitmask-Coalesced W13+W2 (Apple Metal QUAD / CUDA 2-Stream Triton)   |
  CascadedSpecEngine (Rust SuffixAutomaton <5 us -> NativeMTP -> 100% greedy verify)    |
                              |                                                         |
                 +------------+------------+                                            |
                 v                         v                                            |
    Raw OpenAI-compatible HTTP       Native MCP stdio server (`zmoe mcp`)               |
    (`/v1/chat/completions`, SSE)    for Claude Code, OpenCode, and Codex               |
```

## Benchmarks

Every number below is taken directly from saved hardware runs in [results/m5_benchmarks.json](results/m5_benchmarks.json) (Apple Silicon M5, 24 GB Unified Memory, 22.8 GB/s NVMe SSD with `F_NOCACHE`) and [results/cuda_benchmarks.json](results/cuda_benchmarks.json) (NVIDIA L4, 24 GB VRAM, PyTorch 2.14.1+cu130, Triton 3.8.0).

### Real trained checkpoints (`OLMoE-1B-7B` and `Qwen3.6-35B-A3B`)

| Hardware | Model and mode | Throughput | Baseline or reference | Quality (`PPL`) and parity |
|---|---|---:|---:|---|
| NVIDIA L4 24 GB | `allenai/OLMoE-1B-7B` Strict INT4 (`CascadedSpec`) | 74.30 tok/s | 24.77 tok/s (1-tok, 3.00x) | `PPL = 5.43`, 100% greedy match |
| NVIDIA L4 24 GB | `allenai/OLMoE-1B-7B` `2+2` (70% HBM 4b / 30% UVA 2b) | 36.27 tok/s | 24.77 tok/s (1-tok, 1.46x) | `PPL = 5.80` (`+0.37` delta) |
| NVIDIA L4 24 GB | `Qwen3.6-35B-A3B` Mode A Full-HBM (`2+2`, `18.42 GiB` VRAM, 0 PCIe) | 65.59 tok/s | 39.4 tok/s `JustVugg/colibri` C++ (1.66x) | `PPL = 4.75`, 100% greedy, `14.1 tok/verify` |
| NVIDIA L4 24 GB | `Qwen3.6-35B-A3B` Cold-SSD (`cap=16`, 2 GB VRAM, `O_DIRECT`, `nucleus`) | 4.21 tok/s | 0.56 tok/s `JustVugg/colibri` (7.5x) | `PPL = 11.54` (13x better than `turbo`), `79.2%` async prefetch hits |
| Apple M5 24 GB | `Qwen3.6-35B-A3B` Cold-SSD `F_NOCACHE` (`6.45 GiB` RAM, `nucleus p=0.88`) | 5.39 tok/s | 3.44 tok/s (`auto`, +56.7%) | `PPL = 12.19` vs `12.22` (`auto`, `-0.03` delta), `75.3%` async prefetch hits |
| Apple M5 24 GB | `OLMoE-1B-7B-4bit` Strict INT4 (`CascadedSpec`) | 43.45 tok/s | 27.67 tok/s (1-tok, 1.57x) | `PPL = 5.34`, 100% greedy match |
| Apple M5 24 GB | `OLMoE-1B-7B-4bit` `2+2` (70% 4b / 30% 2b) | 40.91 tok/s | 27.67 tok/s (1-tok, 1.48x) | `PPL = 6.12` (`+0.78` delta) |
| Apple M5 24 GB | `OLMoE-1B-7B-4bit` Cold-SSD `F_NOCACHE` (`16/64`, `turbo`) | 13.60 tok/s | 177.25 MiB/tok (`auto`) | `76.38 MiB/tok` SSD |

In `v0.2.0`, placing all 256 experts of `Qwen3.6-35B-A3B` (`180 Hot-4bit + 76 Cold-2bit`) directly inside L4 HBM (`18.42 GiB / 22.5 GiB`, zero PCIe traffic) lifted speculative refactoring throughput from `6.46 tok/s` to `65.59 tok/s` (`1.66x` faster than compiled C++ `JustVugg/colibri` at `39.4 tok/s`, with `PPL = 4.75`, `100%` greedy parity, and `314.5 ms` multi-turn fork TTFT). On the isolated 2-Stream `CUDAGraph` kernel benchmark (`256E top-8`, 85% HBM 4-bit and 15% UVA 2-bit), one MoE layer takes `150.2 us` at `M=1`, `492.5 us` at `M=6`, and `639.2 us` at `M=12`, with `7.7e-5` max absolute error against FP32 and `0.0` batch-invariance drift. `v0.2.0` also adds whole-model `CUDAGraph` capture (`HybridMoEModel.enable_cuda_graph_decode`) and fused `mx.fast.rope` on Apple Silicon.

`v0.3.0` adds four `ExpertFlow-SSD` runtime primitives: (1) a Rust double-buffered `PyAsyncSlabPrefetcher` that overlaps `O_DIRECT` / `F_NOCACHE` `l -> l+1` expert reads behind GPU compute (`75.3%` hit rate on Apple M5 and `79.2%` on NVIDIA L4), (2) dynamic Session-LFU `SSD -> Warm` promotion (`warm_session_experts`) replacing static `0..W-1` warm slots after prefill, (3) near-lossless `Dynamic Top-P` (`policy="nucleus"`, `p=0.88`) cold-SSD tail skipping (`+56.7%` faster than `auto` on M5 `Qwen3.6-35B` at `ΔPPL = -0.03`, and `13x` lower PPL than `turbo` on L4), and (4) native `bfloat16` across the CUDA `sm_80+` pipeline and Triton MoE kernels (`max_abs_err = 0.0156` vs FP32 reference). Whole-model `CUDAGraph` 1-token capture lifts L4 `Qwen3.6-35B` single-token decode from `9.11 tok/s` to `28.87 tok/s` (`3.17x`).

On a 397-billion-parameter model (`mlx-community/Qwen3.5-397B-A17B-4bit`, 60 layers x 512 experts), ZeroMoE stream-packed all 46 shards into a `130.75 GiB` `Hi-2bit` `.zmoe` slab on a 236 GiB Colab NVMe volume (where a 378 GiB FP8 checkpoint does not fit on disk) and loaded the full 60-layer `bfloat16` model onto a single 24 GB NVIDIA L4 (`16.93 GiB` VRAM + 72 Warm-2bit UVA + 440 Cold-SSD). Note that Colab's virtual Persistent Disk throttles sustained `O_DIRECT` reads to `~12 MB/s` after ~50 GB of burst credits are spent, so sustained `20+ tok/s` 400B SSD throughput requires local PCIe Gen4/Gen5 or Apple Silicon (`24.9 GB/s`) NVMe storage.

### Cold NVMe SSD giant (`Qwen3.8-Flash-Next-176B`, 16.6 GiB RSS, `F_NOCACHE` on Apple M5)

This benchmark runs an exact-width 4-layer superblock (`3 GatedDeltaNet + 1 QSA + PLE mmap`, `512E top-10`, `2048 x 768`) scaled to 48 layers (`12 x 4L`). The router bias is calibrated to `56.7%` hit@32 so it matches `JustVugg/colibri`'s published `53.8%` hit@32 in `docs/qwen38.md`.

| Engine and policy | Resident experts / layer | NVMe read | Throughput (48L) | Speedup vs `colibri` |
|---|---:|---:|---:|---:|
| `JustVugg/colibri` (`docs/qwen38.md`, 16.6 GiB RSS) | 32 / 512 (FP8) | 1,040 MiB/tok | 1.18 tok/s | 1.00x |
| ZeroMoE `auto 2+2` (exact unpruned top-10, `M=1`) | 167 / 512 (20 4b + 147 2b) | 189.84 MiB/tok | 7.22 tok/s | 6.12x |
| ZeroMoE `auto 2+2` (exact unpruned top-10, `M=6` MTP) | 167 / 512 (20 4b + 147 2b) | 266.87 MiB/tok | 7.61 tok/s | 6.45x |
| ZeroMoE `turbo` (`SpecMoE` SSD budget, `M=6` open code) | 167 / 512 (20 4b + 147 2b) | 27.49 MiB/tok | 26.22–29.79 tok/s | 22.2x–25.2x |
| ZeroMoE `turbo` (`SpecMoE` SSD budget, `M=12` file edit) | 167 / 512 (20 4b + 147 2b) | 14.06 MiB/tok | 34.68–43.40 tok/s | 29.4x–36.8x |

On the exact-width `Qwen4-35B-A3B` 40-layer superblock (`256E top-8`, `Mode A` `2+2`) on Apple M5, the fused Metal `GatedDeltaNet` and `QUAD` W13/W2 kernels measure `45.1–49.1 tok/s` at `M=1`, `63.4–81.2 tok/s` at `M=6`, and `109.0–126.4 tok/s` at `M=12`.

## Trade-offs and limits

- `v0.3.0` supports text and code only. Multimodal weights (`visual.*`, `vision_tower.*`, `audio.*`) are skipped during `zmoe pull`, and `/v1/chat/completions` returns HTTP `400` if a request contains image or audio content blocks.
- ZeroMoE renders each model's `chat_template.jinja` verbatim and does not include per-family XML or JSON tool-call parsers. Coding agent harnesses (`OpenCode`, `Claude Code`, `Codex`) parse tool calls from the raw token stream or talk to `zmoe mcp`.
- Aggressive `turbo` SSD pruning trades perplexity for NVMe bandwidth whenever the resident cache is very small (`16/256` on `Qwen3.6-35B` increases `PPL` from `4.79` to `53.21`). Use `auto` when you want exact top-k routing, and `strict-int4` if you do not want 2-bit cold tails at all.

## Quick start

### Build from source

You need Rust (`cargo`), Python 3.11+, and either Apple Silicon (`mlx`) or NVIDIA CUDA (`torch` and `triton`).

```bash
pip install maturin
maturin develop --release
```

### CLI usage

```bash
# Stream-pull and pack a HuggingFace or MLX MoE checkpoint (<= 1 shard temp disk overhead)
zmoe pull mlx-community/Qwen3.6-35B-A3B-4bit --out ./qwen36_35b.zmoe

# Optional: cache converted .zmoe slabs on external storage or mounted Google Drive
zmoe pull mlx-community/Qwen3.5-397B-A17B-4bit --out ./qwen397b.zmoe --hi-only --cache-dir /mnt/drive/zmoe_cache

# Inspect hardware tier allocation (Mode A vs Mode B) before loading
zmoe plan ./qwen36_35b.zmoe --memory-budget-gb 20

# Serve OpenAI-compatible /v1/chat/completions + /v1/completions + /v1/models
zmoe serve ./qwen36_35b.zmoe --port 8080 --policy auto

# Launch native MCP stdio server for Claude Code, OpenCode, or Codex
zmoe mcp ./qwen36_35b.zmoe
```

## Verification

```bash
# Rust unit tests (bit-plane SIMD, 4KB-aligned NVMe pread, SuffixAutomaton, PLE mmap, LFU/Radix)
cargo test --release

# Python kernel, mixer rollback, 3-tier pool, speculative engine, HTTP, and MCP tests
pytest tests/ -v
```

## Prior art

ZeroMoE builds on ideas from [JustVugg/colibri](https://github.com/JustVugg/colibri) (cold-disk MoE tiering and `CACHE_ROUTE`), [vLLM](https://github.com/vllm-project/vllm) (`fused_moe` and UVA offloading), and Apple's [mlx-lm](https://github.com/ml-explore/mlx-lm).
