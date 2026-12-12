<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner_final_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/banner_final_light.svg">
    <img alt="MoE Inference Lab — ZeroMoE" src="assets/brand/banner_final_light.svg" width="760">
  </picture>
</p>

# ZeroMoE

ZeroMoE is a standalone Mixture-of-Experts inference engine written in Rust (`PyO3`), Apple Metal, and CUDA Triton. It targets single 24 GB machines (Apple Silicon Macs and 24 GB NVIDIA GPUs) running sparse MoE models from 35B up to ~200B parameters without depending on `vLLM` or `mlx-lm`.

## The problem we built this for

Running modern sparse MoE checkpoints (`Qwen3.6-35B-A3B`, `Qwen3.8-Flash-Next-4bit`) on a single 24 GB device hits three concrete hardware walls.

First, standard speculative decoding often gets slower on sparse MoE layers. Verifying `M` draft tokens activates the union of `M * top_k` experts, which blows up HBM or PCIe traffic, while recurrent `GatedDeltaNet` layers need O(1) state rollback on rejection instead of prefix replay.

Second, offloading a 35B MoE model to host RAM (so 6+ GB of VRAM stays free for 32k KV cache) usually collapses throughput down to `35–44 tok/s` because cold experts stall the compute stream over PCIe.

Third, once a ~200B checkpoint exceeds host RAM and streams from a cold NVMe SSD, single-slab 4-bit or FP8 engines read around 1 GB per token from disk. On `Qwen3.8-Flash-Next` at 16.6 GiB RSS, `JustVugg/colibri` measures `1.18 tok/s`.

## How ZeroMoE works

ZeroMoE packs each MoE checkpoint into a `.zmoe` directory with three checkpoint profiles (`L` lossless 4-bit, `M` Zipf-calibrated `2+2` mixed precision, `S` SSD-streamed `2+2`). Every expert sits across two 4 KB-aligned bit-plane slabs (`experts_hi.bin` at 2.50 bits/weight with top-2 bits plus group-64 scale/zero, and `experts_lo.bin` at 2.00 bits/weight for the lower refinement bits). Offline Zipf calibration (`zmoe calibrate`) records real routing frequencies so hot experts live in 4-bit HBM or Unified Memory while cold tails stream only `experts_hi.bin` and reconstruct the unbiased midpoint `(z + 1.5*s) + (4*s)*q_hi` in registers.

On top of that layout, the `v0.8.0` runtime unites four mechanisms across CUDA and Apple Silicon:

- Single-launch `MixMoE` mixed-precision HBM (`--mix-hbm-ratio 0.25`). Putting 25% hot Zipf experts in 4-bit and 75% cold tail experts in 2-bit directly inside HBM cuts `Qwen3.6-35B-A3B` VRAM from `21.2 GiB` down to `14.36 GiB` (leaving `~8.7 GB` free for KV cache on a 24 GB L4) and runs both tiers in one bitmask-coalesced Tensor-Core pass (`279.7 us/layer` at `M=8`, `0.0045%` mean relative error vs FP32 reference, 3 kernel launches per layer instead of 7). Dense INT4 layers for `M=4..16` use Tensor-Core `tl.dot` with `BLOCK_N=128`, cutting `GDN qkv_proj` from `79.5 us` to `45.6 us` and `lm_head` from `3.51 ms` to `2.17 ms`.
- `ExpertFlow` zero-training `l -> l+1` lookahead across `M=1..12` with shared-expert boost. Inside whole-model `CUDAGraph` capture, layer `l` predicts layer `l+1` routing from `RMSNorm^(l+1)(h_mid + y_shared) @ W_gate^(l+1)^T` (reusing `y_shared` with zero duplicate compute) and deduplicates up to 32 unique cache misses per layer (`_dedup_cold_miss_kernel`) over a ping-pong DMA stream overlapped with `SelectiveColdCache`.
- `SpecMoE` fused `DFlash` + `EcoTruncationGate` + optional zero-sync Expert Budget (`--expert-budget B`). Context and block K/V projections fuse into one `x_kv = concat([ctx_h, x])` pass with `FR-49K` vocab projection inside a single `CUDAGraph` (`step_and_draft`, `M=1..12`), paired with `HybridStateCache` Radix prefix sharing (`61.0%` prefix hit on `SWE-MultiTurn`). `EcoTruncationGate` picks `M in {4, 6, 8, 12}` against the measured cost curve; `--expert-budget 16` caps per-layer active experts inside `CUDAGraph` with a `resident_mask` bonus (`0.25`).
- Apple Silicon cold NVMe SSD (`Mode B`) and CLI UX. A persistent Rust `DirectArenaPrefetcher` DMAs `F_NOCACHE` `pread` batches into 16 KB page-aligned Metal buffers (`mx.from_dlpack`, zero host copy) behind `W-TinyLFU`, reaching `24.86 tok/s` multi-turn (`tpv=9.0`, `5.86 GB` CPU RSS, 0 swap) on full 48L `Qwen3.8-Flash-Next` (~200B) in 24 GB unified memory. Native specs cover `Qwen4`, `Qwen3.8-Flash-Next`, `Qwen3.6`, `GLM-4.5-Air`, `DeepSeek-V3`, `MiMo-V2-Flash`, and `OLMoE`, alongside `zmoe run <model>`, live ANSI `zmoe top`, OpenAI `/v1` HTTP (`zmoe serve`), `zmoe mcp`, and public benchmark suites (`humaneval`, `mt-bench`, `speed-bench`, `zeta-edit`, `swe-multiturn`, `roofline-ctx`).

```
  zmoe pull <hf-repo>  ->  zmoe calibrate <slab>  (1-shard streaming, Zipf order saved to manifest.json)
                                       |
                                       v
  +--------------------------------------------------------------------------------------+
  | .zmoe/ Slab: dense.safetensors | experts_hi.bin (4KB) | experts_lo.bin (4KB)         |
  +--------------------------------------------------------------------------------------+
                    |                                              |
                    v                                              v
     Mode A (HBM / RAM-Offload UVA)                 Mode B (Cold NVMe SSD, ~200B in 24 GB)
     - Hot-4bit 128B Bitmask GEMV (87% HBM)         - Unified W-TinyLFU Direct Metal Arena
     - Cold-2bit 128B UVA + SelectiveColdCache      - Rust DirectArenaPrefetcher (F_NOCACHE)
     - Whole-model CUDAGraph (M=1..12)              - l -> l+1 lookahead behind SharedExpert
                    |                                              |
                    +----------------------+-----------------------+
                                           v
        Fused GatedDeltaNet / QSA / GQA (O(1) rollback + HybridStateCache Radix)
        MoESpecEngine (SuffixAutomaton -> NativeMTP -> Roofline Survival Gate)
                                           |
                       +-------------------+-------------------+
                       v                                       v
           OpenAI-compatible HTTP (`zmoe serve`)     MCP stdio server (`zmoe mcp`)
```

## Benchmarks (`v0.5.0` – `v0.8.0`)

<p align="center">
  <img alt="ZeroMoE Benchmarks — MoE Inference Lab" src="assets/brand/benchmarks_v050.svg" width="100%">
</p>

All numbers below come from saved hardware runs in [benchmarks/](benchmarks/) on real full checkpoints (no synthetic layer scaling).

### 1. NVIDIA L4 24 GB: `Qwen3.6-35B-A3B` HBM (`MixMoE 25/75` at `14.36 GiB` VRAM vs Full-4bit at `21.18 GiB`)

Hardware ceiling: `300 GB/s` HBM. Sources: [benchmarks/v070/](benchmarks/v070/) (`v0.7.0` 4-bit Full-GPU) and [benchmarks/v080/](benchmarks/v080/) (`v0.8.0` single-launch `MixMoE 25/75` HBM leaving `~8.7 GB` free VRAM for KV). Values show weighted / mean decode `tok/s`.

| Suite / Workload | `v0.7.0` 4-bit (`21.2 GiB`) | `v0.8.0` `MixMoE 25/75` Lossless (`14.4 GiB`) | `v0.8.0` `MixMoE 25/75` + `Budget=16` (`14.4 GiB`) | Reference on L4 24 GB |
|---|---:|---:|---:|---|
| 1-tok `HumanEval` (`--no-spec`) | `94.97` (4-bit warm) | `87.65` (`TTFT 296 ms`) | — | `39.4 tok/s` `JustVugg/colibri` C++ (`2.22x–2.41x`) |
| `HumanEval` (`DFlash`) | `85.14` / `85.66` (`tpv 3.77`) | **`96.89`** / `97.75` (`tpv 4.63`) | **`109.01`** / **`126.32`** (`tpv 5.34`) | `2.46x–3.21x` faster than `colibri` C++ at `-7 GiB` VRAM |
| `SPEED-Bench` (`DFlash`) | — | `85.39` / `86.47` (`tpv 3.76`) | **`99.17`** / **`100.03`** (`tpv 3.93`) | `TTFT p50 158–160 ms`, JCT `5.91 s` |
| `Zeta-Edit` (`DFlash`) | `91.03` / `92.83` (`tpv 4.09`) | **`98.81`** / `99.38` (`tpv 4.34`) | `97.66` / **`99.90`** (`tpv 3.92`) | `2.51x` faster than `colibri` C++ |
| `MT-Bench` (`DFlash`) | `84.32` / `85.26` (`tpv 4.36`) | `87.68` / `96.37` (`tpv 4.82`) | **`90.03`** / **`99.28`** (`tpv 4.20`) | `2.28x–2.52x` faster than `colibri` C++ |
| `SWE-MultiTurn` (`61%` Radix hit) | `59.07` / `61.89` (`tpv 2.98`) | `65.55` / `68.77` (`tpv 4.77`) | **`70.48`** / **`73.10`** (`tpv 3.31`) | `+19%` vs `v0.7.0`, `61.0%` prefix reuse |

### 2. NVIDIA L4 24 GB: `Qwen3.6-35B-A3B` RAM-Offload (`13.5 GB` budget, `6.1 GB` free VRAM for 32k KV)

Hardware ceiling measured on this Colab L4 host: `11.48 GB/s` PCIe H2D (`11.10 GB/s` at 1 MB chunks). Sources: [l4_ram_offload_benchmarks.json](benchmarks/l4_ram_offload_benchmarks.json) (`v0.5.0`) and [benchmarks/v080/](benchmarks/v080/) (`v0.8.0` `ExpertFlow M=1..12` lookahead `+ y_shared` + `SelectiveColdCache` + `DFlash`).

| Suite / Context | `v0.8.0` Lossless (`13.5 GB` VRAM) | `v0.8.0` + `Budget=16` | `llama.cpp` (`-ncmoe 16` RAM-offload) |
|---|---:|---:|---|
| 1-tok `HumanEval` (`--no-spec`, `ExpertFlow M=1`) | `64.30 tok/s` (`TTFT 416 ms`) | — | `44.5 tok/s` at 4k (`1.44x`), `35.9` at 34k (`1.79x`) |
| 1-tok `ctx = 4k / 16k / 32k` (`v0.5.0`) | `68.92 / 61.07 / 62.68 tok/s` | — | `41.8 / 38.8 / 35.9 tok/s` (`1.57x–1.75x`) |
| `HumanEval` (`DFlash` + `ExpertFlow M>1`) | **`67.14`** / `67.25` (`tpv 3.88`) | **`69.84`** / `70.34` (`tpv 3.68`) | `1.57x` faster than `llama.cpp` |
| `SPEED-Bench` (`DFlash` + `ExpertFlow M>1`) | `74.28` / `75.69` (`tpv 3.99`) | **`78.59`** / **`79.96`** (`tpv 3.63`) | `TTFT p50 274 ms`, JCT `7.69 s` |
| `Zeta-Edit` (`DFlash` + `ExpertFlow M>1`) | `74.48` / `76.98` (`tpv 3.78`) | **`76.14`** / `77.69` (`tpv 3.33`) | `1.71x–1.75x` vs `llama.cpp`, `1.97x` vs Full-GPU `colibri` |
| `MT-Bench` (`DFlash` + `ExpertFlow M>1`) | **`67.97`** / **`72.62`** (`tpv 4.48`) | `65.74` / `66.49` (`tpv 3.30`) | `1.53x–1.63x` faster than `llama.cpp` |
| `SWE-MultiTurn` (`61.0%` Radix hit) | `55.42` / `55.80` (`tpv 2.82`) | **`58.72`** / `58.89` (`tpv 2.61`) | `1.64x` faster than `llama.cpp` at 34k |

### 3. Full ~200B `Qwen3.8-Flash-Next-4bit` (`48L x 512E top-10`, `99 GB` `.zmoe`) on 24 GB machines

| Hardware and storage | Configuration | Prefill | Decode | Hardware utilization & reference |
|---|---|---:|---:|---|
| Apple M5 24 GB (local NVMe, `6.8 GB/s` peak) | `11.5 GiB` RAM, 0 swap (`5.86 GB` CPU RSS), lossless `W-TinyLFU` + `DirectArenaPrefetcher` | `43.7 tok/s` (128t) / `82.0 tok/s` (512t) | `11.30–16.5 tok/s` (Turn 1) / **`24.86 tok/s`** (Turn 2, `tpv=9.0`, `128` Radix hit) | `5.63 GB/s` end-to-end (`83%` of M5 SSD peak), `14x–21x` faster than `colibri` (`1.18 tok/s`); [m5_200b_diag.json](benchmarks/v070/m5_200b_diag.json) |
| NVIDIA L4 24 GB + 52 GiB RAM (Colab PD, `255.7 MB/s` 1T `O_DIRECT`) | `99` Hot-4b HBM + `16` `SelectiveColdCache` (`19.89 GB` VRAM) + `123` Warm-2b UVA + `290` Cold SSD | `20.1 s` (Zipf) | `1.92 tok/s` (1-tok) / `2.91 tok/s` (`Copy-Edit SA`, Zipf) | `~95%` of Colab virtual disk ceiling (`2.47x` faster than `colibri` despite 26x slower cloud disk); [l4_200b_zipf_benchmarks.json](benchmarks/l4_200b_zipf_benchmarks.json) |

### 4. Where ZeroMoE stands against Apple Silicon & CUDA MoE engines

Mirai Labs (`uzu 0.7.11`, Dec 2026) published `Qwen4 35B A3B` on Apple M5 Max 128 GB (`~614 GB/s` memory bandwidth): `uzu` hits `236 tok/s` (`19.83 GB` RSS, `5,525 tok/s` prefill), `Splash` `211 tok/s` (`21.59 GB`), `oMLX` `172 tok/s` (`34.02 GB`), `Kapitsa` `153 tok/s`, and `llama.cpp` `105 tok/s`.

Two facts explain the gap and our advantage:
- On memory footprint and SSD offloading, ZeroMoE already uses less memory (`13.5–15.5 GB` in profile `M` vs `19.83 GB` for `uzu` and `34.02 GB` for `oMLX`) and runs ~200B models at `14.9–16.5 tok/s` in 24 GB RAM where none of those engines fit.
- On 35B `specdec` throughput, `Qwen3.6-35B-A3B` ships with a 1-step `NativeMTP` head (`d0=69%`, `d1=32%`, `d2=14%`, `tpv=1.39`). Normalized for bandwidth (`300 GB/s` L4 vs `614 GB/s` M5 Max), ZeroMoE's `110.5 tok/s` on L4 `Zeta-Edit` already tracks `uzu`'s bandwidth efficiency, and pairing our `260.7 GB/s` MoE kernel with a multi-step drafter (`tpv=3.0+`) is the direct path past `uzu` on 35B.

## Trade-offs and roadmap to `v1.0.0`

We tag this release as **`v0.8.0`** while closing the last steps to `v1.0.0`:

- Text and code only right now (multimodal vision/audio tensors are skipped during `zmoe pull`, and `/v1/chat/completions` returns HTTP `400` on image/audio blocks).
- Tool-call XML/JSON parsing is left to the calling agent harness (`OpenCode`, `Claude Code`, `Codex`) or `zmoe mcp`; ZeroMoE renders each checkpoint's `chat_template.jinja` verbatim.
- Shipped in `v0.6.0–v0.8.0`: one-command `zmoe run <model>` UX, live ANSI `zmoe top`, GitHub Actions `abi3` wheel CI, single-launch `MixMoE 25/75` HBM (`14.36 GiB` VRAM, `279.7 us/layer`), `ExpertFlow` `l -> l+1` lookahead across `M=1..12` with shared-expert boost, fused `x_kv` `DFlash` + `FR-49K` in 1 `CUDAGraph` with `61%` Radix prefix reuse, and zero-sync `--expert-budget B`.
- Next for `v0.9.0–v1.0.0`: expert-aware tree drafting (biasing `DFlash` candidate branches toward resident/cached experts while keeping target verification mathematically lossless), `Async CPU-Tail` offloading for high-batch tails, and publishing pre-packed `.zmoe` slabs on `huggingface.co/moeinference`.

## Quick start

### Build from source

Requires Rust (`cargo`), Python 3.11+, and either Apple Silicon (`mlx`) or NVIDIA CUDA (`torch` + `triton`).

```bash
pip install maturin
maturin develop --release
```

### CLI usage

```bash
# One-command run (auto-pulls, Zipf-calibrates once, and opens streaming chat)
zmoe run qwen3.6-35b

# Serve OpenAI-compatible /v1 HTTP and watch live tok/s + tier hit-rates in another terminal
zmoe run qwen3.6-35b --serve --port 8000
zmoe top --url http://127.0.0.1:8000

# List cached local .zmoe slabs and built-in model aliases
zmoe list

# Manual pull, calibration, tier planning, and standard benchmark suites
zmoe pull mlx-community/Qwen3.6-35B-A3B-4bit --out ./qwen36_35b.zmoe --mtp-repo Qwen/Qwen3.6-35B-A3B
zmoe calibrate ./qwen36_35b.zmoe
# Run MixMoE 25/75 HBM (14.4 GiB VRAM, +8.7 GB free KV) or RAM-Offload with ExpertFlow M=1..12
zmoe bench ./qwen36_35b.zmoe --mix-hbm-ratio 0.25 --suite all
zmoe bench ./qwen36_35b.zmoe --mix-hbm-ratio 0.25 --expert-budget 16 --suite humaneval
zmoe plan ./qwen36_35b.zmoe --vram-budget-gb 13.5
zmoe mcp ./qwen36_35b.zmoe
```

## Verification

```bash
cargo test --release
pytest tests/ -q
ruff check python/ tests/
```

## Prior art

ZeroMoE builds on ideas from [JustVugg/colibri](https://github.com/JustVugg/colibri) (cold-disk MoE tiering), [vLLM](https://github.com/vllm-project/vllm) (`fused_moe` and UVA offloading), [llama.cpp](https://github.com/ggml-org/llama.cpp), Apple's [mlx-lm](https://github.com/ml-explore/mlx-lm), and [trymirai/uzu](https://github.com/trymirai/uzu) (checkpoint + kernel + speculation co-design).
