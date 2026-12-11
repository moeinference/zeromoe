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

On top of that layout, the `v0.5.0` runtime adds four main pieces:

- Custom CUDA Triton and Apple Metal kernels. On CUDA, `Hot-4bit` verification uses a 128B warp-coalesced bitmask-driven FP32 GEMV (`260.7 GB/s` at `M=4`, `87%` of NVIDIA L4 300 GB/s HBM peak, bit-exact against `M=1`), paired with a 2-stream `Hot-4bit HBM || Cold-2bit 128B-UVA` path, session-adaptive HBM `SelectiveColdCache`, whole-model `CUDAGraph` capture (`M=1..12`), and a single-launch `GatedDeltaNet` recurrent scan.
- On Apple Silicon cold NVMe SSD (`Mode B`), a persistent Rust `DirectArenaPrefetcher` DMAs `F_NOCACHE` `pread` batches directly into 16 KB page-aligned Metal buffers (`mx.from_dlpack`, zero host copy), backed by a unified `W-TinyLFU` arena and `l -> l+1` monotonic `top_m=9` lookahead overlapped behind `SharedExpertFFN`.
- `MoESpecEngine` with a `RooflineSurvivalPolicy` that automatically adapts drafting (`Rust SuffixAutomaton` + `CUDAGraph` `NativeMTP` + optional `RSS`) to the active hardware regime (`hbm_device`, `pcie_uva`, or `nvme_ssd`), with O(1) `GatedDeltaNet` ring-buffer rollback and a `HybridStateCache` radix tree for multi-turn agent prefixes.
- Built-in public benchmark suites (`humaneval`, `mt-bench`, `zeta-edit`, `swe-multiturn`) and stdlib-only serving (`zmoe serve` OpenAI `/v1` HTTP and `zmoe mcp` stdio).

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

## Benchmarks (`v0.5.0`)

<p align="center">
  <img alt="ZeroMoE v0.5.0 Benchmarks — MoE Inference Lab" src="assets/brand/benchmarks_v050.svg" width="100%">
</p>

All numbers below come from saved hardware runs in [benchmarks/](benchmarks/) on real full checkpoints (no synthetic layer scaling).

### 1. NVIDIA L4 24 GB: `Qwen3.6-35B-A3B` Full-GPU (`21.18 GB` VRAM, `max_seq_len=8192`)

Hardware ceiling: `300 GB/s` HBM. Source: [l4_full_gpu_benchmarks.json](benchmarks/l4_full_gpu_benchmarks.json).

| Suite / Workload | ZeroMoE `v0.5.0` (weighted / mean) | Tokens / verify | Reference on L4 24 GB |
|---|---:|---:|---|
| 1-tok Code (`CUDAGraph`) | `84.23 tok/s` (`10.53 ms` kernel) | `1.00` | `39.4 tok/s` `JustVugg/colibri` C++ (`2.14x`) |
| `HumanEval` (`spec`, 128/128 greedy match) | `80.71` / `80.85 tok/s` | `1.39` | `2.05x` faster than `colibri` C++ |
| `MT-Bench` (`spec`) | `79.01` / `79.53 tok/s` | `1.39` | `2.01x` faster than `colibri` C++ |
| `Zeta-Edit` (IDE edits, `spec`) | `105.78` / `110.46 tok/s` | `2.18` | `2.68x–2.80x` faster than `colibri` C++ |
| `SWE-MultiTurn` (`62.4%` prefix hit) | `85.12` / `89.80 tok/s` | `1.92` | `2.16x–2.28x` faster than `colibri` C++ |

### 2. NVIDIA L4 24 GB: `Qwen3.6-35B-A3B` RAM-Offload (`13.5 GB` budget, `6.1 GB` free VRAM for 32k KV)

Hardware ceiling measured on this Colab L4 host: `11.48 GB/s` PCIe H2D (`11.10 GB/s` at 1 MB chunks). ZeroMoE sustains `~8.1 GB/s` (`71–73%` of PCIe peak) with session-adaptive `SelectiveColdCache`. Source: [l4_ram_offload_benchmarks.json](benchmarks/l4_ram_offload_benchmarks.json).

| Suite / Context | ZeroMoE `v0.5.0` (`13.5 GB` VRAM) | Prefill | `llama.cpp` (`-ncmoe 16` RAM-offload) |
|---|---:|---:|---|
| 1-tok `ctx = 64` | `70.91 tok/s` | `286 ms` | `44.5 tok/s` (`1.59x`) |
| 1-tok `ctx = 4,096` | `68.92 tok/s` | `2,616 tok/s` | `41.8 tok/s` (`1.65x`) |
| 1-tok `ctx = 16,384` | `61.07 tok/s` | `2,469 tok/s` | `38.8 tok/s` (`1.57x`) |
| 1-tok `ctx = 32,000` | `62.68 tok/s` | `4,769 tok/s` | `35.9 tok/s` (`1.75x`) |
| `HumanEval` (`spec`) | `64.34` / `64.45 tok/s` | `548 ms` p50 | `1.45x` faster than `llama.cpp` |
| `MT-Bench` (`spec`) | `61.73` / `65.09 tok/s` | `528 ms` p50 | `1.46x` faster than `llama.cpp` |
| `Zeta-Edit` (`spec`) | `74.95` / `78.97 tok/s` | `535 ms` p50 | `1.77x` vs `llama.cpp`, `2.00x` vs Full-GPU `colibri` |
| `SWE-MultiTurn` (`62.4%` prefix hit) | `56.04` / `56.52 tok/s` | `695 ms` p50 | `1.56x` faster than `llama.cpp` at 34k |

### 3. Full ~200B `Qwen3.8-Flash-Next-4bit` (`48L x 512E top-10`, `99 GB` `.zmoe`) on 24 GB machines

| Hardware and storage | Configuration | Prefill | Decode | Hardware utilization & reference |
|---|---|---:|---:|---|
| Apple M5 24 GB (local NVMe, `6.8 GB/s` peak) | `11.5 GiB` RAM, 0 swap, lossless `W-TinyLFU` + `DirectArenaPrefetcher` | `43.7 tok/s` (128t) / `82.0 tok/s` (512t) | `14.9–16.5 tok/s` | `5.63 GB/s` end-to-end (`83%` of M5 SSD peak), `14x` faster than `colibri` (`1.18 tok/s`) |
| NVIDIA L4 24 GB + 52 GiB RAM (Colab PD, `255.7 MB/s` 1T `O_DIRECT`) | `99` Hot-4b HBM + `16` `SelectiveColdCache` (`19.89 GB` VRAM) + `123` Warm-2b UVA + `290` Cold SSD | `20.1 s` (Zipf) | `1.92 tok/s` (1-tok) / `2.91 tok/s` (`Copy-Edit SA`, Zipf) | `~95%` of Colab virtual disk ceiling (`2.47x` faster than `colibri` despite 26x slower cloud disk); [l4_200b_zipf_benchmarks.json](benchmarks/l4_200b_zipf_benchmarks.json) |

### 4. Where ZeroMoE stands against Apple Silicon & CUDA MoE engines

Mirai Labs (`uzu 0.7.11`, Dec 2026) published `Qwen4 35B A3B` on Apple M5 Max 128 GB (`~614 GB/s` memory bandwidth): `uzu` hits `236 tok/s` (`19.83 GB` RSS, `5,525 tok/s` prefill), `Splash` `211 tok/s` (`21.59 GB`), `oMLX` `172 tok/s` (`34.02 GB`), `Kapitsa` `153 tok/s`, and `llama.cpp` `105 tok/s`.

Two facts explain the gap and our advantage:
- On memory footprint and SSD offloading, ZeroMoE already uses less memory (`13.5–15.5 GB` in profile `M` vs `19.83 GB` for `uzu` and `34.02 GB` for `oMLX`) and runs ~200B models at `14.9–16.5 tok/s` in 24 GB RAM where none of those engines fit.
- On 35B `specdec` throughput, `Qwen3.6-35B-A3B` ships with a 1-step `NativeMTP` head (`d0=69%`, `d1=32%`, `d2=14%`, `tpv=1.39`). Normalized for bandwidth (`300 GB/s` L4 vs `614 GB/s` M5 Max), ZeroMoE's `110.5 tok/s` on L4 `Zeta-Edit` already tracks `uzu`'s bandwidth efficiency, and pairing our `260.7 GB/s` MoE kernel with a multi-step drafter (`tpv=3.0+`) is the direct path past `uzu` on 35B.

## Trade-offs and roadmap to `v1.0.0`

We intentionally tag this release as **`v0.5.0`** rather than `v1.0.0`. The inference core and kernels are verified, but mass-market UX is still ahead:

- Text and code only right now (multimodal vision/audio tensors are skipped during `zmoe pull`, and `/v1/chat/completions` returns HTTP `400` on image/audio blocks).
- Tool-call XML/JSON parsing is left to the calling agent harness (`OpenCode`, `Claude Code`, `Codex`) or `zmoe mcp`; ZeroMoE renders each checkpoint's `chat_template.jinja` verbatim.
- Planned for `v1.0.0`: one-command `zmoe run <model>` UX (auto-pull + auto-calibrate), prebuilt PyPI wheels for macOS ARM64 and Linux CUDA, a live memory/tier-hit TUI monitor, and a multi-step MoE drafter (`K=4+`) to beat `uzu` and `Splash` on 35B open-ended coding as well.

## Quick start

### Build from source

Requires Rust (`cargo`), Python 3.11+, and either Apple Silicon (`mlx`) or NVIDIA CUDA (`torch` + `triton`).

```bash
pip install maturin
maturin develop --release
```

### CLI usage

```bash
# 1. Stream-pull and pack a HuggingFace or MLX MoE checkpoint
zmoe pull mlx-community/Qwen3.6-35B-A3B-4bit --out ./qwen36_35b.zmoe --mtp-repo Qwen/Qwen3.6-35B-A3B

# 2. Run offline Zipf calibration (persists zipf_order into manifest.json)
zmoe calibrate ./qwen36_35b.zmoe

# 3. Inspect tier allocation (Mode A vs Mode B) before loading
zmoe plan ./qwen36_35b.zmoe --vram-budget-gb 13.5

# 4. Run standard verifiable benchmark suites (humaneval, mt-bench, zeta-edit, swe-multiturn)
zmoe bench ./qwen36_35b.zmoe --suites humaneval,mt-bench,zeta-edit,swe-multiturn

# 5. Serve OpenAI-compatible /v1 HTTP or native MCP stdio
zmoe serve ./qwen36_35b.zmoe --port 8080 --profile M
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
