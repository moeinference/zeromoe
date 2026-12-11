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

On top of that layout, the `v0.7.0` runtime adds five main pieces:

- 1-read Tensor-Core `Hot-4bit` MoE and CUDA Triton kernels. On CUDA, `M=1` uses a 128B warp-coalesced GEMV (`95.0 tok/s` warm on NVIDIA L4 24 GB) while `M >= 2` verification uses a 1-read bitmask-driven Tensor-Core (`tl.dot`) kernel that reads each unique expert once across all active tokens in the batch (cutting `CUDAGraph M=12` from `44.66 ms` to `35.76 ms`, `-25%`), paired with 2-stream `Hot-4bit HBM || Cold-2bit 128B-UVA`, session-adaptive HBM `SelectiveColdCache`, whole-model `CUDAGraph` capture (`M=1..12`), and a single-launch `GatedDeltaNet` scan.
- `Eco-DFlash` MoE-native speculative decoding (`DFlashRunner` + `EcoTruncationGate`). It streams and INT4-packs 1-pass parallel block-diffusion drafters (`z-lab/Qwen3.6-35B-A3B-DFlash`, `208 MB` in INT4 group-64) into a static-KV `CUDAGraph` with a 32k GPU RoPE table. `EcoTruncationGate` solves `argmax_m E[accept(m)] / (T_draft + T_verify(m+1))` over the MoE expert-scattering cost curve, beating naive fixed-K DFlash (`K=5/7/11`) by `+21%` to `+38%` on 256-expert MoE while pushing open-coding `tok/verify` from `1.39` (`NativeMTP`) to `3.77–4.36`.
- Apple Silicon cold NVMe SSD (`Mode B`). A persistent Rust `DirectArenaPrefetcher` DMAs `F_NOCACHE` `pread` batches directly into 16 KB page-aligned Metal buffers (`mx.from_dlpack`, zero host copy), backed by a unified `W-TinyLFU` arena and `l -> l+1` monotonic `top_m=9` lookahead overlapped behind `SharedExpertFFN`.
- Architecture registry and CLI UX. Native specs cover `Qwen4`, `Qwen3.8-Flash-Next`, `Qwen3.6`, `GLM-4.5-Air`, `DeepSeek-V3`, `MiMo-V2-Flash`, and `OLMoE`, alongside one-command `zmoe run <model>` (`--dflash-repo`), live ANSI `zmoe top`, OpenAI `/v1` HTTP (`zmoe serve`), and `zmoe mcp` stdio.
- Built-in public benchmark suites (`humaneval`, `mt-bench`, `zeta-edit`, `swe-multiturn`, `roofline-ctx`) that run either in-process or against any external `/v1` server (`--endpoint`).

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

## Benchmarks (`v0.5.0` – `v0.7.0`)

<p align="center">
  <img alt="ZeroMoE Benchmarks — MoE Inference Lab" src="assets/brand/benchmarks_v050.svg" width="100%">
</p>

All numbers below come from saved hardware runs in [benchmarks/](benchmarks/) on real full checkpoints (no synthetic layer scaling).

### 1. NVIDIA L4 24 GB: `Qwen3.6-35B-A3B` Full-GPU (`21.18 GB` VRAM, `max_seq_len=8192`)

Hardware ceiling: `300 GB/s` HBM. Sources: [l4_full_gpu_benchmarks.json](benchmarks/l4_full_gpu_benchmarks.json) (`v0.5.0`) and [benchmarks/v070/](benchmarks/v070/) (`v0.7.0` `Eco-DFlash` + 1-read TC `Hot-4bit`).

| Suite / Workload | ZeroMoE `v0.5.0` (`NativeMTP`) | ZeroMoE `v0.7.0` (`Eco-DFlash` + 1-read TC) | Tokens / verify (`v0.7.0`) | Reference on L4 24 GB |
|---|---:|---:|---:|---|
| 1-tok Code (`CUDAGraph`) | `84.23 tok/s` (`11.87 ms`) | **`94.97 tok/s`** (`10.53 ms`) | `1.00` | `39.4 tok/s` `JustVugg/colibri` C++ (`2.41x`) |
| `HumanEval` (`spec`) | `80.71` / `80.85 tok/s` | **`85.14` / `85.66 tok/s`** | **`3.77`** | `2.17x` faster than `colibri` C++ (`+21%` vs fixed-K DFlash) |
| `MT-Bench` (`spec`) | `79.01` / `79.53 tok/s` | **`84.32` / `85.26 tok/s`** | **`4.36`** | `2.16x` faster than `colibri` C++ (`+38%` vs `K=11` DFlash) |
| `Zeta-Edit` (IDE edits, `spec`) | `105.78` / `110.46 tok/s` | `91.03` / `92.83 tok/s` (`99.6` w/ SA) | **`4.09`** | `2.36x–2.80x` faster than `colibri` C++ |
| `SWE-MultiTurn` | `85.12` / `89.80 tok/s` (`62.4%` hit) | `59.07` / `61.89 tok/s` (`Eco-DFlash`) | `2.98` | `1.57x–2.28x` faster than `colibri` C++ |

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

We tag this release as **`v0.7.0`** while closing the last steps to `v1.0.0`:

- Text and code only right now (multimodal vision/audio tensors are skipped during `zmoe pull`, and `/v1/chat/completions` returns HTTP `400` on image/audio blocks).
- Tool-call XML/JSON parsing is left to the calling agent harness (`OpenCode`, `Claude Code`, `Codex`) or `zmoe mcp`; ZeroMoE renders each checkpoint's `chat_template.jinja` verbatim.
- Shipped in `v0.6.0–v0.7.0`: one-command `zmoe run <model>` UX, live ANSI `zmoe top`, GitHub Actions `abi3` wheel CI, `Eco-DFlash` block-diffusion drafting (`tpv = 3.77–4.36`), 1-read Tensor-Core `Hot-4bit` MoE, and `GLM-4.5-Air` / `DeepSeek-V3` specs.
- Next for `v0.8.0–v1.0.0`: fuse `DFlash` feature ingestion (`3.75 ms`) + draft (`4.9 ms`) into a single `<2 ms` graph, enable `HybridStateCache` radix prefix sharing alongside `Eco-DFlash`, and publish pre-packed `.zmoe` slabs on `huggingface.co/moeinference`.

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
zmoe plan ./qwen36_35b.zmoe --vram-budget-gb 13.5
zmoe bench ./qwen36_35b.zmoe --suite all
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
