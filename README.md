<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/zeromoe_banner_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/zeromoe_banner_light.svg">
    <img alt="ZeroMoE — MoE Inference Lab" src="assets/brand/zeromoe_banner_light.svg" width="760">
  </picture>
</p>

<p align="center">
  <img alt="ZeroMoE icon" src="assets/brand/zeromoe_icon_light.svg" width="44">
</p>

# ZeroMoE (`v1.0.0`)

ZeroMoE is a standalone Mixture-of-Experts inference engine written in Rust (`PyO3`), Apple Metal, and CUDA Triton. It runs sparse MoE models from 7B up to ~200B parameters on single 12–24 GB consumer machines (Apple Silicon laptops and single NVIDIA GPUs) without depending on `vLLM`, `llama.cpp`, `mlx-lm`, or `transformers` at runtime.

Pre-calibrated `.zmoe v2` checkpoints live on [`huggingface.co/moeinference`](https://huggingface.co/moeinference). Every speed, perplexity, and parity number below comes from a raw JSON artifact under [`benchmarks/v100/`](benchmarks/v100/), consolidated in [`V1_RELEASE_BENCHMARKS.json`](benchmarks/v100/V1_RELEASE_BENCHMARKS.json) and detailed in [`V1_RELEASE_REPORT.md`](benchmarks/v100/V1_RELEASE_REPORT.md).

## Why 12–24 GB machines hit a wall on sparse MoE

Running a 35B–200B MoE model locally breaks down in three places.

First, standard 4-bit weights for a 35B MoE (`Qwen4-35B-A3B` or `Qwen3.6-35B-A3B`) take `20–23.7 GiB` once you include embeddings, router gates, recurrent state projections, and `PLE` tables (`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit` is `23.29 GiB` on disk, which OOMs a `22.03 GiB` NVIDIA L4 before allocating KV cache). Moving cold experts into host RAM frees VRAM for long agent contexts, though naive PCIe transfers stall GPU compute down to `35–45 tok/s` (or `~7 tok/s` under generic offloaders).

Second, speculative decoding behaves differently on MoE layers than on dense models. Verifying `M` draft tokens activates the deduplicated union of `M * top_k` routed experts (`54–70` unique experts per layer at `M=8..12` on 256-expert models), so verification time grows with the union across HBM, PCIe, and NVMe tiers. Hybrid recurrent architectures (`GatedDeltaNet` + `QSA` + 4-stream `HyperConnection` in `Qwen4` and `Qwen3.8`) also need exact O(1) state rollback whenever a draft branch is rejected.

Third, once a ~200B model (`Qwen3.8-Flash-Next`, `48` layers x `512` experts, `top-10`) overflows host RAM and streams off an NVMe SSD, reading monolithic 4-bit weights pulls roughly 1 GB from disk per token (`1.18 tok/s` on `JustVugg/colibri` at `16.6 GiB` RSS).

## Progressive `.zmoe v2` (`2+1+1`) bit-plane format and runtime

ZeroMoE packs a Hugging Face safetensors repo or a local `GGUF` file (streamed directly in Rust without doubling disk usage) into a single `.zmoe` directory. Each routed expert splits across three 4 KB-aligned bit-plane files (`experts_hi.bin` at `2.50 bpw`, `experts_mid.bin` at `1.00 bpw`, and `experts_lo1.bin` at `1.00 bpw`), while top-8 `FP16` outlier columns go into `outliers.safetensors` and KLD-sensitive dense weights stay in `FP16` or group-32 `INT8`. Offline Zipf calibration (`zmoe calibrate`) measures routing frequencies and sorts experts physically on disk so index `0` is always the hottest expert in each layer.

One downloaded `.zmoe v2` checkpoint serves five runtime profiles (`--profile L | N | M3 | M | S`) chosen at load time without re-quantizing:

- `Profile L` (`4.50` MoE bpw): full 4-bit (`Hi + Mid + Lo1` plus `FP16` outliers) across all experts.
- `Profile N` (`4.50` effective bpw): keeps `100%` of `Hi-2.5b` plus top Zipf `Hot-4b` experts in HBM and places cold refinement bits in pinned host UVA RAM (`+0.0019` PPL delta vs `Profile L` on `Qwen3.6-35B` while saving `6–8 GiB` VRAM).
- `Profile M3` (`3.75` MoE bpw, default for `qwen4-35b`): top `25%` Zipf experts in 4-bit and the `75%` tail in 3-bit (`Hi + Mid` plus `FP16` outliers). On `OLMoE-1B-7B` this closes `92%` of the PPL gap between 2.5-bit `M` (`24.46`) and 4-bit `L` (`17.88`), landing at `18.36` PPL (`6.98` PPL on `Qwen4-35B`, vs `12.04` on `Profile M`).
- `Profile M` (`3.00` MoE bpw): top `25%` Zipf experts in 4-bit and `75%` in `Hi-2.5b` (`+1.5*s` midpoint / Gaussian LUT).
- `Profile S` (`2.50` MoE bpw): `100%` `experts_hi.bin`, cutting cold NVMe SSD reads in half for ~200B models in 24 GB RAM.

The runtime pairs that layout with four backend pieces:

1. Whole-model bucketed `CUDAGraph` decode (`M in {1, 2, 3, 4, 5, 6, 8, 12}`): high-occupancy `.zmoe v2` Triton MoE kernels, zero-spill INT4 dense GEMV/GEMM, multi-CTA 4-stream `HyperConnection` kernels, zero-sync `l -> l+1` ping-pong DMA lookahead (`+ y_shared`), and `ClassLruColdCache` (`CRF`) for RAM-offload.
2. Hybrid state rollback and prefix reuse (`HybridStateCache`): O(1) `TreeWY` GDN commit graphs, incremental QSA block pooling, `F_NOCACHE` / `O_DIRECT` paged SSD KV spill, and `61.7%` Radix prefix hit rate on multi-turn `SWE-MultiTurn`.
3. Tier-aware speculative decoding (`MoESpecEngine`): `<5 us` Rust `SuffixAutomaton` copy-edit drafting, native `DFlash 2` (2-tap dynamic causal conv + rank-256 forward-walk selector + Qwen4 `attn_gr.read` layer taps), `NativeMTP`, `BitPlane-Hi` self-speculation, `EcoTruncationGate`, and `KFlash x ExpertTree`.
4. Zero-copy Apple Silicon Metal and NVMe streaming: custom Metal `2+2` kernels (`simdgroup_matrix` / Metal 4 NAX path), `Q1_0` certified shadow `lm_head` on Metal, and a Rust `DirectArenaPrefetcher` that issues `F_NOCACHE` `pread` batches straight into 16 KB page-aligned Metal buffers (`mx.from_dlpack`) behind SLRU admission.

## Verified benchmarks (`v1.0.0`)

Quantization quality and speculative fidelity are reported separately. Every table below links to raw JSON files in [`benchmarks/v100/`](benchmarks/v100/) (`temperature=0.0`, untimed warmup).

### 1. NVIDIA RTX 3090 24 GB (`sm_86`, `936 GB/s` HBM, `24 GB/s` PCIe Gen4)

Sources: [`rtx3090_v1_head_to_head.json`](benchmarks/v100/rtx3090_v1_head_to_head.json), [`rtx3090_v1_qwen4_coding_5prompt.json`](benchmarks/v100/rtx3090_v1_qwen4_coding_5prompt.json), [`rtx3090_v1_olmoe_gguf_ingest.json`](benchmarks/v100/rtx3090_v1_olmoe_gguf_ingest.json). Baseline is `llama-bench` (`llama.cpp` `adcc42b`, native `sm_86` CUDA, `-ngl 99 -fa 1 -p 512 -n 128 -r 3`) on the same machine.

| Model & Mode | Peak VRAM | Decode (`tok/s`) | Prefill `pp512` (`tok/s`) | `WikiText-2` PPL (KLD vs `L`) | Parity (`--deterministic`) |
|---|---:|---:|---:|---:|---:|
| `OLMoE-1B-7B` · `ZeroMoE Profile L` (4-bit) | `5.23 GiB` | `591.65` (`ctx=512`) | `4266` | `17.88` (`0.00004`) | `4/5` |
| `OLMoE-1B-7B` · `ZeroMoE Profile M3` (4b/3b) | `4.64 GiB` | `473.56` (`ctx=512`) | `4247` | `18.36` (`0.1625`) | `5/5` |
| `OLMoE-1B-7B` · `ZeroMoE Profile M` (4b/2.5b) | `4.08 GiB` | `682.52` (`ctx=512`) | `4386` | `24.46` (`1.0703`) | `5/5` |
| `OLMoE-1B-7B` · `ZeroMoE GGUF -> .zmoe v2 M3` | `4.64 GiB` | `388.20` (`ctx=512`) | `4269` | `18.01` | `5/5` |
| `OLMoE-1B-7B` · `llama.cpp` CUDA (`Q4_K_M`, `-ngl 99`) | `~4.1 GiB` | `584.52` (`tg128`) | `17941` | n/a | baseline |
| `Qwen4-35B-A3B` · `ZeroMoE Profile M3` Full-GPU | `19.12 GiB` | `93.44` weighted / `114.52` peak (5 coding) | `2914` (`ctx=4096`) | `6.98` (`0.1661`) | `1/5` (`M>=4` BF16 tie breaks) |
| `Qwen4-35B-A3B` · `ZeroMoE Profile M` Full-GPU | `16.32 GiB` | `94.37` weighted / `111.09` peak (`192.75` `ctx=4096`) | `2938` (`ctx=4096`) | `12.04` (`1.0949`) | `3/5` |
| `Qwen4-35B-A3B` · `ZeroMoE 12 GB RAM-Offload M3` | `12.07 GiB` | `56.14` weighted / `74.32` peak (5 coding) | `464` | `6.93` (`0.1900`) | `3/5` |
| `Qwen4-35B-A3B` · `llama.cpp` CUDA (`UD-Q4_K_M`, `-ngl 99`) | `~22.5 GiB` | `129.63` (`tg128`) | `3138` | n/a | baseline |
| `Qwen4-35B-A3B` · `llama.cpp` RAM-Offload (`-ncmoe 16` / `24`) | `~13` / `~10 GiB` | `86.85` / `71.68` | `1243` / `1041` | n/a | baseline |

On RTX 3090 `OLMoE`, ZeroMoE `Profile L` slightly beats `llama.cpp` CUDA (`591.65` vs `584.52 tok/s`), while `llama.cpp` remains `4.2x` faster on `pp512` prefill. On `Qwen4-35B`, `llama.cpp` still leads in raw Full-GPU (`129.63` vs `93.44` weighted / `114.52` peak) and `-ncmoe 16` (`86.85` vs `56.14` weighted / `74.32` peak at `12.07 GiB`), while ZeroMoE `Profile M3` keeps `6.98` PPL in `19.12 GiB` (`12.07 GiB` under `--vram-budget-gb 12`) with bundled `DFlash 2` drafting (`tpv 3.6–4.5` on code and math).

### 2. NVIDIA L4 24 GB (`sm_89`, `300 GB/s` HBM, `11.5 GB/s` PCIe): `Qwen3.6-35B-A3B` and `OLMoE`

Sources: [`quality_wikitext2_and_p4.json`](benchmarks/v100/quality_wikitext2_and_p4.json), [`l4_profile_m_mix25_hbm.json`](benchmarks/v100/l4_profile_m_mix25_hbm.json), [`l4_profile_n_nested_exact4b.json`](benchmarks/v100/l4_profile_n_nested_exact4b.json), [`l4_profile_m_ram_offload_13.5gb.json`](benchmarks/v100/l4_profile_m_ram_offload_13.5gb.json), [`l4_qwen36_llamacpp_gpu.json`](benchmarks/v100/l4_qwen36_llamacpp_gpu.json), [`l4_qwen36_llamacpp_ram.json`](benchmarks/v100/l4_qwen36_llamacpp_ram.json), [`l4_qwen36_vllm.json`](benchmarks/v100/l4_qwen36_vllm.json), [`l4_olmoe_profile_n.json`](benchmarks/v100/l4_olmoe_profile_n.json), [`l4_olmoe_vllm.json`](benchmarks/v100/l4_olmoe_vllm.json).

| Workload / Metric (`Qwen3.6-35B-A3B`) | `ZeroMoE Profile M` HBM (`25/75`) | `ZeroMoE Profile N` (Exact 4-bit Nested) | `ZeroMoE RAM-Offload` (`13.5 GB`) | `llama.cpp` CUDA (`Q4_K_M` GPU / `-ncmoe 16`) | `vLLM 0.35.0` (`AWQ-4bit` GPU / `cpu_offload_gb=6`) |
|---|---:|---:|---:|---:|---:|
| Allocated VRAM (`8k` KV) | `14.06 GiB` | `16.64 GiB` | `15.22 GiB` | `19.60` / `12.94 GiB` | `OOM` (`23.25 GiB`) / `19.64 GiB` |
| `WikiText-2` 131K PPL | `8.5753` | `7.5138` (`+0.0019` vs `L`) | `8.5753` | 4-bit `Q4_K_M` | 4-bit `AWQ` |
| `HumanEval` (`tok/s`) | `131.41` | `77.66` | `107.76` | `70.06` / `43.53` | `OOM` / `6.86` |
| `Zeta-Edit` (`tok/s`) | `138.00` | `84.18` | `106.43` | `70.01` / `44.17` | `OOM` / `6.85` |
| `SWE-MultiTurn` (`61.7%` Radix) | `106.20` | `75.33` | `92.82` | `69.01` / `43.87` | `OOM` / `7.04` |

On L4 `OLMoE-1B-7B`, `ZeroMoE Profile N` (`BitPlane-Hi` self-speculation, `2.65 GiB` weight VRAM, PPL `11.7916`, `96.15%` draft acceptance) hits `136.64 tok/s` (`114.32 tok/s` `1-tok`), compared against `101.73 tok/s` at `20.81 GiB` VRAM on `vLLM 0.35.0`.

### 3. Apple Silicon M5 24 GB (`Metal` Mode A and Cold NVMe SSD Mode B)

Sources: [`m5_v1_olmoe.json`](benchmarks/v100/m5_v1_olmoe.json), [`m5_olmoe_mlx_lm.json`](benchmarks/v100/m5_olmoe_mlx_lm.json), [`m5_olmoe_llamacpp.json`](benchmarks/v100/m5_olmoe_llamacpp.json), [`m5_v1_qwen38_200b_default24g.json`](benchmarks/v100/m5_v1_qwen38_200b_default24g.json), [`m5_v1_qwen38_200b_ssd.json`](benchmarks/v100/m5_v1_qwen38_200b_ssd.json).

| Model & Mode (Apple M5 24 GB) | Footprint | Decode (`tok/s`) | `WikiText-2` PPL | Parity | Competitor reference (same Mac) |
|---|---|---:|---:|---:|---|
| `OLMoE-1B-7B` · `ZeroMoE Profile L` (`ctx=512`) | `4.49 GiB` peak Metal | `249.14` (`181.40` `ctx=4096`) | `18.36` | `4/5` | `mlx-lm` 4-bit: `96.73 tok/s` (`HumanEval`) |
| `OLMoE-1B-7B` · `ZeroMoE Profile M` (`ctx=512`) | `3.39 GiB` peak Metal | `255.97` (`208.45` `ctx=4096`) | `23.99` | `5/5` | `llama.cpp` Metal `Q4_K_M`: `85.97 tok/s` |
| `Qwen3.8-Flash-Next ~200B` · Default 24 GB (`Profile S`) | `4.20 GiB` RSS, `9.15 GiB` Metal | `8.79` (`ctx=256`, `tpv 2.38`) | `3.2037` | `4/5` | `JustVugg/colibri`: `1.18 tok/s` (`16.6 GiB` RSS) |
| `Qwen3.8-Flash-Next ~200B` · Forced `--cold-ssd` (`Profile S`) | `7.51 GiB` RSS, `6.78 GiB` Metal, `0` swap | `6.51` (`ctx=256`, `tpv 2.38`) | `3.2037` | `4/5` | `flash-moe`: `4.36 tok/s` (397B on 48 GB M3 Max) |

## Quick start

Prebuilt `abi3` wheels for macOS Apple Silicon (`arm64`) and Linux (`x86_64`, `aarch64`) build via GitHub Actions on each release tag:

```bash
pip install zeromoe
```

To build from source (requires Rust `cargo`, Python 3.11+, and `mlx` on macOS or `torch` + `triton` on CUDA):

```bash
pip install maturin
maturin develop --release
```

### Run, convert, serve, and benchmark

```bash
# Pull a pre-calibrated .zmoe v2 checkpoint from huggingface.co/moeinference/* and chat
zmoe run qwen4-35b
zmoe run olmoe

# Cap GPU VRAM for long coding-agent contexts (12 GB RAM-offload on Qwen4-35B)
zmoe run qwen4-35b --profile M3 --vram-budget-gb 12

# Stream a local GGUF directly into .zmoe v2 (zero disk doubling)
zmoe run ./OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf

# Serve OpenAI /v1 + Anthropic /v1/messages (works with Claude Code, Codex, OpenCode)
zmoe run qwen4-35b --serve --port 8000
zmoe claude --model qwen4-35b
zmoe top --url http://127.0.0.1:8000

# Run the standardized reproducible benchmark suite
zmoe bench run moeinference/OLMoE-1B-7B-zmoe --profiles L,M3 --runs 3 --verify-parity
```

## Trade-offs and current limits

- Single-stream local serving (`batch=1`): `zmoe serve` serializes concurrent HTTP requests behind an async lock so coding agents (`Claude Code`, `Codex`, `OpenCode`, `zmoe mcp`) get steady `CUDAGraph` latency and no KV eviction thrash. High-concurrency multi-user batching (`batch=32..256`) belongs to `vLLM` or `SGLang`.
- Text and code only: vision and audio towers are skipped during `zmoe pull`, and `/v1/chat/completions` returns HTTP `400` on image/audio blocks.
- Platform coverage in `v1.0.0`: macOS Apple Silicon (Metal via MLX + Rust) and Linux NVIDIA CUDA (`sm_80+` Triton + Rust). Direct Rust `objc2-metal` host loops, Windows CUDA, and AMD ROCm are scoped for `v1.1.0`.
- Greedy tie sensitivity on deep 4-stream hybrids: `--deterministic` achieves `5/5` parity on 16-layer `OLMoE` (`M3`/`M`/`GGUF`) and `3/5` (`M`, `12 GB`) to `1/5` (`M3`) on 40-layer `Qwen4` where BF16 Tensor-Core `M>=4` accumulation differs by `<1e-3` from FP32 `M=1` GEMV on near-tied logits. Optional `--expert-budget B` (`B > 0`) is explicitly labeled `[lossy]`.

## Verification

```bash
cargo test --release
pytest tests/ -q
ruff check python/ tests/ benchmarks/ scripts/
python3 scripts/run_gpu_kernel_ci.py --strict-parity  # on CUDA
```

## License and prior art

ZeroMoE is released under the [Apache License 2.0](LICENSE). The runtime builds directly on published systems work alongside our own integration:

- Layer-to-layer router lookahead and MoE offloading: Eliseev & Mazur (`arXiv:2312.17238`, 2023), *AdapMoE* (ICCAD 2024), *HOBBIT* (`arXiv:2411.01433`, 2024), *Fate* (`arXiv:2502.12224`, 2025), *Fiddler* (ICLR 2025), *LLM in a Flash* (`arXiv:2312.11514`, 2023), *PowerInfer-2* (`arXiv:2406.06282`, 2024), *Strata* (`arXiv:2612.15161`, 2026), and `ik_llama.cpp` `#3095` DMA pacing.
- Mixed-precision bit-planes and outlier preservation: *Any-Precision LLM* (ICML 2024), *D2MoE* (MobiCom 2025), *MC-MoE* (ICLR 2025), *MxMoE* (ICML 2025), *BitNest* (`arXiv:2610.02800`, 2026), `ISTA-DASLab` *GSQ-RCO*, *MonoMoE* (`arXiv:2609.04244`, 2026), and *mHC* (`arXiv:2512.24880`, 2025).
- MoE and hybrid-recurrent speculative decoding: *Cascade* (`arXiv:2506.20675`, 2025), *MoESD* (NeurIPS 2025), *EcoSpec* (2026), *SpecFit* (2026), *DFlash* (ICML 2026), *DFlash 2* (`incoai` / `RadixArk` / `SGLang`, 2026), *KFlash* (2026), *FR-Spec* (`arXiv:2502.14856`, 2025), *Marconi* (MLSys 2025), *STree* (NeurIPS 2025), *TreeWY* (`arXiv:2608.20961`, 2026), and *Twig* (2026).
- Open-source engines: [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [llama.cpp](https://github.com/ggml-org/llama.cpp), [mlx-lm](https://github.com/ml-explore/mlx-lm), [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse), [JustVugg/colibri](https://github.com/JustVugg/colibri), [danveloper/flash-moe](https://github.com/danveloper/flash-moe), and [trymirai/uzu](https://github.com/trymirai/uzu).
