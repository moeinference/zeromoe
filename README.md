<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/zeromoe_banner_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/zeromoe_banner_light.svg">
    <img alt="ZeroMoE — MoE Inference Lab" src="assets/brand/zeromoe_banner_light.svg" width="760">
  </picture>
</p>

# ZeroMoE

ZeroMoE is a standalone Mixture-of-Experts inference engine written in Rust (`PyO3`), Apple Metal, and CUDA Triton. It runs sparse MoE checkpoints from 7B up to ~200B parameters on single 16–24 GB machines (Apple Silicon laptops and single 24 GB NVIDIA GPUs) with zero runtime dependency on `vLLM`, `llama.cpp`, `mlx-lm`, or `transformers`.

Pre-calibrated `.zmoe` checkpoints live on [`huggingface.co/moeinference`](https://huggingface.co/moeinference), and every throughput or perplexity figure in this document points to a raw JSON artifact under [`benchmarks/v100/`](benchmarks/v100/) that you can reproduce with [`scripts/reproduce_benchmarks.sh`](scripts/reproduce_benchmarks.sh).

## Why 24 GB machines hit a wall on sparse MoE

Fitting a 35B–200B sparse MoE model onto a 24 GB device runs into three physical bottlenecks.

Standard 4-bit checkpoints of `Qwen3.6-35B-A3B` occupy `21.2–23.7 GiB` once you count unquantized router/norm/embedding tensors (`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit` is `23.29 GiB` on disk, which exceeds the `22.03 GiB` physical capacity of an NVIDIA L4 before allocating a single token of KV cache). Offloading cold experts to system RAM frees VRAM for 32k agent contexts, yet naive PCIe reads stall the GPU compute stream down to `35–45 tok/s`.

Speculative decoding makes that memory wall worse on MoE layers. Verifying `M` draft tokens activates the union of `M * top_k` routed experts (`54–70` unique experts per layer at `M=8..12` on `Qwen3.6-35B`), so verification latency scales with the deduplicated expert union across HBM, PCIe, and NVMe tiers, while recurrent `GatedDeltaNet` layers require O(1) state rollback on token rejection.

Once a ~200B checkpoint (`Qwen3.8-Flash-Next`, `48` layers x `512` experts, `top-10`) exceeds host RAM and streams from an NVMe SSD, monolithic 4-bit slabs read roughly 1 GB from disk per generated token (`1.18 tok/s` on `JustVugg/colibri` at `16.6 GiB` RSS).

## How the `.zmoe` `2+2` bit-plane runtime works

ZeroMoE converts a Hugging Face checkpoint once into a single `.zmoe` directory that splits every routed expert across two 4 KB-aligned bit-plane slabs: `experts_hi.bin` (`2.50` bits/weight: top 2 bits plus group-64 FP16 scale and zero-point) and `experts_lo.bin` (`2.00` bits/weight: lower 2 refinement bits). Offline Zipf calibration (`zmoe calibrate`) measures real routing frequencies and physically permutes experts on disk so index `0` is the hottest expert in each layer.

One downloaded `.zmoe` slab serves four runtime profiles (`--profile L | N | M | S`) selected at load time without re-quantizing:

- `Profile L` (Full 4-bit, `4.50` MoE bits/weight): merges `Hi + Lo` into 4-bit weights across all experts.
- `Profile N` (Nested `2+2` Exact-4bit, `4.50` effective bits/weight): keeps `100%` of experts' `Hi-2.5b` planes plus top Zipf merged `Hot-4b` experts in fast HBM, while placing cold tail `Lo-2.0b` refinement planes (`0.75 MiB`/expert, `2.25x` smaller than a 4-bit expert) in pinned host UVA RAM. Self-speculative drafting (`BitPlane-Hi`) reads only the HBM `Hi-2.5b` plane (`0` PCIe bytes, `0` dropped experts), and target verification reconstructs exact 4-bit `(q_hi << 2) | q_lo` weights on the fly (`0.0019` PPL delta vs `Profile L` while freeing `~6–9 GiB` of VRAM).
- `Profile M` (Mixed `4/2-bit` Zipf): keeps top Zipf experts (e.g. `25%` via `--mix-hbm-ratio 0.25`, or whatever fits `--vram-budget-gb`) in 4-bit and runs cold tail experts from `experts_hi.bin` using unbiased midpoint reconstruction `(z + 1.5*s) + (4*s)*q_hi`.
- `Profile S` (Compact `2.50` bits/weight `Hi-only`): streams or caches only `experts_hi.bin`, cutting cold NVMe SSD I/O in half for ~200B–397B models in 24 GB RAM.

Across CUDA (`sm_80+`) and Apple Silicon (`Metal`), the engine pairs that layout with:

1. Whole-model bucketed `CUDAGraph` decode (`M in {1, 2, 3, 4, 6, 8, 12}`) with 128-byte warp-coalesced zero-transpose `MixMoE` and `FP32` active-token cold UVA kernels, Tensor-Core INT4 dense projections, and zero-CPU-sync `l -> l+1` ping-pong DMA lookahead (`RMSNorm^(l+1)(h_mid + y_shared) @ W_gate^(l+1)^T`) overlapped with `SelectiveColdCache`.
2. Hybrid state rollback and prefix reuse (`HybridStateCache`): O(1) ring-buffer and tree rollback (`parent_idx`, `anc_mask`, `conv_src`) for `GatedDeltaNet + GQA + QSA + PLE` layers (`61.7%` Radix prefix hit on multi-turn `SWE-MultiTurn`).
3. Tier-cost-aware speculative decoding (`MoESpecEngine`): cascades `<5 us` Rust `SuffixAutomaton` copy-edit drafting, single-graph `DFlash` block diffusion (or `NativeMTP` / `BitPlane-Hi`), `EcoTruncationGate`, and `ExpertTree` branch selection weighted by per-tier memory cost (`HBM` vs `PCIe UVA` vs `NVMe SSD`). Verification is greedy-exact relative to `1-tok` decode on the active profile (`--deterministic` enforces canonical slot reduction; optional `--expert-budget B` is explicitly marked `[lossy]` in the CLI).
4. Zero-copy Apple Silicon NVMe streaming (`Mode B`): a persistent Rust `DirectArenaPrefetcher` issues `F_NOCACHE` `pread` batches directly into 16 KB page-aligned Metal buffers (`mx.from_dlpack`, zero host copy) behind `W-TinyLFU` admission.

```
  zmoe run <alias>  (pulls pre-calibrated .zmoe from huggingface.co/moeinference/*)
                                       |
                                       v
  +--------------------------------------------------------------------------------------+
  | .zmoe/ Slab: dense.safetensors | experts_hi.bin (2.5b) | experts_lo.bin (2.0b)       |
  +--------------------------------------------------------------------------------------+
                    |                                              |
                    v                                              v
     Mode A (HBM / Profile N Nested / RAM-Offload)     Mode B (Cold NVMe SSD, ~200B in 24 GB)
     - Profile N: 100% Hi-2.5b HBM + Lo-2.0b UVA       - Unified W-TinyLFU Direct Metal Arena
     - Profile M: Single-launch 4b/2b HBM or UVA       - Rust DirectArenaPrefetcher (F_NOCACHE)
     - Whole-model CUDAGraph + l->l+1 ping-pong DMA    - l -> l+1 lookahead behind SharedExpert
                    |                                              |
                    +----------------------+-----------------------+
                                           v
        Fused GatedDeltaNet / QSA / GQA (O(1) tree rollback + HybridStateCache Radix)
        MoESpecEngine (SuffixAutomaton -> DFlash / MTP / BitPlane-Hi -> ExpertTree)
                                           |
                       +-------------------+-------------------+
                       v                                       v
           Interactive chat / OpenAI `/v1` (`zmoe serve`)   MCP stdio (`zmoe mcp`) + `zmoe top`
```

## Quality vs VRAM: WikiText-2 perplexity across profiles

Quantization quality and speculative verification fidelity are separate axes. Speculative verification in ZeroMoE matches `1-tok` greedy decoding on the loaded profile (`128/128` on `Qwen3.6-35B` `Profile M` HBM in both linear and tree modes, `128/128` on `Qwen3.6-35B` `Profile N` linear verification, `128/128` on `OLMoE` `Profile N`, and `32/32` on `Qwen3.8-200B` `Profile S`), while the checkpoint profile itself trades memory footprint against model perplexity.

We evaluate teacher-forced perplexity on the standard `Salesforce/wikitext` (`wikitext-2-raw-v1` test split) over non-overlapping `1024`-token chunks (`130,944` scored tokens on `Qwen3.6-35B-A3B`, `102,300` scored tokens on `OLMoE-1B-7B`). Sources: [quality_wikitext2_and_p4.json](benchmarks/v100/quality_wikitext2_and_p4.json), [l4_olmoe_profile_n.json](benchmarks/v100/l4_olmoe_profile_n.json), [m5_olmoe_zeromoe.json](benchmarks/v100/m5_olmoe_zeromoe.json).

| Model & Profile | Tier placement on 24 GB device | Weight VRAM / RAM | WikiText-2 PPL (`>=100K` tok) | PPL delta vs `Profile L` |
|---|---|---:|---:|---:|
| `Qwen3.6-35B-A3B` · `Profile L` | `256/256` experts in 4-bit (`Hi + Lo` merged) | `18.73 GiB` (+ UVA spill; `21.2 GiB` pure HBM) | `7.5119` | baseline |
| `Qwen3.6-35B-A3B` · `Profile N` | `256/256` `Hi-2.5b` + `Hot-4b` in HBM; cold `Lo-2.0b` in pinned UVA | `13.06 GiB` (`25%` hot) / `~14.9 GiB` (`50%` hot) | `7.5138` | `+0.0019` (exact 4-bit) |
| `Qwen3.6-35B-A3B` · `Profile M` (`25/75`) | `64` `Hot-4b` + `192` `Hi-2.5b` midpoint in HBM (`0` PCIe) | `13.06 GiB` | `8.5753` | `+1.0634` |
| `Qwen3.6-35B-A3B` · `Profile S` (`Hi-only`) | `256/256` `Hi-2.5b` midpoint (`0%` 4-bit) | `11.25 GiB` | `8.9765` | `+1.4646` |
| `OLMoE-1B-7B` · `Profile L` | `64/64` experts in 4-bit | `3.65 GiB` (M5) / `3.67 GiB` (L4) | `11.7901` (M5) / `11.7911` (L4) | baseline |
| `OLMoE-1B-7B` · `Profile N` | `64/64` `Hi-2.5b` + `16` `Hot-4b` in HBM; `48` `Lo-2.0b` in UVA | `2.65 GiB` weights | `11.7916` | `+0.0005` (exact 4-bit) |
| `OLMoE-1B-7B` · `Profile M` (`25/75`) | `16` `Hot-4b` + `48` `Hi-2.5b` midpoint | `2.50 GiB` | `16.7065` | `+4.9164` (64E dense router spread) |

Two practical takeaways stand out from that table. On 256-expert `Qwen3.6-35B-A3B`, `Profile N` delivers the same `7.51` perplexity as full 4-bit `Profile L` at `13.06–14.9 GiB` of weight VRAM (saving `6–8+ GiB` for KV cache), whereas `Profile M` trades `+1.06` PPL for maximum pure-HBM decode speed (`0` PCIe traffic). On smaller 64-expert `OLMoE-1B-7B`, dropping 75% of experts to 2-bit (`Profile M`) hurts perplexity noticeably (`11.79 -> 16.71`), so `olmoe` defaults to `Profile L` (`3.65 GiB`) or `Profile N`.

We also tested two speculative hypotheses directly on these slabs:
- `BitPlane-Hi` self-speculation (`Profile N`, zero external draft model): drafting `K=4` tokens on the resident `Hi-2.5b` plane and verifying against exact 4-bit `Hi + Lo` achieves `96.15%` token acceptance (`100/104`, `tpv = 4.704`, `128/128` greedy parity, `114.3 -> 136.6 tok/s`) on `OLMoE-1B-7B` L4 and `95.83%` (`46/48`, `64/64` parity) on Apple M5.
- Context bigram routing memoization (`RoutingMemoTable`): repeated code spans retain `0.764` mean routing Jaccard (`0.714` in deep layers) on pure GQA `OLMoE-1B-7B`, whereas on `Qwen3.6-35B-A3B` (`30` recurrent `GatedDeltaNet` layers) deep-layer Jaccard drops to `0.243` because linear recurrent state shifts fine-grained 256-expert selection. ZeroMoE therefore enables bigram routing memoization only on pure-attention MoEs during `SuffixAutomaton` spans, relying on live `l -> l+1 + y_shared` hidden-state lookahead for GDN hybrids.

## Throughput and competitor benchmarks

<p align="center">
  <img alt="ZeroMoE v1.0.0 Benchmarks — MoE Inference Lab" src="assets/brand/benchmarks_v100.svg" width="100%">
</p>

All benchmarks use greedy decoding (`temperature=0.0`, `max_new_tokens=128`) across five public agentic/coding suites (`HumanEval`, `MT-Bench`, `SPEED-Bench`, `Zeta-Edit`, and 4-turn long-context `SWE-MultiTurn`) via [`zeromoe/bench/runner.py`](python/zeromoe/bench/runner.py) and [`benchmarks/eval_v100_competitors.py`](benchmarks/eval_v100_competitors.py). Cells report weighted decode `tok/s`.

### 1. NVIDIA L4 24 GB (`300 GB/s` HBM, `11.5 GB/s` PCIe): `Qwen3.6-35B-A3B`

Sources: [l4_profile_m_mix25_hbm.json](benchmarks/v100/l4_profile_m_mix25_hbm.json), [l4_profile_m_ram_offload_13.5gb.json](benchmarks/v100/l4_profile_m_ram_offload_13.5gb.json), [l4_profile_n_nested_exact4b.json](benchmarks/v100/l4_profile_n_nested_exact4b.json), [l4_qwen36_llamacpp_gpu.json](benchmarks/v100/l4_qwen36_llamacpp_gpu.json), [l4_qwen36_llamacpp_ram.json](benchmarks/v100/l4_qwen36_llamacpp_ram.json), [l4_qwen36_vllm.json](benchmarks/v100/l4_qwen36_vllm.json).

| Workload / Metric | `ZeroMoE Profile M` HBM (`25/75`) | `ZeroMoE Profile N` (Exact 4-bit Nested) | `ZeroMoE RAM-Offload` (`13.5 GB` budget) | `llama.cpp` CUDA (`Q4_K_M` Full-GPU / `-ncmoe 16`) | `vLLM 0.35.0` (`AWQ-4bit` GPU / `cpu_offload_gb=6`) |
|---|---:|---:|---:|---:|---:|
| Allocated VRAM (with `8k` KV) | `14.06 GiB` | `16.64 GiB` | `15.22 GiB` (`13.5` weights) | `19.60` / `12.94 GiB` | `OOM` (`23.25 GiB`) / `19.64 GiB` |
| `WikiText-2` 131K PPL | `8.5753` | `7.5138` | `8.5753` | 4-bit `Q4_K_M` | 4-bit `AWQ` |
| `1-tok` greedy (`--no-spec`) | `97.60 tok/s` | `66.74 tok/s` | `74.26 tok/s` | `70.06` / `43.53 tok/s` | `OOM` / `6.86 tok/s` |
| `HumanEval` | `131.41 tok/s` | `77.66 tok/s` | `107.76 tok/s` | `70.06` / `43.53 tok/s` | `OOM` / `6.86 tok/s` |
| `Zeta-Edit` | `138.00 tok/s` | `84.18 tok/s` | `106.43 tok/s` | `70.01` / `44.17 tok/s` | `OOM` / `6.85 tok/s` |
| `MT-Bench` | `121.51 tok/s` | `68.39 tok/s` | `92.86 tok/s` | `70.00` / `43.74 tok/s` | `OOM` / `6.83 tok/s` |
| `SPEED-Bench` | `119.21 tok/s` | `77.88 tok/s` | `106.28 tok/s` | `70.13` / `43.92 tok/s` | `OOM` / `6.85 tok/s` |
| `SWE-MultiTurn` (`61.7%` Radix) | `106.20 tok/s` (`130.9` mean) | `75.33 tok/s` | `92.82 tok/s` | `69.01` / `43.87 tok/s` | `OOM` / `7.04 tok/s` |

For additional external reference on `Qwen3.6-35B-A3B` on NVIDIA L4 24 GB, `JustVugg/colibri` C++ reports `39.4 tok/s` Full-GPU (`ZeroMoE Profile M` is `3.0x–3.5x` faster while using `7+ GiB` less VRAM).

### 2. Apple M5 24 GB (`~153 GB/s` unified memory): `OLMoE-1B-7B` head-to-head

Sources: [m5_olmoe_zeromoe.json](benchmarks/v100/m5_olmoe_zeromoe.json), [m5_olmoe_mlx_lm.json](benchmarks/v100/m5_olmoe_mlx_lm.json), [m5_olmoe_llamacpp.json](benchmarks/v100/m5_olmoe_llamacpp.json). Because `OLMoE-1B-7B` (`3.65 GiB`) fits completely in unified memory for every engine and has no `NativeMTP` or `DFlash` drafter, `1-tok` prose speeds sit near M5 memory bandwidth for all three runtimes, while `SuffixAutomaton` accelerates code generation:

| Suite / Metric | `ZeroMoE Profile M` (`2.50 GiB`) | `ZeroMoE Profile L` 4-bit (`3.65 GiB`) | `mlx-lm` 4-bit (`3.63 GiB` / `4.53` peak) | `llama.cpp` Metal `Q4_K_M` (`3.92 GiB`) |
|---|---:|---:|---:|---:|
| `HumanEval` | `183.53 tok/s` | `99.23 tok/s` | `96.73 tok/s` | `85.97 tok/s` |
| `MT-Bench` | `114.74 tok/s` | `69.27 tok/s` | `95.46 tok/s` | `83.67 tok/s` |
| `Zeta-Edit` | `111.14 tok/s` | `74.46 tok/s` | `84.39 tok/s` | `76.12 tok/s` |
| `SPEED-Bench` | `99.39 tok/s` | `77.30 tok/s` | `86.93 tok/s` | `81.21 tok/s` |
| `SWE-MultiTurn` | `84.99 tok/s` | `42.60 tok/s` | `68.77 tok/s` | `61.99 tok/s` |

On NVIDIA L4 24 GB, `OLMoE-1B-7B` `ZeroMoE Profile N` (`BitPlane-Hi` self-speculation, `2.65 GiB` weight VRAM, `PPL 11.7916`) reaches `136.64 tok/s` (`114.32 tok/s` `1-tok`), compared against `101.73 tok/s` at `20.81 GiB` VRAM on `vLLM 0.35.0` ([l4_olmoe_profile_n.json](benchmarks/v100/l4_olmoe_profile_n.json), [l4_olmoe_vllm.json](benchmarks/v100/l4_olmoe_vllm.json)).

### 3. Cold NVMe SSD streaming (`~200B` `Qwen3.8-Flash-Next` in 24 GB RAM)

Sources: [m5_qwen38_200b_ssd.json](benchmarks/v100/m5_qwen38_200b_ssd.json) (live desktop session, `27/512` warm slots/layer, `32/32` verified greedy parity), [m5_200b_diag.json](benchmarks/v070/m5_200b_diag.json) (full `11.5 GiB` arena), and [l4_200b_zipf_benchmarks.json](benchmarks/l4_200b_zipf_benchmarks.json). Note that the ~200B SSD slab uses `Profile S` (`2.50` bits/weight `Hi-only`, `experts_lo.bin = 0 B`).

| Host & NVMe tier | Footprint & safety | Speculative parity vs `1-tok` | Decode `tok/s` | External ~200B–397B SSD references |
|---|---|---|---|---|
| Apple M5 24 GB (`6.8 GB/s` local NVMe, `Profile S 2.50 b/w`) | `5.91 GiB` CPU RSS, `9.87-11.5 GiB` Metal arena, `0` swap | `32/32` (`off` & `expert`) | `5.21` (`1-tok` constrained) -> `7.27` (`expert`, `tpv 3.92`); `11.3-12.8 tok/s` with full `11.5 GiB` arena (`24.86 tok/s` on Turn-2 `SA` repeat) | `JustVugg/colibri`: `1.18 tok/s` (`16.6 GiB` RSS); `flash-moe`: `4.36 tok/s` (397B on `48 GB` M3 Max); `Strata` (`arXiv:2612.15161`): `30 tok/s` on `128 GB` DGX Spark (`60%` resident in RAM) |
| NVIDIA L4 24 GB (`255.7 MB/s` Colab network PD, `Profile S`) | `19.89 GiB` VRAM + host UVA + cold disk | greedy exact | `1.92 tok/s` (`1-tok`) / `2.91 tok/s` (`SA`) | `~95%` of Colab virtual disk ceiling |

## Quick start

### Install

Prebuilt `abi3` binary wheels for macOS Apple Silicon (`arm64`) and Linux (`x86_64`, `aarch64`) build automatically via GitHub Actions on every release tag:

```bash
pip install zeromoe
```

To build from source (requires Rust `cargo`, Python 3.11+, and either `mlx` on macOS or `torch` + `triton` on CUDA):

```bash
pip install maturin
maturin develop --release
```

### Run

```bash
# Download pre-calibrated .zmoe from huggingface.co/moeinference/* and start chat
zmoe run qwen3.6-35b
zmoe run olmoe

# Run Qwen3.6-35B in exact 4-bit Nested 2+2 mode (Profile N, ~6-8 GiB less VRAM than full 4-bit)
zmoe run qwen3.6-35b --profile N

# Serve OpenAI-compatible /v1 HTTP + built-in Web Console (http://127.0.0.1:8000) and live TUI
zmoe run qwen3.6-35b --serve --port 8000
zmoe top --url http://127.0.0.1:8000

# Verify environment, inspect tier plan, list models, or run reproducible benchmark suites
zmoe doctor
zmoe list
zmoe plan ~/.cache/zeromoe/models/qwen3.6-35b-a3b.zmoe --vram-budget-gb 13.5
./scripts/reproduce_benchmarks.sh
```

## Trade-offs and architectural scope

- Single-stream local/edge serving (`batch=1`): `zmoe serve` serializes concurrent HTTP requests behind an async lock so single-session coding agents (`Claude Code`, `Codex`, `OpenCode`, `zmoe mcp`) get deterministic whole-model `CUDAGraph` latency and zero KV eviction thrash. High-concurrency datacenter batching (`batch=32..256`) belongs to `vLLM` or `SGLang` on multi-GPU nodes.
- Text and code only: multimodal vision/audio weights are skipped during `zmoe pull`, and `/v1/chat/completions` returns HTTP `400` on image/audio blocks.
- Lossless verification vs lossy budget overrides: default speculative verification (`--expert-budget 0`) preserves greedy equivalence to `1-tok` decoding on the loaded profile (`--deterministic` removes floating-point `atomic_add` jitter when two top logits tie within `<1e-3`). Passing `--expert-budget B` (`B > 0`) caps active experts per layer inside `CUDAGraph` for extra speed and is explicitly labeled `[lossy]`.

## Verification

```bash
cargo test --release
pytest tests/ -q
ruff check python/ tests/ benchmarks/ scripts/
```

## Prior art and references

ZeroMoE integrates ideas from published MoE systems research alongside new engineering (`Profile N` nested `2+2` bit-plane self-speculation on offloaded MoEs, shared-expert `y_shared` lookahead boost, tier-priced `ExpertTree` over `DFlash`, and zero-sync `CUDAGraph` cold-miss deduplication):

### Layer-to-layer router lookahead and MoE offloading

Artyom Eliseev and Denis Mazur, *Fast Inference of Mixture-of-Experts Language Models with Offloading* (`arXiv:2312.17238`, 2023); *AdapMoE* (ICCAD 2024); *HOBBIT* (`arXiv:2411.01433`, 2024); *Fate* (`arXiv:2502.12224`, 2025); Kamahori et al., *Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models* (ICLR 2025, `arXiv:2402.07033`); Alizadeh et al., *LLM in a Flash* (`arXiv:2312.11514`, 2023); *PowerInfer-2* (`arXiv:2406.06282`, 2024); *Strata: Expert Tiering on Unified Memory* (`arXiv:2612.15161`, 2026); and the `vLLM` persistent expert slot-map design (RFC `#38256` / PR `#37190`).

### Activation-frequency mixed precision and nested bit-planes

*QuantMoE-Bench* (`arXiv:2406.08155`, 2024); *MC-MoE* (ICLR 2025); *MxMoE* (ICML 2025); Park et al., *Any-Precision LLM* (ICML 2024, `arXiv:2402.10517`); *D2MoE* (MobiCom 2025); and *BitNest* (`arXiv:2610.02800`, 2026, dense nested bit-plane self-speculation).

### MoE-aware and hybrid-recurrent speculative decoding

*Cascade* (`arXiv:2506.20675`, 2025) and *MoESD* (NeurIPS 2025) on expert-union verification cost; *EcoSpec* (Jul 2026) and *SpecFit* (Oct 2026) on marginal expert-cost draft trees; *HybridSpec* (Nov 2026) on latency-curve draft truncation; *MoE-Spec* (`arXiv:2602.16052`, 2026) and Skliar et al. (2024) on expert budgeting and cache-biased routing; *DFlash* block-diffusion drafting and *FR-Spec* (`arXiv:2502.14856`, 2025); *Marconi* (MLSys 2025, `arXiv:2411.19379`) on hybrid SSM/Attention radix caching; and *Mamba in the Llama* (NeurIPS 2024), *STree* (NeurIPS 2025), *TreeWY* (2026), and *Twig* (Aug 2026) on exact recurrent/GDN speculative tree rollback.

### Open-source MoE engines

[vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp), [mlx-lm](https://github.com/ml-explore/mlx-lm), [JustVugg/colibri](https://github.com/JustVugg/colibri), [danveloper/flash-moe](https://github.com/danveloper/flash-moe), and [trymirai/uzu](https://github.com/trymirai/uzu).
