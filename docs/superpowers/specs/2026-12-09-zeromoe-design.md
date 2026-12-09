# ZeroMoE (`zeromoe` / `zmoe`) — Architecture Design & Implementation Plan

## Goal Description

**ZeroMoE** (`github.com/Isk4R1oT/zeromoe`, PyPI `zeromoe`, CLI `zmoe`) is a standalone, ~3,800-LOC hierarchical Mixture-of-Experts inference engine built on a **hybrid `Rust` Systems Data-Plane (`PyO3`/`maturin`, ~950 LOC) + Composable OOP `Python` GPU Graph (~2,850 LOC) driving custom `CUDA Triton` Tensor-Core kernels and `Apple Silicon Metal` SIMD shaders** (`0` dependency on `vLLM` or legacy packages).

It is engineered around **two primary outcomes**:
1. **Outperforming `JustVugg/colibri` (`55.6K ★`) by `10×–35×` on 2026 SSD-streamed MoE giants** — specifically **`Qwen/Qwen3.8-Flash-Next-FP8` (`176B`: `125B` model + `51B` PLE, `48` layers, `512` experts `top-10`)** — under the exact same `16.6 GiB` RSS / 24 GB memory budget where `Colibrì` stalls at **`1.09–1.18 tok/s`** (`140 s` per 128 tokens, `96 s` spent in synchronous `4.7 MiB` `FP8` disk reads and `9.2 GiB` consumed by an unquantized `BF16` dense trunk).
2. **Delivering `120–200+ tok/s` interactive coding-agent throughput on single 24 GB GPUs (RTX 4090 / L4) and 24 GB Apple Silicon Macs (M4 / M5)** for **`Qwen/Qwen4-35B-A3B` (`55B` with `20B` PLE, `256E top-8`)** and **`Qwen/Qwen3.6-35B-A3B` (`35B`, `256E top-8`)**, with `<10 ms` multi-turn prefix reuse across 30-step coding-agent tool loops (`OpenCode`, `Claude Code`, `Codex`, `Aider`) and **zero commodity bloat** (`0` per-family regex parsers for `tool_call` or `<think>`).

### The Five "Zero" Engineering Pillars
- **Zero-Bloat Hybrid Stack (`Rust` + `Triton` + `Metal`):** All GIL-sensitive, I/O-heavy, and latency-critical CPU subsystems (lock-free `O_DIRECT`/`F_NOCACHE` NVMe pool, `NEON`/`AVX2` SIMD `2+2` bit-plane packing & splicing, $O(1)$ incremental Suffix-Automaton, `51B`/`20B` PLE `memmap2` hashed gather, and 64-token Radix + `Online-LFU` index) live in safe, zero-GC **Rust (`crates/zeromoe-rs`)**. The accelerator graph lives in clean composable OOP Python (`SequenceMixer`, `TieredMoELayer`, `AuxMemory`, `SpeculativeDrafter`) executed inside `FULL CUDA Graph` / `mx.compile`.
- **Zero-Duplicate Bit-Planes (`.zmoe` Progressive `2+2` Slab):** Every 4-bit expert weight (`group_size = 64`) is factored once on disk into two 4KB-page-aligned 2-bit planes (`Hi-2bit` MSB + `Lo-2bit` LSB). Cold SSD/UVA hits stream **only `Hi-2bit` (`0.74 MiB` vs `Colibrì`'s `4.70 MiB` `FP8` on `Qwen3.8-Flash-Next` — `6.35×` smaller per miss)** using an unbiased register midpoint formula requiring **zero extra scale/zero metadata**. When `Online-LFU` promotes an expert into Hot VRAM, Rust's background SIMD worker reads `Lo-2bit` and splices `(Hi << 2) | Lo` into exact `4-bit` at `>20 GB/s` with `0%` disk duplication.
- **Zero-Permutation Verification:** Speculative windows (`B_active * M <= 16`) skip token sorting, tile padding, and scatter/gather (`moe_align_block_size`). A 1-CTA bitmask builder packs a 16-bit `tok_mask[u]` per unique active expert so each unique expert is read **strictly once** and multiplied across all hitting tokens in one `[16, 64] × [64, 64]` `tl.dot` Tensor-Core call (CUDA) or inline `simd_sum` Quad-Leader dispatch (Metal).
- **Zero-Replay Hybrid State Tree:** 64-token block-aligned Radix Prefix Cache indexed in Rust that jointly snapshots KV pages (or `Qwen4`/`Qwen3.8` QSA 4-token pooled index blocks + 2 FP16 KV heads), recurrent `GatedDeltaNet` `[H, D_k, D_v]` matrices + 2-tap conv states, and `Online-LFU` hot-expert hints. Multi-turn agent edits or parallel subagent branches fork/rollback in $O(1)$ (`Colibrì` holds only 1 linear prefix slot and resets on any mismatch).
- **Zero-Sync Dual-Mode Graph Execution:**
  - **Mode A (`Zero-SSD`, `Tier 2 == 0`):** When all experts fit across `Tier 0 Hot 4-bit VRAM + Tier 1 Warm 2-bit Pinned UVA / Unified RAM` (which holds for `35B` models on 24 GB machines, and even for `Qwen3.8-Flash-Next` `176B` when `VRAM + Host RAM >= 22 GiB`!), the entire 40–48 layer verify step executes as **one uninterrupted whole-model `FULL CUDA Graph` / `mx.compile`** (`0` host syncs).
  - **Mode B (`Active NVMe SSD Streaming`, `Tier 2 > 0`):** When total `VRAM + Host RAM` is below the `Hi-2bit` expert footprint (or capped via `--memory-budget-gb 16.6` for apples-to-apples cold SSD benchmarks against `Colibrì`), execution switches automatically to **per-layer compiled/graphed segments (`LayerGraph[l]`)** overlapped with `l → l+1` `RMSNorm` router lookahead + on-demand Rust `NvmeSlabReader` batch staging, guaranteeing **100% lossless greedy parity** in default & `--strict-int4` modes while amortizing every SSD read across `M = 8..12` speculative tokens.

---

## User Review Required

> [!IMPORTANT]
> **Locked Product & Architectural Decisions (from `/grill-me`):**
> 1. **Repo / Package / Build Stack:** Standalone monorepo `/Users/igor/Projects/zeromoe` (`github.com/Isk4R1oT/zeromoe`), PyPI package `zeromoe` built via **`maturin` (`PyO3` Rust crate `zeromoe-rs` → `zeromoe._rs` + Python package `zeromoe`)**, CLI `zmoe` / `zeromoe`.
> 2. **Progressive `2+2` Bit-Plane `.zmoe` Container + Auto-Guarded Precision Policy:** Default policy uses `4-bit` (`Hi+Lo`) for resident Hot experts and `2-bit` (`Hi-only` unbiased midpoint) for Cold UVA/SSD experts whenever `zmoe bench --verify-ppl` confirms `ΔPPL <= 0.05` (auto-falling back to `4-bit` cold on small `<128`-expert models). `--strict-int4` runs 100% `4-bit` (`Hi+Lo`) across all tiers for 1:1 pure-INT4 benchmark rows alongside `Colibrì`, always reporting `PPL` / coding accuracy next to `tok/s`.
> 3. **2026 Flagship Benchmark Lineup (`v0.1.0`):**
>    - **Track 1 (Coding Agents, `120–200+ tok/s`):** `Qwen/Qwen4-35B-A3B` (`35B + 20B PLE`, `256E top-8`) and `Qwen/Qwen3.6-35B-A3B` (`35B`, `256E top-8`).
>    - **Track 2 (Cold NVMe SSD Giant vs `JustVugg/colibri`):** `Qwen/Qwen3.8-Flash-Next-FP8` (`125B + 51B PLE = 176B`, `48` layers, `512E top-10`).
> 4. **Full Speculation & Cache Stack in `v0.1.0`:** Cascaded Rust `TokenSuffixAutomaton` (`<5 µs`, `0` VRAM) → `Native MTP` (plus `DFlash2` support such as `RadixArk/Qwen4-35B-A3B-Dflash2`) + 64-token Hybrid `Radix KV/QSA + GatedDeltaNet` Checkpoint Tree.

> [!NOTE]
> **5 Engineering Calls Resolved During Independent Systems Builder Review (override if desired):**
> 1. **Dual-Mode Graph Runner (`Mode A` Whole-Model Graph vs `Mode B` Per-Layer Graph + NVMe Lookahead):** Resolves how `FULL CUDA Graph` / `mx.compile` coexists with on-demand `Tier 2` POSIX `pread` without dropping uncached experts or breaking 100% greedy parity.
> 2. **16-Slot Kernel Invariant (`B_active * M <= 16`):** Single-agent coding turns run `B=1, M=12..16` full speculative verification. Concurrent `/v1` subagent requests either serialize behind `<0.5 ms` `HybridStateCache` radix switches at `150+ tok/s` or micro-batch dynamically within `B_active * M <= 16` (`B=2, M=8` .. `B=16, M=1`), keeping `raw_http.py` at `~150 LOC` and reusing the 16-bit `tok_mask[u]` Tensor-Core/Metal kernels without ragged scheduler bloat.
> 3. **`v0.1.0` Mixer Scope (`GatedDeltaNet` + `QSA` + `StandardGQA`; `MLA` Deferred to `v0.2.0`):** `v0.1.0` ships production dual-backend (CUDA + MLX) implementations of `GatedDeltaNetMixer`, `QwenSparseAttentionMixer` (`QSA`), and `StandardGQAMixer` — covering 100% of `Qwen4`, `Qwen3.8-Flash-Next`, `Qwen3.6`, `Qwen3-Coder-30B`, `MiMo-V2.6`, and `OLMoE` within the `~3,800 LOC` ceiling. `MLAAttentionMixer` (`DeepSeek-V3/V4`, `GLM-5.2/5.3`) plugs into the `SequenceMixer` ABC in `v0.2.0`.
> 4. **Text/Code-Only in `v0.1.0` (`visual.*` & `audio.*` Skipped on Download):** `zmoe pull` skips downloading/packing `visual.*` and `audio_tokenizer.*` shards (saving `2–8 GiB` per model; 100% tensor-coverage verification applies strictly to all language-model + MoE + PLE + MTP tensors). On text tokens, 3D `mrope` passes identical `(pos, pos, pos)` coordinates across sections, reducing algebraically to 1D RoPE; `/v1/chat/completions` returns HTTP `400` on image payloads.
> 5. **Strict `--memory-budget-gb` Cap & Shard-Delete Streaming Converter for `142 GiB` Local SSD:**
>    - `zmoe pull` downloads one source shard (`~4.5 GB`), packs it into `.zmoe`, and deletes the temporary shard immediately so `Qwen3.8-Flash-Next` (`176B` → `~85 GiB` `.zmoe` including `51B` PLE) converts cleanly inside the Mac M5's `142 GiB` free SSD (`ENOSPC`-safe).
>    - Because raw `Qwen3.8-Flash-Next-FP8` (`173 GiB`) exceeds `142 GiB`, live side-by-side `Colibrì` vs `ZeroMoE` binaries run on the M5 internal SSD for `Qwen4-35B-A3B` (`37 GB`) and `Qwen3.6-35B-A3B` (including forced cold SSD streaming via `--memory-budget-gb 10`), while `Qwen3.8-Flash-Next` (`176B`) runs live in `ZeroMoE` on M5 under `--memory-budget-gb 16.6` `F_NOCACHE` against `Colibrì`'s `docs/qwen38.md` `16.6 GiB` `datapoint.py` baseline (and live head-to-head against compiled `Colibrì` on a high-disk cloud GPU volume).

---

## System Architecture & First-Principles Physics

```mermaid
flowchart TD
    Client["Coding Agents (OpenCode / Claude Code MCP / Aider / LiteLLM)"] --> Wire["Thin Raw Wire (~150 LOC /v1 Passthrough + 65 LOC MCP stdio)"]
    Wire --> Loop["ZeroMoE Step Coordinator (B_active * M <= 16)"]

    subgraph RustCore["Rust Systems Data-Plane (crates/zeromoe-rs via PyO3/maturin, 0 GIL)"]
        SA["Incremental Suffix-Automaton (<5 us query over 128K repo tokens)"]
        RadixIdx["64-Tok Radix Index + Decaying Online-LFU Tracker"]
        PLE["51B / 20B PLE N-Gram memmap2 Hashed Batch Gather (<20 us)"]
        SIMD["NEON / AVX2 2+2 Bit-Plane Packer & (Hi<<2 | Lo) Merger (>20 GB/s)"]
        NVMe["Lock-Free ThreadPool NVMe Reader (Linux O_DIRECT / macOS F_NOCACHE + F_RDADVISE)"]
        SIMD --> NVMe
    end

    subgraph GPUGraph["Dual-Mode Execution Graph (Mode A: Whole-Model Graph | Mode B: Per-Layer Graph + l->l+1 Lookahead)"]
        MTP["Native MTP Head / DFlash2 Drafter (FR-Vocab + Staircase Gate)"]
        Mixers["SequenceMixers (GatedDeltaNet Ring-Buffer + QSA Top-512 + StandardGQA)"]
        T0["Tier 0: Hot 4-bit (Hi+Lo) in GPU HBM / Metal Wired RAM"]
        T1["Tier 1: Warm 2-bit (Hi-only) + SSD Stage Ring in 128B-Coalesced UVA RAM"]
        Verify["Zero-Permutation Bitmask-Coalesced Verifier (CUDA tl.dot / Metal Quad-Leader)"]
        T0 --> Verify
        T1 --> Verify
    end

    Loop --> SA
    Loop --> RadixIdx
    Loop --> PLE
    SA -->|"Top-up if < K draft tokens"| MTP
    Mixers -->|"Mode B: l->l+1 Lookahead + Exact Miss IDs"| NVMe
    NVMe -->|"Zero-copy 4KB-aligned staging"| T1
    RadixIdx -->|"Background Lo-2bit Hot Promotion"| SIMD
    SIMD -->|"In-place slot upgrade"| T0
    Loop --> Mixers
    Mixers --> Verify
```

### Mathematical Specification of `.zmoe` Progressive `2+2` Bit-Planes

For each contiguous weight group $\mathbf{w} \in \mathbb{R}^{64}$ (`G = 64`):
1. **Single 4-Bit Quantization Pass (at `.zmoe` build time; dequantizes block-`FP8` `weight_scale_inv` or `BF16` inputs to `FP32` first):**
   $$z = \min(\mathbf{w}), \quad s_4 = \max\left(\frac{\max(\mathbf{w}) - z}{15}, 10^{-6}\right), \quad q_4 = \text{clamp}\left(\left\lfloor \frac{\mathbf{w} - z}{s_4} + 0.5 \right\rfloor, 0, 15\right) \in \{0,\dots,15\}^{64}$$
2. **Lossless `2+2` Bit-Plane Split (`0` Duplicate Scales or Zeros):**
   $$q_{\text{hi}} = (q_4 \gg 2) \in \{0, 1, 2, 3\}^{64}, \qquad q_{\text{lo}} = (q_4 \ \& \ 3) \in \{0, 1, 2, 3\}^{64}$$
   - `experts_hi.bin` (`4096 B`-aligned per expert record): packs `w13_q_hi` and `w2_q_hi` (`16` weights per `uint32` little-endian word) followed by `fp16` `(s4, z)` pairs (`2.50 bits/weight` total).
   - `experts_lo.bin` (`4096 B`-aligned per expert record): packs `w13_q_lo` and `w2_q_lo` (`16` weights per `uint32`, `2.00 bits/weight`, zero metadata).
3. **Cold `2-bit` Register Reconstruction (`experts_hi.bin` Only — Unbiased Midpoint):**
   Since $q_4 = 4 q_{\text{hi}} + q_{\text{lo}}$ with $\mathbb{E}[q_{\text{lo}}] = 1.5$ over $\{0, 1, 2, 3\}$:
   $$\hat{\mathbf{w}}_{\text{cold}} = (z + 1.5 s_4) + (4 s_4) q_{\text{hi}}$$
   Evaluated in 1 FMA inside Triton/Metal registers directly from $(s_4, z)$ with zero statistical bias and zero extra memory reads.
4. **Live Hot `4-bit` Promotion (`experts_hi.bin` + `experts_lo.bin`):**
   When `Online-LFU` promotes expert $(l, e)$ into Tier 0, Rust reads `experts_lo.bin` once in the background and SIMD-interleaves `q4 = (q_hi << 2) | q_lo` (`8` weights per `uint32` nibble-packed):
   $$\hat{\mathbf{w}}_{\text{hot}} = z + s_4 q_4 \quad (\text{100\% bit-identical to standalone INT4 } G=64)$$

### Byte-Level Physics on `Qwen3.8-Flash-Next` (`176B`, Capped at `16.6 GiB` RSS via `--memory-budget-gb 16.6`)

| Metric (`48` layers, `512` experts `top-10`, `51B` PLE) | `JustVugg/colibri` (`docs/qwen38.md`) | `ZeroMoE` (`Rust + Progressive 2+2 + Spec`) | Gain |
| :--- | :---: | :---: | :---: |
| Dense Trunk + Shared Experts | `9.2 GiB` (`BF16`) | `2.7 GiB` (`4-bit G=64` + `BF16` norms/gates) | **`3.4×` smaller (`+6.5 GiB` freed for cache)** |
| `51B` PLE N-Gram Table in RAM | `0 GiB` (`16 × 160 B` sync reads/tok) | `0 GiB` (Rust `memmap2` batch gather across `M` draft tok) | `0 GiB` RAM/VRAM |
| Cached Routed Experts per Layer (`16.6 GiB` RSS) | `32 / 512` (`53.8%` hit rate) | `64 Hot (4b) + 150 Warm (2b) = 214 / 512` (`~87%` hit rate) | **`6.7×` larger expert working set** |
| NVMe Payload per Cold Expert Miss | `4.70 MiB` (`FP8`) | `0.74 MiB` (`Hi-2bit` + `G=64` `fp16` `(s4, z)`) | **`6.35×` smaller per disk read** |
| Speculative Token Amortization per Sweep | `1.0 tok/sweep` (`M=1` sync) | `~3.4 tok/sweep` (`SuffixAutomaton + Native MTP`) | **`3.4×` fewer sweeps/token** |
| **Net NVMe SSD Traffic per Generated Token** | **`~1,040 MiB / tok` (`1.09 tok/s`)** | **`~14–24 MiB / tok` (`25–55+ tok/s` target)** | **`~43×–74×` less disk I/O per token** |

---

## Proposed Changes

All new files will be created inside `/Users/igor/Projects/zeromoe` (`0` changes to existing repositories).

### Component 1: Hybrid `maturin` Build & Rust Systems Core (`crates/zeromoe-rs`)

#### [NEW] `pyproject.toml` & `Cargo.toml`
- `build-system`: `maturin >= 1.7,<2.0` compiling Rust crate `crates/zeromoe-rs` into `zeromoe._rs` (`cdylib`, `pyo3` `abi3-py311`, `rayon`, `memmap2`, `parking_lot`, `libc`) alongside `python/zeromoe`.
- Console entrypoints: `zmoe = "zeromoe.cli:main"` and `zeromoe = "zeromoe.cli:main"`.

#### [NEW] `crates/zeromoe-rs/src/lib.rs` & `crates/zeromoe-rs/src/bitplane_simd.rs`
- `pack_2plus2_g64_f32`: parallel `rayon` + SIMD (`aarch64` NEON / `x86_64` AVX2 + portable fallback) packer taking `[E, Out, In]` float weights and emitting 4KB-aligned `hi_bytes` (`q_hi` + `fp16` `s4, z`) and `lo_bytes` (`q_lo`).
- `merge_hi_lo_to_int4`: `>20 GB/s` zero-GIL SIMD merger reconstructing nibble-packed `uint32` `INT4` from `(hi_plane, lo_plane)` during background hot-expert promotion.

#### [NEW] `crates/zeromoe-rs/src/nvme_pool.rs`
- `NvmeSlabReader`: pre-allocates a 4KB-aligned staging arena (`std::alloc::Layout::from_size_align(..., 4096)`, page-locked via `cudaHostRegister` when CUDA is active), opens `experts_hi.bin` and `experts_lo.bin` with `O_DIRECT` (Linux) or `F_NOCACHE` + `F_RDADVISE` (macOS), and executes deduplicated batch `(layer, expert_id)` `pread` calls across an 8–16 thread lock-free worker pool outside the Python GIL.

#### [NEW] `crates/zeromoe-rs/src/suffix_automaton.rs`
- `TokenSuffixAutomaton`: $O(1)$ amortized state extension per `u32` token, supporting `extend_tokens(&[u32])`, `rollback(len)`, and `draft_continuation(tail: &[u32], max_k: usize, min_match: usize) -> Vec<u32>` in `< 5 µs` over 128K-token coding sessions.

#### [NEW] `crates/zeromoe-rs/src/ple_mmap.rs` & `crates/zeromoe-rs/src/lfu_radix.rs`
- `PleMmapTable`: zero-VRAM `memmap2::Mmap` reader (`MADV_RANDOM`) computing bigram/trigram hashes and gathering `16 × 160 B` FP8/BF16 rows across `[M]` candidate tokens in parallel (`< 20 µs`).
- `OnlineLfuTracker` & `HybridRadixIndex`: decaying LFU counter emitting `(promote_list, evict_list)` diffs in `< 10 µs`, paired with a 64-token block-aligned Radix Tree returning `(matched_blocks, snapshot_id, prefix_len)`.

---

### Component 2: Streaming Slab Converter, Hardware Budget Planner & 3-Tier Expert Pool

#### [NEW] `python/zeromoe/hw_profile.py` & `python/zeromoe/slab_format.py`
- `probe_hardware(memory_budget_gb: float | None = None)`: detects CUDA (`VRAM`, `PCIe H2D GB/s`) or Apple Silicon (`Unified RAM`, `Metal` wired cap), enforces optional `--memory-budget-gb` across total `VRAM + Host UVA/Cache RSS`, runs a `150 ms` Rust `NvmeSlabReader` bandwidth probe, and selects **Mode A** (`Tier 2 == 0`, whole-model graph) vs **Mode B** (`Tier 2 > 0`, per-layer graph + async NVMe lookahead).
- `build_zmoe_slab()`: shard-by-shard streaming HuggingFace converter (supports `BF16/FP16` and block-`FP8` `weight_scale_inv` checkpoints, skips `visual.*`/`audio_tokenizer.*`, deletes each temporary downloaded shard immediately after packing so `176B` converts within `<90 GiB` peak SSD, resumes on interrupt, and asserts 100% coverage of all language/MoE/PLE/MTP tensors).

#### [NEW] `python/zeromoe/runtime/expert_pool.py`
- `TieredExpertPool`: manages fixed-address `Tier 0` (`Hot 4-bit`), `Tier 1` (`Warm 2-bit` Pinned UVA / Unified RAM), `ssd_stage_ring` (`2-bit` 4KB-aligned arena), and `tier_map[L, E]` (`int32` device table updated in-place in `< 9 µs` with `0` graph recaptures).
- Implements `policy in {"auto", "strict-int4", "turbo"}` (where `turbo` applies `SpecMoE` Post-TopK SSD Tail Budgeting to skip single-token `Tier 2` SSD misses below `tau_ssd = 0.025`).

---

### Component 3: Fused Zero-Permutation Kernels (`CUDA Triton` + `Apple Metal`)

#### [NEW] `python/zeromoe/kernels/cuda_triton_moe.py`
- 1-CTA `_build_expert_bitmask_tier_kernel` partitioning unique active experts across `B_active * M <= 16` tokens into `Hot-4bit` (`tok_mask_hot[u]`) and `Cold-2bit UVA/Stage` (`tok_mask_uva[u]`).
- 2-stream `HotColdOverlapRunner` (`FULL CUDA Graph`-capturable in both Mode A and Mode B):
  - **Stream 0 (`Hot 4-bit HBM`):** Zero-Permutation `[16, 64] × [64, 64]` FP16 Tensor-Core `tl.dot` SwiGLU + `w2` reduction (`deterministic: bool = False` option for bit-exact batch invariance).
  - **Stream 1 (`Cold 2-bit Pinned UVA / SSD Stage`):** 128-byte PCIe-TLP-coalesced (`GSTEP = 4`, `G = 64`) unique-expert reader reconstructing `(z + 1.5*s4) + (4*s4)*q_hi` in registers, reading each unique cold expert once across all `M` tokens.

#### [NEW] `python/zeromoe/kernels/apple_metal_moe.py`
- Zero-atomic `mlx.core.fast.metal_kernel` shaders (`<28` float registers/lane):
  - `zmoe_inline_quad_w13_swiglu_2plus2_gs64`: 12-cycle `simd_sum` quad-leader coalescing dispatching `4-bit` (`Hi+Lo` resident slots) and `2-bit` (`Hi` midpoint Warm/SSD-staged slots) in a single 2-launch pass with `_PARAMS_CACHE`.
  - `zmoe_fused_w2_reduce_4ch_2plus2_gs64`: 4-row-per-SIMD `top_k` output reduction.

---

### Component 4: Universal Composable OOP Block Graph & Model Specs

#### [NEW] `python/zeromoe/blocks/mixers.py`, `python/zeromoe/blocks/moe_layer.py` & `python/zeromoe/blocks/aux_memory.py`
- `SequenceMixer` ABC (`forward`, `snapshot_state`, `restore_state`) implemented for both CUDA and MLX in `v0.1.0` by:
  - `GatedDeltaNetMixer` (fused projections + zero-alloc 2-tap dynamic conv + $O(1)$ ring-buffer recurrent matrix rollback for `Qwen3.5/3.6`, `Qwen3.8-Flash-Next`, `Qwen4`).
  - `QwenSparseAttentionMixer` (2 FP16 KV heads + 4-token block-pooled 128-d indexer top-512 selection + causal tail for `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`).
  - `StandardGQAMixer` (`Qwen3-MoE`, `Qwen3-Coder-30B-A3B`, `MiMo-V2.6` sliding/full GQA, `OLMoE`).
- `TieredMoELayer`: universal router (`softmax` / `sigmoid` + group-limited top-k) + resident `SharedExpert` + optional 4-branch `HyperConnection` gated residual (`Qwen3.8`).
- `PLEEngramLayer`: wraps Rust `PleMmapTable` + scalar PLE scale.

#### [NEW] `python/zeromoe/models/registry.py` & `python/zeromoe/models/specs.py`
- Declarative ~40-line `ModelAdapterSpec` definitions auto-assembling `HybridMoEModel` from `config.json` (`qwen4_moe`, `qwen3_8_moe`, `qwen3_next` [3.5/3.6], `qwen3_moe`, `mimo_moe`, `olmoe`), with a clean `SequenceMixer` extension point for `MLAAttentionMixer` (`DeepSeek-V4` / `GLM-5.3`) in `v0.2.0`.

---

### Component 5: Hybrid State Cache, Cascaded Speculator & Thin Wire (`CLI` / `/v1` / `MCP`)

#### [NEW] `python/zeromoe/cache/hybrid_state.py` & `python/zeromoe/speculate/cascade_engine.py`
- `HybridStateCache`: pairs Rust `HybridRadixIndex` with paged device KV/QSA slabs and fixed-size `GatedDeltaNet` matrix snapshots at 64-token boundaries (`< 0.5 ms` multi-turn agent prefix restore).
- `CascadedSpecEngine`: queries Rust `TokenSuffixAutomaton` (`< 5 µs`) → tops up via `NativeMTPRunner` (checkpoint's built-in MTP layer + `FR-Vocab 49K` + `StaircaseConfidenceGate`) or `DFlash2Runner` (`RadixArk/Qwen4-35B-A3B-Dflash2` / `Qwen3.6-DFlash`), issues async Rust `PleMmapTable` gather, runs Mode A or Mode B Bitmask-Coalesced verification, and commits accepted tokens with $O(1)$ ring-buffer rollback.

#### [NEW] `python/zeromoe/serve/raw_http.py`, `python/zeromoe/serve/mcp_stdio.py` & `python/zeromoe/cli.py`
- `raw_http.py` (~150 LOC): `/v1/completions` and `chat_template.jinja`-passthrough `/v1/chat/completions` (`0` regex parsers; rejects image blocks cleanly in `v0.1.0`) + optional 25-line logit-bitmask hook + `/health` telemetry.
- `mcp_stdio.py` (~65 LOC): `zmoe mcp` JSON-RPC 2.0 `stdio` tools (`zeromoe_complete`, `zeromoe_edit_file_fast`, `zeromoe_status`) for `Claude Code` / `Codex`.
- `cli.py`: `zmoe plan`, `zmoe pull`, `zmoe chat`, `zmoe serve`, `zmoe mcp`, and `zmoe bench` (with `--memory-budget-gb`, `--cold-ssd`, `--strict-int4`, `--turbo`, `--verify-ppl`).

---

## Verification Plan

### 1. Automated Rust + Python + GPU Test Suite
```bash
cd /Users/igor/Projects/zeromoe
cargo test --manifest-path Cargo.toml
maturin develop --release
ruff check python/ tests/ benchmarks/
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v tests/
```
- `cargo test`: verifies SIMD `2+2` bit-plane roundtrip (`(hi << 2) | lo == q4`), unbiased `2-bit` midpoint error bounds, 16-thread `NvmeSlabReader` `F_NOCACHE`/`O_DIRECT` byte accuracy, `TokenSuffixAutomaton` 128K-token extension/rollback, and `PleMmapTable` hashing.
- `pytest tests/`: verifies CUDA Triton (`tl.dot` + `128B` UVA + `FULL CUDA Graph` + `deterministic=True`) and Apple Metal (`inline_quad` 2+2) numerical parity (`max_abs_err < 2e-2`), Mode A & Mode B equivalence, live `2-bit -> 4-bit` LFU promotion without graph recapture, and **100% greedy token-for-token parity** of `CascadedSpecEngine` + 64-token `HybridStateCache` branching against 1-token autoregressive decode.

### 2. Quality & Head-to-Head Benchmark Protocol vs `JustVugg/colibri`
1. **Quality Gate (`zmoe bench --verify-ppl`):** Measures `WikiText-2` (`ctx=1024`) perplexity and 10-task executable Python `pass@1` across `--strict-int4`, default `progressive 2+2`, and `--turbo`, printing quality next to every `tok/s` row.
2. **Track 1 — Coding Agent Throughput (`Qwen4-35B-A3B` & `Qwen3.6-35B-A3B` on 24 GB Mac M5 & 24 GB NVIDIA L4):** Compile `JustVugg/colibri` locally and benchmark single-turn coding, file refactoring (`Suffix-Automaton + MTP`), forced cold-SSD (`--memory-budget-gb 10`), and 10-turn multi-step agent loop (`Hybrid Radix + GatedDeltaNet` TTFT & `tok/s`) against `Colibrì`, `mlx-lm`, and `llama.cpp`.
3. **Track 2 — Cold NVMe SSD `176B` Giant Showdown (`Qwen/Qwen3.8-Flash-Next-FP8` [`125B + 51B PLE`, `512E top-10`] under `--memory-budget-gb 16.6`):** Stream-convert into `~85 GiB` `.zmoe` (deleting temporary FP8 shards per step to fit inside the M5's `142 GiB` free SSD) and execute the exact 3-phase `Colibrì` `datapoint.py` protocol (`cold` with `F_NOCACHE`/`O_DIRECT`, `warm-identical`, and `4 rotating prompts`, 128 tokens) on Mac M5 and Colab GPU (including live compiled `Colibrì` side-by-side where disk >= 260 GiB).

### Manual Verification
- Run `zmoe serve Qwen/Qwen4-35B-A3B` and `zmoe mcp Qwen/Qwen4-35B-A3B` locally on the MacBook M5 and trigger a live multi-turn code edit from `OpenCode` / `Claude Code`.
