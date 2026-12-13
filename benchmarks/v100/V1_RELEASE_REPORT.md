# ZeroMoE v1.0.0 Verification and Benchmark Report

This report summarizes every verified benchmark, perplexity check, parity test, and checkpoint artifact backing the `ZeroMoE v1.0.0` release. All numbers below come directly from raw JSON files committed under [`benchmarks/v100/`](.) and consolidated in [`V1_RELEASE_BENCHMARKS.json`](V1_RELEASE_BENCHMARKS.json).

Two axes stay separate throughout this report. Quantization quality (`WikiText-2` perplexity and forward KLD relative to 4-bit `Profile L`) describes the model checkpoint profile (`L`, `N`, `M3`, `M`, `S`). Speculative fidelity (`prompts_matched / prompts_total` under `--deterministic`) measures whether speculative decoding matches `1-tok` greedy decoding on that same active profile.

## 1. Test and CI gates

- Rust core (`crates/zeromoe-rs`): `cargo test --release` passes `22/22` tests (streaming GGUF v3 parser/dequantizer, `F_NOCACHE`/`O_DIRECT` PLE clock table, `DirectArenaPrefetcher`, suffix automaton, and SLRU admission).
- Python and MLX suite: `pytest tests/ -q` passes `235/235` tests (`1` CUDA-only skip on macOS) and `ruff check python/ scripts/ tests/` reports `0` lint issues.
- CUDA GPU kernel gate on NVIDIA RTX 3090 (`sm_86`, 24 GB): `scripts/run_gpu_kernel_ci.py --strict-parity` exits `0` (`5/5` parity), and `pytest tests/test_dflash2_and_kflash.py tests/test_smem_monomoe.py tests/test_cuda_det_parity.py -q` passes `32/32` (`7` MLX-only skips on Linux).

## 2. NVIDIA RTX 3090 24 GB (`sm_86`, `936 GB/s` HBM, `24 GB/s` PCIe Gen4)

Raw artifacts: [`rtx3090_v1_head_to_head.json`](rtx3090_v1_head_to_head.json), [`rtx3090_v1_qwen4_coding_5prompt.json`](rtx3090_v1_qwen4_coding_5prompt.json), [`rtx3090_v1_olmoe_gguf_ingest.json`](rtx3090_v1_olmoe_gguf_ingest.json). Competitor baseline runs `llama-bench` (`llama.cpp` `adcc42b`, native `sm_86` CUDA build, `-ngl 99 -fa 1 -p 512 -n 128 -r 3`) on the exact same node.

### 2.1 OLMoE-1B-7B-0125-Instruct (`.zmoe v2` `2+1+1` vs `llama.cpp` `Q4_K_M`)

| Engine / Profile | Source | Peak VRAM (`MiB`) | `ctx=512` Decode (`tok/s`) | `ctx=4096` Decode (`tok/s`) | `pp512` (`tok/s`) | `WikiText-2` PPL | KLD vs `L` | Det. parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ZeroMoE Profile L` (4-bit) | `.zmoe v2` | `5355` | `591.65` | `539.93` | `4266` | `17.8799` | `0.00004` | `4/5` |
| `ZeroMoE Profile M3` (25% 4b + 75% 3b) | `.zmoe v2` | `4755` | `473.56` | `463.82` | `4247` | `18.3596` | `0.1625` | `5/5` |
| `ZeroMoE Profile M` (25% 4b + 75% 2.5b) | `.zmoe v2` | `4180` | `682.52` | `517.88` | `4386` | `24.4598` | `1.0703` | `5/5` |
| `ZeroMoE Profile S` (100% 2.5b) | `.zmoe v2` | `3846` | `878.06` | `544.70` | `4618` | `37.3529` | `1.4635` | `4/5` |
| `ZeroMoE GGUF -> .zmoe v2` (`Profile M3`) | `Q4_K_M.gguf` | `4755` | `388.20` | n/a | `4269` | `18.0082` | n/a | `5/5` |
| `llama.cpp` CUDA (`-ngl 99 -fa 1`) | `Q4_K_M.gguf` | `~4200` | `584.52` | n/a | `17941` | n/a | n/a | baseline |
| `llama.cpp` CUDA RAM-offload (`-ncmoe 8`) | `Q4_K_M.gguf` | n/a | `192.64` | n/a | `3902` | n/a | n/a | baseline |

Two details stand out here. On `Profile L`, ZeroMoE reaches `591.65 tok/s` at `ctx=512` and edges out `llama.cpp` (`584.52 tok/s`) on full 4-bit decode, though `llama.cpp` still leads by `4.2x` on dense `pp512` prompt prefill (`17941` vs `4266 tok/s`). On `Profile M3`, adding the 1-bit `experts_mid.bin` plane plus top-8 `FP16` outlier columns closes `92%` of the perplexity gap between 2.5-bit `Profile M` (`24.46`) and 4-bit `Profile L` (`17.88`), bringing `OLMoE` down to `18.36` PPL (and `18.01` PPL when streamed directly from `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` via the Rust GGUF ingester).

### 2.2 Qwen4-35B-A3B (`.zmoe v2` + `DFlash 2` vs `llama.cpp` `UD-Q4_K_M`)

| Engine / Profile | Peak VRAM (`GiB`) | 5-prompt coding (`weighted / peak`) | `zmoe bench` `ctx=512` (`tok/s`) | `zmoe bench` `ctx=4096` (`tok/s`) | `WikiText-2` PPL | KLD vs `L` |
|---|---:|---:|---:|---:|---:|---:|
| `ZeroMoE Profile M3` Full-GPU (`25%` 4b + `75%` 3b) | `19.12` | `93.44 / 114.52 tok/s` | `62.07` | `38.20` (`pf 2914`) | `6.9796` | `0.1661` |
| `ZeroMoE Profile M` Full-GPU (`25%` 4b + `75%` 2.5b) | `16.32` | `94.37 / 111.09 tok/s` | `81.13` | `192.75` (`pf 2938`) | `12.0409` | `1.0949` |
| `ZeroMoE 12 GB RAM-Offload` (`--vram-budget-gb 12`, `M3`) | `12.07` | `56.14 / 74.32 tok/s` | `32.74` | `33.64` | `6.9313` | `0.1900` |
| `llama.cpp` CUDA Full-GPU (`-ngl 99 -fa 1`) | `~22.5` | n/a | `129.63` (`tg128`) | n/a (`pp512 3138`) | n/a | baseline |
| `llama.cpp` CUDA RAM-Offload (`-ncmoe 16` / `-ncmoe 24`) | `~13` / `~10` | n/a | `86.85` / `71.68` | n/a | n/a | baseline |

Per-prompt `Qwen4-35B` coding results (`128` output tokens each, greedy `temperature=0`, untimed CUDAGraph and commit-graph warmup) in [`rtx3090_v1_qwen4_coding_5prompt.json`](rtx3090_v1_qwen4_coding_5prompt.json):

- `Profile M3` Full-GPU (`19.12 GiB` VRAM): `humaneval_lru` `114.52 tok/s` (`tpv=3.97`), `chat_math` `106.35 tok/s` (`tpv=3.97`), `rust_dijkstra` `100.24 tok/s` (`tpv=4.23`), `chat_lru` `83.34 tok/s` (`tpv=3.63`), `triton_rmsnorm` `72.34 tok/s` (`tpv=2.82`).
- `Profile M` Full-GPU (`16.32 GiB` VRAM): `chat_math` `111.09 tok/s` (`tpv=3.73`), `rust_dijkstra` `110.10 tok/s` (`tpv=4.54`), `humaneval_lru` `95.27 tok/s` (`tpv=3.85`), `chat_lru` `80.86 tok/s` (`tpv=3.34`), `triton_rmsnorm` `80.28 tok/s` (`tpv=3.17`).
- `12 GB RAM-Offload M3` (`12.07 GiB` VRAM): `rust_dijkstra` `74.32 tok/s` (`tpv=4.38`), `humaneval_lru` `74.01 tok/s` (`tpv=3.34`), `triton_rmsnorm` `62.05 tok/s` (`tpv=3.10`), `chat_lru` `46.02 tok/s` (`tpv=3.43`), `chat_math` `40.07 tok/s` (`tpv=3.17`).

What still needs work on CUDA `Qwen4-35B`:
1. `llama.cpp` native CUDA (`129.63 tok/s` Full-GPU, `86.85 tok/s` at `-ncmoe 16`) remains ahead of our current `Qwen4-35B` weighted coding speed (`93.44 tok/s` Full-GPU, `56.14 tok/s` at `12.07 GiB`), because our 40-layer `M=1` dense + 4-stream HC + PLE trunk takes `12.1 ms` (`M=8` takes `25.5 ms`) and `DFlash 2` adds `4.5 ms` per draft pass. On `Profile M3`, though, ZeroMoE keeps `PPL` at `6.98` while saving `3.5–10.5 GiB` of VRAM relative to a full 4-bit load.
2. On 40-layer 4-stream `Qwen4-35B`, `M>=4` Tensor-Core dense/MoE verification matches `1-tok` greedy output on `1/5` (`M3`) to `3/5` (`M` and `12 GB`) of 32-token probes under `--deterministic` because BF16 `tl.dot` accumulation breaks tight `<1e-3` argmax ties differently from FP32 `M=1` GEMV after ~20 layers. On 16-layer `OLMoE-1B-7B`, deterministic parity is `5/5` on `Profile M3`, `Profile M`, and `GGUF -> M3`.
3. In `zmoe bench`, `ctx=4096` run `0` triggers first-time capture of the `is_qsa_sparse` (`>2048` ctx) CUDAGraph bucket, which pulls the 3-run mean down (`20.96 -> 51.75 tok/s` between run 0 and run 1 on Full-GPU `M3`).

## 3. NVIDIA L4 24 GB (`sm_89`, `300 GB/s` HBM, `11.5 GB/s` PCIe): `Qwen3.6-35B-A3B` and `OLMoE`

Raw artifacts: [`quality_wikitext2_and_p4.json`](quality_wikitext2_and_p4.json), [`l4_profile_m_mix25_hbm.json`](l4_profile_m_mix25_hbm.json), [`l4_profile_n_nested_exact4b.json`](l4_profile_n_nested_exact4b.json), [`l4_profile_m_ram_offload_13.5gb.json`](l4_profile_m_ram_offload_13.5gb.json), [`l4_qwen36_llamacpp_gpu.json`](l4_qwen36_llamacpp_gpu.json), [`l4_qwen36_llamacpp_ram.json`](l4_qwen36_llamacpp_ram.json), [`l4_qwen36_vllm.json`](l4_qwen36_vllm.json), [`l4_olmoe_profile_n.json`](l4_olmoe_profile_n.json), [`l4_olmoe_vllm.json`](l4_olmoe_vllm.json).

- `Qwen3.6-35B-A3B` `Profile M` HBM (`14.06 GiB` VRAM with `8k` KV, `WikiText-2` 131K PPL `8.5753`): `131.41 tok/s` on `HumanEval` and `138.00 tok/s` on `Zeta-Edit`, compared to `70.06 tok/s` on `llama.cpp` Full-GPU (`19.60 GiB`) and `OOM` (`23.25 GiB`) on `vLLM 0.35.0` AWQ-4bit.
- `Qwen3.6-35B-A3B` `Profile N` (Nested `2+2` exact 4-bit, `16.64 GiB` VRAM, PPL `7.5138` vs `Profile L` `7.5119`, `+0.0019` delta): `77.66 tok/s` on `HumanEval` and `84.18 tok/s` on `Zeta-Edit`.
- `Qwen3.6-35B-A3B` `RAM-Offload` (`13.5 GiB` weight budget, `15.22 GiB` allocated): `107.76 tok/s` on `HumanEval` (`2.48x` faster than `llama.cpp -ncmoe 16` at `43.53 tok/s` and `15.7x` faster than `vLLM` `UVAOffloader` at `6.86 tok/s`).
- `OLMoE-1B-7B` `Profile N` (`BitPlane-Hi` self-speculation, `2.65 GiB` weight VRAM, PPL `11.7916`): `136.64 tok/s` (`114.32 tok/s` `1-tok`, `96.15%` draft acceptance) vs `101.73 tok/s` at `20.81 GiB` VRAM on `vLLM 0.35.0`.

## 4. Apple Silicon M5 24 GB (Metal + Zero-Copy NVMe SSD)

Raw artifacts: [`m5_v1_olmoe.json`](m5_v1_olmoe.json), [`m5_olmoe_mlx_lm.json`](m5_olmoe_mlx_lm.json), [`m5_olmoe_llamacpp.json`](m5_olmoe_llamacpp.json), [`m5_v1_qwen38_200b_default24g.json`](m5_v1_qwen38_200b_default24g.json), [`m5_v1_qwen38_200b_ssd.json`](m5_v1_qwen38_200b_ssd.json).

- `OLMoE-1B-7B` (`ctx=512`, `3` runs): `249.14 tok/s` on `Profile L` (`4595 MiB` peak Metal, `4/5` parity) and `255.97 tok/s` on `Profile M` (`3475 MiB` peak Metal, `5/5` parity), which is `2.58x–2.65x` faster than `mlx-lm` 4-bit (`96.73 tok/s`) and `2.90x–2.98x` faster than `llama.cpp` Metal `Q4_K_M` (`85.97 tok/s`).
- `Qwen3.8-Flash-Next ~200B` (`48L x 512E`, `Profile S` `2.50 b/w` `Hi-only`, `ctx=256`): `8.79 tok/s` in default 24 GB mode (`4305 MiB` peak CPU RSS, `9371 MiB` Metal arena, `PPL 3.2037`, `4/5` parity) and `6.51 tok/s` under forced `--cold-ssd` (`6941 MiB` Metal arena, `0` swap), vs `1.18 tok/s` (`16.6 GiB` RSS) reported by `JustVugg/colibri`.

## 5. Published `.zmoe v2` Checkpoints on Hugging Face

- [`moeinference/OLMoE-1B-7B-zmoe`](https://huggingface.co/moeinference/OLMoE-1B-7B-zmoe): calibrated `.zmoe v2` (`2+1+1` planes + top-8 `FP16` outliers + Zipf permutation).
- [`moeinference/Qwen4-35B-A3B-zmoe`](https://huggingface.co/moeinference/Qwen4-35B-A3B-zmoe): calibrated `.zmoe v2` (`2+1+1` planes + top-8 `FP16` outliers + `PLE` + `NativeMTP` + INT4-packed `incoai/Qwen4-35B-A3B-DFlash2`).
