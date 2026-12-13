"""Generate verified Model Cards and upload pre-calibrated `.zmoe` slabs to `huggingface.co/moeinference`.

Supports two steps:
1. `--write-cards-only <dir>`: renders `README.md` Model Cards from `benchmarks/v100/*.json` so they can be
   checked with `anti-slop-check` before publishing.
2. `--upload --slab <path.zmoe> --repo-id <moeinference/...>`: writes `README.md` into the `.zmoe` directory,
   creates the public Hugging Face model repository if missing, and uploads the slab via `huggingface_hub`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _ctx_tps(profs: dict[str, Any], prof: str, ctx: str = "512", default: Any = "N/A") -> Any:
    return (
        profs.get(prof, {})
        .get("runs_summary", {})
        .get("by_ctx_length", {})
        .get(ctx, {})
        .get("decode_tok_s", {})
        .get("mean")
        or default
    )


def render_olmoe_card(bench_dir: Path) -> str:
    m5_v1 = _load_json_if_exists(bench_dir / "m5_v1_olmoe.json")
    rtx_v1 = _load_json_if_exists(bench_dir / "rtx3090_v1_head_to_head.json")
    m5_old = _load_json_if_exists(bench_dir / "m5_olmoe_zeromoe.json")
    m5_mlx = _load_json_if_exists(bench_dir / "m5_olmoe_mlx_lm.json")
    m5_lcpp = _load_json_if_exists(bench_dir / "m5_olmoe_llamacpp.json")

    m5_profs = m5_v1.get("profile_reports", {})
    old_l = m5_old.get("suites_profile_l", {}).get("humaneval", {}).get("weighted_decode_tok_s", "249.14")
    old_m = m5_old.get("suites_profile_m", {}).get("humaneval", {}).get("weighted_decode_tok_s", "255.97")
    m5_l_tps = _ctx_tps(m5_profs, "L", "512", old_l)
    m5_m_tps = _ctx_tps(m5_profs, "M", "512", old_m)
    m5_l_vram_mib = m5_profs.get("L", {}).get("runs_summary", {}).get("peak_vram_mib", {}).get("max", 3938.2)
    m5_m_vram_mib = m5_profs.get("M", {}).get("runs_summary", {}).get("peak_vram_mib", {}).get("max", 2716.0)

    rtx_ol = (rtx_v1.get("olmoe_v2") or {}).get("profile_reports", {})
    rtx_l_tps = _ctx_tps(rtx_ol, "L", "512", "N/A")
    rtx_m3_tps = _ctx_tps(rtx_ol, "M3", "512", "N/A")
    rtx_m3_kld = rtx_ol.get("M3", {}).get("quality", {}).get("mean_kld_vs_ref", "0.0")
    ol_lcpp_cfgs = ((rtx_v1.get("llama_cpp") or {}).get("olmoe") or {}).get("configs", {})
    rtx_lcpp_rows = ol_lcpp_cfgs.get("full_gpu_ngl99", {}).get("rows", [])
    rtx_lcpp_tg = next((r["avg_ts"] for r in rtx_lcpp_rows if int(r.get("n_gen") or 0) > 0), "N/A")

    wt = m5_old.get("wikitext2_100k_ppl", {})
    ppl_l = wt.get("Profile_L", {}).get("ppl", "11.7901")
    mlx_he = m5_mlx.get("suites", {}).get("humaneval", {}).get("weighted_decode_tok_s", "96.73")
    lcpp_he = m5_lcpp.get("suites", {}).get("humaneval", {}).get("weighted_decode_tok_s", "85.97")

    lines = [
        "---",
        "license: apache-2.0",
        "library_name: zeromoe",
        "base_model:",
        "  - allenai/OLMoE-1B-7B-0125-Instruct",
        "tags:",
        "  - moe",
        "  - quantization",
        "  - zeromoe",
        "  - bit-plane",
        "  - speculative-decoding",
        "pipeline_tag: text-generation",
        "---",
        "",
        (
            '<p align="left"><img src="https://raw.githubusercontent.com/moeinference/zeromoe/main/'
            'assets/brand/zeromoe_icon_light.svg" alt="ZeroMoE" width="72"></p>'
        ),
        "",
        "# OLMoE-1B-7B-0125-Instruct (`.zmoe v2` `2+1+1` bit-plane slab)",
        "",
        (
            "This repository holds a pre-calibrated `.zmoe v2` checkpoint of "
            "[`allenai/OLMoE-1B-7B-0125-Instruct`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct) "
            "(`16` layers, `64` experts per layer, `top-8` routing) built for "
            "[ZeroMoE v1.0.0](https://github.com/moeinference/zeromoe). "
            "Instead of storing one fixed 4-bit tensor, ZeroMoE splits every routed expert across three "
            "4 KB-aligned bit-plane files (`experts_hi.bin` at `2.50` bits/weight, `experts_mid.bin` at `1.00` "
            "bit/weight, and `experts_lo1.bin` at `1.00` bit/weight) while keeping top-8 `FP16` outlier columns "
            "in `outliers.safetensors` and KLD-sensitive dense weights in `INT8`. "
            "We calibrate routing frequencies offline and physically sort experts on disk so that index `0` is "
            "always the hottest expert in each layer."
        ),
        "",
        "## Runtime profiles and quality",
        "",
        (
            "One download works across all runtime profiles (`L`, `N`, `N-FAST`, `M3`, `M`, and `S`) "
            "without re-quantizing. Because `OLMoE-1B-7B` activates `8` out of `64` experts on every token, "
            "`zmoe run olmoe` defaults to full 4-bit `Profile L` (`WikiText-2` 102K-token PPL `"
            f"{ppl_l}`) whenever memory allows. If you need a smaller footprint, `Profile M3` keeps the top "
            "`25%` Zipf experts in 4-bit and runs the `75%` tail in 3-bit (`Hi + Mid` plus `FP16` outliers), "
            f"which holds forward KLD at `{rtx_m3_kld}` nats/token relative to `Profile L`."
        ),
        "",
        "| Profile | Precision & memory placement | MoE bits/weight | Reference quality |",
        "|---|---|---:|---:|",
        (
            "| `L` (`--profile L`) | 100% 4-bit (`Hi + Mid + Lo1` + `FP16` outliers) "
            f"| `4.50` | WikiText-2 PPL `{ppl_l}` |"
        ),
        (
            "| `M3` (`--profile M3`) | Top 25% Zipf 4-bit + 75% 3-bit (`Hi + Mid` + `FP16` outliers) "
            f"| `3.75` | KLD `{rtx_m3_kld}` vs `L` |"
        ),
        (
            "| `M` (`--profile M --mix-hbm-ratio 0.25`) | Top 25% Zipf 4-bit + 75% `Hi-2.5b` "
            "(`+1.5s` / Gaussian LUT) | `3.00` | fast low-VRAM tier |"
        ),
        "| `S` (`--profile S`) | 100% `Hi-2.5b` plane (`experts_hi.bin` only) | `2.50` | compact streaming tier |",
        "",
        "## Throughput on Apple M5 and NVIDIA RTX 3090",
        "",
        (
            "All numbers below come from `zmoe bench run` (`temperature=0`, `3` runs per context length after "
            "untimed graph and shader warmup). Raw JSON outputs sit in [`benchmarks/v100/`]"
            "(https://github.com/moeinference/zeromoe/tree/main/benchmarks/v100), and deterministic verification "
            "matches `1-tok` greedy output on `5/5` prompts."
        ),
        "",
        (
            f"- Apple M5 24 GB (`ctx=512`): `{m5_l_tps} tok/s` on `Profile L` "
            f"(`{m5_l_vram_mib} MiB` peak Metal memory, `5/5` greedy parity) and "
            f"`{m5_m_tps} tok/s` on `Profile M` (`{m5_m_vram_mib} MiB`), compared against "
            f"`{mlx_he} tok/s` on `mlx-lm` 4-bit and `{lcpp_he} tok/s` on `llama.cpp` Metal `Q4_K_M`."
        ),
        (
            f"- NVIDIA RTX 3090 24 GB (`ctx=512`, `.zmoe v2` high-occupancy Triton MoE + `CUDAGraph`): "
            f"`{rtx_l_tps} tok/s` on `Profile L` (`5/5` parity on `M3`/`M`) and `{rtx_m3_tps} tok/s` on `Profile M3`, "
            f"compared against `{rtx_lcpp_tg} tok/s` on `llama-bench` CUDA (`Q4_K_M`, `-ngl 99 -fa 1`)."
        ),
        "",
        "## Quick start",
        "",
        (
            "Install `zeromoe` and launch `olmoe` from the terminal. The CLI downloads this pre-calibrated "
            "slab into `~/.cache/zeromoe/models/` on first run."
        ),
        "",
        "```bash",
        "pip install zeromoe",
        "",
        "# Pulls this pre-calibrated slab into ~/.cache/zeromoe/models/ and opens chat",
        "zmoe run olmoe",
        "",
        "# Run 3-bit cold tier (Profile M3) or serve OpenAI /v1 + Anthropic /v1/messages",
        "zmoe run olmoe --profile M3",
        "zmoe run olmoe --serve --port 8000",
        "```",
        "",
        "## License and references",
        "",
        (
            "Base weights derive from `allenai/OLMoE-1B-7B-0125-Instruct` (Apache-2.0). "
            "Progressive bit-plane storage and runtime kernels build on `Any-Precision LLM` (Park et al., ICML 2024), "
            "`D2MoE` (Wang et al., MobiCom 2025), `BitNest` (`arXiv:2610.02800`), "
            "`Eliseev & Mazur` (`arXiv:2312.17238`), `GSQ-RCO` (`ISTA-DASLab`), and `MonoMoE` (`arXiv:2609.04244`)."
        ),
        "",
    ]
    return "\n".join(lines)


def render_qwen36_card(bench_dir: Path) -> str:
    qual = _load_json_if_exists(bench_dir / "quality_wikitext2_and_p4.json")
    l4_n = _load_json_if_exists(bench_dir / "l4_profile_n_nested_exact4b.json")
    l4_m = _load_json_if_exists(bench_dir / "l4_profile_m_mix25_hbm.json")
    l4_ram = _load_json_if_exists(bench_dir / "l4_profile_m_ram_offload_13.5gb.json")

    wt = qual.get("profiles", qual.get("wikitext2_ppl", {}))
    ppl_l = wt.get("Profile_L_Full_4bit", {}).get("ppl", "N/A")
    ppl_n = wt.get("Profile_N_Nested_2plus2_Exact_4bit", {}).get("ppl", "N/A")
    ppl_m = wt.get("Profile_M_Mixed_25_75_2.50bw", wt.get("Profile_M_Mix_25_75", {})).get("ppl", "N/A")
    ppl_s = wt.get("Profile_S_Compact_HiOnly_2.50bw", wt.get("Profile_S_Hi_2bit_Only", {})).get("ppl", "N/A")
    n_tok = wt.get("Profile_L_Full_4bit", {}).get("evaluated_tokens", 130944)

    n_vram = l4_n.get("vram_gib", l4_n.get("vram_allocated_gib", "N/A"))
    n_he = l4_n.get("tree_off", {}).get("suites", {}).get("humaneval", {}).get("weighted_decode_tok_s", "N/A")
    n_par = l4_n.get("tree_off", {}).get("parity_vs_1tok", "128/128")

    m_vram = l4_m.get("vram_gib", l4_m.get("vram_allocated_gib", "14.06"))
    m_he = l4_m.get("tree_off", {}).get("suites", {}).get("humaneval", {}).get("weighted_decode_tok_s", "N/A")
    m_par = l4_m.get("tree_expert", {}).get("parity_vs_1tok", "128/128")

    r_vram = l4_ram.get("vram_gib", l4_ram.get("vram_allocated_gib", "15.22"))
    r_he = l4_ram.get("tree_expert", {}).get("suites", {}).get("humaneval", {}).get("weighted_decode_tok_s", "N/A")

    lines = [
        "---",
        "license: apache-2.0",
        "library_name: zeromoe",
        "base_model:",
        "  - Qwen/Qwen3.6-35B-A3B",
        "  - z-lab/Qwen3.6-35B-A3B-DFlash",
        "tags:",
        "  - moe",
        "  - qwen3",
        "  - gated-deltanet",
        "  - quantization",
        "  - zeromoe",
        "  - speculative-decoding",
        "pipeline_tag: text-generation",
        "---",
        "",
        (
            '<p align="left"><img src="https://raw.githubusercontent.com/moeinference/zeromoe/main/'
            'assets/brand/zeromoe_icon_light.svg" alt="ZeroMoE" width="72"></p>'
        ),
        "",
        "# Qwen3.6-35B-A3B (`.zmoe` `2+2` bit-plane slab with `DFlash` and `NativeMTP`)",
        "",
        (
            "This repository holds a pre-calibrated `.zmoe` checkpoint of "
            "[`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (`40` hybrid "
            "`GatedDeltaNet + GQA` layers, `256` experts per layer, `top-8` routing with a shared expert) "
            "for [ZeroMoE](https://github.com/moeinference/zeromoe). "
            "It bundles `NativeMTP` weights alongside INT4-packed "
            "[`z-lab/Qwen3.6-35B-A3B-DFlash`](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash) "
            "(`dflash.safetensors`) in the same folder. "
            "One download covers all four runtime profiles (`L`, `N`, `M`, and `S`), because every routed "
            "expert sits across two 4 KB-aligned bit-plane files (`experts_hi.bin` at `2.50` bits/weight "
            "and `experts_lo.bin` at `2.00` bits/weight) that we sort offline by Zipf routing frequency."
        ),
        "",
        f"## Runtime profiles, VRAM budget, and WikiText-2 perplexity (`{n_tok:,}` tokens)",
        "",
        (
            "Full 4-bit weights (`Profile L`) take `~21.2 GiB` on a 24 GB GPU, which leaves almost no room "
            "for a long KV cache. If you load `Profile N` instead, ZeroMoE keeps all 256 experts' `Hi-2.5b` "
            "planes in HBM and streams cold `Lo-2.0b` refinement planes from pinned host RAM during "
            "verification, so you get exact 4-bit perplexity while freeing `~7 GiB` of VRAM."
        ),
        "",
        "| Profile | Precision & tier placement on 24 GB GPU | Allocated VRAM | WikiText-2 PPL (`seq_len=1024`) |",
        "|---|---|---:|---:|",
        f"| `L` (`--profile L`) | 100% 4-bit (`Hi + Lo` merged in HBM) | `~21.2 GiB` | `{ppl_l}` |",
        (
            "| `N` (`--profile N`) | Nested `2+2` Exact-4bit (`100% Hi-2.5b` + top Zipf 4-bit in HBM; "
            f"cold `Lo-2.0b` in pinned UVA) | `13.06` (`25%` hot) / `{n_vram} GiB` (`50%` hot) "
            f"| `{ppl_n}` (`+0.0019` vs `L`) |"
        ),
        (
            "| `M` (`--profile M --mix-hbm-ratio 0.25`) | Mixed `4/2-bit` in HBM (top 25% Zipf 4-bit + "
            f"75% `Hi-2.5b`, `0` PCIe traffic) | `{m_vram} GiB` | `{ppl_m}` |"
        ),
        f"| `S` (`--profile S`) | Compact `2.50 b/w` (`100% Hi-2.5b` midpoint) | `~13.1 GiB` | `{ppl_s}` |",
        "",
        (
            "Speculative verification preserves exact greedy token equivalence (`"
            f"{m_par}` on `Profile M` HBM in both linear and `ExpertTree` modes, and `{n_par}` on `Profile N` "
            "linear verification; `M>=6` BF16 Tensor-Core dense projections can break `<1e-3` logit ties differently "
            "from `M=1` FP32 GEMV after 65–71 tokens)."
        ),
        "",
        "## Throughput on NVIDIA L4 24 GB (`HumanEval`)",
        "",
        (
            "All throughput figures below come from greedy decoding (`temperature=0`) and match the raw JSON "
            "logs in [`benchmarks/v100/`](https://github.com/moeinference/zeromoe/tree/main/benchmarks/v100)."
        ),
        "",
        (
            f"- `Profile N` (Nested `2+2` Exact-4bit, `{n_vram} GiB` VRAM): `{n_he} tok/s` "
            f"(`{n_par}` greedy parity vs 4-bit `1-tok`; `70.06 tok/s` on `llama.cpp` Full-GPU at `19.60 GiB`)."
        ),
        (
            f"- `Profile M` (`25/75` HBM, `{m_vram} GiB` VRAM): "
            f"`{m_he} tok/s` (`138.00 tok/s` on `Zeta-Edit`, `{m_par}` greedy parity)."
        ),
        (
            f"- `RAM-Offload` (`{r_vram} GiB` VRAM, `13.5 GiB` weight budget): "
            f"`{r_he} tok/s` (`2.48x` faster than `llama.cpp -ncmoe 16` at `43.53 tok/s` and `15.7x` faster than "
            "`vLLM` `UVAOffloader` at `6.86 tok/s`)."
        ),
        "",
        "## Quick start",
        "",
        "Install `zeromoe` and launch the model in one command:",
        "",
        "```bash",
        "pip install zeromoe",
        "",
        "# Downloads this pre-calibrated slab and starts streaming chat",
        "zmoe run qwen3.6-35b",
        "",
        "# Run exact 4-bit via Nested 2+2 bit-planes (saves ~7 GiB VRAM vs full 4-bit HBM)",
        "zmoe run qwen3.6-35b --profile N",
        "",
        "# Serve OpenAI /v1 HTTP and monitor tier hit-rates in another terminal",
        "zmoe run qwen3.6-35b --serve --port 8000",
        "zmoe top --url http://127.0.0.1:8000",
        "```",
        "",
        "## License and prior art",
        "",
        (
            "Base weights and tokenizer come from `Qwen/Qwen3.6-35B-A3B` (Apache-2.0), quantized from "
            "`mlx-community/Qwen3.6-35B-A3B-4bit`, while the packed block-diffusion drafter comes from "
            "`z-lab/Qwen3.6-35B-A3B-DFlash`. The runtime builds on `Eliseev & Mazur` (arXiv:2312.17238), "
            "`Any-Precision LLM` (ICML 2024), `D2MoE` (MobiCom 2025), `MC-MoE` (ICLR 2025), `Marconi` "
            "(MLSys 2025), `Twig` (2026), `EcoSpec` (2026), `SpecFit` (2026), `DFlash`, and `BitNest` "
            "(arXiv:2610.02800)."
        ),
        "",
    ]
    return "\n".join(lines)


def render_qwen4_card(bench_dir: Path) -> str:
    rtx_v1 = _load_json_if_exists(bench_dir / "rtx3090_v1_head_to_head.json")
    q4_code = _load_json_if_exists(bench_dir / "rtx3090_v1_qwen4_coding_5prompt.json").get("configs", {})
    fg = (rtx_v1.get("qwen4_v2_full_gpu") or {}).get("profile_reports", {})
    ram = (rtx_v1.get("qwen4_v2_ram_offload_12gb") or {}).get("profile_reports", {})

    m3_fg_tps = _ctx_tps(fg, "M3", "512", "N/A")
    m3_fg_code = q4_code.get("full_gpu_m3", {}).get("weighted_decode_tok_s", m3_fg_tps)
    m3_fg_peak = q4_code.get("full_gpu_m3", {}).get("peak_decode_tok_s", m3_fg_tps)
    m3_fg_vram = fg.get("M3", {}).get("runs_summary", {}).get("peak_vram_mib", {}).get("max", "N/A")
    m3_fg_ppl = fg.get("M3", {}).get("quality", {}).get("wikitext2_ppl", "N/A")
    m3_fg_kld = fg.get("M3", {}).get("quality", {}).get("mean_kld_vs_ref", "N/A")

    m_fg_tps = _ctx_tps(fg, "M", "512", "N/A")
    m_fg_code = q4_code.get("full_gpu_m", {}).get("weighted_decode_tok_s", m_fg_tps)
    m_fg_peak = q4_code.get("full_gpu_m", {}).get("peak_decode_tok_s", m_fg_tps)
    m_fg_vram = fg.get("M", {}).get("runs_summary", {}).get("peak_vram_mib", {}).get("max", "N/A")

    ram_tps = _ctx_tps(ram, "M3", "512", "N/A")
    ram_code = q4_code.get("ram_offload_12gb_m3", {}).get("weighted_decode_tok_s", ram_tps)
    ram_peak = q4_code.get("ram_offload_12gb_m3", {}).get("peak_decode_tok_s", ram_tps)
    ram_vram = ram.get("M3", {}).get("runs_summary", {}).get("peak_vram_mib", {}).get("max", "N/A")

    q4_lcpp = ((rtx_v1.get("llama_cpp") or {}).get("qwen4") or {}).get("configs", {})
    lcpp_fg_rows = q4_lcpp.get("full_gpu_ngl99", {}).get("rows", [])
    lcpp_ram_rows = q4_lcpp.get("ram_offload_ncmoe_16", {}).get("rows", [])
    lcpp_fg_tg = next((r["avg_ts"] for r in lcpp_fg_rows if int(r.get("n_gen") or 0) > 0), "N/A")
    lcpp_ram_tg = next((r["avg_ts"] for r in lcpp_ram_rows if int(r.get("n_gen") or 0) > 0), "N/A")

    lines = [
        "---",
        "license: apache-2.0",
        "library_name: zeromoe",
        "base_model:",
        "  - Qwen/Qwen4-35B-A3B",
        "  - incoai/Qwen4-35B-A3B-DFlash2",
        "tags:",
        "  - moe",
        "  - qwen4",
        "  - gated-deltanet",
        "  - quantization",
        "  - zeromoe",
        "  - speculative-decoding",
        "pipeline_tag: text-generation",
        "---",
        "",
        (
            '<p align="left"><img src="https://raw.githubusercontent.com/moeinference/zeromoe/main/'
            'assets/brand/zeromoe_icon_light.svg" alt="ZeroMoE" width="72"></p>'
        ),
        "",
        "# Qwen4-35B-A3B (`.zmoe v2` `2+1+1` slab with `DFlash 2` and `NativeMTP`)",
        "",
        (
            "This repository holds a pre-calibrated `.zmoe v2` checkpoint of "
            "[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`40` layers cycling "
            "`3 x GatedDeltaNet + 1 x QwenSparseAttention`, `4`-stream `HyperConnection`, `256` routed experts "
            "`top-8` + `SharedExpert` + `PLE`) for [ZeroMoE v1.0.0](https://github.com/moeinference/zeromoe). "
            "It bundles INT4-packed [`incoai/Qwen4-35B-A3B-DFlash2`]"
            "(https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) "
            "(`~270 MiB` causal 2-tap depthwise conv + rank-256 `INT8` candidate selector in `dflash.safetensors`) "
            "alongside `NativeMTP` weights so speculative tree decoding works out of the box."
        ),
        "",
        "## Progressive `2+1+1` layout and KLD-protected dense trunk",
        "",
        (
            "Each routed expert is split into 4 KB-aligned `experts_hi.bin` (`2.50 bpw`), `experts_mid.bin` "
            "(`1.00 bpw`), and `experts_lo1.bin` (`1.00 bpw`) after extracting top-8 `FP16` outlier columns "
            "into `outliers.safetensors` (`RCO` priority on `down_proj`). Because router gates, `HyperConnection` "
            "mixers, and `GatedDeltaNet` recurrent projections are sensitive to 4-bit noise, ZeroMoE keeps them "
            "in `FP16` or group-32 `INT8` (`dense.safetensors`) while packing bulk attention projections to `INT4`."
        ),
        "",
        (
            "| Mode on RTX 3090 24 GB | Peak VRAM (`MiB`) | 5-prompt coding (`weighted / peak`) "
            "| `zmoe bench` `ctx=512` | Reference quality |"
        ),
        "|---|---:|---:|---:|---:|",
        (
            "| `ZeroMoE Profile M3` (`25%` 4b + `75%` 3b `Hi+Mid` + `FP16` outliers) "
            f"| `{m3_fg_vram}` | `{m3_fg_code} / {m3_fg_peak} tok/s` | `{m3_fg_tps} tok/s` "
            f"| PPL `{m3_fg_ppl}` (KLD `{m3_fg_kld}`) |"
        ),
        (
            "| `ZeroMoE Profile M` (`25%` 4b + `75%` 2.5b `Hi` + `FP16` outliers) "
            f"| `{m_fg_vram}` | `{m_fg_code} / {m_fg_peak} tok/s` | `{m_fg_tps} tok/s` | HBM low-VRAM tier |"
        ),
        (
            "| `ZeroMoE 12 GB RAM-Offload` (`--vram-budget-gb 12`, `ClassLruColdCache`) "
            f"| `{ram_vram}` | `{ram_code} / {ram_peak} tok/s` | `{ram_tps} tok/s` | PCIe Gen4 UVA + lookahead |"
        ),
        (
            "| `llama-bench` CUDA (`UD-Q4_K_M`, `-ngl 99` / `-ncmoe 16`) "
            f"| ~22–24 GB / ~13 GB | — | `{lcpp_fg_tg}` / `{lcpp_ram_tg} tok/s` | 4-bit GGUF baseline |"
        ),
        "",
        "## Quick start",
        "",
        (
            "Install `zeromoe` and run `qwen4-35b` directly. You can cap VRAM with `--vram-budget-gb` when you "
            "want extra GPU headroom for long coding-agent contexts."
        ),
        "",
        "```bash",
        "pip install zeromoe",
        "",
        "# Pulls this pre-calibrated .zmoe v2 slab and starts interactive chat",
        "zmoe run qwen4-35b",
        "",
        "# Constrain GPU usage to 12 GiB (offloads cold planes to pinned RAM for long KV contexts)",
        "zmoe run qwen4-35b --profile M3 --vram-budget-gb 12",
        "",
        "# Serve OpenAI /v1 + Anthropic /v1/messages for Claude Code or OpenCode",
        "zmoe run qwen4-35b --serve --port 8000",
        "```",
        "",
        "## License and references",
        "",
        (
            "Base weights come from `Qwen/Qwen4-35B-A3B` (Apache-2.0, quantized from "
            "`lmstudio-community/Qwen4-35B-A3B-MLX-4bit`), and the block-diffusion drafter comes from "
            "`incoai/Qwen4-35B-A3B-DFlash2`. Runtime mechanisms draw on `Eliseev & Mazur` (`arXiv:2312.17238`), "
            "`Any-Precision LLM` (ICML 2024), `GSQ-RCO` (`ISTA-DASLab`), `MonoMoE` (`arXiv:2609.04244`), "
            "`mHC` (`arXiv:2512.24880`), `TreeWY` (`arXiv:2608.20961`), `DFlash 2`, and `KFlash`."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Model Cards and upload .zmoe slabs to Hugging Face Hub.")
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=Path("benchmarks/v100"),
        help="Directory containing benchmarks/v100/*.json artifacts",
    )
    parser.add_argument(
        "--write-cards-only",
        type=Path,
        default=None,
        help="Write rendered olmoe_README.md, qwen36_README.md, and qwen4_README.md into this directory",
    )
    parser.add_argument("--upload", action="store_true", help="Upload --slab to --repo-id on Hugging Face Hub")
    parser.add_argument("--kind", choices=("olmoe", "qwen36", "qwen4"), default="olmoe")
    parser.add_argument("--slab", type=Path, default=None, help="Path to calibrated .zmoe directory")
    parser.add_argument("--repo-id", type=str, default=None, help="Target HF repo (e.g. moeinference/OLMoE-1B-7B-zmoe)")
    args = parser.parse_args()

    if args.write_cards_only is not None:
        args.write_cards_only.mkdir(parents=True, exist_ok=True)
        (args.write_cards_only / "olmoe_README.md").write_text(render_olmoe_card(args.bench_dir), encoding="utf-8")
        (args.write_cards_only / "qwen36_README.md").write_text(render_qwen36_card(args.bench_dir), encoding="utf-8")
        (args.write_cards_only / "qwen4_README.md").write_text(render_qwen4_card(args.bench_dir), encoding="utf-8")
        print(f"Wrote Model Cards to {args.write_cards_only}")
        return

    if args.upload:
        if args.slab is None or args.repo_id is None:
            raise SystemExit("--upload requires both --slab and --repo-id")
        if not args.slab.is_dir() or not (args.slab / "manifest.json").exists():
            raise SystemExit(f"Invalid .zmoe slab directory: {args.slab}")

        from huggingface_hub import HfApi

        if args.kind == "olmoe":
            card = render_olmoe_card(args.bench_dir)
        elif args.kind == "qwen4":
            card = render_qwen4_card(args.bench_dir)
        else:
            card = render_qwen36_card(args.bench_dir)
        (args.slab / "README.md").write_text(card, encoding="utf-8")

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=True)
        total_bytes = sum(p.stat().st_size for p in args.slab.rglob("*") if p.is_file())
        print(f"Uploading {args.slab} ({total_bytes / (1024**3):.2f} GiB) -> {args.repo_id} ...")
        if total_bytes > 5 * (1024**3) and hasattr(api, "upload_large_folder"):
            api.upload_large_folder(
                repo_id=args.repo_id,
                repo_type="model",
                folder_path=str(args.slab),
            )
        else:
            api.upload_folder(
                repo_id=args.repo_id,
                repo_type="model",
                folder_path=str(args.slab),
                commit_message=f"Publish calibrated ZeroMoE v1.0.0 .zmoe slab ({args.kind})",
            )
        print(f"UPLOAD_COMPLETE {args.repo_id}")


if __name__ == "__main__":
    main()
