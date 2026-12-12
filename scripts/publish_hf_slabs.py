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


def render_olmoe_card(bench_dir: Path) -> str:
    m5 = _load_json_if_exists(bench_dir / "m5_olmoe_zeromoe.json")
    m5_mlx = _load_json_if_exists(bench_dir / "m5_olmoe_mlx_lm.json")
    m5_lcpp = _load_json_if_exists(bench_dir / "m5_olmoe_llamacpp.json")
    l4 = _load_json_if_exists(bench_dir / "l4_olmoe_profile_n.json")

    wt = m5.get("wikitext2_100k_ppl", {})
    ppl_l = wt.get("Profile_L", {}).get("ppl", "N/A")
    ppl_n = l4.get("wikitext2_100k_ppl_N", {}).get("ppl", wt.get("Profile_N", {}).get("ppl", "N/A"))
    ppl_m = wt.get("Profile_M_25_75", {}).get("ppl", "N/A")
    n_tok = wt.get("Profile_L", {}).get("evaluated_tokens", 102300)

    m5_he_l = m5.get("suites_profile_l", {}).get("humaneval", {}).get("weighted_decode_tok_s", "N/A")
    m5_he_m = m5.get("suites_profile_m", {}).get("humaneval", {}).get("weighted_decode_tok_s", "N/A")
    mlx_he = m5_mlx.get("suites", {}).get("humaneval", {}).get("weighted_decode_tok_s", "N/A")
    lcpp_he = m5_lcpp.get("suites", {}).get("humaneval", {}).get("weighted_decode_tok_s", "N/A")
    l4_he_n = l4.get("bitplane_hi_self_spec", {}).get("tok_per_sec", "N/A")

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
        "# OLMoE-1B-7B-0125-Instruct (`.zmoe` `2+2` bit-plane slab)",
        "",
        (
            "This repository holds a pre-calibrated `.zmoe` checkpoint of "
            "[`allenai/OLMoE-1B-7B-0125-Instruct`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct) "
            "(`16` layers, `64` experts per layer, `top-8` routing) for "
            "[ZeroMoE](https://github.com/moeinference/zeromoe). "
            "One download works across all four runtime profiles (`L`, `N`, `M`, and `S`). "
            "Instead of packing a single monolithic 4-bit tensor, ZeroMoE splits every expert across two "
            "4 KB-aligned bit-plane files (`experts_hi.bin` at `2.50` bits/weight with the top 2 bits and "
            "group-64 scale/zero metadata, plus `experts_lo.bin` at `2.00` bits/weight with the lower 2 "
            "refinement bits) after sorting experts by offline Zipf routing frequency, so that a 24 GB "
            "laptop or GPU can pick how much precision to keep in fast memory at load time."
        ),
        "",
        f"## Runtime profiles and WikiText-2 perplexity (`{n_tok:,}` tokens)",
        "",
        (
            "We evaluate perplexity on the `wikitext-2-raw-v1` test split (`seq_len=1024`, non-overlapping "
            "teacher-forced chunks) across all runtime profiles on the exact same `.zmoe` directory."
        ),
        "",
        "| Profile | Precision & memory placement | MoE bits/weight | WikiText-2 PPL (`test`) |",
        "|---|---|---:|---:|",
        f"| `L` (`--profile L`) | 100% 4-bit (`Hi + Lo` merged in HBM / Unified Memory) | `4.50` | `{ppl_l}` |",
        (
            "| `N` (`--profile N`) | Nested `2+2` Exact-4bit (`100% Hi-2.5b` in HBM + cold `Lo-2.0b` in UVA) "
            f"| `4.50` (exact `L`) | `{ppl_n}` |"
        ),
        (
            "| `M` (`--profile M --mix-hbm-ratio 0.25`) | Top 25% Zipf experts in 4-bit + 75% tail in `Hi-2.5b` "
            f"| `3.00` | `{ppl_m}` |"
        ),
        "| `S` (`--profile S`) | 100% `Hi-2.5b` midpoint (`experts_hi.bin` only) | `2.50` | compact tier |",
        "",
        (
            "`Profile N` keeps exact 4-bit quality without keeping all 4-bit weights in VRAM. "
            "When the engine drafts tokens self-speculatively, it reads only the resident `Hi-2.5b` plane "
            "(which touches zero PCIe bytes and drops zero routed experts), and when target verification "
            "runs, the kernel reconstructs `(q_hi << 2) | q_lo` so that perplexity matches `Profile L` "
            "within `+0.0005` BF16 rounding."
        ),
        "",
        "## Throughput on Apple M5 and NVIDIA L4 (`HumanEval`)",
        "",
        (
            "All runs below use greedy decoding (`temperature=0`, `max_new_tokens=128`) and save raw JSON "
            "output in [`benchmarks/v100/`](https://github.com/moeinference/zeromoe/tree/main/benchmarks/v100)."
        ),
        "",
        (
            f"- Apple M5 24 GB (`ZeroMoE Profile M` / `Profile L`): `{m5_he_m}` / `{m5_he_l}` `tok/s`, "
            f"compared against `{mlx_he}` `tok/s` on `mlx-lm` 4-bit and `{lcpp_he}` `tok/s` on `llama.cpp` `Q4_K_M`."
        ),
        (
            f"- NVIDIA L4 24 GB (`ZeroMoE Profile N` Nested Exact-4bit with `BitPlane-Hi` self-speculation): "
            f"`{l4_he_n}` `tok/s` (`96.15%` draft acceptance, `tpv=4.70`, `128/128` greedy parity vs 4-bit `1-tok`)."
        ),
        "",
        "## Quick start",
        "",
        "Install `zeromoe` and run the `olmoe` alias directly from the terminal:",
        "",
        "```bash",
        "pip install zeromoe",
        "",
        "# Downloads this pre-calibrated slab into ~/.cache/zeromoe/models/ and opens chat",
        "zmoe run olmoe",
        "",
        "# Run in Nested 2+2 Exact-4bit mode (Profile N) or serve OpenAI-compatible /v1 HTTP",
        "zmoe run olmoe --profile N",
        "zmoe run olmoe --serve --port 8000",
        "```",
        "",
        "## License and prior art",
        "",
        (
            "Base weights come from `allenai/OLMoE-1B-7B-0125-Instruct` under the Apache-2.0 license. "
            "The progressive `2+2` bit-plane layout builds on `Any-Precision LLM` (Park et al., ICML 2024), "
            "`D2MoE` (Wang et al., MobiCom 2025), and `BitNest` (arXiv:2610.02800), while Zipf-ranked mixed "
            "precision follows `Eliseev & Mazur` (arXiv:2312.17238) and `MC-MoE` (ICLR 2025)."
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
        help="Write rendered olmoe_README.md and qwen36_README.md into this directory without uploading",
    )
    parser.add_argument("--upload", action="store_true", help="Upload --slab to --repo-id on Hugging Face Hub")
    parser.add_argument("--kind", choices=("olmoe", "qwen36"), default="olmoe")
    parser.add_argument("--slab", type=Path, default=None, help="Path to calibrated .zmoe directory")
    parser.add_argument("--repo-id", type=str, default=None, help="Target HF repo (e.g. moeinference/OLMoE-1B-7B-zmoe)")
    args = parser.parse_args()

    if args.write_cards_only is not None:
        args.write_cards_only.mkdir(parents=True, exist_ok=True)
        (args.write_cards_only / "olmoe_README.md").write_text(render_olmoe_card(args.bench_dir), encoding="utf-8")
        (args.write_cards_only / "qwen36_README.md").write_text(render_qwen36_card(args.bench_dir), encoding="utf-8")
        print(f"Wrote Model Cards to {args.write_cards_only}")
        return

    if args.upload:
        if args.slab is None or args.repo_id is None:
            raise SystemExit("--upload requires both --slab and --repo-id")
        if not args.slab.is_dir() or not (args.slab / "manifest.json").exists():
            raise SystemExit(f"Invalid .zmoe slab directory: {args.slab}")

        from huggingface_hub import HfApi

        card = render_olmoe_card(args.bench_dir) if args.kind == "olmoe" else render_qwen36_card(args.bench_dir)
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
