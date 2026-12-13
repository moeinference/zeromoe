#!/usr/bin/env python3
"""Consolidate verified ZeroMoE v1.0.0 JSON artifacts into `benchmarks/v100/V1_RELEASE_BENCHMARKS.json`."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    bench_dir = Path(__file__).resolve().parents[1] / "benchmarks" / "v100"
    rtx_h2h = _load(bench_dir / "rtx3090_v1_head_to_head.json") or {}
    rtx_q4_code = _load(bench_dir / "rtx3090_v1_qwen4_coding_5prompt.json") or {}
    rtx_gguf = _load(bench_dir / "rtx3090_v1_olmoe_gguf_ingest.json") or {}
    m5_olmoe = _load(bench_dir / "m5_v1_olmoe.json") or {}
    m5_q4 = _load(bench_dir / "m5_v1_qwen4.json") or {}
    m5_200b_def = _load(bench_dir / "m5_v1_qwen38_200b_default24g.json") or {}
    m5_200b_ssd = _load(bench_dir / "m5_v1_qwen38_200b_ssd.json") or {}
    m5_mlx = _load(bench_dir / "m5_olmoe_mlx_lm.json") or {}
    m5_lcpp = _load(bench_dir / "m5_olmoe_llamacpp.json") or {}
    l4_m = _load(bench_dir / "l4_profile_m_mix25_hbm.json") or {}
    l4_n = _load(bench_dir / "l4_profile_n_nested_exact4b.json") or {}
    l4_ram = _load(bench_dir / "l4_profile_m_ram_offload_13.5gb.json") or {}
    l4_lcpp_gpu = _load(bench_dir / "l4_qwen36_llamacpp_gpu.json") or {}
    l4_lcpp_ram = _load(bench_dir / "l4_qwen36_llamacpp_ram.json") or {}
    l4_vllm = _load(bench_dir / "l4_qwen36_vllm.json") or {}
    l4_olmoe_n = _load(bench_dir / "l4_olmoe_profile_n.json") or {}
    l4_olmoe_vllm = _load(bench_dir / "l4_olmoe_vllm.json") or {}
    qual = _load(bench_dir / "quality_wikitext2_and_p4.json") or {}

    def _extract_profile(rep: dict[str, Any], prof: str) -> dict[str, Any]:
        pr = (rep.get("profile_reports") or {}).get(prof) or {}
        rs = pr.get("runs_summary") or {}
        by_ctx = rs.get("by_ctx_length") or {}
        out_ctx: dict[str, Any] = {}
        for c, cv in by_ctx.items():
            out_ctx[str(c)] = {
                "decode_tok_s_mean": (cv.get("decode_tok_s") or {}).get("mean"),
                "prefill_tok_s_mean": (cv.get("prefill_tok_s") or {}).get("mean"),
                "tpv_mean": (cv.get("tpv") or {}).get("mean"),
            }
        par = pr.get("parity") or {}
        q = pr.get("quality") or {}
        return {
            "peak_vram_mib": (rs.get("peak_vram_mib") or {}).get("max"),
            "peak_rss_mib": (rs.get("peak_rss_mib") or {}).get("max"),
            "wikitext2_ppl": q.get("wikitext2_ppl"),
            "mean_kld_vs_ref": q.get("mean_kld_vs_ref"),
            "parity": f"{par.get('prompts_matched')}/{par.get('prompts_total')}" if par else None,
            "by_ctx": out_ctx,
        }

    consolidated: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hf_checkpoints": {
            "olmoe_v2": "https://huggingface.co/moeinference/OLMoE-1B-7B-zmoe",
            "qwen4_35b_v2": "https://huggingface.co/moeinference/Qwen4-35B-A3B-zmoe",
        },
        "rtx3090_24gb": {
            "host": rtx_h2h.get("host"),
            "gpu_kernel_ci_rc": (rtx_h2h.get("gpu_kernel_ci") or {}).get("returncode"),
            "olmoe_v2": {
                p: _extract_profile(rtx_h2h.get("olmoe_v2") or {}, p)
                for p in ("L", "M3", "M", "S")
            },
            "olmoe_gguf_ingest_m3": _extract_profile(rtx_gguf, "M3"),
            "qwen4_v2_standardized": {
                "full_gpu_M3": _extract_profile(rtx_h2h.get("qwen4_v2_full_gpu") or {}, "M3"),
                "full_gpu_M": _extract_profile(rtx_h2h.get("qwen4_v2_full_gpu") or {}, "M"),
                "ram_offload_12gb_M3": _extract_profile(rtx_h2h.get("qwen4_v2_ram_offload_12gb") or {}, "M3"),
            },
            "qwen4_v2_coding_5prompt": rtx_q4_code.get("configs"),
            "llama_cpp": rtx_h2h.get("llama_cpp"),
        },
        "apple_m5_24gb": {
            "olmoe_v2": {
                p: _extract_profile(m5_olmoe, p) for p in ("L", "M")
            },
            "olmoe_competitors_humaneval": {
                "mlx_lm_4bit_tok_s": ((m5_mlx.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s"),
                "llama_cpp_metal_q4km_tok_s": (
                    ((m5_lcpp.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s")
                ),
            },
            "qwen4_v2": {
                p: _extract_profile(m5_q4, p) for p in (m5_q4.get("profile_reports") or {})
            },
            "qwen38_200b_default24g": _extract_profile(m5_200b_def, "S"),
            "qwen38_200b_forced_ssd": _extract_profile(m5_200b_ssd, "S"),
        },
        "nvidia_l4_24gb_qwen36_and_olmoe": {
            "quality_wikitext2_131k": qual,
            "qwen36_profile_m_humaneval_tok_s": (
                ((l4_m.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s")
            ),
            "qwen36_profile_m_zeta_tok_s": (
                ((l4_m.get("suites") or {}).get("zeta_edit") or {}).get("weighted_decode_tok_s")
            ),
            "qwen36_profile_n_humaneval_tok_s": (
                ((l4_n.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s")
            ),
            "qwen36_ram_offload_13_5gb_humaneval_tok_s": (
                ((l4_ram.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s")
            ),
            "qwen36_llamacpp_gpu_humaneval_tok_s": (
                ((l4_lcpp_gpu.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s")
            ),
            "qwen36_llamacpp_ram_humaneval_tok_s": (
                ((l4_lcpp_ram.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s")
            ),
            "qwen36_vllm_offload_humaneval_tok_s": (
                ((l4_vllm.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s")
            ),
            "olmoe_profile_n_tok_s": l4_olmoe_n.get("spec_tok_per_sec") or l4_olmoe_n.get("tok_per_sec"),
            "olmoe_vllm_tok_s": (
                ((l4_olmoe_vllm.get("suites") or {}).get("humaneval") or {}).get("weighted_decode_tok_s")
            ),
        },
        "source_artifacts": sorted(p.name for p in bench_dir.glob("*.json") if p.name != "V1_RELEASE_BENCHMARKS.json"),
    }

    out_path = bench_dir / "V1_RELEASE_BENCHMARKS.json"
    out_path.write_text(json.dumps(consolidated, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
