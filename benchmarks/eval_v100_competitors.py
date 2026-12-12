"""Apples-to-apples head-to-head competitor benchmark harness (`vLLM`, `mlx-lm`, `llama.cpp` OpenAI `/v1`).

Evaluates external inference engines on the exact same `zeromoe.bench.datasets` public suites
(`HumanEval`, `MT-Bench`, `SPEED-Bench`, `Zeta-Edit`, `SWE-MultiTurn`, greedy `temperature=0.0`,
`max_new_tokens=128`) and emits JSON reports compatible with `benchmarks/v100/`.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from zeromoe.bench.datasets import BenchmarkSample, load_suite_samples
from zeromoe.bench.runner import PUBLIC_SUITES, TurnBenchmarkRecord, _summarize_suite, run_suite_endpoint


def run_mlx_lm_suites(
    hf_repo: str,
    *,
    suite_names: list[str],
    limit: int = 4,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Benchmark `mlx-lm` on Apple Silicon Metal over the identical ZeroMoE public suites."""
    import mlx.core as mx
    import mlx_lm

    t_load0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(hf_repo)
    load_s = time.perf_counter() - t_load0

    # Warmup
    _ = mlx_lm.generate(model, tokenizer, prompt="def add(a, b):", max_tokens=8, verbose=False)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    suites_out: dict[str, Any] = {}
    for s_name in suite_names:
        samples: list[BenchmarkSample] = load_suite_samples(s_name, limit=limit)
        records: list[TurnBenchmarkRecord] = []
        t_wall0 = time.perf_counter()
        for sample in samples:
            messages: list[dict[str, Any]] = []
            for t_idx, user_turn in enumerate(sample.turns):
                messages.append({"role": "user", "content": user_turn})
                if hasattr(tokenizer, "apply_chat_template"):
                    rendered = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                else:
                    rendered = user_turn
                p_ids = tokenizer.encode(rendered)

                t0 = time.perf_counter()
                ttft_ms: float | None = None
                gen_tokens = 0
                chunks: list[str] = []
                for resp in mlx_lm.stream_generate(
                    model,
                    tokenizer,
                    prompt=p_ids,
                    max_tokens=max_new_tokens,
                ):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    gen_tokens += 1
                    chunks.append(resp.text)
                tot_ms = (time.perf_counter() - t0) * 1000.0
                eff_ttft = ttft_ms if ttft_ms is not None else tot_ms
                dec_ms = max(1e-3, tot_ms - eff_ttft)
                dec_toks = max(0, gen_tokens - 1)
                tok_s = (dec_toks / (dec_ms / 1000.0)) if dec_toks > 0 else 0.0
                reply = "".join(chunks)
                messages.append({"role": "assistant", "content": reply})
                records.append(
                    TurnBenchmarkRecord(
                        sample_id=sample.sample_id,
                        category=sample.category,
                        turn_idx=t_idx,
                        prompt_tokens=len(p_ids),
                        prefill_matched_tokens=0,
                        completion_tokens=gen_tokens,
                        ttft_ms=round(eff_ttft, 3),
                        decode_ms=round(dec_ms, 3),
                        total_ms=round(tot_ms, 2),
                        decode_tok_s=round(tok_s, 2),
                        tokens_per_verify=1.0,
                    )
                )
        wall_s = time.perf_counter() - t_wall0
        rev = samples[0].dataset_revision if samples else "empty"
        summ = _summarize_suite(s_name, rev, hf_repo, "mlx-lm", len(samples), records, wall_s)
        suites_out[s_name] = asdict(summ)

    active_gb = round(mx.get_active_memory() / (1024**3), 2) if hasattr(mx, "get_active_memory") else 0.0
    peak_gb = round(mx.get_peak_memory() / (1024**3), 2) if hasattr(mx, "get_peak_memory") else active_gb
    return {
        "engine": "mlx-lm",
        "engine_version": getattr(mlx_lm, "__version__", "unknown"),
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "platform": platform.platform(),
        "model": hf_repo,
        "load_seconds": round(load_s, 2),
        "active_memory_gib": active_gb,
        "peak_memory_gib": peak_gb,
        "suites": suites_out,
    }


def run_vllm_suites(
    hf_repo: str,
    *,
    suite_names: list[str],
    limit: int = 4,
    max_new_tokens: int = 128,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.94,
    quantization: str | None = None,
) -> dict[str, Any]:
    """Benchmark `vLLM` (`batch=1`, greedy, CUDA Graph enabled) on NVIDIA GPU over the identical suites."""
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = {
        "model": hf_repo,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": True,
    }
    if quantization:
        llm_kwargs["quantization"] = quantization

    t_load0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t_load0
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    # Warmup
    _ = llm.generate(["def add(a, b):"], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)
    torch.cuda.synchronize()
    vram_alloc_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
    free_b, total_b = torch.cuda.mem_get_info()
    vram_used_driver_gb = round((total_b - free_b) / (1024**3), 2)

    suites_out: dict[str, Any] = {}
    for s_name in suite_names:
        samples = load_suite_samples(s_name, limit=limit)
        records: list[TurnBenchmarkRecord] = []
        t_wall0 = time.perf_counter()
        for sample in samples:
            messages: list[dict[str, Any]] = []
            for t_idx, user_turn in enumerate(sample.turns):
                messages.append({"role": "user", "content": user_turn})
                rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                p_ids = tok.encode(rendered)
                # Measure TTFT with 1-token generate, then full generate for end-to-end JCT / decode speed
                t_ttft0 = time.perf_counter()
                _ = llm.generate([rendered], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
                ttft_ms = (time.perf_counter() - t_ttft0) * 1000.0

                t0 = time.perf_counter()
                outs = llm.generate([rendered], sp, use_tqdm=False)
                tot_ms = (time.perf_counter() - t0) * 1000.0
                out0 = outs[0].outputs[0]
                gen_n = len(out0.token_ids)
                dec_ms = max(1e-3, tot_ms - min(ttft_ms, tot_ms * 0.8))
                dec_n = max(0, gen_n - 1)
                tok_s = (dec_n / (dec_ms / 1000.0)) if dec_n > 0 else 0.0
                messages.append({"role": "assistant", "content": out0.text})
                records.append(
                    TurnBenchmarkRecord(
                        sample_id=sample.sample_id,
                        category=sample.category,
                        turn_idx=t_idx,
                        prompt_tokens=len(p_ids),
                        prefill_matched_tokens=0,
                        completion_tokens=gen_n,
                        ttft_ms=round(ttft_ms, 3),
                        decode_ms=round(dec_ms, 3),
                        total_ms=round(tot_ms, 2),
                        decode_tok_s=round(tok_s, 2),
                        tokens_per_verify=1.0,
                    )
                )
        wall_s = time.perf_counter() - t_wall0
        rev = samples[0].dataset_revision if samples else "empty"
        summ = _summarize_suite(s_name, rev, hf_repo, "vllm", len(samples), records, wall_s)
        suites_out[s_name] = asdict(summ)

    return {
        "engine": "vllm",
        "engine_version": getattr(vllm, "__version__", "unknown"),
        "device": torch.cuda.get_device_name(0),
        "model": hf_repo,
        "max_model_len": max_model_len,
        "load_seconds": round(load_s, 2),
        "vram_torch_allocated_gib": vram_alloc_gb,
        "vram_driver_used_gib": vram_used_driver_gb,
        "suites": suites_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ZeroMoE v1.0.0 Head-to-Head Competitor Benchmark")
    ap.add_argument("--engine", choices=["mlx-lm", "vllm", "endpoint"], required=True)
    ap.add_argument("--model", required=True, help="HF repo ID or model identifier")
    ap.add_argument("--endpoint", default=None, help="OpenAI /v1 URL when --engine=endpoint (e.g. llama-server)")
    ap.add_argument("--suites", default="all", help="Comma-separated suites or 'all'")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    s_names = list(PUBLIC_SUITES) if args.suites.strip().lower() == "all" else [
        s.strip() for s in args.suites.split(",") if s.strip()
    ]
    if args.engine == "mlx-lm":
        rep = run_mlx_lm_suites(args.model, suite_names=s_names, limit=args.limit, max_new_tokens=args.max_tokens)
    elif args.engine == "vllm":
        rep = run_vllm_suites(
            args.model,
            suite_names=s_names,
            limit=args.limit,
            max_new_tokens=args.max_tokens,
            max_model_len=args.max_model_len,
            quantization=args.quantization,
        )
    else:
        if not args.endpoint:
            raise ValueError("--endpoint is required when --engine=endpoint")
        suites_out = {}
        for s_name in s_names:
            samples = load_suite_samples(s_name, limit=args.limit)
            summ = run_suite_endpoint(
                args.endpoint, samples, suite_name=s_name, model_name=args.model, max_new_tokens=args.max_tokens
            )
            suites_out[s_name] = asdict(summ)
        rep = {"engine": "openai-endpoint", "endpoint": args.endpoint, "model": args.model, "suites": suites_out}

    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Saved competitor benchmark report -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
