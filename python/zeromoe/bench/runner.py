"""Standard Verifiable Benchmark Runner (`HumanEval`, `MT-Bench`, `SPEED-Bench`, `Zeta`, `SWE-Multiturn`).

Runs identical prompts, token budgets, and timing methodology either in-process on `ZeroMoE` (`MoESpecEngine`)
or against any external `/v1` OpenAI SSE endpoint (`trymirai/uzu`, `llama-server`, `mlx-lm`, `vLLM`).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from zeromoe.bench.datasets import BenchmarkSample, load_suite_samples
from zeromoe.bench.openai_client import query_openai_chat_sse
from zeromoe.serve.tokenizer_jinja import SlabTokenizer
from zeromoe.speculate import MoESpecEngine

PUBLIC_SUITES = ("humaneval", "mt-bench", "speed-bench", "zeta-edit", "swe-multiturn")


@dataclass
class TurnBenchmarkRecord:
    sample_id: str
    category: str
    turn_idx: int
    prompt_tokens: int
    prefill_matched_tokens: int
    completion_tokens: int
    ttft_ms: float
    decode_ms: float
    total_ms: float
    decode_tok_s: float
    tokens_per_verify: float


@dataclass
class SuiteBenchmarkSummary:
    suite: str
    dataset_revision: str
    target: str
    mode: str
    num_samples: int
    num_turns: int
    total_completion_tokens: int
    mean_ttft_ms: float
    p50_ttft_ms: float
    mean_decode_tok_s: float
    weighted_decode_tok_s: float
    mean_tokens_per_verify: float
    prefix_cache_hit_pct: float
    total_wall_s: float
    records: list[TurnBenchmarkRecord] = field(default_factory=list)


@dataclass
class StandardBenchmarkReport:
    target: str
    mode: str
    max_new_tokens: int
    suites: list[SuiteBenchmarkSummary] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def to_markdown(self) -> str:
        hdr = (
            "| suite | rev | turns | out tok | TTFT p50 (ms) | decode tok/s (weighted) | decode tok/s (mean) "
            "| tok/verify | prefix hit % | JCT (s) |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        rows = [
            f"| `{s.suite}` | `{s.dataset_revision}` | {s.num_turns} | {s.total_completion_tokens} | "
            f"{s.p50_ttft_ms:.1f} | **{s.weighted_decode_tok_s:.2f}** | {s.mean_decode_tok_s:.2f} | "
            f"{s.mean_tokens_per_verify:.2f} | {s.prefix_cache_hit_pct:.1f}% | {s.total_wall_s:.2f} |"
            for s in self.suites
        ]
        return hdr + "\n".join(rows)


def _summarize_suite(
    suite: str,
    dataset_rev: str,
    target: str,
    mode: str,
    num_samples: int,
    records: list[TurnBenchmarkRecord],
    wall_s: float,
) -> SuiteBenchmarkSummary:
    total_out = sum(r.completion_tokens for r in records)
    total_dec_s = sum(max(0, r.completion_tokens - 1) / r.decode_tok_s for r in records if r.decode_tok_s > 0)
    total_dec_toks = sum(max(0, r.completion_tokens - 1) for r in records if r.decode_tok_s > 0)
    weighted_tok_s = (total_dec_toks / total_dec_s) if total_dec_s > 0 else 0.0

    ttfts = [r.ttft_ms for r in records] or [0.0]
    tok_rates = [r.decode_tok_s for r in records if r.decode_tok_s > 0] or [0.0]
    tpvs = [r.tokens_per_verify for r in records] or [1.0]

    total_prompt = sum(r.prompt_tokens for r in records)
    total_matched = sum(r.prefill_matched_tokens for r in records)
    hit_pct = (100.0 * total_matched / total_prompt) if total_prompt > 0 else 0.0

    return SuiteBenchmarkSummary(
        suite=suite,
        dataset_revision=dataset_rev,
        target=target,
        mode=mode,
        num_samples=num_samples,
        num_turns=len(records),
        total_completion_tokens=total_out,
        mean_ttft_ms=round(float(statistics.fmean(ttfts)), 2),
        p50_ttft_ms=round(float(statistics.median(ttfts)), 2),
        mean_decode_tok_s=round(float(statistics.fmean(tok_rates)), 2),
        weighted_decode_tok_s=round(weighted_tok_s, 2),
        mean_tokens_per_verify=round(float(statistics.fmean(tpvs)), 3),
        prefix_cache_hit_pct=round(hit_pct, 1),
        total_wall_s=round(wall_s, 3),
        records=records,
    )


def run_suite_inprocess(
    engine: MoESpecEngine,
    tok: SlabTokenizer,
    samples: list[BenchmarkSample],
    *,
    suite_name: str,
    max_new_tokens: int = 128,
) -> SuiteBenchmarkSummary:
    """Run a public benchmark suite directly in-process on `MoESpecEngine`."""
    eos_ids = set(tok.eos_token_ids) if getattr(tok, "eos_token_ids", None) else None
    # Untimed warmup so CUDAGraph bucket captures / Metal shaders never pollute Turn 1 TTFT or decode
    if samples:
        w_prompt = tok.encode(tok.render_chat_prompt([{"role": "user", "content": samples[0].turns[0]}]))
        w_ids = w_prompt[: min(len(w_prompt), 64)]
        if getattr(engine.model, "_cg_enabled", False):
            engine.model.reset_cache()
            engine.model.forward(w_ids)
            for m in (1, 2, 4, 6, 8, 12):
                if m <= getattr(engine.model, "_cg_max_spec_m", 12):
                    engine.model.begin_speculative()
                    engine.model.forward([w_ids[-1]] * m)
                    engine.model.commit_speculative(0, m)
        engine.generate(w_ids, max_new_tokens=8, eos_token_ids=eos_ids)
        engine.state_cache.clear()

    records: list[TurnBenchmarkRecord] = []
    t_wall0 = time.perf_counter()
    for sample in samples:
        messages: list[dict[str, Any]] = []
        seed_ids = tok.encode(sample.seed_reference_text) if sample.seed_reference_text else None
        if len(sample.turns) == 1:
            engine.state_cache.clear()
        for t_idx, user_turn in enumerate(sample.turns):
            messages.append({"role": "user", "content": user_turn})
            rendered = tok.render_chat_prompt(messages, tools=sample.tools)
            p_ids = tok.encode(rendered)
            t0 = time.perf_counter()
            res = engine.generate(
                p_ids,
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_ids,
                seed_reference_tokens=seed_ids,
                use_radix_cache=True,
            )
            tot_ms = (time.perf_counter() - t0) * 1000.0
            reply = tok.decode(res.output_tokens)
            messages.append({"role": "assistant", "content": reply})
            records.append(
                TurnBenchmarkRecord(
                    sample_id=sample.sample_id,
                    category=sample.category,
                    turn_idx=t_idx,
                    prompt_tokens=len(p_ids),
                    prefill_matched_tokens=res.prefill_matched_tokens,
                    completion_tokens=len(res.output_tokens),
                    ttft_ms=res.prefill_ms,
                    decode_ms=res.decode_ms,
                    total_ms=round(tot_ms, 2),
                    decode_tok_s=res.tok_per_sec,
                    tokens_per_verify=res.mean_tokens_per_verify,
                )
            )
    wall_s = time.perf_counter() - t_wall0
    rev = samples[0].dataset_revision if samples else "empty"
    mode = "zeromoe-1tok" if engine.max_draft_tokens == 0 else f"zeromoe-spec ({engine.survival_policy.regime})"
    return _summarize_suite(suite_name, rev, engine.model.manifest.model_id, mode, len(samples), records, wall_s)


def run_suite_endpoint(
    endpoint: str,
    samples: list[BenchmarkSample],
    *,
    suite_name: str,
    model_name: str | None = None,
    max_new_tokens: int = 128,
) -> SuiteBenchmarkSummary:
    """Run the exact same public benchmark suite over HTTP `/v1/chat/completions` SSE."""
    if samples:
        query_openai_chat_sse(
            endpoint,
            [{"role": "user", "content": "Warmup ping"}],
            model_name=model_name,
            max_tokens=4,
        )

    records: list[TurnBenchmarkRecord] = []
    t_wall0 = time.perf_counter()
    for sample in samples:
        messages: list[dict[str, Any]] = []
        for t_idx, user_turn in enumerate(sample.turns):
            messages.append({"role": "user", "content": user_turn})
            m = query_openai_chat_sse(
                endpoint,
                messages,
                model_name=model_name,
                max_tokens=max_new_tokens,
                tools=sample.tools,
            )
            messages.append({"role": "assistant", "content": m.text})
            records.append(
                TurnBenchmarkRecord(
                    sample_id=sample.sample_id,
                    category=sample.category,
                    turn_idx=t_idx,
                    prompt_tokens=m.prompt_tokens,
                    prefill_matched_tokens=0,
                    completion_tokens=m.completion_tokens,
                    ttft_ms=m.ttft_ms,
                    decode_ms=m.decode_ms,
                    total_ms=m.total_ms,
                    decode_tok_s=m.decode_tok_s,
                    tokens_per_verify=1.0,
                )
            )
    wall_s = time.perf_counter() - t_wall0
    rev = samples[0].dataset_revision if samples else "empty"
    return _summarize_suite(
        suite_name,
        rev,
        model_name or endpoint,
        f"openai-sse ({endpoint})",
        len(samples),
        records,
        wall_s,
    )


def run_standard_benchmark_cli(args: argparse.Namespace) -> int:
    """CLI handler for `zmoe bench --suite ...` (in-process or `--endpoint`)."""
    suite_arg = (args.suite or "humaneval").strip().lower()
    if suite_arg == "roofline-ctx":
        if not args.slab:
            raise ValueError("`--suite roofline-ctx` requires a local `<model>.zmoe` slab path")
        from zeromoe.cli import cmd_bench_agentic

        args.contexts = "1024,4096,16384,32768"
        args.decode_tokens = args.max_tokens
        args.repo = None
        return cmd_bench_agentic(args)

    suite_names = list(PUBLIC_SUITES) if suite_arg == "all" else [suite_arg]
    limit = args.limit if args.limit is not None else 4

    engine: MoESpecEngine | None = None
    tok: SlabTokenizer | None = None
    if not args.endpoint:
        if not args.slab:
            raise ValueError("Provide either `<model>.zmoe` or `--endpoint http://host:port/v1`")
        from zeromoe.cli import _load_engine_and_tok

        engine, tok = _load_engine_and_tok(args)

    summaries: list[SuiteBenchmarkSummary] = []
    for s_name in suite_names:
        samples = load_suite_samples(s_name, limit=limit)
        if args.endpoint:
            summ = run_suite_endpoint(
                args.endpoint,
                samples,
                suite_name=s_name,
                model_name=args.model_name,
                max_new_tokens=args.max_tokens,
            )
        else:
            assert engine is not None and tok is not None
            summ = run_suite_inprocess(
                engine,
                tok,
                samples,
                suite_name=s_name,
                max_new_tokens=args.max_tokens,
            )
        summaries.append(summ)

    target_label = args.endpoint or (engine.model.manifest.model_id if engine is not None else "zeromoe")
    mode_label = summaries[0].mode if summaries else "standard"
    report = StandardBenchmarkReport(
        target=target_label, mode=mode_label, max_new_tokens=args.max_tokens, suites=summaries
    )
    md = report.to_markdown()
    print(md)
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md + "\n", encoding="utf-8")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(report.to_json() + "\n", encoding="utf-8")
    return 0
