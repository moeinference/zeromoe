"""`zmoe` / `zeromoe` Command-Line Interface (`plan | pull | chat | serve | mcp | bench`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from zeromoe.hw_profile import plan_tier_allocation, probe_hardware
from zeromoe.kernels import HAS_MLX
from zeromoe.models.registry import HybridMoEModel
from zeromoe.serve.mcp_stdio import run_mcp_stdio_loop
from zeromoe.serve.raw_http import build_engine_status, serve_http
from zeromoe.serve.tokenizer_jinja import SlabTokenizer
from zeromoe.slab_format import (
    ExpertRecordLayout,
    ZMoeManifest,
    _fast_copy_slab_dir,
    convert_hf_checkpoint_to_zmoe,
    pull_and_build_hf_slab,
)
from zeromoe.speculate.cascade_engine import CascadedSpecEngine

if HAS_MLX:
    import mlx.core as mx


def _resolve_policy(args: argparse.Namespace) -> str:
    if getattr(args, "strict_int4", False):
        return "strict-int4"
    if getattr(args, "turbo", False):
        return "turbo"
    return "auto"


def compute_sequence_ppl(model: HybridMoEModel, eval_tokens: list[int]) -> float:
    """Compute exact teacher-forced perplexity over `eval_tokens` (`len >= 4`)."""
    model.reset_cache()
    logits = model.forward(eval_tokens)
    n_tok = len(eval_tokens) - 1
    if model.backend == "mlx":
        lf = logits[:-1].astype(mx.float32)
        log_probs = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
        targets = mx.array(eval_tokens[1:], dtype=mx.int32)[:, None]
        nll = -mx.mean(mx.take_along_axis(log_probs, targets, axis=-1))
        mx.eval(nll)
        return round(math.exp(min(20.0, float(nll.item()))), 4)

    import torch
    import torch.nn.functional as F

    lf = logits[:-1].to(torch.float32)
    targets = torch.tensor(eval_tokens[1:], device=lf.device, dtype=torch.int64)
    nll = float(F.cross_entropy(lf, targets).item())
    return round(math.exp(min(20.0, nll)) if n_tok > 0 else 1.0, 4)


def _add_runtime_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--memory-budget-gb", type=float, default=None, help="Explicit RAM/VRAM budget in GiB")
    p.add_argument("--strict-int4", action="store_true", help="Force 100% 4-bit cold/warm experts (Hi+Lo merged)")
    p.add_argument("--turbo", action="store_true", help="Enable Post-TopK SSD Tail Budget pruning for cold SSD misses")
    p.add_argument("--cold-ssd", action="store_true", help="Force 0 resident experts (100% cold NVMe SSD benchmark)")
    p.add_argument("--backend", choices=["mlx", "torch"], default=None, help="Override compute backend")


def cmd_plan(args: argparse.Namespace) -> int:
    hw = probe_hardware()
    if args.slab and Path(args.slab).exists() and (Path(args.slab) / "manifest.json").exists():
        m = ZMoeManifest.load(Path(args.slab))
        dense_b = (Path(args.slab) / "dense.safetensors").stat().st_size
        plan = plan_tier_allocation(
            hw,
            num_layers=m.num_layers,
            num_experts=m.num_experts,
            top_k=m.top_k,
            dense_trunk_bytes=dense_b,
            hot_4bit_expert_bytes=m.layout["hot_4bit_expert_bytes"],
            warm_2bit_expert_bytes=m.layout["hi_record_bytes"],
            memory_budget_gb=args.memory_budget_gb,
            strict_int4=args.strict_int4,
        )
        title = m.model_id
    else:
        # Default architectural profile: Qwen3.8-Flash-Next-FP8 (48L, 512E top-10, 2048x768)
        lay = ExpertRecordLayout.from_dims(2048, 768)
        plan = plan_tier_allocation(
            hw,
            num_layers=48,
            num_experts=512,
            top_k=10,
            dense_trunk_bytes=int(3.2 * (1024**3)),
            hot_4bit_expert_bytes=lay.hot_4bit_expert_bytes,
            warm_2bit_expert_bytes=lay.hi_record_bytes,
            memory_budget_gb=args.memory_budget_gb,
            strict_int4=args.strict_int4,
        )
        title = args.slab or "Qwen/Qwen3.8-Flash-Next-FP8 (48L x 512E)"

    print(json.dumps({"target": title, "hardware": asdict(hw), "tier_plan": asdict(plan)}, indent=2))
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    src = Path(args.source)
    out = Path(args.output) if args.output else Path(f"{src.name}.zmoe")
    cdir = Path(args.cache_dir) if args.cache_dir else None
    if src.exists() and src.is_dir():
        cached_slab = (cdir / f"{src.name}.zmoe") if cdir is not None else None
        if cached_slab is not None and (cached_slab / "manifest.json").exists():
            _fast_copy_slab_dir(cached_slab, out)
            manifest = ZMoeManifest.load(out)
            status = "staged_from_cache"
        else:
            manifest = convert_hf_checkpoint_to_zmoe(
                src,
                out,
                delete_shards_after_pack=not args.keep_shards and args.delete_local_shards,
                hi_only=args.hi_only,
            )
            if cached_slab is not None:
                _fast_copy_slab_dir(out, cached_slab)
            status = "converted"
    else:
        manifest = pull_and_build_hf_slab(
            args.source,
            out,
            delete_shards_after_pack=not args.keep_shards,
            cache_dir=cdir,
            hi_only=args.hi_only,
        )
        status = "ready"
    print(json.dumps({"status": status, "slab_dir": str(out), "manifest": asdict(manifest)}, indent=2))
    return 0


def _load_engine_and_tok(args: argparse.Namespace) -> tuple[CascadedSpecEngine, SlabTokenizer]:
    model = HybridMoEModel.from_zmoe(
        args.slab,
        memory_budget_gb=args.memory_budget_gb,
        policy=_resolve_policy(args),
        cold_ssd=args.cold_ssd,
        backend=args.backend,
    )
    tok = SlabTokenizer(args.slab, vocab_size=model.vocab_size)
    engine = CascadedSpecEngine(model)
    return engine, tok


def cmd_chat(args: argparse.Namespace) -> int:
    engine, tok = _load_engine_and_tok(args)
    if args.prompt:
        rendered = tok.render_chat_prompt([{"role": "user", "content": args.prompt}])
        p_ids = tok.encode(rendered)
        res = engine.generate(p_ids, max_new_tokens=args.max_tokens, eos_token_ids=tok.eos_token_ids)
        print(tok.decode(res.output_tokens))
        sys.stderr.write(
            f"\n[ZeroMoE] {res.tok_per_sec:.1f} tok/s | TTFT {res.prefill_ms:.1f} ms | "
            f"{res.mean_tokens_per_verify:.2f} tok/verify\n"
        )
        return 0

    messages: list[dict[str, str]] = []
    for line in sys.stdin:
        user_q = line.strip()
        if not user_q or user_q in ("/exit", "/quit"):
            break
        messages.append({"role": "user", "content": user_q})
        p_ids = tok.encode(tok.render_chat_prompt(messages))
        res = engine.generate(p_ids, max_new_tokens=args.max_tokens, eos_token_ids=tok.eos_token_ids)
        reply = tok.decode(res.output_tokens)
        messages.append({"role": "assistant", "content": reply})
        print(reply, flush=True)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    engine, tok = _load_engine_and_tok(args)
    sys.stderr.write(f"[ZeroMoE] Listening on http://{args.host}:{args.port}/v1 ({engine.model.manifest.model_id})\n")
    asyncio.run(serve_http(engine, tok, host=args.host, port=args.port))
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    engine, tok = _load_engine_and_tok(args)
    run_mcp_stdio_loop(engine, tok)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    engine, tok = _load_engine_and_tok(args)
    code_sample = (
        "class FastLRUCache:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.data: dict[str, int] = {}\n"
        "    def get(self, key: str) -> int | None:\n"
        "        return self.data.get(key)\n"
    )
    prompt_str = tok.render_chat_prompt(
        [{"role": "user", "content": f"Add thread-safety and stats() to:\n```python\n{code_sample}\n```"}]
    )
    p_ids = tok.encode(prompt_str)
    seed_ids = tok.encode(code_sample)

    # 1. Warmup + Cold/First turn
    res_turn1 = engine.generate(
        p_ids,
        max_new_tokens=args.max_tokens,
        seed_reference_tokens=seed_ids,
    )
    # 2. Second turn hitting HybridStateCache Radix+DeltaNet prefix!
    follow_ids = [*p_ids, *res_turn1.output_tokens[:16], *tok.encode("\nNow add clear():\n")]
    res_turn2 = engine.generate(
        follow_ids,
        max_new_tokens=args.max_tokens,
        seed_reference_tokens=seed_ids,
    )

    report: dict[str, Any] = {
        "policy": _resolve_policy(args),
        "turn1": asdict(res_turn1),
        "turn2_multi_turn_agent": asdict(res_turn2),
        "engine_status": build_engine_status(engine),
    }
    if args.verify_ppl:
        eval_ids = (p_ids * 4)[: max(32, min(256, len(p_ids) * 2))]
        report["eval_perplexity"] = compute_sequence_ppl(engine.model, eval_ids)

    text_out = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text_out + "\n", encoding="utf-8")
    print(text_out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zmoe", description="ZeroMoE standalone hierarchical MoE inference engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Probe hardware NVMe/VRAM and compute 3-tier 2+2 expert allocation")
    p_plan.add_argument("slab", nargs="?", default=None, help="Optional .zmoe directory")
    p_plan.add_argument("--memory-budget-gb", type=float, default=None)
    p_plan.add_argument("--strict-int4", action="store_true")
    p_plan.set_defaults(func=cmd_plan)

    p_pull = sub.add_parser("pull", help="Convert HuggingFace repo or local checkpoint into .zmoe 2+2 slab")
    p_pull.add_argument("source", help="HuggingFace repo_id or local checkpoint path")
    p_pull.add_argument("-o", "--output", default=None, help="Target .zmoe output path")
    p_pull.add_argument(
        "--cache-dir",
        default=None,
        help="Persistent .zmoe cache dir (e.g. /content/drive/MyDrive/zmoe_cache) for 16 MiB sequential staging",
    )
    p_pull.add_argument("--keep-shards", action="store_true", help="Do not delete downloaded staging shards")
    p_pull.add_argument("--delete-local-shards", action="store_true", help="Delete local source shards after packing")
    p_pull.add_argument(
        "--hi-only",
        action="store_true",
        help="Pack only 2.50-b/w experts_hi.bin (0-byte experts_lo.bin) to fit 200B-400B giants in half the SSD space",
    )
    p_pull.set_defaults(func=cmd_pull)

    p_chat = sub.add_parser("chat", help="Run single-prompt or interactive CLI session")
    p_chat.add_argument("slab", help="Path to <model>.zmoe directory")
    p_chat.add_argument("-p", "--prompt", default=None, help="Single prompt to run and exit")
    p_chat.add_argument("--max-tokens", type=int, default=128)
    _add_runtime_flags(p_chat)
    p_chat.set_defaults(func=cmd_chat)

    p_serve = sub.add_parser("serve", help="Start zero-commodity /v1 HTTP inference server")
    p_serve.add_argument("slab", help="Path to <model>.zmoe directory")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    _add_runtime_flags(p_serve)
    p_serve.set_defaults(func=cmd_serve)

    p_mcp = sub.add_parser("mcp", help="Start JSON-RPC 2.0 MCP stdio server for Claude Code / OpenCode")
    p_mcp.add_argument("slab", help="Path to <model>.zmoe directory")
    _add_runtime_flags(p_mcp)
    p_mcp.set_defaults(func=cmd_mcp)

    p_bench = sub.add_parser("bench", help="Run coding speed + multi-turn Radix TTFT + SSD/PPL benchmark")
    p_bench.add_argument("slab", help="Path to <model>.zmoe directory")
    p_bench.add_argument("--max-tokens", type=int, default=64)
    p_bench.add_argument("--verify-ppl", action="store_true", help="Evaluate sequence perplexity alongside tok/s")
    p_bench.add_argument("--json-out", default=None, help="Save JSON benchmark report to path")
    _add_runtime_flags(p_bench)
    p_bench.set_defaults(func=cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
