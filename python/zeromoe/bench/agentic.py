"""Agentic-coding inference benchmark: batch 1, long contexts, multi-turn prefix reuse.

What a coding agent actually does to an inference engine:
1. A long system prompt with tool schemas.
2. Many tool results (file reads) appended turn after turn, so the context grows to 16k-64k tokens.
3. After every tool result the model must answer fast: time-to-first-token for the *new* tokens only
   (prefix reuse) and decode speed at the *current* context length.

The trace uses real source files (by default this repository), so token statistics match real code.
For every context checkpoint we report:
- new prefill tokens, TTFT, prefill tok/s (prefix cache reuse across turns);
- decode tok/s without speculation and with speculation, tokens per verify step;
- greedy parity between the two (speculation must be lossless);
- roofline: bytes per decoded token at this context (weights + KV + recurrent state) and % of physics.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from zeromoe.cache.hybrid_state import HybridStateCache
from zeromoe.roofline import BusBandwidth, build_roofline, estimate_token_traffic, measure_bus_bandwidth
from zeromoe.speculate.cascade_engine import CascadedSpecEngine

AGENT_SYSTEM = (
    "You are an autonomous software engineering agent working inside a Python + Rust repository. "
    "You read files with tools, reason about the code, and make minimal, correct edits. "
    "Always read the relevant code before editing. Prefer small diffs. When you edit, output a unified diff. "
    "Never invent APIs that are not present in the files you have read."
)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file (or a line range) from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search the repository for a regex and return matching lines.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a unified diff to the repository.",
            "parameters": {"type": "object", "properties": {"diff": {"type": "string"}}, "required": ["diff"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the test suite (optionally a subset) and return the output.",
            "parameters": {"type": "object", "properties": {"selector": {"type": "string"}}},
        },
    },
]

AGENT_TASK = (
    "Task: add a `--max-context` option to the `zmoe run` CLI that caps the KV cache length. "
    "It must be validated (positive, multiple of 256), passed down to the model loader, and covered by a test. "
    "Start by reading the CLI, the model registry and the attention mixers."
)


@dataclass
class CheckpointResult:
    context_tokens: int
    new_prefill_tokens: int
    ttft_ms: float
    prefill_tok_s: float
    decode_1tok_tok_s: float
    decode_spec_tok_s: float
    spec_tokens_per_verify: float
    spec_speedup: float
    greedy_parity: bool
    generated_tokens: int
    bytes_per_token_mib: float
    kv_mib_per_token: float
    physics_tok_s: float
    pct_physics_1tok: float
    sample: str = ""


@dataclass
class AgenticReport:
    engine: str
    device: str
    model: str
    placement: dict[str, Any]
    bandwidth: dict[str, Any]
    checkpoints: list[CheckpointResult] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def to_markdown(self) -> str:
        head = (
            "| context | new tok | TTFT ms | prefill tok/s | decode 1-tok | decode spec | tok/verify | spec x"
            " | parity | MiB/tok | physics tok/s | % physics |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        )
        rows = [
            f"| {c.context_tokens} | {c.new_prefill_tokens} | {c.ttft_ms:.0f} | {c.prefill_tok_s:.0f} | "
            f"{c.decode_1tok_tok_s:.1f} | {c.decode_spec_tok_s:.1f} | {c.spec_tokens_per_verify:.2f} | "
            f"{c.spec_speedup:.2f} | {'yes' if c.greedy_parity else 'NO'} | {c.bytes_per_token_mib:.0f} | "
            f"{c.physics_tok_s:.0f} | {c.pct_physics_1tok:.0f}% |"
            for c in self.checkpoints
        ]
        return head + "\n".join(rows)


def collect_repo_files(
    root: str | Path, exts: tuple[str, ...] = (".py", ".rs", ".md", ".toml")
) -> list[tuple[str, str]]:
    base = Path(root)
    out: list[tuple[str, str]] = []
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.suffix not in exts:
            continue
        rel = p.relative_to(base).as_posix()
        if any(part.startswith(".") or part in {"target", "__pycache__", "node_modules"} for part in p.parts):
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if txt.strip():
            out.append((rel, txt))
    # Put the files the task is about first, like a real agent would read them.
    prio = ("cli.py", "registry.py", "mixers.py", "hybrid_state.py", "cascade_engine.py")
    out.sort(key=lambda f: (0 if f[0].endswith(prio) else 1, f[0]))
    return out


def _tool_call(path: str, start: int, end: int) -> str:
    args = json.dumps({"path": path, "start_line": start, "end_line": end})
    return f'<tool_call>\n{{"name": "read_file", "arguments": {args}}}\n</tool_call>'


def build_agentic_checkpoints(
    tok: Any,
    files: list[tuple[str, str]],
    targets: list[int],
    *,
    chunk_lines: int = 300,
) -> list[tuple[int, list[int]]]:
    """Grow an agent conversation with real file reads; return `(context_tokens, prompt_ids)` per target."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": AGENT_TASK},
    ]
    pieces: list[tuple[str, int, int, str]] = []
    for path, txt in files:
        lines = txt.splitlines()
        for s in range(0, len(lines), chunk_lines):
            e = min(len(lines), s + chunk_lines)
            pieces.append((path, s + 1, e, "\n".join(lines[s:e])))

    out: list[tuple[int, list[int]]] = []
    t_iter = iter(sorted(targets))
    target = next(t_iter, None)
    for path, s, e, body in pieces:
        if target is None:
            break
        messages.append({"role": "assistant", "content": _tool_call(path, s, e)})
        messages.append({"role": "user", "content": f"<tool_response>\n{body}\n</tool_response>"})
        ids = tok.encode(tok.render_chat_prompt(messages, tools=AGENT_TOOLS))
        while target is not None and len(ids) >= target:
            out.append((len(ids), ids))
            target = next(t_iter, None)
    if target is not None:
        raise ValueError(f"repository too small for context target {target}; pass more files")
    return out


def run_agentic_benchmark(
    model: Any,
    tok: Any,
    *,
    repo_root: str | Path,
    contexts: list[int],
    decode_tokens: int = 128,
    bandwidth: BusBandwidth | None = None,
    model_name: str = "",
    eos_token_ids: set[int] | None = None,
    log: Any = print,
) -> AgenticReport:
    files = collect_repo_files(repo_root)
    checkpoints = build_agentic_checkpoints(tok, files, contexts)
    max_ctx = max(c for c, _ in checkpoints) + decode_tokens + 512

    if model.backend == "torch":
        model.enable_cuda_graph_decode(max_seq_len=((max_ctx + 255) // 256) * 256)

    bw = bandwidth or measure_bus_bandwidth(model.backend, device=model.device)
    cache = HybridStateCache()
    eng_1 = CascadedSpecEngine(model, state_cache=cache, max_draft_tokens=0, enable_native_mtp=False)
    eng_s = CascadedSpecEngine(model, state_cache=cache)

    report = AgenticReport(
        engine="zeromoe",
        device=bw.device_name,
        model=model_name,
        placement={"hot_slots": model.pool.hot_cap, "warm_slots": model.pool.warm_cap, "mode_a": model.is_mode_a},
        bandwidth=asdict(bw),
    )

    # Warm-up on the smallest checkpoint (kernel compilation, graph capture) without timing.
    warm_ids = checkpoints[0][1]
    eng_1.generate(warm_ids, max_new_tokens=8, eos_token_ids=eos_token_ids)
    eng_s.generate(warm_ids, max_new_tokens=8, eos_token_ids=eos_token_ids)
    cache.clear()

    for ctx, ids in checkpoints:
        r1 = eng_1.generate(ids, max_new_tokens=decode_tokens, eos_token_ids=eos_token_ids)
        rs = eng_s.generate(ids, max_new_tokens=decode_tokens, eos_token_ids=eos_token_ids)
        new_tok = ctx - r1.prefill_matched_tokens
        n_cmp = min(len(r1.output_tokens), len(rs.output_tokens))
        parity = r1.output_tokens[:n_cmp] == rs.output_tokens[:n_cmp]
        traffic = estimate_token_traffic(model, context_tokens=ctx)
        roof = build_roofline(bw, traffic)
        eff = roof.efficiency(r1.tok_per_sec)
        res = CheckpointResult(
            context_tokens=ctx,
            new_prefill_tokens=new_tok,
            ttft_ms=round(r1.prefill_ms, 1),
            prefill_tok_s=round(new_tok / max(1e-6, r1.prefill_ms / 1000.0), 1),
            decode_1tok_tok_s=round(r1.tok_per_sec, 2),
            decode_spec_tok_s=round(rs.tok_per_sec, 2),
            spec_tokens_per_verify=round(rs.mean_tokens_per_verify, 3),
            spec_speedup=round(rs.tok_per_sec / max(1e-6, r1.tok_per_sec), 3),
            greedy_parity=parity,
            generated_tokens=len(r1.output_tokens),
            bytes_per_token_mib=round(traffic.device_bytes / 2**20, 1),
            kv_mib_per_token=round(traffic.kv_bytes / 2**20, 1),
            physics_tok_s=roof.overlap_tok_s,
            pct_physics_1tok=eff["pct_of_overlap_physics"],
            sample=tok.decode(r1.output_tokens[:48]),
        )
        report.checkpoints.append(res)
        log(
            f"[agentic] ctx={ctx} new={new_tok} TTFT={res.ttft_ms:.0f}ms prefill={res.prefill_tok_s:.0f} tok/s | "
            f"1-tok {res.decode_1tok_tok_s:.1f} tok/s ({res.pct_physics_1tok:.0f}% physics) | "
            f"spec {res.decode_spec_tok_s:.1f} tok/s (x{res.spec_speedup:.2f}, tpv {res.spec_tokens_per_verify:.2f})"
            f" | parity={parity}"
        )
        _ = time.perf_counter()
    return report
