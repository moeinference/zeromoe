#!/usr/bin/env python3
"""Standardized Per-Item A/B Ablation Harness & Cumulative Ledger for ZeroMoE.

Records isolated `BEFORE -> AFTER` impact (`Δ tok/s`, `Δ %`, `Δ step_ms`, `Δ tpv`, `Δ VRAM/RSS`,
`Δ PPL`, `greedy_parity`) for every implemented mechanism and renders a complete Markdown report.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

STANDARD_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "humaneval_lru",
        (
            "Write a clean Python `TieredExpertLRU` class with `get`, `put`, and `hit_rate` "
            "methods, O(1) operations, and full type hints."
        ),
    ),
    (
        "triton_rmsnorm",
        (
            "Write a Triton GPU kernel `_rmsnorm_fwd_kernel` and its PyTorch wrapper "
            "`triton_rmsnorm(x, weight, eps=1e-6)`."
        ),
    ),
    (
        "rust_dijkstra",
        (
            "Implement Dijkstra shortest path in Rust using `BinaryHeap` and adjacency lists, "
            "handling unreachable nodes cleanly."
        ),
    ),
    (
        "ru_moe_explain",
        (
            "Объясни коротко и по делу, почему наивное спекулятивное декодирование замедляет "
            "разреженные MoE-модели при оффлоаде в RAM и на SSD."
        ),
    ),
    (
        "zeta_edit_copy",
        (
            "Refactor this Python class to add `clear()` and `__len__()`:\n"
            "```python\n"
            "class RingBuffer:\n"
            "    def __init__(self, cap: int) -> None:\n"
            "        self.cap = cap\n"
            "        self.buf = [0] * cap\n"
            "        self.head = 0\n"
            "        self.size = 0\n"
            "    def push(self, val: int) -> None:\n"
            "        self.buf[(self.head + self.size) % self.cap] = val\n"
            "        if self.size < self.cap:\n"
            "            self.size += 1\n"
            "        else:\n"
            "            self.head = (self.head + 1) % self.cap\n"
            "```"
        ),
    ),
)


def _git_short_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except Exception:
        return "unknown"


def load_ablation_ledger(ledger_path: str | Path) -> dict[str, Any]:
    path = Path(ledger_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": 1, "entries": []}


def record_ablation_entry(
    ledger_path: str | Path,
    *,
    item_id: str,
    title: str,
    scenario: str,
    before: dict[str, Any],
    after: dict[str, Any],
    kept: bool,
    status: str | None = None,
    commit: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Append or update `(item_id, scenario)` in `ledger_path` and compute isolated & cumulative gains."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_ablation_ledger(path)
    entries: list[dict[str, Any]] = data.setdefault("entries", [])

    b_tps = float(before.get("weighted_tok_s", 0.0))
    a_tps = float(after.get("weighted_tok_s", 0.0))
    delta_tps = round(a_tps - b_tps, 3)
    delta_pct = round(100.0 * (a_tps - b_tps) / b_tps, 2) if b_tps > 1e-9 else 0.0

    # Origin baseline for this scenario is the `before` of the first recorded entry on that scenario
    scen_prev = [e for e in entries if e.get("scenario") == scenario and e.get("item_id") != item_id]
    origin_tps = float(scen_prev[0]["before"]["weighted_tok_s"]) if scen_prev else b_tps
    eff_cum_tps = a_tps if kept else b_tps
    cum_speedup_x = round(eff_cum_tps / origin_tps, 3) if origin_tps > 1e-9 else 1.0
    resolved_status = status or ("KEPT" if kept else "SKIPPED / OPT-IN")

    entry: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": commit or _git_short_sha(),
        "item_id": item_id,
        "title": title,
        "scenario": scenario,
        "kept": bool(kept),
        "status": resolved_status,
        "before": before,
        "after": after,
        "delta_tok_s": delta_tps,
        "delta_pct": delta_pct,
        "origin_tok_s": round(origin_tps, 3),
        "cum_tok_s": round(eff_cum_tps, 3),
        "cum_speedup_x": cum_speedup_x,
        "notes": notes,
    }

    entries = [e for e in entries if not (e.get("item_id") == item_id and e.get("scenario") == scenario)]
    entries.append(entry)
    data["entries"] = entries
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry


def render_markdown_ablation_report(ledger_data: dict[str, Any]) -> str:
    """Render per-item isolated delta + cumulative progression Markdown table from `ledger_data`."""
    entries: list[dict[str, Any]] = ledger_data.get("entries", [])
    header = (
        "| ID | Механизм | Сценарий | До (`tok/s`) | После (`tok/s`) | "
        "Изолированный вклад (`Δ`) | `tpv` (до → после) | Память (`GiB`) | "
        "Parity / PPL | Кумулятивно (`×`) | Статус |"
    )
    lines = [
        "# ZeroMoE — Пообъектный и кумулятивный отчёт по внедрённым механизмам",
        "",
        header,
        "|---|---|---|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for e in entries:
        b = e.get("before", {})
        a = e.get("after", {})
        sign = "+" if e["delta_pct"] >= 0 else ""
        b_tpv = b.get("mean_tpv", "-")
        a_tpv = a.get("mean_tpv", "-")
        mem = a.get("vram_gib", a.get("rss_gib", "-"))
        par = a.get("parity", "-")
        ppl = a.get("ppl")
        qual = f"{par}" + (f" (PPL {ppl})" if ppl is not None else "")
        status = e.get("status") or ("KEPT" if e.get("kept") else "SKIPPED / OPT-IN")
        lines.append(
            f"| `{e['item_id']}` | {e['title']} | `{e['scenario']}` | "
            f"{b.get('weighted_tok_s', 0):.2f} | **{a.get('weighted_tok_s', 0):.2f}** | "
            f"**{sign}{e['delta_pct']:.1f}%** ({sign}{e['delta_tok_s']:.2f}) | "
            f"{b_tpv} → {a_tpv} | {mem} | {qual} | **{e['cum_speedup_x']:.2f}×** | {status} |"
        )
    lines.append("")
    return "\n".join(lines)


def measure_live_scenario(
    slab_dir: Path,
    *,
    scenario: str,
    max_new_tokens: int = 64,
    max_draft_tokens: int = 4,
    tree_mode: str = "off",
    deterministic: bool = False,
    expert_budget: int = 0,
    margin_gate_tau: float = 0.0,
    top_lo_k: int | None = None,
) -> dict[str, Any]:
    """Run standardized warmed 5-prompt benchmark + 1-tok greedy parity + PPL check on local Metal or CUDA."""
    from zeromoe.checkpoints.calibrate import DEFAULT_CALIBRATION_TEXT
    from zeromoe.cli import compute_sequence_ppl
    from zeromoe.models.registry import HybridMoEModel
    from zeromoe.serve.tokenizer_jinja import SlabTokenizer
    from zeromoe.speculate.engine import MoESpecEngine

    is_cuda_ram = scenario == "l4_ram14"
    is_m5_200b = scenario == "m5_200b"
    backend = "torch" if scenario.startswith("l4_") else "mlx"
    vram_b = 14.0 if is_cuda_ram else None
    mem_b = 9.0 if is_m5_200b else None

    model = HybridMoEModel.from_zmoe(
        slab_dir,
        vram_budget_gb=vram_b,
        memory_budget_gb=mem_b,
        backend=backend,
    )
    if top_lo_k is not None and hasattr(model, "set_dynamic_top_lo_k"):
        model.set_dynamic_top_lo_k(top_lo_k)
    model.set_deterministic(deterministic)
    if backend == "torch":
        model.enable_cuda_graph_decode(max_seq_len=2048, max_spec_m=max(8, max_draft_tokens + 2))

    tok = SlabTokenizer(slab_dir, vocab_size=model.vocab_size)
    eval_ids = tok.encode(DEFAULT_CALIBRATION_TEXT)[:192]
    ppl_val = compute_sequence_ppl(model, eval_ids)

    p0 = tok.encode(
        tok.render_chat_prompt([{"role": "user", "content": STANDARD_PROMPTS[0][1]}], add_generation_prompt=True)
    )

    # Reference 1-tok greedy baseline for parity check
    eng_ref = MoESpecEngine(model, max_draft_tokens=0, tree_mode="off")
    eng_ref.generate(p0, max_new_tokens=8, temperature=0.0, eos_token_ids=tok.eos_token_ids, use_radix_cache=False)
    ref_outs: dict[str, list[int]] = {}
    prompts_use = STANDARD_PROMPTS[:2] if is_m5_200b else STANDARD_PROMPTS
    eff_tokens = min(32, max_new_tokens) if is_m5_200b else max_new_tokens
    for pname, ptxt in prompts_use:
        pids = tok.encode(tok.render_chat_prompt([{"role": "user", "content": ptxt}], add_generation_prompt=True))
        r1 = eng_ref.generate(
            pids,
            max_new_tokens=eff_tokens,
            temperature=0.0,
            eos_token_ids=tok.eos_token_ids,
            use_radix_cache=False,
        )
        ref_outs[pname] = list(r1.output_tokens)

    eng_kwargs: dict[str, Any] = {
        "max_draft_tokens": max_draft_tokens,
        "tree_mode": tree_mode,
        "expert_budget": expert_budget,
    }
    if margin_gate_tau > 0.0:
        eng_kwargs["margin_gate_tau"] = margin_gate_tau
    eng = MoESpecEngine(model, **eng_kwargs)
    # Pre-warm all speculative buckets AFTER `MoESpecEngine` init (which may calibrate & reset CUDA graphs)
    if backend == "torch" and getattr(model, "_cg_enabled", False) and max_draft_tokens > 0:
        model.reset_cache()
        lg_w, _ = model.forward_with_hidden(p0, last_logits_only=True)
        tw0 = int(lg_w[-1].argmax().item())
        for mw in (2, 3, 4, 5, 6, 8):
            if mw <= model._cg_max_spec_m:
                model.begin_speculative()
                model.forward_with_hidden([tw0] * mw)
                model.commit_speculative(0, mw)
    eng.generate(p0, max_new_tokens=12, temperature=0.0, eos_token_ids=tok.eos_token_ids, use_radix_cache=False)
    if backend == "torch":
        import torch

        if eng.mtp_runner is not None and eng.mtp_runner._can_use_mtp_cuda_graph(5):
            for b_top in (1, 4):
                if b_top not in eng.mtp_runner._cg_mtp_entries:
                    eng.mtp_runner._capture_mtp_cuda_graph(b_top)
            for s_l in (1, 2, 3, 4, 5):
                if s_l not in eng.mtp_runner._cg_mtp_ingest_entries:
                    eng.mtp_runner._capture_mtp_ingest_cuda_graph(s_l)
        torch.cuda.synchronize()

    tot_tok = 0
    tot_sec = 0.0
    tpvs: list[float] = []
    exact = 0
    for pname, ptxt in prompts_use:
        pids = tok.encode(tok.render_chat_prompt([{"role": "user", "content": ptxt}], add_generation_prompt=True))
        eng.state_cache.clear()
        t0 = time.perf_counter()
        res = eng.generate(
            pids,
            max_new_tokens=eff_tokens,
            temperature=0.0,
            eos_token_ids=tok.eos_token_ids,
            use_radix_cache=False,
        )
        if backend == "torch":
            import torch

            torch.cuda.synchronize()
        sec = max(1e-6, float(res.decode_ms) / 1000.0 if res.decode_ms > 0 else (time.perf_counter() - t0))
        seq = list(res.output_tokens)
        if seq == ref_outs[pname]:
            exact += 1
        tot_tok += len(seq)
        tot_sec += sec
        tpvs.append(float(res.mean_tokens_per_verify))

    out_metrics: dict[str, Any] = {
        "weighted_tok_s": round(tot_tok / max(1e-6, tot_sec), 2),
        "mean_tpv": round(float(np.mean(tpvs)), 3),
        "ppl": round(float(ppl_val), 4),
        "parity": f"{exact}/{len(prompts_use)}",
    }
    if backend == "torch":
        import torch

        out_metrics["vram_gib"] = round(torch.cuda.memory_allocated() / (1024.0**3), 2)
    else:
        import mlx.core as mx

        out_metrics["rss_gib"] = round(float(mx.get_active_memory()) / (1024.0**3), 2)
    return out_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Record or measure a ZeroMoE per-item A/B ablation step.")
    ap.add_argument("--ledger", default="benchmarks/v100/ablation_ledger.json")
    ap.add_argument("--render-md", default=None, help="Optional output Markdown report path")
    ap.add_argument("--slab", default=None, help="Optional .zmoe slab path for live measurement")
    ap.add_argument("--scenario", default="m5_35b", choices=["l4_full", "l4_ram14", "m5_35b", "m5_200b"])
    ap.add_argument("--item-id", default=None)
    ap.add_argument("--title", default="")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-draft", type=int, default=4)
    ap.add_argument("--tree-mode", default="off", choices=["off", "expert", "prob"])
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--expert-budget", type=int, default=0)
    ap.add_argument("--margin-gate-tau", type=float, default=0.0)
    ap.add_argument("--top-lo-k", type=int, default=None)
    ap.add_argument("--dump-metrics-out", default=None, help="Run measurement only and write metrics JSON")
    ap.add_argument("--before-json", default=None, help="Record entry comparing before-json against live/after-json")
    ap.add_argument("--after-json", default=None)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    if args.dump_metrics_out:
        assert args.slab is not None, "--slab required with --dump-metrics-out"
        m = measure_live_scenario(
            Path(args.slab),
            scenario=args.scenario,
            max_new_tokens=args.max_tokens,
            max_draft_tokens=args.max_draft,
            tree_mode=args.tree_mode,
            deterministic=args.deterministic,
            expert_budget=args.expert_budget,
            margin_gate_tau=args.margin_gate_tau,
            top_lo_k=args.top_lo_k,
        )
        Path(args.dump_metrics_out).write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(m, indent=2))
        return 0

    if args.item_id and args.before_json:
        b = json.loads(Path(args.before_json).read_text(encoding="utf-8"))
        if args.after_json:
            a = json.loads(Path(args.after_json).read_text(encoding="utf-8"))
        else:
            assert args.slab is not None
            a = measure_live_scenario(
                Path(args.slab),
                scenario=args.scenario,
                max_new_tokens=args.max_tokens,
                max_draft_tokens=args.max_draft,
                tree_mode=args.tree_mode,
                deterministic=args.deterministic,
                expert_budget=args.expert_budget,
                margin_gate_tau=args.margin_gate_tau,
                top_lo_k=args.top_lo_k,
            )
        kept = float(a["weighted_tok_s"]) >= float(b["weighted_tok_s"])
        ent = record_ablation_entry(
            args.ledger,
            item_id=args.item_id,
            title=args.title or args.item_id,
            scenario=args.scenario,
            before=b,
            after=a,
            kept=kept,
            notes=args.notes,
        )
        print(json.dumps(ent, indent=2, ensure_ascii=False))

    if args.render_md:
        data = load_ablation_ledger(args.ledger)
        Path(args.render_md).write_text(render_markdown_ablation_report(data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
