"""Reproducible ZeroMoE v1.0.0 Quality (`WikiText-2 PPL`), Parity, Self-Speculation & Speed Suite.

Evaluates on a `.zmoe` slab (e.g., `Qwen3.6-35B-A3B` or `OLMoE-1B-7B`):
1. Standard `WikiText-2` (`wikitext-2-raw-v1` test split, >=100K tokens) perplexity across:
   - `Profile L` (Full 4-bit, `4.50 b/w`)
   - `Profile N` (Nested `2+2` Exact-4bit: `Hi-2.5b` in HBM + `Lo-2.0b` in pinned host UVA)
   - `Profile M` (Mixed `4/2-bit` `25/75` Zipf, `2.50 b/w`)
   - `Profile S` (Compact `2.50 b/w` `Hi-only`, `0%` 4-bit)
2. `Nested 2+2` (`Profile N`) `BitPlane-Hi -> Full-4bit` self-speculation acceptance rate & `tpv`
   (zero external draft model) + `P4` (`RoutingMemoTable`) repeated-code routing Jaccard similarity.
3. Exact 128-token greedy parity (`1-tok` vs `off` vs `expert`) and 5-suite agentic throughput
   (`HumanEval`, `MT-Bench`, `SPEED-Bench`, `Zeta-Edit`, `SWE-MultiTurn`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from zeromoe.bench.datasets import load_suite_samples
from zeromoe.bench.runner import PUBLIC_SUITES, run_suite_inprocess
from zeromoe.kernels import HAS_TORCH
from zeromoe.models.registry import HybridMoEModel
from zeromoe.serve.tokenizer_jinja import SlabTokenizer
from zeromoe.speculate import MoESpecEngine, compute_routing_jaccard

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

WIKITEXT2_PARQUET_URLS = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/"
    "wikitext-2-raw-v1/test/0000.parquet",
)


def load_wikitext2_test_text(cache_path: Path = Path("/tmp/wikitext2_test_raw.txt")) -> str:
    """Download standard `Salesforce/wikitext` (`wikitext-2-raw-v1` test split) text (~1.3 MB, ~300K tokens)."""
    if cache_path.exists() and cache_path.stat().st_size > 500_000:
        return cache_path.read_text(encoding="utf-8")

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(row["text"] for row in ds if row.get("text"))
        cache_path.write_text(text, encoding="utf-8")
        return text
    except Exception:
        pass

    pq_path = cache_path.with_suffix(".parquet")
    urllib.request.urlretrieve(WIKITEXT2_PARQUET_URLS[0], str(pq_path))
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pq.read_table(str(pq_path), columns=["text"])
        lines = [str(x) for x in table.column("text").to_pylist() if x]
    except Exception:
        import pandas as pd  # type: ignore[import-not-found]

        df = pd.read_parquet(str(pq_path), columns=["text"])
        lines = [str(x) for x in df["text"].tolist() if x]
    text = "\n\n".join(lines)
    cache_path.write_text(text, encoding="utf-8")
    return text


def evaluate_chunked_ppl(
    model: HybridMoEModel,
    token_ids: list[int],
    *,
    seq_len: int = 1024,
    max_tokens: int = 131072,
) -> dict[str, Any]:
    """Standard non-overlapping `seq_len` chunked teacher-forced perplexity over `>= 100K` tokens."""
    usable = min(len(token_ids), int(max_tokens))
    n_chunks = usable // seq_len
    if n_chunks < 1:
        raise ValueError(f"Corpus too short ({len(token_ids)} tokens) for seq_len={seq_len}")

    total_nll = 0.0
    total_scored = 0
    t0 = time.perf_counter()
    for c_idx in range(n_chunks):
        chunk = token_ids[c_idx * seq_len : (c_idx + 1) * seq_len]
        model.reset_cache()
        logits = model.forward(chunk)
        n_pred = len(chunk) - 1
        if model.backend == "mlx":
            import mlx.core as mx

            lf = logits[:-1].astype(mx.float32)
            log_probs = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
            targets = mx.array(chunk[1:], dtype=mx.int32)[:, None]
            nll_sum = float((-mx.sum(mx.take_along_axis(log_probs, targets, axis=-1))).item())
        else:
            lf = logits[:-1].to(torch.float32)
            targets = torch.tensor(chunk[1:], device=lf.device, dtype=torch.int64)
            nll_sum = float(F.cross_entropy(lf, targets, reduction="sum").item())
        total_nll += nll_sum
        total_scored += n_pred
    elapsed_s = time.perf_counter() - t0
    mean_nll = total_nll / max(1, total_scored)
    ppl = math.exp(min(20.0, mean_nll))
    return {
        "ppl": round(ppl, 4),
        "mean_nll": round(mean_nll, 6),
        "evaluated_tokens": total_scored,
        "seq_len": seq_len,
        "num_chunks": n_chunks,
        "eval_seconds": round(elapsed_s, 2),
        "eval_tok_per_sec": round(total_scored / max(1e-6, elapsed_s), 1),
    }


def _vram_gib() -> float:
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.synchronize()
        return round(torch.cuda.memory_allocated() / (1024**3), 2)
    return 0.0


def _free_model() -> None:
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _prefix_match(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


def measure_p4_routing_jaccard(model: HybridMoEModel, tok: SlabTokenizer) -> dict[str, Any]:
    """Measure layer-wise expert routing Jaccard similarity on repeated code spans (`P4` hypothesis)."""
    code_span = (
        "def binary_search_range(arr: list[int], target: int) -> tuple[int, int]:\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo, hi\n"
    )
    prefix_a = "Review the following Python helper from utils/search.py:\n```python\n"
    bridge = "```\nNow rewrite the unmodified reference helper verbatim before adding unit tests:\n```python\n"
    ids_a = tok.encode(prefix_a)
    ids_span = tok.encode(code_span)
    ids_b = tok.encode(bridge)
    full_ids = ids_a + ids_span + ids_b + ids_span
    span_len = len(ids_span)
    off1 = len(ids_a)
    off2 = len(ids_a) + span_len + len(ids_b)

    model.reset_cache()
    traces = model.set_router_record(True)
    try:
        _ = model.forward(full_ids)
    finally:
        model.set_router_record(False)

    per_layer_jacc: list[float] = []
    per_layer_top4_recall: list[float] = []
    for l_idx in range(len(model.blocks)):
        chunks = [
            (t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)).reshape(-1, model.manifest.top_k)
            for t in traces[l_idx]
        ]
        all_r = np.concatenate(chunks, axis=0)
        r1 = all_r[off1 : off1 + span_len]
        r2 = all_r[off2 : off2 + span_len]
        j_list = [compute_routing_jaccard(r1[t].tolist(), r2[t].tolist()) for t in range(span_len)]
        # Also union recall across 6-token speculative windows (what `lookup_tree_cold_experts` actually prefetches!)
        rec_list = []
        for w0 in range(0, max(1, span_len - 6), 4):
            u1 = set(r1[w0 : w0 + 6, :4].reshape(-1).tolist())
            u2 = set(r2[w0 : w0 + 6].reshape(-1).tolist())
            rec_list.append(len(u1 & u2) / float(max(1, len(u2))))
        per_layer_jacc.append(float(np.mean(j_list)))
        per_layer_top4_recall.append(float(np.mean(rec_list)))

    n_l = len(per_layer_jacc)
    deep_start = n_l // 2
    return {
        "span_tokens": span_len,
        "mean_token_jaccard_all_layers": round(float(np.mean(per_layer_jacc)), 4),
        "mean_token_jaccard_shallow_half": round(float(np.mean(per_layer_jacc[:deep_start])), 4),
        "mean_token_jaccard_deep_half": round(float(np.mean(per_layer_jacc[deep_start:])), 4),
        "mean_window6_top4_union_recall": round(float(np.mean(per_layer_top4_recall)), 4),
    }


def run_mode_parity_and_suites(
    slab: str,
    tok: SlabTokenizer,
    *,
    mode_name: str,
    load_kwargs: dict[str, Any],
    run_suites: bool = True,
    suite_limit: int = 4,
    parity_tokens: int = 128,
    test_bitplane_self_spec: bool = False,
) -> dict[str, Any]:
    """Load `HybridMoEModel` in a given profile/tier config, verify 128-tok parity, and benchmark 5 suites."""
    model = HybridMoEModel.from_zmoe(slab, **load_kwargs)
    if model.backend == "torch":
        model.enable_selective_cold_cache()
        model.enable_cuda_graph_decode(max_seq_len=8192, max_spec_m=12)
    vram_gb = _vram_gib()

    parity_prompt = tok.encode(
        tok.render_chat_prompt(
            [
                {
                    "role": "user",
                    "content": (
                        "Implement an iterative Tarjan strongly connected components algorithm in Python "
                        "with type annotations and complexity analysis."
                    ),
                }
            ]
        )
    )
    eos_ids = set(tok.eos_token_ids)

    # Measure exact numerical batch-invariance (`max_logit_diff` between M=1 sequential and M=4 batched verify)
    probe_4 = parity_prompt[-4:]
    model.reset_cache()
    _ = model.forward(parity_prompt[:-4])
    lg_m4 = model.forward(probe_4)
    model.reset_cache()
    _ = model.forward(parity_prompt[:-4])
    lg_m1_list = [model.forward([t])[0] for t in probe_4]
    if model.backend == "mlx":
        import mlx.core as mx

        mx.eval(lg_m4, *lg_m1_list)
        m1_stk = np.stack([np.asarray(x, dtype=np.float32) for x in lg_m1_list])
        diff_arr = np.abs(np.asarray(lg_m4, dtype=np.float32) - m1_stk)
    else:
        lg_m1_th = torch.stack(lg_m1_list, dim=0)
        diff_arr = (lg_m4.float() - lg_m1_th.float()).abs().detach().cpu().numpy()
    max_logit_diff = round(float(np.max(diff_arr)), 6)
    mean_logit_diff = round(float(np.mean(diff_arr)), 6)

    model.set_deterministic(True)
    eng_1tok = MoESpecEngine(
        model,
        max_draft_tokens=0,
        enable_suffix_automaton=False,
        enable_dflash=False,
        enable_native_mtp=False,
        enable_rss_fallback=False,
        tree_mode="off",
    )
    # Warmup 1-tok graph
    _ = eng_1tok.generate(parity_prompt[:16], max_new_tokens=4, eos_token_ids=eos_ids, use_radix_cache=False)
    r_1tok = eng_1tok.generate(
        parity_prompt, max_new_tokens=parity_tokens, eos_token_ids=eos_ids, use_radix_cache=False
    )

    out: dict[str, Any] = {
        "mode": mode_name,
        "vram_gib": vram_gb,
        "hot_slots": model.pool.hot_cap,
        "warm_slots": model.pool.warm_cap,
        "is_nested_4bit": model.is_nested_4bit,
        "max_logit_diff_m1_vs_m4": max_logit_diff,
        "mean_logit_diff_m1_vs_m4": mean_logit_diff,
        "parity_tokens_target": len(r_1tok.output_tokens),
        "decode_1tok_tok_s": r_1tok.tok_per_sec,
        "ref_1tok_tokens": r_1tok.output_tokens,
    }

    if test_bitplane_self_spec and model.is_nested_4bit:
        eng_bp = MoESpecEngine(
            model,
            max_draft_tokens=5,
            max_rss_draft_tokens=4,
            enable_suffix_automaton=False,
            enable_dflash=False,
            enable_native_mtp=False,
            enable_rss_fallback=True,
            adaptive_survival_gate=False,
            tree_mode="off",
        )
        _ = eng_bp.generate(parity_prompt[:16], max_new_tokens=32, eos_token_ids=eos_ids, use_radix_cache=False)
        r_bp = eng_bp.generate(
            parity_prompt, max_new_tokens=parity_tokens, eos_token_ids=eos_ids, use_radix_cache=False
        )
        m_bp = _prefix_match(r_bp.output_tokens, r_1tok.output_tokens)
        accept_rate = r_bp.rss_accepted / float(max(1, r_bp.rss_drafted))
        out["bitplane_hi_self_spec"] = {
            "parity_vs_1tok": f"{m_bp}/{len(r_1tok.output_tokens)}",
            "tok_per_sec": r_bp.tok_per_sec,
            "speedup_vs_1tok": round(r_bp.tok_per_sec / max(1e-6, r_1tok.tok_per_sec), 3),
            "drafted": r_bp.rss_drafted,
            "accepted": r_bp.rss_accepted,
            "acceptance_rate": round(accept_rate, 4),
            "mean_tokens_per_verify": r_bp.mean_tokens_per_verify,
        }

    for t_mode in ("off", "expert"):
        eng = MoESpecEngine(model, tree_mode=t_mode)
        _ = eng.generate(parity_prompt[:16], max_new_tokens=32, eos_token_ids=eos_ids, use_radix_cache=False)
        r_sp = eng.generate(parity_prompt, max_new_tokens=parity_tokens, eos_token_ids=eos_ids, use_radix_cache=False)
        m_len = _prefix_match(r_sp.output_tokens, r_1tok.output_tokens)
        mode_rec: dict[str, Any] = {
            "parity_vs_1tok": f"{m_len}/{len(r_1tok.output_tokens)}",
            "parity_tok_per_sec": r_sp.tok_per_sec,
            "parity_tpv": r_sp.mean_tokens_per_verify,
            "output_tokens": r_sp.output_tokens,
        }
        if run_suites:
            suites_out: dict[str, Any] = {}
            for s_name in PUBLIC_SUITES:
                samples = load_suite_samples(s_name, limit=suite_limit)
                summ = run_suite_inprocess(eng, tok, samples, suite_name=s_name, max_new_tokens=128)
                suites_out[s_name] = asdict(summ)
            mode_rec["suites"] = suites_out
        out[f"tree_{t_mode}"] = mode_rec

    del model
    _free_model()
    return out


def _run_single_ppl_worker(slab: str, label: str, kw_json: str, seq_len: int, max_tokens: int, out_json: str) -> int:
    tok_probe = SlabTokenizer(slab)
    wt_ids = tok_probe.encode(load_wikitext2_test_text())
    kw = json.loads(kw_json)
    m = HybridMoEModel.from_zmoe(slab, **kw)
    v_gb = _vram_gib()
    res = evaluate_chunked_ppl(m, wt_ids, seq_len=seq_len, max_tokens=max_tokens)
    res["vram_gib"] = v_gb
    res["hot_4bit_slots"] = m.pool.hot_cap
    res["warm_slots"] = m.pool.warm_cap
    res["is_nested_4bit"] = m.is_nested_4bit
    payload: dict[str, Any] = {"total_corpus_tokens": len(wt_ids), "label": label, "result": res}
    if label == "Profile_N_Nested_2plus2_Exact_4bit":
        payload["p4_routing_memoization"] = measure_p4_routing_jaccard(m, tok_probe)
    Path(out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    del m
    _free_model()
    return 0


def _run_single_mode_worker(
    slab: str,
    m_name: str,
    kw_json: str,
    run_suites: bool,
    test_bp: bool,
    out_json: str,
) -> int:
    tok_probe = SlabTokenizer(slab)
    rep = run_mode_parity_and_suites(
        slab,
        tok_probe,
        mode_name=m_name,
        load_kwargs=json.loads(kw_json),
        run_suites=run_suites,
        test_bitplane_self_spec=test_bp,
    )
    Path(out_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    import subprocess
    import sys

    ap = argparse.ArgumentParser(description="ZeroMoE v1.0.0 Quality, Parity & Throughput Verification")
    ap.add_argument("slab", help="Path to calibrated .zmoe slab directory")
    ap.add_argument("--out-dir", default="benchmarks/v100", help="Directory for JSON verification artifacts")
    ap.add_argument("--ppl-tokens", type=int, default=131072, help="Number of WikiText-2 test tokens (>=102400)")
    ap.add_argument("--ppl-seq-len", type=int, default=1024, help="Context chunk length for WikiText-2 PPL")
    ap.add_argument("--skip-ppl", action="store_true", help="Skip WikiText-2 PPL evaluation")
    ap.add_argument("--skip-suites", action="store_true", help="Run parity + acceptance only without 5 suites")
    ap.add_argument("--worker-ppl", nargs=3, metavar=("LABEL", "KW_JSON", "OUT_JSON"), default=None)
    ap.add_argument("--worker-mode", nargs=4, metavar=("MODE", "KW_JSON", "TEST_BP", "OUT_JSON"), default=None)
    args = ap.parse_args()

    if args.worker_ppl is not None:
        lbl, kw_s, out_s = args.worker_ppl
        return _run_single_ppl_worker(args.slab, lbl, kw_s, args.ppl_seq_len, args.ppl_tokens, out_s)
    if args.worker_mode is not None:
        m_n, kw_s, bp_s, out_s = args.worker_mode
        return _run_single_mode_worker(args.slab, m_n, kw_s, not args.skip_suites, bp_s == "1", out_s)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slab = args.slab

    if not args.skip_ppl:
        print("[1/3] Evaluating WikiText-2 test perplexity across Profiles L / N / M / S...", flush=True)
        _ = load_wikitext2_test_text()
        ppl_configs: list[tuple[str, dict[str, Any]]] = [
            ("Profile_L_Full_4bit", {"profile": "L"}),
            ("Profile_N_Nested_2plus2_Exact_4bit", {"profile": "N", "mix_hbm_hot_ratio": 0.25}),
            ("Profile_M_Mixed_25_75_2.50bw", {"profile": "M", "mix_hbm_hot_ratio": 0.25}),
            ("Profile_S_Compact_HiOnly_2.50bw", {"profile": "M", "mix_hbm_hot_ratio": 0.0}),
        ]
        ppl_report: dict[str, Any] = {"slab": slab, "total_corpus_tokens": 0, "profiles": {}}
        for label, kw in ppl_configs:
            tmp_p = out_dir / f"_tmp_ppl_{label}.json"
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    __file__,
                    slab,
                    "--ppl-tokens",
                    str(args.ppl_tokens),
                    "--ppl-seq-len",
                    str(args.ppl_seq_len),
                    "--worker-ppl",
                    label,
                    json.dumps(kw),
                    str(tmp_p),
                ],
                check=True,
            )
            w_out = json.loads(tmp_p.read_text(encoding="utf-8"))
            tmp_p.unlink(missing_ok=True)
            ppl_report["total_corpus_tokens"] = w_out["total_corpus_tokens"]
            res = w_out["result"]
            ppl_report["profiles"][label] = res
            print(
                f"      {label}: PPL={res['ppl']} ({res['vram_gib']} GiB VRAM, {res['evaluated_tokens']} tok)",
                flush=True,
            )
            if "p4_routing_memoization" in w_out:
                ppl_report["p4_routing_memoization"] = w_out["p4_routing_memoization"]
                print(f"      P4 Routing Jaccard: {ppl_report['p4_routing_memoization']}", flush=True)

        (out_dir / "quality_wikitext2_and_p4.json").write_text(
            json.dumps(ppl_report, indent=2) + "\n", encoding="utf-8"
        )

    print("[2/3] Running Parity + BitPlane-Hi Self-Speculation + 5-Suite Benchmarks...", flush=True)
    modes: list[tuple[str, dict[str, Any], bool]] = [
        (
            "profile_n_nested_exact4b",
            {"profile": "N", "use_cuda_uva_for_warm": True},
            True,
        ),
        (
            "profile_m_mix25_hbm",
            {"profile": "M", "mix_hbm_hot_ratio": 0.25},
            False,
        ),
        (
            "profile_m_ram_offload_13.5gb",
            {"profile": "M", "vram_budget_gb": 13.5, "use_cuda_uva_for_warm": True},
            False,
        ),
    ]
    for m_name, kw, test_bp in modes:
        print(f"  -> Running {m_name}...", flush=True)
        out_p = out_dir / f"l4_{m_name}.json"
        cmd = [
            sys.executable,
            "-u",
            __file__,
            slab,
            "--worker-mode",
            m_name,
            json.dumps(kw),
            "1" if test_bp else "0",
            str(out_p),
        ]
        if args.skip_suites:
            cmd.append("--skip-suites")
        subprocess.run(cmd, check=True)
        rep = json.loads(out_p.read_text(encoding="utf-8"))
        p_off = rep["tree_off"]["parity_vs_1tok"]
        p_exp = rep["tree_expert"]["parity_vs_1tok"]
        print(f"     {m_name}: VRAM={rep['vram_gib']} GiB, parity off={p_off}, expert={p_exp}", flush=True)
        if "bitplane_hi_self_spec" in rep:
            print(f"     BitPlane-Hi Self-Spec: {rep['bitplane_hi_self_spec']}", flush=True)

    print("[3/3] Complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
