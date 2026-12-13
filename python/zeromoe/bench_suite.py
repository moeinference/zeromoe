"""Standardized Reproducible `zmoe bench run` Suite (`JSON` Schema, `PPL`/`KLD`, and Deterministic Parity).

Produces self-contained benchmark artifacts containing:
- `git_sha`, `timestamp_utc`, and probed `hardware` (chip/GPU, RAM/VRAM, sustained memory & NVMe GB/s);
- `model` metadata (`family`, `profile`, `effective_bpw`);
- `warmup_ms` strictly excluded from timed prefill/decode runs;
- `runs` (`>= 3` repetitions across requested `--ctx-lengths`) and `runs_summary` (`mean` & `std` for
  `prefill_tok_s`, `decode_tok_s`, `ttft_ms`, `tok_s_per_100gbps`, `tpv`, `peak_vram_mib`, `peak_rss_mib`);
- `parity` (`deterministic_exact_match_ratio`, `prompts_matched`, `prompts_total` against `1-tok` greedy);
- `quality` (`wikitext2_ppl`, `mean_kld_vs_ref` against `Profile L` 4-bit reference).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from zeromoe.checkpoints import ZMoeManifest, normalize_checkpoint_profile, profile_to_runtime_policy
from zeromoe.hw_profile import probe_hardware
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.model_hub import ensure_model_ready
from zeromoe.models.registry import HybridMoEModel
from zeromoe.roofline import measure_bus_bandwidth
from zeromoe.serve.tokenizer_jinja import SlabTokenizer
from zeromoe.speculate import MoESpecEngine

if HAS_MLX:
    import mlx.core as mx

CANONICAL_PARITY_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "humaneval_lru",
        "Write a clean Python `TieredExpertLRU` class with `get`, `put`, and `hit_rate` methods and O(1) operations.",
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
        "Implement Dijkstra shortest path in Rust using `BinaryHeap` and adjacency lists, handling unreachable nodes.",
    ),
    (
        "ru_moe_explain",
        "Explain concisely why naive speculative decoding slows down sparse MoE models when offloading to RAM or SSD.",
    ),
    (
        "zeta_edit_copy",
        (
            "Refactor this Python class to add `clear()` and `__len__()`:\n"
            "```python\nclass RingBuffer:\n    def __init__(self, cap: int) -> None:\n"
            "        self.cap, self.buf, self.head, self.size = cap, [0] * cap, 0, 0\n```"
        ),
    ),
)

DEFAULT_WIKITEXT2_EVAL_TEXT = (
    " = Robert Boulter = \n\n"
    " Robert Boulter is an English film , television and theatre actor . He had a guest @-@ starring role on "
    "the television series The Bill in 2000 . This was followed by a starring role in the play Herons written "
    "by Simon Stephens , which was performed in 2001 at the Royal Court Theatre . He had a guest role in the "
    "television series Judge John Deed in 2002 . In 2004 Boulter landed a role as \" Craig \" in the episode "
    "\" Teddy 's Story \" of the television series The Long Firm ; he starred alongside actors Mark Strong and "
    "Derek Jacobi . He was cast in the 2005 theatre productions of the Philip Ridley play Mercury Fur , which "
    "was performed at the Drum Theatre in Plymouth and the Menier Chocolate Factory in London . \n\n"
)


def _detect_git_sha() -> str:
    repo_dir = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = float(ru) if sys.platform == "darwin" else float(ru) * 1024.0
    return round(rss_bytes / (1024.0**2), 2)


def _reset_peak_vram(backend: str) -> None:
    if backend == "torch" and HAS_TORCH:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    elif backend == "mlx" and HAS_MLX:
        reset_fn = getattr(mx, "reset_peak_memory", None) or getattr(
            getattr(mx, "metal", None), "reset_peak_memory", None
        )
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass


def _peak_vram_mib(backend: str) -> float:
    if backend == "torch" and HAS_TORCH:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024.0**2), 2)
        return 0.0
    if backend == "mlx" and HAS_MLX:
        peak_fn = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
        if callable(peak_fn):
            try:
                return round(float(peak_fn()) / (1024.0**2), 2)
            except Exception:
                return 0.0
    return 0.0


def _mean_std(vals: list[float], *, digits: int = 3) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = float(statistics.fmean(vals))
    s = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
    return {"mean": round(m, digits), "std": round(s, digits)}


def _normalize_bench_profile_tag(tag: str) -> str:
    t = tag.strip().upper()
    if t in ("N-FAST", "N_FAST", "NFAST"):
        return "N-FAST"
    if t == "M3":
        return "M3"
    return normalize_checkpoint_profile(t)


def _to_checkpoint_profile(profile_tag: str) -> str:
    return _normalize_bench_profile_tag(profile_tag)


def compute_effective_bpw(model: HybridMoEModel, profile_tag: str) -> float:
    """Compute physical bits-per-weight (`bpw`) for `model`'s loaded expert tier placement."""
    n_e = max(1, int(model.manifest.num_experts))
    ptag = profile_tag.strip().upper()
    if ptag == "L":
        return 4.5
    if ptag == "N-FAST":
        return 3.5
    if ptag == "N" or getattr(model, "is_nested_4bit", False):
        top_lo = getattr(model, "_dynamic_top_lo_k", None)
        if top_lo is not None and model.manifest.top_k > 0:
            frac = min(1.0, max(0.0, float(top_lo) / float(model.manifest.top_k)))
            return round(2.5 + 2.0 * frac, 2)
        return 4.5
    if ptag == "S" or bool(model.manifest.hi_only) or int(model.pool.hot_cap) == 0:
        return 2.5
    hot_frac = min(1.0, max(0.0, float(model.pool.hot_cap) / float(n_e)))
    cold_bpw = 3.5 if ptag == "M3" else 2.5
    return round(hot_frac * 4.5 + (1.0 - hot_frac) * cold_bpw, 2)


def _release_model_memory(model: Any = None) -> None:
    import gc

    if model is not None:
        if hasattr(model, "_reset_cuda_graphs"):
            model._reset_cuda_graphs()
        model._mtp_observer = None
        model._dflash_observer = None
    gc.collect()
    if HAS_TORCH:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def _load_model_for_profile(
    slab_dir: Path,
    profile_tag: str,
    *,
    backend: str | None = None,
    memory_budget_gb: float | None = None,
    vram_budget_gb: float | None = None,
    cold_ssd: bool = False,
    mix_hbm_ratio: float | None = None,
    max_seq_len: int = 8192,
    no_spec: bool = False,
    deterministic: bool = False,
) -> HybridMoEModel:
    manifest = ZMoeManifest.load(slab_dir)
    ptag = _normalize_bench_profile_tag(profile_tag)
    base_prof = _to_checkpoint_profile(ptag)
    policy = profile_to_runtime_policy(base_prof, fallback_manifest_profile=manifest.profile)

    eff_mix = mix_hbm_ratio
    if eff_mix is None and vram_budget_gb is None:
        if ptag == "S":
            eff_mix = 0.0
        elif ptag in ("M", "M3") and not cold_ssd:
            eff_mix = 0.25

    use_uva = ((vram_budget_gb is not None) or (policy == "nested-4bit")) and (eff_mix is None)
    model = HybridMoEModel.from_zmoe(
        slab_dir,
        profile=base_prof,
        memory_budget_gb=memory_budget_gb,
        vram_budget_gb=vram_budget_gb,
        policy=policy,
        cold_ssd=cold_ssd,
        backend=backend,
        use_cuda_uva_for_warm=use_uva,
        mix_hbm_hot_ratio=eff_mix,
    )
    if ptag == "N-FAST" and hasattr(model, "set_dynamic_top_lo_k"):
        model.set_dynamic_top_lo_k(max(1, manifest.top_k // 2))
    if hasattr(model, "set_deterministic"):
        model.set_deterministic(bool(deterministic))
    if model.backend == "torch":
        if (not no_spec) or (vram_budget_gb is not None):
            model.enable_selective_cold_cache()
        model.enable_cuda_graph_decode(max_seq_len=max_seq_len, max_spec_m=1 if no_spec else 12)
    return model


def _resolve_eval_text(ppl_eval_text: str | None, *, ppl_wikitext2: bool = False) -> tuple[str, str]:
    if ppl_eval_text:
        p = Path(ppl_eval_text)
        if p.is_file():
            return p.read_text(encoding="utf-8"), str(p)
        return ppl_eval_text, "custom_text"
    env_wt = os.environ.get("ZEROMOE_WIKITEXT2_PATH")
    if env_wt and Path(env_wt).is_file():
        return Path(env_wt).read_text(encoding="utf-8"), env_wt
    repo_wt = Path(__file__).resolve().parents[2] / "benchmarks" / "data" / "wikitext2_test.txt"
    if ppl_wikitext2 and repo_wt.is_file():
        return repo_wt.read_text(encoding="utf-8"), str(repo_wt)
    return DEFAULT_WIKITEXT2_EVAL_TEXT, "builtin_wikitext2_excerpt"


def evaluate_ppl_and_logprobs(model: HybridMoEModel, eval_tokens: list[int]) -> tuple[float, np.ndarray]:
    """Compute teacher-forced WikiText-2 PPL and full `[T-1, V]` FP32 log-probability distribution."""
    if len(eval_tokens) < 4:
        eval_tokens = (eval_tokens * 4)[:4] if eval_tokens else [1, 2, 3, 4]
    model.reset_cache()
    logits = model.forward(eval_tokens)
    if model.backend == "mlx":
        lf = logits[:-1].astype(mx.float32)
        log_probs = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
        targets = mx.array(eval_tokens[1:], dtype=mx.int32)[:, None]
        nll = -mx.mean(mx.take_along_axis(log_probs, targets, axis=-1))
        mx.eval(nll, log_probs)
        ppl = round(math.exp(min(20.0, float(nll.item()))), 4)
        return ppl, np.array(log_probs, dtype=np.float32)

    import torch
    import torch.nn.functional as F

    lf = logits[:-1].to(torch.float32)
    log_probs_t = F.log_softmax(lf, dim=-1)
    targets = torch.tensor(eval_tokens[1:], device=lf.device, dtype=torch.int64)
    nll_val = float(F.nll_loss(log_probs_t, targets).item())
    ppl = round(math.exp(min(20.0, nll_val)), 4)
    return ppl, log_probs_t.detach().cpu().numpy().astype(np.float32)


def compute_mean_kld_vs_ref(ref_log_probs: np.ndarray, cur_log_probs: np.ndarray) -> float:
    """Compute mean token-level forward KL divergence `KL(P_ref || P_cur)` in nats/token."""
    if np.array_equal(ref_log_probs, cur_log_probs):
        return 0.0
    ref64 = ref_log_probs.astype(np.float64)
    cur64 = cur_log_probs.astype(np.float64)
    p_ref = np.exp(ref64)
    kld_tok = np.sum(p_ref * (ref64 - cur64), axis=-1)
    return round(max(0.0, float(np.mean(kld_tok))), 6)


def _build_context_prompt_ids(tok: SlabTokenizer, target_len: int) -> list[int]:
    corpus_text = "\n\n".join(txt for _, txt in CANONICAL_PARITY_PROMPTS) + "\n\n" + DEFAULT_WIKITEXT2_EVAL_TEXT
    rendered = tok.render_chat_prompt([{"role": "user", "content": corpus_text}], add_generation_prompt=True)
    base_ids = tok.encode(rendered)
    if not base_ids:
        base_ids = [1]
    reps = (target_len // len(base_ids)) + 2
    tiled = (base_ids * reps)[: max(4, int(target_len))]
    return tiled


def _summarize_run_records(records: list[dict[str, Any]], num_runs: int, ctx_lengths: list[int]) -> dict[str, Any]:
    metrics = (
        "prefill_tok_s",
        "decode_tok_s",
        "ttft_ms",
        "tok_s_per_100gbps",
        "tpv",
        "peak_vram_mib",
        "peak_rss_mib",
    )
    out: dict[str, Any] = {"num_runs": num_runs, "total_samples": len(records), "ctx_lengths": list(ctx_lengths)}
    for m in metrics:
        vals = [float(r[m]) for r in records]
        stat = _mean_std(vals, digits=3)
        if m.startswith("peak_"):
            stat["max"] = round(max(vals) if vals else 0.0, 2)
        out[m] = stat

    by_ctx: dict[str, dict[str, Any]] = {}
    for c_len in ctx_lengths:
        sub = [r for r in records if int(r["ctx_length"]) == int(c_len)]
        c_entry: dict[str, Any] = {"num_runs": len(sub)}
        for m in metrics:
            c_entry[m] = _mean_std([float(r[m]) for r in sub], digits=3)
        by_ctx[str(c_len)] = c_entry
    out["by_ctx_length"] = by_ctx
    return out


def _verify_deterministic_greedy_parity(
    model: HybridMoEModel,
    tok: SlabTokenizer,
    *,
    max_new_tokens: int,
    tree_mode: str = "expert",
    rss_skip_ratio: float = 0.0,
    num_prompts: int = 5,
) -> dict[str, Any]:
    prev_det = bool(getattr(model, "_deterministic", False))
    if hasattr(model, "set_deterministic"):
        model.set_deterministic(True)
    try:
        eng_ref = MoESpecEngine(model, max_draft_tokens=0, tree_mode="off")
        eng_spec = MoESpecEngine(model, tree_mode=tree_mode, rss_skip_ratio=rss_skip_ratio)
        prompts = CANONICAL_PARITY_PROMPTS[: max(1, min(len(CANONICAL_PARITY_PROMPTS), int(num_prompts)))]
        matched = 0
        details: list[dict[str, Any]] = []
        parity_budget = max(4, min(32, int(max_new_tokens)))
        for pid, ptext in prompts:
            p_ids = tok.encode(tok.render_chat_prompt([{"role": "user", "content": ptext}], add_generation_prompt=True))
            r_ref = eng_ref.generate(
                p_ids,
                max_new_tokens=parity_budget,
                temperature=0.0,
                eos_token_ids=tok.eos_token_ids,
                use_radix_cache=False,
            )
            r_spec = eng_spec.generate(
                p_ids,
                max_new_tokens=parity_budget,
                temperature=0.0,
                eos_token_ids=tok.eos_token_ids,
                seed_reference_tokens=[*p_ids, *r_ref.output_tokens[:4]],
                use_radix_cache=False,
            )
            ok = list(r_spec.output_tokens) == list(r_ref.output_tokens)
            if ok:
                matched += 1
            details.append(
                {
                    "prompt_id": pid,
                    "matched": ok,
                    "tokens_compared": len(r_ref.output_tokens),
                }
            )
        tot = len(prompts)
        return {
            "verified": True,
            "deterministic": True,
            "deterministic_exact_match_ratio": round(matched / float(tot), 4) if tot > 0 else 1.0,
            "prompts_matched": matched,
            "prompts_total": tot,
            "prompt_results": details,
        }
    finally:
        if hasattr(model, "set_deterministic"):
            model.set_deterministic(prev_det)


def run_standardized_benchmark(
    model_or_slab: str | Path,
    *,
    profiles: list[str] | tuple[str, ...] = ("M",),
    runs: int = 3,
    ctx_lengths: list[int] | tuple[int, ...] = (512, 4096),
    max_new_tokens: int = 64,
    verify_parity: bool = False,
    ppl_eval_text: str | None = None,
    ppl_wikitext2: bool = False,
    max_eval_tokens: int = 256,
    backend: str | None = None,
    memory_budget_gb: float | None = None,
    vram_budget_gb: float | None = None,
    cold_ssd: bool = False,
    no_spec: bool = False,
    deterministic: bool = False,
    tree_mode: str = "expert",
    rss_skip_ratio: float = 0.0,
    mix_hbm_ratio: float | None = None,
    bandwidth_probe_mib: int = 64,
) -> dict[str, Any]:
    """Execute the standardized reproducible `ZeroMoE` benchmark suite across `profiles` and `ctx_lengths`."""
    num_runs = max(1, int(runs))
    norm_profiles = [_normalize_bench_profile_tag(p) for p in profiles if p.strip()] or ["M"]
    norm_ctxs = [max(4, int(c)) for c in ctx_lengths] or [512]
    max_new = max(2, int(max_new_tokens))

    ensure_prof = "L" if "L" in norm_profiles else _to_checkpoint_profile(norm_profiles[0])
    slab_path = ensure_model_ready(
        str(model_or_slab),
        profile=ensure_prof,
        auto_calibrate=False,
    )
    hw = probe_hardware(probe_dir=slab_path)
    eff_backend = backend or ("mlx" if (HAS_MLX and hw.backend == "mlx") else ("torch" if HAS_TORCH else "cpu"))
    bus_bw = measure_bus_bandwidth(eff_backend, buf_mib=max(16, int(bandwidth_probe_mib)), iters=4)
    mem_bw_gbps = max(1e-3, float(bus_bw.device_mem_gb_s))

    hardware_block = {
        "chip": hw.device_name,
        "device_name": hw.device_name,
        "backend": eff_backend,
        "is_unified_memory": bool(hw.is_unified_memory),
        "host_ram_gib": round(hw.host_ram_bytes / (1024.0**3), 2),
        "vram_gib": round(hw.vram_bytes / (1024.0**3), 2),
        "memory_bandwidth_gbps": round(mem_bw_gbps, 2),
        "host_to_device_bandwidth_gbps": bus_bw.host_to_device_gb_s,
        "nvme_bandwidth_gbps": round(hw.nvme_read_gb_s, 2),
    }

    max_seq = max(8192, ((max(norm_ctxs) + max_new + 256 + 255) // 256) * 256)
    eval_txt, eval_src = _resolve_eval_text(ppl_eval_text, ppl_wikitext2=ppl_wikitext2)

    # Compute Profile L reference log-probabilities once so every profile gets exact `mean_kld_vs_ref`
    ref_log_probs: np.ndarray | None = None
    ref_eval_tokens: list[int] | None = None
    slab_manifest = ZMoeManifest.load(slab_path)
    lo_bin = slab_path / "experts_lo.bin"
    mid_bin = slab_path / "experts_mid.bin"
    has_full_4b = (not slab_manifest.hi_only) and (
        (slab_manifest.numeric_format_version == 2 and mid_bin.exists() and mid_bin.stat().st_size > 0)
        or (slab_manifest.numeric_format_version != 2 and lo_bin.exists() and lo_bin.stat().st_size > 0)
    )
    if (not cold_ssd) and has_full_4b:
        ref_model = _load_model_for_profile(
            slab_path,
            "L",
            backend=eff_backend,
            memory_budget_gb=memory_budget_gb,
            vram_budget_gb=vram_budget_gb,
            cold_ssd=False,
            max_seq_len=max_seq,
            no_spec=True,
            deterministic=deterministic,
        )
        ref_tok = SlabTokenizer(slab_path, vocab_size=ref_model.vocab_size)
        raw_eids = ref_tok.encode(eval_txt)
        if len(raw_eids) < 8:
            raw_eids = (raw_eids * 8)[:8] if raw_eids else [1, 2, 3, 4, 5, 6, 7, 8]
        ref_eval_tokens = raw_eids[: max(8, int(max_eval_tokens))]
        _, ref_log_probs = evaluate_ppl_and_logprobs(ref_model, ref_eval_tokens)
        _release_model_memory(ref_model)
        del ref_model
        _release_model_memory()

    profile_reports: dict[str, dict[str, Any]] = {}
    git_sha = _detect_git_sha()
    ts_utc = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    for prof in norm_profiles:
        model = _load_model_for_profile(
            slab_path,
            prof,
            backend=eff_backend,
            memory_budget_gb=memory_budget_gb,
            vram_budget_gb=vram_budget_gb,
            cold_ssd=cold_ssd,
            mix_hbm_ratio=mix_hbm_ratio,
            max_seq_len=max_seq,
            no_spec=no_spec,
            deterministic=deterministic,
        )
        tok = SlabTokenizer(slab_path, vocab_size=model.vocab_size)
        engine = MoESpecEngine(
            model,
            max_draft_tokens=0 if no_spec else None,
            tree_mode=tree_mode,
            rss_skip_ratio=rss_skip_ratio,
        )

        prompts_by_ctx = {c_len: _build_context_prompt_ids(tok, c_len) for c_len in norm_ctxs}

        # Untimed warmup strictly excluded from all decode & prefill measurements
        t_warm0 = time.perf_counter()
        warm_ctx = min(norm_ctxs)
        warm_ids = prompts_by_ctx[warm_ctx][: min(64, warm_ctx)]
        if getattr(model, "_cg_enabled", False):
            model.reset_cache()
            model.forward(warm_ids)
            use_q1_w = bool(getattr(engine, "use_q1_shadow", False) and getattr(model, "use_q1_shadow", True))
            max_m_cg = getattr(model, "_cg_max_spec_m", 12)
            for m_b in (1, 2, 3, 4, 5, 6, 8, 12):
                if m_b <= max_m_cg:
                    model.begin_speculative()
                    model.forward_with_hidden([warm_ids[-1]] * m_b, greedy_only=use_q1_w)
                    model.commit_speculative(0, m_b)
            # Pre-capture GDN TreeWY commit CUDAGraphs for accepted lengths 1..min(8, max_m_cg) outside timers
            if not no_spec:
                for n_acc_w in range(1, min(9, max_m_cg + 1)):
                    model.reset_cache()
                    model.forward(warm_ids[:8])
                    model.begin_speculative()
                    model.forward_with_hidden([warm_ids[7]] * n_acc_w, greedy_only=use_q1_w)
                    model.commit_speculative_tree(list(range(n_acc_w)), n_acc_w)
        engine.generate(
            warm_ids,
            max_new_tokens=min(8, max_new),
            temperature=0.0,
            use_radix_cache=False,
        )
        engine.state_cache.clear()
        model.reset_cache()
        warmup_ms = round(max(1e-3, (time.perf_counter() - t_warm0) * 1000.0), 3)

        run_records: list[dict[str, Any]] = []
        for c_len in norm_ctxs:
            p_ids = prompts_by_ctx[c_len]
            for r_idx in range(num_runs):
                engine.state_cache.clear()
                model.reset_cache()
                _reset_peak_vram(model.backend)
                res = engine.generate(
                    p_ids,
                    max_new_tokens=max_new,
                    temperature=0.0,
                    use_radix_cache=False,
                )
                prefill_s = max(1e-6, res.prefill_ms / 1000.0)
                prefill_tps = round(len(p_ids) / prefill_s, 2)
                dec_tps = float(res.tok_per_sec)
                bw_norm_tps = round(dec_tps / (mem_bw_gbps / 100.0), 3)
                run_records.append(
                    {
                        "run_idx": r_idx,
                        "ctx_length": c_len,
                        "prompt_tokens": len(p_ids),
                        "output_tokens": len(res.output_tokens),
                        "ttft_ms": round(float(res.prefill_ms), 3),
                        "decode_ms": round(float(res.decode_ms), 3),
                        "prefill_tok_s": prefill_tps,
                        "decode_tok_s": round(dec_tps, 2),
                        "tok_s_per_100gbps": bw_norm_tps,
                        "tpv": round(max(1.0, float(res.mean_tokens_per_verify)), 3),
                        "peak_vram_mib": _peak_vram_mib(model.backend),
                        "peak_rss_mib": _peak_rss_mib(),
                    }
                )

        if ref_eval_tokens is None:
            raw_eids = tok.encode(eval_txt)
            if len(raw_eids) < 8:
                raw_eids = (raw_eids * 8)[:8] if raw_eids else [1, 2, 3, 4, 5, 6, 7, 8]
            ref_eval_tokens = raw_eids[: max(8, int(max_eval_tokens))]

        ppl_val, cur_log_probs = evaluate_ppl_and_logprobs(model, ref_eval_tokens)
        kld_val = (
            compute_mean_kld_vs_ref(ref_log_probs, cur_log_probs)
            if ref_log_probs is not None
            else 0.0
        )

        if verify_parity:
            parity_block = _verify_deterministic_greedy_parity(
                model,
                tok,
                max_new_tokens=max_new,
                tree_mode=tree_mode,
                rss_skip_ratio=rss_skip_ratio,
            )
        else:
            parity_block = {
                "verified": False,
                "deterministic": bool(deterministic),
                "deterministic_exact_match_ratio": None,
                "prompts_matched": 0,
                "prompts_total": 0,
            }

        model_block = {
            "model_id": model.manifest.model_id,
            "family": model.manifest.model_type,
            "profile": prof,
            "effective_bpw": compute_effective_bpw(model, prof),
            "format_version": model.manifest.format_version,
            "num_layers": model.manifest.num_layers,
            "num_experts": model.manifest.num_experts,
            "top_k": model.manifest.top_k,
            "hot_4bit_slots_per_layer": model.pool.hot_cap,
            "warm_2bit_slots_per_layer": model.pool.warm_cap,
        }
        quality_block = {
            "wikitext2_ppl": ppl_val,
            "mean_kld_vs_ref": kld_val,
            "reference_profile": "L" if ref_log_probs is not None else prof,
            "eval_tokens": len(ref_eval_tokens),
            "eval_source": eval_src,
        }
        runs_summary = _summarize_run_records(run_records, num_runs, norm_ctxs)

        profile_reports[prof] = {
            "git_sha": git_sha,
            "timestamp_utc": ts_utc,
            "hardware": hardware_block,
            "model": model_block,
            "warmup_ms": warmup_ms,
            "runs": run_records,
            "runs_summary": runs_summary,
            "parity": parity_block,
            "quality": quality_block,
        }
        _release_model_memory(model)
        del engine
        del tok
        del model
        _release_model_memory()

    primary = profile_reports[norm_profiles[0]]
    return {
        "schema_version": "1.0",
        "git_sha": git_sha,
        "timestamp_utc": ts_utc,
        "hardware": hardware_block,
        "model": primary["model"],
        "warmup_ms": primary["warmup_ms"],
        "runs": primary["runs"],
        "runs_summary": primary["runs_summary"],
        "parity": primary["parity"],
        "quality": primary["quality"],
        "profiles_evaluated": norm_profiles,
        "profile_reports": profile_reports,
    }


def run_bench_cli(args: argparse.Namespace) -> int:
    """CLI handler for `zmoe bench run <model> ...`."""
    target = getattr(args, "target_model", None)
    if not target:
        raise ValueError("Usage: `zmoe bench run <model> [--profiles L,N,M,S] [--runs 3] [--ctx-lengths 512,4096]`")
    raw_profiles = getattr(args, "profiles", None) or getattr(args, "profile", None) or "M"
    profiles = [p.strip() for p in str(raw_profiles).split(",") if p.strip()]
    raw_ctxs = getattr(args, "ctx_lengths", None) or "512,4096"
    ctx_lengths = [int(c.strip()) for c in str(raw_ctxs).split(",") if c.strip()]

    report = run_standardized_benchmark(
        target,
        profiles=profiles,
        runs=int(getattr(args, "runs", 3) or 3),
        ctx_lengths=ctx_lengths,
        max_new_tokens=int(getattr(args, "max_tokens", 64) or 64),
        verify_parity=bool(getattr(args, "verify_parity", False)),
        ppl_eval_text=getattr(args, "ppl_eval_text", None),
        ppl_wikitext2=bool(getattr(args, "ppl_wikitext2", False)),
        backend=getattr(args, "backend", None),
        memory_budget_gb=getattr(args, "memory_budget_gb", None),
        vram_budget_gb=getattr(args, "vram_budget_gb", None),
        cold_ssd=bool(getattr(args, "cold_ssd", False)),
        no_spec=bool(getattr(args, "no_spec", False)),
        deterministic=bool(getattr(args, "deterministic", False)),
        tree_mode=str(getattr(args, "tree_mode", "expert") or "expert"),
        rss_skip_ratio=float(getattr(args, "rss_skip_ratio", 0.0) or 0.0),
        mix_hbm_ratio=getattr(args, "mix_hbm_ratio", None),
    )

    json_text = json.dumps(report, indent=2)
    json_out = getattr(args, "json_out", None)
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json_text + "\n", encoding="utf-8")
    print(json_text)
    return 0


__all__ = [
    "CANONICAL_PARITY_PROMPTS",
    "compute_effective_bpw",
    "compute_mean_kld_vs_ref",
    "evaluate_ppl_and_logprobs",
    "run_bench_cli",
    "run_standardized_benchmark",
]
