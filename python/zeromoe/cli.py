"""`zmoe` / `zeromoe` CLI (`run | list | top | doctor | plan | pull | calibrate | chat | serve | mcp | bench`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from zeromoe.agent_launchers import SUPPORTED_AGENTS, cmd_agent_launcher
from zeromoe.checkpoints import (
    ExpertRecordLayout,
    ZMoeManifest,
    calibrate_slab_zipf,
    convert_hf_checkpoint_to_zmoe,
    fast_copy_slab_dir,
    normalize_checkpoint_profile,
    pack_dflash_checkpoint_to_zmoe,
    profile_to_runtime_policy,
    pull_and_build_hf_slab,
)
from zeromoe.hw_profile import plan_tier_allocation, probe_hardware
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.model_hub import MODEL_ALIASES, default_models_dir, ensure_model_ready, list_local_slabs
from zeromoe.models.registry import HybridMoEModel
from zeromoe.serve.mcp_stdio import run_mcp_stdio_loop
from zeromoe.serve.raw_http import active_runtime_profile, build_engine_status, serve_http
from zeromoe.serve.tokenizer_jinja import SlabTokenizer
from zeromoe.speculate import MoESpecEngine
from zeromoe.tui_top import run_top_loop

try:
    import readline as _readline  # noqa: F401
except ImportError:  # pragma: no cover
    _readline = None

if HAS_MLX:
    import mlx.core as mx


def _resolve_policy(args: argparse.Namespace, *, manifest_profile: str = "M") -> str:
    if getattr(args, "strict_int4", False):
        return "strict-int4"
    if getattr(args, "nucleus", False):
        return "nucleus"
    if getattr(args, "turbo", False):
        return "turbo"
    prof = getattr(args, "profile", None)
    if prof is not None:
        return profile_to_runtime_policy(prof, fallback_manifest_profile=manifest_profile)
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
    p.add_argument(
        "--profile",
        choices=["L", "N", "N-FAST", "M3", "M", "S", "l", "n", "n-fast", "m3", "m", "s"],
        default=None,
        help="Profile: L (4b) | N (Nested 4b) | N-FAST (2+1+1) | M3 (3.5b) | M (Mixed) | S (2.5b)",
    )
    p.add_argument("--memory-budget-gb", type=float, default=None, help="Explicit host/unified RAM budget in GiB")
    p.add_argument("--vram-budget-gb", type=float, default=None, help="CUDA VRAM budget in GiB (rest via pinned UVA)")
    p.add_argument("--max-seq-len", type=int, default=8192, help="Static KV capacity for CUDA Graph decode")
    p.add_argument("--no-spec", action="store_true", help="Disable speculation (measure pure M=1 1-tok decode)")
    p.add_argument(
        "--expert-budget",
        type=int,
        default=0,
        help="[lossy] Optional per-layer active expert cap during M>=2 verify (0=exact verification, >0=approximate)",
    )
    p.add_argument(
        "--margin-gate-tau",
        type=float,
        default=0.0,
        help="Min top1-top2 logit margin during budgeted M>=2 verify; low-margin tokens fallback to exact M=1",
    )
    p.add_argument(
        "--top-lo-k",
        type=int,
        default=None,
        help="PagedMoE dynamic 2+2 precision: load lo-plane only for top-J router-weighted experts per token",
    )
    p.add_argument(
        "--mix-hbm-ratio",
        type=float,
        default=None,
        help="Single-launch HBM mixed precision: hot 4-bit ratio (e.g. 0.25 = 25%% 4b + 75%% 2b in HBM, 2.50 b/w)",
    )
    p.add_argument(
        "--tree-mode",
        choices=["expert", "kflash", "prob", "off"],
        default="expert",
        help=(
            "Speculative tree verification mode: expert (tier-aware / auto-KFlash for DFlash2) | "
            "kflash (GPU KFlash x ExpertTree) | prob (prob-only) | off (linear)"
        ),
    )
    p.add_argument(
        "--rss-skip-ratio",
        type=float,
        default=0.0,
        help="Fraction of lowest-importance interior MoE layers to skip during RSS self-drafting (0.0..0.5)",
    )
    p.add_argument(
        "--entropy-budgets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable non-uniform MoE-CORE per-layer entropy hot budgets (auto: on if calibrated >=32K tok)",
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic MoE slot-summation instead of atomic_add for strict batch-invariance",
    )
    p.add_argument(
        "--defer-cold-tail",
        type=int,
        default=0,
        help="Opt-in max cold-miss tail experts per token to defer (0=lossless; preserves weights)",
    )
    p.add_argument("--cold-ssd", action="store_true", help="Force 0 resident experts (100% cold NVMe SSD benchmark)")
    p.add_argument("--backend", choices=["mlx", "torch"], default=None, help="Override compute backend")
    # Hidden backwards-compatible advanced policy flags
    p.add_argument("--strict-int4", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--nucleus", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--turbo", action="store_true", help=argparse.SUPPRESS)


def cmd_plan(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from zeromoe.models.loader import _estimate_free_expert_hbm_bytes, resolve_effective_mix_hbm_ratio

    hw = probe_hardware()
    strict = bool(args.strict_int4 or (args.profile and normalize_checkpoint_profile(args.profile) == "L"))
    eff_mix_ratio = getattr(args, "mix_hbm_ratio", None)
    if args.slab and Path(args.slab).exists() and (Path(args.slab) / "manifest.json").exists():
        m = ZMoeManifest.load(Path(args.slab))
        eff_prof = "L" if strict else normalize_checkpoint_profile(args.profile or "M", hi_only=m.hi_only)
        dense_b = (Path(args.slab) / "dense.safetensors").stat().st_size
        ltypes = m.layer_types or []
        is_hybrid_recurrent = sum(1 for lt in ltypes if "linear" in str(lt) or "gdn" in str(lt)) >= (
            m.num_layers // 2
        )
        default_kv_gb = 0.35 if is_hybrid_recurrent else 1.25
        kv_res = (
            default_kv_gb
            if args.memory_budget_gb is None
            else min(default_kv_gb, max(0.0, float(args.memory_budget_gb) * 0.08))
        )
        free_hbm = _estimate_free_expert_hbm_bytes(
            hw,
            dense_trunk_bytes=dense_b,
            kv_reserve_gb=kv_res,
            memory_budget_gb=args.memory_budget_gb,
            vram_budget_gb=args.vram_budget_gb,
            min_warm_expert_bytes=m.num_layers * m.num_experts * m.layout["hi_record_bytes"],
        )
        if not (args.vram_budget_gb is not None and not hw.is_unified_memory):
            eff_mix_ratio = resolve_effective_mix_hbm_ratio(m, eff_prof, eff_mix_ratio, free_hbm)
        plan = plan_tier_allocation(
            hw,
            num_layers=m.num_layers,
            num_experts=m.num_experts,
            top_k=m.top_k,
            dense_trunk_bytes=dense_b,
            hot_4bit_expert_bytes=m.layout["hot_4bit_expert_bytes"],
            warm_2bit_expert_bytes=m.layout["hi_record_bytes"],
            memory_budget_gb=args.memory_budget_gb,
            vram_budget_gb=args.vram_budget_gb,
            kv_reserve_gb=kv_res,
            strict_int4=strict,
            nested_4bit=(eff_prof == "N") and not m.hi_only,
            hi_only=m.hi_only,
            mix_hbm_hot_ratio=eff_mix_ratio,
        )
        n_exp = m.num_experts
        title = m.model_id
    else:
        lay = ExpertRecordLayout.from_dims(2048, 768)
        eff_prof = "L" if strict else normalize_checkpoint_profile(args.profile or "M")
        if (
            eff_mix_ratio is None
            and eff_prof == "M"
            and (not strict)
            and args.memory_budget_gb is None
            and args.vram_budget_gb is None
        ):
            eff_mix_ratio = 0.25
        plan = plan_tier_allocation(
            hw,
            num_layers=48,
            num_experts=512,
            top_k=10,
            dense_trunk_bytes=int(3.2 * (1024**3)),
            hot_4bit_expert_bytes=lay.hot_4bit_expert_bytes,
            warm_2bit_expert_bytes=lay.hi_record_bytes,
            memory_budget_gb=args.memory_budget_gb,
            vram_budget_gb=args.vram_budget_gb,
            strict_int4=strict,
            nested_4bit=(eff_prof == "N"),
            mix_hbm_hot_ratio=eff_mix_ratio,
        )
        n_exp = 512
        title = args.slab or "Qwen/Qwen3.8-Flash-Next-FP8 (48L x 512E)"

    if (
        eff_mix_ratio is not None
        and 0.0 < float(eff_mix_ratio) < 1.0
        and plan.tier2_ssd_experts_per_layer == 0
        and plan.hot_4bit_slots_per_layer == n_exp
    ):
        want_hot = max(0, min(n_exp, int(round(n_exp * float(eff_mix_ratio)))))
        plan = replace(
            plan,
            hot_4bit_slots_per_layer=want_hot,
            warm_2bit_slots_per_layer=n_exp - want_hot,
        )

    print(
        json.dumps(
            {
                "target": title,
                "mix_hbm_hot_ratio": eff_mix_ratio,
                "hardware": asdict(hw),
                "tier_plan": asdict(plan),
            },
            indent=2,
        )
    )
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    norm_prof = normalize_checkpoint_profile(args.profile, hi_only=args.hi_only)
    src = Path(args.source)
    out = Path(args.output) if args.output else Path(f"{src.name}.zmoe")
    cdir = Path(args.cache_dir) if args.cache_dir else None
    if src.exists() and src.is_dir():
        cached_slab = (cdir / f"{src.name}-{norm_prof.lower()}.zmoe") if cdir is not None else None
        if cached_slab is not None and (cached_slab / "manifest.json").exists():
            fast_copy_slab_dir(cached_slab, out)
            manifest = ZMoeManifest.load(out)
            status = "staged_from_cache"
        else:
            manifest = convert_hf_checkpoint_to_zmoe(
                src,
                out,
                delete_shards_after_pack=not args.keep_shards and args.delete_local_shards,
                hi_only=args.hi_only,
                profile=norm_prof,
                mtp_repo_id=args.mtp_repo,
            )
            if cached_slab is not None:
                fast_copy_slab_dir(out, cached_slab)
            status = "converted"
    else:
        manifest = pull_and_build_hf_slab(
            args.source,
            out,
            delete_shards_after_pack=not args.keep_shards,
            cache_dir=cdir,
            hi_only=args.hi_only,
            profile=norm_prof,
            mtp_repo_id=args.mtp_repo,
        )
        status = "ready"

    if getattr(args, "dflash_repo", None):
        pack_dflash_checkpoint_to_zmoe(args.dflash_repo, out, delete_hf_cache=not args.keep_shards)
        manifest = ZMoeManifest.load(out)

    if getattr(args, "calibrate", False):
        calibrate_slab_zipf(
            out,
            physically_reorder=bool(getattr(args, "reorder", False)),
            gemq=bool(getattr(args, "gemq", False)),
        )
        manifest = ZMoeManifest.load(out)

    print(json.dumps({"status": status, "slab_dir": str(out), "manifest": asdict(manifest)}, indent=2))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    zipf_order = calibrate_slab_zipf(
        args.slab,
        physically_reorder=bool(args.reorder),
        memory_budget_gb=args.memory_budget_gb,
        backend=args.backend,
        gemq=bool(getattr(args, "gemq", False)),
    )
    manifest = ZMoeManifest.load(Path(args.slab))
    print(
        json.dumps(
            {
                "status": "calibrated",
                "slab_dir": str(args.slab),
                "physically_zipf_sorted": manifest.physically_zipf_sorted,
                "layer0_top8": zipf_order[0][:8] if zipf_order else [],
            },
            indent=2,
        )
    )
    return 0


def _load_engine_and_tok(args: argparse.Namespace) -> tuple[MoESpecEngine, SlabTokenizer]:
    manifest = ZMoeManifest.load(Path(args.slab))
    vram = getattr(args, "vram_budget_gb", None)
    policy = _resolve_policy(args, manifest_profile=manifest.profile)
    mix_ratio = getattr(args, "mix_hbm_ratio", None)
    use_uva = ((vram is not None) or (policy == "nested-4bit")) and (mix_ratio is None)
    model = HybridMoEModel.from_zmoe(
        args.slab,
        profile=getattr(args, "profile", None),
        memory_budget_gb=args.memory_budget_gb,
        vram_budget_gb=vram,
        policy=policy,
        cold_ssd=args.cold_ssd,
        backend=args.backend,
        use_cuda_uva_for_warm=use_uva,
        mix_hbm_hot_ratio=mix_ratio,
        use_entropy_budgets=getattr(args, "entropy_budgets", None),
    )
    no_spec = bool(getattr(args, "no_spec", False))
    top_lo_k = getattr(args, "top_lo_k", None)
    if top_lo_k is not None:
        model.set_dynamic_top_lo_k(int(top_lo_k))
    max_seq = int(getattr(args, "max_seq_len", 8192))
    if model.backend == "torch":
        if bool(getattr(args, "deterministic", False)):
            model.set_deterministic(True)
        eb = int(getattr(args, "expert_budget", 0) or 0)
        if eb > 0:
            model.set_expert_budget(eb)
        if (not no_spec) or (vram is not None):
            model.enable_selective_cold_cache()
        model.enable_cuda_graph_decode(max_seq_len=max_seq, max_spec_m=1 if no_spec else 12)
    tok = SlabTokenizer(args.slab, vocab_size=model.vocab_size)
    max_draft = 0 if no_spec else None
    tree_mode = str(getattr(args, "tree_mode", "expert") or "expert")
    mg_tau = float(getattr(args, "margin_gate_tau", 0.0) or 0.0)
    rss_skip = float(getattr(args, "rss_skip_ratio", 0.0) or 0.0)
    defer_cold_tail = max(0, int(getattr(args, "defer_cold_tail", 0) or 0))
    engine = MoESpecEngine(
        model,
        max_draft_tokens=max_draft,
        tree_mode=tree_mode,
        margin_gate_tau=mg_tau,
        rss_skip_ratio=rss_skip,
        defer_cold_tail=defer_cold_tail,
    )
    return engine, tok


def cmd_run(args: argparse.Namespace) -> int:
    """One-command Ollama-style MoE entrypoint: auto-pull, auto-calibrate, then stream chat or serve."""
    slab_path = ensure_model_ready(
        args.model,
        profile=getattr(args, "profile", None),
        mtp_repo=getattr(args, "mtp_repo", None),
        dflash_repo=getattr(args, "dflash_repo", None),
        auto_calibrate=not bool(getattr(args, "no_calibrate", False)),
        status_cb=lambda msg: sys.stderr.write(f"[ZeroMoE] {msg}\n"),
    )
    args.slab = str(slab_path)
    engine, tok = _load_engine_and_tok(args)

    if getattr(args, "serve", False):
        eff_prof = active_runtime_profile(engine.model)
        sys.stderr.write(
            f"[ZeroMoE] Serving {engine.model.manifest.model_id} (Profile {eff_prof}) "
            f"at http://{args.host}:{args.port}/v1\n"
            f"[ZeroMoE] Run `zmoe top --url http://{args.host}:{args.port}` for live terminal telemetry.\n"
        )
        asyncio.run(serve_http(engine, tok, host=args.host, port=args.port))
        return 0

    def _stream_reply(messages: list[dict[str, str]]) -> str | None:
        rendered = tok.render_chat_prompt(messages)
        p_ids = tok.encode(rendered)
        emitted: list[int] = []
        prev_len = 0

        def _on_tokens(new_ids: list[int]) -> None:
            nonlocal prev_len
            emitted.extend(new_ids)
            full = tok.decode(emitted)
            delta = full[prev_len:]
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
                prev_len = len(full)

        try:
            res = engine.generate(
                p_ids,
                max_new_tokens=args.max_tokens,
                temperature=float(getattr(args, "temperature", 0.0)),
                eos_token_ids=tok.eos_token_ids,
                on_tokens=_on_tokens,
            )
        except KeyboardInterrupt:
            sys.stdout.write("\n")
            sys.stdout.flush()
            sys.stderr.write("[ZeroMoE] Generation stopped.\n")
            return tok.decode(emitted) if emitted else None
        sys.stdout.write("\n")
        sys.stdout.flush()
        sys.stderr.write(
            f"[ZeroMoE] {res.tok_per_sec:.1f} tok/s · TTFT {res.prefill_ms:.0f} ms · "
            f"{res.mean_tokens_per_verify:.2f} tok/verify ({res.spec_regime})\n"
        )
        return tok.decode(res.output_tokens)

    if args.prompt:
        _stream_reply([{"role": "user", "content": args.prompt}])
        return 0

    eff_prof = active_runtime_profile(engine.model)
    pool = engine.model.pool
    sys.stderr.write(
        f"[ZeroMoE] Ready: {engine.model.manifest.model_id} "
        f"(Profile {eff_prof}, backend={engine.model.backend}, "
        f"slots/layer={pool.hot_cap} Hot-4b + {pool.warm_cap} Warm-2b)\n"
        "[ZeroMoE] Commands: /help, /stats, /system <prompt>, /clear, /exit\n"
    )
    system_prompt: str | None = None
    messages: list[dict[str, str]] = []
    use_tty = sys.stdin.isatty()
    while True:
        try:
            if use_tty:
                line = input("\n>>> ")
            else:
                sys.stderr.write("\n>>> ")
                sys.stderr.flush()
                raw = sys.stdin.readline()
                if not raw:
                    break
                line = raw
        except (KeyboardInterrupt, EOFError):
            sys.stderr.write("\n")
            break
        user_q = line.strip()
        if not user_q:
            continue
        if user_q in ("/exit", "/quit"):
            break
        if user_q in ("/help", "/?"):
            sys.stderr.write(
                "  /stats            Show live 3-tier routing hit-rates, VRAM/RSS, and Radix prefix stats\n"
                "  /system <prompt>  Set or clear (empty) system prompt and reset conversation\n"
                "  /clear            Clear conversation history and Radix KV prefix cache\n"
                "  /exit             Quit chat\n"
            )
            continue
        if user_q.startswith("/system"):
            system_prompt = user_q[len("/system") :].strip() or None
            messages.clear()
            engine.state_cache.clear()
            msg_note = f"System prompt set ({len(system_prompt)} chars)." if system_prompt else "System prompt cleared."
            sys.stderr.write(f"[ZeroMoE] {msg_note}\n")
            continue
        if user_q == "/clear":
            messages.clear()
            engine.state_cache.clear()
            sys.stderr.write("[ZeroMoE] Conversation cleared.\n")
            continue
        if user_q == "/stats":
            print(json.dumps(build_engine_status(engine), indent=2))
            continue
        if not messages and system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_q})
        reply = _stream_reply(messages)
        if reply is not None:
            messages.append({"role": "assistant", "content": reply})
        else:
            messages.pop()
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    slabs = list_local_slabs()
    cached_names = {s["name"] for s in slabs}
    if getattr(args, "json", False):
        seen: dict[str, dict[str, Any]] = {}
        for k, spec in sorted(MODEL_ALIASES.items()):
            seen.setdefault(
                spec.slug,
                {
                    "aliases": [],
                    "hf_repo": spec.hf_repo,
                    "prebuilt_zmoe_repo": spec.prebuilt_zmoe_repo,
                    "cached": f"{spec.slug}.zmoe" in cached_names,
                    "default_profile": spec.default_profile,
                    "description": spec.description,
                },
            )["aliases"].append(k)
        print(json.dumps({"cached_models": slabs, "aliases": seen}, indent=2))
        return 0

    print("Cached local .zmoe models:")
    if slabs:
        for s in slabs:
            cal = "Zipf" if s["calibrated"] else "uncalibrated"
            mtp = "+MTP" if s["has_native_mtp"] else ""
            print(
                f"  {s['name']:<28s}  profile={s['profile']}  "
                f"{s['layers']}L×{s['experts']}E  {s['size_gb']:5.1f} GB  [{cal}{mtp}]"
            )
    else:
        print("  (none yet — try `zmoe run qwen3.6-35b` or `zmoe run olmoe`)")

    print("\nBuilt-in model aliases (use with `zmoe run <alias>`):")
    printed: set[str] = set()
    for name, spec in sorted(MODEL_ALIASES.items()):
        if spec.slug in printed:
            continue
        printed.add(spec.slug)
        src_repo = spec.prebuilt_zmoe_repo or spec.hf_repo
        badges = [f"profile={spec.default_profile}"]
        if spec.prebuilt_zmoe_repo:
            badges.append("prebuilt .zmoe")
        if f"{spec.slug}.zmoe" in cached_names:
            badges.append("cached")
        badge_str = ", ".join(badges)
        print(f"  {name:<18s} -> {src_repo:<36s} ({badge_str})  {spec.description}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Inspect hardware, Rust/MLX/CUDA/Triton runtime health, and local `.zmoe` cache storage."""
    from zeromoe import __version__

    hw = probe_hardware()
    mdir = default_models_dir()
    mdir.parent.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(mdir.parent)
    slabs = list_local_slabs(models_dir=mdir)

    cuda_ok = False
    triton_ok = False
    torch_ver = None
    if HAS_TORCH:
        import torch

        torch_ver = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        try:
            import triton  # noqa: F401

            triton_ok = True
        except ImportError:
            triton_ok = False

    mlx_ver = None
    if HAS_MLX:
        mlx_ver = getattr(mx, "__version__", "installed")

    report = {
        "zeromoe_version": __version__,
        "rust_abi3_extension": True,
        "hardware": {
            "backend": hw.backend,
            "device_name": hw.device_name,
            "host_ram_gib": round(hw.host_ram_bytes / (1024**3), 2),
            "vram_gib": round(hw.vram_bytes / (1024**3), 2),
            "nvme_read_gb_s": round(hw.nvme_read_gb_s, 2),
        },
        "backends": {
            "mlx": mlx_ver,
            "torch": torch_ver,
            "cuda_available": cuda_ok,
            "triton_available": triton_ok,
        },
        "cache": {
            "models_dir": str(mdir),
            "disk_free_gib": round(disk.free / (1024**3), 2),
            "cached_slabs_count": len(slabs),
        },
    }
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
        return 0

    h = report["hardware"]
    c = report["cache"]
    print(f"MoE Inference Lab · ZeroMoE v{__version__} Environment Check")
    print(f"  Device     : {h['device_name']} (preferred backend: {h['backend']})")
    print(f"  Memory     : {h['host_ram_gib']} GiB Host RAM  |  {h['vram_gib']} GiB GPU VRAM")
    print(f"  Storage    : {h['nvme_read_gb_s']} GB/s NVMe read  |  {c['disk_free_gib']} GiB free at {c['models_dir']}")
    print(
        f"  Runtimes   : Rust _rs=ok  |  MLX={mlx_ver or 'no'}  |  "
        f"PyTorch={torch_ver or 'no'} (CUDA={'yes' if cuda_ok else 'no'}, Triton={'yes' if triton_ok else 'no'})"
    )
    print(f"  Local Slabs: {c['cached_slabs_count']} cached (run `zmoe list` for details)")
    return 0


def cmd_top(args: argparse.Namespace) -> int:
    return run_top_loop(url=args.url, interval_s=args.interval, once=bool(args.once))


def cmd_chat(args: argparse.Namespace) -> int:
    engine, tok = _load_engine_and_tok(args)
    if args.prompt:
        rendered = tok.render_chat_prompt([{"role": "user", "content": args.prompt}])
        p_ids = tok.encode(rendered)
        res = engine.generate(p_ids, max_new_tokens=args.max_tokens, eos_token_ids=tok.eos_token_ids)
        print(tok.decode(res.output_tokens))
        sys.stderr.write(
            f"\n[ZeroMoE] {res.tok_per_sec:.1f} tok/s | TTFT {res.prefill_ms:.1f} ms | "
            f"{res.mean_tokens_per_verify:.2f} tok/verify ({res.spec_regime})\n"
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
    if getattr(args, "slab", None) == "run":
        from zeromoe.bench_suite import run_bench_cli

        return run_bench_cli(args)
    suite = getattr(args, "suite", None)
    endpoint = getattr(args, "endpoint", None)
    if suite or endpoint:
        from zeromoe.bench.runner import run_standard_benchmark_cli

        return run_standard_benchmark_cli(args)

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

    res_turn1 = engine.generate(
        p_ids,
        max_new_tokens=args.max_tokens,
        seed_reference_tokens=seed_ids,
    )
    follow_ids = [*p_ids, *res_turn1.output_tokens[:16], *tok.encode("\nNow add clear():\n")]
    res_turn2 = engine.generate(
        follow_ids,
        max_new_tokens=args.max_tokens,
        seed_reference_tokens=seed_ids,
    )

    report: dict[str, Any] = {
        "policy": _resolve_policy(args, manifest_profile=engine.model.manifest.profile),
        "profile": engine.model.manifest.profile,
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


def cmd_bench_agentic(args: argparse.Namespace) -> int:
    from zeromoe.bench.agentic import run_agentic_benchmark

    manifest = ZMoeManifest.load(Path(args.slab))
    vram = getattr(args, "vram_budget_gb", None)
    mix_ratio = getattr(args, "mix_hbm_ratio", None)
    model = HybridMoEModel.from_zmoe(
        args.slab,
        profile=getattr(args, "profile", None),
        memory_budget_gb=args.memory_budget_gb,
        vram_budget_gb=vram,
        policy=_resolve_policy(args, manifest_profile=manifest.profile),
        cold_ssd=args.cold_ssd,
        backend=args.backend,
        use_cuda_uva_for_warm=(vram is not None) and (mix_ratio is None),
        mix_hbm_hot_ratio=mix_ratio,
        use_entropy_budgets=getattr(args, "entropy_budgets", None),
    )
    tok = SlabTokenizer(args.slab, vocab_size=model.vocab_size)
    repo = args.repo or str(Path(__file__).resolve().parents[2])
    contexts = [int(c) for c in args.contexts.split(",") if c.strip()]
    report = run_agentic_benchmark(
        model,
        tok,
        repo_root=repo,
        contexts=contexts,
        decode_tokens=args.decode_tokens,
        model_name=Path(args.slab).name,
        eos_token_ids=set(tok.eos_token_ids) if getattr(tok, "eos_token_ids", None) else None,
    )
    print(report.to_markdown())
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(report.to_json() + "\n", encoding="utf-8")
    return 0


def _print_welcome_overview() -> None:
    from zeromoe import __version__

    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    org = "\033[38;5;202m\033[1m■ MoE Inference Lab\033[0m" if use_color else "■ MoE Inference Lab"
    bld = "\033[1m" if use_color else ""
    dim = "\033[2m" if use_color else ""
    rst = "\033[0m" if use_color else ""
    print(f"{org} · {bld}ZeroMoE v{__version__}{rst}")
    print(f"{dim}Standalone 2+2 bit-plane Mixture-of-Experts runtime (Rust + CUDA Triton + Apple Metal){rst}\n")
    print("Quick start:")
    print("  zmoe run qwen3.6-35b              Download calibrated .zmoe and open streaming chat")
    print("  zmoe run qwen3.6-35b --profile N  Run Nested 2+2 Exact-4bit (saves ~6-8 GiB VRAM)")
    print("  zmoe run qwen3.6-35b --serve      Start universal OpenAI /v1 connector on :8000")
    print("  zmoe top                          Live 3-tier HBM/RAM/NVMe telemetry monitor")
    print("  zmoe list                         List cached .zmoe models and curated aliases")
    print("  zmoe doctor                       Verify hardware, MLX/CUDA/Triton, and cache health")
    print("\nRun `zmoe --help` or `zmoe <command> --help` for all options.")


def build_parser() -> argparse.ArgumentParser:
    from zeromoe import __version__

    parser = argparse.ArgumentParser(
        prog="zmoe",
        description="ZeroMoE standalone Mixture-of-Experts inference engine (MoE Inference Lab)",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"ZeroMoE {__version__} (MoE Inference Lab)",
    )
    parser.add_argument("--traceback", action="store_true", help="Print full Python traceback on error")
    sub = parser.add_subparsers(dest="command", required=False)

    p_run = sub.add_parser("run", help="One-command MoE run: auto-pull, auto-calibrate, and chat or serve")
    p_run.add_argument("model", help="Model alias (e.g. qwen3.6-35b), HF repo (org/model), or local .zmoe path")
    p_run.add_argument("-p", "--prompt", default=None, help="Single prompt to run and exit")
    p_run.add_argument("--serve", action="store_true", help="Serve OpenAI-compatible /v1 HTTP instead of CLI chat")
    p_run.add_argument("--host", default="127.0.0.1")
    p_run.add_argument("--port", type=int, default=8000)
    p_run.add_argument("--max-tokens", type=int, default=512)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--mtp-repo", default=None, help="Optional HF repo_id for official MTP weights")
    p_run.add_argument("--dflash-repo", default=None, help="Optional HF repo_id for DFlash block-diffusion drafter")
    p_run.add_argument("--no-calibrate", action="store_true", help="Skip one-time offline Zipf calibration")
    _add_runtime_flags(p_run)
    p_run.set_defaults(func=cmd_run)

    p_list = sub.add_parser("list", help="List cached local .zmoe models and curated model aliases")
    p_list.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_list.set_defaults(func=cmd_list)

    p_top = sub.add_parser("top", help="Live ANSI telemetry monitor for ZeroMoE servers and local slabs")
    p_top.add_argument("--url", default="http://127.0.0.1:8000", help="Target ZeroMoE HTTP server URL")
    p_top.add_argument("--interval", type=float, default=0.5, help="Refresh interval in seconds")
    p_top.add_argument("--once", action="store_true", help="Render a single frame and exit")
    p_top.set_defaults(func=cmd_top)

    p_doc = sub.add_parser("doctor", help="Check hardware, MLX/CUDA/Triton backends, and local .zmoe cache")
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_doc.set_defaults(func=cmd_doctor)

    p_plan = sub.add_parser("plan", help="Probe hardware NVMe/VRAM and compute 3-tier 2+2 expert allocation")
    p_plan.add_argument("slab", nargs="?", default=None, help="Optional .zmoe directory")
    p_plan.add_argument("--profile", choices=["L", "N", "M", "S", "l", "n", "m", "s"], default=None)
    p_plan.add_argument("--memory-budget-gb", type=float, default=None)
    p_plan.add_argument("--vram-budget-gb", type=float, default=None)
    p_plan.add_argument("--strict-int4", action="store_true", help=argparse.SUPPRESS)
    p_plan.set_defaults(func=cmd_plan)

    p_pull = sub.add_parser("pull", help="Convert HuggingFace repo or local checkpoint into .zmoe L/M/S slab")
    p_pull.add_argument("source", help="HuggingFace repo_id or local checkpoint path")
    p_pull.add_argument("-o", "--output", default=None, help="Target .zmoe output path")
    p_pull.add_argument(
        "--profile",
        choices=["L", "N", "M", "S", "l", "n", "m", "s"],
        default="M",
        help="Slab profile: L (Full 4-bit) | N (Nested 2+2 Exact-4bit) | M (Progressive 2+2) | S (Compact 2.5-bit)",
    )
    p_pull.add_argument(
        "--cache-dir",
        default=None,
        help="Persistent .zmoe cache dir for 16 MiB sequential staging",
    )
    p_pull.add_argument("--keep-shards", action="store_true", help="Do not delete downloaded staging shards")
    p_pull.add_argument("--delete-local-shards", action="store_true", help="Delete local source shards after packing")
    p_pull.add_argument("--hi-only", action="store_true", help="Alias for --profile S (2.50-b/w experts_hi.bin only)")
    p_pull.add_argument("--calibrate", action="store_true", help="Run Zipf expert rank calibration after conversion")
    p_pull.add_argument("--reorder", action="store_true", help="Physically permute experts on disk by Zipf rank")
    p_pull.add_argument("--gemq", action="store_true", help="Compute GEMQ traffic-weighted LP 4/2-bit hot mask")
    p_pull.add_argument("--mtp-repo", default=None, help="Optional HF repo_id to graft official mtp.* weights")
    p_pull.add_argument("--dflash-repo", default=None, help="Optional HF repo_id to pack DFlash INT4 drafter")
    p_pull.set_defaults(func=cmd_pull)

    p_cal = sub.add_parser("calibrate", help="Calibrate per-layer Zipf expert ranks (0 ms cold-start ordering)")
    p_cal.add_argument("slab", help="Path to <model>.zmoe directory")
    p_cal.add_argument("--reorder", action="store_true", help="Physically permute experts & router rows on disk")
    p_cal.add_argument("--gemq", action="store_true", help="Solve GEMQ LP traffic x MSE bit-allocation mask")
    p_cal.add_argument("--memory-budget-gb", type=float, default=None)
    p_cal.add_argument("--backend", choices=["mlx", "torch"], default=None)
    p_cal.set_defaults(func=cmd_calibrate)

    p_chat = sub.add_parser("chat", help="Run single-prompt or interactive CLI session")
    p_chat.add_argument("slab", help="Path to <model>.zmoe directory")
    p_chat.add_argument("-p", "--prompt", default=None, help="Single prompt to run and exit")
    p_chat.add_argument("--max-tokens", type=int, default=128)
    _add_runtime_flags(p_chat)
    p_chat.set_defaults(func=cmd_chat)

    p_serve = sub.add_parser("serve", help="Start universal OpenAI-compatible /v1 HTTP connector")
    p_serve.add_argument("slab", help="Path to <model>.zmoe directory")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    _add_runtime_flags(p_serve)
    p_serve.set_defaults(func=cmd_serve)

    p_mcp = sub.add_parser("mcp", help="Start JSON-RPC 2.0 MCP stdio server for Claude Code / OpenCode")
    p_mcp.add_argument("slab", help="Path to <model>.zmoe directory")
    _add_runtime_flags(p_mcp)
    p_mcp.set_defaults(func=cmd_mcp)

    p_bench = sub.add_parser("bench", help="Run standard verifiable benchmarks (HumanEval, MT-Bench, SPEED, Zeta, SWE)")
    p_bench.add_argument(
        "slab",
        nargs="?",
        default=None,
        help="Path to <model>.zmoe directory, or `run` for standardized `zmoe bench run <model>`",
    )
    p_bench.add_argument(
        "target_model",
        nargs="?",
        default=None,
        help="Model alias, HF repo, or .zmoe path when using `zmoe bench run <model>`",
    )
    p_bench.add_argument(
        "--profiles",
        default=None,
        help="Comma-separated profiles for `bench run` (e.g. L,N-FAST,M3,S)",
    )
    p_bench.add_argument("--runs", type=int, default=3, help="Repetitions per context length for `bench run`")
    p_bench.add_argument(
        "--ctx-lengths",
        default="512,4096",
        help="Comma-separated context lengths for `bench run`",
    )
    p_bench.add_argument(
        "--verify-parity",
        action="store_true",
        help="Verify deterministic greedy exact-match parity against 1-tok",
    )
    p_bench.add_argument("--ppl-eval-text", default=None, help="Custom evaluation text or file path for PPL/KLD")
    p_bench.add_argument(
        "--ppl-wikitext2",
        action="store_true",
        help="Evaluate WikiText-2 perplexity and forward KLD vs Profile L",
    )
    p_bench.add_argument(
        "--suite",
        choices=["humaneval", "mt-bench", "speed-bench", "zeta-edit", "swe-multiturn", "roofline-ctx", "all"],
        default=None,
        help="Standard public benchmark suite to run (or omit for quick 2-turn smoke check)",
    )
    p_bench.add_argument(
        "--endpoint",
        default=None,
        help="Benchmark any external OpenAI-compatible /v1 endpoint (uzu mirai server, llama-server, vLLM, zmoe serve)",
    )
    p_bench.add_argument("--model-name", default=None, help="Model ID for --endpoint requests")
    p_bench.add_argument("--limit", type=int, default=None, help="Number of prompts/trajectories to evaluate")
    p_bench.add_argument("--max-tokens", type=int, default=64)
    p_bench.add_argument("--verify-ppl", action="store_true", help="Evaluate sequence perplexity alongside tok/s")
    p_bench.add_argument("--json-out", default=None, help="Save JSON benchmark report to path")
    p_bench.add_argument("--md-out", default=None, help="Save Markdown benchmark report to path")
    _add_runtime_flags(p_bench)
    p_bench.set_defaults(func=cmd_bench)

    for ag_name in SUPPORTED_AGENTS:
        p_agent = sub.add_parser(
            ag_name,
            help=f"Launch `{ag_name}` against a local ZeroMoE /v1 + /v1/messages server",
        )
        p_agent.add_argument("model", help="Model alias, HF repo, or local .zmoe path")
        p_agent.add_argument("--host", default="127.0.0.1")
        p_agent.add_argument("--port", type=int, default=8000)
        p_agent.add_argument(
            "--dry-run-env",
            action="store_true",
            help="Print injected agent environment variables as JSON without launching",
        )
        p_agent.add_argument("--no-calibrate", action="store_true", help="Skip one-time offline Zipf calibration")
        p_agent.add_argument("agent_args", nargs="*", help="Extra arguments forwarded to the agent binary after `--`")
        _add_runtime_flags(p_agent)
        p_agent.set_defaults(func=cmd_agent_launcher, agent_name=ag_name)

    p_ag = sub.add_parser(
        "bench-agentic",
        help="Agentic coding benchmark: batch 1, long contexts, TTFT + decode tok/s + % of physics",
    )
    p_ag.add_argument("slab", help="Path to <model>.zmoe directory")
    p_ag.add_argument("--contexts", default="4096,16384,32768", help="Comma-separated context checkpoints")
    p_ag.add_argument("--decode-tokens", type=int, default=128)
    p_ag.add_argument("--repo", default=None, help="Source tree used as tool results (default: ZeroMoE itself)")
    p_ag.add_argument("--json-out", default=None)
    _add_runtime_flags(p_ag)
    p_ag.set_defaults(func=cmd_bench_agentic)

    return parser


build_arg_parser = build_parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "command", None) is None:
        _print_welcome_overview()
        return 0
    show_tb = bool(getattr(args, "traceback", False) or os.environ.get("ZEROMOE_DEBUG"))
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        if show_tb:
            raise
        sys.stderr.write(f"[ZeroMoE] Error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
