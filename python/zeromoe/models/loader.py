"""`.zmoe` (`L` / `M` / `S`) Slab Loader & Layer Factory for `HybridMoEModel`."""

from __future__ import annotations

import gc
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np

from zeromoe.blocks import (
    FourStreamGatedResidual,
    GatedDeltaNetMixer,
    HyperConnectionResidual,
    MoERouter,
    PLEEngramLayer,
    Qwen38PLELayer,
    QwenSparseAttentionMixer,
    RMSNorm,
    SequenceMixer,
    SharedExpertFFN,
    StandardGQAMixer,
    TieredMoELayer,
)
from zeromoe.checkpoints import (
    PrepackedInt4Weight,
    PrepackedInt8Weight,
    ZMoeManifest,
    load_dense_trunk,
    normalize_checkpoint_profile,
    profile_to_runtime_policy,
)
from zeromoe.hw_profile import _detect_darwin_reclaimable_bytes, plan_tier_allocation, probe_hardware
from zeromoe.kernels import HAS_MLX, HAS_TORCH, CudaTwoStreamMoERunner
from zeromoe.models.model import HybridMoEBlock, HybridMoEModel, NativeMTPWeights
from zeromoe.models.mtp_loader import load_native_mtp_weights
from zeromoe.models.specs import resolve_model_spec
from zeromoe.runtime.expert_pool import TieredExpertPool

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch

MIN_AUTO_MIXMOE_EXPERTS = 128
MIN_AUTO_MIXMOE_4B_BYTES = 2 * (1024**3)
MIN_ENTROPY_CALIBRATION_TOKENS = 32768


def _estimate_free_expert_hbm_bytes(
    hw: Any,
    *,
    dense_trunk_bytes: int,
    kv_reserve_gb: float,
    memory_budget_gb: float | None = None,
    vram_budget_gb: float | None = None,
    reclaimable_bytes: int | None = None,
    min_warm_expert_bytes: int = 0,
) -> int:
    """Estimate device HBM / unified RAM bytes available for MoE expert slabs after dense trunk and KV reserve."""
    kv_bytes = int(kv_reserve_gb * (1024**3))
    if vram_budget_gb is not None and not hw.is_unified_memory:
        vram_cap = min(int(hw.vram_bytes * 0.90), int(vram_budget_gb * (1024**3)))
    elif memory_budget_gb is not None:
        tot_b = int(memory_budget_gb * (1024**3))
        vram_cap = tot_b if hw.is_unified_memory else min(int(hw.vram_bytes * 0.90), tot_b)
    elif hw.is_unified_memory:
        vram_cap = min(int(hw.vram_bytes), int(hw.host_ram_bytes * 0.82))
        if min_warm_expert_bytes > 0 and (dense_trunk_bytes + kv_bytes + min_warm_expert_bytes) > vram_cap:
            reclaim = reclaimable_bytes if reclaimable_bytes is not None else _detect_darwin_reclaimable_bytes()
            if reclaim is not None:
                safe_cap = max(dense_trunk_bytes + kv_bytes + int(1.0 * 1024**3), reclaim - int(1.0 * 1024**3))
                vram_cap = min(vram_cap, safe_cap)
    else:
        vram_cap = int(hw.vram_bytes * 0.90)
    return max(0, int(vram_cap) - int(dense_trunk_bytes) - kv_bytes)


def resolve_effective_mix_hbm_ratio(
    manifest: ZMoeManifest,
    profile: str | None,
    requested_ratio: float | None,
    free_hbm_bytes: int,
) -> float | None:
    """Resolve effective HBM Hot-4bit ratio (`MixMoE 25/75` vs `<128E` full-4bit quality guard)."""
    if requested_ratio is not None:
        return float(requested_ratio)
    eff_prof = normalize_checkpoint_profile(profile or "M", hi_only=manifest.hi_only)
    if manifest.hi_only or eff_prof in ("N", "N-FAST", "S"):
        return None
    if eff_prof == "L":
        return 1.0
    if eff_prof == "M3":
        return 0.25 if int(manifest.num_experts) >= 4 else 1.0
    full_4b_bytes = int(manifest.num_layers) * int(manifest.num_experts) * int(manifest.layout["hot_4bit_expert_bytes"])
    safe_hbm_bytes = int(max(0, int(free_hbm_bytes)) * 0.85)
    if int(manifest.num_experts) < MIN_AUTO_MIXMOE_EXPERTS:
        return 1.0 if full_4b_bytes <= safe_hbm_bytes else 0.25
    if full_4b_bytes >= MIN_AUTO_MIXMOE_4B_BYTES or full_4b_bytes > safe_hbm_bytes:
        return 0.25
    return 1.0


def resolve_use_entropy_budgets(
    manifest: ZMoeManifest,
    explicit_flag: bool | None,
    cold_ssd: bool = False,
) -> bool:
    """Enable `MoE-CORE` non-uniform entropy budgets only when explicitly requested or calibrated (`>=32K` tok)."""
    if explicit_flag is not None:
        return bool(explicit_flag)
    if cold_ssd:
        return False
    return int(getattr(manifest, "entropy_calibration_tokens", 0) or 0) >= MIN_ENTROPY_CALIBRATION_TOKENS


def load_hybrid_moe_from_zmoe(
    cls: type[HybridMoEModel],
    slab_dir: str | Path,
    *,
    profile: str | None = None,
    memory_budget_gb: float | None = None,
    vram_budget_gb: float | None = None,
    policy: str = "auto",
    nocache_ssd: bool = False,
    cold_ssd: bool = False,
    backend: str | None = None,
    device: Any = None,
    use_cuda_uva_for_warm: bool = False,
    mix_hbm_hot_ratio: float | None = None,
    use_entropy_budgets: bool | None = None,
) -> HybridMoEModel:
    """Load dense trunk, plan 3-tier allocation (`L`/`M`/`S` profile), and construct `HybridMoEModel`."""
    sdir = Path(slab_dir)
    manifest = ZMoeManifest.load(sdir)
    _ = manifest.numeric_format_version  # supports both v1 (2+2) and v2 (2+1+1) seamlessly
    eff_prof = normalize_checkpoint_profile(profile or "M", hi_only=manifest.hi_only)
    eff_policy = (
        profile_to_runtime_policy(profile, fallback_manifest_profile=manifest.profile)
        if (policy == "auto" and profile is not None)
        else policy
    )
    spec = resolve_model_spec(manifest.model_type)
    hf_cfg: dict[str, Any] = {}
    if (sdir / "config.json").exists():
        raw_c = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
        hf_cfg = raw_c.get("text_config", raw_c)
    rms_eps = float(hf_cfg.get("rms_norm_eps", 1e-6))
    rope_p = hf_cfg.get("rope_parameters") or {}
    rope_theta = float(hf_cfg.get("rope_theta", rope_p.get("rope_theta", 1000000.0)))
    cfg_hd = hf_cfg.get("head_dim")
    cfg_nq = hf_cfg.get("num_attention_heads")
    rot_factor = float(hf_cfg.get("partial_rotary_factor", rope_p.get("partial_rotary_factor", 1.0)))
    force_u_norm = spec.force_unit_offset_rmsnorm

    if backend is None:
        backend = "mlx" if HAS_MLX else "torch"
    if backend == "torch" and device is None:
        assert HAS_TORCH
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Probe macOS reclaimable memory BEFORE temporary `dense` NumPy shards allocate 3-4 GiB (freed at end of loader)
    pre_load_reclaim = _detect_darwin_reclaimable_bytes() if memory_budget_gb is None else None
    dense = load_dense_trunk(sdir)
    dense_bytes = sum(int(v.nbytes) for v in dense.values())
    mtp_slab_dir = sdir / "mtp_slab"
    if mtp_slab_dir.exists() and (mtp_slab_dir / "experts_hi.bin").exists():
        dense_bytes += int((mtp_slab_dir / "experts_hi.bin").stat().st_size)
    if (sdir / "dflash.safetensors").exists():
        dense_bytes += int((sdir / "dflash.safetensors").stat().st_size)
    if (sdir / "experts_outliers.bin").exists():
        dense_bytes += int((sdir / "experts_outliers.bin").stat().st_size)
    if vram_budget_gb is not None and backend == "torch" and str(device).startswith("cuda"):
        # Reserve headroom for CUDAGraph scratch, SelectiveColdCache, DFlash KV ring, and PyTorch caching allocator
        dense_bytes += int(3.3 * (1024**3))

    hw = probe_hardware(probe_dir=sdir)
    ltypes = manifest.layer_types or []
    is_hybrid_recurrent = sum(1 for lt in ltypes if "linear" in str(lt) or "gdn" in str(lt)) >= (
        manifest.num_layers // 2
    )
    default_kv_gb = 0.35 if is_hybrid_recurrent else 1.25
    kv_res = default_kv_gb if memory_budget_gb is None else min(default_kv_gb, max(0.0, memory_budget_gb * 0.08))
    full_warm_bytes = manifest.num_layers * manifest.num_experts * manifest.layout["hi_record_bytes"]
    free_hbm_bytes = _estimate_free_expert_hbm_bytes(
        hw,
        dense_trunk_bytes=dense_bytes,
        kv_reserve_gb=kv_res,
        memory_budget_gb=memory_budget_gb,
        vram_budget_gb=vram_budget_gb,
        reclaimable_bytes=pre_load_reclaim,
        min_warm_expert_bytes=full_warm_bytes,
    )
    if cold_ssd or (vram_budget_gb is not None and not hw.is_unified_memory) or eff_policy in ("nucleus", "turbo"):
        eff_mix_ratio = mix_hbm_hot_ratio
    else:
        ratio_prof = "N" if eff_policy == "nested-4bit" else ("L" if eff_policy == "strict-int4" else eff_prof)
        eff_mix_ratio = resolve_effective_mix_hbm_ratio(manifest, ratio_prof, mix_hbm_hot_ratio, free_hbm_bytes)

    eff_hi_only = bool(manifest.hi_only or eff_prof == "S")
    budget_plan = plan_tier_allocation(
        hw,
        num_layers=manifest.num_layers,
        num_experts=manifest.num_experts,
        top_k=manifest.top_k,
        hot_4bit_expert_bytes=manifest.layout["hot_4bit_expert_bytes"],
        warm_2bit_expert_bytes=manifest.layout["hi_record_bytes"],
        dense_trunk_bytes=dense_bytes,
        memory_budget_gb=memory_budget_gb,
        vram_budget_gb=vram_budget_gb,
        kv_reserve_gb=kv_res,
        strict_int4=(eff_policy == "strict-int4") and not eff_hi_only,
        nested_4bit=(eff_policy == "nested-4bit") and not eff_hi_only,
        hi_only=eff_hi_only,
        reclaimable_bytes=pre_load_reclaim,
        mix_hbm_hot_ratio=eff_mix_ratio,
    )

    # Auto-enable CUDA pinned UVA whenever discrete-GPU Mode A spills warm/nested-lo slots out of VRAM
    is_nested_cuda = (
        eff_policy in ("nested-4bit", "strict-int4")
        and backend == "torch"
        and str(device).startswith("cuda")
        and budget_plan.warm_2bit_slots_per_layer > 0
    )
    hbm_fits_all_warm = budget_plan.execution_mode == "mode_a_whole_graph" and free_hbm_bytes >= full_warm_bytes
    eff_uva = is_nested_cuda or (
        (eff_mix_ratio is None or not hbm_fits_all_warm)
        and (
            use_cuda_uva_for_warm
            or (
                backend == "torch"
                and str(device).startswith("cuda")
                and (not hw.is_unified_memory)
                and budget_plan.execution_mode == "mode_a_whole_graph"
                and budget_plan.warm_2bit_slots_per_layer > 0
            )
        )
    )

    is_ssd_streaming = cold_ssd or (
        (budget_plan.hot_4bit_slots_per_layer + budget_plan.warm_2bit_slots_per_layer) < manifest.num_experts
    )
    if backend == "mlx" and HAS_MLX:
        if is_ssd_streaming:
            # Cap Metal free-buffer cache at 128 MiB during SSD streaming so per-layer stage allocations never balloon
            # unified memory into macOS swap.
            mx.set_cache_limit(128 * 1024 * 1024)
        else:
            # Pin Mode-A weights into macOS Metal wired working set (`0` silent GPU page faults on 13-18 GiB models)
            try:
                max_ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
                if max_ws > 0:
                    mx.set_wired_limit(max_ws)
            except Exception:
                pass
    use_direct_arena = bool(backend == "mlx" and HAS_MLX and is_ssd_streaming and eff_policy != "strict-int4")
    eff_warm_slots = 0 if cold_ssd else budget_plan.warm_2bit_slots_per_layer
    direct_arena_slots: int | None = None
    if use_direct_arena:
        if cold_ssd:
            direct_arena_slots = max(640, manifest.num_experts)
        else:
            # Co-budget Static Offline-Zipf Warm slots + Dynamic SLRU Zero-Copy Direct-Arena slots within `total_budget`
            total_warm_pool = eff_warm_slots * manifest.num_layers
            min_arena = max(640, manifest.num_experts)
            if total_warm_pool > min_arena + manifest.num_layers * 8:
                arena_share = min(4096, max(min_arena, int(total_warm_pool * 0.55)))
                direct_arena_slots = arena_share
                eff_warm_slots = max(0, (total_warm_pool - arena_share) // manifest.num_layers)
            else:
                direct_arena_slots = min_arena
                eff_warm_slots = max(0, (total_warm_pool - min_arena) // manifest.num_layers)
    defer_warm = not cold_ssd and eff_warm_slots > 0
    auto_nocache = nocache_ssd or cold_ssd or (is_ssd_streaming and platform.system() == "Darwin")
    eff_gemq_masks: list[list[bool]] | None = None
    if (
        not cold_ssd
        and eff_policy == "auto"
        and not manifest.hi_only
        and manifest.gemq_hot_mask is not None
        and len(manifest.gemq_hot_mask) == manifest.num_layers
        and 0 < budget_plan.hot_4bit_slots_per_layer < manifest.num_experts
    ):
        gemq_tot = sum(sum(1 for v in row if v) for row in manifest.gemq_hot_mask)
        if 0 < gemq_tot <= budget_plan.hot_4bit_slots_per_layer * manifest.num_layers:
            eff_gemq_masks = manifest.gemq_hot_mask

    eff_entropy_budgets = resolve_use_entropy_budgets(manifest, use_entropy_budgets, cold_ssd=cold_ssd)
    pool = TieredExpertPool(
        sdir,
        hot_slots_per_layer=0 if cold_ssd else budget_plan.hot_4bit_slots_per_layer,
        warm_slots_per_layer=eff_warm_slots,
        policy=eff_policy,
        nocache_ssd=auto_nocache,
        defer_warm_load=defer_warm,
        use_direct_arena=use_direct_arena,
        direct_arena_slots=direct_arena_slots,
        layer_hot_masks=eff_gemq_masks,
        use_entropy_budgets=eff_entropy_budgets,
        profile=eff_prof,
    )
    direct_arena_mx = mx.from_dlpack(pool.direct_arena_u32_view) if use_direct_arena else None
    if direct_arena_mx is not None:
        pool._mlx_direct_arena_array = direct_arena_mx  # type: ignore[attr-defined]
    free_numpy_warm = (pool.hot_cap == 0) or eff_uva or (mix_hbm_hot_ratio is not None)

    embed_w = dense["embed_tokens.weight"]
    lm_head_w = dense.get("lm_head.weight", embed_w)

    final_gr: FourStreamGatedResidual | None = None
    final_norm: RMSNorm | None = None
    num_streams = int(hf_cfg.get("hc_count", 4))
    if "hyper_connection_mixer.hc_norm.weight" in dense:
        final_gr = FourStreamGatedResidual(
            hc_norm_w=dense["hyper_connection_mixer.hc_norm.weight"],
            input_mix_down_w=dense["hyper_connection_mixer.input_mix_weight_down.weight"],
            input_mix_up_w=dense["hyper_connection_mixer.input_mix_weight_up.weight"],
            num_streams=num_streams,
            rms_norm_eps=rms_eps,
            backend=backend,
            device=device,
        )
    else:
        final_norm = RMSNorm(
            dense["norm.weight"],
            eps=rms_eps,
            unit_offset=spec.unit_offset_rmsnorm,
            force_unit_offset=force_u_norm,
            backend=backend,
            device=device,
        )

    cuda_runner = (
        CudaTwoStreamMoERunner(device=device)
        if (backend == "torch" and str(device).startswith("cuda"))
        else None
    )
    explicit_types = manifest.layer_types if hasattr(manifest, "layer_types") else None
    blocks: list[HybridMoEBlock] = []

    def _build_attn_or_qsa(pfx: str, theta_val: float) -> SequenceMixer:
        q_w = dense[f"{pfx}q_proj.weight"]
        k_w = dense[f"{pfx}k_proj.weight"]
        v_w = dense[f"{pfx}v_proj.weight"]
        o_w = dense[f"{pfx}o_proj.weight"]
        qn_w = dense.get(f"{pfx}q_norm.weight")
        kn_w = dense.get(f"{pfx}k_norm.weight")
        if cfg_hd is not None:
            hd = int(cfg_hd)
        elif cfg_nq is not None:
            hd = o_w.shape[1] // int(cfg_nq)
        elif qn_w is not None and int(qn_w.shape[0]) <= 256 and o_w.shape[1] % int(qn_w.shape[0]) == 0:
            hd = int(qn_w.shape[0])
        else:
            hd = 128 if o_w.shape[1] % 128 == 0 else (64 if o_w.shape[1] % 64 == 0 else o_w.shape[1])
        has_gate = (q_w.shape[0] == 2 * o_w.shape[1]) or spec.has_attn_output_gate
        nq = o_w.shape[1] // hd
        nkv = k_w.shape[0] // hd
        rot_dim = int(round(hd * rot_factor)) if rot_factor < 1.0 else None

        if f"{pfx}indexer.index_qk_proj.weight" in dense:
            return QwenSparseAttentionMixer(
                hidden_dim=manifest.hidden_dim,
                num_q_heads=nq,
                num_kv_heads=nkv,
                head_dim=hd,
                q_proj_w=q_w,
                k_proj_w=k_w,
                v_proj_w=v_w,
                o_proj_w=o_w,
                index_qk_proj_w=dense[f"{pfx}indexer.index_qk_proj.weight"],
                idx_q_norm_w=dense.get(f"{pfx}indexer.q_layernorm.weight"),
                idx_k_norm_w=dense.get(f"{pfx}indexer.k_layernorm.weight"),
                indexer_n_heads=int(hf_cfg.get("indexer_n_heads", 4)),
                indexer_head_dim=int(hf_cfg.get("indexer_head_dim", 128)),
                indexer_budget=int(hf_cfg.get("indexer_budget", 2048)),
                block_size=int(hf_cfg.get("indexer_compress_ratio", 4)),
                q_norm_w=qn_w,
                k_norm_w=kn_w,
                has_output_gate=has_gate,
                rope_theta=theta_val,
                rotary_dim=rot_dim,
                rms_norm_eps=rms_eps,
                unit_offset_rmsnorm=spec.unit_offset_rmsnorm,
                force_unit_offset_rmsnorm=force_u_norm,
                backend=backend,
                device=device,
            )
        if f"{pfx}idx_k.weight" in dense:
            return QwenSparseAttentionMixer(
                hidden_dim=manifest.hidden_dim,
                num_q_heads=nq,
                num_kv_heads=nkv,
                head_dim=hd,
                q_proj_w=q_w,
                k_proj_w=k_w,
                v_proj_w=v_w,
                o_proj_w=o_w,
                idx_q_w=dense[f"{pfx}idx_q.weight"],
                idx_k_w=dense[f"{pfx}idx_k.weight"],
                q_norm_w=qn_w,
                k_norm_w=kn_w,
                has_output_gate=has_gate,
                rope_theta=theta_val,
                rotary_dim=rot_dim,
                rms_norm_eps=rms_eps,
                unit_offset_rmsnorm=spec.unit_offset_rmsnorm,
                force_unit_offset_rmsnorm=force_u_norm,
                backend=backend,
                device=device,
            )
        return StandardGQAMixer(
            hidden_dim=manifest.hidden_dim,
            num_q_heads=nq,
            num_kv_heads=nkv,
            head_dim=hd,
            q_proj_w=q_w,
            k_proj_w=k_w,
            v_proj_w=v_w,
            o_proj_w=o_w,
            q_norm_w=qn_w,
            k_norm_w=kn_w,
            has_output_gate=has_gate,
            sliding_window=None,
            rope_theta=theta_val,
            rotary_dim=rot_dim,
            rms_norm_eps=rms_eps,
            unit_offset_rmsnorm=spec.unit_offset_rmsnorm,
            force_unit_offset_rmsnorm=force_u_norm,
            backend=backend,
            device=device,
        )

    for l_idx in range(manifest.num_layers):
        pfx = f"layers.{l_idx}."
        attn_gr: FourStreamGatedResidual | None = None
        mlp_gr: FourStreamGatedResidual | None = None
        in_norm: RMSNorm | None = None
        post_norm: RMSNorm | None = None

        if f"{pfx}attn_hyper_connection.hc_norm.weight" in dense:
            attn_gr = FourStreamGatedResidual(
                hc_norm_w=dense[f"{pfx}attn_hyper_connection.hc_norm.weight"],
                input_mix_down_w=dense[f"{pfx}attn_hyper_connection.input_mix_weight_down.weight"],
                input_mix_up_w=dense[f"{pfx}attn_hyper_connection.input_mix_weight_up.weight"],
                block_inject_w=dense[f"{pfx}attn_hyper_connection.block_inject_weight.weight"],
                num_streams=num_streams,
                rms_norm_eps=rms_eps,
                backend=backend,
                device=device,
            )
            mlp_gr = FourStreamGatedResidual(
                hc_norm_w=dense[f"{pfx}mlp_hyper_connection.hc_norm.weight"],
                input_mix_down_w=dense[f"{pfx}mlp_hyper_connection.input_mix_weight_down.weight"],
                input_mix_up_w=dense[f"{pfx}mlp_hyper_connection.input_mix_weight_up.weight"],
                block_inject_w=dense[f"{pfx}mlp_hyper_connection.block_inject_weight.weight"],
                num_streams=num_streams,
                rms_norm_eps=rms_eps,
                backend=backend,
                device=device,
            )
        else:
            in_norm = RMSNorm(
                dense[f"{pfx}input_layernorm.weight"],
                eps=rms_eps,
                unit_offset=spec.unit_offset_rmsnorm,
                force_unit_offset=force_u_norm,
                backend=backend,
                device=device,
            )
            post_norm = RMSNorm(
                dense[f"{pfx}post_attention_layernorm.weight"],
                eps=rms_eps,
                unit_offset=spec.unit_offset_rmsnorm,
                force_unit_offset=force_u_norm,
                backend=backend,
                device=device,
            )

        mkind = spec.mixer_kind_for_layer(l_idx, explicit_types)
        mixer: SequenceMixer
        if mkind == "gdn" or f"{pfx}mixer.in_proj.weight" in dense:
            in_w = dense[f"{pfx}mixer.in_proj.weight"]
            conv_w = dense[f"{pfx}mixer.conv1d.weight"]
            on_w = dense[f"{pfx}mixer.norm.weight"]
            op_w = dense[f"{pfx}mixer.out_proj.weight"]
            dt_b = dense.get(f"{pfx}mixer.dt_bias")
            a_lg = dense.get(f"{pfx}mixer.A_log")
            num_v_h = (
                int(hf_cfg["linear_num_value_heads"])
                if "linear_num_value_heads" in hf_cfg
                else (int(dt_b.shape[0]) if dt_b is not None else max(1, op_w.shape[1] // 64))
            )
            dv = int(op_w.shape[1]) // num_v_h
            qkv_d = int(conv_w.shape[0])
            rem_qk = qkv_d - num_v_h * dv
            if "linear_num_key_heads" in hf_cfg and "linear_key_head_dim" in hf_cfg:
                num_k_h = int(hf_cfg["linear_num_key_heads"])
                dk = int(hf_cfg["linear_key_head_dim"])
            else:
                num_k_h = num_v_h
                dk = rem_qk // (2 * num_k_h)
            if conv_w.ndim == 3 and conv_w.shape[1] != 1 and conv_w.shape[2] == 1:
                conv_w = np.moveaxis(conv_w, 2, 1)
            gdn_gate_type = str(hf_cfg.get("output_gate_type", "silu"))
            mixer = GatedDeltaNetMixer(
                hidden_dim=manifest.hidden_dim,
                num_heads=num_v_h,
                num_k_heads=num_k_h,
                head_k_dim=dk,
                head_v_dim=dv,
                in_proj_w=in_w,
                conv_w=conv_w,
                out_norm_w=on_w,
                out_proj_w=op_w,
                dt_bias=dt_b,
                a_log=a_lg,
                conv_kernel=int(conv_w.shape[-1]) if conv_w.shape[-1] > 1 else int(conv_w.shape[1]),
                rms_norm_eps=rms_eps,
                output_gate_type=gdn_gate_type,
                backend=backend,
                device=device,
            )
        elif mkind == "gqa_sw":
            q_w = dense[f"{pfx}attn.q_proj.weight"]
            k_w = dense[f"{pfx}attn.k_proj.weight"]
            v_w = dense[f"{pfx}attn.v_proj.weight"]
            o_w = dense[f"{pfx}attn.o_proj.weight"]
            qn_w = dense.get(f"{pfx}attn.q_norm.weight")
            kn_w = dense.get(f"{pfx}attn.k_norm.weight")
            hd = int(cfg_hd) if cfg_hd is not None else (int(qn_w.shape[0]) if qn_w is not None else 128)
            mixer = StandardGQAMixer(
                hidden_dim=manifest.hidden_dim,
                num_q_heads=o_w.shape[1] // hd,
                num_kv_heads=k_w.shape[0] // hd,
                head_dim=hd,
                q_proj_w=q_w,
                k_proj_w=k_w,
                v_proj_w=v_w,
                o_proj_w=o_w,
                q_norm_w=qn_w,
                k_norm_w=kn_w,
                has_output_gate=(q_w.shape[0] == 2 * o_w.shape[1]),
                sliding_window=spec.sliding_window,
                rope_theta=rope_theta,
                rms_norm_eps=rms_eps,
                unit_offset_rmsnorm=spec.unit_offset_rmsnorm,
                force_unit_offset_rmsnorm=force_u_norm,
                backend=backend,
                device=device,
            )
        else:
            mixer = _build_attn_or_qsa(f"{pfx}attn.", rope_theta)

        router_w = dense[f"{pfx}moe.router.weight"]
        if isinstance(router_w, PrepackedInt4Weight | PrepackedInt8Weight):
            router_w = router_w.dequantize_f32()
        router = MoERouter(
            router_w,
            top_k=manifest.top_k,
            scoring=spec.router_scoring,
            renormalize=spec.renormalize_topk,
            score_bias=dense.get(f"{pfx}moe.router.score_bias"),
            backend=backend,
            device=device,
        )

        shared_ffn: SharedExpertFFN | None = None
        if f"{pfx}moe.shared_w13.weight" in dense:
            sh_gate = dense.get(f"{pfx}moe.shared_gate.weight")
            if isinstance(sh_gate, PrepackedInt4Weight | PrepackedInt8Weight):
                sh_gate = sh_gate.dequantize_f32()
            shared_ffn = SharedExpertFFN(
                dense[f"{pfx}moe.shared_w13.weight"],
                dense[f"{pfx}moe.shared_w2.weight"],
                gate_w=sh_gate,
                backend=backend,
                device=device,
            )

        if defer_warm:
            pool.populate_layer_warm(l_idx)
        moe_layer = TieredMoELayer(
            layer_idx=l_idx,
            router=router,
            pool=pool,
            shared_expert=shared_ffn,
            backend=backend,
            device=device,
            use_cuda_uva_for_warm=eff_uva,
            cuda_runner=cuda_runner,
            direct_arena_mx=direct_arena_mx,
        )
        if defer_warm and free_numpy_warm:
            pool.warm_bank[l_idx] = [None] * pool.layer_warm_cap(l_idx)
            if hasattr(pool, "warm_mid_bank"):
                pool.warm_mid_bank[l_idx] = [None] * pool.layer_warm_cap(l_idx)

        attn_res = HyperConnectionResidual(dense.get(f"{pfx}attn_res_scale.weight"), backend=backend, device=device)
        moe_res = HyperConnectionResidual(dense.get(f"{pfx}moe_res_scale.weight"), backend=backend, device=device)

        blocks.append(
            HybridMoEBlock(
                layer_idx=l_idx,
                input_norm=in_norm,
                mixer=mixer,
                post_attn_norm=post_norm,
                moe=moe_layer,
                attn_res=attn_res,
                moe_res=moe_res,
                attn_gr=attn_gr,
                mlp_gr=mlp_gr,
            )
        )

    ple_layer: PLEEngramLayer | None = None
    q38_ple_layer: Qwen38PLELayer | None = None
    q38_ple_idx = -1
    if manifest.has_ple_table and (sdir / "ple_ngram.bin").exists():
        cfg_ple_ids = hf_cfg.get("ple_layer_ids") or []
        p_idx = (
            manifest.ple_layer_idx
            if manifest.ple_layer_idx >= 0
            else (int(cfg_ple_ids[0]) - 1 if cfg_ple_ids else 1)
        )
        ple_pfx = f"layers.{p_idx}.ple."
        if f"{ple_pfx}key_proj.weight" in dense:
            q38_ple_idx = p_idx
            eos_raw = hf_cfg.get("eos_token_id", 248044)
            eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
            p_cw = dense[f"{ple_pfx}conv1d.weight"]
            if p_cw.ndim == 3 and p_cw.shape[1] != 1 and p_cw.shape[2] == 1:
                p_cw = np.moveaxis(p_cw, 2, 1)
            q38_ple_layer = Qwen38PLELayer(
                sdir / "ple_ngram.bin",
                row_bytes=manifest.ple_row_bytes,
                hidden_dim=manifest.hidden_dim,
                num_streams=num_streams,
                ngram_size=int(hf_cfg.get("ngram_size", 3)),
                heads_per_ngram=int(hf_cfg.get("heads_per_ngram", 8)),
                conv_kernel=int(hf_cfg.get("ple_conv_kernel_size", 4)),
                eos_id=eos_id,
                multipliers=dense[f"{ple_pfx}layer_multipliers"],
                head_vocab=dense[f"{ple_pfx}ngram_heads_vocab_sizes"],
                head_offset=dense[f"{ple_pfx}ngram_heads_offsets"],
                key_proj_w=dense[f"{ple_pfx}key_proj.weight"],
                value_proj_w=dense[f"{ple_pfx}value_proj.weight"],
                norm_key_w=dense[f"{ple_pfx}norm_key.weight"],
                norm_query_w=dense[f"{ple_pfx}norm_query.weight"],
                norm_conv_w=dense[f"{ple_pfx}norm_conv.weight"],
                conv_w=p_cw,
                rms_norm_eps=rms_eps,
                backend=backend,
                device=device,
            )
        elif "ple.proj.weight" in dense:
            ple_w = dense["ple.proj.weight"]
            if isinstance(ple_w, PrepackedInt4Weight | PrepackedInt8Weight):
                ple_w = ple_w.dequantize_f32()
            num_h = ple_w.shape[1] // manifest.ple_row_bytes
            ple_layer = PLEEngramLayer(
                sdir / "ple_ngram.bin",
                row_bytes=manifest.ple_row_bytes,
                num_heads=num_h,
                proj_w=ple_w,
                backend=backend,
                device=device,
            )

    mtp_weights: NativeMTPWeights | None = None
    if manifest.has_native_mtp:
        mtp_weights = load_native_mtp_weights(
            dense=dense,
            mtp_slab_dir=mtp_slab_dir,
            hf_cfg=hf_cfg,
            rope_theta=rope_theta,
            num_streams=num_streams,
            rms_eps=rms_eps,
            spec=spec,
            force_u_norm=force_u_norm,
            backend=backend,
            device=device,
            cuda_runner=cuda_runner,
            build_attn_fn=_build_attn_or_qsa,
        )

    dense.clear()
    gc.collect()

    model = cls(
        spec=spec,
        manifest=manifest,
        budget_plan=budget_plan,
        pool=pool,
        embed_w=embed_w,
        final_norm=final_norm,
        lm_head_w=lm_head_w,
        blocks=blocks,
        final_gr=final_gr,
        ple_layer=ple_layer,
        q38_ple_layer=q38_ple_layer,
        q38_ple_layer_idx=q38_ple_idx,
        mtp_weights=mtp_weights,
        backend=backend,
        device=device,
    )
    if eff_uva and backend == "torch" and str(device).startswith("cuda") and budget_plan.warm_2bit_slots_per_layer > 0:
        model.enable_selective_cold_cache(cache_cap=min(24, budget_plan.warm_2bit_slots_per_layer))
    return model
