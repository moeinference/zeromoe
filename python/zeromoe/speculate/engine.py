"""Unified `MoESpecEngine` with `Roofline Survival Gate` (`SuffixAutomaton` + `NativeMTP` + `RSS` + `Zero-Perm Verify`).

Co-designs MoE speculative decoding with physical memory bus limits:
- Measures/infers the active memory bus regime (`hbm_device`, `pcie_uva`, `nvme_ssd`).
- Bounds maximum draft depth `K` and confidence thresholds `tau_bus` so MoE Expert Union Explosion never
  reads more slow-bus bytes than the expected accepted token gain.
- Cascades `<5 us` Rust `SuffixAutomaton` -> `NativeMTP` (or external drafter) -> `Resident-Subnet Self-Speculation`
  (`RSS` with draft-overlapped PCIe DMA / NVMe async prefetch when `NativeMTP` is absent on offloaded tiers).
- Guarantees 100% greedy token-for-token parity against `M=1` decoding via O(1) hybrid GDN + QSA/GQA rollback.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from zeromoe._rs import PySuffixAutomaton
from zeromoe.cache.hybrid_state import HybridStateCache
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.registry import HybridMoEModel
from zeromoe.speculate.dflash_runner import DFlashRunner
from zeromoe.speculate.eco_gate import EcoTruncationGate, calibrate_bucket_kernels_and_cost_curve
from zeromoe.speculate.elb_prefetch import ExpertLookaheadBuffer
from zeromoe.speculate.expert_tree import (
    AllLayerSketchOracle,
    ExpertTreeBuilder,
    KFlashExpertTreeBuilder,
    Layer0ExpertOracle,
    SpecTreePlan,
    default_tier_costs,
    make_linear_tree_plan,
    verify_tree_greedy,
    verify_tree_greedy_with_margin,
)
from zeromoe.speculate.mtp_dflash import NativeMTPRunner, StaircaseConfidenceGate
from zeromoe.speculate.routing_memo import RoutingMemoTable
from zeromoe.speculate.zmoe_draft import ZeroMoEDraftRunner

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch


@dataclass(frozen=True)
class RooflineSurvivalPolicy:
    """Bus-aware speculative budget preventing MoE Expert Union Explosion across HBM, PCIe UVA, and NVMe SSD."""

    regime: str  # "hbm_device" | "pcie_uva" | "nvme_ssd"
    max_sa_draft: int
    sa_min_match_len: int
    max_mtp_draft: int
    max_rss_draft: int
    confidence_gate: StaircaseConfidenceGate
    min_survival_accept_rate: float
    cache_max_snapshots: int


def derive_roofline_survival_policy(model: HybridMoEModel) -> RooflineSurvivalPolicy:
    """Derive physical speculative budget from the model's live 3-tier placement (`HBM` vs `PCIe UVA` vs `NVMe`)."""
    if not model.is_mode_a:
        # Cold NVMe SSD streaming: SLRU zero-copy direct_arena + async top-9 lookahead amortizes high-confidence
        # M=3..4 verification while preventing low-confidence draft tokens from triggering cold SSD tail reads.
        return RooflineSurvivalPolicy(
            regime="nvme_ssd",
            max_sa_draft=10,
            sa_min_match_len=5,
            max_mtp_draft=3,
            max_rss_draft=3,
            confidence_gate=StaircaseConfidenceGate(base_threshold=0.28, step_slope=0.12, max_threshold=0.85),
            min_survival_accept_rate=0.28,
            cache_max_snapshots=3,
        )

    is_1step_mtp = model.mtp_weights is not None and model.mtp_weights.kind == "qwen3_next"
    is_nested = getattr(model, "is_nested_4bit", False)
    is_pcie_uva = model.backend == "torch" and any(
        bool(getattr(b.moe, "use_cuda_uva_for_warm", False)) for b in model.blocks
    )
    if is_pcie_uva:
        total_e = max(1, model.manifest.num_experts)
        hot_ratio = model.pool.hot_cap / float(total_e)
        # In Profile N (`is_nested`), ALL 256 experts' Hi-2.5b planes live in HBM (`0` dropped experts, `0` PCIe)!
        rss_k = (4 if (is_nested or hot_ratio >= 0.35) else 0) if model.mtp_weights is None else 0
        return RooflineSurvivalPolicy(
            regime="pcie_uva",
            max_sa_draft=11,
            sa_min_match_len=6,
            max_mtp_draft=2 if is_1step_mtp else 3,
            max_rss_draft=rss_k,
            confidence_gate=(
                StaircaseConfidenceGate(base_threshold=0.45, step_slope=0.22, max_threshold=0.88)
                if is_1step_mtp
                else StaircaseConfidenceGate(base_threshold=0.35, step_slope=0.14, max_threshold=0.85)
            ),
            min_survival_accept_rate=0.35,
            cache_max_snapshots=8,
        )

    return RooflineSurvivalPolicy(
        regime="hbm_device",
        max_sa_draft=11,
        sa_min_match_len=6,
        max_mtp_draft=2 if is_1step_mtp else 4,
        max_rss_draft=4 if (is_nested and model.mtp_weights is None) else 0,
        confidence_gate=(
            StaircaseConfidenceGate(base_threshold=0.38, step_slope=0.22, max_threshold=0.88)
            if is_1step_mtp
            else StaircaseConfidenceGate(base_threshold=0.25, step_slope=0.10, max_threshold=0.85)
        ),
        min_survival_accept_rate=0.25,
        cache_max_snapshots=12,
    )


@dataclass
class SpecGenerationResult:
    output_tokens: list[int]
    prefill_matched_tokens: int
    prefill_ms: float
    decode_ms: float
    tok_per_sec: float
    verify_steps: int
    suffix_drafted: int
    suffix_accepted: int
    mtp_drafted: int
    mtp_accepted: int
    mean_tokens_per_verify: float
    rss_drafted: int = 0
    rss_accepted: int = 0
    spec_regime: str = "hbm_device"
    tree_branches: int = 0
    tree_rescues: int = 0
    memo_hits: int = 0
    margin_fallbacks: int = 0


class MoESpecEngine:
    """Unified MoE-Native Speculative Engine (`SuffixAutomaton` -> `NativeMTP` -> `RSS` + `Roofline Survival Gate`)."""

    def __init__(
        self,
        model: HybridMoEModel,
        *,
        state_cache: HybridStateCache | None = None,
        max_draft_tokens: int | None = None,
        max_mtp_draft_tokens: int | None = None,
        max_rss_draft_tokens: int | None = None,
        enable_suffix_automaton: bool = True,
        enable_dflash: bool = True,
        enable_native_mtp: bool = True,
        enable_rss_fallback: bool = True,
        adaptive_survival_gate: bool | None = None,
        external_drafter: Callable[[Any, int, list[int], int], list[int]] | None = None,
        confidence_gate: StaircaseConfidenceGate | None = None,
        eco_gate: EcoTruncationGate | None = None,
        tree_mode: str = "expert",
        rss_draft_mode: str = "drop",
        force_rss_only: bool = False,
        enable_ssd_prefetch: bool = True,
        enable_routing_memo: bool | None = None,
        expert_budget: int | None = None,
        margin_gate_tau: float = 0.0,
        enable_elb_prefetch: bool | None = None,
        rss_skip_ratio: float | None = None,
        rss_skip_layer_ratio: float = 0.0,
        rebalance_interval: int = 256,
        autotune_kernels: bool = False,
        use_q1_shadow: bool | None = None,
        defer_cold_tail: int = 0,
    ) -> None:
        self.model = model
        self.use_q1_shadow: bool = (model.backend == "mlx") if use_q1_shadow is None else bool(use_q1_shadow)
        if expert_budget is not None and int(expert_budget) > 0 and hasattr(model, "set_expert_budget"):
            model.set_expert_budget(int(expert_budget))
        self.margin_gate_tau: float = max(0.0, float(margin_gate_tau))
        self.survival_policy = derive_roofline_survival_policy(model)
        self.state_cache = (
            state_cache
            if state_cache is not None
            else HybridStateCache(
                max_snapshots=self.survival_policy.cache_max_snapshots,
                cursor_kv=(model.backend == "mlx"),
            )
        )
        default_max_d = self.survival_policy.max_sa_draft if max_draft_tokens is None else int(max_draft_tokens)
        self.max_draft_tokens = min(15, max(0, default_max_d))

        default_mtp_d = (
            self.survival_policy.max_mtp_draft if max_mtp_draft_tokens is None else int(max_mtp_draft_tokens)
        )
        self.max_mtp_draft_tokens = min(self.max_draft_tokens, max(0, default_mtp_d))

        default_rss_d = (
            self.survival_policy.max_rss_draft if max_rss_draft_tokens is None else int(max_rss_draft_tokens)
        )
        self.max_rss_draft_tokens = min(self.max_draft_tokens, max(0, default_rss_d))

        self.enable_suffix_automaton = enable_suffix_automaton
        self.enable_rss_fallback = enable_rss_fallback
        # Disable dynamic k-throttling only when caller explicitly supplies a synthetic test gate/drafter
        self.adaptive_survival_gate = (
            (confidence_gate is None and external_drafter is None)
            if adaptive_survival_gate is None
            else bool(adaptive_survival_gate)
        )
        self.external_drafter = external_drafter
        is_mix_hbm = (
            self.survival_policy.regime == "hbm_device"
            and model.pool.hot_cap > 0
            and model.pool.warm_cap > 0
        )
        has_budget = any(int(getattr(b.moe, "expert_budget", 0) or 0) > 0 for b in model.blocks)
        self._use_mix_curve = bool(is_mix_hbm or (has_budget and self.survival_policy.regime == "hbm_device"))
        eco_regime = "mix_hbm" if self._use_mix_curve else self.survival_policy.regime
        if eco_gate is not None:
            self.eco_gate = eco_gate
        else:
            self.eco_gate = EcoTruncationGate(regime=eco_regime)
            if self.max_draft_tokens > 0 and getattr(model, "hidden_dim", 0) >= 512:
                cal_curve = calibrate_bucket_kernels_and_cost_curve(model, autotune=bool(autotune_kernels))
                self.eco_gate.update_cost_curve(cal_curve)
        self.zmoe_draft_runner: ZeroMoEDraftRunner | None = None
        self.dflash_runner: DFlashRunner | ZeroMoEDraftRunner | None = None
        if enable_dflash and self.max_draft_tokens > 0:
            slab_dir = getattr(model.pool, "slab_dir", None)
            if slab_dir is not None:
                # Priority 1: Standalone MoE-native `ZeroMoE-Draft` (works across HBM, PCIe UVA, AND NVMe SSD!)
                self.zmoe_draft_runner = ZeroMoEDraftRunner.try_load(model, slab_dir)
                if self.zmoe_draft_runner is not None:
                    self.dflash_runner = self.zmoe_draft_runner
                elif self.survival_policy.regime in ("hbm_device", "pcie_uva"):
                    # Priority 2: Legacy external `DFlash` block-diffusion fallback
                    self.dflash_runner = DFlashRunner.try_load(model, slab_dir)
                if self.dflash_runner is not None:
                    model.set_dflash_capture_layers(self.dflash_runner.cfg.target_layer_ids)
                    model.attach_dflash_observer(self.dflash_runner)
        self.mtp_runner: NativeMTPRunner | None = None
        if enable_native_mtp and self.dflash_runner is None and model.mtp_weights is not None:
            eff_gate = confidence_gate if confidence_gate is not None else self.survival_policy.confidence_gate
            self.mtp_runner = NativeMTPRunner(model, gate=eff_gate)
        self.tree_mode: str = str(tree_mode).strip().lower()
        self.sketch_oracle: AllLayerSketchOracle | None = None
        self.tree_builder: ExpertTreeBuilder | KFlashExpertTreeBuilder | None = None
        self.kflash_builder: KFlashExpertTreeBuilder | None = None
        self.gpu_kflash_builder: Any = None
        if self.zmoe_draft_runner is not None:
            t_costs = default_tier_costs(self.survival_policy.regime, is_mix_hbm=is_mix_hbm)
            self.sketch_oracle = AllLayerSketchOracle(model, self.zmoe_draft_runner, tier_costs=t_costs)
        is_dflash2_active = isinstance(self.dflash_runner, DFlashRunner) and self.dflash_runner.cfg.is_dflash2
        use_kflash = (self.tree_mode == "kflash") or (self.tree_mode == "expert" and is_dflash2_active)
        if (use_kflash or self.tree_mode in ("expert", "prob")) and self.max_draft_tokens > 0:
            oracle: Any = (
                self.sketch_oracle
                if self.sketch_oracle is not None
                else Layer0ExpertOracle(
                    model,
                    tier_costs=default_tier_costs(self.survival_policy.regime, is_mix_hbm=is_mix_hbm),
                )
            )
            if use_kflash:
                kf_pen = (
                    0.30
                    if self.survival_policy.regime == "nvme_ssd"
                    else (0.18 if self.survival_policy.regime == "pcie_uva" else 0.04)
                )
                max_m_kf = max(4, self.max_draft_tokens + 1)
                self.kflash_builder = KFlashExpertTreeBuilder(
                    oracle=oracle,
                    max_m=max_m_kf,
                    cold_miss_penalty=kf_pen,
                    lockout_cycles=32,
                    update_interval=16,
                )
                if (
                    HAS_TORCH
                    and model.backend == "torch"
                    and str(getattr(model, "device", "")).startswith("cuda")
                    and torch.cuda.is_available()
                ):
                    from zeromoe.kernels.cuda_kflash_tree import GpuKFlashExpertTreeBuilder

                    self.gpu_kflash_builder = GpuKFlashExpertTreeBuilder(
                        max_m=max_m_kf,
                        cold_miss_penalty=kf_pen,
                        lockout_cycles=32,
                        update_interval=16,
                        device=model.device,
                    )
                    self.kflash_builder.gpu_builder = self.gpu_kflash_builder
                self.tree_builder = self.kflash_builder
            else:
                self.tree_builder = ExpertTreeBuilder(oracle=oracle, expert_aware=(self.tree_mode == "expert"))
        self.rss_draft_mode: str = rss_draft_mode
        self.force_rss_only: bool = bool(force_rss_only)
        self.enable_ssd_prefetch: bool = bool(enable_ssd_prefetch)
        has_gdn = any("GatedDeltaNet" in type(b.mixer).__name__ for b in model.blocks)
        eff_memo = (not has_gdn) if enable_routing_memo is None else bool(enable_routing_memo)
        use_memo = bool(
            eff_memo
            and (self.survival_policy.regime in ("pcie_uva", "nvme_ssd") or getattr(model, "is_nested_4bit", False))
        )
        self.routing_memo: RoutingMemoTable | None = (
            RoutingMemoTable(len(model.blocks)) if use_memo and model.blocks else None
        )
        eff_skip_ratio = float(rss_skip_layer_ratio if rss_skip_ratio is None else rss_skip_ratio)
        self.rss_skip_ratio: float = max(0.0, min(0.5, eff_skip_ratio))
        self.rss_skip_layer_ratio: float = self.rss_skip_ratio
        self.defer_cold_tail: int = max(0, int(defer_cold_tail))
        self.rebalance_interval: int = max(0, int(rebalance_interval))
        if self.rebalance_interval > 0:
            model._rebalance_interval = self.rebalance_interval
        use_elb = (
            (self.survival_policy.regime in ("pcie_uva", "nvme_ssd") or self.rss_skip_ratio > 0.0)
            if enable_elb_prefetch is None
            else bool(enable_elb_prefetch)
        )
        self.elb: ExpertLookaheadBuffer | None = (
            ExpertLookaheadBuffer(
                model,
                lookahead_layers=2 if self.survival_policy.regime == "nvme_ssd" else 3,
            )
            if (use_elb and model.blocks)
            else None
        )
        self._res_masks: list[Any] | None = None

    def _prefetch_ple_draft_async(
        self,
        draft_tokens_or_2d: Any = None,
        *,
        cur_tok: int | None = None,
        tree_plan: Any | None = None,
        init_q38_history: list[int] | None = None,
        engram_context_tail: list[int] | None = None,
    ) -> int:
        """Kick off non-blocking Rust Direct-Clock PLE N-gram prefetch while draft/tree/DMA steps run."""
        warmed = 0
        q38_ple = getattr(self.model, "q38_ple_layer", None)
        if q38_ple is not None and hasattr(q38_ple, "prefetch_draft_tokens_async"):
            warmed += int(
                q38_ple.prefetch_draft_tokens_async(
                    draft_tokens_or_2d,
                    cur_tok=cur_tok,
                    init_history=init_q38_history,
                    tree_plan=tree_plan,
                )
            )
        engram_ple = getattr(self.model, "ple_layer", None)
        if engram_ple is not None and hasattr(engram_ple, "prefetch_draft_tokens_async"):
            ctx_tail = (
                list(engram_context_tail)[-2:]
                if engram_context_tail is not None
                else list(getattr(self.model, "_token_history", ()))[-2:]
            )
            warmed += int(
                engram_ple.prefetch_draft_tokens_async(
                    draft_tokens_or_2d,
                    cur_tok=cur_tok,
                    context_tail=ctx_tail,
                    tree_plan=tree_plan,
                )
            )
        return warmed

    def _select_token(
        self,
        logits_1d: Any,
        *,
        temperature: float = 0.0,
        allowed_token_ids: list[int] | None = None,
    ) -> int:
        if int(getattr(logits_1d, "ndim", 1)) == 0:
            if self.model.backend == "mlx":
                mx.eval(logits_1d)
            return int(logits_1d.item())
        if self.model.backend == "mlx":
            lf = logits_1d.astype(mx.float32)
            if allowed_token_ids is not None:
                mask = np.full((self.model.vocab_size,), -1e9, dtype=np.float32)
                mask[allowed_token_ids] = 0.0
                lf = lf + mx.array(mask)
            if temperature <= 1e-6:
                t_id = mx.argmax(lf)
                mx.eval(t_id)
                return int(t_id.item())
            probs = mx.softmax(lf / float(temperature), axis=-1)
            mx.eval(probs)
            p_np = np.array(probs, dtype=np.float64)
            p_np /= p_np.sum()
            return int(np.random.choice(len(p_np), p=p_np))

        lf = logits_1d.to(torch.float32)
        if allowed_token_ids is not None:
            masked = torch.full_like(lf, -1e9)
            idx = torch.tensor(allowed_token_ids, device=lf.device, dtype=torch.int64)
            masked[idx] = lf[idx]
            lf = masked
        if temperature <= 1e-6:
            return int(torch.argmax(lf).item())
        probs = torch.softmax(lf / float(temperature), dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def _draft_rss_resident(
        self,
        cur_tok: int,
        k_budget: int,
        *,
        eos_token_ids: set[int] | None,
        allowed_token_ids: list[int] | None,
    ) -> list[int]:
        """Draft up to `k_budget` tokens using ONLY fast-tier resident experts (`0` PCIe UVA / `0` NVMe reads)."""
        if self._res_masks is None:
            self._res_masks = self.model.resident_masks()
        use_oracle_ssd = (not self.model.is_mode_a) and self.enable_ssd_prefetch
        use_cold_dma = self.model.has_selective_cold_cache
        if use_cold_dma:
            self.model.begin_cold_prefetch_window()

        base_q38_hist = (
            list(self.model.q38_ple_layer._history) if getattr(self.model, "q38_ple_layer", None) is not None else None
        )
        base_engram_ctx = list(getattr(self.model, "_token_history", ()))[-2:]
        self.model.begin_speculative(save_base_state=True)
        skip_layers = (
            self.elb.select_rss_skip_layers(self.rss_skip_ratio)
            if (self.elb is not None and self.rss_skip_ratio > 0.0)
            else None
        )
        self.model.set_draft_resident(self._res_masks, self.rss_draft_mode, skip_moe_layers=skip_layers)
        traces = self.model.set_router_record(use_oracle_ssd)
        draft_tokens: list[int] = []
        d_tok = cur_tok
        use_greedy_draft = (
            allowed_token_ids is None
            and self.use_q1_shadow
            and getattr(self.model, "use_q1_shadow", True)
        )
        try:
            for _ in range(k_budget):
                lgd, _ = self.model.forward_with_hidden(
                    [d_tok],
                    enable_nvme_lookahead=False,
                    greedy_only=use_greedy_draft,
                )
                if use_oracle_ssd:
                    for l_idx, tr in enumerate(traces):
                        if not tr:
                            continue
                        last_ids = tr[-1]
                        if self.model.backend == "mlx":
                            mx.eval(last_ids)
                            eids = np.array(last_ids, dtype=np.int32).reshape(-1).tolist()
                        else:
                            eids = last_ids.detach().cpu().numpy().reshape(-1).tolist()
                        self.model.pool.prefetch_layer_hints(l_idx, eids)
                d_tok = self._select_token(lgd[0], temperature=0.0, allowed_token_ids=allowed_token_ids)
                if use_cold_dma:
                    self.model.prefetch_predicted_cold_from_trace()
                draft_tokens.append(d_tok)
                self._prefetch_ple_draft_async(
                    draft_tokens,
                    cur_tok=cur_tok,
                    init_q38_history=base_q38_hist,
                    engram_context_tail=base_engram_ctx,
                )
                if eos_token_ids and d_tok in eos_token_ids:
                    break
        finally:
            if use_oracle_ssd:
                self.model.set_router_record(False)
            self.model.set_draft_resident(None)
            self.model.commit_speculative(0, len(draft_tokens))
        return draft_tokens

    def _draft_bitplane_hi(
        self,
        cur_tok: int,
        k_budget: int,
        *,
        eos_token_ids: set[int] | None,
        allowed_token_ids: list[int] | None,
    ) -> list[int]:
        """Nested `2+2` (`Profile N`) Self-Speculation: draft on HBM `Hi-2.5b` + async `Lo-2b` cold DMA prefetch."""
        base_q38_hist = (
            list(self.model.q38_ple_layer._history) if getattr(self.model, "q38_ple_layer", None) is not None else None
        )
        base_engram_ctx = list(getattr(self.model, "_token_history", ()))[-2:]
        self.model.begin_speculative(save_base_state=True)
        skip_layers = (
            self.elb.select_rss_skip_layers(self.rss_skip_ratio)
            if (self.elb is not None and self.rss_skip_ratio > 0.0)
            else None
        )
        self.model.set_draft_bitplane_hi(True, skip_moe_layers=skip_layers)
        use_cold_dma = self.model.has_selective_cold_cache
        if use_cold_dma:
            self.model.begin_cold_prefetch_window()
        draft_tokens: list[int] = []
        d_tok = cur_tok
        use_greedy_draft = (
            allowed_token_ids is None
            and self.use_q1_shadow
            and getattr(self.model, "use_q1_shadow", True)
        )
        try:
            for _ in range(k_budget):
                lgd, _ = self.model.forward_with_hidden(
                    [d_tok],
                    enable_nvme_lookahead=False,
                    greedy_only=use_greedy_draft,
                )
                d_tok = self._select_token(lgd[0], temperature=0.0, allowed_token_ids=allowed_token_ids)
                if use_cold_dma:
                    self.model.prefetch_predicted_cold_from_trace()
                draft_tokens.append(d_tok)
                self._prefetch_ple_draft_async(
                    draft_tokens,
                    cur_tok=cur_tok,
                    init_q38_history=base_q38_hist,
                    engram_context_tail=base_engram_ctx,
                )
                if eos_token_ids and d_tok in eos_token_ids:
                    break
        finally:
            self.model.set_draft_bitplane_hi(False)
            for blk in self.model.blocks:
                blk.skip_moe_in_draft = False
            self.model.commit_speculative(0, len(draft_tokens))
        return draft_tokens

    def generate(
        self,
        prompt_tokens: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        eos_token_ids: set[int] | None = None,
        seed_reference_tokens: list[int] | None = None,
        allowed_token_ids: list[int] | None = None,
        b_active: int = 1,
        use_radix_cache: bool = True,
        on_tokens: Callable[[list[int]], None] | None = None,
        json_pda_masker: Any | None = None,
        stop_check: Callable[[list[int]], bool] | None = None,
    ) -> SpecGenerationResult:
        """Generate up to `max_new_tokens` using `HybridStateCache` + `MoESpecEngine` (`Roofline Survival Gate`)."""
        regime = self.survival_policy.regime
        if max_new_tokens <= 0:
            return SpecGenerationResult([], 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0, 0, regime)

        max_m_per_seq = max(1, 16 // max(1, int(b_active)))
        eff_max_draft = 0 if temperature > 1e-6 else min(self.max_draft_tokens, max_m_per_seq - 1)
        use_greedy_lm_head = (
            temperature <= 1e-6
            and allowed_token_ids is None
            and self.use_q1_shadow
            and getattr(self.model, "use_q1_shadow", True)
        )

        sa = PySuffixAutomaton(expected_tokens=131072)
        if seed_reference_tokens:
            sa.extend_tokens([int(t) for t in seed_reference_tokens])
        sa.extend_tokens([int(t) for t in prompt_tokens])
        if self.dflash_runner is not None:
            self.dflash_runner.prepare_prompt(prompt_tokens)
        if self.mtp_runner is not None:
            self.mtp_runner.prepare_prompt(prompt_tokens)

        t0 = time.perf_counter()
        rec_memo = self.routing_memo is not None and len(prompt_tokens) >= 2
        pf_traces = self.model.set_router_record(True) if rec_memo else []
        try:
            if use_radix_cache:
                last_logits, last_hidden, matched_len = self.state_cache.prefill(self.model, prompt_tokens)
            else:
                self.model.reset_cache()
                if regime == "pcie_uva" and len(prompt_tokens) > 256 and not rec_memo:
                    logits_all, hidden_all = self.model.forward_prefill_chunked_ram_offload(
                        prompt_tokens, layer_group=4, sub_chunk_size=256, last_logits_only=True
                    )
                else:
                    logits_all, hidden_all = self.model.forward_with_hidden(
                        prompt_tokens,
                        last_logits_only=True,
                        greedy_only=use_greedy_lm_head,
                    )
                last_logits, last_hidden, matched_len = logits_all[-1:], hidden_all[-1:], 0
                if self.dflash_runner is not None:
                    self.dflash_runner.ingest_target_features(self.model._dflash_captured_layers)
            if rec_memo and self.routing_memo is not None and matched_len < len(prompt_tokens):
                prev_p = int(prompt_tokens[matched_len - 1]) if matched_len > 0 else -1
                self.routing_memo.record_trace_sequence(prev_p, prompt_tokens[matched_len:], pf_traces)
        finally:
            if rec_memo:
                self.model.set_router_record(False)
        first_tok = self._select_token(last_logits[0], temperature=temperature, allowed_token_ids=allowed_token_ids)
        if self.model.backend == "mlx" and HAS_MLX:
            mx.eval(last_hidden)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        # On MLX Mode B unified memory, slice-updating 48 warm banks per prompt triggers Copy-on-Write buffer growth;
        # rely on offline Zipf calibration / explicit warm_session_experts() calls instead of per-prompt churn.
        if (
            not self.model.is_mode_a
            and self.model.backend != "mlx"
            and self.model.pool.warm_cap > 0
            and len(prompt_tokens) >= 8
        ):
            self.model.warm_session_experts(min_hits=2, keep_cpu_copy=False)
            self._res_masks = None

        generated: list[int] = [first_tok]
        full_seq: list[int] = [*prompt_tokens, first_tok]
        sa.extend_tokens([first_tok])
        pda_state = json_pda_masker.advance_token_id(first_tok) if json_pda_masker is not None else None
        if on_tokens is not None:
            on_tokens([first_tok])

        t_dec0 = time.perf_counter()

        if (eos_token_ids and first_tok in eos_token_ids) or (stop_check is not None and stop_check(generated)):
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            return SpecGenerationResult(
                generated, matched_len, prefill_ms, decode_ms, 0.0, 0, 0, 0, 0, 0, 1.0, 0, 0, regime
            )

        cur_tok = first_tok
        cur_hidden = last_hidden
        verify_steps = 0
        sa_drafted = 0
        sa_accepted = 0
        mtp_drafted = 0
        mtp_accepted = 0
        rss_drafted = 0
        rss_accepted = 0
        tree_branches = 0
        tree_rescues = 0
        memo_hits = 0
        margin_fallbacks = 0
        # Online Roofline Survival EWMA: dynamically throttles neural draft depth if acceptance collapses
        neural_accept_ema = 0.70
        pending_df_caps: tuple[list[Any], int, list[int] | None] | None = None

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            k_budget = min(eff_max_draft, rem - 1) if rem > 1 else 0

            draft_tokens: list[int] = []
            active_tree: SpecTreePlan | None = None
            draft_src = "none"

            if k_budget > 0:
                # Stage 1: <5 us Zero-VRAM Rust Suffix Automaton
                if self.enable_suffix_automaton:
                    tail = full_seq[-16:]
                    min_ml = self.survival_policy.sa_min_match_len
                    cand, match_len = sa.draft_continuation(
                        [int(t) for t in tail], max_k=k_budget, min_match_len=min_ml
                    )
                    if cand and match_len >= min_ml:
                        sa_cap = min(k_budget, max(3, match_len)) if regime == "nvme_ssd" else k_budget
                        sa_cand = [int(t) for t in cand[:sa_cap]]
                        if json_pda_masker is not None and pda_state is not None:
                            sa_cand = json_pda_masker.truncate_draft_sequence(sa_cand, pda_state)
                        if sa_cand:
                            draft_tokens = sa_cand
                            draft_src = "sa"
                            sa_drafted += len(draft_tokens)
                            self._prefetch_ple_draft_async(draft_tokens, cur_tok=cur_tok)

                # Roofline Survival Gate cap on neural drafters (`NativeMTP` / `RSS`)
                neural_scale = 1.0
                if self.adaptive_survival_gate:
                    if neural_accept_ema < self.survival_policy.min_survival_accept_rate:
                        neural_scale = 0.34  # Probe 1 token until acceptance recovers
                    elif neural_accept_ema < 0.50:
                        neural_scale = 0.67

                # Stage 2: External block drafter, Eco-DFlash Block Diffusion, or NativeMTP
                if not draft_tokens and self.external_drafter is not None:
                    mtp_k = min(k_budget, self.max_mtp_draft_tokens)
                    if mtp_k > 0:
                        draft_tokens = [int(t) for t in self.external_drafter(cur_hidden, cur_tok, full_seq, mtp_k)]
                        draft_src = "mtp"
                        mtp_drafted += len(draft_tokens)
                        if draft_tokens:
                            self._prefetch_ple_draft_async(draft_tokens, cur_tok=cur_tok)
                elif not draft_tokens and self.dflash_runner is not None:
                    df_cap_k = min(k_budget, 11) if self._use_mix_curve else min(k_budget, 7)
                    df_gamma = 0.35 if isinstance(self.dflash_runner, DFlashRunner) else None
                    cg_buckets = (
                        ((4, 5, 6, 8, 12) if self._use_mix_curve else (4, 5, 6, 8))
                        if getattr(self.model, "_cg_enabled", False)
                        else None
                    )
                    if self.tree_builder is not None and temperature <= 1e-6:
                        df_top_b = (
                            max(4, min(16, self.dflash_runner.cfg.selector_top_k or 16))
                            if (
                                self.kflash_builder is not None
                                and isinstance(self.dflash_runner, DFlashRunner)
                                and self.dflash_runner.cfg.is_dflash2
                            )
                            else 4
                        )
                        if (
                            json_pda_masker is None
                            and self.gpu_kflash_builder is not None
                            and self.kflash_builder is not None
                            and self.tree_builder is self.kflash_builder
                            and isinstance(self.dflash_runner, DFlashRunner)
                            and self.model.backend == "torch"
                            and getattr(self.model, "_cg_enabled", False)
                        ):
                            if pending_df_caps is not None:
                                p_caps, p_nv, p_path = pending_df_caps
                                pending_df_caps = None
                                df_ids_dev, df_probs_dev = self.dflash_runner.step_and_draft_topk_gpu(
                                    p_caps, p_nv, cur_tok, max_k=df_cap_k, top_b=df_top_b, path_indices=p_path
                                )
                            else:
                                df_ids_dev, df_probs_dev = self.dflash_runner.draft_block_topk_gpu(
                                    cur_tok, max_k=df_cap_k, top_b=df_top_b
                                )
                            active_tree = self.kflash_builder.build_optimal_for_buckets_gpu(
                                cur_tok,
                                df_ids_dev,
                                df_probs_dev,
                                eco_gate=self.eco_gate,
                                max_k=df_cap_k,
                                allowed_m_buckets=cg_buckets,
                                prob_gamma=df_gamma,
                            )
                        else:
                            if pending_df_caps is not None:
                                p_caps, p_nv, p_path = pending_df_caps
                                pending_df_caps = None
                                df_toks_2d, df_probs_2d = self.dflash_runner.step_and_draft_topk(
                                    p_caps, p_nv, cur_tok, max_k=df_cap_k, top_b=df_top_b, path_indices=p_path
                                )
                            else:
                                df_toks_2d, df_probs_2d = self.dflash_runner.draft_block_topk(
                                    cur_tok, max_k=df_cap_k, top_b=df_top_b
                                )
                            if json_pda_masker is not None and pda_state is not None:
                                df_toks_2d, df_probs_2d = json_pda_masker.filter_topk_grid(
                                    df_toks_2d, df_probs_2d, state=pda_state
                                )
                            if df_toks_2d:
                                self._prefetch_ple_draft_async(df_toks_2d, cur_tok=cur_tok)
                                active_tree = self.tree_builder.build_optimal_for_buckets(
                                    cur_tok,
                                    df_toks_2d,
                                    df_probs_2d,
                                    eco_gate=self.eco_gate,
                                    max_k=min(df_cap_k, len(df_toks_2d)),
                                    allowed_m_buckets=cg_buckets,
                                    prob_gamma=df_gamma,
                                )
                        if active_tree is not None:
                            draft_src = "mtp"
                            mtp_drafted += max(0, active_tree.num_nodes - 1)
                    else:
                        if pending_df_caps is not None:
                            p_caps, p_nv, p_path = pending_df_caps
                            pending_df_caps = None
                            if p_path is not None:
                                df_t2, df_p2 = self.dflash_runner.step_and_draft_topk(
                                    p_caps, p_nv, cur_tok, max_k=df_cap_k, top_b=1, path_indices=p_path
                                )
                                df_toks, df_probs = [r[0] for r in df_t2], [r[0] for r in df_p2]
                            else:
                                df_toks, df_probs = self.dflash_runner.step_and_draft(
                                    p_caps, p_nv, cur_tok, max_k=df_cap_k
                                )
                        else:
                            df_toks, df_probs = self.dflash_runner.draft_block(cur_tok, max_k=df_cap_k)
                        k_opt = (
                            self.eco_gate.select_m(
                                df_probs,
                                max_k=df_cap_k,
                                allowed_m_buckets=cg_buckets,
                                prob_gamma=df_gamma,
                            )
                            - 1
                        )
                        if k_opt > 0:
                            draft_tokens = df_toks[:k_opt]
                            draft_src = "mtp"
                            mtp_drafted += len(draft_tokens)
                            self._prefetch_ple_draft_async(draft_tokens, cur_tok=cur_tok)
                elif not draft_tokens and self.mtp_runner is not None:
                    raw_mtp_k = min(k_budget, self.max_mtp_draft_tokens)
                    mtp_k = max(1, int(round(raw_mtp_k * neural_scale))) if raw_mtp_k > 0 else 0
                    if mtp_k > 0:
                        mtp_cg_buckets = (
                            (2, 3, 4, 5, 6, 8, 12) if getattr(self.model, "_cg_enabled", False) else None
                        )
                        force_no_gate = float(getattr(self.mtp_runner.gate, "base_threshold", 0.1)) <= 0.0
                        if self.tree_builder is not None and temperature <= 1e-6:
                            mtp_t2, mtp_p2 = self.mtp_runner.draft_topk(cur_hidden, cur_tok, max_k=mtp_k, top_b=4)
                            if json_pda_masker is not None and pda_state is not None and mtp_t2:
                                mtp_t2, mtp_p2 = json_pda_masker.filter_topk_grid(
                                    mtp_t2, mtp_p2, state=pda_state
                                )
                            if mtp_t2:
                                self._prefetch_ple_draft_async(mtp_t2, cur_tok=cur_tok)
                            if mtp_t2 and (
                                force_no_gate
                                or self.mtp_runner.gate.accepts(mtp_p2[0][0], 0)
                                or sum(mtp_p2[0][:3]) >= 0.65
                            ):
                                if force_no_gate:
                                    active_tree = self.tree_builder.build(
                                        cur_tok, mtp_t2, mtp_p2, target_m=min(k_budget + 1, mtp_k + 2)
                                    )
                                else:
                                    active_tree = self.tree_builder.build_optimal_for_buckets(
                                        cur_tok,
                                        mtp_t2,
                                        mtp_p2,
                                        eco_gate=self.eco_gate,
                                        max_k=mtp_k,
                                        allowed_m_buckets=mtp_cg_buckets,
                                    )
                                if active_tree is not None:
                                    draft_src = "mtp"
                                    mtp_drafted += max(0, active_tree.num_nodes - 1)
                        else:
                            mtp_t2, mtp_p2 = self.mtp_runner.draft_topk(cur_hidden, cur_tok, max_k=mtp_k, top_b=1)
                            if mtp_t2:
                                mtp_toks = [r[0] for r in mtp_t2]
                                mtp_probs = [r[0] for r in mtp_p2]
                                k_opt = (
                                    len(mtp_toks)
                                    if force_no_gate
                                    else (
                                        self.eco_gate.select_m(
                                            mtp_probs, max_k=len(mtp_toks), allowed_m_buckets=mtp_cg_buckets
                                        )
                                        - 1
                                    )
                                )
                                if k_opt > 0:
                                    draft_tokens = mtp_toks[:k_opt]
                                    draft_src = "mtp"
                                    mtp_drafted += len(draft_tokens)
                                    self._prefetch_ple_draft_async(draft_tokens, cur_tok=cur_tok)
                # Stage 3: Nested `2+2` BitPlane-Hi Self-Speculation (`Profile N`) or Resident-Subnet (`RSS`)
                elif (
                    not draft_tokens
                    and self.enable_rss_fallback
                    and self.max_rss_draft_tokens > 0
                    and (
                        self.force_rss_only
                        or getattr(self.model, "is_nested_4bit", False)
                        or regime in ("pcie_uva", "nvme_ssd")
                    )
                ):
                    raw_rss_k = min(k_budget, self.max_rss_draft_tokens)
                    rss_k = max(1, int(round(raw_rss_k * neural_scale))) if raw_rss_k > 0 else 0
                    if rss_k > 0:
                        if getattr(self.model, "is_nested_4bit", False) and not self.force_rss_only:
                            draft_tokens = self._draft_bitplane_hi(
                                cur_tok,
                                rss_k,
                                eos_token_ids=eos_token_ids,
                                allowed_token_ids=allowed_token_ids,
                            )
                        else:
                            draft_tokens = self._draft_rss_resident(
                                cur_tok,
                                rss_k,
                                eos_token_ids=eos_token_ids,
                                allowed_token_ids=allowed_token_ids,
                            )
                        draft_src = "rss"
                        rss_drafted += len(draft_tokens)

            if self.dflash_runner is not None and pending_df_caps is not None:
                p_caps, p_nv, p_path = pending_df_caps
                pending_df_caps = None
                if p_path is not None and p_path != list(range(len(p_path))):
                    if self.model.backend == "mlx":
                        idx_m = mx.array(p_path, dtype=mx.int32)
                        p_caps = [t[idx_m] for t in p_caps]
                    else:
                        idx_t = torch.tensor(p_path, device=p_caps[0].device, dtype=torch.int64)
                        p_caps = [t.index_select(0, idx_t) for t in p_caps]
                    p_nv = len(p_path)
                self.dflash_runner.ingest_target_features(p_caps, n_valid=p_nv)

            if active_tree is None and draft_tokens:
                active_tree = make_linear_tree_plan([cur_tok, *draft_tokens])

            verify_steps += 1
            if active_tree is not None:
                if not active_tree.is_linear:
                    self._prefetch_ple_draft_async(tree_plan=active_tree)
                n_draft_cand = max(1, active_tree.num_nodes - 1)
                early_cold: dict[int, list[int]] = {}
                if self.routing_memo is not None and self.routing_memo.size > 0 and draft_src == "sa":
                    prev_ctx_tok = int(full_seq[-2]) if len(full_seq) >= 2 else -1
                    early_cold, _mq, mh = self.routing_memo.lookup_tree_cold_experts(
                        prev_ctx_tok, active_tree, self.model.pool.tier_map
                    )
                    memo_hits += mh
                elif self.sketch_oracle is not None and draft_src == "mtp":
                    early_cold = self.sketch_oracle.predicted_cold_by_layer(active_tree.tokens[1:])
                if self.elb is not None and (
                    self.model.has_selective_cold_cache
                    or (bool(early_cold) and (not self.model.is_mode_a) and self.enable_ssd_prefetch)
                ):
                    active_tree.materialize_from_device()
                    self.elb.arm_belady_pins_and_prefetch(
                        active_tree.tokens[1:],
                        extra_hints=early_cold,
                        enable_ssd_prefetch=self.enable_ssd_prefetch,
                    )
                elif early_cold:
                    if self.model.has_selective_cold_cache:
                        self.model.prefetch_cold_experts_by_layer(early_cold)
                    elif not self.model.is_mode_a and self.enable_ssd_prefetch:
                        pool = self.model.pool
                        if pool.direct_prefetcher is not None:
                            if 0 in early_cold:
                                pool.submit_direct_prefetch(0, early_cold[0])
                        elif pool.async_prefetcher is not None:
                            if 0 in early_cold:
                                pool.submit_async_prefetch(0, early_cold[0])
                        else:
                            for l_m in range(min(8, len(self.model.blocks))):
                                if l_m in early_cold:
                                    pool.prefetch_layer_hints(l_m, early_cold[l_m])
                if self.model.has_selective_cold_cache:
                    self.model.sync_cold_prefetch()
                self.model.begin_speculative(save_base_state=(self.margin_gate_tau > 0.0))
                use_greedy_verify = use_greedy_lm_head and (self.margin_gate_tau <= 0.0)
                try:
                    v_logits, v_hidden = self.model.forward_with_hidden(
                        active_tree.tokens,
                        tree_plan=active_tree,
                        greedy_only=use_greedy_verify,
                    )
                finally:
                    if self.elb is not None:
                        self.elb.release_belady_pins()
                if self.model.has_selective_cold_cache and draft_src != "rss":
                    self.model.maybe_warm_selective_cold_cache(verify_steps)
                    if self.kflash_builder is not None:
                        self.kflash_builder.invalidate_resident_cache()
                if self.margin_gate_tau > 0.0:
                    acc_path, raw_emitted, needs_exact_m1 = verify_tree_greedy_with_margin(
                        active_tree,
                        v_logits,
                        backend=self.model.backend,
                        min_logit_margin=self.margin_gate_tau,
                        allowed_token_ids=allowed_token_ids,
                    )
                else:
                    acc_path, raw_emitted = verify_tree_greedy(
                        active_tree,
                        v_logits,
                        backend=self.model.backend,
                        allowed_token_ids=allowed_token_ids,
                    )
                    needs_exact_m1 = False

                if needs_exact_m1:
                    margin_fallbacks += 1
                    if not acc_path:
                        # Root node itself was low-margin under budgeted M>=2: rollback all M and run exact M=1 below
                        self.model.commit_speculative(0, active_tree.num_nodes)
                        verify_steps += 1
                    else:
                        hit_eos = False
                        emitted_tree = []
                        for tok_v in raw_emitted:
                            if len(generated) + len(emitted_tree) >= max_new_tokens:
                                break
                            emitted_tree.append(tok_v)
                            if eos_token_ids and tok_v in eos_token_ids:
                                hit_eos = True
                                break
                        n_emit = len(emitted_tree)
                        commit_path = acc_path[:n_emit]
                        if commit_path:
                            if getattr(self.model, "_spec_verify_tokens", None) == [] and active_tree.tokens:
                                self.model._spec_verify_tokens = list(active_tree.tokens)
                            self.model.commit_speculative_tree(commit_path, active_tree.num_nodes)
                            if (
                                self.rebalance_interval > 0
                                and self.model.maybe_rebalance_hot_experts_inplace(
                                    verify_steps, interval=self.rebalance_interval
                                )
                                > 0
                            ):
                                self._res_masks = None
                                if self.kflash_builder is not None:
                                    self.kflash_builder.invalidate_resident_cache()
                            if self.dflash_runner is not None:
                                caps_now = self.model._dflash_captured_layers
                                if commit_path != list(range(len(commit_path))):
                                    if self.model.backend == "mlx":
                                        idx_m = mx.array(commit_path, dtype=mx.int32)
                                        caps_now = [t[idx_m] for t in caps_now]
                                    else:
                                        idx_t = torch.tensor(commit_path, device=caps_now[0].device, dtype=torch.int64)
                                        caps_now = [t.index_select(0, idx_t) for t in caps_now]
                                self.dflash_runner.ingest_target_features(caps_now, n_valid=len(commit_path))
                            if draft_src == "sa":
                                sa_accepted += n_emit
                            elif draft_src == "rss":
                                rss_accepted += n_emit
                            else:
                                mtp_accepted += n_emit
                            generated.extend(emitted_tree)
                            full_seq.extend(emitted_tree)
                            sa.extend_tokens(emitted_tree)
                            if json_pda_masker is not None and pda_state is not None:
                                pda_state = json_pda_masker.advance_tokens(emitted_tree, pda_state)
                            if on_tokens is not None and emitted_tree:
                                on_tokens(emitted_tree)
                            cur_tok = emitted_tree[-1]
                            win_node = commit_path[-1]
                            cur_hidden = v_hidden[win_node : win_node + 1]
                        else:
                            self.model.commit_speculative(0, active_tree.num_nodes)
                        if hit_eos or len(generated) >= max_new_tokens or (
                            stop_check is not None and stop_check(generated)
                        ):
                            break
                        verify_steps += 1
                else:
                    hit_eos = False
                    emitted_tree = []
                    for tok_v in raw_emitted:
                        if len(generated) + len(emitted_tree) >= max_new_tokens:
                            break
                        emitted_tree.append(tok_v)
                        if eos_token_ids and tok_v in eos_token_ids:
                            hit_eos = True
                            break
                    n_emit = max(1, len(emitted_tree))
                    commit_path = acc_path[:n_emit]
                    n_acc_draft = max(0, len(commit_path) - 1)
                    if not active_tree.is_linear:
                        tree_branches += sum(max(0, len(ch) - 1) for ch in active_tree.children)
                    if any(
                        active_tree.children[active_tree.parent_idx[nd]][0] != nd
                        for nd in commit_path[1:]
                    ):
                        tree_rescues += 1
                    if getattr(self.model, "_spec_verify_tokens", None) == [] and active_tree.tokens:
                        self.model._spec_verify_tokens = list(active_tree.tokens)
                    self.model.commit_speculative_tree(commit_path, active_tree.num_nodes)
                    if (
                        self.rebalance_interval > 0
                        and self.model.maybe_rebalance_hot_experts_inplace(
                            verify_steps, interval=self.rebalance_interval
                        )
                        > 0
                    ):
                        self._res_masks = None
                        if self.kflash_builder is not None:
                            self.kflash_builder.invalidate_resident_cache()
                    if (
                        self.kflash_builder is not None
                        and draft_src == "mtp"
                        and active_tree is self.kflash_builder._last_built_plan
                        and active_tree.num_nodes >= 2
                    ):
                        acc_set = set(commit_path)
                        d_logits = self.kflash_builder._last_node_depth_logits
                        obs_kf: list[tuple[int, float, int]] = []
                        if d_logits:
                            for nd_i in range(1, min(active_tree.num_nodes, len(d_logits))):
                                if active_tree.parent_idx[nd_i] in acc_set:
                                    d_obs, l_obs = d_logits[nd_i]
                                    obs_kf.append((d_obs, l_obs, 1 if nd_i in acc_set else 0))
                        elif (
                            self.kflash_builder._last_gpu_ids_dev is not None
                            and self.kflash_builder._last_gpu_logits_dev is not None
                        ):
                            g_ids = self.kflash_builder._last_gpu_ids_dev.detach().cpu().tolist()
                            g_lgs = self.kflash_builder._last_gpu_logits_dev.detach().cpu().tolist()
                            tok_lut = [
                                {int(tid): float(lg) for tid, lg in zip(r_id, r_lg, strict=True)}
                                for r_id, r_lg in zip(g_ids, g_lgs, strict=True)
                            ]
                            for nd_i in range(1, active_tree.num_nodes):
                                if active_tree.parent_idx[nd_i] in acc_set:
                                    d_obs = max(0, active_tree.depth[nd_i] - 1)
                                    l_obs = (
                                        tok_lut[d_obs].get(active_tree.tokens[nd_i], 0.0)
                                        if d_obs < len(tok_lut)
                                        else 0.0
                                    )
                                    obs_kf.append((d_obs, l_obs, 1 if nd_i in acc_set else 0))
                        self.kflash_builder.record_cycle(obs_kf, selected_m=active_tree.num_nodes)
                    if self.dflash_runner is not None:
                        pending_df_caps = (self.model._dflash_captured_layers, len(commit_path), commit_path)
                    if draft_src == "sa":
                        sa_accepted += n_acc_draft
                    elif draft_src == "rss":
                        rss_accepted += n_acc_draft
                        neural_accept_ema = 0.75 * neural_accept_ema + 0.25 * (n_acc_draft / float(n_draft_cand))
                    else:
                        mtp_accepted += n_acc_draft
                        neural_accept_ema = 0.75 * neural_accept_ema + 0.25 * (n_acc_draft / float(n_draft_cand))
                    generated.extend(emitted_tree)
                    full_seq.extend(emitted_tree)
                    sa.extend_tokens(emitted_tree)
                    if json_pda_masker is not None and pda_state is not None:
                        pda_state = json_pda_masker.advance_tokens(emitted_tree, pda_state)
                    if on_tokens is not None and emitted_tree:
                        on_tokens(emitted_tree)
                    cur_tok = emitted_tree[-1]
                    win_node = commit_path[-1]
                    cur_hidden = v_hidden[win_node : win_node + 1]
                    if hit_eos or (stop_check is not None and stop_check(generated)):
                        break
                    continue

            if self.model.has_selective_cold_cache:
                self.model.sync_cold_prefetch()
            logits_1, hidden_1 = self.model.forward_with_hidden([cur_tok], greedy_only=use_greedy_lm_head)
            if self.dflash_runner is not None:
                pending_df_caps = (self.model._dflash_captured_layers, 1, None)
            if self.model.has_selective_cold_cache:
                self.model.maybe_warm_selective_cold_cache(verify_steps)
                if self.kflash_builder is not None:
                    self.kflash_builder.invalidate_resident_cache()
            if (
                self.rebalance_interval > 0
                and self.model.maybe_rebalance_hot_experts_inplace(verify_steps, interval=self.rebalance_interval) > 0
            ):
                self._res_masks = None
                if self.kflash_builder is not None:
                    self.kflash_builder.invalidate_resident_cache()
            next_tok = self._select_token(
                logits_1[0],
                temperature=temperature,
                allowed_token_ids=allowed_token_ids,
            )
            generated.append(next_tok)
            full_seq.append(next_tok)
            sa.extend_tokens([next_tok])
            if json_pda_masker is not None and pda_state is not None:
                pda_state = json_pda_masker.advance_token_id(next_tok, pda_state)
            if on_tokens is not None:
                on_tokens([next_tok])
            cur_tok = next_tok
            cur_hidden = hidden_1[-1:]
            if (eos_token_ids and next_tok in eos_token_ids) or (stop_check is not None and stop_check(generated)):
                break

        decode_ms = max(1e-3, (time.perf_counter() - t_dec0) * 1000.0)
        decoded_after_prefill = max(0, len(generated) - 1)
        tok_s = (decoded_after_prefill / (decode_ms / 1000.0)) if decoded_after_prefill > 0 else 0.0
        mean_tpv = (decoded_after_prefill / verify_steps) if verify_steps > 0 else 1.0

        return SpecGenerationResult(
            output_tokens=generated,
            prefill_matched_tokens=matched_len,
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(decode_ms, 3),
            tok_per_sec=round(tok_s, 2),
            verify_steps=verify_steps,
            suffix_drafted=sa_drafted,
            suffix_accepted=sa_accepted,
            mtp_drafted=mtp_drafted,
            mtp_accepted=mtp_accepted,
            mean_tokens_per_verify=round(mean_tpv, 3),
            rss_drafted=rss_drafted,
            rss_accepted=rss_accepted,
            spec_regime=regime,
            tree_branches=tree_branches,
            tree_rescues=tree_rescues,
            memo_hits=memo_hits,
            margin_fallbacks=margin_fallbacks,
        )


CascadedSpecEngine = MoESpecEngine


@dataclass
class RSSGenerationResult:
    output_tokens: list[int]
    prefill_ms: float
    decode_ms: float
    tok_per_sec: float
    verify_steps: int
    drafted: int
    accepted: int
    mean_tokens_per_verify: float
    draft_ms_total: float = 0.0
    verify_ms_total: float = 0.0


class ResidentSubnetSpecEngine:
    """Standalone Resident-Subnet Self-Speculation facade delegating directly to unified `MoESpecEngine`."""

    def __init__(
        self,
        model: HybridMoEModel,
        *,
        draft_k: int = 5,
        draft_mode: str = "drop",
        enable_ssd_prefetch: bool = True,
        rss_skip_ratio: float = 0.0,
    ) -> None:
        self.model = model
        self.draft_k = max(1, min(11, int(draft_k)))
        self.draft_mode = draft_mode
        self.enable_ssd_prefetch = enable_ssd_prefetch
        self.rss_skip_ratio = float(rss_skip_ratio)
        self._engine = MoESpecEngine(
            model,
            max_draft_tokens=self.draft_k,
            max_rss_draft_tokens=self.draft_k,
            enable_suffix_automaton=False,
            enable_dflash=False,
            enable_native_mtp=False,
            enable_rss_fallback=True,
            adaptive_survival_gate=False,
            tree_mode="off",
            rss_draft_mode=self.draft_mode,
            force_rss_only=True,
            enable_ssd_prefetch=self.enable_ssd_prefetch,
            rss_skip_ratio=self.rss_skip_ratio,
        )

    def refresh_resident_masks(self) -> None:
        self._engine._res_masks = self.model.resident_masks()

    def generate(
        self,
        prompt_tokens: list[int],
        *,
        max_new_tokens: int = 128,
        eos_token_ids: set[int] | None = None,
    ) -> RSSGenerationResult:
        if max_new_tokens <= 0:
            return RSSGenerationResult([], 0.0, 0.0, 0.0, 0, 0, 0, 0.0)
        self.model.set_draft_resident(None)
        res = self._engine.generate(
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_token_ids=eos_token_ids,
            use_radix_cache=False,
        )
        return RSSGenerationResult(
            output_tokens=res.output_tokens,
            prefill_ms=res.prefill_ms,
            decode_ms=res.decode_ms,
            tok_per_sec=res.tok_per_sec,
            verify_steps=res.verify_steps,
            drafted=res.rss_drafted,
            accepted=res.rss_accepted,
            mean_tokens_per_verify=res.mean_tokens_per_verify,
        )
