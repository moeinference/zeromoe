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
from zeromoe.speculate.eco_gate import EcoTruncationGate
from zeromoe.speculate.mtp_dflash import NativeMTPRunner, StaircaseConfidenceGate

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
        # Cold NVMe SSD streaming: W-TinyLFU zero-copy direct_arena + async top-9 lookahead amortizes high-confidence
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
    is_pcie_uva = model.backend == "torch" and any(
        bool(getattr(b.moe, "use_cuda_uva_for_warm", False)) for b in model.blocks
    )
    if is_pcie_uva:
        total_e = max(1, model.manifest.num_experts)
        hot_ratio = model.pool.hot_cap / float(total_e)
        # Only enable RSS fallback when no native MTP is present and HBM resident subnet covers >= 35%
        rss_k = (4 if hot_ratio >= 0.35 else 0) if model.mtp_weights is None else 0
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
        max_rss_draft=0,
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
    ) -> None:
        self.model = model
        self.survival_policy = derive_roofline_survival_policy(model)
        self.state_cache = (
            state_cache
            if state_cache is not None
            else HybridStateCache(max_snapshots=self.survival_policy.cache_max_snapshots, cursor_kv=True)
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
        self.eco_gate = eco_gate if eco_gate is not None else EcoTruncationGate(regime=eco_regime)
        self.dflash_runner: DFlashRunner | None = None
        if enable_dflash and self.max_draft_tokens > 0 and self.survival_policy.regime in ("hbm_device", "pcie_uva"):
            slab_dir = getattr(model.pool, "slab_dir", None)
            if slab_dir is not None:
                self.dflash_runner = DFlashRunner.try_load(model, slab_dir)
                if self.dflash_runner is not None:
                    model.set_dflash_capture_layers(self.dflash_runner.cfg.target_layer_ids)
                    model.attach_dflash_observer(self.dflash_runner)
        self.mtp_runner: NativeMTPRunner | None = None
        if enable_native_mtp and self.dflash_runner is None and model.mtp_weights is not None:
            eff_gate = confidence_gate if confidence_gate is not None else self.survival_policy.confidence_gate
            self.mtp_runner = NativeMTPRunner(model, gate=eff_gate)
        self._res_masks: list[Any] | None = None

    def _select_token(
        self,
        logits_1d: Any,
        *,
        temperature: float = 0.0,
        allowed_token_ids: list[int] | None = None,
    ) -> int:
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

    def _batch_greedy_argmax(
        self,
        logits_2d: Any,
        *,
        allowed_token_ids: list[int] | None = None,
    ) -> list[int]:
        if self.model.backend == "mlx":
            lf = logits_2d.astype(mx.float32)
            if allowed_token_ids is not None:
                mask = np.full((1, self.model.vocab_size), -1e9, dtype=np.float32)
                mask[0, allowed_token_ids] = 0.0
                lf = lf + mx.array(mask)
            ids = mx.argmax(lf, axis=-1)
            mx.eval(ids)
            return np.array(ids, dtype=np.int32).tolist()

        lf = logits_2d.to(torch.float32)
        if allowed_token_ids is not None:
            masked = torch.full_like(lf, -1e9)
            idx = torch.tensor(allowed_token_ids, device=lf.device, dtype=torch.int64)
            masked[:, idx] = lf[:, idx]
            lf = masked
        return torch.argmax(lf, dim=-1).detach().cpu().tolist()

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
        use_oracle_ssd = not self.model.is_mode_a
        use_cold_dma = self.model.has_selective_cold_cache
        if use_cold_dma:
            self.model.begin_cold_prefetch_window()

        self.model.begin_speculative()
        self.model.set_draft_resident(self._res_masks, "drop")
        traces = self.model.set_router_record(use_oracle_ssd)
        draft_tokens: list[int] = []
        d_tok = cur_tok
        try:
            for _ in range(k_budget):
                lgd, _ = self.model.forward_with_hidden([d_tok], enable_nvme_lookahead=False)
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
                if eos_token_ids and d_tok in eos_token_ids:
                    break
        finally:
            if use_oracle_ssd:
                self.model.set_router_record(False)
            self.model.set_draft_resident(None)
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
    ) -> SpecGenerationResult:
        """Generate up to `max_new_tokens` using `HybridStateCache` + `MoESpecEngine` (`Roofline Survival Gate`)."""
        regime = self.survival_policy.regime
        if max_new_tokens <= 0:
            return SpecGenerationResult([], 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0, 0, regime)

        max_m_per_seq = max(1, 16 // max(1, int(b_active)))
        eff_max_draft = 0 if temperature > 1e-6 else min(self.max_draft_tokens, max_m_per_seq - 1)

        sa = PySuffixAutomaton(expected_tokens=131072)
        if seed_reference_tokens:
            sa.extend_tokens([int(t) for t in seed_reference_tokens])
        sa.extend_tokens([int(t) for t in prompt_tokens])
        if self.dflash_runner is not None:
            self.dflash_runner.prepare_prompt(prompt_tokens)
        if self.mtp_runner is not None:
            self.mtp_runner.prepare_prompt(prompt_tokens)

        t0 = time.perf_counter()
        if use_radix_cache:
            last_logits, last_hidden, matched_len = self.state_cache.prefill(self.model, prompt_tokens)
        else:
            self.model.reset_cache()
            logits_all, hidden_all = self.model.forward_with_hidden(prompt_tokens, last_logits_only=True)
            last_logits, last_hidden, matched_len = logits_all[-1:], hidden_all[-1:], 0
            if self.dflash_runner is not None:
                self.dflash_runner.ingest_target_features(self.model._dflash_captured_layers)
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

        t_dec0 = time.perf_counter()
        first_tok = self._select_token(last_logits[0], temperature=temperature, allowed_token_ids=allowed_token_ids)
        generated: list[int] = [first_tok]
        full_seq: list[int] = [*prompt_tokens, first_tok]
        sa.extend_tokens([first_tok])
        if on_tokens is not None:
            on_tokens([first_tok])

        if eos_token_ids and first_tok in eos_token_ids:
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
        # Online Roofline Survival EWMA: dynamically throttles neural draft depth if acceptance collapses
        neural_accept_ema = 0.70
        pending_df_caps: tuple[list[Any], int] | None = None

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            k_budget = min(eff_max_draft, rem - 1) if rem > 1 else 0

            draft_tokens: list[int] = []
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
                        draft_tokens = [int(t) for t in cand[:sa_cap]]
                        draft_src = "sa"
                        sa_drafted += len(draft_tokens)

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
                elif not draft_tokens and self.dflash_runner is not None:
                    df_cap_k = min(k_budget, 11) if self._use_mix_curve else min(k_budget, 7)
                    if pending_df_caps is not None:
                        p_caps, p_nv = pending_df_caps
                        pending_df_caps = None
                        df_toks, df_probs = self.dflash_runner.step_and_draft(p_caps, p_nv, cur_tok, max_k=df_cap_k)
                    else:
                        df_toks, df_probs = self.dflash_runner.draft_block(cur_tok, max_k=df_cap_k)
                    cg_buckets = (
                        ((4, 6, 8, 12) if self._use_mix_curve else (4, 6, 8))
                        if getattr(self.model, "_cg_enabled", False)
                        else None
                    )
                    k_opt = self.eco_gate.select_draft_len(
                        df_probs, max_k=df_cap_k, allowed_m_buckets=cg_buckets
                    )
                    if k_opt > 0:
                        draft_tokens = df_toks[:k_opt]
                        draft_src = "mtp"
                        mtp_drafted += len(draft_tokens)
                elif not draft_tokens and self.mtp_runner is not None:
                    raw_mtp_k = min(k_budget, self.max_mtp_draft_tokens)
                    mtp_k = max(1, int(round(raw_mtp_k * neural_scale))) if raw_mtp_k > 0 else 0
                    if mtp_k > 0:
                        draft_tokens = self.mtp_runner.draft(cur_hidden, cur_tok, max_k=mtp_k)
                        draft_src = "mtp"
                        mtp_drafted += len(draft_tokens)
                # Stage 3: Resident-Subnet Self-Speculation (`RSS`) fallback on offloaded PCIe UVA / NVMe SSD models
                elif (
                    not draft_tokens
                    and self.enable_rss_fallback
                    and self.max_rss_draft_tokens > 0
                    and regime in ("pcie_uva", "nvme_ssd")
                ):
                    raw_rss_k = min(k_budget, self.max_rss_draft_tokens)
                    rss_k = max(1, int(round(raw_rss_k * neural_scale))) if raw_rss_k > 0 else 0
                    if rss_k > 0:
                        draft_tokens = self._draft_rss_resident(
                            cur_tok,
                            rss_k,
                            eos_token_ids=eos_token_ids,
                            allowed_token_ids=allowed_token_ids,
                        )
                        draft_src = "rss"
                        rss_drafted += len(draft_tokens)

            if self.dflash_runner is not None and pending_df_caps is not None:
                p_caps, p_nv = pending_df_caps
                pending_df_caps = None
                self.dflash_runner.ingest_target_features(p_caps, n_valid=p_nv)

            verify_steps += 1
            if not draft_tokens:
                if self.model.has_selective_cold_cache:
                    self.model.sync_cold_prefetch()
                logits_1, hidden_1 = self.model.forward_with_hidden([cur_tok])
                if self.dflash_runner is not None:
                    pending_df_caps = (self.model._dflash_captured_layers, 1)
                if self.model.has_selective_cold_cache:
                    self.model.maybe_warm_selective_cold_cache(verify_steps)
                next_tok = self._select_token(
                    logits_1[0],
                    temperature=temperature,
                    allowed_token_ids=allowed_token_ids,
                )
                generated.append(next_tok)
                full_seq.append(next_tok)
                sa.extend_tokens([next_tok])
                if on_tokens is not None:
                    on_tokens([next_tok])
                cur_tok = next_tok
                cur_hidden = hidden_1[-1:]
                if eos_token_ids and next_tok in eos_token_ids:
                    break
                continue

            k_len = len(draft_tokens)
            verify_window = [cur_tok, *draft_tokens]
            if self.model.has_selective_cold_cache:
                self.model.sync_cold_prefetch()
            self.model.begin_speculative(save_base_state=False)
            v_logits, v_hidden = self.model.forward_with_hidden(verify_window)
            if self.model.has_selective_cold_cache and draft_src != "rss":
                self.model.maybe_warm_selective_cold_cache(verify_steps)
            target_preds = self._batch_greedy_argmax(v_logits, allowed_token_ids=allowed_token_ids)

            n_acc = 0
            hit_eos = False
            emitted: list[int] = []
            for i in range(k_len):
                gt_tok = int(target_preds[i])
                if int(draft_tokens[i]) == gt_tok:
                    n_acc += 1
                    emitted.append(gt_tok)
                    if eos_token_ids and gt_tok in eos_token_ids:
                        hit_eos = True
                        break
                else:
                    break

            if not hit_eos and (len(generated) + len(emitted)) < max_new_tokens:
                bonus_tok = int(target_preds[n_acc])
                emitted.append(bonus_tok)
                if eos_token_ids and bonus_tok in eos_token_ids:
                    hit_eos = True

            self.model.commit_speculative(n_accepted=1 + n_acc, total_verified=1 + k_len)
            if self.dflash_runner is not None:
                pending_df_caps = (self.model._dflash_captured_layers, 1 + n_acc)

            if draft_src == "sa":
                sa_accepted += n_acc
            elif draft_src == "mtp":
                mtp_accepted += n_acc
                neural_accept_ema = 0.75 * neural_accept_ema + 0.25 * (n_acc / float(max(1, k_len)))
            elif draft_src == "rss":
                rss_accepted += n_acc
                neural_accept_ema = 0.75 * neural_accept_ema + 0.25 * (n_acc / float(max(1, k_len)))

            generated.extend(emitted)
            full_seq.extend(emitted)
            sa.extend_tokens(emitted)
            if on_tokens is not None and emitted:
                on_tokens(emitted)

            cur_tok = emitted[-1]
            cur_hidden = v_hidden[n_acc : n_acc + 1]

            if hit_eos:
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
        )
