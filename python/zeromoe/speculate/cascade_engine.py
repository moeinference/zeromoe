"""`CascadedSpecEngine`: `SuffixAutomaton (<5 us)` -> `NativeMTP / DFlash2` -> `Zero-Permutation Verify`."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from zeromoe._rs import PySuffixAutomaton
from zeromoe.cache.hybrid_state import HybridStateCache
from zeromoe.kernels import HAS_MLX
from zeromoe.models.registry import HybridMoEModel
from zeromoe.speculate.mtp_dflash import NativeMTPRunner, StaircaseConfidenceGate

if HAS_MLX:
    import mlx.core as mx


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


class CascadedSpecEngine:
    """Lossless Cascaded Speculative MoE Engine enforcing the `B_active * M <= 16` 16-bit bitmask invariant.

    Guarantees 100% greedy token-for-token parity against `max_draft_tokens=0` 1-token decoding across
    all hybrid `GatedDeltaNet + QSA + GQA` architectures with O(1) zero-replay rollback.
    """

    def __init__(
        self,
        model: HybridMoEModel,
        *,
        state_cache: HybridStateCache | None = None,
        max_draft_tokens: int = 11,
        max_mtp_draft_tokens: int = 5,
        enable_suffix_automaton: bool = True,
        enable_native_mtp: bool = True,
        external_drafter: Callable[[Any, int, list[int], int], list[int]] | None = None,
        confidence_gate: StaircaseConfidenceGate | None = None,
    ) -> None:
        self.model = model
        self.state_cache = state_cache if state_cache is not None else HybridStateCache(block_size=64)
        self.max_draft_tokens = min(15, max(0, int(max_draft_tokens)))
        self.max_mtp_draft_tokens = min(self.max_draft_tokens, max(0, int(max_mtp_draft_tokens)))
        self.enable_suffix_automaton = enable_suffix_automaton
        self.external_drafter = external_drafter
        self.mtp_runner: NativeMTPRunner | None = None
        if enable_native_mtp and model.mtp_weights is not None:
            self.mtp_runner = NativeMTPRunner(model, gate=confidence_gate)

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

        import torch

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

        import torch

        lf = logits_2d.to(torch.float32)
        if allowed_token_ids is not None:
            masked = torch.full_like(lf, -1e9)
            idx = torch.tensor(allowed_token_ids, device=lf.device, dtype=torch.int64)
            masked[:, idx] = lf[:, idx]
            lf = masked
        return torch.argmax(lf, dim=-1).detach().cpu().tolist()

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
        """Generate up to `max_new_tokens` using `HybridStateCache` + `CascadedSpecEngine`."""
        if max_new_tokens <= 0:
            return SpecGenerationResult([], 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0)

        # Enforce hard 16-bit bitmask invariant: B_active * (1 + K) <= 16
        max_m_per_seq = max(1, 16 // max(1, int(b_active)))
        eff_max_draft = 0 if temperature > 1e-6 else min(self.max_draft_tokens, max_m_per_seq - 1)

        sa = PySuffixAutomaton(expected_tokens=131072)
        if seed_reference_tokens:
            sa.extend_tokens([int(t) for t in seed_reference_tokens])
        sa.extend_tokens([int(t) for t in prompt_tokens])
        if self.mtp_runner is not None:
            self.mtp_runner.prepare_prompt(prompt_tokens)

        t0 = time.perf_counter()
        if use_radix_cache:
            last_logits, last_hidden, matched_len = self.state_cache.prefill(self.model, prompt_tokens)
        else:
            self.model.reset_cache()
            logits_all, hidden_all = self.model.forward_with_hidden(prompt_tokens)
            last_logits, last_hidden, matched_len = logits_all[-1:], hidden_all[-1:], 0
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        if not self.model.is_mode_a and self.model.pool.warm_cap > 0 and len(prompt_tokens) >= 8:
            self.model.warm_session_experts(min_hits=1, keep_cpu_copy=(self.model.backend == "mlx"))

        t_dec0 = time.perf_counter()
        first_tok = self._select_token(last_logits[0], temperature=temperature, allowed_token_ids=allowed_token_ids)
        generated: list[int] = [first_tok]
        full_seq: list[int] = [*prompt_tokens, first_tok]
        sa.extend_tokens([first_tok])
        if on_tokens is not None:
            on_tokens([first_tok])

        if eos_token_ids and first_tok in eos_token_ids:
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            return SpecGenerationResult(generated, matched_len, prefill_ms, decode_ms, 0.0, 0, 0, 0, 0, 0, 1.0)

        cur_tok = first_tok
        cur_hidden = last_hidden  # [1, H] corresponding to prediction of `cur_tok`
        verify_steps = 0
        sa_drafted = 0
        sa_accepted = 0
        mtp_drafted = 0
        mtp_accepted = 0

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            k_budget = min(eff_max_draft, rem - 1) if rem > 1 else 0

            draft_tokens: list[int] = []
            draft_src = "none"

            if k_budget > 0:
                # Stage 1: <5 us Zero-VRAM Rust Suffix Automaton
                if self.enable_suffix_automaton:
                    tail = full_seq[-16:]
                    cand, match_len = sa.draft_continuation([int(t) for t in tail], max_k=k_budget, min_match_len=3)
                    if cand and match_len >= 3:
                        draft_tokens = [int(t) for t in cand[:k_budget]]
                        draft_src = "sa"
                        sa_drafted += len(draft_tokens)

                # Stage 2: External block drafter (DFlash2) or Zero-VRAM NativeMTP + StaircaseConfidenceGate
                if not draft_tokens and self.external_drafter is not None:
                    mtp_k = min(k_budget, self.max_mtp_draft_tokens)
                    if mtp_k > 0:
                        draft_tokens = [int(t) for t in self.external_drafter(cur_hidden, cur_tok, full_seq, mtp_k)]
                        draft_src = "mtp"
                        mtp_drafted += len(draft_tokens)
                elif not draft_tokens and self.mtp_runner is not None:
                    mtp_k = min(k_budget, self.max_mtp_draft_tokens)
                    if mtp_k > 0:
                        draft_tokens = self.mtp_runner.draft(cur_hidden, cur_tok, max_k=mtp_k)
                        draft_src = "mtp"
                        mtp_drafted += len(draft_tokens)

            verify_steps += 1
            if not draft_tokens:
                # Standard 1-token decode step (`M = 1`)
                logits_1, hidden_1 = self.model.forward_with_hidden([cur_tok])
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

            # Speculative Zero-Permutation Bitmask-Coalesced Verification (`M = 1 + K <= 16`)
            k_len = len(draft_tokens)
            verify_window = [cur_tok, *draft_tokens]
            self.model.begin_speculative()
            v_logits, v_hidden = self.model.forward_with_hidden(verify_window)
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

            # Commit `1 + n_acc` verified tokens (`cur_tok` + `n_acc` accepted drafts) in O(1) (`0` replay!)
            self.model.commit_speculative(n_accepted=1 + n_acc, total_verified=1 + k_len)

            if draft_src == "sa":
                sa_accepted += n_acc
            elif draft_src == "mtp":
                mtp_accepted += n_acc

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
        )
