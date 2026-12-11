"""Resident-Subnet Self-Speculation (RSS) + Router-Oracle Async Prefetch for Offloaded MoE.

The MoE-native speculative decoding engine for resource-constrained inference (RAM-offload & NVMe SSD):
1. Draft K candidate tokens using ONLY the target model's fast-tier resident experts (`0` PCIe UVA reads
   on CUDA RAM-offload, `0` NVMe SSD reads on Apple Silicon / SSD mode, `0` extra VRAM for a draft model).
2. During drafting, the router computes exact top-k ids on every layer, revealing ~65-77% of the missing
   cold experts the full target will need. On NVMe SSD, those predicted misses are asynchronously prefetched
   by the Rust I/O pool while Metal keeps drafting.
3. Roll back hybrid GDN+KV+PLE state in O(1), then verify `[cur_tok, d_1, ..., d_K]` in ONE parallel pass
   against the full target model (100% lossless, exact greedy parity, amortizing every slow-tier expert read
   across `1 + n_accepted` tokens).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.registry import HybridMoEModel

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch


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
    draft_ms_total: float
    verify_ms_total: float


class ResidentSubnetSpecEngine:
    """Zero-extra-VRAM lossless self-speculation for RAM-offload (CUDA) & NVMe SSD (Metal/CUDA) MoE."""

    def __init__(
        self,
        model: HybridMoEModel,
        *,
        draft_k: int = 5,
        draft_mode: str = "drop",
        enable_ssd_prefetch: bool = True,
    ) -> None:
        self.model = model
        self.draft_k = max(1, min(11, int(draft_k)))
        self.draft_mode = draft_mode
        self.enable_ssd_prefetch = enable_ssd_prefetch
        self._res_masks = model.resident_masks()

    def refresh_resident_masks(self) -> None:
        self._res_masks = self.model.resident_masks()

    def _argmax_1d(self, logits_1d: Any) -> int:
        if self.model.backend == "mlx":
            tok_mx = mx.argmax(logits_1d)
            mx.eval(tok_mx)
            return int(tok_mx.item())
        return int(torch.argmax(logits_1d).item())

    def _batch_argmax(self, logits_2d: Any) -> list[int]:
        if self.model.backend == "mlx":
            idx = mx.argmax(logits_2d, axis=-1)
            mx.eval(idx)
            return [int(x) for x in np.array(idx, dtype=np.int32).tolist()]
        return [int(x) for x in torch.argmax(logits_2d, dim=-1).detach().cpu().tolist()]

    def _submit_oracle_ssd_prefetch(self, traces: list[list[Any]]) -> None:
        if self.model.is_mode_a or not self.enable_ssd_prefetch:
            return
        pool = self.model.pool
        for l_idx, tr in enumerate(traces):
            if not tr:
                continue
            last_ids = tr[-1]
            if self.model.backend == "mlx":
                mx.eval(last_ids)
                eids = np.array(last_ids, dtype=np.int32).reshape(-1).tolist()
            else:
                eids = last_ids.detach().cpu().numpy().reshape(-1).tolist()
            pool.prefetch_layer_hints(l_idx, eids)

    def generate(
        self,
        prompt_tokens: list[int],
        *,
        max_new_tokens: int = 128,
        eos_token_ids: set[int] | None = None,
    ) -> RSSGenerationResult:
        if max_new_tokens <= 0:
            return RSSGenerationResult([], 0.0, 0.0, 0.0, 0, 0, 0, 0.0, 0.0, 0.0)

        self.model.set_draft_resident(None)
        self.model.reset_cache()
        t0 = time.perf_counter()
        logits_p, _ = self.model.forward_with_hidden(prompt_tokens, last_logits_only=True)
        first_tok = self._argmax_1d(logits_p[-1])
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        generated: list[int] = [first_tok]
        if eos_token_ids and first_tok in eos_token_ids:
            return RSSGenerationResult(generated, prefill_ms, 0.0, 0.0, 0, 0, 0, 1.0, 0.0, 0.0)

        if self.model.pool.hot_cap > 0 and self.model.pool.warm_cap > 0:
            self.model.rebalance_hot_experts(hysteresis=2)
        self.refresh_resident_masks()
        use_oracle_prefetch = (not self.model.is_mode_a) and self.enable_ssd_prefetch
        use_cold_dma = self.model.has_selective_cold_cache

        t_dec0 = time.perf_counter()
        cur_tok = first_tok
        verify_steps = 0
        drafted = 0
        accepted = 0
        draft_ms_total = 0.0
        verify_ms_total = 0.0

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            k = min(self.draft_k, rem - 1) if rem > 1 else 0
            if k <= 0:
                verify_steps += 1
                tv0 = time.perf_counter()
                lg1, _ = self.model.forward_with_hidden([cur_tok])
                nxt = self._argmax_1d(lg1[0])
                verify_ms_total += (time.perf_counter() - tv0) * 1000.0
                generated.append(nxt)
                cur_tok = nxt
                if eos_token_ids and nxt in eos_token_ids:
                    break
                continue

            # 1) Resident-Only Draft Phase (`0` PCIe UVA reads / `0` NVMe SSD reads!)
            td0 = time.perf_counter()
            if use_cold_dma:
                self.model.begin_cold_prefetch_window()
            self.model.begin_speculative()
            self.model.set_draft_resident(self._res_masks, self.draft_mode)
            traces = self.model.set_router_record(use_oracle_prefetch)
            draft_tokens: list[int] = []
            d_tok = cur_tok
            try:
                for _ in range(k):
                    lgd, _ = self.model.forward_with_hidden([d_tok])
                    if use_oracle_prefetch:
                        self._submit_oracle_ssd_prefetch(traces)
                    d_tok = self._argmax_1d(lgd[0])
                    if use_cold_dma:
                        self.model.prefetch_predicted_cold_from_trace()
                    draft_tokens.append(d_tok)
                    if eos_token_ids and d_tok in eos_token_ids:
                        break
            finally:
                if use_oracle_prefetch:
                    self.model.set_router_record(False)
                self.model.set_draft_resident(None)
                # O(1) rollback to exact pre-draft hybrid state!
                self.model.commit_speculative(0, len(draft_tokens))
            draft_ms_total += (time.perf_counter() - td0) * 1000.0

            # 2) Full-Target Parallel Lossless Verification (`M = 1 + len(draft_tokens)`)
            k_len = len(draft_tokens)
            drafted += k_len
            verify_steps += 1
            tv0 = time.perf_counter()
            if use_cold_dma:
                self.model.sync_cold_prefetch()
            self.model.begin_speculative()
            v_logits, _ = self.model.forward_with_hidden([cur_tok, *draft_tokens])
            target_preds = self._batch_argmax(v_logits)

            n_acc = 0
            hit_eos = False
            emitted: list[int] = []
            for i in range(k_len):
                gt = target_preds[i]
                if draft_tokens[i] == gt:
                    n_acc += 1
                    emitted.append(gt)
                    if eos_token_ids and gt in eos_token_ids:
                        hit_eos = True
                        break
                else:
                    break
            if not hit_eos and (len(generated) + len(emitted)) < max_new_tokens:
                bonus = target_preds[n_acc]
                emitted.append(bonus)
                if eos_token_ids and bonus in eos_token_ids:
                    hit_eos = True

            self.model.commit_speculative(n_accepted=1 + n_acc, total_verified=1 + k_len)
            verify_ms_total += (time.perf_counter() - tv0) * 1000.0

            accepted += n_acc
            generated.extend(emitted)
            cur_tok = emitted[-1]
            if hit_eos:
                break

        decode_ms = max(1e-3, (time.perf_counter() - t_dec0) * 1000.0)
        decoded = max(0, len(generated) - 1)
        return RSSGenerationResult(
            output_tokens=generated,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            tok_per_sec=round(decoded / (decode_ms / 1000.0), 2) if decoded > 0 else 0.0,
            verify_steps=verify_steps,
            drafted=drafted,
            accepted=accepted,
            mean_tokens_per_verify=round(decoded / max(1, verify_steps), 3),
            draft_ms_total=round(draft_ms_total, 2),
            verify_ms_total=round(verify_ms_total, 2),
        )
