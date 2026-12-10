"""`FRVocabHead`, `StaircaseConfidenceGate`, and Zero-Overhead `NativeMTPRunner`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from zeromoe.blocks.mixers import RMSNorm, preferred_torch_dtype
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.registry import HybridMoEModel

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch


@dataclass(frozen=True)
class StaircaseConfidenceGate:
    """Tightens draft confidence floor with draft depth `d` to prevent MoE Expert Union Explosion."""

    base_threshold: float = 0.35
    step_slope: float = 0.08
    max_threshold: float = 0.85

    def accepts(self, top1_prob: float, depth: int) -> bool:
        req = min(self.max_threshold, self.base_threshold + self.step_slope * depth)
        return float(top1_prob) >= req


class FRVocabHead:
    """Frequency-Ranked + Prompt-Active Vocabulary Subset (`49,152` tokens vs `248,320` -> `5.1x` faster MTP head)."""

    def __init__(self, model: HybridMoEModel, max_subset_vocab: int = 49152) -> None:
        self.model = model
        self.full_vocab = model.vocab_size
        self.base_k = min(self.full_vocab, int(max_subset_vocab))
        self.subset_ids = np.arange(self.base_k, dtype=np.int32)
        self._active_ids_np: np.ndarray = self.subset_ids
        self._subset_wt: Any = None
        self.refresh_with_prompt([])

    def refresh_with_prompt(self, prompt_tokens: list[int]) -> None:
        if self.base_k >= self.full_vocab:
            self._active_ids_np = self.subset_ids
            self._subset_wt = self.model.lm_head_wt
            return
        extra = sorted({int(t) for t in prompt_tokens if self.base_k <= int(t) < self.full_vocab})
        if extra:
            self._active_ids_np = np.concatenate([self.subset_ids, np.array(extra, dtype=np.int32)])
        else:
            self._active_ids_np = self.subset_ids

        if self.model.backend == "mlx":
            if hasattr(self.model.lm_head_wt, "take_rows"):
                self._subset_wt = self.model.lm_head_wt.take_rows(mx.array(self._active_ids_np))
            else:
                self._subset_wt = mx.take(self.model.lm_head_wt, mx.array(self._active_ids_np), axis=1)
                mx.eval(self._subset_wt)
        else:
            idx = torch.as_tensor(self._active_ids_np, device=self.model.device, dtype=torch.int64)
            self._subset_wt = self.model.lm_head_wt.index_select(1, idx)

    def predict_top1_and_prob(self, hidden_1d: Any) -> tuple[int, float]:
        logits = self.model.project_logits(hidden_1d.reshape(1, -1), subset_wt=self._subset_wt)[0]
        if self.model.backend == "mlx":
            lf = logits.astype(mx.float32)
            max_idx = mx.argmax(lf)
            probs = mx.softmax(lf, axis=-1)
            top_p = probs[max_idx]
            mx.eval(max_idx, top_p)
            sub_i = int(max_idx.item())
            prob = float(top_p.item())
        else:
            lf = logits.to(torch.float32)
            probs = torch.softmax(lf, dim=-1)
            top_p, max_idx = torch.max(probs, dim=-1)
            sub_i = int(max_idx.item())
            prob = float(top_p.item())
        return int(self._active_ids_np[sub_i]), prob


class NativeMTPRunner:
    """Zero-external-VRAM Native Multi-Token Prediction runner (`Qwen4`, `Qwen3.8`, `Qwen3.6`, `MiMo`)."""

    def __init__(
        self,
        model: HybridMoEModel,
        *,
        fr_vocab_size: int = 49152,
        gate: StaircaseConfidenceGate | None = None,
    ) -> None:
        if model.mtp_weights is None:
            raise ValueError("Model does not carry NativeMTPWeights")
        self.model = model
        self.fr_head = FRVocabHead(model, max_subset_vocab=fr_vocab_size)
        self.gate = gate or StaircaseConfidenceGate()

        mw = model.mtp_weights
        unit = model.spec.unit_offset_rmsnorm
        self.norm_h = RMSNorm(mw.norm_h_w, unit_offset=unit, backend=model.backend, device=model.device)
        self.norm_emb = RMSNorm(mw.norm_emb_w, unit_offset=unit, backend=model.backend, device=model.device)
        self.post_norm = mw.post_norm
        self.ffn = mw.ffn
        if model.backend == "mlx":
            self.fc_wt = mx.array(mw.fc_w.T.astype(np.float16))
        else:
            self.fc_wt = torch.as_tensor(mw.fc_w.T, device=model.device, dtype=preferred_torch_dtype(model.device))

    def prepare_prompt(self, prompt_tokens: list[int]) -> None:
        self.fr_head.refresh_with_prompt(prompt_tokens)

    def draft(self, prev_hidden: Any, cur_token: int, max_k: int) -> list[int]:
        """Autoregressively roll the lightweight Native MTP head up to `max_k` tokens, stopping at low confidence."""
        drafts: list[int] = []
        h_cur = prev_hidden.reshape(1, -1)
        tok = int(cur_token)

        for depth in range(max_k):
            if self.model.backend == "mlx":
                emb = self.model.embed_w[mx.array([tok], dtype=mx.int32)]
                cat = mx.concatenate([self.norm_h(h_cur), self.norm_emb(emb)], axis=-1)
                h_next = mx.matmul(cat, self.fc_wt)
            else:
                idx = torch.tensor([tok], device=self.model.device, dtype=torch.int64)
                emb = self.model.embed_w.index_select(0, idx)
                cat = torch.cat([self.norm_h(h_cur), self.norm_emb(emb)], dim=-1)
                h_next = cat @ self.fc_wt

            if self.ffn is not None:
                normed = self.post_norm(h_next) if self.post_norm is not None else h_next
                h_next = h_next + self.ffn(normed)

            pred_tok, prob = self.fr_head.predict_top1_and_prob(h_next[0])
            if not self.gate.accepts(prob, depth):
                break
            drafts.append(pred_tok)
            h_cur = h_next
            tok = pred_tok

        return drafts
