"""`FRVocabHead`, `StaircaseConfidenceGate`, and Zero-Overhead `NativeMTPRunner`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from zeromoe.blocks.mixers import MLXDenseLinear, RMSNorm, TorchDenseLinear
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.registry import HybridMoEModel

if HAS_MLX:
    import mlx.core as mx

    @mx.compile
    def _mlx_mtp_4stream_rms(streams: Any, norm_h_4s: Any) -> Any:
        sf = streams.astype(mx.float32)
        r = mx.rsqrt(mx.mean(sf * sf, axis=-1, keepdims=True) + 1e-6)
        return ((sf * r).astype(streams.dtype) * norm_h_4s[None, :, :]).reshape(-1, streams.shape[-1])

    @mx.compile
    def _mlx_top1_and_prob(logits: Any) -> tuple[Any, Any]:
        lf = logits.astype(mx.float32)
        max_idx = mx.argmax(lf)
        max_val = mx.max(lf)
        top_p = mx.exp(max_val - mx.logsumexp(lf))
        return max_idx, top_p

if HAS_TORCH:
    import torch


@dataclass(frozen=True)
class StaircaseConfidenceGate:
    """Tightens draft confidence floor with draft depth `d` to prevent MoE Expert Union Explosion."""

    base_threshold: float = 0.25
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
        self._active_ids_dev_i64: Any = None
        self._active_ids_dev_i32: Any = None
        self._subset_wt: Any = None
        self.refresh_with_prompt([])

    def refresh_with_prompt(self, prompt_tokens: list[int]) -> None:
        if self.base_k >= self.full_vocab:
            same = self._subset_wt is self.model.lm_head_wt and self._active_ids_np is self.subset_ids
            self._active_ids_np = self.subset_ids
            self._subset_wt = self.model.lm_head_wt
            if not same and self.model.backend != "mlx":
                self._active_ids_dev_i64 = torch.as_tensor(
                    self._active_ids_np, device=self.model.device, dtype=torch.int64
                )
                self._active_ids_dev_i32 = self._active_ids_dev_i64.to(torch.int32)
            return
        extra = sorted({int(t) for t in prompt_tokens if self.base_k <= int(t) < self.full_vocab})
        if extra:
            new_ids = np.concatenate([self.subset_ids, np.array(extra, dtype=np.int32)])
        else:
            new_ids = self.subset_ids
        if self._subset_wt is not None and new_ids.shape == self._active_ids_np.shape and np.array_equal(
            new_ids, self._active_ids_np
        ):
            return
        self._active_ids_np = new_ids

        if self.model.backend == "mlx":
            if hasattr(self.model.lm_head_wt, "take_rows"):
                self._subset_wt = self.model.lm_head_wt.take_rows(mx.array(self._active_ids_np))
            else:
                self._subset_wt = mx.take(self.model.lm_head_wt, mx.array(self._active_ids_np), axis=1)
                mx.eval(self._subset_wt)
        else:
            idx = torch.as_tensor(self._active_ids_np, device=self.model.device, dtype=torch.int64)
            self._active_ids_dev_i64 = idx
            self._active_ids_dev_i32 = idx.to(torch.int32)
            self._subset_wt = None
            if hasattr(self.model.lm_head_wt, "take_rows"):
                self._subset_wt = self.model.lm_head_wt.take_rows(idx)
            else:
                self._subset_wt = self.model.lm_head_wt.index_select(1, idx)

    def predict_top1_and_prob(self, hidden_1d: Any, *, already_normed: bool = False) -> tuple[int, float]:
        logits = self.model.project_logits(
            hidden_1d.reshape(1, -1),
            subset_wt=self._subset_wt,
            already_normed=already_normed,
        )[0]
        if self.model.backend == "mlx":
            max_idx, top_p = _mlx_top1_and_prob(logits)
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

    def predict_topk_and_probs(
        self,
        hidden_1d: Any,
        *,
        top_b: int = 4,
        already_normed: bool = False,
    ) -> tuple[list[int], list[float]]:
        """Return top-`B` token IDs and softmax probabilities for `ExpertTree` branching."""
        b_use = max(1, int(top_b))
        logits = self.model.project_logits(
            hidden_1d.reshape(1, -1),
            subset_wt=self._subset_wt,
            already_normed=already_normed,
        )[0]
        if self.model.backend == "mlx":
            lf = logits.astype(mx.float32)
            probs_all = mx.exp(lf - mx.logsumexp(lf))
            mx.eval(probs_all)
            p_np = np.asarray(probs_all, dtype=np.float32)
            b_eff = min(b_use, p_np.shape[0])
            part = np.argpartition(-p_np, b_eff - 1)[:b_eff]
            order = np.argsort(-p_np[part])
            top_i = part[order]
            return [int(self._active_ids_np[i]) for i in top_i.tolist()], [float(p_np[i]) for i in top_i.tolist()]
        lf = logits.to(torch.float32)
        probs = torch.softmax(lf, dim=-1)
        b_eff = min(b_use, int(probs.shape[-1]))
        top_p, top_i = torch.topk(probs, k=b_eff, dim=-1)
        return (
            [int(self._active_ids_np[i]) for i in top_i.detach().cpu().tolist()],
            [float(p) for p in top_p.detach().cpu().tolist()],
        )


class NativeMTPRunner:
    """Zero-external-VRAM Native Multi-Token Prediction runner (`Qwen4`, `Qwen3.8`, `Qwen3.6`, `MiMo`).

    Supports:
    - `qwen3_next` (`Qwen3.6-35B-A3B`): `fc(cat([norm_emb(e), norm_h(h)])) -> mtp.layers.0 -> mtp.norm`.
    - `qwen38_4stream` (`Qwen3.8-Flash`): per-stream `fc_hid(rms0(h_b)) + fc_emb(rms0(e)) -> mtp.layers.0 -> mtp_gr`.
    - `legacy_concat`: lightweight `fc(cat([norm_h(h), norm_emb(e)]))` for unit tests & compact MTP heads.
    """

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
        self.kind = mw.kind
        self.mtp_block = mw.mtp_block
        self.final_norm = mw.final_norm
        self.final_gr = mw.final_gr
        self.post_norm = mw.post_norm
        self.ffn = mw.ffn
        unit = model.spec.unit_offset_rmsnorm
        force_u = model.spec.force_unit_offset_rmsnorm

        self.norm_emb = RMSNorm(
            mw.norm_emb_w,
            unit_offset=unit,
            force_unit_offset=force_u,
            backend=model.backend,
            device=model.device,
        )

        if self.kind == "qwen38_4stream":
            self.num_streams = model.num_streams
            h_dim = model.hidden_dim
            nh_f32 = (mw.norm_h_w.astype(np.float32) + 1.0).reshape(self.num_streams, h_dim)
            if model.backend == "mlx":
                self.norm_h_4s: Any = mx.array(nh_f32.astype(np.float16))
                self.fc_emb_lin: Any = MLXDenseLinear(mw.fc_emb_w)
                self.fc_hid_lin: Any = MLXDenseLinear(mw.fc_hid_w)
            else:
                from zeromoe.blocks.mixers import preferred_torch_dtype

                dt = preferred_torch_dtype(model.device)
                self.norm_h_4s = torch.as_tensor(nh_f32, device=model.device, dtype=dt)
                self.fc_emb_lin = TorchDenseLinear(mw.fc_emb_w, device=model.device)
                self.fc_hid_lin = TorchDenseLinear(mw.fc_hid_w, device=model.device)
            self.norm_h = None
            self.fc_lin = None
        else:
            self.num_streams = 1
            self.norm_h_4s = None
            self.fc_emb_lin = self.fc_hid_lin = None
            self.norm_h = RMSNorm(
                mw.norm_h_w,
                unit_offset=unit,
                force_unit_offset=force_u,
                backend=model.backend,
                device=model.device,
            )
            if model.backend == "mlx":
                self.fc_lin = MLXDenseLinear(mw.fc_w)
            else:
                self.fc_lin = TorchDenseLinear(mw.fc_w, device=model.device)

        self._cg_mtp_entries: dict[int, tuple[Any, Any, Any, Any, Any, Any]] = {}
        self._cg_mtp_ingest_entries: dict[int, tuple[Any, Any, Any]] = {}
        self._cg_mtp_pool_id: int = 0
        if self.mtp_block is not None:
            self.model.attach_mtp_observer(self)

    def reset_state(self) -> None:
        if self.mtp_block is not None:
            self.mtp_block.mixer.reset_state()

    def export_state(self) -> Any:
        if self.mtp_block is None:
            return None
        return self.mtp_block.mixer.export_state()

    def import_state(self, state: Any) -> None:
        if self.mtp_block is not None and state is not None:
            self.mtp_block.mixer.import_state(state)

    def prepare_prompt(self, prompt_tokens: list[int]) -> None:
        prev_ids = self.fr_head._active_ids_np
        self.fr_head.refresh_with_prompt(prompt_tokens)
        if not np.array_equal(prev_ids, self.fr_head._active_ids_np):
            self._cg_mtp_entries.clear()

    def _can_use_mtp_cuda_graph(self, max_k: int) -> bool:
        if (
            self.mtp_block is None
            or self.model.backend != "torch"
            or not HAS_TORCH
            or not getattr(self.model, "_cg_enabled", False)
        ):
            return False
        cap = int(getattr(self.mtp_block.mixer, "_static_kv_cap", 0) or 0)
        if cap <= 0:
            return False
        qsa_b = int(getattr(self.mtp_block.mixer, "sparse_budget", 0) or 0)
        eff_cap = min(cap, qsa_b) if qsa_b > 0 else cap
        cur_pool_id = id(getattr(self.model, "_cg_pool", None))
        if cur_pool_id != self._cg_mtp_pool_id:
            self._cg_mtp_entries.clear()
            self._cg_mtp_ingest_entries.clear()
            self._cg_mtp_pool_id = cur_pool_id
        return (self.mtp_block.mixer.seq_len() + int(max_k)) <= eff_cap

    def _capture_mtp_cuda_graph(self, top_b: int = 1) -> tuple[Any, Any, Any, Any, Any, Any]:
        assert HAS_TORCH and self.mtp_block is not None
        dev = self.model.device
        dt = self.model._torch_dtype
        b_use = max(1, int(top_b))
        saved_kv = self.mtp_block.mixer.export_state(cursor_only=True)
        in_h_dim = self.num_streams * self.model.hidden_dim if self.kind == "qwen38_4stream" else self.model.hidden_dim
        in_h = torch.zeros((1, in_h_dim), device=dev, dtype=dt)
        in_emb = torch.zeros((1, self.model.hidden_dim), device=dev, dtype=dt)

        def _mtp_body() -> tuple[Any, Any, Any]:
            en = self.norm_emb(in_emb)
            if self.kind == "qwen38_4stream":
                assert self.norm_h_4s is not None and self.fc_hid_lin is not None and self.fc_emb_lin is not None
                assert self.final_gr is not None
                c, h = self.num_streams, self.model.hidden_dim
                streams = in_h.reshape(1, c, h)
                sf = streams.to(torch.float32)
                r = torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                hn = ((sf * r).to(streams.dtype) * self.norm_h_4s.unsqueeze(0)).reshape(c, h)
                x_in = self.fc_hid_lin(hn).reshape(1, c, h) + self.fc_emb_lin(en).unsqueeze(1)
                h_mid = self.mtp_block.forward_mixer_stage(x_in)
                h_blk = self.mtp_block.forward_moe_stage(h_mid)
                normed_out, _ = self.final_gr.read(h_blk)
                next_state = h_blk.reshape(1, c * h)
            else:
                assert self.norm_h is not None and self.fc_lin is not None and self.final_norm is not None
                hn = self.norm_h(in_h)
                cat = torch.cat([en, hn], dim=-1) if self.kind == "qwen3_next" else torch.cat([hn, en], dim=-1)
                x_in = self.fc_lin(cat)
                h_mid = self.mtp_block.forward_mixer_stage(x_in)
                h_blk = self.mtp_block.forward_moe_stage(h_mid)
                normed_out = self.final_norm(h_blk)
                next_state = normed_out
            logits = self.model.project_logits(normed_out, subset_wt=self.fr_head._subset_wt, already_normed=True)[0]
            lf = logits.to(torch.float32)
            probs = torch.softmax(lf, dim=-1)
            top_p, top_idx = torch.topk(probs, k=min(b_use, int(probs.shape[-1])), dim=-1)
            return next_state, top_idx, top_p

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = _mtp_body()
        torch.cuda.current_stream(dev).wait_stream(s)
        self.mtp_block.mixer.import_state(saved_kv)

        g = torch.cuda.CUDAGraph()
        pool = getattr(self.model, "_cg_pool", None)
        with torch.cuda.graph(g, pool=pool):
            out_state, out_idx, out_prob = _mtp_body()
        self.mtp_block.mixer.import_state(saved_kv)
        entry = (g, in_h, in_emb, out_state, out_idx, out_prob)
        self._cg_mtp_entries[b_use] = entry
        return entry

    def _build_mtp_input(self, hidden_2d: Any, token_ids: list[int]) -> Any:
        s_len = len(token_ids)
        emb = self.model.lookup_token_embeddings(token_ids)
        en = self.norm_emb(emb)

        if self.kind == "qwen38_4stream":
            c, h = self.num_streams, self.model.hidden_dim
            streams = hidden_2d.reshape(s_len, c, h)
            if self.model.backend == "mlx":
                hn = _mlx_mtp_4stream_rms(streams, self.norm_h_4s)
                fh = self.fc_hid_lin(hn).reshape(s_len, c, h)
                fe = self.fc_emb_lin(en)[:, None, :]
                return fh + fe

            sf = streams.to(torch.float32)
            r = torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            hn = ((sf * r).to(streams.dtype) * self.norm_h_4s.unsqueeze(0)).reshape(s_len * c, h)
            fh = self.fc_hid_lin(hn).reshape(s_len, c, h)
            fe = self.fc_emb_lin(en).unsqueeze(1)
            return fh + fe

        assert self.norm_h is not None and self.fc_lin is not None
        hn = self.norm_h(hidden_2d)
        if self.kind == "qwen3_next":
            # Official Qwen3NextMTP order: cat([pre_fc_norm_embedding(emb), pre_fc_norm_hidden(h)])
            cat = mx.concatenate([en, hn], axis=-1) if self.model.backend == "mlx" else torch.cat([en, hn], dim=-1)
        else:
            cat = mx.concatenate([hn, en], axis=-1) if self.model.backend == "mlx" else torch.cat([hn, en], dim=-1)
        return self.fc_lin(cat)

    def _capture_mtp_ingest_cuda_graph(self, s_len: int) -> tuple[Any, Any, Any]:
        assert HAS_TORCH and self.mtp_block is not None
        dev = self.model.device
        dt = self.model._torch_dtype
        saved_kv = self.mtp_block.mixer.export_state(cursor_only=True)
        in_h_dim = self.num_streams * self.model.hidden_dim if self.kind == "qwen38_4stream" else self.model.hidden_dim
        in_h = torch.zeros((s_len, in_h_dim), device=dev, dtype=dt)
        in_emb = torch.zeros((s_len, self.model.hidden_dim), device=dev, dtype=dt)

        def _ingest_body() -> Any:
            en = self.norm_emb(in_emb)
            if self.kind == "qwen38_4stream":
                assert self.norm_h_4s is not None and self.fc_hid_lin is not None and self.fc_emb_lin is not None
                c, h = self.num_streams, self.model.hidden_dim
                streams = in_h.reshape(s_len, c, h)
                sf = streams.to(torch.float32)
                r = torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                hn = ((sf * r).to(streams.dtype) * self.norm_h_4s.unsqueeze(0)).reshape(s_len * c, h)
                x_in = self.fc_hid_lin(hn).reshape(s_len, c, h) + self.fc_emb_lin(en).unsqueeze(1)
            else:
                assert self.norm_h is not None and self.fc_lin is not None
                hn = self.norm_h(in_h)
                cat = torch.cat([en, hn], dim=-1) if self.kind == "qwen3_next" else torch.cat([hn, en], dim=-1)
                x_in = self.fc_lin(cat)
            return self.mtp_block.forward_mixer_stage(x_in)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = _ingest_body()
        torch.cuda.current_stream(dev).wait_stream(s)
        self.mtp_block.mixer.import_state(saved_kv)

        g = torch.cuda.CUDAGraph()
        pool = getattr(self.model, "_cg_pool", None)
        with torch.cuda.graph(g, pool=pool):
            _ = _ingest_body()
        self.mtp_block.mixer.import_state(saved_kv)
        entry = (g, in_h, in_emb)
        self._cg_mtp_ingest_entries[s_len] = entry
        return entry

    def ingest_verified_pairs(self, hidden_2d: Any, next_tokens: list[int]) -> None:
        """Advance `mtp_block.mixer` KV cache on verified `(hidden[p], token[p+1])` pairs (skips FFN -> 10x faster!)."""
        if self.mtp_block is None or not next_tokens:
            return
        toks = [int(t) for t in next_tokens]
        s_len = len(toks)
        if 1 <= s_len <= 8 and self._can_use_mtp_cuda_graph(s_len):
            g, in_h, in_emb = self._cg_mtp_ingest_entries.get(s_len) or self._capture_mtp_ingest_cuda_graph(s_len)
            in_h.copy_(hidden_2d[:s_len].reshape(s_len, -1))
            in_emb.copy_(self.model.lookup_token_embeddings(toks))
            g.replay()
            self.mtp_block.mixer._kv_len += s_len
            return
        x_in = self._build_mtp_input(hidden_2d, toks)
        _ = self.mtp_block.forward_mixer_stage(x_in)

    def draft(self, prev_hidden: Any, cur_token: int, max_k: int) -> list[int]:
        """Autoregressively roll the Native MTP head up to `max_k` tokens with O(1) KV cursor rollback."""
        toks_2d, probs_2d = self.draft_topk(prev_hidden, cur_token, max_k=max_k, top_b=1)
        out: list[int] = []
        for depth, (t_row, p_row) in enumerate(zip(toks_2d, probs_2d, strict=False)):
            if not self.gate.accepts(p_row[0], depth):
                break
            out.append(t_row[0])
        return out

    def draft_topk(
        self,
        prev_hidden: Any,
        cur_token: int,
        *,
        max_k: int = 3,
        top_b: int = 4,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Draft up to `max_k` autoregressive MTP depths returning `[K, B]` top-B candidates for `ExpertTree`."""
        if max_k <= 0:
            return [], []
        cand_toks: list[list[int]] = []
        cand_probs: list[list[float]] = []
        h_cur = prev_hidden.reshape(1, -1)
        tok = int(cur_token)

        if self.mtp_block is not None:
            use_cg = self._can_use_mtp_cuda_graph(max_k)
            b_use = max(1, int(top_b))
            self.mtp_block.mixer.begin_speculative()
            steps_run = 0
            try:
                if use_cg:
                    entry = self._cg_mtp_entries.get(b_use) or self._capture_mtp_cuda_graph(top_b=b_use)
                    g, in_h, in_emb, out_state, out_idx, out_prob = entry
                    for depth in range(max_k):
                        in_h.copy_(h_cur)
                        in_emb.copy_(self.model.lookup_token_embeddings([tok]))
                        g.replay()
                        self.mtp_block.mixer._kv_len += 1
                        steps_run += 1
                        # Single GPU->CPU sync for both `top_idx` and `top_prob` via 1 packed float32 D2H read
                        packed_d2h = torch.stack([out_idx.to(torch.float32), out_prob], dim=0).cpu().tolist()
                        idxs_cpu, probs_raw = packed_d2h[0], packed_d2h[1]
                        probs_b = [float(p) for p in probs_raw]
                        toks_b = [int(self.fr_head._active_ids_np[int(si)]) for si in idxs_cpu]
                        cand_toks.append(toks_b)
                        cand_probs.append(probs_b)
                        if getattr(self.model, "q38_ple_layer", None) is not None:
                            self.model.q38_ple_layer.prefetch_draft_tokens_async(cand_toks, cur_tok=cur_token)
                        if getattr(self.model, "ple_layer", None) is not None:
                            self.model.ple_layer.prefetch_draft_tokens_async(
                                cand_toks,
                                cur_tok=cur_token,
                                context_tail=list(getattr(self.model, "_token_history", ()))[-2:],
                            )
                        if not self.gate.accepts(probs_b[0], depth):
                            break
                        h_cur = out_state
                        tok = toks_b[0]
                else:
                    for depth in range(max_k):
                        x_in = self._build_mtp_input(h_cur, [tok])
                        steps_run += 1
                        h_mid = self.mtp_block.forward_mixer_stage(x_in)
                        h_blk = self.mtp_block.forward_moe_stage(h_mid)
                        if self.kind == "qwen38_4stream":
                            assert self.final_gr is not None
                            normed_out, _ = self.final_gr.read(h_blk)
                            next_state = h_blk.reshape(1, self.num_streams * self.model.hidden_dim)
                        else:
                            assert self.final_norm is not None
                            normed_out = self.final_norm(h_blk)
                            next_state = normed_out
                        toks_b, probs_b = self.fr_head.predict_topk_and_probs(
                            normed_out[0], top_b=top_b, already_normed=True
                        )
                        cand_toks.append(toks_b)
                        cand_probs.append(probs_b)
                        if getattr(self.model, "q38_ple_layer", None) is not None:
                            self.model.q38_ple_layer.prefetch_draft_tokens_async(cand_toks, cur_tok=cur_token)
                        if getattr(self.model, "ple_layer", None) is not None:
                            self.model.ple_layer.prefetch_draft_tokens_async(
                                cand_toks,
                                cur_tok=cur_token,
                                context_tail=list(getattr(self.model, "_token_history", ()))[-2:],
                            )
                        if not self.gate.accepts(probs_b[0], depth):
                            break
                        h_cur = next_state
                        tok = toks_b[0]
            finally:
                self.mtp_block.mixer.commit_speculative(0, steps_run)
            return cand_toks, cand_probs

        for depth in range(max_k):
            h_next = self._build_mtp_input(h_cur, [tok])
            if self.ffn is not None:
                normed = self.post_norm(h_next) if self.post_norm is not None else h_next
                h_next = h_next + self.ffn(normed)
            toks_b, probs_b = self.fr_head.predict_topk_and_probs(h_next[0], top_b=top_b, already_normed=False)
            cand_toks.append(toks_b)
            cand_probs.append(probs_b)
            if getattr(self.model, "q38_ple_layer", None) is not None:
                self.model.q38_ple_layer.prefetch_draft_tokens_async(cand_toks, cur_tok=cur_token)
            if getattr(self.model, "ple_layer", None) is not None:
                self.model.ple_layer.prefetch_draft_tokens_async(
                    cand_toks,
                    cur_tok=cur_token,
                    context_tail=list(getattr(self.model, "_token_history", ()))[-2:],
                )
            if not self.gate.accepts(probs_b[0], depth):
                break
            h_cur = h_next
            tok = toks_b[0]
        return cand_toks, cand_probs
