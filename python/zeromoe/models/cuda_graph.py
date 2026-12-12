"""Zero-Sync Whole-Model `CUDAGraph` Decode & Speculative Bucketed Verification Mixin."""

from __future__ import annotations

from typing import Any

from zeromoe.blocks import GatedDeltaNetMixer, QwenSparseAttentionMixer, StandardGQAMixer
from zeromoe.blocks.linear_norm import preferred_torch_dtype
from zeromoe.kernels import HAS_TORCH

try:
    from zeromoe.kernels.cuda_fused_ops import HAS_FUSED_TRITON, triton_residual_add_rmsnorm
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False

if HAS_TORCH:
    import torch


class CUDAGraphDecodeMixin:
    """Whole-model `CUDAGraph` capture & bucketed `{1, 2, 4, 6, 8, 12}` replay for `HybridMoEModel`."""

    backend: str
    device: Any
    hidden_dim: int
    blocks: list[Any]
    final_norm: Any
    final_gr: Any
    ple_layer: Any
    q38_ple_layer: Any
    mtp_weights: Any
    pool: Any
    _spec_hist_len: int | None
    _spec_last_bucket_m: int
    _spec_verify_tokens: list[int] | None
    _spec_verify_hidden: Any
    _mtp_observer: Any
    _cg_enabled: bool
    _cg_max_seq_len: int
    _cg_max_spec_m: int
    _cg_pool: Any
    _cg_graphs: dict[tuple[int, bool, bool], tuple[Any, Any, Any, Any]]

    def enable_cuda_graph_decode(self, max_seq_len: int = 4096, max_spec_m: int = 12) -> bool:
        """Enable zero-sync Whole-Model `CUDAGraph` capture for `Mode A` (`M = 1..max_spec_m`, both 1-tok & spec)."""
        if (
            self.backend != "torch"
            or not HAS_TORCH
            or not torch.cuda.is_available()
            or not getattr(self, "is_mode_a", False)
            or self.ple_layer is not None
            or self.q38_ple_layer is not None
            or self.final_gr is not None
        ):
            return False
        for blk in self.blocks:
            if isinstance(blk.mixer, StandardGQAMixer) and not isinstance(blk.mixer, QwenSparseAttentionMixer):
                blk.mixer.enable_static_kv(max_seq_len)
            elif isinstance(blk.mixer, GatedDeltaNetMixer):
                blk.mixer.enable_static_spec_ring(max_spec_m)
        if self.mtp_weights is not None and self.mtp_weights.mtp_block is not None:
            m_mix = self.mtp_weights.mtp_block.mixer
            if isinstance(m_mix, StandardGQAMixer) and not isinstance(m_mix, QwenSparseAttentionMixer):
                m_mix.enable_static_kv(max_seq_len)
        self._cg_enabled = True
        self._cg_max_seq_len = int(max_seq_len)
        self._cg_max_spec_m = int(max_spec_m)
        self._cg_pool = torch.cuda.graph_pool_handle()
        self._cg_graphs.clear()
        return True

    def _capture_cuda_graph(self, m_tok: int, is_spec: bool, is_rss: bool = False) -> tuple[Any, Any, Any, Any]:
        assert HAS_TORCH and self.device is not None
        saved_state = self.export_prefix_state(cursor_kv=True)  # type: ignore[attr-defined]
        saved_spec_hist_len = self._spec_hist_len
        dt = preferred_torch_dtype(self.device)
        in_h = torch.zeros((m_tok, self.hidden_dim), device=self.device, dtype=dt)

        # ExpertFlow l -> l+1 zero-training lookahead prefetch:
        # - For M=1 without SelectiveColdCache (or always for M>=2 speculative verification, where
        #   MoE(l) takes ~1.0-1.5ms and fully overlaps PCIe DMA for SelectiveColdCache misses!).
        use_pingpong_pf = (
            1 <= m_tok <= 12
            and (not is_rss)
            and bool(self.blocks)
            and any(bool(getattr(b.moe, "use_cuda_uva_for_warm", False)) for b in self.blocks)
        )
        pingpong_pf = None
        if use_pingpong_pf:
            pingpong_pf = getattr(self, "_cg_pingpong_pf", None)
            if pingpong_pf is None:
                from zeromoe.kernels.cuda_triton_moe import CudaPingPongColdPrefetcher

                b0 = self.blocks[0].moe
                bank0 = b0.cuda_bank
                if bank0 is not None and bank0.has_cold and bank0.cold_s13 is not None:
                    max_cold = max(
                        int(b.moe.cuda_bank.cold_w13.shape[0])
                        for b in self.blocks
                        if b.moe.cuda_bank is not None and b.moe.cuda_bank.cold_w13 is not None
                    )
                    stage_cap = min(max_cold, max(32, b0.router.top_k))
                    pingpong_pf = CudaPingPongColdPrefetcher(
                        self.device,
                        top_m=stage_cap,
                        max_cold=max_cold,
                        hidden_dim=b0.hidden_dim,
                        inter_dim=b0.inter_dim,
                        scale_dtype=bank0.cold_s13.dtype,
                    )
                    self._cg_pingpong_pf = pingpong_pf

        cap_ids = tuple(getattr(self, "_dflash_capture_ids", ()))
        cap_idx_pos = {lid: p for p, lid in enumerate(cap_ids)}
        cap_bufs = [torch.empty((m_tok, self.hidden_dim), device=self.device, dtype=dt) for _ in cap_ids]

        def _body() -> tuple[Any, Any]:
            h = in_h
            can_fuse_res = (
                HAS_FUSED_TRITON
                and bool(self.blocks)
                and self.blocks[0].input_norm is not None
                and all(b.attn_res.scale is None and b.moe_res.scale is None for b in self.blocks)
            )
            if can_fuse_res:
                normed_in = self.blocks[0].input_norm(h)
                n_blk = len(self.blocks)
                pf_armed = [False, False]
                for idx, blk in enumerate(self.blocks):
                    m_out = blk.mixer.forward(normed_in)
                    assert blk.post_attn_norm is not None
                    h_mid, moe_in = triton_residual_add_rmsnorm(
                        h, m_out, blk.post_attn_norm.weight, blk.post_attn_norm.eps
                    )
                    y_shared = None
                    if pingpong_pf is not None and (idx + 1) < n_blk:
                        nxt_blk = self.blocks[idx + 1]
                        nxt_bank = nxt_blk.moe.cuda_bank
                        if nxt_bank is not None and nxt_bank.has_cold:
                            # ExpertFlow Shared-Expert Boost: h_pred = h_mid + y_shared -> RMSNorm^(l+1) -> W_gate^(l+1)
                            if blk.moe.shared_expert is not None:
                                y_shared = blk.moe.shared_expert(moe_in)
                                h_pred = h_mid + y_shared
                            else:
                                h_pred = h_mid
                            rin_nxt = nxt_blk.prepare_moe_router_input(h_pred)
                            k_pred = (
                                min(nxt_blk.moe.num_experts, nxt_blk.moe.router.top_k + 4)
                                if m_tok == 1
                                else nxt_blk.moe.router.top_k
                            )
                            pred_nxt = nxt_blk.moe.router.predict_top_m(rin_nxt, top_m=k_pred)
                            nxt_p = (idx + 1) & 1
                            pingpong_pf.prefetch_batch(pred_nxt, nxt_bank, nxt_p)
                            pf_armed[nxt_p] = True
                    cur_p = idx & 1
                    st_ov = pingpong_pf.wait_and_get(cur_p) if (pingpong_pf is not None and pf_armed[cur_p]) else None
                    pf_armed[cur_p] = False
                    moe_out = blk.moe.forward(moe_in, stage_override=st_ov, precomputed_shared_out=y_shared)
                    if idx + 1 < n_blk:
                        nxt_norm = self.blocks[idx + 1].input_norm
                        assert nxt_norm is not None
                        h, normed_in = triton_residual_add_rmsnorm(h_mid, moe_out, nxt_norm.weight, nxt_norm.eps)
                    else:
                        assert self.final_norm is not None
                        h, normed_final = triton_residual_add_rmsnorm(
                            h_mid, moe_out, self.final_norm.weight, self.final_norm.eps
                        )
                    if idx in cap_idx_pos:
                        cap_bufs[cap_idx_pos[idx]].copy_(h)
                logits = self.project_logits(normed_final, already_normed=True)  # type: ignore[attr-defined]
                out_h = normed_final if (self.mtp_weights is not None and self.mtp_weights.kind == "qwen3_next") else h
                return logits, out_h
            for idx, blk in enumerate(self.blocks):
                h_mid = blk.forward_mixer_stage(h)
                h = blk.forward_moe_stage(h_mid)
                if idx in cap_idx_pos:
                    cap_bufs[cap_idx_pos[idx]].copy_(h)
            assert self.final_norm is not None
            normed = self.final_norm(h)
            logits = self.project_logits(normed, already_normed=True)  # type: ignore[attr-defined]
            out_h = normed if (self.mtp_weights is not None and self.mtp_weights.kind == "qwen3_next") else h
            return logits, out_h

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                if is_spec:
                    for blk in self.blocks:
                        blk.mixer.begin_speculative()
                _ = _body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        self.import_prefix_state(saved_state)  # type: ignore[attr-defined]

        if is_spec:
            for blk in self.blocks:
                blk.mixer.begin_speculative()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._cg_pool):
            out_logits, out_hidden = _body()

        self.import_prefix_state(saved_state)  # type: ignore[attr-defined]
        self._spec_hist_len = saved_spec_hist_len
        if is_spec:
            for blk in self.blocks:
                blk.mixer.begin_speculative()

        entry = (g, in_h, out_logits, out_hidden)
        self._cg_graphs[(m_tok, is_spec, is_rss)] = entry
        if not hasattr(self, "_cg_dflash_caps"):
            self._cg_dflash_caps: dict[tuple[int, bool, bool], list[Any]] = {}
        self._cg_dflash_caps[(m_tok, is_spec, is_rss)] = cap_bufs
        return entry

    def _try_replay_cuda_graph(self, ids_list: list[int]) -> tuple[Any, Any] | None:
        m_tok = len(ids_list)
        cur_seq = self.seq_len()  # type: ignore[attr-defined]
        if not (self._cg_enabled and 1 <= m_tok <= self._cg_max_spec_m and (cur_seq + m_tok) <= self._cg_max_seq_len):
            return None
        is_spec = self._spec_hist_len is not None
        is_rss = bool(self.blocks and self.blocks[0].moe.router.draft_mask is not None)
        if is_spec and not is_rss and m_tok > 1:
            m_bucket = next(
                (b for b in (2, 3, 4, 6, 8, 12) if b >= m_tok and b <= self._cg_max_spec_m),
                m_tok,
            )
            if (cur_seq + m_bucket) > self._cg_max_seq_len:
                m_bucket = m_tok
        else:
            m_bucket = m_tok
        key = (m_bucket, is_spec, is_rss)
        entry = self._cg_graphs.get(key)
        if entry is None:
            entry = self._capture_cuda_graph(m_bucket, is_spec, is_rss)
        g, in_h, out_logits, out_hidden = entry
        run_ids = ids_list if m_bucket == m_tok else (ids_list + [ids_list[-1]] * (m_bucket - m_tok))
        h_in = self.embed_tokens(run_ids)  # type: ignore[attr-defined]
        in_h.copy_(h_in)
        g.replay()
        for blk in self.blocks:
            if hasattr(blk.mixer, "_pos"):
                blk.mixer._pos += m_bucket
            elif hasattr(blk.mixer, "_kv_len"):
                blk.mixer._kv_len += m_bucket
        out_l_slice = out_logits[:m_tok] if m_bucket != m_tok else out_logits
        out_h_slice = out_hidden[:m_tok] if m_bucket != m_tok else out_hidden
        cap_map = getattr(self, "_cg_dflash_caps", None)
        if cap_map is not None and key in cap_map:
            self._dflash_captured_layers = [b[:m_tok] for b in cap_map[key]]
        if is_spec:
            self._spec_last_bucket_m = m_bucket
            self._spec_verify_tokens = ids_list
            self._spec_verify_hidden = out_h_slice
        elif self._mtp_observer is not None:
            self._advance_mtp_verified(ids_list, out_h_slice)  # type: ignore[attr-defined]
        self.pool.lfu.step_and_maybe_decay()
        return out_l_slice, out_h_slice
