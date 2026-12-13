"""Zero-Sync Whole-Model `CUDAGraph` Decode & Speculative Bucketed Verification Mixin."""

from __future__ import annotations

import gc
from typing import Any

from zeromoe.blocks import GatedDeltaNetMixer, QwenSparseAttentionMixer, StandardGQAMixer
from zeromoe.blocks import router_residual as _router_res
from zeromoe.blocks.linear_norm import preferred_torch_dtype
from zeromoe.kernels import HAS_TORCH

try:
    from zeromoe.kernels.cuda_fused_ops import (
        HAS_FUSED_TRITON,
        triton_residual_add_rmsnorm,
        triton_slot_sum_hc_apply,
        triton_slot_sum_hc_apply_and_rmsnorm,
        triton_slot_sum_residual_add_rmsnorm,
    )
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
    _cg_graphs: dict[Any, tuple[Any, Any, Any, Any]]

    def enable_cuda_graph_decode(self, max_seq_len: int = 4096, max_spec_m: int = 12) -> bool:
        """Enable zero-sync Whole-Model `CUDAGraph` capture for `Mode A` (`M = 1..max_spec_m`, both 1-tok & spec)."""
        if (
            self.backend != "torch"
            or not HAS_TORCH
            or not torch.cuda.is_available()
            or not getattr(self, "is_mode_a", False)
        ):
            return False
        for blk in self.blocks:
            if isinstance(blk.mixer, StandardGQAMixer | QwenSparseAttentionMixer):
                blk.mixer.enable_static_kv(max_seq_len)
            elif isinstance(blk.mixer, GatedDeltaNetMixer):
                blk.mixer.enable_static_spec_ring(max_spec_m)
        if self.q38_ple_layer is not None:
            self.q38_ple_layer.enable_static_spec_ring(max_spec_m)
        if self.mtp_weights is not None and self.mtp_weights.mtp_block is not None:
            m_mix = self.mtp_weights.mtp_block.mixer
            if isinstance(m_mix, StandardGQAMixer | QwenSparseAttentionMixer):
                m_mix.enable_static_kv(max_seq_len)
        self._cg_enabled = True
        self._cg_max_seq_len = int(max_seq_len)
        self._cg_max_spec_m = int(max_spec_m)
        self._cg_qsa_budget = min(
            (int(blk.mixer.sparse_budget) for blk in self.blocks if isinstance(blk.mixer, QwenSparseAttentionMixer)),
            default=0,
        )
        self._reset_cuda_graphs()
        return True

    def _reset_cuda_graphs(self) -> None:
        """Safely release all captured `CUDAGraph` buffers outside stream capture and refresh the pool."""
        self._cg_graphs.clear()
        if hasattr(self, "_cg_dflash_caps"):
            self._cg_dflash_caps.clear()
        if hasattr(self, "_cg_tree_bufs"):
            self._cg_tree_bufs.clear()
        if hasattr(self, "_cg_ple_bufs"):
            self._cg_ple_bufs.clear()
        if hasattr(self, "_cg_engram_bufs"):
            self._cg_engram_bufs.clear()
        self._cg_skip_sig: tuple[int, int] | None = None
        if hasattr(self, "_cg_gdn_commit_graphs"):
            self._cg_gdn_commit_graphs.clear()
        if hasattr(self, "_cg_gdn_wy_commit_meta"):
            self._cg_gdn_wy_commit_meta["graphs"].clear()
            if HAS_TORCH and torch.cuda.is_available():
                self._cg_gdn_wy_commit_meta["pool"] = torch.cuda.graph_pool_handle()
        if hasattr(self, "_dflash_captured_layers"):
            self._dflash_captured_layers = []
        self._spec_verify_hidden = None
        for blk in getattr(self, "blocks", ()):
            if hasattr(blk.mixer, "set_tree_metadata"):
                blk.mixer.set_tree_metadata(None)
        gc.collect()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.synchronize()
            self._cg_pool = torch.cuda.graph_pool_handle()

    def _cg_key(self, m_bucket: int, is_spec: bool, draft_kind: int, greedy_only: bool) -> Any:
        if not greedy_only:
            return (m_bucket, is_spec, draft_kind)
        use_q1 = getattr(self, "_should_use_q1_shadow", lambda _m: False)(m_bucket)
        return (m_bucket, is_spec, draft_kind, "q1" if use_q1 else "full_argmax")

    def _capture_cuda_graph(
        self,
        m_tok: int,
        is_spec: bool,
        draft_kind: int = 0,
        *,
        greedy_only: bool = False,
    ) -> tuple[Any, Any, Any, Any]:
        assert HAS_TORCH and self.device is not None
        if greedy_only and getattr(self, "_should_use_q1_shadow", lambda _m: False)(m_tok):
            self._ensure_q1_shadow_lm_head()  # type: ignore[attr-defined]
        key = self._cg_key(m_tok, is_spec, draft_kind, greedy_only)
        saved_state = self.export_prefix_state(cursor_kv=True)  # type: ignore[attr-defined]
        saved_spec_hist_len = self._spec_hist_len
        saved_lfu_hist = (
            self._lfu_hist_gpu.clone() if getattr(self, "_lfu_hist_gpu", None) is not None else None  # type: ignore[attr-defined]
        )
        saved_lfu_pair = (
            self._lfu_pair_gpu.clone() if getattr(self, "_lfu_pair_gpu", None) is not None else None  # type: ignore[attr-defined]
        )
        dt = preferred_torch_dtype(self.device)
        in_h = torch.zeros((m_tok, self.hidden_dim), device=self.device, dtype=dt)

        # ExpertFlow l -> l+1 zero-training lookahead prefetch (`base_draft_kind == 0` = full verify only;
        # `base_draft_kind in {1 (RSS), 2 (BitPlane-Hi)}` runs 100% in HBM with zero PCIe traffic; bit 2 = QSA sparse).
        base_draft_kind = int(draft_kind) & 3
        use_pingpong_pf = (
            1 <= m_tok <= 12
            and (base_draft_kind == 0)
            and bool(self.blocks)
            and any(bool(getattr(b.moe, "use_cuda_uva_for_warm", False)) for b in self.blocks)
        )
        pingpong_pf = None
        eff_roofline_cap: int | None = None
        if use_pingpong_pf:
            pingpong_pf = getattr(self, "_cg_pingpong_pf", None)
            if pingpong_pf is None:
                from zeromoe.kernels.cuda_triton_moe import CudaPingPongColdPrefetcher

                b_cold = next(
                    (
                        b.moe
                        for b in self.blocks
                        if b.moe.cuda_bank is not None
                        and b.moe.cuda_bank.has_cold
                        and b.moe.cuda_bank.cold_s13 is not None
                    ),
                    None,
                )
                if b_cold is not None and b_cold.cuda_bank is not None:
                    max_cold = max(
                        int(b.moe.cuda_bank.cold_w13.shape[0])
                        for b in self.blocks
                        if b.moe.cuda_bank is not None and b.moe.cuda_bank.cold_w13 is not None
                    )
                    stage_cap = min(max_cold, max(48, b_cold.router.top_k * 3))
                    pingpong_pf = CudaPingPongColdPrefetcher(
                        self.device,
                        top_m=stage_cap,
                        max_cold=max_cold,
                        hidden_dim=b_cold.hidden_dim,
                        inter_dim=b_cold.inter_dim,
                        scale_dtype=b_cold.cuda_bank.cold_s13.dtype,
                    )
                    self._cg_pingpong_pf = pingpong_pf
            if pingpong_pf is not None:
                from zeromoe.roofline import compute_roofline_prefetch_cap

                eff_roofline_cap = compute_roofline_prefetch_cap(
                    self, m_tok, max_stage_cap=pingpong_pf.top_m
                )

        cap_ids = tuple(getattr(self, "_dflash_capture_ids", ()))
        cap_idx_pos = {lid: p for p, lid in enumerate(cap_ids)}
        cap_bufs = [torch.empty((m_tok, self.hidden_dim), device=self.device, dtype=dt) for _ in cap_ids]
        in_ple_emb = (
            torch.zeros((m_tok, self.q38_ple_layer.ple_dim), device=self.device, dtype=dt)
            if self.q38_ple_layer is not None
            else None
        )
        pinned_ple_cpu = (
            torch.zeros((m_tok, self.q38_ple_layer.ple_dim), dtype=dt).pin_memory()
            if self.q38_ple_layer is not None
            else None
        )
        in_engram_feat = (
            torch.zeros((m_tok, self.ple_layer.feat_dim), device=self.device, dtype=dt)
            if self.ple_layer is not None
            else None
        )
        pinned_engram_cpu = (
            torch.zeros((m_tok, self.ple_layer.feat_dim), dtype=dt).pin_memory()
            if self.ple_layer is not None
            else None
        )

        tree_bufs: dict[str, Any] | None = None
        if is_spec and (base_draft_kind in (0, 3)) and m_tok >= 2:
            # Single contiguous packed GPU buffer `[7 * m_tok]` + pinned CPU staging for 1-shot async H2D copy!
            packed_dev = torch.zeros((7 * m_tok,), device=self.device, dtype=torch.int32)
            t_parent = packed_dev[0:m_tok]
            t_depth = packed_dev[m_tok : 2 * m_tok]
            t_anc = packed_dev[2 * m_tok : 3 * m_tok]
            t_conv = packed_dev[3 * m_tok : 7 * m_tok].view(m_tok, 4)
            t_parent.copy_(torch.tensor([-1] + list(range(m_tok - 1)), dtype=torch.int32))
            t_depth.copy_(torch.arange(m_tok, dtype=torch.int32))
            t_anc.copy_(torch.tensor([(1 << (i + 1)) - 1 for i in range(m_tok)], dtype=torch.int32))
            t_conv.copy_(torch.tensor([[i - 3 + k for k in range(4)] for i in range(m_tok)], dtype=torch.int32))
            pinned_cpu = torch.zeros((7 * m_tok,), dtype=torch.int32).pin_memory()
            tree_bufs = {
                "packed_dev": packed_dev,
                "pinned_cpu": pinned_cpu,
                "parent_dev": t_parent,
                "depth_dev": t_depth,
                "anc_mask_dev": t_anc,
                "conv_src_dev": t_conv,
                "last_key": None,
            }
            for blk in self.blocks:
                if hasattr(blk.mixer, "set_tree_metadata"):
                    blk.mixer.set_tree_metadata(tree_bufs)

        def _body() -> tuple[Any, Any]:
            h_entry = (
                in_h + self.ple_layer.forward_from_feat_gpu(in_engram_feat)
                if (in_engram_feat is not None and self.ple_layer is not None)
                else in_h
            )
            if self.final_gr is not None:
                h4 = h_entry.unsqueeze(1).expand(m_tok, self.num_streams, self.hidden_dim).clone()  # type: ignore[attr-defined]
                n_blk = len(self.blocks)
                pf_armed = [False, False]
                p_dev = tree_bufs["parent_dev"] if tree_bufs is not None else None
                next_attn_read: tuple[Any, Any] | None = None
                for idx, blk in enumerate(self.blocks):
                    if in_ple_emb is not None and self.q38_ple_layer is not None and idx == self.q38_ple_layer_idx:  # type: ignore[attr-defined]
                        h4 = h4 + self.q38_ple_layer.forward_from_emb_gpu(
                            in_ple_emb, h4, is_spec=is_spec, parent_dev=p_dev
                        )
                        next_attn_read = None
                    h_mid, mlp_read = blk.forward_mixer_and_read_mlp(h4, precomputed_attn_read=next_attn_read)
                    next_attn_read = None
                    assert blk.mlp_gr is not None
                    moe_in, mlp_inj = mlp_read if mlp_read is not None else blk.mlp_gr.read(h_mid)
                    y_shared = None
                    if pingpong_pf is not None and (idx + 1) < n_blk:
                        nxt_blk = self.blocks[idx + 1]
                        nxt_bank = nxt_blk.moe.cuda_bank
                        if nxt_bank is not None and nxt_bank.has_cold:
                            if blk.moe.shared_expert is not None:
                                y_shared = blk.moe.shared_expert(moe_in)
                                h_pred = blk.mlp_gr.apply(h_mid, y_shared, mlp_inj)
                            else:
                                h_pred = h_mid
                            rin_nxt = nxt_blk.prepare_moe_router_input(h_pred)
                            k_pred = (
                                min(nxt_blk.moe.num_experts, max(24, nxt_blk.moe.router.top_k * 3))
                                if m_tok == 1
                                else min(nxt_blk.moe.num_experts, nxt_blk.moe.router.top_k + 4)
                            )
                            pred_nxt = nxt_blk.moe.router.predict_top_m(rin_nxt, top_m=k_pred)
                            nxt_p = (idx + 1) & 1
                            pingpong_pf.prefetch_batch(pred_nxt, nxt_bank, nxt_p, max_copy=eff_roofline_cap)
                            pf_armed[nxt_p] = True
                    cur_p = idx & 1
                    st_ov = pingpong_pf.wait_and_get(cur_p) if (pingpong_pf is not None and pf_armed[cur_p]) else None
                    pf_armed[cur_p] = False
                    can_fuse_nxt = _router_res._USE_FUSED_MHC and not (
                        in_ple_emb is not None
                        and self.q38_ple_layer is not None
                        and (idx + 1) == self.q38_ple_layer_idx  # type: ignore[attr-defined]
                    )
                    nxt_gr = (
                        (self.blocks[idx + 1].attn_gr if (idx + 1) < n_blk else self.final_gr)
                        if can_fuse_nxt
                        else None
                    )
                    if bool(getattr(blk, "skip_moe_in_draft", False)):
                        if blk.moe.shared_expert is None:
                            h4 = h_mid
                            next_attn_read = nxt_gr.read(h4) if nxt_gr is not None else None
                        else:
                            sh_out = y_shared if y_shared is not None else blk.moe.shared_expert(moe_in)
                            if nxt_gr is not None:
                                h4, nxt_mix, nxt_inj = blk.mlp_gr.apply_and_read_next(h_mid, sh_out, mlp_inj, nxt_gr)
                                next_attn_read = (nxt_mix, nxt_inj)
                            else:
                                h4 = blk.mlp_gr.apply(h_mid, sh_out, mlp_inj)
                    elif HAS_FUSED_TRITON and blk.moe.is_mode_a and m_tok <= 16 and mlp_inj is not None:
                        slot_out, sh_out, sh_gate = blk.moe.forward_slots(
                            moe_in,
                            stage_override=st_ov,
                            precomputed_shared_out=y_shared,
                            return_gate_logit=True,
                        )
                        eff_top_k = int(slot_out.shape[0]) // m_tok
                        if nxt_gr is not None and self.hidden_dim <= 4096:
                            h4, nxt_norm = triton_slot_sum_hc_apply_and_rmsnorm(
                                h_mid,
                                slot_out,
                                sh_out,
                                mlp_inj,
                                nxt_gr.hc_norm_w,
                                nxt_gr.eps,
                                top_k=eff_top_k,
                                shared_gate_logit=sh_gate,
                            )
                            next_attn_read = nxt_gr.read_from_normed(nxt_norm)
                        else:
                            h4 = triton_slot_sum_hc_apply(
                                h_mid,
                                slot_out,
                                sh_out,
                                mlp_inj,
                                top_k=eff_top_k,
                                shared_gate_logit=sh_gate,
                            )
                    else:
                        moe_out = blk.moe.forward(moe_in, stage_override=st_ov, precomputed_shared_out=y_shared)
                        if nxt_gr is not None:
                            h4, nxt_mix, nxt_inj = blk.mlp_gr.apply_and_read_next(h_mid, moe_out, mlp_inj, nxt_gr)
                            next_attn_read = (nxt_mix, nxt_inj)
                        else:
                            h4 = blk.mlp_gr.apply(h_mid, moe_out, mlp_inj)
                    if idx in cap_idx_pos:
                        if next_attn_read is not None:
                            cap_bufs[cap_idx_pos[idx]].copy_(next_attn_read[0])
                        elif (idx + 1) < n_blk and self.blocks[idx + 1].attn_gr is not None:
                            cap_bufs[cap_idx_pos[idx]].copy_(self.blocks[idx + 1].attn_gr.read(h4)[0])
                        else:
                            cap_bufs[cap_idx_pos[idx]].copy_(h4.mean(dim=1))
                mixed_final, _ = next_attn_read if next_attn_read is not None else self.final_gr.read(h4)
                logits = self.project_logits(mixed_final, already_normed=True, greedy_only=greedy_only)  # type: ignore[attr-defined]
                out_h = h4.reshape(m_tok, self.num_streams * self.hidden_dim)  # type: ignore[attr-defined]
                return logits, out_h

            h = h_entry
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
                                min(nxt_blk.moe.num_experts, max(24, nxt_blk.moe.router.top_k * 3))
                                if m_tok == 1
                                else min(nxt_blk.moe.num_experts, nxt_blk.moe.router.top_k + 4)
                            )
                            pred_nxt = nxt_blk.moe.router.predict_top_m(rin_nxt, top_m=k_pred)
                            nxt_p = (idx + 1) & 1
                            pingpong_pf.prefetch_batch(pred_nxt, nxt_bank, nxt_p, max_copy=eff_roofline_cap)
                            pf_armed[nxt_p] = True
                    cur_p = idx & 1
                    st_ov = pingpong_pf.wait_and_get(cur_p) if (pingpong_pf is not None and pf_armed[cur_p]) else None
                    pf_armed[cur_p] = False
                    if bool(getattr(blk, "skip_moe_in_draft", False)):
                        if blk.moe.shared_expert is None:
                            h = h_mid
                            if idx + 1 < n_blk:
                                nxt_norm = self.blocks[idx + 1].input_norm
                                assert nxt_norm is not None
                                normed_in = nxt_norm(h)
                            else:
                                assert self.final_norm is not None
                                normed_final = self.final_norm(h)
                        else:
                            moe_out = y_shared if y_shared is not None else blk.moe.shared_expert(moe_in)
                            if idx + 1 < n_blk:
                                nxt_norm = self.blocks[idx + 1].input_norm
                                assert nxt_norm is not None
                                h, normed_in = triton_residual_add_rmsnorm(
                                    h_mid, moe_out, nxt_norm.weight, nxt_norm.eps
                                )
                            else:
                                assert self.final_norm is not None
                                h, normed_final = triton_residual_add_rmsnorm(
                                    h_mid, moe_out, self.final_norm.weight, self.final_norm.eps
                                )
                    elif HAS_FUSED_TRITON and blk.moe.is_mode_a and m_tok <= 16:
                        slot_out, sh_out, sh_gate = blk.moe.forward_slots(
                            moe_in,
                            stage_override=st_ov,
                            precomputed_shared_out=y_shared,
                            return_gate_logit=True,
                        )
                        eff_top_k = int(slot_out.shape[0]) // m_tok
                        if idx + 1 < n_blk:
                            nxt_norm = self.blocks[idx + 1].input_norm
                            assert nxt_norm is not None
                            h, normed_in = triton_slot_sum_residual_add_rmsnorm(
                                h_mid,
                                slot_out,
                                sh_out,
                                nxt_norm.weight,
                                nxt_norm.eps,
                                top_k=eff_top_k,
                                shared_gate_logit=sh_gate,
                            )
                        else:
                            assert self.final_norm is not None
                            h, normed_final = triton_slot_sum_residual_add_rmsnorm(
                                h_mid,
                                slot_out,
                                sh_out,
                                self.final_norm.weight,
                                self.final_norm.eps,
                                top_k=eff_top_k,
                                shared_gate_logit=sh_gate,
                            )
                    else:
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
                logits = self.project_logits(normed_final, already_normed=True, greedy_only=greedy_only)  # type: ignore[attr-defined]
                out_h = normed_final if (self.mtp_weights is not None and self.mtp_weights.kind == "qwen3_next") else h
                return logits, out_h
            for idx, blk in enumerate(self.blocks):
                h_mid = blk.forward_mixer_stage(h)
                h = blk.forward_moe_stage(h_mid)
                if idx in cap_idx_pos:
                    cap_bufs[cap_idx_pos[idx]].copy_(h)
            assert self.final_norm is not None
            normed = self.final_norm(h)
            logits = self.project_logits(normed, already_normed=True, greedy_only=greedy_only)  # type: ignore[attr-defined]
            out_h = normed if (self.mtp_weights is not None and self.mtp_weights.kind == "qwen3_next") else h
            return logits, out_h

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                if is_spec:
                    for blk in self.blocks:
                        blk.moe.spec_verify_active = True
                        blk.mixer.begin_speculative()
                    if self.q38_ple_layer is not None:
                        self.q38_ple_layer.begin_speculative()
                _ = _body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        self.import_prefix_state(saved_state)  # type: ignore[attr-defined]

        if is_spec:
            for blk in self.blocks:
                blk.moe.spec_verify_active = True
                blk.mixer.begin_speculative()
            if self.q38_ple_layer is not None:
                self.q38_ple_layer.begin_speculative()

        gc.collect()
        torch.cuda.synchronize()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._cg_pool):
                out_logits, out_hidden = _body()
        finally:
            if gc_was_enabled:
                gc.enable()

        if tree_bufs is not None:
            for blk in self.blocks:
                if hasattr(blk.mixer, "set_tree_metadata"):
                    blk.mixer.set_tree_metadata(None)

        self.import_prefix_state(saved_state)  # type: ignore[attr-defined]
        self._spec_hist_len = saved_spec_hist_len
        if saved_lfu_hist is not None and getattr(self, "_lfu_hist_gpu", None) is not None:
            self._lfu_hist_gpu.copy_(saved_lfu_hist)  # type: ignore[attr-defined]
        if saved_lfu_pair is not None and getattr(self, "_lfu_pair_gpu", None) is not None:
            self._lfu_pair_gpu.copy_(saved_lfu_pair)  # type: ignore[attr-defined]
        if is_spec:
            for blk in self.blocks:
                blk.moe.spec_verify_active = True
                blk.mixer.begin_speculative()
            if self.q38_ple_layer is not None:
                self.q38_ple_layer.begin_speculative()

        entry = (g, in_h, out_logits, out_hidden)
        self._cg_graphs[key] = entry
        if not hasattr(self, "_cg_dflash_caps"):
            self._cg_dflash_caps: dict[Any, list[Any]] = {}
        self._cg_dflash_caps[key] = cap_bufs
        if not hasattr(self, "_cg_tree_bufs"):
            self._cg_tree_bufs: dict[Any, dict[str, Any]] = {}
        if tree_bufs is not None:
            self._cg_tree_bufs[key] = tree_bufs
        if not hasattr(self, "_cg_ple_bufs"):
            self._cg_ple_bufs: dict[Any, tuple[Any, Any]] = {}
        if in_ple_emb is not None and pinned_ple_cpu is not None:
            self._cg_ple_bufs[key] = (in_ple_emb, pinned_ple_cpu)
        if not hasattr(self, "_cg_engram_bufs"):
            self._cg_engram_bufs: dict[Any, tuple[Any, Any]] = {}
        if in_engram_feat is not None and pinned_engram_cpu is not None:
            self._cg_engram_bufs[key] = (in_engram_feat, pinned_engram_cpu)
        return entry

    def _try_replay_cuda_graph(
        self,
        ids_list: list[int],
        tree_plan: Any | None = None,
        *,
        greedy_only: bool = False,
    ) -> tuple[Any, Any] | None:
        tokens_dev = getattr(tree_plan, "tokens_dev", None) if tree_plan is not None else None
        m_tok = int(tokens_dev.shape[0]) if (not ids_list and tokens_dev is not None) else len(ids_list)
        cur_seq = self.seq_len()  # type: ignore[attr-defined]
        qsa_b = int(getattr(self, "_cg_qsa_budget", 0) or 0)
        eff_max_seq = self._cg_max_seq_len
        if not (self._cg_enabled and 1 <= m_tok <= self._cg_max_spec_m and (cur_seq + m_tok) <= eff_max_seq):
            return None
        is_spec = self._spec_hist_len is not None
        if (not is_spec) and m_tok > 1:
            return None
        if getattr(self, "_cold_cache_enabled", False) and hasattr(self, "poll_ready_cold_promotions"):
            self.poll_ready_cold_promotions()  # type: ignore[attr-defined]
        is_rss = bool(self.blocks and self.blocks[0].moe.router.draft_mask is not None)
        is_bp_hi = bool(
            self.blocks
            and self.blocks[0].moe.cuda_bank is not None
            and self.blocks[0].moe.cuda_bank.skip_lo_plane
        )
        skip_mask = 0
        for idx_b, b in enumerate(self.blocks):
            if bool(getattr(b, "skip_moe_in_draft", False)):
                skip_mask |= 1 << idx_b
        base_kind = 1 if is_rss else (2 if is_bp_hi else 0)
        if skip_mask != 0:
            base_draft_kind = 3
            skip_sig = (base_kind, skip_mask)
            if getattr(self, "_cg_skip_sig", None) != skip_sig:
                for tbl_attr in ("_cg_graphs", "_cg_dflash_caps", "_cg_tree_bufs", "_cg_ple_bufs", "_cg_engram_bufs"):
                    tbl = getattr(self, tbl_attr, None)
                    if isinstance(tbl, dict):
                        for k_old in [k for k in tbl if len(k) >= 3 and (int(k[2]) & 3) == 3]:
                            del tbl[k_old]
                self._cg_skip_sig = skip_sig
        else:
            base_draft_kind = base_kind
        if is_spec and base_draft_kind == 0 and m_tok > 1:
            m_bucket = next(
                (b for b in (2, 3, 4, 5, 6, 8, 12) if b >= m_tok and b <= self._cg_max_spec_m),
                m_tok,
            )
            if (cur_seq + m_bucket) > eff_max_seq:
                m_bucket = m_tok
        else:
            m_bucket = m_tok
        is_qsa_sparse = qsa_b > 0 and (cur_seq + m_bucket) > qsa_b
        draft_kind = base_draft_kind | (4 if is_qsa_sparse else 0)
        key = self._cg_key(m_bucket, is_spec, draft_kind, greedy_only)
        entry = self._cg_graphs.get(key)
        if entry is None:
            entry = (
                self._capture_cuda_graph(m_bucket, is_spec, draft_kind, greedy_only=True)
                if greedy_only
                else self._capture_cuda_graph(m_bucket, is_spec, draft_kind)
            )
        g, in_h, out_logits, out_hidden = entry
        tree_bufs = getattr(self, "_cg_tree_bufs", {}).get(key)
        if tree_bufs is not None:
            packed_src = getattr(tree_plan, "packed_tree_dev", None) if tree_plan is not None else None
            if packed_src is not None and int(packed_src.numel()) == 7 * m_bucket:
                tree_bufs["packed_dev"].copy_(packed_src)
                tree_bufs["last_key"] = ("dev", id(tree_plan))
            elif packed_src is not None and int(packed_src.numel()) == 7 * m_tok and m_tok < m_bucket:
                dst_p = tree_bufs["packed_dev"]
                dst_p[0:m_tok].copy_(packed_src[0:m_tok])
                dst_p[m_bucket : m_bucket + m_tok].copy_(packed_src[m_tok : 2 * m_tok])
                dst_p[2 * m_bucket : 2 * m_bucket + m_tok].copy_(packed_src[2 * m_tok : 3 * m_tok])
                dst_conv = dst_p[3 * m_bucket : 7 * m_bucket].view(m_bucket, 4)
                dst_conv[:m_tok].copy_(packed_src[3 * m_tok : 7 * m_tok].view(m_tok, 4))
                for ni in range(m_tok, m_bucket):
                    dst_p[ni] = 0
                    dst_p[m_bucket + ni] = 1
                    dst_p[2 * m_bucket + ni] = 1 | (1 << ni)
                    dst_conv[ni, 0] = -2
                    dst_conv[ni, 1] = -1
                    dst_conv[ni, 2] = 0
                    dst_conv[ni, 3] = ni
                tree_bufs["last_key"] = ("dev", id(tree_plan))
            else:
                if tree_plan is not None:
                    if hasattr(tree_plan, "materialize_from_device"):
                        tree_plan.materialize_from_device()
                    p_list = list(tree_plan.parent_idx)
                    d_list = list(tree_plan.depth)
                    a_list = list(tree_plan.anc_mask)
                    c_list = [list(r) for r in tree_plan.conv_src]
                    while len(p_list) < m_bucket:
                        ni = len(p_list)
                        p_list.append(0)
                        d_list.append(1)
                        a_list.append(1 | (1 << ni))
                        c_list.append([-2, -1, 0, ni])
                else:
                    p_list = [-1] + list(range(m_bucket - 1))
                    d_list = list(range(m_bucket))
                    a_list = [(1 << (i + 1)) - 1 for i in range(m_bucket)]
                    c_list = [[i - 3 + k for k in range(4)] for i in range(m_bucket)]
                topo_sig = tuple(p_list)
                if tree_bufs.get("last_key") != topo_sig:
                    cpu_buf = tree_bufs["pinned_cpu"]
                    flat = p_list + d_list + a_list + [v for row in c_list for v in row]
                    cpu_buf.copy_(torch.tensor(flat, dtype=torch.int32))
                    tree_bufs["packed_dev"].copy_(cpu_buf, non_blocking=True)
                    tree_bufs["last_key"] = topo_sig

        ple_pair = getattr(self, "_cg_ple_bufs", {}).get(key)
        use_dev_emb = tokens_dev is not None and self.ple_layer is None and self.q38_ple_layer is None
        if use_dev_emb:
            if int(tokens_dev.shape[0]) == m_bucket:
                run_dev = tokens_dev
            else:
                run_dev = torch.cat([tokens_dev, tokens_dev[-1:].expand(m_bucket - m_tok)], dim=0)
            h_in = self.lookup_token_embeddings_from_dev(run_dev)  # type: ignore[attr-defined]
            in_h.copy_(h_in)
        else:
            if not ids_list and tree_plan is not None and hasattr(tree_plan, "materialize_from_device"):
                tree_plan.materialize_from_device()
                ids_list = list(tree_plan.tokens)
            run_ids = ids_list if m_bucket == m_tok else (ids_list + [ids_list[-1]] * (m_bucket - m_tok))
            if ple_pair is not None and self.q38_ple_layer is not None:
                in_ple_emb, pinned_ple_cpu = ple_pair
                ple_np = self.q38_ple_layer.gather_embeddings_cpu(run_ids, tree_plan=tree_plan)
                pinned_ple_cpu.copy_(torch.from_numpy(ple_np).to(dtype=pinned_ple_cpu.dtype))
                in_ple_emb.copy_(pinned_ple_cpu, non_blocking=True)
            engram_pair = getattr(self, "_cg_engram_bufs", {}).get(key)
            if engram_pair is not None and self.ple_layer is not None:
                in_engram_feat, pinned_engram_cpu = engram_pair
                ctx_before = list(self._token_history[-2:])  # type: ignore[attr-defined]
                self._token_history.extend(run_ids)  # type: ignore[attr-defined]
                engram_np = self.ple_layer.gather_features_cpu(ctx_before, run_ids, tree_plan=tree_plan)
                pinned_engram_cpu.copy_(torch.from_numpy(engram_np).to(dtype=pinned_engram_cpu.dtype))
                in_engram_feat.copy_(pinned_engram_cpu, non_blocking=True)
                h_in = self.lookup_token_embeddings(run_ids)  # type: ignore[attr-defined]
            else:
                h_in = self.embed_tokens(run_ids)  # type: ignore[attr-defined]
            in_h.copy_(h_in)
        g.replay()
        if greedy_only and len(key) == 4 and key[3] == "q1" and getattr(self, "q1_shadow_lm_head", None) is not None:
            self.q1_shadow_lm_head.calls += 1  # type: ignore[attr-defined]
        for blk in self.blocks:
            if hasattr(blk.mixer, "_pos"):
                blk.mixer._pos += m_bucket
            elif hasattr(blk.mixer, "_kv_len"):
                blk.mixer._kv_len += m_bucket
                if hasattr(blk.mixer, "_pooled_blocks_valid") and hasattr(blk.mixer, "block_size"):
                    blk.mixer._pooled_blocks_valid = blk.mixer._kv_len // blk.mixer.block_size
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
