"""Composable OOP `HybridMoEModel` Trunk (`Mode A` Pure Device & `Mode B` Cold NVMe SSD)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zeromoe.blocks import (
    FourStreamGatedResidual,
    GatedDeltaNetMixer,
    HyperConnectionResidual,
    PLEEngramLayer,
    Qwen38PLELayer,
    RMSNorm,
    SequenceMixer,
    SharedExpertFFN,
    StandardGQAMixer,
    TieredMoELayer,
)
from zeromoe.blocks.linear_norm import MLXDenseLinear, TorchDenseLinear, preferred_torch_dtype
from zeromoe.checkpoints import PrepackedInt4Weight, PrepackedInt8Weight, ZMoeManifest
from zeromoe.hw_profile import TierAllocationPlan
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.cold_prefetch import ColdPrefetchMixin
from zeromoe.models.cuda_graph import CUDAGraphDecodeMixin
from zeromoe.models.specs import ModelAdapterSpec
from zeromoe.runtime.expert_pool import TIER_SSD_SENTINEL, TieredExpertPool

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch


@dataclass
class NativeMTPWeights:
    """Checkpoint-bundled or HTTP-Range-grafted Native MTP head weights (`Qwen3.6`, `Qwen3.8`, `Qwen4`, `MiMo`)."""

    kind: str  # "legacy_concat" | "qwen3_next" | "qwen38_4stream"
    norm_h_w: np.ndarray
    norm_emb_w: np.ndarray
    fc_w: Any = None
    fc_emb_w: Any = None
    fc_hid_w: Any = None
    mtp_block: HybridMoEBlock | None = None
    final_norm: RMSNorm | None = None
    final_gr: FourStreamGatedResidual | None = None
    post_norm: RMSNorm | None = None
    ffn: SharedExpertFFN | None = None
    mtp_pool: TieredExpertPool | None = None


class HybridMoEBlock:
    """Composable decoder block supporting standard 1-stream (`RMSNorm`) & 4-stream (`FourStreamGatedResidual`)."""

    def __init__(
        self,
        *,
        layer_idx: int,
        mixer: SequenceMixer,
        moe: TieredMoELayer,
        input_norm: RMSNorm | None = None,
        post_attn_norm: RMSNorm | None = None,
        attn_res: HyperConnectionResidual | None = None,
        moe_res: HyperConnectionResidual | None = None,
        attn_gr: FourStreamGatedResidual | None = None,
        mlp_gr: FourStreamGatedResidual | None = None,
    ) -> None:
        self.layer_idx = layer_idx
        self.input_norm = input_norm
        self.mixer = mixer
        self.post_attn_norm = post_attn_norm
        self.moe = moe
        self.attn_res = attn_res or HyperConnectionResidual()
        self.moe_res = moe_res or HyperConnectionResidual()
        self.attn_gr = attn_gr
        self.mlp_gr = mlp_gr
        self.skip_moe_in_draft: bool = False

    def forward_mixer_stage(self, h: Any, *, precomputed_read: tuple[Any, Any] | None = None) -> Any:
        if self.attn_gr is not None:
            mixed, inj = precomputed_read if precomputed_read is not None else self.attn_gr.read(h)
            m_out = self.mixer.forward(mixed)
            return self.attn_gr.apply(h, m_out, inj)
        assert self.input_norm is not None
        m_out = self.mixer.forward(self.input_norm(h))
        return self.attn_res.apply(h, m_out)

    def forward_mixer_and_read_mlp(
        self, h: Any, *, precomputed_attn_read: tuple[Any, Any] | None = None
    ) -> tuple[Any, tuple[Any, Any] | None]:
        """Run mixer stage and fuse `attn_gr.apply + mlp_gr.read` in 1 `mHC` pass when 4-stream HC is active."""
        if self.attn_gr is not None and self.mlp_gr is not None:
            mixed, inj = precomputed_attn_read if precomputed_attn_read is not None else self.attn_gr.read(h)
            m_out = self.mixer.forward(mixed)
            h_mid, mlp_mixed, mlp_inj = self.attn_gr.apply_and_read_next(h, m_out, inj, self.mlp_gr)
            return h_mid, (mlp_mixed, mlp_inj)
        return self.forward_mixer_stage(h, precomputed_read=precomputed_attn_read), None

    def prepare_moe_router_input(self, h_mid: Any) -> Any:
        if self.mlp_gr is not None:
            mixed, _ = self.mlp_gr.read(h_mid)
            return mixed
        assert self.post_attn_norm is not None
        return self.post_attn_norm(h_mid)

    def forward_moe_stage(
        self,
        h_mid: Any,
        *,
        next_pred_ids_dev: Any | None = None,
        next_layer_idx: int | None = None,
        precomputed_shared_out: Any | None = None,
        precomputed_read: tuple[Any, Any] | None = None,
    ) -> Any:
        if self.skip_moe_in_draft:
            if self.moe.shared_expert is None:
                return h_mid
            if self.mlp_gr is not None:
                mixed, inj = precomputed_read if precomputed_read is not None else self.mlp_gr.read(h_mid)
                sh_out = precomputed_shared_out if precomputed_shared_out is not None else self.moe.shared_expert(mixed)
                return self.mlp_gr.apply(h_mid, sh_out, inj)
            assert self.post_attn_norm is not None
            moe_in = precomputed_read[0] if precomputed_read is not None else self.post_attn_norm(h_mid)
            sh_out = precomputed_shared_out if precomputed_shared_out is not None else self.moe.shared_expert(moe_in)
            return self.moe_res.apply(h_mid, sh_out)
        if self.mlp_gr is not None:
            mixed, inj = precomputed_read if precomputed_read is not None else self.mlp_gr.read(h_mid)
            moe_out = self.moe.forward(
                mixed,
                next_pred_ids_dev=next_pred_ids_dev,
                next_layer_idx=next_layer_idx,
                precomputed_shared_out=precomputed_shared_out,
            )
            return self.mlp_gr.apply(h_mid, moe_out, inj)
        assert self.post_attn_norm is not None
        moe_in = precomputed_read[0] if precomputed_read is not None else self.post_attn_norm(h_mid)
        moe_out = self.moe.forward(
            moe_in,
            next_pred_ids_dev=next_pred_ids_dev,
            next_layer_idx=next_layer_idx,
            precomputed_shared_out=precomputed_shared_out,
        )
        return self.moe_res.apply(h_mid, moe_out)


class HybridMoEModel(ColdPrefetchMixin, CUDAGraphDecodeMixin):
    """Universal standalone MoE execution engine supporting `Qwen4`, `Qwen3.8`, `Qwen3.6`, `Qwen3`, `MiMo`, `OLMoE`."""

    def __init__(
        self,
        *,
        spec: ModelAdapterSpec,
        manifest: ZMoeManifest,
        budget_plan: TierAllocationPlan,
        pool: TieredExpertPool,
        embed_w: Any,
        final_norm: RMSNorm | None,
        lm_head_w: Any,
        blocks: list[HybridMoEBlock],
        final_gr: FourStreamGatedResidual | None = None,
        ple_layer: PLEEngramLayer | None = None,
        q38_ple_layer: Qwen38PLELayer | None = None,
        q38_ple_layer_idx: int = -1,
        mtp_weights: NativeMTPWeights | None = None,
        backend: str = "mlx",
        device: Any = None,
        use_q1_shadow: bool = True,
    ) -> None:
        self.spec = spec
        self.manifest = manifest
        self.budget_plan = budget_plan
        self.pool = pool
        self.blocks = blocks
        self.final_norm = final_norm
        self.final_gr = final_gr
        self.num_streams = final_gr.num_streams if final_gr is not None else 1
        self.ple_layer = ple_layer
        self.q38_ple_layer = q38_ple_layer
        self.q38_ple_layer_idx = int(q38_ple_layer_idx)
        self.mtp_weights = mtp_weights
        self.backend = backend
        self.device = device
        self.vocab_size, self.hidden_dim = embed_w.shape

        self._embed_q4: tuple[Any, Any, Any] | None = None
        self._embed_q8: tuple[Any, Any, Any] | None = None
        self._embed_q8_u32: bool = False
        self._embed_shifts_th: Any = None
        if backend == "mlx":
            self._torch_dtype = None
            if isinstance(embed_w, PrepackedInt4Weight):
                eq = mx.array(embed_w.qweight)
                es = mx.array(embed_w.scales)
                eb = mx.array(embed_w.biases)
                mx.eval(eq, es, eb)
                self._embed_q4 = (eq, es, eb)
                self.embed_w = None
            elif isinstance(embed_w, PrepackedInt8Weight):
                out_d, in_d = embed_w.shape
                if in_d >= 64 and (in_d % 32 == 0) and out_d >= 64:
                    eq = mx.array(np.ascontiguousarray(embed_w.qweight_i8).view(np.uint32))
                    self._embed_q8_u32 = True
                else:
                    eq = mx.array(embed_w.qweight_i8)
                    self._embed_q8_u32 = False
                es = mx.array(embed_w.scales)
                eb = mx.array(embed_w.biases)
                mx.eval(eq, es, eb)
                self._embed_q8 = (eq, es, eb)
                self.embed_w = None
            else:
                self.embed_w = mx.array(embed_w.astype(np.float16))
            if lm_head_w is embed_w and self._embed_q4 is not None:
                self.lm_head_lin: Any = MLXDenseLinear(prepacked=self._embed_q4)
            elif lm_head_w is embed_w and self._embed_q8 is not None and self._embed_q8_u32:
                self.lm_head_lin = MLXDenseLinear(prepacked=self._embed_q8, group_size=32, bits=8)
            else:
                self.lm_head_lin = MLXDenseLinear(lm_head_w)
            self.lm_head_wt = self.lm_head_lin
            self._embed_on_cpu = False
        else:
            dt = preferred_torch_dtype(device)
            self._torch_dtype = dt
            if isinstance(embed_w, PrepackedInt4Weight):
                self._embed_on_cpu = False
                eq = torch.as_tensor(embed_w.qweight.view(np.int32), device=device, dtype=torch.int32).contiguous()
                es = torch.as_tensor(embed_w.scales, device=device, dtype=torch.float16).contiguous()
                eb = torch.as_tensor(embed_w.biases, device=device, dtype=torch.float16).contiguous()
                self._embed_q4 = (eq, es, eb)
                self._embed_shifts_th = (torch.arange(8, device=device, dtype=torch.int32) * 4).view(1, 1, 8)
                self.embed_w = None
            elif isinstance(embed_w, PrepackedInt8Weight):
                self._embed_on_cpu = False
                eq = torch.as_tensor(embed_w.qweight_i8, device=device, dtype=torch.uint8).contiguous()
                es = torch.as_tensor(embed_w.scales, device=device, dtype=torch.float16).contiguous()
                eb = torch.as_tensor(embed_w.biases, device=device, dtype=torch.float16).contiguous()
                self._embed_q8 = (eq, es, eb)
                self.embed_w = None
            else:
                self._embed_on_cpu = (embed_w.shape[0] * embed_w.shape[1] * 2) > 1_000_000_000
                emb_dev = "cpu" if self._embed_on_cpu else device
                self.embed_w = torch.as_tensor(embed_w, device=emb_dev, dtype=dt)
            if lm_head_w is embed_w and self._embed_q4 is not None and str(device).startswith("cuda"):
                self.lm_head_lin = TorchDenseLinear(prepacked=self._embed_q4, device=device)
            elif lm_head_w is embed_w and self._embed_q8 is not None:
                self.lm_head_lin = TorchDenseLinear(prepacked_i8=self._embed_q8, device=device)
            else:
                self.lm_head_lin = TorchDenseLinear(lm_head_w, device=device)
        self.lm_head_wt = self.lm_head_lin

        self.use_q1_shadow: bool = bool(use_q1_shadow)
        self.q1_shadow_max_m: int = 1 if backend == "mlx" else 4
        self.q1_shadow_bound_sigma: float | None = 6.0
        self.q1_shadow_lm_head: Any = None
        self._token_history: list[int] = []
        self._spec_hist_len: int | None = None
        self._spec_verify_tokens: list[int] | None = None
        self._spec_verify_hidden: Any = None
        self._spec_last_bucket_m: int = 0
        self._mtp_pending_hidden: Any = None
        self._mtp_observer: Any = None
        self._dflash_observer: Any = None
        self._dflash_capture_ids: tuple[int, ...] = ()
        self._dflash_captured_layers: list[Any] = []
        self._cg_enabled: bool = False
        self._cg_max_seq_len: int = 0
        self._cg_max_spec_m: int = 12
        self._cg_pool: Any = None
        self._cg_graphs: dict[tuple[int, bool, bool], tuple[Any, Any, Any, Any]] = {}
        self._cold_cache_enabled: bool = False
        self._cold_cache_cap: int = 0
        self._cold_prefetch_stream: Any = None
        self._rss_trace_gpu: Any = None
        self._cold_cache_map_cpu: list[Any] = []
        self._cold_cache_owner: list[list[int]] = []
        self._cold_cache_tick: list[list[int]] = []
        self._cold_cache_step: int = 0
        self._cold_cache_win_start: int = 0
        self._cold_class_lru: Any = None
        self._cold_pending_promotions: list[tuple[Any, dict[int, list[tuple[int, int]]]]] = []
        self._cold_pending_lslots: list[dict[int, int]] = []
        self._cold_pending_cslots: list[set[int]] = []
        self._cold_win_lslots: list[set[int]] = []
        self._cuda_event_factory: Any = None
        self._rebalance_interval: int = 256
        self._mlx_decode_lfu_step: int = 0
        self._lfu_hist_gpu: Any = None
        self._lfu_pair_gpu: Any = None
        self._lfu_ones_gpu: Any = None
        if (
            backend == "torch"
            and HAS_TORCH
            and self.blocks
            and 0 < self.pool.hot_cap < self.pool.num_experts
            and (not self.is_nested_4bit)
        ):
            n_layers = len(self.blocks)
            n_exp = int(self.pool.num_experts)
            top_k = int(self.blocks[0].moe.router.top_k)
            self._lfu_hist_gpu = torch.zeros((n_layers, n_exp), device=device, dtype=torch.int32)
            self._lfu_pair_gpu = torch.full((n_layers, 2, top_k), -1, device=device, dtype=torch.int32)
            self._lfu_ones_gpu = torch.ones((16 * top_k,), device=device, dtype=torch.int32)
            for l_i, blk in enumerate(self.blocks):
                blk.moe.router.lfu_hist_dst = self._lfu_hist_gpu[l_i]
                blk.moe.router.lfu_pair_dst = self._lfu_pair_gpu[l_i]
                blk.moe.router.lfu_ones_src = self._lfu_ones_gpu

    def attach_mtp_observer(self, runner: Any) -> None:
        """Attach `NativeMTPRunner` so verified `(hidden_p, token_{p+1})` pairs keep MTP KV state synchronized."""
        self._mtp_observer = runner

    def attach_dflash_observer(self, runner: Any) -> None:
        """Attach `DFlashRunner` so `HybridStateCache` radix snapshots preserve DFlash context KV."""
        self._dflash_observer = runner

    def set_expert_budget(self, budget: int, *, resident_bonus: float = 0.25) -> None:
        """Enable/disable zero-sync `[lossy]` top-`budget` expert cap (`0` = exact verify) with residency bonus."""
        b = max(0, int(budget))
        for blk in self.blocks:
            blk.moe.expert_budget = b
            blk.moe.resident_bonus = float(resident_bonus)
        if self._cg_enabled and self._cg_graphs:
            self._reset_cuda_graphs()

    def set_deterministic(self, enabled: bool = True) -> None:
        """Enable/disable bit-exact batch-invariant deterministic mode across Dense, MoE, GDN, and Attention."""
        det = bool(enabled)
        changed = bool(getattr(self, "_deterministic", False)) != det
        self._deterministic = det
        try:
            from zeromoe.blocks.linear_norm import set_mlx_dense_deterministic

            if set_mlx_dense_deterministic(det):
                changed = True
        except ImportError:
            pass
        try:
            from zeromoe.kernels.apple_metal_moe import set_metal_allow_simdmat

            if set_metal_allow_simdmat(not det):
                changed = True
        except ImportError:
            pass
        try:
            from zeromoe.kernels.cuda_dense_int4 import set_dense_deterministic_fp32

            if set_dense_deterministic_fp32(det):
                changed = True
        except ImportError:
            pass
        try:
            from zeromoe.kernels.cuda_triton_moe import set_moe_deterministic_fp32

            if set_moe_deterministic_fp32(det):
                changed = True
        except ImportError:
            pass
        all_blocks = list(self.blocks)
        if self.mtp_weights is not None and self.mtp_weights.mtp_block is not None:
            all_blocks.append(self.mtp_weights.mtp_block)
        for blk in all_blocks:
            runner = getattr(blk.moe, "cuda_runner", None)
            if runner is not None and bool(getattr(runner, "deterministic", False)) != det:
                runner.deterministic = det
                changed = True
            if isinstance(blk.mixer, GatedDeltaNetMixer):
                if blk.mixer.set_use_tree_wy(not det):
                    changed = True
            elif isinstance(blk.mixer, StandardGQAMixer):
                if bool(getattr(blk.mixer, "force_single_split", False)) != det:
                    blk.mixer.force_single_split = det
                    changed = True
        if changed and self._cg_enabled and self._cg_graphs:
            self._reset_cuda_graphs()

    def set_dflash_capture_layers(self, layer_ids: tuple[int, ...] | list[int]) -> None:
        """Configure zero-copy target hidden-state capture for `DFlashRunner`."""
        new_ids = tuple(int(i) for i in layer_ids)
        if new_ids != self._dflash_capture_ids:
            self._dflash_capture_ids = new_ids
            self._dflash_captured_layers = []
            if self._cg_enabled and self._cg_graphs:
                self._reset_cuda_graphs()

    def resident_masks(self, *, include_warm: bool | None = None) -> list[Any]:
        """Per-layer bool masks `[E]` of experts readable without a slow bus (PCIe UVA or NVMe)."""
        masks: list[Any] = []
        for idx, blk in enumerate(self.blocks):
            tmap = self.pool.tier_map[idx]
            warm_res = include_warm
            if warm_res is None:
                warm_res = not (self.backend == "torch" and bool(getattr(blk.moe, "use_cuda_uva_for_warm", False)))
            res = tmap >= 0
            if warm_res:
                res = res | ((tmap <= -2) & (tmap != TIER_SSD_SENTINEL))
            if self.backend == "mlx":
                masks.append(mx.array(res))
            else:
                masks.append(torch.as_tensor(res, device=self.device, dtype=torch.bool))
        return masks

    def set_draft_resident(
        self,
        masks: list[Any] | None,
        mode: str = "drop",
        *,
        skip_moe_layers: set[int] | None = None,
    ) -> None:
        """Enable/disable Resident-Subnet Self-Speculation routing (and optional RIVET layer skipping)."""
        for i, blk in enumerate(self.blocks):
            blk.moe.router.draft_mask = None if masks is None else masks[i]
            blk.moe.router.draft_mode = mode
            blk.skip_moe_in_draft = bool(masks is not None and skip_moe_layers is not None and i in skip_moe_layers)

    @property
    def is_nested_4bit(self) -> bool:
        """Return True when `Profile N` (`Nested 2+2 Exact-4bit`) is active on this model."""
        return self.pool.policy == "nested-4bit" and not self.pool.manifest.hi_only and self.pool.warm_cap > 0

    def set_draft_bitplane_hi(
        self,
        enabled: bool,
        *,
        skip_moe_layers: set[int] | None = None,
    ) -> None:
        """Toggle O(1) pure-HBM `Hi-2.5b` self-speculation mode (`0` PCIe reads, `0` dropped experts) on `Profile N`."""
        skip = bool(enabled)
        for i, blk in enumerate(self.blocks):
            if blk.moe.cuda_bank is not None and blk.moe.cuda_bank.has_nested_lo:
                blk.moe.cuda_bank.skip_lo_plane = skip
            if blk.moe.metal_bank is not None and blk.moe.metal_bank.has_nested_lo:
                blk.moe.metal_bank.skip_lo_plane = skip
            blk.skip_moe_in_draft = bool(skip and skip_moe_layers is not None and i in skip_moe_layers)

    def set_dynamic_top_lo_k(self, top_lo_k: int | None) -> None:
        """Configure PagedMoE (`arXiv:2611.03173`) dynamic `lo`-plane loading for top-`J` router-weighted experts."""
        val = None if top_lo_k is None else max(0, int(top_lo_k))
        changed = getattr(self.pool, "top_lo_k", None) != val
        self.pool.top_lo_k = val
        for blk in self.blocks:
            if blk.moe.cuda_bank is not None:
                if blk.moe.cuda_bank.top_lo_k != val:
                    changed = True
                blk.moe.cuda_bank.top_lo_k = val
            if blk.moe.metal_bank is not None:
                if blk.moe.metal_bank.top_lo_k != val:
                    changed = True
                blk.moe.metal_bank.top_lo_k = val
        if changed and self._cg_enabled and self._cg_graphs:
            self._reset_cuda_graphs()

    def set_router_record(self, enabled: bool) -> list[list[Any]]:
        """Start/stop tracing exact top-k ids per layer; returns the per-layer trace lists."""
        traces: list[list[Any]] = []
        for blk in self.blocks:
            blk.moe.router.record = [] if enabled else None
            traces.append(blk.moe.router.record if enabled else [])
        return traces

    @property
    def is_mode_a(self) -> bool:
        return all(b.moe.is_mode_a for b in self.blocks)

    def seq_len(self) -> int:
        return self.blocks[0].mixer.seq_len() if self.blocks else 0

    def reset_cache(self) -> None:
        self._token_history.clear()
        self._spec_hist_len = None
        self._spec_verify_tokens = None
        self._spec_verify_hidden = None
        self._mtp_pending_hidden = None
        for b in self.blocks:
            b.moe.spec_verify_active = False
            b.mixer.reset_state()
        if self.q38_ple_layer is not None:
            self.q38_ple_layer.reset_state()
        if self._mtp_observer is not None:
            self._mtp_observer.reset_state()
        if self._dflash_observer is not None:
            self._dflash_observer.reset_state()

    def begin_speculative(self, save_base_state: bool = True) -> None:
        """Arm zero-replay ring-buffer / cursor rollback across all `L` hybrid sequence mixers & PLE."""
        self._spec_hist_len = len(self._token_history)
        self._spec_verify_tokens = None
        self._spec_verify_hidden = None
        for b in self.blocks:
            b.moe.spec_verify_active = True
            if hasattr(b.mixer, "_cg_wy_u") or hasattr(b.mixer, "_cg_ring_state"):
                b.mixer.begin_speculative(save_base_state=save_base_state)
            else:
                b.mixer.begin_speculative()
        if self.q38_ple_layer is not None:
            self.q38_ple_layer.begin_speculative()

    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        """Commit `n_accepted` of `total_verified` tokens in O(1) across all `L` layers (`0` replay!)."""
        if self._spec_hist_len is not None:
            keep = self._spec_hist_len + n_accepted
            del self._token_history[keep:]
            self._spec_hist_len = None
        eff_total = max(total_verified, self._spec_last_bucket_m)
        self._spec_last_bucket_m = 0
        for b in self.blocks:
            b.moe.spec_verify_active = False
            b.mixer.commit_speculative(n_accepted, eff_total)
        if self.q38_ple_layer is not None:
            self.q38_ple_layer.commit_speculative(n_accepted, eff_total)
        if (
            self._mtp_observer is not None
            and n_accepted > 0
            and self._spec_verify_tokens is not None
            and self._spec_verify_hidden is not None
        ):
            acc_toks = self._spec_verify_tokens[:n_accepted]
            acc_hid = self._spec_verify_hidden[:n_accepted]
            self._advance_mtp_verified(acc_toks, acc_hid)
        self._spec_verify_tokens = None
        self._spec_verify_hidden = None

    def commit_speculative_tree(self, accepted_path: list[int], total_verified: int) -> None:
        """O(1) lossless commit along a winning speculative tree path `[0, c_1, ..., win_node]`."""
        n_accepted = len(accepted_path)
        if self._spec_hist_len is not None:
            base = self._spec_hist_len
            del self._token_history[base:]
            if self._spec_verify_tokens is not None:
                self._token_history.extend(self._spec_verify_tokens[p] for p in accepted_path)
            self._spec_hist_len = None
        eff_total = max(total_verified, self._spec_last_bucket_m)
        self._spec_last_bucket_m = 0
        # Fast 1-launch CUDAGraph batch TreeWY commit for all 30 GDN layers (`0` 390 MB `_cg_ring_state`!)
        use_gdn_cg_commit = (
            self.backend == "torch"
            and HAS_TORCH
            and self._cg_enabled
            and n_accepted > 0
            and eff_total <= self._cg_max_spec_m
        )
        gdn_cg_done = False
        if use_gdn_cg_commit:
            from zeromoe.kernels.cuda_gdn_scan import triton_gdn_wy_commit

            win_slot = int(accepted_path[-1]) + 1
            gdn_mixers = [
                b.mixer
                for b in self.blocks
                if isinstance(b.mixer, GatedDeltaNetMixer)
                and b.mixer._cg_ring_cap > 0
                and b.mixer._cg_wy_u is not None
                and not b.mixer._ring_states
                and b.mixer._wy_pending is None
            ]
            if gdn_mixers and win_slot <= gdn_mixers[0]._cg_ring_cap and n_accepted <= gdn_mixers[0]._cg_ring_cap:
                max_c = int(gdn_mixers[0]._cg_ring_cap)
                if (
                    not hasattr(self, "_cg_gdn_wy_commit_meta")
                    or int(self._cg_gdn_wy_commit_meta["path_dev"].shape[0]) < max_c
                ):
                    self._cg_gdn_wy_commit_meta: dict[str, Any] = {
                        "path_dev": torch.zeros((max_c,), device=self.device, dtype=torch.int32),
                        "win_dev": torch.zeros((1,), device=self.device, dtype=torch.int64),
                        "path_cpu": torch.zeros((max_c,), dtype=torch.int32).pin_memory(),
                        "win_cpu": torch.zeros((1,), dtype=torch.int64).pin_memory(),
                        "pool": torch.cuda.graph_pool_handle(),
                        "graphs": {},
                    }
                c_meta = self._cg_gdn_wy_commit_meta
                if "pool" not in c_meta:
                    c_meta["pool"] = torch.cuda.graph_pool_handle()
                c_meta["path_cpu"][:n_accepted].copy_(torch.tensor(accepted_path, dtype=torch.int32))
                c_meta["win_cpu"][0] = win_slot
                c_meta["path_dev"][:n_accepted].copy_(c_meta["path_cpu"][:n_accepted], non_blocking=True)
                c_meta["win_dev"].copy_(c_meta["win_cpu"], non_blocking=True)

                cg_com = c_meta["graphs"].get(n_accepted)
                if cg_com is None:
                    saved_st = [gm._state.clone() for gm in gdn_mixers]
                    saved_cb = [gm._conv_buf.clone() for gm in gdn_mixers]
                    p_dev = c_meta["path_dev"]
                    w_dev = c_meta["win_dev"]

                    def _wy_commit_body() -> None:
                        for gm in gdn_mixers:
                            triton_gdn_wy_commit(
                                gm._state, gm._cg_wy_u, gm._cg_wy_k, gm._cg_wy_alpha, p_dev, n_accepted
                            )
                            gm._conv_buf.copy_(gm._cg_ring_conv.index_select(0, w_dev).squeeze(0))

                    s_com = torch.cuda.Stream(device=self.device)
                    s_com.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(s_com):
                        for _ in range(2):
                            _wy_commit_body()
                    torch.cuda.current_stream(self.device).wait_stream(s_com)
                    for gm, st_b, cb_b in zip(gdn_mixers, saved_st, saved_cb, strict=True):
                        gm._state.copy_(st_b)
                        gm._conv_buf.copy_(cb_b)
                    torch.cuda.synchronize()
                    cg_com = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg_com, pool=c_meta["pool"]):
                        _wy_commit_body()
                    for gm, st_b, cb_b in zip(gdn_mixers, saved_st, saved_cb, strict=True):
                        gm._state.copy_(st_b)
                        gm._conv_buf.copy_(cb_b)
                    c_meta["graphs"][n_accepted] = cg_com
                cg_com.replay()
                for gm in gdn_mixers:
                    gm._pos = gm._cg_spec_base_pos + n_accepted
                    gm._spec_active = False
                gdn_cg_done = True

        shared_kv_idx = None
        if (
            self.backend == "torch"
            and HAS_TORCH
            and n_accepted > 0
            and accepted_path != list(range(n_accepted))
            and self.blocks
        ):
            for b in self.blocks:
                st_l = getattr(b.mixer, "_spec_start_len", None)
                if st_l is not None:
                    shared_kv_idx = torch.tensor(
                        [st_l + int(p) for p in accepted_path], device=self.device, dtype=torch.int64
                    )
                    break
        for b in self.blocks:
            b.moe.spec_verify_active = False
            if gdn_cg_done and isinstance(b.mixer, GatedDeltaNetMixer):
                continue
            if hasattr(b.mixer, "commit_speculative_tree"):
                if shared_kv_idx is not None and isinstance(b.mixer, StandardGQAMixer):
                    b.mixer.commit_speculative_tree(accepted_path, eff_total, shared_idx_th=shared_kv_idx)
                else:
                    b.mixer.commit_speculative_tree(accepted_path, eff_total)
            else:
                b.mixer.commit_speculative(n_accepted, eff_total)
        if self.q38_ple_layer is not None:
            self.q38_ple_layer.commit_speculative_tree(accepted_path, eff_total)
        if (
            self._mtp_observer is not None
            and n_accepted > 0
            and self._spec_verify_tokens is not None
            and self._spec_verify_hidden is not None
        ):
            acc_toks = [self._spec_verify_tokens[p] for p in accepted_path]
            if self.backend == "mlx":
                acc_hid = self._spec_verify_hidden[mx.array(accepted_path, dtype=mx.int32)]
            else:
                idx_t = torch.tensor(accepted_path, device=self._spec_verify_hidden.device, dtype=torch.int64)
                acc_hid = self._spec_verify_hidden.index_select(0, idx_t)
            self._advance_mtp_verified(acc_toks, acc_hid)
        self._spec_verify_tokens = None
        self._spec_verify_hidden = None

    def _advance_mtp_verified(self, committed_tokens: list[int], committed_hidden: Any) -> None:
        if self._mtp_observer is None or not committed_tokens:
            return
        n_c = len(committed_tokens)
        if self._mtp_pending_hidden is not None and n_c > 1:
            if self.backend == "mlx":
                h_batch = mx.concatenate([self._mtp_pending_hidden, committed_hidden[: n_c - 1]], axis=0)
            else:
                h_batch = torch.cat([self._mtp_pending_hidden, committed_hidden[: n_c - 1]], dim=0)
            self._mtp_observer.ingest_verified_pairs(h_batch, committed_tokens[:n_c])
        elif self._mtp_pending_hidden is not None:
            self._mtp_observer.ingest_verified_pairs(self._mtp_pending_hidden, [committed_tokens[0]])
        elif n_c > 1:
            self._mtp_observer.ingest_verified_pairs(committed_hidden[: n_c - 1], committed_tokens[1:n_c])
        if self.backend == "mlx":
            self._mtp_pending_hidden = committed_hidden[n_c - 1 : n_c]
        else:
            self._mtp_pending_hidden = committed_hidden[n_c - 1 : n_c].clone()

    def export_prefix_state(self, cursor_kv: bool = False) -> Any:
        """Snapshot hybrid state (`cursor_kv=True` stores O(1) KV cursors for both GQA & QSA without buffer cloning)."""
        ple_st = self.q38_ple_layer.export_state() if self.q38_ple_layer is not None else None
        mtp_st = self._mtp_observer.export_state() if self._mtp_observer is not None else None
        df_st = self._dflash_observer.export_state() if self._dflash_observer is not None else None
        pend = (
            (self._mtp_pending_hidden if self.backend == "mlx" else self._mtp_pending_hidden.clone())
            if self._mtp_pending_hidden is not None
            else None
        )
        layer_states = []
        for b in self.blocks:
            if cursor_kv and isinstance(b.mixer, StandardGQAMixer):
                layer_states.append(b.mixer.export_state(cursor_only=True))
            else:
                layer_states.append(b.mixer.export_state())
        return (list(self._token_history), layer_states, ple_st, mtp_st, pend, df_st)

    def import_prefix_state(self, state: Any) -> None:
        if len(state) == 2:
            hist, layer_states = state
            ple_st = mtp_st = pend = df_st = None
        elif len(state) == 5:
            hist, layer_states, ple_st, mtp_st, pend = state
            df_st = None
        else:
            hist, layer_states, ple_st, mtp_st, pend, df_st = state
        self._token_history = list(hist)
        self._spec_hist_len = None
        self._spec_verify_tokens = None
        self._spec_verify_hidden = None
        for b, st in zip(self.blocks, layer_states, strict=True):
            b.moe.spec_verify_active = False
            b.mixer.import_state(st)
        if self.q38_ple_layer is not None and ple_st is not None:
            self.q38_ple_layer.import_state(ple_st)
        if self._mtp_observer is not None and mtp_st is not None:
            self._mtp_observer.import_state(mtp_st)
        if self._dflash_observer is not None and df_st is not None:
            self._dflash_observer.import_state(df_st)
        self._mtp_pending_hidden = (pend if self.backend == "mlx" else pend.clone()) if pend is not None else None

    def lookup_token_embeddings_from_dev(self, ids_dev: Any) -> Any:
        """Pure GPU/device embedding lookup `[M, H]` from a device int tensor (0 CPU syncs)."""
        idx = ids_dev.to(dtype=torch.int64)
        if self._embed_q4 is not None:
            eq, es, eb = self._embed_q4
            rq = eq.index_select(0, idx)
            rs = es.index_select(0, idx).to(torch.float32)
            rb = eb.index_select(0, idx).to(torch.float32)
            qu = ((rq.unsqueeze(-1) >> self._embed_shifts_th) & 0xF).reshape(
                int(idx.shape[0]), self.hidden_dim // 64, 64
            )
            w = rb.unsqueeze(-1) + rs.unsqueeze(-1) * qu.to(torch.float32)
            return w.reshape(int(idx.shape[0]), self.hidden_dim).to(self._torch_dtype)
        if self._embed_on_cpu:
            return self.embed_w.index_select(0, idx.to("cpu")).to(self.device)
        return self.embed_w.index_select(0, idx)

    def lookup_token_embeddings(self, ids_list: list[int]) -> Any:
        """Pure embedding lookup `[M, H]` without mutating `_token_history` (used by target trunk & NativeMTP)."""
        if self.backend == "mlx":
            idx_mx = mx.array(ids_list, dtype=mx.int32)
            if self._embed_q4 is not None:
                eq, es, eb = self._embed_q4
                return mx.dequantize(eq[idx_mx], es[idx_mx], eb[idx_mx], group_size=64, bits=4).astype(mx.float16)
            if self._embed_q8 is not None:
                eq, es, eb = self._embed_q8
                if self._embed_q8_u32:
                    return mx.dequantize(eq[idx_mx], es[idx_mx], eb[idx_mx], group_size=32, bits=8).astype(mx.float16)
                q_g = eq[idx_mx].reshape(len(ids_list), self.hidden_dim // 32, 32).astype(mx.float16)
                w = eb[idx_mx][:, :, None] + es[idx_mx][:, :, None] * q_g
                return w.reshape(len(ids_list), self.hidden_dim)
            return self.embed_w[idx_mx]

        if self._embed_q4 is not None:
            eq, es, eb = self._embed_q4
            idx = torch.tensor(ids_list, device=self.device, dtype=torch.int64)
            rq = eq.index_select(0, idx)
            rs = es.index_select(0, idx).to(torch.float32)
            rb = eb.index_select(0, idx).to(torch.float32)
            qu = ((rq.unsqueeze(-1) >> self._embed_shifts_th) & 0xF).reshape(len(ids_list), self.hidden_dim // 64, 64)
            w = rb.unsqueeze(-1) + rs.unsqueeze(-1) * qu.to(torch.float32)
            return w.reshape(len(ids_list), self.hidden_dim).to(self._torch_dtype)
        if self._embed_q8 is not None:
            eq, es, eb = self._embed_q8
            idx = torch.tensor(ids_list, device=self.device, dtype=torch.int64)
            rq = eq.index_select(0, idx).reshape(len(ids_list), self.hidden_dim // 32, 32).to(torch.float32)
            rs = es.index_select(0, idx).to(torch.float32)
            rb = eb.index_select(0, idx).to(torch.float32)
            w = rb.unsqueeze(-1) + rs.unsqueeze(-1) * rq
            return w.reshape(len(ids_list), self.hidden_dim).to(self._torch_dtype)
        if self._embed_on_cpu:
            idx = torch.tensor(ids_list, device="cpu", dtype=torch.int64)
            return self.embed_w.index_select(0, idx).to(self.device)
        idx = torch.tensor(ids_list, device=self.device, dtype=torch.int64)
        return self.embed_w.index_select(0, idx)

    def embed_tokens(self, token_ids: list[int] | np.ndarray) -> Any:
        ids_list = [int(t) for t in token_ids]
        self._token_history.extend(ids_list)
        h = self.lookup_token_embeddings(ids_list)
        if self.ple_layer is not None:
            h = h + self.ple_layer.forward(self._token_history, len(ids_list))
        return h

    def _should_use_q1_shadow(self, m_tok: int, subset_wt: Any | None = None) -> bool:
        return (
            self.use_q1_shadow
            and not bool(getattr(self, "_deterministic", False))
            and subset_wt is None
            and self.vocab_size >= 65536
            and (self.hidden_dim % 128) == 0
            and 1 <= int(m_tok) <= int(self.q1_shadow_max_m)
        )

    def _ensure_q1_shadow_lm_head(self) -> Any:
        if self.q1_shadow_lm_head is None:
            from zeromoe.kernels.q1_shadow_lm_head import Q1ShadowLmHead

            self.q1_shadow_lm_head = Q1ShadowLmHead.from_dense_linear(
                self.lm_head_lin,
                backend=self.backend,
                device=self.device,
                bound_sigma=self.q1_shadow_bound_sigma,
            )
        return self.q1_shadow_lm_head

    def project_logits(
        self,
        hidden: Any,
        *,
        subset_wt: Any | None = None,
        already_normed: bool = False,
        greedy_only: bool = False,
    ) -> Any:
        if already_normed:
            normed = hidden
        elif self.final_gr is not None:
            s_len = int(hidden.shape[0])
            h4 = hidden.reshape(s_len, self.num_streams, self.hidden_dim)
            normed, _ = self.final_gr.read(h4)
        else:
            assert self.final_norm is not None
            normed = self.final_norm(hidden)

        if greedy_only:
            m_tok = int(normed.reshape(-1, self.hidden_dim).shape[0])
            if self._should_use_q1_shadow(m_tok, subset_wt=subset_wt):
                shadow = self._ensure_q1_shadow_lm_head()
                return shadow.argmax_certified(normed, exact_int4_head=self.lm_head_lin)

            wt = self.lm_head_wt if subset_wt is None else subset_wt
            if callable(wt):
                logits = wt(normed)
            elif self.backend == "mlx":
                logits = mx.matmul(normed, wt)
            else:
                logits = normed @ wt
            if self.backend == "mlx":
                return mx.argmax(logits, axis=-1).astype(mx.int64)
            return torch.argmax(logits, dim=-1)

        wt = self.lm_head_wt if subset_wt is None else subset_wt
        if callable(wt):
            return wt(normed)
        if self.backend == "mlx":
            return mx.matmul(normed, wt)
        return normed @ wt

    def project_greedy_tokens(
        self,
        hidden: Any,
        *,
        subset_wt: Any | None = None,
        already_normed: bool = False,
    ) -> Any:
        """Return certified exact greedy token IDs (`[M]`), using `Q1ShadowLmHead` for large vocab (`>= 65536`)."""
        return self.project_logits(hidden, subset_wt=subset_wt, already_normed=already_normed, greedy_only=True)

    def forward_with_hidden(
        self,
        token_ids: list[int] | np.ndarray,
        *,
        enable_nvme_lookahead: bool = True,
        last_logits_only: bool = False,
        tree_plan: Any | None = None,
        greedy_only: bool = False,
    ) -> tuple[Any, Any]:
        """Run full `L`-layer forward pass returning `(logits [M, V] or greedy_ids [M], mtp_state_hidden)`."""
        ids_list = [int(t) for t in token_ids]
        cg_res = self._try_replay_cuda_graph(ids_list, tree_plan=tree_plan, greedy_only=greedy_only)
        if cg_res is not None:
            return cg_res
        if self._cold_cache_enabled:
            self.poll_ready_cold_promotions()
        if not ids_list and tree_plan is not None and hasattr(tree_plan, "materialize_from_device"):
            tree_plan.materialize_from_device()
            ids_list = [int(t) for t in tree_plan.tokens]

        h_emb = self.embed_tokens(ids_list)
        s_len = len(ids_list)
        if self.final_gr is not None:
            if self.backend == "mlx":
                h: Any = mx.broadcast_to(h_emb[:, None, :], (s_len, self.num_streams, self.hidden_dim))
            else:
                h = h_emb.unsqueeze(1).expand(s_len, self.num_streams, self.hidden_dim).clone()
        else:
            h = h_emb

        use_direct_pf = getattr(self.pool, "use_direct_arena", False) and self.pool.direct_prefetcher is not None
        use_lookahead = (
            enable_nvme_lookahead
            and (not self.is_mode_a)
            and (s_len <= 16)
            and (use_direct_pf or self.pool.async_prefetcher is not None or not self.pool.nocache_ssd)
        )
        n_layers = len(self.blocks)
        stager = None
        if self.backend == "torch" and s_len > 16 and self.is_mode_a and self.blocks:
            runner = getattr(self.blocks[0].moe, "cuda_runner", None)
            stager = getattr(runner, "stager", None)
            if stager is not None:
                stager.reset()
                stager.prefetch(self.blocks[0].moe.cuda_bank)

        eager_tree_meta: dict[str, Any] | None = None
        if tree_plan is not None and (not tree_plan.is_linear) and s_len >= 2:
            eager_tree_meta = {
                "parent_list": list(tree_plan.parent_idx),
                "depth_list": list(tree_plan.depth),
                "anc_mask_list": list(tree_plan.anc_mask),
                "conv_src_list": [list(r) for r in tree_plan.conv_src],
            }
            if self.backend == "torch" and HAS_TORCH and str(self.device).startswith("cuda"):
                eager_tree_meta["parent_dev"] = torch.tensor(
                    tree_plan.parent_idx, device=self.device, dtype=torch.int32
                )
                eager_tree_meta["depth_dev"] = torch.tensor(tree_plan.depth, device=self.device, dtype=torch.int32)
                eager_tree_meta["anc_mask_dev"] = torch.tensor(
                    tree_plan.anc_mask, device=self.device, dtype=torch.int32
                )
                eager_tree_meta["conv_src_dev"] = torch.tensor(
                    tree_plan.conv_src, device=self.device, dtype=torch.int32
                )
            for blk in self.blocks:
                if hasattr(blk.mixer, "set_tree_metadata"):
                    blk.mixer.set_tree_metadata(eager_tree_meta)

        cap_ids = self._dflash_capture_ids
        cap_set = set(cap_ids) if cap_ids else None
        cap_map: dict[int, Any] = {}
        try:
            next_attn_read: tuple[Any, Any] | None = None
            for idx, blk in enumerate(self.blocks):
                if stager is not None and (idx + 1) < n_layers:
                    stager.prefetch(self.blocks[idx + 1].moe.cuda_bank)
                if self.q38_ple_layer is not None and idx == self.q38_ple_layer_idx:
                    h = h + self.q38_ple_layer.forward(ids_list, h, tree_plan=tree_plan)
                    next_attn_read = None
                h_mid, pre_read = blk.forward_mixer_and_read_mlp(h, precomputed_attn_read=next_attn_read)
                next_attn_read = None
                next_pred_dev = None
                next_l = None
                pre_shared = None
                if use_lookahead and (idx + 1) < n_layers:
                    nxt = self.blocks[idx + 1]
                    # ExpertFlow `+ y_shared` lookahead boost (zero duplicate SharedExpert compute!)
                    if blk.moe.shared_expert is not None:
                        if blk.mlp_gr is not None:
                            m_in, m_inj = pre_read if pre_read is not None else blk.mlp_gr.read(h_mid)
                            pre_read = (m_in, m_inj)
                            pre_shared = blk.moe.shared_expert(m_in)
                            h_pred = blk.mlp_gr.apply(h_mid, pre_shared, m_inj)
                        else:
                            assert blk.post_attn_norm is not None
                            m_in = blk.post_attn_norm(h_mid)
                            pre_read = (m_in, None)
                            pre_shared = blk.moe.shared_expert(m_in)
                            h_pred = blk.moe_res.apply(h_mid, pre_shared)
                    else:
                        h_pred = h_mid
                    rin_nxt = nxt.prepare_moe_router_input(h_pred)
                    if use_direct_pf:
                        # Prefetch top-12 highest-weight uncached SSD misses across all M tokens behind Layer l GPU MoE
                        next_pred_dev = nxt.moe.router.predict_top_m(rin_nxt, top_m=12)
                    else:
                        next_pred_dev, _ = nxt.moe.router(rin_nxt)
                    next_l = idx + 1
                can_fuse_nxt_hc = (
                    blk.mlp_gr is not None
                    and (not blk.skip_moe_in_draft)
                    and not (self.q38_ple_layer is not None and (idx + 1) == self.q38_ple_layer_idx)
                )
                nxt_gr = (
                    (self.blocks[idx + 1].attn_gr if (idx + 1) < n_layers else self.final_gr)
                    if can_fuse_nxt_hc
                    else None
                )
                if nxt_gr is not None and blk.mlp_gr is not None:
                    m_in, m_inj = pre_read if pre_read is not None else blk.mlp_gr.read(h_mid)
                    moe_out = blk.moe.forward(
                        m_in,
                        next_pred_ids_dev=next_pred_dev,
                        next_layer_idx=next_l,
                        precomputed_shared_out=pre_shared,
                    )
                    h, nxt_mix, nxt_inj = blk.mlp_gr.apply_and_read_next(h_mid, moe_out, m_inj, nxt_gr)
                    next_attn_read = (nxt_mix, nxt_inj)
                else:
                    h = blk.forward_moe_stage(
                        h_mid,
                        next_pred_ids_dev=next_pred_dev,
                        next_layer_idx=next_l,
                        precomputed_shared_out=pre_shared,
                        precomputed_read=pre_read,
                    )
                if cap_set is not None and idx in cap_set:
                    if self.final_gr is not None:
                        if next_attn_read is not None:
                            cap_map[idx] = next_attn_read[0]
                        elif (idx + 1) < n_layers and self.blocks[idx + 1].attn_gr is not None:
                            cap_map[idx] = self.blocks[idx + 1].attn_gr.read(h)[0]
                        else:
                            cap_map[idx] = mx.mean(h, axis=1) if self.backend == "mlx" else h.mean(dim=1)
                    else:
                        cap_map[idx] = h
        finally:
            if eager_tree_meta is not None:
                for blk in self.blocks:
                    if hasattr(blk.mixer, "set_tree_metadata"):
                        blk.mixer.set_tree_metadata(None)
        self._dflash_captured_layers = [cap_map[i] for i in cap_ids if i in cap_map] if cap_ids else []

        if self.final_gr is not None:
            mixed_final, _ = next_attn_read if next_attn_read is not None else self.final_gr.read(h)
            logits = self.project_logits(
                mixed_final[-1:] if last_logits_only else mixed_final,
                already_normed=True,
                greedy_only=greedy_only,
            )
            out_hidden = h.reshape(s_len, self.num_streams * self.hidden_dim)
        else:
            assert self.final_norm is not None
            normed = self.final_norm(h)
            logits = self.project_logits(
                normed[-1:] if last_logits_only else normed,
                already_normed=True,
                greedy_only=greedy_only,
            )
            out_hidden = normed if (self.mtp_weights is not None and self.mtp_weights.kind == "qwen3_next") else h

        if self._spec_hist_len is not None:
            self._spec_verify_tokens = ids_list
            self._spec_verify_hidden = out_hidden
        elif self._mtp_observer is not None:
            self._advance_mtp_verified(ids_list, out_hidden)

        if (
            self.backend == "mlx"
            and s_len <= 16
            and self._spec_hist_len is None
            and 0 < self.pool.hot_cap < self.pool.num_experts
            and (not self.is_nested_4bit)
        ):
            self._mlx_decode_lfu_step += 1
            stride = max(1, int(self._rebalance_interval) // 16)
            if (self._mlx_decode_lfu_step % stride) == 0:
                self._harvest_mlx_sampled_lfu(weight=stride)

        self.pool.step_lfu_decay()
        return logits, out_hidden

    def forward_prefill_chunked_ram_offload(
        self,
        token_ids: list[int] | np.ndarray,
        layer_group: int = 4,
        *,
        sub_chunk_size: int = 256,
        last_logits_only: bool = False,
        _stage_hook: Any | None = None,
    ) -> tuple[Any, Any]:
        """Layer-group (`G=4`) RAM-offload prefill: stages each layer once across all prompt sub-chunks."""
        ids_list = [int(t) for t in token_ids]
        s_len = len(ids_list)
        if s_len == 0:
            raise ValueError("token_ids must be non-empty")
        if self._cold_cache_enabled:
            self.poll_ready_cold_promotions()

        chunk_sz = max(1, int(sub_chunk_size))
        id_chunks = [ids_list[i : i + chunk_sz] for i in range(0, s_len, chunk_sz)]
        num_chunks = len(id_chunks)

        h_chunks: list[Any] = []
        for c_ids in id_chunks:
            h_emb = self.embed_tokens(c_ids)
            c_len = len(c_ids)
            if self.final_gr is not None:
                if self.backend == "mlx":
                    hc: Any = mx.broadcast_to(h_emb[:, None, :], (c_len, self.num_streams, self.hidden_dim))
                else:
                    hc = h_emb.unsqueeze(1).expand(c_len, self.num_streams, self.hidden_dim).clone()
            else:
                hc = h_emb
            h_chunks.append(hc)

        n_layers = len(self.blocks)
        stager = None
        if self.backend == "torch" and s_len > 16 and self.is_mode_a and self.blocks:
            runner = getattr(self.blocks[0].moe, "cuda_runner", None)
            stager = getattr(runner, "stager", None)
            if stager is not None:
                stager.reset()
                stager.prefetch(self.blocks[0].moe.cuda_bank)

        cap_ids = self._dflash_capture_ids
        cap_set = set(cap_ids) if cap_ids else None
        cap_chunks: dict[int, list[Any]] = {lid: [] for lid in cap_ids}
        next_attn_reads: list[tuple[Any, Any] | None] = [None] * num_chunks
        g_size = max(1, int(layer_group))

        for g_start in range(0, n_layers, g_size):
            g_end = min(n_layers, g_start + g_size)
            for idx in range(g_start, g_end):
                blk = self.blocks[idx]
                if stager is not None and (idx + 1) < n_layers:
                    stager.prefetch(self.blocks[idx + 1].moe.cuda_bank)
                if _stage_hook is not None:
                    _stage_hook(idx)
                can_fuse_nxt_hc = (
                    blk.mlp_gr is not None
                    and (not blk.skip_moe_in_draft)
                    and not (self.q38_ple_layer is not None and (idx + 1) == self.q38_ple_layer_idx)
                )
                nxt_gr = (
                    (self.blocks[idx + 1].attn_gr if (idx + 1) < n_layers else self.final_gr)
                    if can_fuse_nxt_hc
                    else None
                )
                is_q38_layer = self.q38_ple_layer is not None and idx == self.q38_ple_layer_idx
                for c_idx in range(num_chunks):
                    h_c = h_chunks[c_idx]
                    if is_q38_layer:
                        assert self.q38_ple_layer is not None
                        h_c = h_c + self.q38_ple_layer.forward(id_chunks[c_idx], h_c)
                        next_attn_reads[c_idx] = None
                    h_mid, pre_read = blk.forward_mixer_and_read_mlp(
                        h_c, precomputed_attn_read=next_attn_reads[c_idx]
                    )
                    next_attn_reads[c_idx] = None
                    if nxt_gr is not None and blk.mlp_gr is not None:
                        m_in, m_inj = pre_read if pre_read is not None else blk.mlp_gr.read(h_mid)
                        moe_out = blk.moe.forward(m_in)
                        h_c, nxt_mix, nxt_inj = blk.mlp_gr.apply_and_read_next(h_mid, moe_out, m_inj, nxt_gr)
                        next_attn_reads[c_idx] = (nxt_mix, nxt_inj)
                    else:
                        h_c = blk.forward_moe_stage(h_mid, precomputed_read=pre_read)
                    h_chunks[c_idx] = h_c
                    if cap_set is not None and idx in cap_set:
                        if self.final_gr is not None:
                            if next_attn_reads[c_idx] is not None:
                                cap_chunks[idx].append(next_attn_reads[c_idx][0])
                            elif (idx + 1) < n_layers and self.blocks[idx + 1].attn_gr is not None:
                                cap_chunks[idx].append(self.blocks[idx + 1].attn_gr.read(h_c)[0])
                            else:
                                mean_c = mx.mean(h_c, axis=1) if self.backend == "mlx" else h_c.mean(dim=1)
                                cap_chunks[idx].append(mean_c)
                        else:
                            cap_chunks[idx].append(h_c)

        if cap_ids:
            if self.backend == "mlx":
                self._dflash_captured_layers = [mx.concatenate(cap_chunks[i], axis=0) for i in cap_ids if cap_chunks[i]]
            else:
                self._dflash_captured_layers = [torch.cat(cap_chunks[i], dim=0) for i in cap_ids if cap_chunks[i]]
        else:
            self._dflash_captured_layers = []

        h_all = mx.concatenate(h_chunks, axis=0) if self.backend == "mlx" else torch.cat(h_chunks, dim=0)
        if self.final_gr is not None:
            if all(r is not None for r in next_attn_reads):
                mixed_list = [r[0] for r in next_attn_reads if r is not None]
                mixed_all = (
                    mx.concatenate(mixed_list, axis=0)
                    if self.backend == "mlx"
                    else torch.cat(mixed_list, dim=0)
                )
            else:
                mixed_all, _ = self.final_gr.read(h_all)
            logits = self.project_logits(mixed_all[-1:] if last_logits_only else mixed_all, already_normed=True)
            out_hidden = h_all.reshape(s_len, self.num_streams * self.hidden_dim)
        else:
            assert self.final_norm is not None
            normed = self.final_norm(h_all)
            logits = self.project_logits(normed[-1:] if last_logits_only else normed, already_normed=True)
            out_hidden = normed if (self.mtp_weights is not None and self.mtp_weights.kind == "qwen3_next") else h_all

        if self._spec_hist_len is not None:
            self._spec_verify_tokens = ids_list
            self._spec_verify_hidden = out_hidden
        elif self._mtp_observer is not None:
            self._advance_mtp_verified(ids_list, out_hidden)

        self.pool.step_lfu_decay()
        return logits, out_hidden

    def forward(self, token_ids: list[int] | np.ndarray) -> Any:
        logits, _ = self.forward_with_hidden(token_ids)
        return logits

    def warm_session_experts(
        self,
        *,
        min_hits: int = 1,
        max_swaps: int | None = None,
        keep_cpu_copy: bool = False,
    ) -> int:
        """Promote session-hot `Tier 2 SSD` experts into `Tier 1 Warm-2bit` RAM/UVA across all layers."""
        if self.backend == "mlx" and HAS_MLX and getattr(self.pool, "use_direct_arena", False):
            mx.synchronize()
        keep_copy = keep_cpu_copy or (self.pool.hot_cap > 0)
        total_swaps = 0
        for idx, blk in enumerate(self.blocks):
            swapped = self.pool.promote_session_lfu_to_warm(
                idx,
                min_hits=min_hits,
                max_swaps=max_swaps,
                keep_cpu_copy=keep_copy,
            )
            if swapped:
                blk.moe.apply_warm_slot_updates(swapped)
                total_swaps += len(swapped)
        return total_swaps

    def _flush_torch_lfu_accumulators(self) -> None:
        """Flush static `CUDAGraph`-safe `_lfu_hist_gpu` & `_lfu_pair_gpu` accumulators into `self.pool.lfu`."""
        if self._lfu_hist_gpu is None:
            return
        hist_np = self._lfu_hist_gpu.detach().cpu().numpy()
        pair_np = (
            self._lfu_pair_gpu.detach().cpu().numpy()
            if self._lfu_pair_gpu is not None
            else np.full((len(self.blocks), 2, 1), -1, dtype=np.int32)
        )
        try:
            if not np.any(hist_np > 0):
                return
            n_l = min(len(self.blocks), int(hist_np.shape[0]))
            self.pool._lfu_np[:n_l] += hist_np[:n_l].astype(np.uint32)
            for l_idx in range(n_l):
                row_h = hist_np[l_idx]
                if not np.any(row_h > 0):
                    continue
                prev_eids = [int(x) for x in pair_np[l_idx, 0] if int(x) >= 0]
                cur_eids = [int(x) for x in pair_np[l_idx, 1] if int(x) >= 0]
                self.pool.lfu.ingest_histogram_and_pair(
                    l_idx,
                    row_h.astype(np.uint32).tolist(),
                    prev_eids,
                    cur_eids,
                )
        finally:
            self._lfu_hist_gpu.zero_()
            if self._lfu_pair_gpu is not None:
                self._lfu_pair_gpu.fill_(-1)

    def _harvest_mlx_sampled_lfu(self, weight: int = 1) -> None:
        """Harvest lazy sampled MLX `topk_ids` once every `max(1, interval // 16)` decode steps (`0` sync on 15/16)."""
        if not (self.backend == "mlx" and HAS_MLX):
            return
        to_eval: list[Any] = []
        per_layer: list[tuple[int, Any, Any]] = []
        for l_idx, blk in enumerate(self.blocks):
            cur_ids = getattr(blk.moe, "_last_mlx_topk_ids", None)
            prev_ids = getattr(blk.moe, "_prev_mlx_topk_ids", None)
            blk.moe._last_mlx_topk_ids = None
            blk.moe._prev_mlx_topk_ids = None
            if cur_ids is not None:
                to_eval.append(cur_ids)
                if prev_ids is not None:
                    to_eval.append(prev_ids)
                per_layer.append((l_idx, prev_ids, cur_ids))
        if not per_layer:
            return
        mx.eval(*to_eval)
        w = max(1, int(weight))
        n_exp = self.pool.num_experts
        for l_idx, prev_ids, cur_ids in per_layer:
            cur_np = np.asarray(cur_ids, dtype=np.int32).reshape(-1)
            valid = cur_np[(cur_np >= 0) & (cur_np < n_exp)]
            if valid.size == 0:
                continue
            hist = (np.bincount(valid, minlength=n_exp) * w).astype(np.uint32)
            self.pool._lfu_np[l_idx] += hist
            prev_list = (
                np.asarray(prev_ids, dtype=np.int32).reshape(-1).tolist() if prev_ids is not None else []
            )
            cur_list = valid[: min(8, valid.size)].tolist()
            self.pool.lfu.ingest_histogram_and_pair(l_idx, hist.tolist(), prev_list, cur_list)

    def rebalance_hot_experts(self, hysteresis: int = 2, max_swaps: int | None = None) -> int:
        """Promote newly hot experts across all layers into `Tier 0 4-bit` by fetching `experts_lo.bin`."""
        if self.backend == "mlx" and HAS_MLX and getattr(self.pool, "use_direct_arena", False):
            mx.synchronize()
        total_swaps = 0
        synced_cuda = False
        is_cuda_dev = (
            self.backend == "torch"
            and HAS_TORCH
            and str(self.device).startswith("cuda")
            and torch.cuda.is_available()
        )
        for idx, blk in enumerate(self.blocks):
            keep_warm_cpu = not (self.backend == "torch" and bool(getattr(blk.moe, "use_cuda_uva_for_warm", False)))
            deltas = self.pool.rebalance_layer_hot_set_delta(
                idx,
                hysteresis=hysteresis,
                max_swaps=max_swaps,
                keep_warm_cpu_copy=keep_warm_cpu,
            )
            if deltas:
                if is_cuda_dev and not synced_cuda:
                    torch.cuda.current_stream(self.device).synchronize()
                    if self._cold_prefetch_stream is not None:
                        self._cold_prefetch_stream.synchronize()
                    synced_cuda = True
                blk.moe.apply_hot_warm_swaps(deltas, already_synced=synced_cuda)
                total_swaps += len(deltas)
        if total_swaps > 0:
            # All device buffers (`hot_*`, `cold_*`, `tier_map`, `cache_map`, `_resident_mask_dev`) are updated
            # strictly in-place at fixed GPU pointers, so captured `CUDAGraph` instances remain 100% valid!
            self.reset_selective_cold_cache()
        return total_swaps

    def maybe_rebalance_hot_experts_inplace(
        self,
        step_idx: int,
        interval: int = 256,
        max_swaps: int = 2,
        hysteresis: int = 2,
    ) -> int:
        """Periodically swap at most `max_swaps` hot/cold expert rows per layer in-place at decode step boundaries.

        Never runs during active CUDA stream capture, never reallocates device buffers (`data_ptr()` invariant),
        and never clears `self._cg_graphs`, keeping captured `CUDAGraph` pointers 100% valid while adapting to
        decayed LFU + Markov `t -> t+1` co-activation traffic.
        """
        if int(interval) <= 0 or int(step_idx) <= 0 or (int(step_idx) % int(interval)) != 0:
            return 0
        if int(max_swaps) <= 0 or self.is_nested_4bit:
            return 0
        if self.pool.hot_cap <= 0 or self.pool.hot_cap >= self.pool.num_experts:
            return 0
        self._rebalance_interval = int(interval)
        if self.backend == "torch" and HAS_TORCH:
            try:
                if bool(torch.cuda.is_current_stream_capturing()):
                    return 0
            except Exception:
                pass
            self._flush_torch_lfu_accumulators()
            if (
                self._lfu_hist_gpu is None
                and self._rss_trace_gpu is not None
                and not any(b.moe.router.record is not None for b in self.blocks)
            ):
                trace_np = self._rss_trace_gpu.detach().cpu().numpy()
                for l_idx in range(min(len(self.blocks), int(trace_np.shape[0]))):
                    self.pool.lfu.record_layer(l_idx, [int(x) for x in trace_np[l_idx]])
        elif self.backend == "mlx" and HAS_MLX:
            self._harvest_mlx_sampled_lfu(weight=max(1, int(interval) // 16))
        return self.rebalance_hot_experts(hysteresis=int(hysteresis), max_swaps=int(max_swaps))

    @classmethod
    def from_zmoe(
        cls,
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
        """Instantiate a complete `HybridMoEModel` directly from a `<model>.zmoe/` slab directory."""
        from zeromoe.models.loader import load_hybrid_moe_from_zmoe

        return load_hybrid_moe_from_zmoe(
            cls,
            slab_dir,
            profile=profile,
            memory_budget_gb=memory_budget_gb,
            vram_budget_gb=vram_budget_gb,
            policy=policy,
            nocache_ssd=nocache_ssd,
            cold_ssd=cold_ssd,
            backend=backend,
            device=device,
            use_cuda_uva_for_warm=use_cuda_uva_for_warm,
            mix_hbm_hot_ratio=mix_hbm_hot_ratio,
            use_entropy_budgets=use_entropy_budgets,
        )
