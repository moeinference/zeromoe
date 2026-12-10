"""Composable OOP `HybridMoEModel` Trunk & `.zmoe` Loader (`Mode A` Pure Device & `Mode B` Cold NVMe SSD)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file

from zeromoe.blocks import (
    GatedDeltaNetMixer,
    HyperConnectionResidual,
    MoERouter,
    PLEEngramLayer,
    QwenSparseAttentionMixer,
    RMSNorm,
    SequenceMixer,
    SharedExpertFFN,
    StandardGQAMixer,
    TieredMoELayer,
)
from zeromoe.blocks.mixers import MLXDenseLinear, preferred_torch_dtype
from zeromoe.hw_profile import TierAllocationPlan, plan_tier_allocation, probe_hardware
from zeromoe.kernels import HAS_MLX, HAS_TORCH, CudaTwoStreamMoERunner
from zeromoe.models.specs import ModelAdapterSpec, resolve_model_spec
from zeromoe.runtime.expert_pool import TieredExpertPool
from zeromoe.slab_format import ZMoeManifest

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch


@dataclass
class NativeMTPWeights:
    """Optional checkpoint-bundled Native MTP head weights (`fc [H, 2*H]`, `norm_h`, `norm_emb`)."""

    fc_w: np.ndarray  # [H, 2*H]
    norm_h_w: np.ndarray  # [H]
    norm_emb_w: np.ndarray  # [H]
    mixer: SequenceMixer | None = None
    post_norm: RMSNorm | None = None
    ffn: SharedExpertFFN | None = None


class HybridMoEBlock:
    """Single composable transformer block: `(RMSNorm -> Mixer -> Residual) -> (RMSNorm -> TieredMoE -> Residual)`."""

    def __init__(
        self,
        *,
        layer_idx: int,
        input_norm: RMSNorm,
        mixer: SequenceMixer,
        post_attn_norm: RMSNorm,
        moe: TieredMoELayer,
        attn_res: HyperConnectionResidual | None = None,
        moe_res: HyperConnectionResidual | None = None,
    ) -> None:
        self.layer_idx = layer_idx
        self.input_norm = input_norm
        self.mixer = mixer
        self.post_attn_norm = post_attn_norm
        self.moe = moe
        self.attn_res = attn_res or HyperConnectionResidual()
        self.moe_res = moe_res or HyperConnectionResidual()

    def forward_mixer_stage(self, h: Any) -> Any:
        m_out = self.mixer.forward(self.input_norm(h))
        return self.attn_res.apply(h, m_out)

    def forward_moe_stage(
        self,
        h_mid: Any,
        *,
        next_pred_ids_dev: Any | None = None,
        next_layer_idx: int | None = None,
    ) -> Any:
        moe_out = self.moe.forward(
            self.post_attn_norm(h_mid),
            next_pred_ids_dev=next_pred_ids_dev,
            next_layer_idx=next_layer_idx,
        )
        return self.moe_res.apply(h_mid, moe_out)


class HybridMoEModel:
    """Universal standalone MoE execution engine supporting `Qwen4`, `Qwen3.8`, `Qwen3.6`, `Qwen3`, `MiMo`, `OLMoE`."""

    def __init__(
        self,
        *,
        spec: ModelAdapterSpec,
        manifest: ZMoeManifest,
        budget_plan: TierAllocationPlan,
        pool: TieredExpertPool,
        embed_w: np.ndarray,
        final_norm: RMSNorm,
        lm_head_w: np.ndarray,
        blocks: list[HybridMoEBlock],
        ple_layer: PLEEngramLayer | None = None,
        mtp_weights: NativeMTPWeights | None = None,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.spec = spec
        self.manifest = manifest
        self.budget_plan = budget_plan
        self.pool = pool
        self.blocks = blocks
        self.final_norm = final_norm
        self.ple_layer = ple_layer
        self.mtp_weights = mtp_weights
        self.backend = backend
        self.device = device
        self.vocab_size, self.hidden_dim = embed_w.shape
        self.embed_w_np = embed_w

        if backend == "mlx":
            self.embed_w = mx.array(embed_w.astype(np.float16))
            self.lm_head_lin: Any = MLXDenseLinear(lm_head_w)
            self.lm_head_wt = self.lm_head_lin
            self._embed_on_cpu = False
        else:
            # For 200B-400B giants (>1 GB embedding table), keep embed_tokens in host RAM to save >2 GB GPU VRAM
            dt = preferred_torch_dtype(device)
            self._embed_on_cpu = (embed_w.shape[0] * embed_w.shape[1] * 2) > 1_000_000_000
            emb_dev = "cpu" if self._embed_on_cpu else device
            self.embed_w = torch.as_tensor(embed_w, device=emb_dev, dtype=dt)
            self.lm_head_wt = torch.as_tensor(lm_head_w.T, device=device, dtype=dt)
            self.lm_head_lin = None

        self._token_history: list[int] = []
        self._spec_hist_len: int | None = None
        self._cg_enabled: bool = False
        self._cg_max_seq_len: int = 0
        self._cg_graph_1tok: Any = None
        self._cg_in_h_1tok: Any = None
        self._cg_out_logits_1tok: Any = None
        self._cg_out_hidden_1tok: Any = None

    @property
    def is_mode_a(self) -> bool:
        return all(b.moe.is_mode_a for b in self.blocks)

    def seq_len(self) -> int:
        return self.blocks[0].mixer.seq_len() if self.blocks else 0

    def reset_cache(self) -> None:
        self._token_history.clear()
        self._spec_hist_len = None
        for b in self.blocks:
            b.mixer.reset_state()

    def begin_speculative(self) -> None:
        """Arm zero-replay ring-buffer / cursor rollback across all `L` hybrid sequence mixers."""
        self._spec_hist_len = len(self._token_history)
        for b in self.blocks:
            b.mixer.begin_speculative()

    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        """Commit `n_accepted` of `total_verified` tokens in O(1) across all `L` layers (`0` replay!)."""
        if self._spec_hist_len is not None:
            keep = self._spec_hist_len + n_accepted
            del self._token_history[keep:]
            self._spec_hist_len = None
        for b in self.blocks:
            b.mixer.commit_speculative(n_accepted, total_verified)

    def export_prefix_state(self) -> tuple[list[int], list[Any]]:
        return (list(self._token_history), [b.mixer.export_state() for b in self.blocks])

    def import_prefix_state(self, state: tuple[list[int], list[Any]]) -> None:
        hist, layer_states = state
        self._token_history = list(hist)
        self._spec_hist_len = None
        for b, st in zip(self.blocks, layer_states, strict=True):
            b.mixer.import_state(st)

    def embed_tokens(self, token_ids: list[int] | np.ndarray) -> Any:
        ids_list = [int(t) for t in token_ids]
        self._token_history.extend(ids_list)
        if self.backend == "mlx":
            h = self.embed_w[mx.array(ids_list, dtype=mx.int32)]
        elif self._embed_on_cpu:
            idx = torch.tensor(ids_list, device="cpu", dtype=torch.int64)
            h = self.embed_w.index_select(0, idx).to(self.device)
        else:
            idx = torch.tensor(ids_list, device=self.device, dtype=torch.int64)
            h = self.embed_w.index_select(0, idx)

        if self.ple_layer is not None:
            h = h + self.ple_layer.forward(self._token_history, len(ids_list))
        return h

    def project_logits(self, hidden: Any, *, subset_wt: Any | None = None) -> Any:
        normed = self.final_norm(hidden)
        wt = self.lm_head_wt if subset_wt is None else subset_wt
        if self.backend == "mlx":
            if isinstance(wt, MLXDenseLinear):
                return wt(normed)
            return mx.matmul(normed, wt)
        return normed @ wt

    def enable_cuda_graph_decode(self, max_seq_len: int = 4096) -> bool:
        """Enable zero-sync Whole-Model `CUDAGraph` capture for `Mode A` 1-token decoding on CUDA."""
        if (
            self.backend != "torch"
            or not HAS_TORCH
            or not torch.cuda.is_available()
            or not self.is_mode_a
            or self.ple_layer is not None
        ):
            return False
        for blk in self.blocks:
            if isinstance(blk.mixer, StandardGQAMixer):
                blk.mixer.enable_static_kv(max_seq_len)
        self._cg_enabled = True
        self._cg_max_seq_len = int(max_seq_len)
        self._cg_graph_1tok = None
        return True

    def _capture_cuda_graph_1tok(self) -> None:
        assert HAS_TORCH and self.device is not None
        saved_state = self.export_prefix_state()
        dt = preferred_torch_dtype(self.device)
        self._cg_in_h_1tok = torch.zeros((1, self.hidden_dim), device=self.device, dtype=dt)

        def _body() -> tuple[Any, Any]:
            h = self._cg_in_h_1tok
            for blk in self.blocks:
                h_mid = blk.forward_mixer_stage(h)
                h = blk.forward_moe_stage(h_mid)
            return self.project_logits(h), h

        # Warmup on side stream before CUDAGraph capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = _body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        self.import_prefix_state(saved_state)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._cg_out_logits_1tok, self._cg_out_hidden_1tok = _body()
        self.import_prefix_state(saved_state)
        self._cg_graph_1tok = g

    def forward_with_hidden(
        self,
        token_ids: list[int] | np.ndarray,
        *,
        enable_nvme_lookahead: bool = True,
    ) -> tuple[Any, Any]:
        """Run full `L`-layer forward pass returning `(logits [M, V], pre_norm_hidden [M, H])`.

        In `Mode B` (`Tier 2` NVMe SSD active), automatically runs `l -> l+1` `RMSNorm` router lookahead
        (`F_RDADVISE` / `POSIX_FADV_WILLNEED`) before layer `l`'s MoE dispatch so NVMe DMA overlaps compute!
        """
        if (
            self._cg_enabled
            and len(token_ids) == 1
            and self._spec_hist_len is None
            and (self.seq_len() + 1) <= self._cg_max_seq_len
        ):
            if self._cg_graph_1tok is None:
                self._capture_cuda_graph_1tok()
            h_in = self.embed_tokens(token_ids)
            self._cg_in_h_1tok.copy_(h_in)
            self._cg_graph_1tok.replay()
            for blk in self.blocks:
                if hasattr(blk.mixer, "_pos"):
                    blk.mixer._pos += 1
                elif hasattr(blk.mixer, "_kv_len"):
                    blk.mixer._kv_len += 1
            if self.pool.lfu.step_and_maybe_decay():
                self.rebalance_hot_experts()
            return self._cg_out_logits_1tok, self._cg_out_hidden_1tok

        h = self.embed_tokens(token_ids)
        use_lookahead = (
            enable_nvme_lookahead
            and (not self.is_mode_a)
            and (self.pool.async_prefetcher is not None or not self.pool.nocache_ssd)
        )
        n_layers = len(self.blocks)

        for idx, blk in enumerate(self.blocks):
            h_mid = blk.forward_mixer_stage(h)
            next_pred_dev = None
            next_l = None
            if use_lookahead and (idx + 1) < n_layers:
                nxt = self.blocks[idx + 1]
                next_pred_dev, _ = nxt.moe.router(nxt.post_attn_norm(h_mid))
                next_l = idx + 1
            h = blk.forward_moe_stage(h_mid, next_pred_ids_dev=next_pred_dev, next_layer_idx=next_l)

        logits = self.project_logits(h)
        if self.pool.lfu.step_and_maybe_decay():
            self.rebalance_hot_experts()
        return logits, h

    def forward(self, token_ids: list[int] | np.ndarray) -> Any:
        logits, _ = self.forward_with_hidden(token_ids)
        return logits

    def warm_session_experts(
        self,
        *,
        min_hits: int = 1,
        max_swaps: int | None = None,
        keep_cpu_copy: bool = True,
    ) -> int:
        """Promote session-hot `Tier 2 SSD` experts into `Tier 1 Warm-2bit` RAM/UVA across all layers."""
        total_swaps = 0
        for idx, blk in enumerate(self.blocks):
            swapped = self.pool.promote_session_lfu_to_warm(
                idx,
                min_hits=min_hits,
                max_swaps=max_swaps,
                keep_cpu_copy=keep_cpu_copy,
            )
            if swapped:
                blk.moe.apply_warm_slot_updates(swapped)
                total_swaps += len(swapped)
        return total_swaps

    def rebalance_hot_experts(self, hysteresis: int = 2) -> int:
        """Promote newly hot experts across all layers into `Tier 0 4-bit` by fetching `experts_lo.bin`."""
        total_swaps = 0
        for idx, blk in enumerate(self.blocks):
            swaps = self.pool.rebalance_layer_hot_set(idx, hysteresis=hysteresis)
            if swaps > 0:
                blk.moe.sync_resident_device_bank()
                total_swaps += swaps
        return total_swaps

    @classmethod
    def from_zmoe(
        cls,
        slab_dir: str | Path,
        *,
        memory_budget_gb: float | None = None,
        policy: str = "auto",
        nocache_ssd: bool = False,
        cold_ssd: bool = False,
        backend: str | None = None,
        device: Any = None,
        use_cuda_uva_for_warm: bool = False,
    ) -> HybridMoEModel:
        """Instantiate a complete `HybridMoEModel` directly from a `<model>.zmoe/` slab directory."""
        sdir = Path(slab_dir)
        manifest = ZMoeManifest.load(sdir)
        spec = resolve_model_spec(manifest.model_type)
        hf_cfg: dict[str, Any] = {}
        if (sdir / "config.json").exists():
            import json

            raw_c = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
            hf_cfg = raw_c.get("text_config", raw_c)
        rms_eps = float(hf_cfg.get("rms_norm_eps", 1e-6))
        rope_p = hf_cfg.get("rope_parameters") or {}
        rope_theta = float(hf_cfg.get("rope_theta", rope_p.get("rope_theta", 1000000.0)))
        cfg_hd = hf_cfg.get("head_dim")
        cfg_nq = hf_cfg.get("num_attention_heads")
        rot_factor = float(hf_cfg.get("partial_rotary_factor", rope_p.get("partial_rotary_factor", 1.0)))

        if backend is None:
            backend = "mlx" if HAS_MLX else "torch"
        if backend == "torch" and device is None:
            assert HAS_TORCH
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        dense = load_file(str(sdir / "dense.safetensors"))
        dense_bytes = sum(arr.nbytes for arr in dense.values())
        hw = probe_hardware(probe_dir=sdir)
        kv_res = 1.5 if memory_budget_gb is None else min(1.5, max(0.0, memory_budget_gb * 0.10))
        budget_plan = plan_tier_allocation(
            hw,
            num_layers=manifest.num_layers,
            num_experts=manifest.num_experts,
            top_k=manifest.top_k,
            hot_4bit_expert_bytes=manifest.layout["hot_4bit_expert_bytes"],
            warm_2bit_expert_bytes=manifest.layout["hi_record_bytes"],
            dense_trunk_bytes=dense_bytes,
            memory_budget_gb=memory_budget_gb,
            kv_reserve_gb=kv_res,
            strict_int4=(policy == "strict-int4"),
        )

        pool = TieredExpertPool(
            sdir,
            hot_slots_per_layer=0 if cold_ssd else budget_plan.hot_4bit_slots_per_layer,
            warm_slots_per_layer=0 if cold_ssd else budget_plan.warm_2bit_slots_per_layer,
            policy=policy,
            nocache_ssd=nocache_ssd or cold_ssd,
        )

        embed_w = dense["embed_tokens.weight"]
        lm_head_w = dense.get("lm_head.weight", embed_w)
        final_norm = RMSNorm(
            dense["norm.weight"],
            eps=rms_eps,
            unit_offset=spec.unit_offset_rmsnorm,
            backend=backend,
            device=device,
        )

        cuda_runner = CudaTwoStreamMoERunner(device=device) if backend == "torch" else None
        explicit_types = manifest.layer_types if hasattr(manifest, "layer_types") else None
        blocks: list[HybridMoEBlock] = []

        for l_idx in range(manifest.num_layers):
            pfx = f"layers.{l_idx}."
            in_norm = RMSNorm(
                dense[f"{pfx}input_layernorm.weight"],
                eps=rms_eps,
                unit_offset=spec.unit_offset_rmsnorm,
                backend=backend,
                device=device,
            )
            post_norm = RMSNorm(
                dense[f"{pfx}post_attention_layernorm.weight"],
                eps=rms_eps,
                unit_offset=spec.unit_offset_rmsnorm,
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
                    backend=backend,
                    device=device,
                )
            elif mkind == "qsa" and f"{pfx}attn.idx_k.weight" in dense:
                q_w = dense[f"{pfx}attn.q_proj.weight"]
                k_w = dense[f"{pfx}attn.k_proj.weight"]
                v_w = dense[f"{pfx}attn.v_proj.weight"]
                o_w = dense[f"{pfx}attn.o_proj.weight"]
                qn_w = dense.get(f"{pfx}attn.q_norm.weight")
                kn_w = dense.get(f"{pfx}attn.k_norm.weight")
                hd = int(qn_w.shape[0]) if qn_w is not None else 128
                has_gate = (q_w.shape[0] == 2 * o_w.shape[1]) or spec.has_attn_output_gate
                nq = o_w.shape[1] // hd
                nkv = k_w.shape[0] // hd
                mixer = QwenSparseAttentionMixer(
                    hidden_dim=manifest.hidden_dim,
                    num_q_heads=nq,
                    num_kv_heads=nkv,
                    head_dim=hd,
                    q_proj_w=q_w,
                    k_proj_w=k_w,
                    v_proj_w=v_w,
                    o_proj_w=o_w,
                    idx_q_w=dense[f"{pfx}attn.idx_q.weight"],
                    idx_k_w=dense[f"{pfx}attn.idx_k.weight"],
                    q_norm_w=qn_w,
                    k_norm_w=kn_w,
                    has_output_gate=has_gate,
                    backend=backend,
                    device=device,
                )
            else:
                q_w = dense[f"{pfx}attn.q_proj.weight"]
                k_w = dense[f"{pfx}attn.k_proj.weight"]
                v_w = dense[f"{pfx}attn.v_proj.weight"]
                o_w = dense[f"{pfx}attn.o_proj.weight"]
                qn_w = dense.get(f"{pfx}attn.q_norm.weight")
                kn_w = dense.get(f"{pfx}attn.k_norm.weight")
                if cfg_hd is not None:
                    hd = int(cfg_hd)
                elif cfg_nq is not None:
                    hd = o_w.shape[1] // int(cfg_nq)
                elif qn_w is not None and int(qn_w.shape[0]) <= 256 and o_w.shape[1] % int(qn_w.shape[0]) == 0:
                    hd = int(qn_w.shape[0])
                else:
                    hd = 128 if o_w.shape[1] % 128 == 0 else (64 if o_w.shape[1] % 64 == 0 else o_w.shape[1])
                has_gate = q_w.shape[0] == 2 * o_w.shape[1]
                nq = o_w.shape[1] // hd
                nkv = k_w.shape[0] // hd
                sw = spec.sliding_window if mkind == "gqa_sw" else None
                rot_dim = int(round(hd * rot_factor)) if rot_factor < 1.0 else None
                mixer = StandardGQAMixer(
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
                    sliding_window=sw,
                    rope_theta=rope_theta,
                    rotary_dim=rot_dim,
                    rms_norm_eps=rms_eps,
                    unit_offset_rmsnorm=spec.unit_offset_rmsnorm,
                    backend=backend,
                    device=device,
                )

            router = MoERouter(
                dense[f"{pfx}moe.router.weight"],
                top_k=manifest.top_k,
                scoring=spec.router_scoring,
                renormalize=spec.renormalize_topk,
                score_bias=dense.get(f"{pfx}moe.router.score_bias"),
                backend=backend,
                device=device,
            )

            shared_ffn: SharedExpertFFN | None = None
            if f"{pfx}moe.shared_w13.weight" in dense:
                shared_ffn = SharedExpertFFN(
                    dense[f"{pfx}moe.shared_w13.weight"],
                    dense[f"{pfx}moe.shared_w2.weight"],
                    gate_w=dense.get(f"{pfx}moe.shared_gate.weight"),
                    backend=backend,
                    device=device,
                )

            moe_layer = TieredMoELayer(
                layer_idx=l_idx,
                router=router,
                pool=pool,
                shared_expert=shared_ffn,
                backend=backend,
                device=device,
                use_cuda_uva_for_warm=use_cuda_uva_for_warm,
                cuda_runner=cuda_runner,
            )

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
                )
            )

        ple_layer: PLEEngramLayer | None = None
        if manifest.has_ple_table and (sdir / "ple_ngram.bin").exists() and "ple.proj.weight" in dense:
            ple_w = dense["ple.proj.weight"]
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
        if manifest.has_native_mtp and "mtp.fc.weight" in dense:
            mtp_ffn = None
            if "mtp.ffn_w13.weight" in dense:
                mtp_ffn = SharedExpertFFN(
                    dense["mtp.ffn_w13.weight"],
                    dense["mtp.ffn_w2.weight"],
                    backend=backend,
                    device=device,
                )
            mtp_post = (
                RMSNorm(
                    dense["mtp.post_norm.weight"],
                    unit_offset=spec.unit_offset_rmsnorm,
                    backend=backend,
                    device=device,
                )
                if "mtp.post_norm.weight" in dense
                else None
            )
            mtp_weights = NativeMTPWeights(
                fc_w=dense["mtp.fc.weight"],
                norm_h_w=dense["mtp.norm_h.weight"],
                norm_emb_w=dense["mtp.norm_emb.weight"],
                post_norm=mtp_post,
                ffn=mtp_ffn,
            )

        return cls(
            spec=spec,
            manifest=manifest,
            budget_plan=budget_plan,
            pool=pool,
            embed_w=embed_w,
            final_norm=final_norm,
            lm_head_w=lm_head_w,
            blocks=blocks,
            ple_layer=ple_layer,
            mtp_weights=mtp_weights,
            backend=backend,
            device=device,
        )
