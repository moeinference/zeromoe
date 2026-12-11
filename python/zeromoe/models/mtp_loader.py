"""Native Multi-Token Prediction (`NativeMTP`) Weight & Decoder Block Loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from zeromoe.blocks import (
    FourStreamGatedResidual,
    MoERouter,
    RMSNorm,
    SharedExpertFFN,
    TieredMoELayer,
)
from zeromoe.checkpoints import PrepackedInt4Weight, ZMoeManifest
from zeromoe.models.model import HybridMoEBlock, NativeMTPWeights
from zeromoe.runtime.expert_pool import TieredExpertPool


def load_native_mtp_weights(
    *,
    dense: dict[str, Any],
    mtp_slab_dir: Path,
    hf_cfg: dict[str, Any],
    rope_theta: float,
    num_streams: int,
    rms_eps: float,
    spec: Any,
    force_u_norm: bool,
    backend: str,
    device: Any,
    cuda_runner: Any,
    build_attn_fn: Any,
) -> NativeMTPWeights | None:
    """Build `NativeMTPWeights` (`qwen38_4stream`, `qwen3_next`, or `legacy_concat`) from `dense` + `mtp_slab/`."""
    mtp_cfg = hf_cfg.get("mtp") if isinstance(hf_cfg.get("mtp"), dict) else {}
    mtp_theta = float(mtp_cfg.get("rope_theta", rope_theta))

    def _build_mtp_decoder_block() -> tuple[HybridMoEBlock | None, TieredExpertPool | None]:
        if not (mtp_slab_dir / "manifest.json").exists():
            return None, None
        m_man = ZMoeManifest.load(mtp_slab_dir)
        m_pool = TieredExpertPool(
            mtp_slab_dir,
            hot_slots_per_layer=0 if m_man.hi_only else m_man.num_experts,
            warm_slots_per_layer=m_man.num_experts if m_man.hi_only else 0,
            policy="auto",
            nocache_ssd=False,
        )
        m_attn = build_attn_fn("mtp.layers.0.self_attn.", mtp_theta)
        m_rw = dense["mtp.layers.0.mlp.gate.weight"]
        if isinstance(m_rw, PrepackedInt4Weight):
            m_rw = m_rw.dequantize_f32()
        m_router = MoERouter(
            m_rw,
            top_k=m_man.top_k,
            scoring=spec.router_scoring,
            renormalize=spec.renormalize_topk,
            backend=backend,
            device=device,
        )
        m_sh = None
        if "mtp.layers.0.moe.shared_w13.weight" in dense:
            mg = dense.get("mtp.layers.0.mlp.shared_expert_gate.weight")
            if isinstance(mg, PrepackedInt4Weight):
                mg = mg.dequantize_f32()
            m_sh = SharedExpertFFN(
                dense["mtp.layers.0.moe.shared_w13.weight"],
                dense["mtp.layers.0.moe.shared_w2.weight"],
                gate_w=mg,
                backend=backend,
                device=device,
            )
        m_moe = TieredMoELayer(
            layer_idx=0,
            router=m_router,
            pool=m_pool,
            shared_expert=m_sh,
            backend=backend,
            device=device,
            use_cuda_uva_for_warm=False,
            cuda_runner=cuda_runner,
        )
        if m_pool.hot_cap == 0:
            m_pool.warm_bank[0] = [None] * m_pool.warm_cap
        m_pool.release_init_scratch()

        if "mtp.layers.0.attn_hyper_connection.hc_norm.weight" in dense:
            m_agr = FourStreamGatedResidual(
                hc_norm_w=dense["mtp.layers.0.attn_hyper_connection.hc_norm.weight"],
                input_mix_down_w=dense["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"],
                input_mix_up_w=dense["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"],
                block_inject_w=dense["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"],
                num_streams=num_streams,
                rms_norm_eps=rms_eps,
                backend=backend,
                device=device,
            )
            m_mgr = FourStreamGatedResidual(
                hc_norm_w=dense["mtp.layers.0.mlp_hyper_connection.hc_norm.weight"],
                input_mix_down_w=dense["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"],
                input_mix_up_w=dense["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"],
                block_inject_w=dense["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"],
                num_streams=num_streams,
                rms_norm_eps=rms_eps,
                backend=backend,
                device=device,
            )
            return HybridMoEBlock(layer_idx=0, mixer=m_attn, moe=m_moe, attn_gr=m_agr, mlp_gr=m_mgr), m_pool

        m_in = RMSNorm(
            dense["mtp.layers.0.input_layernorm.weight"],
            eps=rms_eps,
            unit_offset=spec.unit_offset_rmsnorm,
            force_unit_offset=force_u_norm,
            backend=backend,
            device=device,
        )
        m_pn = RMSNorm(
            dense["mtp.layers.0.post_attention_layernorm.weight"],
            eps=rms_eps,
            unit_offset=spec.unit_offset_rmsnorm,
            force_unit_offset=force_u_norm,
            backend=backend,
            device=device,
        )
        return HybridMoEBlock(layer_idx=0, input_norm=m_in, mixer=m_attn, post_attn_norm=m_pn, moe=m_moe), m_pool

    if "mtp.fc_embedding.weight" in dense and "mtp.fc_hidden.weight" in dense:
        m_blk, m_pool = _build_mtp_decoder_block()
        m_fgr = FourStreamGatedResidual(
            hc_norm_w=dense["mtp.hyper_connection_mixer.hc_norm.weight"],
            input_mix_down_w=dense["mtp.hyper_connection_mixer.input_mix_weight_down.weight"],
            input_mix_up_w=dense["mtp.hyper_connection_mixer.input_mix_weight_up.weight"],
            num_streams=num_streams,
            rms_norm_eps=rms_eps,
            backend=backend,
            device=device,
        )
        return NativeMTPWeights(
            kind="qwen38_4stream",
            norm_h_w=dense["mtp.pre_fc_norm_hidden.weight"],
            norm_emb_w=dense["mtp.pre_fc_norm_embedding.weight"],
            fc_emb_w=dense["mtp.fc_embedding.weight"],
            fc_hid_w=dense["mtp.fc_hidden.weight"],
            mtp_block=m_blk,
            final_gr=m_fgr,
            mtp_pool=m_pool,
        )
    if "mtp.fc.weight" in dense and "mtp.pre_fc_norm_embedding.weight" in dense:
        m_blk, m_pool = _build_mtp_decoder_block()
        m_fn = RMSNorm(
            dense["mtp.norm.weight"],
            eps=rms_eps,
            unit_offset=spec.unit_offset_rmsnorm,
            force_unit_offset=force_u_norm,
            backend=backend,
            device=device,
        )
        return NativeMTPWeights(
            kind="qwen3_next",
            fc_w=dense["mtp.fc.weight"],
            norm_h_w=dense["mtp.pre_fc_norm_hidden.weight"],
            norm_emb_w=dense["mtp.pre_fc_norm_embedding.weight"],
            mtp_block=m_blk,
            final_norm=m_fn,
            mtp_pool=m_pool,
        )
    if "mtp.fc.weight" in dense and "mtp.norm_h.weight" in dense:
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
        return NativeMTPWeights(
            kind="legacy_concat",
            fc_w=dense["mtp.fc.weight"],
            norm_h_w=dense["mtp.norm_h.weight"],
            norm_emb_w=dense["mtp.norm_emb.weight"],
            post_norm=mtp_post,
            ffn=mtp_ffn,
        )
    return None
