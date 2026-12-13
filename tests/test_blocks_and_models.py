"""Tests for Composable OOP Blocks (`GatedDeltaNet`, `QSA`, `GQA`, `PLE`, `TieredMoE`) & `HybridMoEModel`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from zeromoe.blocks import GatedDeltaNetMixer, QwenSparseAttentionMixer, StandardGQAMixer
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models import ALL_SPECS, HybridMoEModel, resolve_model_spec
from zeromoe.slab_format import build_zmoe_slab_from_experts, convert_hf_checkpoint_to_zmoe


def test_all_model_specs_registered() -> None:
    assert len(ALL_SPECS) >= 8
    assert resolve_model_spec("qwen4_moe").mixer_cycle == ("gdn", "gdn", "gdn", "qsa")
    assert resolve_model_spec("qwen3_8_flash_next").has_ple_memory is True
    assert resolve_model_spec("qwen3_6_moe").mixer_cycle == ("gdn", "gdn", "gdn", "gqa")
    assert resolve_model_spec("qwen3_moe").mixer_cycle == ("gqa",)
    assert resolve_model_spec("glm4_moe").router_scoring == "sigmoid"
    assert resolve_model_spec("deepseek_v3").router_scoring == "sigmoid"
    assert resolve_model_spec("mimo_v2_flash").router_scoring == "sigmoid"
    assert resolve_model_spec("olmoe").renormalize_topk is False


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
    ],
)
def test_mixers_zero_replay_speculative_rollback_exact_parity(backend: str) -> None:
    rng = np.random.default_rng(123)
    h_dim = 64
    num_h, dk, dv = 4, 16, 16
    qkv_d = num_h * (2 * dk + dv)
    z_d = num_h * dv

    in_w = (rng.standard_normal((qkv_d + z_d + 2 * num_h, h_dim)) * 0.05).astype(np.float32)
    conv_w = (rng.standard_normal((qkv_d, 4)) * 0.1).astype(np.float32)
    on_w = np.ones((z_d,), dtype=np.float32)
    op_w = (rng.standard_normal((h_dim, z_d)) * 0.05).astype(np.float32)

    gdn_ref = GatedDeltaNetMixer(
        hidden_dim=h_dim,
        num_heads=num_h,
        head_k_dim=dk,
        head_v_dim=dv,
        in_proj_w=in_w,
        conv_w=conv_w,
        out_norm_w=on_w,
        out_proj_w=op_w,
        backend=backend,
    )
    gdn_spec = GatedDeltaNetMixer(
        hidden_dim=h_dim,
        num_heads=num_h,
        head_k_dim=dk,
        head_v_dim=dv,
        in_proj_w=in_w,
        conv_w=conv_w,
        out_norm_w=on_w,
        out_proj_w=op_w,
        backend=backend,
    )

    q_w = (rng.standard_normal((2 * h_dim, h_dim)) * 0.05).astype(np.float32)
    k_w = (rng.standard_normal((32, h_dim)) * 0.05).astype(np.float32)
    v_w = (rng.standard_normal((32, h_dim)) * 0.05).astype(np.float32)
    o_w = (rng.standard_normal((h_dim, h_dim)) * 0.05).astype(np.float32)
    iq_w = (rng.standard_normal((16, h_dim)) * 0.05).astype(np.float32)
    ik_w = (rng.standard_normal((16, h_dim)) * 0.05).astype(np.float32)

    qsa_ref = QwenSparseAttentionMixer(
        hidden_dim=h_dim,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        q_proj_w=q_w,
        k_proj_w=k_w,
        v_proj_w=v_w,
        o_proj_w=o_w,
        idx_q_w=iq_w,
        idx_k_w=ik_w,
        max_selected_blocks=2,
        local_tail_tokens=4,
        backend=backend,
    )
    qsa_spec = QwenSparseAttentionMixer(
        hidden_dim=h_dim,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        q_proj_w=q_w,
        k_proj_w=k_w,
        v_proj_w=v_w,
        o_proj_w=o_w,
        idx_q_w=iq_w,
        idx_k_w=ik_w,
        max_selected_blocks=2,
        local_tail_tokens=4,
        backend=backend,
    )

    gqa_sw = StandardGQAMixer(
        hidden_dim=h_dim,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        q_proj_w=q_w[:h_dim],
        k_proj_w=k_w,
        v_proj_w=v_w,
        o_proj_w=o_w,
        sliding_window=6,
        backend=backend,
    )

    def _to_dev(arr: np.ndarray):
        if backend == "mlx":
            import mlx.core as mx

            return mx.array(arr.astype(np.float16))
        import torch

        return torch.as_tensor(arr.astype(np.float16))

    def _to_np(t) -> np.ndarray:
        if backend == "mlx":
            import mlx.core as mx

            mx.eval(t)
            return np.array(t, dtype=np.float32)
        return t.detach().cpu().to(dtype=t.dtype).float().numpy()

    x_prefill = (rng.standard_normal((16, h_dim)) * 0.4).astype(np.float32)
    x_verify = (rng.standard_normal((6, h_dim)) * 0.4).astype(np.float32)
    x_next = (rng.standard_normal((2, h_dim)) * 0.4).astype(np.float32)

    # Prefill 16 tokens (also exercises QSA long-context sparse block selection!)
    _to_np(gdn_ref.forward(_to_dev(x_prefill)))
    _to_np(gdn_spec.forward(_to_dev(x_prefill)))
    _to_np(qsa_ref.forward(_to_dev(x_prefill)))
    _to_np(qsa_spec.forward(_to_dev(x_prefill)))
    _to_np(gqa_sw.forward(_to_dev(x_prefill)))

    # Reference runs only the 3 accepted tokens, then x_next
    _to_np(gdn_ref.forward(_to_dev(x_verify[:3])))
    y_gdn_ref = _to_np(gdn_ref.forward(_to_dev(x_next)))

    _to_np(qsa_ref.forward(_to_dev(x_verify[:3])))
    y_qsa_ref = _to_np(qsa_ref.forward(_to_dev(x_next)))

    # Speculative runs all 6 draft tokens, commits only 3 (rejects last 3 in O(1)), then runs x_next!
    gdn_spec.begin_speculative()
    _to_np(gdn_spec.forward(_to_dev(x_verify)))
    gdn_spec.commit_speculative(n_accepted=3, total_verified=6)
    y_gdn_spec = _to_np(gdn_spec.forward(_to_dev(x_next)))

    qsa_spec.begin_speculative()
    _to_np(qsa_spec.forward(_to_dev(x_verify)))
    qsa_spec.commit_speculative(n_accepted=3, total_verified=6)
    y_qsa_spec = _to_np(qsa_spec.forward(_to_dev(x_next)))

    assert np.max(np.abs(y_gdn_ref - y_gdn_spec)) == 0.0, "GatedDeltaNet O(1) ring-buffer rollback must be bit-exact!"
    assert np.max(np.abs(y_qsa_ref - y_qsa_spec)) < 1e-5


def _build_synthetic_qwen4_slab(slab_dir: Path) -> None:
    rng = np.random.default_rng(999)
    num_layers, num_experts, top_k = 4, 8, 2
    h_dim, n_dim, vocab = 64, 64, 128
    num_h, dk, dv = 4, 16, 16
    qkv_d = num_h * (2 * dk + dv)
    z_d = num_h * dv

    dense: dict[str, np.ndarray] = {
        "embed_tokens.weight": (rng.standard_normal((vocab, h_dim)) * 0.05).astype(np.float16),
        "norm.weight": (rng.standard_normal((h_dim,)) * 0.02).astype(np.float16),
        "lm_head.weight": (rng.standard_normal((vocab, h_dim)) * 0.05).astype(np.float16),
        "ple.proj.weight": (rng.standard_normal((h_dim, 4 * 16)) * 0.02).astype(np.float16),
        "mtp.fc.weight": (rng.standard_normal((h_dim, 2 * h_dim)) * 0.05).astype(np.float16),
        "mtp.norm_h.weight": np.zeros((h_dim,), dtype=np.float16),
        "mtp.norm_emb.weight": np.zeros((h_dim,), dtype=np.float16),
    }

    for l_idx in range(num_layers):
        pfx = f"layers.{l_idx}."
        dense[f"{pfx}input_layernorm.weight"] = np.zeros((h_dim,), dtype=np.float16)
        dense[f"{pfx}post_attention_layernorm.weight"] = np.zeros((h_dim,), dtype=np.float16)
        dense[f"{pfx}moe.router.weight"] = (rng.standard_normal((num_experts, h_dim)) * 0.1).astype(np.float16)
        dense[f"{pfx}moe.shared_w13.weight"] = (rng.standard_normal((2 * n_dim, h_dim)) * 0.04).astype(np.float16)
        dense[f"{pfx}moe.shared_w2.weight"] = (rng.standard_normal((h_dim, n_dim)) * 0.04).astype(np.float16)
        dense[f"{pfx}moe.shared_gate.weight"] = (rng.standard_normal((1, h_dim)) * 0.04).astype(np.float16)

        if l_idx < 3:
            dense[f"{pfx}mixer.in_proj.weight"] = (rng.standard_normal((qkv_d + z_d + 2 * num_h, h_dim)) * 0.04).astype(
                np.float16
            )
            dense[f"{pfx}mixer.conv1d.weight"] = (rng.standard_normal((qkv_d, 4)) * 0.05).astype(np.float16)
            dense[f"{pfx}mixer.norm.weight"] = np.ones((z_d,), dtype=np.float16)
            dense[f"{pfx}mixer.out_proj.weight"] = (rng.standard_normal((h_dim, z_d)) * 0.04).astype(np.float16)
            dense[f"{pfx}mixer.dt_bias"] = np.zeros((num_h,), dtype=np.float32)
            dense[f"{pfx}mixer.A_log"] = np.zeros((num_h,), dtype=np.float32)
        else:
            dense[f"{pfx}attn.q_proj.weight"] = (rng.standard_normal((2 * h_dim, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.k_proj.weight"] = (rng.standard_normal((32, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.v_proj.weight"] = (rng.standard_normal((32, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.o_proj.weight"] = (rng.standard_normal((h_dim, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.q_norm.weight"] = np.ones((16,), dtype=np.float16)
            dense[f"{pfx}attn.k_norm.weight"] = np.ones((16,), dtype=np.float16)
            dense[f"{pfx}attn.idx_q.weight"] = (rng.standard_normal((16, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.idx_k.weight"] = (rng.standard_normal((16, h_dim)) * 0.04).astype(np.float16)

    def _exp_gen():
        for l_idx in range(num_layers):
            for e_idx in range(num_experts):
                w13 = (rng.standard_normal((2 * n_dim, h_dim)) * 0.04).astype(np.float32)
                w2 = (rng.standard_normal((h_dim, n_dim)) * 0.04).astype(np.float32)
                yield l_idx, e_idx, w13, w2

    manifest = build_zmoe_slab_from_experts(
        slab_dir,
        model_id="test/Qwen4-Mini",
        model_type="qwen4_moe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=h_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_exp_gen(),
        dense_tensors=dense,
    )
    # Write memory-mapped PLE N-gram binary table
    (slab_dir / "ple_ngram.bin").write_bytes(rng.integers(-64, 64, size=(64, 16), dtype=np.int8).tobytes())
    manifest.has_ple_table = True
    manifest.ple_row_bytes = 16
    manifest.save(slab_dir)


def test_hybrid_moe_model_qwen4_mode_a_mode_b_and_cross_backend_parity(tmp_path: Path) -> None:
    slab_dir = tmp_path / "qwen4_mini.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    outputs: dict[str, np.ndarray] = {}
    for backend in ("mlx", "torch"):
        if backend == "mlx" and not HAS_MLX:
            continue
        if backend == "torch" and not HAS_TORCH:
            continue

        # 1. Mode A (ample budget -> all experts resident)
        model_a = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=8.0, policy="strict-int4", backend=backend)
        assert model_a.is_mode_a is True
        assert model_a.ple_layer is not None
        assert model_a.mtp_weights is not None
        logits_a = model_a.forward([5, 12, 33, 41])

        # 2. Mode B (forced cold-SSD -> 0 resident experts -> 100% Cold NVMe SSD + l->l+1 lookahead!)
        model_b = HybridMoEModel.from_zmoe(slab_dir, cold_ssd=True, policy="strict-int4", backend=backend)
        assert model_b.is_mode_a is False
        logits_b = model_b.forward([5, 12, 33, 41])
        assert model_b.pool.telemetry.tier2_ssd_hits > 0

        if backend == "mlx":
            import mlx.core as mx

            mx.eval(logits_a, logits_b)
            la_np = np.array(logits_a, dtype=np.float32)
            lb_np = np.array(logits_b, dtype=np.float32)
        else:
            la_np = logits_a.detach().cpu().float().numpy()
            lb_np = logits_b.detach().cpu().float().numpy()

        # Mode A (resident HBM) vs Mode B (cold NVMe SSD staging) must match tightly!
        assert np.max(np.abs(la_np - lb_np)) < 1e-2
        outputs[backend] = la_np

    if "mlx" in outputs and "torch" in outputs:
        diff = np.abs(outputs["mlx"] - outputs["torch"])
        assert float(np.mean(diff)) < 5e-3
        assert float(np.max(diff)) < 6e-2
        assert np.array_equal(np.argmax(outputs["mlx"], axis=-1), np.argmax(outputs["torch"], axis=-1))


def test_hf_checkpoint_converter_100_percent_tensor_accounting_ledger(tmp_path: Path) -> None:
    hf_dir = tmp_path / "hf_olmoe"
    hf_dir.mkdir()
    cfg = {
        "model_type": "olmoe",
        "num_hidden_layers": 1,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "hidden_size": 64,
        "moe_intermediate_size": 64,
    }
    (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = np.random.default_rng(7)
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.standard_normal((64, 64)).astype(np.float16),
        "model.norm.weight": np.ones((64,), dtype=np.float16),
        "lm_head.weight": rng.standard_normal((64, 64)).astype(np.float16),
        "visual.patch_embed.weight": rng.standard_normal((16, 16)).astype(np.float16),
        "model.layers.0.input_layernorm.weight": np.ones((64,), dtype=np.float16),
        "model.layers.0.post_attention_layernorm.weight": np.ones((64,), dtype=np.float16),
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((64, 64)).astype(np.float16),
        "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((32, 64)).astype(np.float16),
        "model.layers.0.self_attn.v_proj.weight": rng.standard_normal((32, 64)).astype(np.float16),
        "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((64, 64)).astype(np.float16),
        "model.layers.0.self_attn.q_norm.weight": np.ones((16,), dtype=np.float16),
        "model.layers.0.self_attn.k_norm.weight": np.ones((16,), dtype=np.float16),
        "model.layers.0.mlp.gate.weight": rng.standard_normal((4, 64)).astype(np.float16),
    }
    for e in range(4):
        tensors[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = rng.standard_normal((64, 64)).astype(np.float16)
        tensors[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = rng.standard_normal((64, 64)).astype(np.float16)
        tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = rng.standard_normal((64, 64)).astype(np.float16)

    save_file(tensors, str(hf_dir / "model.safetensors"))
    out_zmoe = tmp_path / "olmoe_out.zmoe"
    manifest = convert_hf_checkpoint_to_zmoe(hf_dir, out_zmoe)
    assert manifest.skipped_multimodal_tensors == 1
    assert manifest.num_experts == 4

    model = HybridMoEModel.from_zmoe(out_zmoe, memory_budget_gb=4.0)
    logits = model.forward([1, 2, 3])
    assert logits.shape == (3, 64)


def test_qwen4_exp_text_4stream_ple_mtp_stage_packer_and_int4_dense(tmp_path: Path) -> None:
    """End-to-end verification of `qwen4_exp_text` (`Qwen3.8-Flash-Next`), INT4 dense trunk, PLE, MTP, & StagePacker."""
    from zeromoe.slab_format import PrepackedInt4Weight, load_dense_trunk
    from zeromoe.speculate import CascadedSpecEngine
    from zeromoe.speculate.mtp_dflash import StaircaseConfidenceGate

    hf_dir = tmp_path / "hf_qwen38_mini"
    hf_dir.mkdir()
    h_dim = 512  # >= 512 so 4-bit Group-64 dense trunk quantization triggers!
    inter_dim = 128
    vocab = 128
    num_e = 8
    top_k = 2
    hc_count = 4
    hc_w = hc_count * h_dim
    hc_low = 64
    ple_heads = 4  # (ngram_size=3 - 1) * heads_per_ngram=2
    ple_hdim = 64  # multiple of 32 for q4_g32
    ple_dim = ple_heads * ple_hdim

    cfg = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_experts": num_e,
            "num_experts_per_tok": top_k,
            "hidden_size": h_dim,
            "moe_intermediate_size": inter_dim,
            "vocab_size": vocab,
            "hc_count": hc_count,
            "hc_lowrank": hc_low,
            "head_dim": 64,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "indexer_n_heads": 2,
            "indexer_head_dim": 64,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ple_conv_kernel_size": 4,
            "ple_layer_ids": [2],
            "eos_token_id": 2,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000},
            "mtp": {"rope_theta": 10000000, "num_hidden_layers": 1},
        },
        "quantization": {"group_size": 32, "bits": 4},
    }
    (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = np.random.default_rng(2026)

    def _rn(shape: tuple[int, ...], scale: float = 0.04) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float16)

    tensors: dict[str, np.ndarray] = {
        "vision_tower.patch_embed.proj.weight": _rn((16, 16)),
        "language_model.model.embed_tokens.weight": _rn((vocab, h_dim)),
        "language_model.lm_head.weight": _rn((vocab, h_dim)),
        "language_model.model.hyper_connection_mixer.hc_norm.weight": np.zeros((hc_w,), dtype=np.float16),
        "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight": _rn((hc_low, hc_w)),
        "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight": _rn((hc_w, hc_low)),
    }

    def _add_hc(pfx: str) -> None:
        tensors[f"{pfx}.hc_norm.weight"] = np.zeros((hc_w,), dtype=np.float16)
        tensors[f"{pfx}.input_mix_weight_down.weight"] = _rn((hc_low, hc_w))
        tensors[f"{pfx}.input_mix_weight_up.weight"] = _rn((hc_w, hc_low))
        tensors[f"{pfx}.block_inject_weight.weight"] = _rn((hc_count, hc_w))

    def _pack_mlx_g32(arr_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lead = arr_f32.shape[:-1]
        in_d = arr_f32.shape[-1]
        grp = arr_f32.reshape(*lead, in_d // 32, 32)
        bi = grp.min(axis=-1).astype(np.float16)
        sc = np.maximum((grp.max(axis=-1) - bi.astype(np.float32)) / 15.0, 1e-4).astype(np.float16)
        qn = np.clip(
            np.round((grp - bi[..., None].astype(np.float32)) / sc[..., None].astype(np.float32)), 0, 15
        ).astype(np.uint32)
        qw = qn.reshape(*lead, in_d // 8, 8)
        shifts = np.arange(8, dtype=np.uint32) * 4
        packed = np.bitwise_or.reduce(qw << shifts, axis=-1).astype(np.uint32)
        return packed, sc, bi

    for l_i in range(2):
        lp = f"language_model.model.layers.{l_i}"
        _add_hc(f"{lp}.attn_hyper_connection")
        _add_hc(f"{lp}.mlp_hyper_connection")
        if l_i == 0:
            qkv_d = 2 * (4 * 64) + 8 * 64
            z_d = 8 * 64
            tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = _rn((qkv_d, h_dim))
            tensors[f"{lp}.linear_attn.in_proj_z.weight"] = _rn((z_d, h_dim))
            tensors[f"{lp}.linear_attn.in_proj_a.weight"] = _rn((8, h_dim))
            tensors[f"{lp}.linear_attn.in_proj_b.weight"] = _rn((8, h_dim))
            tensors[f"{lp}.linear_attn.conv1d.weight"] = _rn((qkv_d, 1, 4))
            tensors[f"{lp}.linear_attn.norm.weight"] = np.ones((64,), dtype=np.float16)
            tensors[f"{lp}.linear_attn.out_proj.weight"] = _rn((h_dim, z_d))
            tensors[f"{lp}.linear_attn.dt_bias"] = np.zeros((8,), dtype=np.float32)
            tensors[f"{lp}.linear_attn.A_log"] = np.zeros((8,), dtype=np.float32)
        else:
            tensors[f"{lp}.self_attn.q_proj.weight"] = _rn((8 * 128, h_dim))
            tensors[f"{lp}.self_attn.k_proj.weight"] = _rn((2 * 64, h_dim))
            tensors[f"{lp}.self_attn.v_proj.weight"] = _rn((2 * 64, h_dim))
            tensors[f"{lp}.self_attn.o_proj.weight"] = _rn((h_dim, 8 * 64))
            tensors[f"{lp}.self_attn.q_norm.weight"] = np.zeros((64,), dtype=np.float16)
            tensors[f"{lp}.self_attn.k_norm.weight"] = np.zeros((64,), dtype=np.float16)
            tensors[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = _rn(((2 + 1) * 64, h_dim))
            tensors[f"{lp}.self_attn.indexer.q_layernorm.weight"] = np.zeros((64,), dtype=np.float16)
            tensors[f"{lp}.self_attn.indexer.k_layernorm.weight"] = np.zeros((64,), dtype=np.float16)

            # Layer 1 PLE (`ple_layer_ids = [2]`) with 2 MLX 4-bit Group-32 shards!
            tensors[f"{lp}.ple.key_proj.weight"] = _rn((hc_w, ple_dim))
            tensors[f"{lp}.ple.value_proj.weight"] = _rn((h_dim, ple_dim))
            tensors[f"{lp}.ple.norm_key.weight"] = np.zeros((hc_w,), dtype=np.float16)
            tensors[f"{lp}.ple.norm_query.weight"] = np.zeros((hc_w,), dtype=np.float16)
            tensors[f"{lp}.ple.norm_conv.weight"] = np.zeros((hc_w,), dtype=np.float16)
            tensors[f"{lp}.ple.conv1d.weight"] = _rn((hc_w, 1, 4))
            tensors[f"{lp}.ple.ple_embedding.layer_multipliers"] = np.array(
                [0x517CC1B727220A95, 0x2545F4914F6CDD1D, 0x14057B7EF767814F], dtype=np.int64
            )
            tensors[f"{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"] = np.array([16, 16, 16, 16], dtype=np.int64)
            tensors[f"{lp}.ple.ple_embedding.ngram_heads_offsets"] = np.array([0, 16, 32, 48], dtype=np.int64)
            for p_i in range(2):
                pq, ps, pb = _pack_mlx_g32((rng.standard_normal((32, ple_hdim)) * 0.05).astype(np.float32))
                tensors[f"{lp}.ple.ple_embedding.ngram_embedding.shards.{p_i}.weight"] = pq
                tensors[f"{lp}.ple.ple_embedding.ngram_embedding.shards.{p_i}.scales"] = ps
                tensors[f"{lp}.ple.ple_embedding.ngram_embedding.shards.{p_i}.biases"] = pb

        tensors[f"{lp}.mlp.gate.weight"] = _rn((num_e, h_dim))
        tensors[f"{lp}.mlp.shared_expert_gate.weight"] = _rn((1, h_dim))
        tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = _rn((inter_dim, h_dim))
        tensors[f"{lp}.mlp.shared_expert.up_proj.weight"] = _rn((inter_dim, h_dim))
        tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = _rn((h_dim, inter_dim))

        # 3D MLX switch_mlp with group_size=32 -> exercises Rust `py_repack_mlx_q4_switch_layer`!
        for proj_n, shp in (
            ("gate_proj", (num_e, inter_dim, h_dim)),
            ("up_proj", (num_e, inter_dim, h_dim)),
            ("down_proj", (num_e, h_dim, inter_dim)),
        ):
            sq, ss, sb = _pack_mlx_g32((rng.standard_normal(shp) * 0.04).astype(np.float32))
            tensors[f"{lp}.mlp.switch_mlp.{proj_n}.weight"] = sq
            tensors[f"{lp}.mlp.switch_mlp.{proj_n}.scales"] = ss
            tensors[f"{lp}.mlp.switch_mlp.{proj_n}.biases"] = sb

    # Full 4-stream `mtp.*` decoder block
    tensors["mtp.pre_fc_norm_embedding.weight"] = np.zeros((h_dim,), dtype=np.float16)
    tensors["mtp.pre_fc_norm_hidden.weight"] = np.zeros((hc_w,), dtype=np.float16)
    tensors["mtp.fc_embedding.weight"] = _rn((h_dim, h_dim))
    tensors["mtp.fc_hidden.weight"] = _rn((h_dim, h_dim))
    tensors["mtp.hyper_connection_mixer.hc_norm.weight"] = np.full((hc_w,), 2.5, dtype=np.float16)  # >0.35 mean!
    tensors["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = _rn((hc_low, hc_w))
    tensors["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = _rn((hc_w, hc_low))
    _add_hc("mtp.layers.0.attn_hyper_connection")
    _add_hc("mtp.layers.0.mlp_hyper_connection")
    tensors["mtp.layers.0.self_attn.q_proj.weight"] = _rn((8 * 128, h_dim))
    tensors["mtp.layers.0.self_attn.k_proj.weight"] = _rn((2 * 64, h_dim))
    tensors["mtp.layers.0.self_attn.v_proj.weight"] = _rn((2 * 64, h_dim))
    tensors["mtp.layers.0.self_attn.o_proj.weight"] = _rn((h_dim, 8 * 64))
    tensors["mtp.layers.0.self_attn.q_norm.weight"] = np.zeros((64,), dtype=np.float16)
    tensors["mtp.layers.0.self_attn.k_norm.weight"] = np.zeros((64,), dtype=np.float16)
    tensors["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"] = _rn(((2 + 1) * 64, h_dim))
    tensors["mtp.layers.0.self_attn.indexer.q_layernorm.weight"] = np.zeros((64,), dtype=np.float16)
    tensors["mtp.layers.0.self_attn.indexer.k_layernorm.weight"] = np.zeros((64,), dtype=np.float16)
    tensors["mtp.layers.0.mlp.gate.weight"] = _rn((num_e, h_dim))
    tensors["mtp.layers.0.mlp.shared_expert_gate.weight"] = _rn((1, h_dim))
    tensors["mtp.layers.0.mlp.shared_expert.gate_proj.weight"] = _rn((inter_dim, h_dim))
    tensors["mtp.layers.0.mlp.shared_expert.up_proj.weight"] = _rn((inter_dim, h_dim))
    tensors["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = _rn((h_dim, inter_dim))
    tensors["mtp.layers.0.mlp.experts.gate_up_proj"] = _rn((num_e, 2 * inter_dim, h_dim))
    tensors["mtp.layers.0.mlp.experts.down_proj"] = _rn((num_e, h_dim, inter_dim))

    save_file(tensors, str(hf_dir / "model.safetensors"))
    out_zmoe = tmp_path / "qwen38_out.zmoe"
    manifest = convert_hf_checkpoint_to_zmoe(hf_dir, out_zmoe, hi_only=True)
    assert manifest.has_ple_table is True
    assert manifest.ple_format == "q4_g32"
    assert manifest.has_native_mtp is True
    assert (out_zmoe / "mtp_slab" / "experts_hi.bin").exists()

    # Verify 4-bit dense trunk PrepackedInt4Weight storage
    loaded_dense = load_dense_trunk(out_zmoe)
    assert isinstance(loaded_dense["embed_tokens.weight"], PrepackedInt4Weight)
    assert isinstance(loaded_dense["lm_head.weight"], PrepackedInt4Weight)
    assert isinstance(loaded_dense["layers.0.mixer.in_proj.weight"], PrepackedInt4Weight)

    for backend in ("mlx", "torch"):
        if backend == "mlx" and not HAS_MLX:
            continue
        if backend == "torch" and not HAS_TORCH:
            continue

        # Cold-SSD Mode B (`hi_only=True`: exercises zero-copy `direct_arena` on MLX & `PyStageBankPacker` on Torch)
        m_ssd = HybridMoEModel.from_zmoe(out_zmoe, cold_ssd=True, policy="auto", backend=backend)
        assert m_ssd.is_mode_a is False
        assert m_ssd.q38_ple_layer is not None
        assert m_ssd.mtp_weights is not None and m_ssd.mtp_weights.kind == "qwen38_4stream"
        if backend == "mlx":
            assert m_ssd.pool.use_direct_arena is True
            assert m_ssd.pool.stage_packer is None
        else:
            assert m_ssd.pool.stage_packer is not None

        prompt = [4, 7, 11, 15, 4, 7, 11, 19, 23, 27]
        eng_1tok = CascadedSpecEngine(m_ssd, max_draft_tokens=0)
        res_1tok = eng_1tok.generate(prompt, max_new_tokens=10, use_radix_cache=False)

        # Force NativeMTP drafting (`base_threshold=0.0`) to exercise multi-token Qwen38PLE + GDN + QSA rollback!
        eng_spec = CascadedSpecEngine(
            m_ssd,
            max_draft_tokens=5,
            max_mtp_draft_tokens=3,
            enable_suffix_automaton=False,
            confidence_gate=StaircaseConfidenceGate(base_threshold=0.0, step_slope=0.0),
        )
        res_spec = eng_spec.generate(prompt, max_new_tokens=10, use_radix_cache=False)
        assert res_spec.mtp_drafted > 0
        assert res_spec.output_tokens == res_1tok.output_tokens

    # Verify unknown tensor triggers 100% Tensor Accounting Ledger failure!
    tensors["model.layers.0.mystery_unaccounted.weight"] = np.ones((4, 4), dtype=np.float16)
    save_file(tensors, str(hf_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="100% Tensor Accounting Ledger failure"):
        convert_hf_checkpoint_to_zmoe(hf_dir, tmp_path / "bad.zmoe")


def test_gdn_sigmoid_output_gate_cross_backend() -> None:
    """Verify Qwen3.8 `output_gate_type='sigmoid'` differs from `'silu'` and matches across MLX & PyTorch."""
    rng = np.random.default_rng(123)
    h, nh, dk, dv = 64, 4, 16, 16
    qkv_d = 3 * nh * dk
    in_w = (rng.standard_normal((qkv_d + nh * dv + 2 * nh, h)) * 0.1).astype(np.float16)
    conv_w = (rng.standard_normal((qkv_d, 1, 4)) * 0.1).astype(np.float16)
    out_n = np.ones((dv,), dtype=np.float16)
    out_p = (rng.standard_normal((h, nh * dv)) * 0.1).astype(np.float16)
    x_np = (rng.standard_normal((5, h)) * 0.2).astype(np.float16)

    outs: dict[tuple[str, str], np.ndarray] = {}
    for gate in ("silu", "sigmoid"):
        for backend in ("mlx", "torch"):
            if backend == "mlx" and not HAS_MLX:
                continue
            if backend == "torch" and not HAS_TORCH:
                continue
            m = GatedDeltaNetMixer(
                hidden_dim=h,
                num_heads=nh,
                head_k_dim=dk,
                head_v_dim=dv,
                in_proj_w=in_w,
                conv_w=conv_w,
                out_norm_w=out_n,
                out_proj_w=out_p,
                output_gate_type=gate,
                backend=backend,
                device="cpu" if backend == "torch" else None,
            )
            if backend == "mlx":
                import mlx.core as mx

                y = m.forward(mx.array(x_np))
                mx.eval(y)
                outs[(gate, backend)] = np.array(y, dtype=np.float32)
            else:
                import torch

                y = m.forward(torch.as_tensor(x_np))
                outs[(gate, backend)] = y.detach().float().numpy()

    for gate in ("silu", "sigmoid"):
        if (gate, "mlx") in outs and (gate, "torch") in outs:
            assert float(np.max(np.abs(outs[(gate, "mlx")] - outs[(gate, "torch")]))) < 5e-3
    b0 = "torch" if ("silu", "torch") in outs else "mlx"
    assert float(np.max(np.abs(outs[("silu", b0)] - outs[("sigmoid", b0)]))) > 1e-3


def test_rss_engine_lossless_parity_and_lut_extract(tmp_path: Path) -> None:
    """Verify `ResidentSubnetSpecEngine` matches 1-token greedy decoding and `_extract_hi2_from_hot4` LUT is exact."""
    from zeromoe.runtime.expert_pool import _BYTE_Q4_TO_HI2_LUT
    from zeromoe.speculate import ResidentSubnetSpecEngine

    rng = np.random.default_rng(99)
    q4 = rng.integers(0, 1 << 32, size=(32, 16), dtype=np.uint32)
    pair = q4.reshape(32, 8, 2)
    w0, w1 = pair[:, :, 0], pair[:, :, 1]
    ref = np.zeros((32, 8), dtype=np.uint32)
    for j in range(8):
        ref |= (((w0 >> (4 * j + 2)) & 0x3) << (2 * j)).astype(np.uint32)
        ref |= (((w1 >> (4 * j + 2)) & 0x3) << (16 + 2 * j)).astype(np.uint32)
    raw = np.ascontiguousarray(q4).view(np.uint8).reshape(32, 32, 2)
    got = (
        np.ascontiguousarray(
            _BYTE_Q4_TO_HI2_LUT[raw[:, :, 0]] | (_BYTE_Q4_TO_HI2_LUT[raw[:, :, 1]] << 4), dtype=np.uint8
        )
        .view(np.uint32)
        .reshape(32, 8)
    )
    assert np.array_equal(ref, got)

    slab_dir = tmp_path / "qwen4_rss.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    backend = "mlx" if HAS_MLX else "torch"
    model = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=8.0, policy="strict-int4", backend=backend)
    prompt = [5, 12, 33, 41]
    model.reset_cache()
    lg, _ = model.forward_with_hidden(prompt, last_logits_only=True)
    nxt = int(np.argmax(np.array(lg[-1]) if backend == "mlx" else lg[-1].detach().float().cpu().numpy()))
    ref_out = [nxt]
    for _ in range(9):
        lg = model.forward([nxt])
        nxt = int(np.argmax(np.array(lg[-1]) if backend == "mlx" else lg[-1].detach().float().cpu().numpy()))
        ref_out.append(nxt)

    eng = ResidentSubnetSpecEngine(model, draft_k=3, draft_mode="drop")
    res = eng.generate(prompt, max_new_tokens=10)
    assert res.output_tokens == ref_out


def test_ple_direct_nocache_clock_cache_and_nvme_dma_throttling(tmp_path: Path) -> None:
    from zeromoe._rs import PyAlignedArena, PyDirectArenaPrefetcher, PyPleMmapTable

    ple_path = tmp_path / "ple_test.bin"
    row_bytes = 40  # head_dim=64: 32B q4 + 4B scale + 4B bias
    num_rows = 1024
    rng = np.random.default_rng(19)
    raw_rows = bytearray()
    for _ in range(num_rows):
        q = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
        sc = np.array([0.25, 0.50], dtype=np.float16).tobytes()
        zr = np.array([-0.5, 0.125], dtype=np.float16).tobytes()
        raw_rows.extend(q + sc + zr)
    ple_path.write_bytes(bytes(raw_rows))

    t_mmap = PyPleMmapTable(str(ple_path), row_bytes, direct_threshold_bytes=1 << 30)
    t_direct = PyPleMmapTable(str(ple_path), row_bytes, direct_threshold_bytes=1024, cache_budget_bytes=8192)
    assert t_mmap.is_direct_cached() is False
    assert t_direct.is_direct_cached() is True
    assert 0 < t_direct.cache_capacity_bytes() <= 32768

    ids = [1, 7, 13, 29, 7, 13]
    mults = [1315423911, 2654435761, 97531]
    h_vocab = [256, 256, 256, 256]
    h_off = [0, 256, 512, 768]
    b_m, hist_m = t_mmap.gather_qwen38_q4_g32_f16(ids, [2, 3], 0, 2, 64, mults, h_vocab, h_off)
    b_d, hist_d = t_direct.gather_qwen38_q4_g32_f16(ids, [2, 3], 0, 2, 64, mults, h_vocab, h_off)
    assert hist_m == hist_d
    assert b_m == b_d

    # Verify DMA pacing (`max_inflight_pread_bytes`) chunks multi-expert background pread cleanly
    slab_bin = tmp_path / "dma_pace.bin"
    rec_b = 4096
    slab_bin.write_bytes(b"".join(bytes([i * 17 & 0xFF]) * rec_b for i in range(16)))
    dpf = PyDirectArenaPrefetcher(str(slab_bin), 2, 8, rec_b, nocache=True)
    dpf.set_max_inflight_pread_bytes(8192)  # 2 experts per wave
    assert dpf.max_inflight_pread_bytes() == 8192
    arena = PyAlignedArena(6, rec_b)
    dpf.submit(arena, [(0, 1, 0), (0, 3, 1), (1, 2, 2), (1, 5, 3), (1, 7, 4)])
    assert dpf.wait() == 5 * rec_b


def test_fused_4stream_mhc_apply_and_read_next_matches_split_across_backends() -> None:
    from zeromoe.blocks.router_residual import FourStreamGatedResidual

    rng = np.random.default_rng(2026)
    c, h, low = 4, 64, 16
    w_a = (rng.standard_normal((c * h,)) * 0.05).astype(np.float32)
    d_a = (rng.standard_normal((low, c * h)) * 0.05).astype(np.float32)
    u_a = (rng.standard_normal((c * h, low)) * 0.05).astype(np.float32)
    i_a = (rng.standard_normal((c, c * h)) * 0.05).astype(np.float32)

    w_b = (rng.standard_normal((c * h,)) * 0.05).astype(np.float32)
    d_b = (rng.standard_normal((low, c * h)) * 0.05).astype(np.float32)
    u_b = (rng.standard_normal((c * h, low)) * 0.05).astype(np.float32)
    i_b = (rng.standard_normal((c, c * h)) * 0.05).astype(np.float32)

    hyp_np = rng.standard_normal((5, c, h)).astype(np.float32) * 0.4
    blk_np = rng.standard_normal((5, h)).astype(np.float32) * 0.4
    inj_np = rng.uniform(0.2, 1.5, size=(5, c)).astype(np.float32)

    if HAS_TORCH:
        import torch

        devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devs:
            gr_a = FourStreamGatedResidual(
                hc_norm_w=w_a, input_mix_down_w=d_a, input_mix_up_w=u_a, block_inject_w=i_a, backend="torch", device=dev
            )
            gr_b = FourStreamGatedResidual(
                hc_norm_w=w_b, input_mix_down_w=d_b, input_mix_up_w=u_b, block_inject_w=i_b, backend="torch", device=dev
            )
            gr_final = FourStreamGatedResidual(
                hc_norm_w=w_b,
                input_mix_down_w=d_b,
                input_mix_up_w=u_b,
                block_inject_w=None,
                backend="torch",
                device=dev,
            )
            dt = gr_a.hc_norm_w.dtype
            hyp_t = torch.tensor(hyp_np, device=dev, dtype=dt)
            blk_t = torch.tensor(blk_np, device=dev, dtype=dt)
            inj_t = torch.tensor(inj_np, device=dev, dtype=dt)

            h_ref = gr_a.apply(hyp_t, blk_t, inj_t)
            mix_ref, inj_b_ref = gr_b.read(h_ref)
            h_fus, mix_fus, inj_b_fus = gr_a.apply_and_read_next(hyp_t, blk_t, inj_t, gr_b)
            assert float((h_ref.float() - h_fus.float()).abs().max().item()) < 1e-3
            assert float((mix_ref.float() - mix_fus.float()).abs().max().item()) < 1e-3
            assert inj_b_ref is not None and inj_b_fus is not None
            assert float((inj_b_ref.float() - inj_b_fus.float()).abs().max().item()) < 1e-3

            mix_f_ref, inj_f_ref = gr_final.read(h_ref)
            h_ff, mix_ff, inj_ff = gr_a.apply_and_read_next(hyp_t, blk_t, inj_t, gr_final)
            assert inj_f_ref is None and inj_ff is None
            assert float((h_ref.float() - h_ff.float()).abs().max().item()) < 1e-3
            assert float((mix_f_ref.float() - mix_ff.float()).abs().max().item()) < 1e-3

    if HAS_MLX:
        import mlx.core as mx

        gr_a_m = FourStreamGatedResidual(
            hc_norm_w=w_a, input_mix_down_w=d_a, input_mix_up_w=u_a, block_inject_w=i_a, backend="mlx"
        )
        gr_b_m = FourStreamGatedResidual(
            hc_norm_w=w_b, input_mix_down_w=d_b, input_mix_up_w=u_b, block_inject_w=i_b, backend="mlx"
        )
        hyp_m = mx.array(hyp_np.astype(np.float16))
        blk_m = mx.array(blk_np.astype(np.float16))
        inj_m = mx.array(inj_np.astype(np.float16))

        h_rm = gr_a_m.apply(hyp_m, blk_m, inj_m)
        mix_rm, inj_b_rm = gr_b_m.read(h_rm)
        h_fm, mix_fm, inj_b_fm = gr_a_m.apply_and_read_next(hyp_m, blk_m, inj_m, gr_b_m)
        mx.eval(h_rm, mix_rm, inj_b_rm, h_fm, mix_fm, inj_b_fm)
        assert float(np.max(np.abs(np.asarray(h_rm, dtype=np.float32) - np.asarray(h_fm, dtype=np.float32)))) < 1e-3
        assert float(np.max(np.abs(np.asarray(mix_rm, dtype=np.float32) - np.asarray(mix_fm, dtype=np.float32)))) < 1e-3
        assert (
            float(np.max(np.abs(np.asarray(inj_b_rm, dtype=np.float32) - np.asarray(inj_b_fm, dtype=np.float32))))
            < 1e-3
        )


@pytest.mark.skipif(not HAS_MLX, reason="MLX / Metal required")
def test_metal_simdgroup_matrix_2plus2_moe_matches_octa_and_per_slot(tmp_path: Path) -> None:
    import mlx.core as mx

    from zeromoe.kernels.apple_metal_moe import metal_moe_2plus2_forward

    slab = tmp_path / "simdmat_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="mlx", mix_hbm_hot_ratio=0.5)
    bank = model.blocks[0].moe.metal_bank
    assert bank is not None
    rng = np.random.default_rng(77)

    for m_tok in (4, 8, 40):
        x = mx.array(rng.standard_normal((m_tok, bank.hidden_dim)).astype(np.float16) * 0.3)
        eids = mx.array(rng.integers(0, 8, size=(m_tok, 4), dtype=np.int32))
        raw_w = rng.uniform(0.05, 0.5, size=(m_tok, 4)).astype(np.float32)
        raw_w /= raw_w.sum(axis=-1, keepdims=True)
        scores = mx.array(raw_w.astype(np.float16))

        out_ref = metal_moe_2plus2_forward(x, eids, scores, bank, force_per_slot=True)
        out_simd = metal_moe_2plus2_forward(x, eids, scores, bank, use_simdgroup_matrix=True)
        mx.eval(out_ref, out_simd)
        diff = float(np.max(np.abs(np.asarray(out_ref, dtype=np.float32) - np.asarray(out_simd, dtype=np.float32))))
        assert diff < 3e-3, f"m_tok={m_tok} max_diff={diff}"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_gdn_static_spec_ring_tree_wy_with_sigmoid_output_gate() -> None:
    import torch

    from zeromoe.blocks.gdn import GatedDeltaNetMixer, set_gdn_tree_wy_enabled

    rng = np.random.default_rng(1337)
    h_dim, num_h, num_kh, dk, dv = 64, 4, 2, 16, 16
    qkv_d = 2 * num_kh * dk + num_h * dv
    z_d = num_h * dv
    in_w = (rng.standard_normal((qkv_d + z_d + 2 * num_h, h_dim)) * 0.05).astype(np.float32)
    conv_w = (rng.standard_normal((qkv_d, 4)) * 0.08).astype(np.float32)
    on_w = np.ones((dv,), dtype=np.float32)
    op_w = (rng.standard_normal((h_dim, z_d)) * 0.05).astype(np.float32)
    dt_b = rng.uniform(-0.2, 0.2, size=(num_h,)).astype(np.float32)
    a_lg = rng.uniform(0.1, 1.0, size=(num_h,)).astype(np.float32)

    set_gdn_tree_wy_enabled(True)
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev in devs:
        g_ref = GatedDeltaNetMixer(
            hidden_dim=h_dim,
            num_heads=num_h,
            num_k_heads=num_kh,
            head_k_dim=dk,
            head_v_dim=dv,
            in_proj_w=in_w,
            conv_w=conv_w,
            out_norm_w=on_w,
            out_proj_w=op_w,
            dt_bias=dt_b,
            a_log=a_lg,
            conv_kernel=4,
            output_gate_type="sigmoid",
            backend="torch",
            device=dev,
        )
        g_spec = GatedDeltaNetMixer(
            hidden_dim=h_dim,
            num_heads=num_h,
            num_k_heads=num_kh,
            head_k_dim=dk,
            head_v_dim=dv,
            in_proj_w=in_w,
            conv_w=conv_w,
            out_norm_w=on_w,
            out_proj_w=op_w,
            dt_bias=dt_b,
            a_log=a_lg,
            conv_kernel=4,
            output_gate_type="sigmoid",
            backend="torch",
            device=dev,
        )
        g_spec.enable_static_spec_ring(8)
        dt = g_ref._torch_dtype
        pref = torch.tensor(rng.standard_normal((6, h_dim)) * 0.4, device=dev, dtype=dt)
        draft = torch.tensor(rng.standard_normal((5, h_dim)) * 0.4, device=dev, dtype=dt)

        _ = g_ref.forward(pref)
        _ = g_spec.forward(pref)

        y_r0 = g_ref.forward(draft[0:1])
        y_r1 = g_ref.forward(draft[1:2])

        g_spec.begin_speculative(save_base_state=False)
        y_s = g_spec.forward(draft)
        g_spec.commit_speculative(2, 5)

        assert float((y_s[0:1].float() - y_r0.float()).abs().max().item()) < 2e-3
        assert float((y_s[1:2].float() - y_r1.float()).abs().max().item()) < 2e-3
        assert float((g_spec._state - g_ref._state).abs().max().item()) < 1e-4
        assert float((g_spec._conv_buf.float() - g_ref._conv_buf.float()).abs().max().item()) < 1e-4
