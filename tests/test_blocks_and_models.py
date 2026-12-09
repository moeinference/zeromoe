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


def test_all_six_model_specs_registered() -> None:
    assert len(ALL_SPECS) == 6
    assert resolve_model_spec("qwen4_moe").mixer_cycle == ("gdn", "gdn", "gdn", "qsa")
    assert resolve_model_spec("qwen3_8_flash_next").has_ple_memory is True
    assert resolve_model_spec("qwen3_6_moe").mixer_cycle == ("gdn", "gdn", "gdn", "gqa")
    assert resolve_model_spec("qwen3_moe").mixer_cycle == ("gqa",)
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

    # Verify unknown tensor triggers 100% Tensor Accounting Ledger failure!
    tensors["model.layers.0.mystery_unaccounted.weight"] = np.ones((4, 4), dtype=np.float16)
    save_file(tensors, str(hf_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="100% Tensor Accounting Ledger failure"):
        convert_hf_checkpoint_to_zmoe(hf_dir, tmp_path / "bad.zmoe")
