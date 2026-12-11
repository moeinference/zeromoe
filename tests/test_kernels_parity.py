"""Parity & sentinel tests for Progressive `2+2` Bit-Plane Apple Metal and CUDA Triton kernels."""

from __future__ import annotations

import numpy as np
import pytest

from zeromoe import py_dequant_cold_hi2_g64, py_dequant_int4_g64, py_merge_hi_lo_to_int4, py_pack_2plus2_g64
from zeromoe.kernels import (
    HAS_MLX,
    HAS_TORCH,
    Cuda2Plus2LayerBank,
    CudaTwoStreamMoERunner,
    build_metal_bank_from_numpy,
    metal_moe_2plus2_forward,
    reference_2plus2_moe_pytorch,
)


def _make_2plus2_test_experts(num_e: int, k_dim: int, n_dim: int, is_hot_mask: np.ndarray):
    rng = np.random.default_rng(77)
    hot_list = []
    cold_list = []
    deq_w13: list[np.ndarray] = []
    deq_w2: list[np.ndarray] = []

    for e in range(num_e):
        w13 = (rng.standard_normal((2 * n_dim, k_dim)) * 0.05).astype(np.float32)
        w2 = (rng.standard_normal((k_dim, n_dim)) * 0.05).astype(np.float32)
        hi13, lo13, s13, z13 = py_pack_2plus2_g64(w13.tobytes(), 2 * n_dim, k_dim)
        hi2, lo2, s2, z2 = py_pack_2plus2_g64(w2.tobytes(), k_dim, n_dim)

        if is_hot_mask[e]:
            q4_13 = py_merge_hi_lo_to_int4(hi13, lo13)
            q4_2 = py_merge_hi_lo_to_int4(hi2, lo2)
            hot_list.append(
                (
                    np.frombuffer(q4_13, dtype=np.uint32).reshape(2 * n_dim, k_dim // 8),
                    np.frombuffer(s13, dtype=np.float16).reshape(2 * n_dim, k_dim // 64),
                    np.frombuffer(z13, dtype=np.float16).reshape(2 * n_dim, k_dim // 64),
                    np.frombuffer(q4_2, dtype=np.uint32).reshape(k_dim, n_dim // 8),
                    np.frombuffer(s2, dtype=np.float16).reshape(k_dim, n_dim // 64),
                    np.frombuffer(z2, dtype=np.float16).reshape(k_dim, n_dim // 64),
                )
            )
            deq_w13.append(
                np.frombuffer(py_dequant_int4_g64(q4_13, s13, z13, 2 * n_dim, k_dim), dtype=np.float32).reshape(
                    2 * n_dim, k_dim
                )
            )
            deq_w2.append(
                np.frombuffer(py_dequant_int4_g64(q4_2, s2, z2, k_dim, n_dim), dtype=np.float32).reshape(k_dim, n_dim)
            )
        else:
            cold_list.append(
                (
                    np.frombuffer(hi13, dtype=np.uint32).reshape(2 * n_dim, k_dim // 16),
                    np.frombuffer(s13, dtype=np.float16).reshape(2 * n_dim, k_dim // 64),
                    np.frombuffer(z13, dtype=np.float16).reshape(2 * n_dim, k_dim // 64),
                    np.frombuffer(hi2, dtype=np.uint32).reshape(k_dim, n_dim // 16),
                    np.frombuffer(s2, dtype=np.float16).reshape(k_dim, n_dim // 64),
                    np.frombuffer(z2, dtype=np.float16).reshape(k_dim, n_dim // 64),
                )
            )
            deq_w13.append(
                np.frombuffer(py_dequant_cold_hi2_g64(hi13, s13, z13, 2 * n_dim, k_dim), dtype=np.float32).reshape(
                    2 * n_dim, k_dim
                )
            )
            deq_w2.append(
                np.frombuffer(py_dequant_cold_hi2_g64(hi2, s2, z2, k_dim, n_dim), dtype=np.float32).reshape(
                    k_dim, n_dim
                )
            )

    return hot_list, cold_list, deq_w13, deq_w2


def _numpy_moe_ref(
    x: np.ndarray,
    ids: np.ndarray,
    scores: np.ndarray,
    deq_w13: list[np.ndarray],
    deq_w2: list[np.ndarray],
    n_dim: int,
) -> np.ndarray:
    m_tok, k_dim = x.shape
    out = np.zeros((m_tok, k_dim), dtype=np.float32)
    for m in range(m_tok):
        for s in range(ids.shape[1]):
            eid = int(ids[m, s])
            sc = float(scores[m, s])
            if eid < 0 or sc == 0.0:
                continue
            gu = deq_w13[eid] @ x[m]
            gate, up = gu[:n_dim], gu[n_dim:]
            act = (gate / (1.0 + np.exp(-gate))) * up
            out[m] += (deq_w2[eid] @ act) * sc
    return out


@pytest.mark.skipif(not HAS_MLX, reason="Requires Apple Silicon MLX Metal")
@pytest.mark.parametrize("m_tok", [1, 8])
def test_apple_metal_2plus2_inline_quad_and_per_slot_parity(m_tok: int) -> None:
    import mlx.core as mx

    num_e, k_dim, n_dim, top_k = 12, 256, 128, 4
    is_hot = np.array([True, False, True, False, True, False, False, True, False, False, True, False])
    hot_l, cold_l, deq_w13, deq_w2 = _make_2plus2_test_experts(num_e, k_dim, n_dim, is_hot)
    bank = build_metal_bank_from_numpy(is_hot, hot_l, cold_l, k_dim, n_dim)

    rng = np.random.default_rng(100 + m_tok)
    x_np = (rng.standard_normal((m_tok, k_dim)) * 0.5).astype(np.float16).astype(np.float32)
    # Include duplicate expert hits across tokens (exercises quad-leader coalescing!) AND -1 pruned sentinel!
    ids_np = rng.integers(0, num_e, size=(m_tok, top_k), dtype=np.int32)
    ids_np[0, -1] = -1
    if m_tok > 2:
        ids_np[1, 0] = ids_np[0, 0]
        ids_np[2, 0] = ids_np[0, 0]
        ids_np[3, 0] = ids_np[0, 0]
    sc_np = np.full((m_tok, top_k), 0.25, dtype=np.float16).astype(np.float32)
    sc_np[0, -1] = 0.0

    ref = _numpy_moe_ref(x_np, ids_np, sc_np, deq_w13, deq_w2, n_dim)
    y_quad = metal_moe_2plus2_forward(
        mx.array(x_np.astype(np.float16)),
        mx.array(ids_np),
        mx.array(sc_np.astype(np.float16)),
        bank,
        force_per_slot=False,
    )
    y_slot = metal_moe_2plus2_forward(
        mx.array(x_np.astype(np.float16)),
        mx.array(ids_np),
        mx.array(sc_np.astype(np.float16)),
        bank,
        force_per_slot=True,
    )
    mx.eval(y_quad, y_slot)

    err_quad = float(np.max(np.abs(np.array(y_quad, dtype=np.float32) - ref)))
    err_slot = float(np.max(np.abs(np.array(y_slot, dtype=np.float32) - ref)))
    assert err_quad < 1.5e-2, f"Metal inline_quad max err: {err_quad}"
    assert err_slot < 1.5e-2, f"Metal per_slot max err: {err_slot}"


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_cuda_or_cpu_2plus2_reference_and_triton_runner() -> None:
    import torch

    num_e, k_dim, n_dim, top_k = 8, 256, 128, 4
    is_hot = np.array([True, True, False, False, True, False, False, True])
    hot_l, cold_l, deq_w13, deq_w2 = _make_2plus2_test_experts(num_e, k_dim, n_dim, is_hot)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmap = []
    h_i, c_i = 0, 0
    for b in is_hot:
        if b:
            tmap.append(h_i)
            h_i += 1
        else:
            tmap.append(-(c_i + 2))
            c_i += 1

    def _stk(lst, idx, dt):
        arr = np.stack([it[idx] for it in lst], axis=0)
        if dt == torch.int32:
            arr = arr.view(np.int32)
        return torch.as_tensor(arr, device=dev, dtype=dt).contiguous()

    bank = Cuda2Plus2LayerBank(
        tier_map=torch.tensor(tmap, device=dev, dtype=torch.int32),
        hot_w13=_stk(hot_l, 0, torch.int32),
        hot_s13=_stk(hot_l, 1, torch.float16),
        hot_z13=_stk(hot_l, 2, torch.float16),
        hot_w2=_stk(hot_l, 3, torch.int32),
        hot_s2=_stk(hot_l, 4, torch.float16),
        hot_z2=_stk(hot_l, 5, torch.float16),
        cold_w13=_stk(cold_l, 0, torch.int32),
        cold_s13=_stk(cold_l, 1, torch.float16),
        cold_z13=_stk(cold_l, 2, torch.float16),
        cold_w2=_stk(cold_l, 3, torch.int32),
        cold_s2=_stk(cold_l, 4, torch.float16),
        cold_z2=_stk(cold_l, 5, torch.float16),
        hidden_dim=k_dim,
        inter_dim=n_dim,
    )

    rng = np.random.default_rng(55)
    x_np = (rng.standard_normal((6, k_dim)) * 0.5).astype(np.float16).astype(np.float32)
    ids_np = np.array(
        [[0, 2, 3, -1], [0, 1, 2, 5], [4, 5, 6, 7], [0, 3, 5, 7], [1, 2, 6, 7], [0, 2, 4, 6]],
        dtype=np.int32,
    )
    sc_np = np.full((6, top_k), 0.25, dtype=np.float16).astype(np.float32)
    sc_np[0, 3] = 0.0

    ref_np = _numpy_moe_ref(x_np, ids_np, sc_np, deq_w13, deq_w2, n_dim)
    runner = CudaTwoStreamMoERunner(device=dev)
    y_out = runner.forward(
        torch.tensor(x_np, device=dev, dtype=torch.float16),
        torch.tensor(ids_np, device=dev, dtype=torch.int32),
        torch.tensor(sc_np, device=dev, dtype=torch.float16),
        bank,
        deterministic=True,
    )
    err = float(np.max(np.abs(y_out.float().cpu().numpy() - ref_np)))
    assert err < 1.5e-2
    _ = reference_2plus2_moe_pytorch


@pytest.mark.skipif(not HAS_MLX, reason="Requires Apple Silicon MLX Metal")
def test_apple_metal_direct_arena_zero_copy_mode_b_parity(tmp_path) -> None:
    import json

    import mlx.core as mx
    from safetensors.numpy import save_file

    from zeromoe.blocks import MoERouter, SharedExpertFFN, TieredMoELayer
    from zeromoe.checkpoints import convert_hf_checkpoint_to_zmoe
    from zeromoe.runtime.expert_pool import TieredExpertPool

    hf_dir = tmp_path / "hf_tiny"
    hf_dir.mkdir()
    k_dim, n_dim, num_e, top_k = 128, 64, 12, 4
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "num_hidden_layers": 1,
                "num_experts": num_e,
                "num_experts_per_tok": top_k,
                "hidden_size": k_dim,
                "moe_intermediate_size": n_dim,
            }
        ),
        encoding="utf-8",
    )
    rng = np.random.default_rng(2026)
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((64, k_dim)) * 0.05).astype(np.float16),
        "model.norm.weight": np.ones((k_dim,), dtype=np.float16),
        "lm_head.weight": (rng.standard_normal((64, k_dim)) * 0.05).astype(np.float16),
        "model.layers.0.input_layernorm.weight": np.ones((k_dim,), dtype=np.float16),
        "model.layers.0.post_attention_layernorm.weight": np.ones((k_dim,), dtype=np.float16),
        "model.layers.0.self_attn.q_proj.weight": (rng.standard_normal((k_dim, k_dim)) * 0.05).astype(np.float16),
        "model.layers.0.self_attn.k_proj.weight": (rng.standard_normal((k_dim, k_dim)) * 0.05).astype(np.float16),
        "model.layers.0.self_attn.v_proj.weight": (rng.standard_normal((k_dim, k_dim)) * 0.05).astype(np.float16),
        "model.layers.0.self_attn.o_proj.weight": (rng.standard_normal((k_dim, k_dim)) * 0.05).astype(np.float16),
        "model.layers.0.mlp.gate.weight": (rng.standard_normal((num_e, k_dim)) * 0.2).astype(np.float16),
    }
    for e in range(num_e):
        p = f"model.layers.0.mlp.experts.{e}."
        tensors[p + "gate_proj.weight"] = (rng.standard_normal((n_dim, k_dim)) * 0.08).astype(np.float16)
        tensors[p + "up_proj.weight"] = (rng.standard_normal((n_dim, k_dim)) * 0.08).astype(np.float16)
        tensors[p + "down_proj.weight"] = (rng.standard_normal((k_dim, n_dim)) * 0.08).astype(np.float16)
    save_file(tensors, str(hf_dir / "model.safetensors"))

    slab_dir = tmp_path / "tiny.zmoe"
    convert_hf_checkpoint_to_zmoe(hf_dir, slab_dir)

    router_w = tensors["model.layers.0.mlp.gate.weight"].astype(np.float32)
    sh_w13 = (rng.standard_normal((2 * n_dim, k_dim)) * 0.05).astype(np.float16)
    sh_w2 = (rng.standard_normal((k_dim, n_dim)) * 0.05).astype(np.float16)

    pool_ref = TieredExpertPool(
        slab_dir, hot_slots_per_layer=2, warm_slots_per_layer=3, use_direct_arena=False, nocache_ssd=True
    )
    pool_dir = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=2,
        warm_slots_per_layer=3,
        use_direct_arena=True,
        direct_arena_slots=32,
        nocache_ssd=True,
    )
    layer_ref = TieredMoELayer(
        layer_idx=0,
        router=MoERouter(router_w, top_k=top_k, backend="mlx"),
        pool=pool_ref,
        shared_expert=SharedExpertFFN(sh_w13, sh_w2, backend="mlx"),
        backend="mlx",
    )
    layer_dir = TieredMoELayer(
        layer_idx=0,
        router=MoERouter(router_w, top_k=top_k, backend="mlx"),
        pool=pool_dir,
        shared_expert=SharedExpertFFN(sh_w13, sh_w2, backend="mlx"),
        backend="mlx",
    )

    for m_tok in (1, 4, 32):
        x_np = (rng.standard_normal((m_tok, k_dim)) * 0.5).astype(np.float16)
        x_mx = mx.array(x_np)
        y_ref = layer_ref.forward(x_mx)
        y_dir = layer_dir.forward(x_mx)
        mx.eval(y_ref, y_dir)
        max_diff = float(np.max(np.abs(np.array(y_ref, dtype=np.float32) - np.array(y_dir, dtype=np.float32))))
        assert max_diff < 1e-2, f"Direct arena mismatch for M={m_tok}: {max_diff}"

    # Verify repeat execution hits the zero-copy direct_arena LRU with 0 extra NVMe bytes read!
    bytes_before = pool_dir.telemetry.nvme_bytes_read
    y_cached = layer_dir.forward(x_mx)
    mx.eval(y_cached)
    assert pool_dir.telemetry.nvme_bytes_read == bytes_before

