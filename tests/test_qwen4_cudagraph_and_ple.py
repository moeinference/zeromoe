"""Unit tests for Qwen4-35B-A3B Whole-Model CUDAGraph building blocks (4-stream HC, QSA static KV, PLE GPU ring)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from zeromoe.blocks.aux_memory import Qwen38PLELayer
from zeromoe.blocks.qsa import QwenSparseAttentionMixer
from zeromoe.blocks.router_residual import FourStreamGatedResidual
from zeromoe.checkpoints.shard_reader import pack_ple_q4_g32_rows, quantize_ple_rows_q4_g32
from zeromoe.kernels import HAS_TORCH
from zeromoe.speculate.expert_tree import SpecTreePlan

if HAS_TORCH:
    import torch


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_four_stream_hc_fused_down_inj_parity() -> None:
    rng = np.random.default_rng(7)
    h, c, r = 32, 4, 16
    w = c * h
    hc = FourStreamGatedResidual(
        hc_norm_w=rng.standard_normal(w).astype(np.float32) * 0.1,
        input_mix_down_w=rng.standard_normal((r, w)).astype(np.float32) * 0.1,
        input_mix_up_w=rng.standard_normal((w, r)).astype(np.float32) * 0.1,
        block_inject_w=rng.standard_normal((c, w)).astype(np.float32) * 0.1,
        num_streams=c,
        backend="torch",
        device="cpu",
    )
    assert hc._down_inj_wt is not None
    x = torch.randn((5, c, h), dtype=torch.float16)
    mixed_f, inj_f = hc.read(x)

    # Compare against unfused reference
    hc._down_inj_wt = None
    mixed_u, inj_u = hc.read(x)
    assert inj_f is not None and inj_u is not None
    assert torch.allclose(mixed_f, mixed_u, atol=1e-3)
    assert torch.allclose(inj_f, inj_u, atol=1e-3)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_qsa_static_kv_matches_eager_torch() -> None:
    rng = np.random.default_rng(11)
    h, nq, nkv, hd = 64, 4, 2, 16
    kw = dict(
        hidden_dim=h,
        num_q_heads=nq,
        num_kv_heads=nkv,
        head_dim=hd,
        q_proj_w=rng.standard_normal((nq * hd, h)).astype(np.float32) * 0.05,
        k_proj_w=rng.standard_normal((nkv * hd, h)).astype(np.float32) * 0.05,
        v_proj_w=rng.standard_normal((nkv * hd, h)).astype(np.float32) * 0.05,
        o_proj_w=rng.standard_normal((h, nq * hd)).astype(np.float32) * 0.05,
        index_qk_proj_w=rng.standard_normal(((2 + 1) * 16, h)).astype(np.float32) * 0.05,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=64,
        block_size=4,
        has_output_gate=False,
        backend="torch",
        device="cpu",
    )
    eager = QwenSparseAttentionMixer(**kw)
    static = QwenSparseAttentionMixer(**kw)
    static.enable_static_kv(64)

    x_prefill = torch.randn((8, h), dtype=torch.float16)
    x_step = torch.randn((1, h), dtype=torch.float16)
    y_e1 = eager.forward(x_prefill)
    y_s1 = static.forward(x_prefill)
    assert torch.allclose(y_e1, y_s1, atol=1e-3)

    y_e2 = eager.forward(x_step)
    y_s2 = static.forward(x_step)
    assert torch.allclose(y_e2, y_s2, atol=1e-3)
    assert torch.allclose(eager._idx_k_cache[:9], static._idx_k_cache[:9], atol=1e-3)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_qwen38_ple_gpu_ring_matches_eager_linear_and_tree(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    h, c, hd_ple, n_h = 32, 4, 32, 4
    n_rows = 64
    raw_table = rng.standard_normal((n_rows, hd_ple)).astype(np.float32) * 0.2
    q_u32, sc, bi = quantize_ple_rows_q4_g32(raw_table)
    packed = pack_ple_q4_g32_rows(q_u32, sc, bi)
    ple_bin = tmp_path / "ple_ngram.bin"
    ple_bin.write_bytes(packed.tobytes())
    row_bytes = int(packed.shape[1])

    ple_dim = n_h * hd_ple
    w = c * h
    kw = dict(
        row_bytes=row_bytes,
        hidden_dim=h,
        num_streams=c,
        ngram_size=3,
        heads_per_ngram=2,
        conv_kernel=4,
        eos_id=999,
        multipliers=np.array([3, 5, 7], dtype=np.int64),
        head_vocab=np.array([16, 16, 16, 16], dtype=np.int64),
        head_offset=np.array([0, 16, 32, 48], dtype=np.int64),
        key_proj_w=rng.standard_normal((w, ple_dim)).astype(np.float32) * 0.05,
        value_proj_w=rng.standard_normal((h, ple_dim)).astype(np.float32) * 0.05,
        norm_key_w=rng.standard_normal(w).astype(np.float32) * 0.1,
        norm_query_w=rng.standard_normal(w).astype(np.float32) * 0.1,
        norm_conv_w=rng.standard_normal(w).astype(np.float32) * 0.1,
        conv_w=rng.standard_normal((w, 1, 4)).astype(np.float32) * 0.05,
        backend="torch",
        device="cpu",
    )
    eager = Qwen38PLELayer(ple_bin, **kw)
    cg = Qwen38PLELayer(ple_bin, **kw)
    cg.enable_static_spec_ring(max_spec_m=8)

    # 1. Non-speculative M=1 step parity
    h1 = torch.randn((1, c, h), dtype=torch.float16)
    out_e1 = eager.forward([11], h1)
    emb1 = torch.from_numpy(cg.gather_embeddings_cpu([11])).to(h1.dtype)
    out_c1 = cg.forward_from_emb_gpu(emb1, h1, is_spec=False)
    assert torch.allclose(out_e1, out_c1, atol=1e-3)
    assert torch.allclose(eager._ring, cg._ring, atol=1e-3)

    # 2. Speculative branching tree parity + O(1) commit parity
    tree = SpecTreePlan(
        tokens=[21, 22, 23, 24],
        parent_idx=[-1, 0, 0, 1],
        depth=[0, 1, 1, 2],
        anc_mask=[1, 3, 5, 11],
        children=[[1, 2], [3], [], []],
        conv_src=[[-3, -2, -1, 0], [-2, -1, 0, 1], [-2, -1, 0, 2], [-1, 0, 1, 3]],
        expected_tokens=2.0,
        predicted_unique_experts=10,
        predicted_cold_experts=0,
    )
    h_tree = torch.randn((4, c, h), dtype=torch.float16)
    eager.begin_speculative()
    cg.begin_speculative()
    out_et = eager.forward(tree.tokens, h_tree, tree_plan=tree)
    emb_t = torch.from_numpy(cg.gather_embeddings_cpu(tree.tokens, tree_plan=tree)).to(h_tree.dtype)
    p_dev = torch.tensor(tree.parent_idx, dtype=torch.int32)
    out_ct = cg.forward_from_emb_gpu(emb_t, h_tree, is_spec=True, parent_dev=p_dev)
    assert torch.allclose(out_et, out_ct, atol=1e-3)

    win_path = [0, 1, 3]
    eager.commit_speculative_tree(win_path, 4)
    cg.commit_speculative_tree(win_path, 4)
    assert eager._history == cg._history
    assert torch.allclose(eager._ring, cg._ring, atol=1e-3)
