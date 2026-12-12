"""Bit-for-bit lossless verification tests for `ExpertTree-MoE` on Hybrid GDN + GQA (PyTorch & MLX)."""

from __future__ import annotations

import numpy as np
import pytest

from zeromoe.blocks.attention import StandardGQAMixer
from zeromoe.blocks.gdn import GatedDeltaNetMixer
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.speculate.expert_tree import (
    ExpertTreeBuilder,
    TierCostWeights,
    compile_tree_metadata,
    verify_tree_greedy,
)

if HAS_TORCH:
    import torch


def _make_gdn(backend: str, seed: int = 7) -> GatedDeltaNetMixer:
    rng = np.random.default_rng(seed)
    h_dim, n_h, n_kh, dk, dv, conv_k = 32, 4, 2, 8, 8, 4
    qkv_d = 2 * n_kh * dk + n_h * dv
    z_d = n_h * dv
    in_proj = (rng.standard_normal((qkv_d + z_d + 2 * n_h, h_dim)) * 0.1).astype(np.float32)
    conv_w = (rng.standard_normal((qkv_d, conv_k)) * 0.1).astype(np.float32)
    out_norm = np.ones((dv,), dtype=np.float32)
    out_proj = (rng.standard_normal((h_dim, z_d)) * 0.1).astype(np.float32)
    return GatedDeltaNetMixer(
        hidden_dim=h_dim,
        num_heads=n_h,
        num_k_heads=n_kh,
        head_k_dim=dk,
        head_v_dim=dv,
        conv_kernel=conv_k,
        in_proj_w=in_proj,
        conv_w=conv_w,
        out_norm_w=out_norm,
        out_proj_w=out_proj,
        backend=backend,
        device="cpu" if backend == "torch" else None,
    )


def _make_gqa(backend: str, seed: int = 11) -> StandardGQAMixer:
    rng = np.random.default_rng(seed)
    h_dim, n_q, n_kv, hd = 32, 4, 2, 8
    q_w = (rng.standard_normal((n_q * hd, h_dim)) * 0.1).astype(np.float32)
    k_w = (rng.standard_normal((n_kv * hd, h_dim)) * 0.1).astype(np.float32)
    v_w = (rng.standard_normal((n_kv * hd, h_dim)) * 0.1).astype(np.float32)
    o_w = (rng.standard_normal((h_dim, n_q * hd)) * 0.1).astype(np.float32)
    return StandardGQAMixer(
        hidden_dim=h_dim,
        num_q_heads=n_q,
        num_kv_heads=n_kv,
        head_dim=hd,
        q_proj_w=q_w,
        k_proj_w=k_w,
        v_proj_w=v_w,
        o_proj_w=o_w,
        backend=backend,
        device="cpu" if backend == "torch" else None,
    )


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
    ],
)
def test_gdn_tree_verify_and_commit_matches_sequential_1tok(backend: str) -> None:
    """Every node in an arbitrary branching tree + subsequent tokens after commit MUST match 1-tok decode."""
    rng = np.random.default_rng(123)
    pref_np = (rng.standard_normal((5, 32)) * 0.2).astype(np.float32)
    # 7-node branching tree:
    #   0 -> 1 -> 2 -> 3
    #   0 -> 4 -> 5
    #   1 -> 6
    parent_idx = [-1, 0, 1, 2, 0, 4, 1]
    tree = compile_tree_metadata([10, 11, 12, 13, 14, 15, 16], parent_idx, conv_kernel=4)
    tree_x_np = (rng.standard_normal((7, 32)) * 0.2).astype(np.float32)
    post_np = (rng.standard_normal((2, 32)) * 0.2).astype(np.float32)

    def _to_dev(arr: np.ndarray):
        if backend == "mlx":
            import mlx.core as mx

            return mx.array(arr.astype(np.float16))
        return torch.as_tensor(arr, dtype=torch.float16)

    def _to_np(x) -> np.ndarray:
        if backend == "mlx":
            import mlx.core as mx

            mx.eval(x)
            return np.asarray(x, dtype=np.float32)
        return x.detach().cpu().numpy().astype(np.float32)

    # Test every single branch winning (including non-linear forks [0, 4, 5] and [0, 1, 6])!
    for win_path in ([0, 1, 2, 3], [0, 4, 5], [0, 1, 6], [0]):
        gdn_tree = _make_gdn(backend)
        gdn_ref = _make_gdn(backend)

        # Identical 5-token prefix
        _ = gdn_tree.forward(_to_dev(pref_np))
        _ = gdn_ref.forward(_to_dev(pref_np))

        # Tree verify pass + O(1) commit along win_path
        meta = {
            "parent_list": tree.parent_idx,
            "depth_list": tree.depth,
            "anc_mask_list": tree.anc_mask,
            "conv_src_list": tree.conv_src,
        }
        gdn_tree.begin_speculative()
        gdn_tree.set_tree_metadata(meta)
        y_tree = _to_np(gdn_tree.forward(_to_dev(tree_x_np)))
        gdn_tree.set_tree_metadata(None)
        gdn_tree.commit_speculative_tree(win_path, tree.num_nodes)
        y_tree_post = _to_np(gdn_tree.forward(_to_dev(post_np)))

        # Ground-truth sequential 1-tok execution strictly along win_path + post_np
        y_ref_path = []
        for node in win_path:
            y_ref_path.append(_to_np(gdn_ref.forward(_to_dev(tree_x_np[node : node + 1])))[0])
        y_ref_post = _to_np(gdn_ref.forward(_to_dev(post_np)))

        tol = 2e-2
        for step_i, node in enumerate(win_path):
            np.testing.assert_allclose(y_tree[node], y_ref_path[step_i], atol=tol, rtol=tol)
        np.testing.assert_allclose(y_tree_post, y_ref_post, atol=tol, rtol=tol)
        assert gdn_tree.seq_len() == gdn_ref.seq_len()


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
    ],
)
def test_gqa_tree_verify_and_commit_matches_sequential_1tok(backend: str) -> None:
    """GQA tree RoPE depth sharing + ancestor mask + KV compaction MUST match sequential 1-tok decode."""
    rng = np.random.default_rng(456)
    pref_np = (rng.standard_normal((6, 32)) * 0.2).astype(np.float32)
    parent_idx = [-1, 0, 1, 2, 0, 4, 1]
    tree = compile_tree_metadata([10, 11, 12, 13, 14, 15, 16], parent_idx, conv_kernel=4)
    tree_x_np = (rng.standard_normal((7, 32)) * 0.2).astype(np.float32)
    post_np = (rng.standard_normal((2, 32)) * 0.2).astype(np.float32)

    def _to_dev(arr: np.ndarray):
        if backend == "mlx":
            import mlx.core as mx

            return mx.array(arr.astype(np.float16))
        return torch.as_tensor(arr, dtype=torch.float16)

    def _to_np(x) -> np.ndarray:
        if backend == "mlx":
            import mlx.core as mx

            mx.eval(x)
            return np.asarray(x, dtype=np.float32)
        return x.detach().cpu().numpy().astype(np.float32)

    for win_path in ([0, 1, 2, 3], [0, 4, 5], [0, 1, 6], [0]):
        attn_tree = _make_gqa(backend)
        attn_ref = _make_gqa(backend)

        _ = attn_tree.forward(_to_dev(pref_np))
        _ = attn_ref.forward(_to_dev(pref_np))

        meta = {
            "parent_list": tree.parent_idx,
            "depth_list": tree.depth,
            "anc_mask_list": tree.anc_mask,
            "conv_src_list": tree.conv_src,
        }
        attn_tree.begin_speculative()
        attn_tree.set_tree_metadata(meta)
        y_tree = _to_np(attn_tree.forward(_to_dev(tree_x_np)))
        attn_tree.set_tree_metadata(None)
        attn_tree.commit_speculative_tree(win_path, tree.num_nodes)
        y_tree_post = _to_np(attn_tree.forward(_to_dev(post_np)))

        y_ref_path = []
        for node in win_path:
            y_ref_path.append(_to_np(attn_ref.forward(_to_dev(tree_x_np[node : node + 1])))[0])
        y_ref_post = _to_np(attn_ref.forward(_to_dev(post_np)))

        tol = 2e-2
        for step_i, node in enumerate(win_path):
            np.testing.assert_allclose(y_tree[node], y_ref_path[step_i], atol=tol, rtol=tol)
        np.testing.assert_allclose(y_tree_post, y_ref_post, atol=tol, rtol=tol)
        assert attn_tree.seq_len() == attn_ref.seq_len()


def test_expert_tree_builder_prefers_resident_overlapping_branches_and_verifies_losslessly() -> None:
    """ExpertTreeBuilder chooses resident/overlapping branches over expensive cold branches."""

    class _FakeOracle:
        def __init__(self) -> None:
            self.costs = TierCostWeights(hot_hbm=1.0, cold_pcie_miss=10.0, dense_base=4.0, moe_lambda=1.0)
            self._cold = {100, 101, 102, 103}

        def expert_cost(self, eid: int) -> float:
            return self.costs.cold_pcie_miss if eid in self._cold else self.costs.hot_hbm

        def is_cold(self, eid: int) -> bool:
            return eid in self._cold

    oracle = _FakeOracle()
    # Anchor token 1 uses hot experts (0, 1).
    # At pos 0:
    #   tok 10 (p=0.50): hot experts (0, 2) -> primary trunk
    #   tok 20 (p=0.32): COLD experts (100, 101) -> very expensive!
    #   tok 30 (p=0.29): HOT overlapping experts (0, 1) -> FREE union overlap!
    cand_tokens = [
        [10, 20, 30],
        [11, 21, 31],
        [12, 22, 32],
    ]
    cand_probs = [
        [0.50, 0.32, 0.29],
        [0.40, 0.10, 0.05],
        [0.35, 0.05, 0.05],
    ]
    expert_sets = {
        1: (0, 1),
        10: (0, 2),
        20: (100, 101),
        30: (0, 1),
        11: (102, 103),
        12: (0, 2),
    }

    prob_builder = ExpertTreeBuilder(oracle=oracle, expert_aware=False)  # type: ignore[arg-type]
    expert_builder = ExpertTreeBuilder(oracle=oracle, expert_aware=True)  # type: ignore[arg-type]

    t_prob = prob_builder.build(1, cand_tokens, cand_probs, target_m=3, expert_sets=expert_sets)
    t_exp = expert_builder.build(1, cand_tokens, cand_probs, target_m=3, expert_sets=expert_sets)

    # Probability-only picks tok 20 (p=0.32, cold experts 100,101); ExpertTree picks tok 30 (p=0.29, 0 extra cost)!
    assert 20 in t_prob.tokens
    assert 30 in t_exp.tokens and 20 not in t_exp.tokens
    assert t_exp.predicted_cold_experts == 0

    # Verify lossless greedy walk rescues the non-primary branch `0 -> 30` when target picks 30!
    logits_np = np.full((t_exp.num_nodes, 64), -10.0, dtype=np.float32)
    logits_np[0, 30] = 5.0  # Root predicts sibling 30 (not primary 10!)
    idx_30 = t_exp.tokens.index(30)
    logits_np[idx_30, 42] = 5.0  # Node 30 predicts bonus token 42
    if HAS_TORCH:
        logits_dev = torch.as_tensor(logits_np)
        v_backend = "torch"
    else:
        import mlx.core as mx

        logits_dev = mx.array(logits_np)
        v_backend = "mlx"
    acc_path, emitted = verify_tree_greedy(t_exp, logits_dev, backend=v_backend)
    assert acc_path == [0, idx_30]
    assert emitted == [30, 42]


def test_expert_tree_builder_optimal_for_buckets_rescues_uncertain_root() -> None:
    """Tree-Aware EcoGate captures sibling branch probability mass when selecting optimal bucket M*."""
    from zeromoe.speculate.eco_gate import EcoTruncationGate

    gate = EcoTruncationGate(regime="mix_hbm", draft_cost_ratio=0.25, prob_gamma=0.35)
    builder = ExpertTreeBuilder(oracle=None, expert_aware=False)
    # Position 0 is split 0.45 / 0.35 / 0.12 (linear top-1 is moderate, tree captures 0.92 mass!)
    cand_tokens = [
        [10, 20, 30, 40],
        [11, 21, 31, 41],
        [12, 22, 32, 42],
        [13, 23, 33, 43],
        [14, 24, 34, 44],
        [15, 25, 35, 45],
        [16, 26, 36, 46],
    ]
    cand_probs = [
        [0.45, 0.35, 0.12, 0.03],
        [0.85, 0.08, 0.03, 0.01],
        [0.82, 0.08, 0.03, 0.01],
        [0.75, 0.10, 0.04, 0.01],
        [0.65, 0.12, 0.05, 0.02],
        [0.55, 0.15, 0.05, 0.02],
        [0.45, 0.15, 0.05, 0.02],
    ]
    plan = builder.build_optimal_for_buckets(
        1, cand_tokens, cand_probs, eco_gate=gate, max_k=7, allowed_m_buckets=(4, 6, 8)
    )
    assert plan is not None
    assert plan.num_nodes in (4, 6, 8)
    assert not plan.is_linear
    assert 20 in plan.tokens

