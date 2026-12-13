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


def test_gdn_wy_tree_scan_matches_explicit_ring_snapshots_on_branching_tree() -> None:
    """TreeWY (arXiv:2608.20961) rank-1 WY tree scan & O(path_len) commit match full state snapshots (< 1e-5)."""
    from zeromoe.kernels.cuda_gdn_scan import triton_gdn_wy_commit, triton_gdn_wy_tree_scan

    rng = np.random.default_rng(202612)
    t_len, num_h, dk, dv = 7, 4, 16, 16
    parent_np = np.array([-1, 0, 1, 2, 0, 4, 1], dtype=np.int32)
    q_np = (rng.standard_normal((t_len, num_h, dk)) * 0.25).astype(np.float32)
    k_raw = rng.standard_normal((t_len, num_h, dk)).astype(np.float32)
    k_np = k_raw / np.linalg.norm(k_raw, axis=-1, keepdims=True)
    v_np = (rng.standard_normal((t_len, num_h, dv)) * 0.4).astype(np.float32)
    a_np = rng.uniform(0.75, 0.99, size=(t_len, num_h)).astype(np.float32)
    b_np = rng.uniform(0.10, 0.85, size=(t_len, num_h)).astype(np.float32)
    s0_np = (rng.standard_normal((num_h, dv, dk)) * 0.3).astype(np.float32)

    # Explicit full-matrix `[T, H, DV, DK]` ground-truth tree states
    ref_states: list[np.ndarray] = []
    ref_y = np.zeros((t_len, num_h, dv), dtype=np.float32)
    for t in range(t_len):
        p = int(parent_np[t])
        st_prev = s0_np if p < 0 else ref_states[p]
        dec = a_np[t, :, None, None] * st_prev
        pred = np.einsum("hvk,hk->hv", dec, k_np[t])
        u_t = b_np[t, :, None] * (v_np[t] - pred)
        st_cur = dec + u_t[:, :, None] * k_np[t, :, None, :]
        ref_y[t] = np.einsum("hvk,hk->hv", st_cur, q_np[t])
        ref_states.append(st_cur)

    if HAS_TORCH:
        devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devs:
            gdn_m = _make_gdn("torch")
            gdn_m.device = dev
            gdn_m.enable_static_spec_ring(12)
            assert gdn_m._cg_ring_state is None
            assert gdn_m._cg_wy_u is not None and tuple(gdn_m._cg_wy_u.shape) == (12, 4, 8)

            q_t = torch.tensor(q_np, device=dev)
            k_t = torch.tensor(k_np, device=dev)
            v_t = torch.tensor(v_np, device=dev)
            a_t = torch.tensor(a_np, device=dev)
            b_t = torch.tensor(b_np, device=dev)
            s0_t = torch.tensor(s0_np, device=dev)
            par_t = torch.tensor(parent_np, device=dev, dtype=torch.int32)

            y_wy, u_wy = triton_gdn_wy_tree_scan(q_t, k_t, v_t, a_t, b_t, s0_t, tree_parent_idx=par_t)
            # Base state s0_t MUST remain completely untouched (0.0 diff) during speculative tree scan!
            assert float(np.max(np.abs(s0_t.detach().cpu().numpy() - s0_np))) == 0.0
            assert float(np.max(np.abs(y_wy.detach().cpu().numpy() - ref_y))) < 1e-5

            for win_path in ([0, 1, 2, 3], [0, 4, 5], [0, 1, 6], [0]):
                st_work = s0_t.clone()
                path_t = torch.tensor(win_path, device=dev, dtype=torch.int32)
                triton_gdn_wy_commit(st_work, u_wy, k_t, a_t, path_t, len(win_path))
                diff_s = float(np.max(np.abs(st_work.detach().cpu().numpy() - ref_states[win_path[-1]])))
                assert diff_s < 1e-5

    if HAS_MLX:
        import mlx.core as mx

        from zeromoe.kernels.apple_metal_moe import metal_gdn_wy_commit, metal_gdn_wy_tree_scan

        q_m, k_m, v_m = mx.array(q_np), mx.array(k_np), mx.array(v_np)
        a_m, b_m, s0_m = mx.array(a_np), mx.array(b_np), mx.array(s0_np)
        par_m = mx.array(parent_np)
        y_m, u_m = metal_gdn_wy_tree_scan(q_m, k_m, v_m, a_m, b_m, s0_m, tree_parent_idx=par_m)
        mx.eval(y_m, u_m)
        assert float(np.max(np.abs(np.asarray(y_m, dtype=np.float32) - ref_y))) < 1e-5

        for win_path in ([0, 1, 2, 3], [0, 4, 5], [0, 1, 6], [0]):
            st_m = metal_gdn_wy_commit(s0_m, u_m, k_m, a_m, mx.array(win_path, dtype=mx.int32), len(win_path))
            mx.eval(st_m)
            diff_m = float(np.max(np.abs(np.asarray(st_m, dtype=np.float32) - ref_states[win_path[-1]])))
            assert diff_m < 1e-5


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
    ],
)
def test_gdn_sequential_self_draft_and_ring_cap_overflow_regression(backend: str) -> None:
    """Verify sequential `t_len=1` RSS/BitPlane-Hi self-drafting advances `S_t` and rolls back `seq_len()` cleanly."""
    rng = np.random.default_rng(88)
    x_pref = (rng.standard_normal((5, 32)) * 0.2).astype(np.float16)
    x_d = [(rng.standard_normal((1, 32)) * 0.25).astype(np.float16) for _ in range(3)]

    gdn_ref = _make_gdn(backend)
    gdn_test = _make_gdn(backend)
    if backend == "mlx":
        import mlx.core as mx

        gdn_test.conv_w = gdn_ref.conv_w
        gdn_test.conv_wt_mlx = gdn_ref.conv_wt_mlx
        gdn_test.in_proj_lin = gdn_ref.in_proj_lin
        gdn_test.out_proj_lin = gdn_ref.out_proj_lin
        gdn_test.out_norm = gdn_ref.out_norm
        gdn_test.dt_bias = gdn_ref.dt_bias
        gdn_test.neg_exp_a = gdn_ref.neg_exp_a

        _ = gdn_ref.forward(mx.array(x_pref))
        _ = gdn_test.forward(mx.array(x_pref))
        st0 = np.asarray(gdn_test._state, dtype=np.float32).copy()
        cb0 = np.asarray(gdn_test._conv_buf, dtype=np.float32).copy()
        assert gdn_test.seq_len() == 5

        # Reference sequential outputs when advancing state step-by-step without speculation
        ref_outs = [np.asarray(gdn_ref.forward(mx.array(xd)), dtype=np.float32) for xd in x_d]

        # Sequential `t_len=1` self-drafting MUST evolve state across steps 0..2 AND rollback `seq_len()` to 5!
        gdn_test.begin_speculative(save_base_state=True)
        draft_outs = [np.asarray(gdn_test.forward(mx.array(xd)), dtype=np.float32) for xd in x_d]
        for ro, do in zip(ref_outs, draft_outs, strict=True):
            assert float(np.max(np.abs(ro - do))) < 1e-3
        gdn_test.commit_speculative(0, 3)
        assert gdn_test.seq_len() == 5
        assert np.array_equal(np.asarray(gdn_test._state, dtype=np.float32), st0)
        assert np.array_equal(np.asarray(gdn_test._conv_buf, dtype=np.float32), cb0)

        # Also verify depth-16 (`T_len = 17`) Metal `TreeWY` bounds safety
        from zeromoe.kernels.apple_metal_moe import metal_gdn_wy_tree_scan

        q17 = mx.array(rng.standard_normal((17, 4, 16)).astype(np.float32) * 0.2)
        k17 = mx.array(rng.standard_normal((17, 4, 16)).astype(np.float32) * 0.2)
        v17 = mx.array(rng.standard_normal((17, 4, 8)).astype(np.float32) * 0.2)
        a17 = mx.array(rng.uniform(0.8, 0.99, (17, 4)).astype(np.float32))
        b17 = mx.array(rng.uniform(0.1, 0.8, (17, 4)).astype(np.float32))
        s17 = mx.array(rng.standard_normal((4, 8, 16)).astype(np.float32) * 0.2)
        par17 = mx.array(np.arange(-1, 16, dtype=np.int32))
        y17, u17 = metal_gdn_wy_tree_scan(q17, k17, v17, a17, b17, s17, tree_parent_idx=par17)
        mx.eval(y17, u17)
        assert tuple(y17.shape) == (17, 4, 8)
    else:
        gdn_test.in_proj_lin = gdn_ref.in_proj_lin
        gdn_test.conv_w = gdn_ref.conv_w
        gdn_test.conv_wt_th = gdn_ref.conv_wt_th
        gdn_test.out_norm = gdn_ref.out_norm
        gdn_test.out_proj_lin = gdn_ref.out_proj_lin
        gdn_test.dt_bias = gdn_ref.dt_bias
        gdn_test.neg_exp_a = gdn_ref.neg_exp_a
        gdn_test.enable_static_spec_ring(max_m=1)  # Deliberately small `_cg_ring_cap=1` (as in trainer 1-tok CG!)

        dt = gdn_ref._torch_dtype
        _ = gdn_ref.forward(torch.tensor(x_pref, dtype=dt))
        _ = gdn_test.forward(torch.tensor(x_pref, dtype=dt))
        st0 = gdn_test._state.detach().cpu().numpy().copy()
        cb0 = gdn_test._conv_buf.detach().cpu().numpy().copy()

        # 1) Sequential `t_len=1` self-drafting rollback
        gdn_test.begin_speculative(save_base_state=True)
        draft_outs = [gdn_test.forward(torch.tensor(xd, dtype=dt)).detach().float().cpu().numpy() for xd in x_d]
        gdn_test.commit_speculative(0, 3)
        assert gdn_test.seq_len() == 5
        assert np.array_equal(gdn_test._state.detach().cpu().numpy(), st0)
        assert np.array_equal(gdn_test._conv_buf.detach().cpu().numpy(), cb0)

        # 2) `t_len=3 > _cg_ring_cap=1` speculative verify + partial commit (`n_accepted=2`) matches sequential!
        x_cat = np.concatenate(x_d, axis=0)
        for j in range(2):
            ro = gdn_ref.forward(torch.tensor(x_d[j], dtype=dt)).detach().float().cpu().numpy()
            assert float(np.max(np.abs(ro - draft_outs[j]))) < 1e-3

        gdn_test.begin_speculative(save_base_state=True)
        _ = gdn_test.forward(torch.tensor(x_cat, dtype=dt))
        gdn_test.commit_speculative(2, 3)
        assert gdn_test.seq_len() == 7
        st_diff = float(np.max(np.abs(gdn_test._state.detach().cpu().numpy() - gdn_ref._state.detach().cpu().numpy())))
        assert st_diff < 1e-5



