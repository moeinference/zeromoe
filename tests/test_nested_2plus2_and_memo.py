"""Verification of `Profile N` (`Nested 2+2 Exact-4bit Self-Speculation`) & `P4` (`RoutingMemoTable`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.checkpoints import normalize_checkpoint_profile, profile_to_runtime_policy
from zeromoe.cli import compute_sequence_ppl
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models import HybridMoEModel
from zeromoe.speculate import (
    MoESpecEngine,
    RoutingMemoTable,
    compile_tree_metadata,
    compute_routing_jaccard,
    make_linear_tree_plan,
)


def test_profile_n_manifest_normalization() -> None:
    assert normalize_checkpoint_profile("N") == "N"
    assert normalize_checkpoint_profile("nested") == "N"
    assert profile_to_runtime_policy("N") == "nested-4bit"
    assert profile_to_runtime_policy("L") == "strict-int4"
    assert profile_to_runtime_policy("M") == "auto"


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
    ],
)
def test_profile_n_nested_2plus2_exact_4bit_parity_and_self_speculation(tmp_path: Path, backend: str) -> None:
    """Prove `Profile N` matches `Profile L` (`Full 4-bit`) bit-for-bit on logits/PPL and self-speculates cleanly."""
    slab_dir = tmp_path / "qwen4_nested.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    model_l = HybridMoEModel.from_zmoe(slab_dir, profile="L", memory_budget_gb=4.0, backend=backend)
    model_n = HybridMoEModel.from_zmoe(
        slab_dir, profile="N", memory_budget_gb=4.0, mix_hbm_hot_ratio=0.25, backend=backend
    )
    model_m = HybridMoEModel.from_zmoe(
        slab_dir, profile="M", memory_budget_gb=4.0, mix_hbm_hot_ratio=0.25, backend=backend
    )

    assert model_l.pool.hot_cap == model_l.pool.num_experts
    assert model_l.pool.warm_cap == 0
    assert model_n.is_nested_4bit is True
    assert model_n.pool.hot_cap < model_n.pool.num_experts
    assert model_n.pool.warm_cap > 0

    eval_seq = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38]
    lg_l = model_l.forward(eval_seq)
    lg_n = model_n.forward(eval_seq)
    lg_m = model_m.forward(eval_seq)

    if backend == "mlx":
        import mlx.core as mx

        mx.eval(lg_l, lg_n, lg_m)
        arr_l = np.asarray(lg_l, dtype=np.float32)
        arr_n = np.asarray(lg_n, dtype=np.float32)
        arr_m = np.asarray(lg_m, dtype=np.float32)
    else:
        arr_l = lg_l.detach().cpu().float().numpy()
        arr_n = lg_n.detach().cpu().float().numpy()
        arr_m = lg_m.detach().cpu().float().numpy()

    # Profile N reconstructs exact 4-bit `(q_hi << 2) | q_lo`, whereas Profile M uses 2-bit cold midpoint
    max_diff_ln = float(np.max(np.abs(arr_l - arr_n)))
    max_diff_lm = float(np.max(np.abs(arr_l - arr_m)))
    assert max_diff_ln < 1e-4, f"Profile N must match Full 4-bit Profile L; got max_diff={max_diff_ln}"
    assert max_diff_lm > 1e-4, "Mixed 4/2-bit Profile M must differ from Full 4-bit Profile L"
    assert compute_sequence_ppl(model_n, eval_seq) == compute_sequence_ppl(model_l, eval_seq)

    # Toggling `set_draft_bitplane_hi(True)` switches Profile N to pure Hi-2.5b (`Profile M` math) in O(1)
    model_n.reset_cache()
    model_n.set_draft_bitplane_hi(True)
    try:
        lg_hi = model_n.forward(eval_seq)
        if backend == "mlx":
            mx.eval(lg_hi)
            arr_hi = np.asarray(lg_hi, dtype=np.float32)
        else:
            arr_hi = lg_hi.detach().cpu().float().numpy()
    finally:
        model_n.set_draft_bitplane_hi(False)
    assert float(np.max(np.abs(arr_hi - arr_m))) < 1e-4

    # Greedy generation via BitPlane-Hi Self-Speculation (`enable_native_mtp=False`) MUST match Profile L 1-tok!
    prompt = [7, 19, 42, 7, 19, 42, 11]
    eng_l_1tok = MoESpecEngine(
        model_l,
        max_draft_tokens=0,
        enable_suffix_automaton=False,
        enable_dflash=False,
        enable_native_mtp=False,
        enable_rss_fallback=False,
        tree_mode="off",
    )
    eng_n_self = MoESpecEngine(
        model_n,
        max_draft_tokens=4,
        max_rss_draft_tokens=3,
        enable_suffix_automaton=False,
        enable_dflash=False,
        enable_native_mtp=False,
        enable_rss_fallback=True,
        adaptive_survival_gate=False,
        tree_mode="off",
    )
    res_l = eng_l_1tok.generate(prompt, max_new_tokens=12, use_radix_cache=False)
    res_n = eng_n_self.generate(prompt, max_new_tokens=12, use_radix_cache=False)
    assert res_n.rss_drafted > 0
    assert res_n.output_tokens == res_l.output_tokens


def test_routing_memo_table_tree_lookup_and_prefill_recording(tmp_path: Path) -> None:
    """Verify `RoutingMemoTable` (`P4`) bigram recording, branching tree lookup, and Jaccard metric."""
    assert compute_routing_jaccard({1, 2, 3}, {2, 3, 4}) == pytest.approx(0.5)
    assert compute_routing_jaccard([], []) == 1.0

    memo = RoutingMemoTable(num_layers=3, top_m=2, max_bigrams=64)
    # Layer 0..2 tier_map: experts 0, 1 are Hot (>=0), experts 2..7 are Cold (<0)
    tier_map = np.array(
        [
            [0, 1, -2, -3, -4, -5, -1, -1],
            [0, 1, -2, -3, -4, -5, -1, -1],
            [0, 1, -2, -3, -4, -5, -1, -1],
        ],
        dtype=np.int32,
    )
    traces = [
        [np.array([[0, 2], [1, 5], [4, 6]], dtype=np.int32)],
        [np.array([[1, 3], [0, 4], [2, 7]], dtype=np.int32)],
        [np.array([[2, 3], [5, 6], [0, 1]], dtype=np.int32)],
    ]
    n_rec = memo.record_trace_sequence(prev_tok=10, tokens=[20, 30, 40], layer_traces=traces)
    assert n_rec == 3
    assert memo.size == 3

    # Branching 4-node tree: root=20 (prev=10), child1=30 (parent=0), child2=40 (parent=1), alt_child=99 (parent=0)
    tree = compile_tree_metadata(tokens=[20, 30, 40, 99], parent_idx=[-1, 0, 1, 0])
    cold_map, q_cnt, h_cnt = memo.lookup_tree_cold_experts(prev_tok=10, tree_plan=tree, tier_map=tier_map)
    assert q_cnt == 4
    assert h_cnt == 3
    assert cold_map[0] == [2, 5, 4, 6]
    assert cold_map[1] == [3, 4, 2, 7]
    assert cold_map[2] == [2, 3, 5, 6]

    # End-to-end prefill memoization + SuffixAutomaton draft hit on synthetic model
    slab_dir = tmp_path / "qwen4_memo.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    backend = "mlx" if HAS_MLX else "torch"
    model = HybridMoEModel.from_zmoe(slab_dir, profile="N", memory_budget_gb=4.0, backend=backend)
    eng = MoESpecEngine(
        model,
        max_draft_tokens=5,
        enable_native_mtp=False,
        enable_rss_fallback=False,
        enable_routing_memo=True,
        tree_mode="off",
    )
    repeated_prompt = [11, 22, 33, 44, 55, 66, 11, 22, 33, 44, 55, 66]
    _ = eng.generate(repeated_prompt, max_new_tokens=6, use_radix_cache=False)
    assert eng.routing_memo is not None
    assert eng.routing_memo.size > 0
    lin = make_linear_tree_plan([22, 33, 44])
    _, _, hits = eng.routing_memo.lookup_tree_cold_experts(11, lin, model.pool.tier_map)
    assert hits == 3


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
    ],
)
def test_dynamic_top_lo_k_reconstructs_exact_4bit_for_top_j_and_unbiased_hi_for_tail(
    tmp_path: Path, backend: str
) -> None:
    """Verify PagedMoE dynamic `top_lo_k` (`J=0, 1, top_k`) blends exact 4-bit top-J with unbiased `+1.5` Hi tail."""
    slab_dir = tmp_path / "qwen4_paged_lo.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    model_l = HybridMoEModel.from_zmoe(slab_dir, profile="L", memory_budget_gb=4.0, backend=backend)
    model_m = HybridMoEModel.from_zmoe(
        slab_dir, profile="M", memory_budget_gb=4.0, mix_hbm_hot_ratio=0.25, backend=backend
    )
    model_n = HybridMoEModel.from_zmoe(
        slab_dir, profile="N", memory_budget_gb=4.0, mix_hbm_hot_ratio=0.25, backend=backend
    )
    top_k = int(model_n.manifest.top_k)
    assert top_k >= 2

    eval_seq = [5, 12, 27, 41, 63, 18]
    lg_l = model_l.forward(eval_seq)
    lg_m = model_m.forward(eval_seq)

    def _to_np(t) -> np.ndarray:
        if backend == "mlx":
            import mlx.core as mx

            mx.eval(t)
            return np.asarray(t, dtype=np.float32)
        return t.detach().cpu().float().numpy()

    arr_l = _to_np(lg_l)
    arr_m = _to_np(lg_m)

    # J = 0 -> 0 lo-plane loads -> bit-identical to unbiased Hi-2.5b Profile M
    model_n.reset_cache()
    model_n.set_dynamic_top_lo_k(0)
    arr_j0 = _to_np(model_n.forward(eval_seq))
    assert float(np.max(np.abs(arr_j0 - arr_m))) < 1e-4

    # J = top_k -> full 4-bit -> bit-identical to Profile L
    model_n.reset_cache()
    model_n.set_dynamic_top_lo_k(top_k)
    arr_jk = _to_np(model_n.forward(eval_seq))
    assert float(np.max(np.abs(arr_jk - arr_l))) < 1e-4

    # J = 1 -> top-1 highest-weight expert per token gets exact 4-bit, tail gets unbiased Hi-2.5b
    model_n.reset_cache()
    model_n.set_dynamic_top_lo_k(1)
    arr_j1 = _to_np(model_n.forward(eval_seq))
    err_j0 = float(np.mean(np.abs(arr_j0 - arr_l)))
    err_j1 = float(np.mean(np.abs(arr_j1 - arr_l)))
    assert err_j1 < err_j0
