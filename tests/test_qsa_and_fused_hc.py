"""Unit & parity tests for Milestone 1 Tasks 5 & 6:
- Task 5: Incremental O(1) QSA pooled-key cache (`_pooled_idx_k`), speculative/tree rollback safety,
  static-KV fixed-shape sparse block scoring, and `CUDAGraph` unlock past `2,048` context.
- Task 6: Fused 4-stream HyperConnection read kernel (`triton_hc_norm_read_fused`) & `read_from_normed` parity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from zeromoe.blocks.qsa import QwenSparseAttentionMixer
from zeromoe.blocks.router_residual import FourStreamGatedResidual
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.cuda_graph import CUDAGraphDecodeMixin
from zeromoe.speculate.expert_tree import compile_tree_metadata

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch


def _make_qsa_weights(
    rng: np.random.Generator,
    *,
    hidden_dim: int = 64,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    indexer_n_heads: int = 2,
    indexer_head_dim: int = 16,
    has_output_gate: bool = True,
) -> dict[str, np.ndarray]:
    q_out = num_q_heads * head_dim * (2 if has_output_gate else 1)
    kv_out = num_kv_heads * head_dim
    return {
        "q_proj_w": (rng.standard_normal((q_out, hidden_dim)) * 0.05).astype(np.float32),
        "k_proj_w": (rng.standard_normal((kv_out, hidden_dim)) * 0.05).astype(np.float32),
        "v_proj_w": (rng.standard_normal((kv_out, hidden_dim)) * 0.05).astype(np.float32),
        "o_proj_w": (rng.standard_normal((hidden_dim, num_q_heads * head_dim)) * 0.05).astype(np.float32),
        "q_norm_w": (rng.standard_normal((head_dim,)) * 0.05).astype(np.float32),
        "k_norm_w": (rng.standard_normal((head_dim,)) * 0.05).astype(np.float32),
        "index_qk_proj_w": (
            rng.standard_normal(((indexer_n_heads + 1) * indexer_head_dim, hidden_dim)) * 0.06
        ).astype(np.float32),
        "idx_q_norm_w": (rng.standard_normal((indexer_head_dim,)) * 0.05).astype(np.float32),
        "idx_k_norm_w": (rng.standard_normal((indexer_head_dim,)) * 0.05).astype(np.float32),
        "idx_q_w": (rng.standard_normal((indexer_head_dim, hidden_dim)) * 0.06).astype(np.float32),
        "idx_k_w": (rng.standard_normal((indexer_head_dim, hidden_dim)) * 0.06).astype(np.float32),
    }


def _to_dev(arr: np.ndarray, backend: str, device: Any = None, dtype: Any = None) -> Any:
    if backend == "mlx":
        return mx.array(arr.astype(np.float16))
    dt = dtype if dtype is not None else torch.float16
    return torch.as_tensor(arr, device=device, dtype=dt)


def _to_np(t: Any, backend: str) -> np.ndarray:
    if backend == "mlx":
        mx.eval(t)
        return np.asarray(t, dtype=np.float32)
    return t.detach().cpu().to(torch.float32).numpy()


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="MLX unavailable")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="PyTorch unavailable")),
    ],
)
@pytest.mark.parametrize("indexer_kind", ["q38_fused", "standalone"])
def test_qsa_incremental_pooled_cache_matches_full_repool_prefill_decode_spec_and_tree(
    backend: str,
    indexer_kind: str,
) -> None:
    rng = np.random.default_rng(20261213)
    h_dim, nq, nkv, hd = 64, 4, 2, 16
    w = _make_qsa_weights(rng, hidden_dim=h_dim, num_q_heads=nq, num_kv_heads=nkv, head_dim=hd)
    dev = "cpu" if backend == "torch" else None

    def _build(incremental: bool) -> QwenSparseAttentionMixer:
        common = dict(
            hidden_dim=h_dim,
            num_q_heads=nq,
            num_kv_heads=nkv,
            head_dim=hd,
            q_proj_w=w["q_proj_w"],
            k_proj_w=w["k_proj_w"],
            v_proj_w=w["v_proj_w"],
            o_proj_w=w["o_proj_w"],
            q_norm_w=w["q_norm_w"],
            k_norm_w=w["k_norm_w"],
            block_size=4,
            rotary_dim=8,
            unit_offset_rmsnorm=True,
            incremental_pool=incremental,
            backend=backend,
            device=dev,
        )
        if indexer_kind == "q38_fused":
            return QwenSparseAttentionMixer(
                **common,
                index_qk_proj_w=w["index_qk_proj_w"],
                idx_q_norm_w=w["idx_q_norm_w"],
                idx_k_norm_w=w["idx_k_norm_w"],
                indexer_n_heads=2,
                indexer_head_dim=16,
                indexer_budget=64,  # max_selected_blocks=16, sparse_budget=64
            )
        return QwenSparseAttentionMixer(
            **common,
            idx_q_w=w["idx_q_w"],
            idx_k_w=w["idx_k_w"],
            max_selected_blocks=12,
            local_tail_tokens=16,  # sparse_budget = 12*4 + 16 = 64
        )

    qsa_inc = _build(incremental=True)
    qsa_ref = _build(incremental=False)
    qsa_clean = _build(incremental=False)

    pool_block_counts: list[int] = []
    orig_update = qsa_inc._update_pooled_blocks

    def _spy_update(b0: int, b1: int) -> None:
        pool_block_counts.append(int(b1) - int(b0))
        orig_update(b0, b1)

    qsa_inc._update_pooled_blocks = _spy_update  # type: ignore[method-assign]

    stream = (rng.standard_normal((160, h_dim)) * 0.35).astype(np.float32)

    # 1. Short-context prefill (30 tokens) + 1-tok decode across block boundaries up to sparse_budget (64)
    y_inc = _to_np(qsa_inc.forward(_to_dev(stream[:30], backend, dev)), backend)
    y_ref = _to_np(qsa_ref.forward(_to_dev(stream[:30], backend, dev)), backend)
    _to_np(qsa_clean.forward(_to_dev(stream[:30], backend, dev)), backend)
    assert np.max(np.abs(y_inc - y_ref)) < 1e-5
    assert qsa_inc._pooled_blocks_valid == 30 // 4

    pool_block_counts.clear()
    for pos in range(30, 38):
        tok = stream[pos : pos + 1]
        yi = _to_np(qsa_inc.forward(_to_dev(tok, backend, dev)), backend)
        yr = _to_np(qsa_ref.forward(_to_dev(tok, backend, dev)), backend)
        _to_np(qsa_clean.forward(_to_dev(tok, backend, dev)), backend)
        assert np.max(np.abs(yi - yr)) < 1e-5
    assert all(c <= 1 for c in pool_block_counts), f"Expected O(1) 1-block updates, got {pool_block_counts}"

    # Advance to 64 (exact sparse_budget boundary)
    yi = _to_np(qsa_inc.forward(_to_dev(stream[38:64], backend, dev)), backend)
    yr = _to_np(qsa_ref.forward(_to_dev(stream[38:64], backend, dev)), backend)
    _to_np(qsa_clean.forward(_to_dev(stream[38:64], backend, dev)), backend)
    assert np.max(np.abs(yi - yr)) < 1e-5
    assert qsa_inc._pooled_idx_k is not None
    assert qsa_inc._pooled_blocks_valid == 16  # Already pooled during dense bypass -> 0 stall crossing 64!

    # 2. Cross sparse_budget (64 -> 85) token-by-token: must do O(1) <= 1 block update per token!
    pool_block_counts.clear()
    for pos in range(64, 85):
        tok = stream[pos : pos + 1]
        yi = _to_np(qsa_inc.forward(_to_dev(tok, backend, dev)), backend)
        yr = _to_np(qsa_ref.forward(_to_dev(tok, backend, dev)), backend)
        _to_np(qsa_clean.forward(_to_dev(tok, backend, dev)), backend)
        assert np.max(np.abs(yi - yr)) < 1e-5, f"Mismatch at pos={pos}"
    assert all(c <= 1 for c in pool_block_counts), f"Retroactive O(n_ctx) stall detected: {pool_block_counts}"

    # 3. Linear speculative decode at unaligned pos=85 (85 % 4 == 1): draft 7 tokens (85..92), accept 3 (85..88)
    x_spec_lin = stream[85:92]
    qsa_inc.begin_speculative()
    qsa_ref.begin_speculative()
    yi_spec = _to_np(qsa_inc.forward(_to_dev(x_spec_lin, backend, dev)), backend)
    yr_spec = _to_np(qsa_ref.forward(_to_dev(x_spec_lin, backend, dev)), backend)
    assert np.max(np.abs(yi_spec - yr_spec)) < 1e-5
    qsa_inc.commit_speculative(n_accepted=3, total_verified=7)
    qsa_ref.commit_speculative(n_accepted=3, total_verified=7)
    _to_np(qsa_clean.forward(_to_dev(x_spec_lin[:3], backend, dev)), backend)

    # Second linear speculation rolling back to unaligned pos=90 (90 % 4 == 2), overwriting dirty boundary later
    x_spec_lin2 = rng.standard_normal((6, h_dim)).astype(np.float32) * 0.35
    x_spec_lin2[:2] = stream[88:90]
    qsa_inc.begin_speculative()
    qsa_ref.begin_speculative()
    _to_np(qsa_inc.forward(_to_dev(x_spec_lin2, backend, dev)), backend)
    _to_np(qsa_ref.forward(_to_dev(x_spec_lin2, backend, dev)), backend)
    qsa_inc.commit_speculative(n_accepted=2, total_verified=6)
    qsa_ref.commit_speculative(n_accepted=2, total_verified=6)
    _to_np(qsa_clean.forward(_to_dev(stream[88:90], backend, dev)), backend)

    for pos in range(90, 97):
        tok = stream[pos : pos + 1]
        yi = _to_np(qsa_inc.forward(_to_dev(tok, backend, dev)), backend)
        yr = _to_np(qsa_ref.forward(_to_dev(tok, backend, dev)), backend)
        yc = _to_np(qsa_clean.forward(_to_dev(tok, backend, dev)), backend)
        assert np.max(np.abs(yi - yr)) < 1e-5
        assert np.max(np.abs(yi - yc)) < 1e-5

    # 4. Branching SpecTreePlan at unaligned pos=97 (97 % 4 == 1):
    #    Tree of 8 nodes: root 0 -> branch A [0, 1, 4, 7], branch B [0, 2, 3, 5, 6]
    #    Winning non-linear path: [0, 2, 3, 5] (4 accepted tokens -> compacts into 97..101, completing block 24!)
    parent_idx = [-1, 0, 0, 2, 1, 3, 5, 4]
    tree_plan = compile_tree_metadata(list(range(8)), parent_idx)
    x_tree = (rng.standard_normal((8, h_dim)) * 0.4).astype(np.float32)
    win_path = [0, 2, 3, 5]
    for j, node_idx in enumerate(win_path):
        x_tree[node_idx] = stream[97 + j]

    tree_meta = {
        "parent_list": list(tree_plan.parent_idx),
        "depth_list": list(tree_plan.depth),
        "anc_mask_list": list(tree_plan.anc_mask),
    }
    qsa_inc.begin_speculative()
    qsa_ref.begin_speculative()
    qsa_inc.set_tree_metadata(tree_meta)
    qsa_ref.set_tree_metadata(tree_meta)
    yi_tree = _to_np(qsa_inc.forward(_to_dev(x_tree, backend, dev)), backend)
    yr_tree = _to_np(qsa_ref.forward(_to_dev(x_tree, backend, dev)), backend)
    qsa_inc.set_tree_metadata(None)
    qsa_ref.set_tree_metadata(None)
    assert np.max(np.abs(yi_tree - yr_tree)) < 1e-5

    qsa_inc.commit_speculative_tree(win_path, total_verified=8)
    qsa_ref.commit_speculative_tree(win_path, total_verified=8)
    for j in range(len(win_path)):
        _to_np(qsa_clean.forward(_to_dev(stream[97 + j : 97 + j + 1], backend, dev)), backend)

    assert qsa_inc.seq_len() == qsa_ref.seq_len() == qsa_clean.seq_len() == 101
    for pos in range(101, 112):
        tok = stream[pos : pos + 1]
        yi = _to_np(qsa_inc.forward(_to_dev(tok, backend, dev)), backend)
        yr = _to_np(qsa_ref.forward(_to_dev(tok, backend, dev)), backend)
        yc = _to_np(qsa_clean.forward(_to_dev(tok, backend, dev)), backend)
        assert np.max(np.abs(yi - yr)) < 1e-5, f"Post-tree inc vs ref mismatch at pos={pos}"
        assert np.max(np.abs(yi - yc)) < 1e-5, f"Post-tree inc vs clean mismatch at pos={pos}"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_qsa_static_kv_pointer_stability_and_parity_past_sparse_budget() -> None:
    rng = np.random.default_rng(77)
    h_dim, nq, nkv, hd = 64, 4, 2, 16
    w = _make_qsa_weights(rng, hidden_dim=h_dim, num_q_heads=nq, num_kv_heads=nkv, head_dim=hd)
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]

    for dev in devs:
        kw = dict(
            hidden_dim=h_dim,
            num_q_heads=nq,
            num_kv_heads=nkv,
            head_dim=hd,
            q_proj_w=w["q_proj_w"],
            k_proj_w=w["k_proj_w"],
            v_proj_w=w["v_proj_w"],
            o_proj_w=w["o_proj_w"],
            q_norm_w=w["q_norm_w"],
            k_norm_w=w["k_norm_w"],
            index_qk_proj_w=w["index_qk_proj_w"],
            idx_q_norm_w=w["idx_q_norm_w"],
            idx_k_norm_w=w["idx_k_norm_w"],
            indexer_n_heads=2,
            indexer_head_dim=16,
            indexer_budget=64,
            block_size=4,
            rotary_dim=8,
            backend="torch",
            device=dev,
        )
        eager = QwenSparseAttentionMixer(**kw, incremental_pool=False)
        static = QwenSparseAttentionMixer(**kw, incremental_pool=True)
        static.enable_static_kv(max_seq_len=160)
        assert static._pooled_idx_k is not None
        assert tuple(static._pooled_idx_k.shape) == (40, 16)
        pool_ptr = static._pooled_idx_k.data_ptr()
        ik_ptr = static._idx_k_cache.data_ptr()

        dt = static._torch_dtype
        qsa_tol = 2e-3 if dt == torch.bfloat16 else (5e-4 if dt == torch.float16 else 1e-5)
        xs = torch.tensor((rng.standard_normal((130, h_dim)) * 0.35).astype(np.float32), device=dev, dtype=dt)

        # Prefill 50 (< 64), step across 64 -> 90 (> 64)
        ye0 = eager.forward(xs[:50])
        ys0 = static.forward(xs[:50])
        assert float((ye0.float() - ys0.float()).abs().max().item()) < qsa_tol

        for pos in range(50, 90):
            ye = eager.forward(xs[pos : pos + 1])
            ys = static.forward(xs[pos : pos + 1])
            assert float((ye.float() - ys.float()).abs().max().item()) < qsa_tol, f"Static QSA drift at pos={pos}"
            assert static._pooled_idx_k.data_ptr() == pool_ptr
            assert static._idx_k_cache.data_ptr() == ik_ptr

        # Branching tree verification + partial rollback on static KV
        tree_plan = compile_tree_metadata([0, 1, 2, 3, 4, 5], [-1, 0, 0, 2, 2, 3])
        meta: dict[str, Any] = {
            "parent_list": list(tree_plan.parent_idx),
            "depth_list": list(tree_plan.depth),
            "anc_mask_list": list(tree_plan.anc_mask),
            "depth_dev": torch.tensor(tree_plan.depth, device=dev, dtype=torch.int32),
            "anc_mask_dev": torch.tensor(tree_plan.anc_mask, device=dev, dtype=torch.int32),
        }
        x_tree = torch.randn((6, h_dim), device=dev, dtype=dt) * 0.3
        win_path = [0, 2, 3]
        for j, nid in enumerate(win_path):
            x_tree[nid] = xs[90 + j]

        eager.begin_speculative()
        static.begin_speculative()
        eager.set_tree_metadata(meta)
        static.set_tree_metadata(meta)
        ye_t = eager.forward(x_tree)
        ys_t = static.forward(x_tree)
        eager.set_tree_metadata(None)
        static.set_tree_metadata(None)
        assert float((ye_t.float() - ys_t.float()).abs().max().item()) < qsa_tol

        eager.commit_speculative_tree(win_path, 6)
        static.commit_speculative_tree(win_path, 6)
        for pos in range(93, 105):
            ye = eager.forward(xs[pos : pos + 1])
            ys = static.forward(xs[pos : pos + 1])
            assert float((ye.float() - ys.float()).abs().max().item()) < qsa_tol
            assert static._pooled_idx_k.data_ptr() == pool_ptr


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_cudagraph_decode_mixin_unlocks_past_2048_qsa_budget() -> None:
    rng = np.random.default_rng(314)
    w = _make_qsa_weights(rng)
    qsa = QwenSparseAttentionMixer(
        hidden_dim=64,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        q_proj_w=w["q_proj_w"],
        k_proj_w=w["k_proj_w"],
        v_proj_w=w["v_proj_w"],
        o_proj_w=w["o_proj_w"],
        index_qk_proj_w=w["index_qk_proj_w"],
        idx_q_norm_w=w["idx_q_norm_w"],
        idx_k_norm_w=w["idx_k_norm_w"],
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=2048,
        block_size=4,
        backend="torch",
        device="cpu",
    )

    class _FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    class _FakeRouter:
        draft_mask = None

    class _FakeMoE:
        router = _FakeRouter()
        cuda_bank = None

    class _FakeBlock:
        def __init__(self, mixer: Any) -> None:
            self.mixer = mixer
            self.moe = _FakeMoE()
            self.skip_moe_in_draft = False

    class _FakeLFU:
        def step_and_maybe_decay(self) -> None:
            pass

    class _FakePool:
        lfu = _FakeLFU()

    class _DummyCGModel(CUDAGraphDecodeMixin):
        def __init__(self) -> None:
            self.backend = "torch"
            self.device = "cpu"
            self.hidden_dim = 64
            self.blocks = [_FakeBlock(qsa)]
            self.q38_ple_layer = None
            self._spec_hist_len = None
            self._spec_last_bucket_m = 0
            self._spec_verify_tokens = None
            self._spec_verify_hidden = None
            self._mtp_observer = None
            self._cg_enabled = True
            self._cg_max_seq_len = 8192
            self._cg_max_spec_m = 12
            self._cg_qsa_budget = 2048
            self._cg_qsa_mixers = (qsa,)
            self._cg_graphs: dict[tuple[int, bool, int], tuple[Any, Any, Any, Any]] = {}
            self.pool = _FakePool()
            self.captured_keys: list[tuple[int, bool, int]] = []

        def seq_len(self) -> int:
            return qsa._kv_len

        def embed_tokens(self, ids: list[int]) -> Any:
            return torch.zeros((len(ids), 64), dtype=torch.float16)

        def _capture_cuda_graph(self, m_tok: int, is_spec: bool, draft_kind: int = 0) -> tuple[Any, Any, Any, Any]:
            key = (m_tok, is_spec, draft_kind)
            self.captured_keys.append(key)
            entry = (
                _FakeGraph(),
                torch.zeros((m_tok, 64), dtype=torch.float16),
                torch.zeros((m_tok, 128), dtype=torch.float16),
                torch.zeros((m_tok, 64), dtype=torch.float16),
            )
            self._cg_graphs[key] = entry
            return entry

    m = _DummyCGModel()

    # Short context (cur_seq = 100 <= 2048): uses dense-bypass graph key (1, False, 0)
    qsa._kv_len = 100
    res_short = m._try_replay_cuda_graph([7])
    assert res_short is not None
    assert (1, False, 0) in m._cg_graphs

    # Past 2,048 QSA sparse_budget (cur_seq = 2052 and cur_seq = 4096): MUST NOT return None!
    qsa._kv_len = 2052
    res_2052 = m._try_replay_cuda_graph([7])
    assert res_2052 is not None, "CUDAGraph was shut off past 2048 QSA budget!"
    assert qsa._kv_len == 2053

    qsa._kv_len = 4096
    res_4096 = m._try_replay_cuda_graph([7])
    assert res_4096 is not None, "CUDAGraph must stay active up to _cg_max_seq_len (8192)!"
    assert qsa._kv_len == 4097
    # Sparse regime uses a distinct graph mode from dense bypass
    assert len(m.captured_keys) == 2

    # Beyond _cg_max_seq_len (8192): cleanly returns None
    qsa._kv_len = 8192
    assert m._try_replay_cuda_graph([7]) is None


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
@pytest.mark.parametrize("has_inject", [True, False])
@pytest.mark.parametrize("hidden_dim,low_rank", [(2048, 64), (128, 16)])
def test_triton_hc_norm_read_fused_matches_reference_and_read_from_normed(
    has_inject: bool,
    hidden_dim: int,
    low_rank: int,
) -> None:
    from zeromoe.kernels.cuda_fused_ops import triton_hc_norm_read_fused

    rng = np.random.default_rng(4242)
    c = 4
    w = c * hidden_dim
    hc_norm_w = (rng.standard_normal((w,)) * 0.08).astype(np.float32)
    down_w = (rng.standard_normal((low_rank, w)) * 0.05).astype(np.float32)
    up_w = (rng.standard_normal((w, low_rank)) * 0.05).astype(np.float32)
    inj_w = (rng.standard_normal((c, w)) * 0.05).astype(np.float32) if has_inject else None

    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev in devs:
        gr = FourStreamGatedResidual(
            hc_norm_w=hc_norm_w,
            input_mix_down_w=down_w,
            input_mix_up_w=up_w,
            block_inject_w=inj_w,
            num_streams=c,
            backend="torch",
            device=dev,
        )
        dt = gr.hc_norm_w.dtype
        h4_np = (rng.standard_normal((12, c, hidden_dim)) * 0.4).astype(np.float32)
        h4_all = torch.tensor(h4_np, device=dev, dtype=dt)

        down_nk = (
            gr._down_inj_wt.t().contiguous() if gr._down_inj_wt is not None else gr.down_wt.t().contiguous()
        )
        up_nk = gr.up_wt.t().contiguous()

        tol = 1e-2 if dt == torch.bfloat16 else 1e-3
        for m_tok in (1, 5, 12):
            h4 = h4_all[:m_tok]
            ref_mix, ref_inj = gr.read_reference(h4)
            got_mix, got_inj = gr.read(h4)
            dir_mix, dir_inj = triton_hc_norm_read_fused(
                h4,
                gr.hc_norm_w,
                down_nk,
                up_nk,
                gr.eps,
                has_inj=has_inject,
            )

            assert float((ref_mix.float() - got_mix.float()).abs().max().item()) < tol
            assert float((ref_mix.float() - dir_mix.float()).abs().max().item()) < tol

            # Also verify read_from_normed compatibility (when triton_slot_sum_hc_apply_and_rmsnorm pre-normed h4)
            hf = h4.to(torch.float32)
            norm = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + gr.eps)).to(dt) * gr.hc_norm_w.unsqueeze(0)
            pre_mix, pre_inj = gr.read_from_normed(norm)
            assert float((ref_mix.float() - pre_mix.float()).abs().max().item()) < tol

            if has_inject:
                assert ref_inj is not None and got_inj is not None and dir_inj is not None and pre_inj is not None
                assert float((ref_inj.float() - got_inj.float()).abs().max().item()) < tol
                assert float((ref_inj.float() - dir_inj.float()).abs().max().item()) < tol
                assert float((ref_inj.float() - pre_inj.float()).abs().max().item()) < tol
            else:
                assert ref_inj is None and got_inj is None and dir_inj is None and pre_inj is None

        # Float32 strict numerical parity (< 1e-4) against unfused reference
        gr_f32_norm_w = gr.hc_norm_w.float()
        gr_f32_down_nk = down_nk.float()
        gr_f32_up_nk = up_nk.float()
        h4_f32 = h4_all[:5].float()
        hf32 = h4_f32
        norm_f32 = (hf32 * torch.rsqrt(hf32.pow(2).mean(dim=-1, keepdim=True) + gr.eps)) * gr_f32_norm_w.unsqueeze(0)
        di_f32 = norm_f32.reshape(5, w) @ gr_f32_down_nk.t()
        low_f32 = torch.nn.functional.silu(di_f32[:, :low_rank] if has_inject else di_f32)
        mix_f32 = (low_f32 @ gr_f32_up_nk.t()).reshape(5, c, hidden_dim)
        ref_mix_f32 = (torch.sigmoid(mix_f32) * norm_f32).mean(dim=1)
        got_mix_f32, got_inj_f32 = triton_hc_norm_read_fused(
            h4_f32, gr_f32_norm_w, gr_f32_down_nk, gr_f32_up_nk, gr.eps, has_inj=has_inject
        )
        assert float((ref_mix_f32 - got_mix_f32).abs().max().item()) < 1e-4
        if has_inject:
            assert got_inj_f32 is not None
            ref_inj_f32 = 2.0 * torch.sigmoid(di_f32[:, low_rank:])
            assert float((ref_inj_f32 - got_inj_f32).abs().max().item()) < 1e-4

        # Batch invariance: M=1 row i vs M=5 batch
        b_mix, b_inj = triton_hc_norm_read_fused(
            h4_all[:5], gr.hc_norm_w, down_nk, up_nk, gr.eps, has_inj=has_inject
        )
        for i in range(5):
            r_mix, r_inj = triton_hc_norm_read_fused(
                h4_all[i : i + 1], gr.hc_norm_w, down_nk, up_nk, gr.eps, has_inj=has_inject
            )
            assert float((b_mix[i : i + 1].float() - r_mix.float()).abs().max().item()) < 1e-6
            if has_inject:
                assert b_inj is not None and r_inj is not None
                assert float((b_inj[i : i + 1].float() - r_inj.float()).abs().max().item()) < 1e-6

    # Cross-backend MLX equivalence
    if HAS_MLX:
        gr_mx = FourStreamGatedResidual(
            hc_norm_w=hc_norm_w,
            input_mix_down_w=down_w,
            input_mix_up_w=up_w,
            block_inject_w=inj_w,
            num_streams=c,
            backend="mlx",
        )
        gr_cpu = FourStreamGatedResidual(
            hc_norm_w=hc_norm_w,
            input_mix_down_w=down_w,
            input_mix_up_w=up_w,
            block_inject_w=inj_w,
            num_streams=c,
            backend="torch",
            device="cpu",
        )
        h4_sample = (rng.standard_normal((5, c, hidden_dim)) * 0.4).astype(np.float16)
        mx_mix, mx_inj = gr_mx.read(mx.array(h4_sample))
        th_mix, th_inj = gr_cpu.read(torch.tensor(h4_sample, dtype=torch.float16))
        mx.eval(mx_mix)
        assert float(np.max(np.abs(np.asarray(mx_mix, dtype=np.float32) - th_mix.float().numpy()))) < 1e-3
        if has_inject:
            assert mx_inj is not None and th_inj is not None
            mx.eval(mx_inj)
            assert float(np.max(np.abs(np.asarray(mx_inj, dtype=np.float32) - th_inj.float().numpy()))) < 1e-3
