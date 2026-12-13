"""Unit & Adversarial Parity Tests for 2-Stage `Q1_0` Certified Lossless Shadow `lm_head` (`M = 1..12`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from zeromoe.blocks import RMSNorm
from zeromoe.checkpoints import ZMoeManifest, pack_matrix_int4_g64
from zeromoe.hw_profile import TierAllocationPlan
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models import HybridMoEModel, resolve_model_spec


def _make_dummy_pool(num_experts: int = 8) -> Any:
    class _DummyLfu:
        def step_and_maybe_decay(self) -> bool:
            return False

    class _DummyManifest:
        hi_only = False

    class _DummyPool:
        def __init__(self) -> None:
            self.policy = "strict-int4"
            self.manifest = _DummyManifest()
            self.num_experts = num_experts
            self.hot_cap = num_experts
            self.warm_cap = 0
            self.tier_map = [np.arange(num_experts, dtype=np.int32)]
            self.nocache_ssd = False
            self.async_prefetcher = None
            self.direct_prefetcher = None
            self.use_direct_arena = False
            self.lfu = _DummyLfu()

        def step_lfu_decay(self) -> None:
            return None

    return _DummyPool()


def _make_minimal_model_for_lm_head(
    *,
    vocab_size: int,
    hidden_dim: int,
    backend: str,
) -> HybridMoEModel:
    rng = np.random.default_rng(2026)
    q4_head = pack_matrix_int4_g64((rng.standard_normal((vocab_size, hidden_dim)) * 0.04).astype(np.float32))
    # Tie embed_w = q4_head so we do not allocate duplicate float matrices for 65536x512
    norm = RMSNorm(np.ones((hidden_dim,), dtype=np.float32), eps=1e-6, backend=backend, device="cpu")
    spec = resolve_model_spec("qwen3_moe")
    manifest = ZMoeManifest(
        format_version="1",
        model_id="test/Q1ShadowHead",
        model_type="qwen3_moe",
        num_layers=0,
        num_experts=8,
        top_k=2,
        hidden_dim=hidden_dim,
        moe_inter_dim=hidden_dim,
        group_size=64,
        layout={},
        skipped_multimodal_tensors=0,
        classified_tensor_count=3,
    )
    plan = TierAllocationPlan(
        execution_mode="mode_a_whole_graph",
        memory_budget_bytes=0,
        dense_trunk_bytes=0,
        kv_state_reserve_bytes=0,
        hot_4bit_slots_per_layer=8,
        warm_2bit_slots_per_layer=0,
        ssd_stage_slots=0,
        tier2_ssd_experts_per_layer=0,
        predicted_hit_rate=1.0,
    )
    dev = None if backend == "mlx" else "cpu"
    return HybridMoEModel(
        spec=spec,
        manifest=manifest,
        budget_plan=plan,
        pool=_make_dummy_pool(8),
        embed_w=q4_head,
        final_norm=norm,
        lm_head_w=q4_head,
        blocks=[],
        backend=backend,
        device=dev,
    )


def test_q1_g128_pack_and_upper_bound_certificate() -> None:
    from zeromoe._rs import py_pack_q1_g128, py_pack_q1_g128_from_int4_g64
    from zeromoe.kernels.q1_shadow_lm_head import Q1ShadowLmHead

    rng = np.random.default_rng(1337)
    vocab_size, hidden_dim = 1024, 512
    w_raw = (rng.standard_normal((vocab_size, hidden_dim)) * 0.05 - 0.015).astype(np.float32)
    # Include an adversarial constant/zero-variance row and high-outlier row
    w_raw[0, :] = -0.03125
    w_raw[1, ::16] = 0.75
    q4 = pack_matrix_int4_g64(w_raw)
    w_exact = q4.dequantize_f32()

    s_b, m_b, a_b, r_b = py_pack_q1_g128(w_exact.tobytes(), vocab_size, hidden_dim)
    s_b2, m_b2, a_b2, r_b2 = py_pack_q1_g128_from_int4_g64(
        q4.qweight.tobytes(),
        q4.scales.tobytes(),
        q4.biases.tobytes(),
        vocab_size,
        hidden_dim,
    )
    assert s_b == s_b2
    assert m_b == m_b2
    assert a_b == a_b2
    assert r_b == r_b2

    sign_u32 = np.frombuffer(s_b, dtype=np.uint32).reshape(vocab_size, hidden_dim // 32)
    mean_f16 = np.frombuffer(m_b, dtype=np.float16).reshape(vocab_size, hidden_dim // 128)
    scale_f16 = np.frombuffer(a_b, dtype=np.float16).reshape(vocab_size, hidden_dim // 128)
    row_res_l2_f16 = np.frombuffer(r_b, dtype=np.float16).reshape(vocab_size)

    # Reconstruct w_hat from packed sign bits + fp16 mean + fp16 scale
    bits = np.unpackbits(np.ascontiguousarray(sign_u32).view(np.uint8), axis=-1, bitorder="little")
    signs = (2.0 * bits.astype(np.float32) - 1.0).reshape(vocab_size, hidden_dim // 128, 128)
    w_hat = (
        mean_f16.astype(np.float32)[:, :, None] + scale_f16.astype(np.float32)[:, :, None] * signs
    ).reshape(vocab_size, hidden_dim)

    residual = w_exact - w_hat
    true_row_res_l2 = np.linalg.norm(residual, axis=-1)
    stored_res_l2 = row_res_l2_f16.astype(np.float32)

    # Stored FP16 residual norm must strictly upper-bound true ||r_v||_2 while staying within ~1.002x padding
    assert np.all(stored_res_l2 >= true_row_res_l2)
    non_trivial = true_row_res_l2 > 1e-3
    assert np.all(stored_res_l2[non_trivial] <= true_row_res_l2[non_trivial] * 1.005 + 1e-4)

    # Check Qwen4-35B-A3B (248,320 x 2,048) projected shadow footprint (< 77 MiB vs 285.5 MiB INT4)
    qwen4_shadow_bytes = 248_320 * ((2048 // 32) * 4 + (2048 // 128) * 4 + 2)
    qwen4_int4_bytes = 248_320 * ((2048 // 8) * 4 + (2048 // 64) * 4)
    assert qwen4_shadow_bytes < 81_000_000
    assert qwen4_shadow_bytes / qwen4_int4_bytes < 0.28

    # Verify Cauchy-Schwarz upper bound U_{m,v} >= ell^{exact}_{m,v} across random + worst-case residual-aligned x
    x_batch = rng.standard_normal((12, hidden_dim)).astype(np.float32)
    # Row 0: worst-case Cauchy-Schwarz equality direction (parallel to residual[7])
    x_batch[0] = residual[7] / max(float(true_row_res_l2[7]), 1e-6) * 15.0
    # Row 1: all-positive vector against negative weights
    x_batch[1] = np.abs(rng.standard_normal((hidden_dim,), dtype=np.float32)) + 1.0

    exact_logits = x_batch @ w_exact.T
    shadow = Q1ShadowLmHead.from_prepacked_int4(q4, backend="numpy")
    approx_logits, ub_logits = shadow.approx_logits_and_upper_bound(x_batch)
    np.testing.assert_allclose(approx_logits, x_batch @ w_hat.T, rtol=1e-4, atol=1e-4)
    assert np.all(ub_logits >= exact_logits), (
        f"Upper bound violated by max {float(np.max(exact_logits - ub_logits)):.3e}"
    )


@pytest.mark.parametrize(
    "backend",
    [
        "numpy",
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="MLX unavailable")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="PyTorch unavailable")),
    ],
)
def test_q1_shadow_lm_head_exact_argmax_under_adversarial_clusters(backend: str) -> None:
    from zeromoe.kernels.q1_shadow_lm_head import Q1ShadowLmHead

    rng = np.random.default_rng(42)
    vocab_size, hidden_dim = 8192, 512

    def _to_backend(arr_f32: np.ndarray) -> Any:
        if backend == "numpy":
            return arr_f32
        if backend == "mlx":
            import mlx.core as mx

            return mx.array(arr_f32)
        import torch

        return torch.as_tensor(arr_f32, dtype=torch.float32)

    def _ids_to_np(t: Any) -> np.ndarray:
        if backend == "numpy":
            return np.asarray(t, dtype=np.int64)
        if backend == "mlx":
            import mlx.core as mx

            mx.eval(t)
            return np.asarray(t, dtype=np.int64)
        return t.detach().cpu().numpy().astype(np.int64)

    # 1. Confident / peaked predictions across M = 1..12: verify shortlist HIT (0 fallbacks) + 100% exact argmax
    w_norm_f32 = (rng.standard_normal((vocab_size, hidden_dim)) * 0.04).astype(np.float32)
    q4_peaked = pack_matrix_int4_g64(w_norm_f32)
    w_peaked_deq = q4_peaked.dequantize_f32()
    shadow_peaked = Q1ShadowLmHead.from_prepacked_int4(q4_peaked, backend=backend)

    targets = rng.integers(0, vocab_size, size=(12,))
    x_peaked_all = np.empty((12, hidden_dim), dtype=np.float32)
    for m_i in range(12):
        sig = w_peaked_deq[int(targets[m_i])]
        x_peaked_all[m_i] = sig * (20.0 / max(float(np.linalg.norm(sig)), 1e-6)) + (
            0.05 * rng.standard_normal((hidden_dim,)).astype(np.float32)
        )

    for m_tok in range(1, 13):
        xm = x_peaked_all[:m_tok]
        ref_ids = np.argmax(xm @ w_peaked_deq.T, axis=-1)
        got_ids, fb_mask = shadow_peaked.argmax_certified_with_stats(
            _to_backend(xm), exact_int4_head=q4_peaked, shortlist_k=256
        )
        got_np = _ids_to_np(got_ids)
        fb_np = _ids_to_np(fb_mask)
        np.testing.assert_array_equal(got_np, ref_ids)
        assert np.all(fb_np == 0), f"Expected certified shortlist hit (0 fallbacks) for M={m_tok}, got {fb_np}"

    # 2. Adversarial tightly clustered all-negative logits across M = 1..12 (Review Focus #1):
    # Forces max_exact_shortlist < max_outside_upper_bound -> automatic fallback + 100.00% exact argmax!
    w_neg_f32 = (-0.05 + 0.002 * rng.standard_normal((vocab_size, hidden_dim))).astype(np.float32)
    q4_neg = pack_matrix_int4_g64(w_neg_f32)
    w_neg_deq = q4_neg.dequantize_f32()
    shadow_neg = Q1ShadowLmHead.from_prepacked_int4(q4_neg, backend=backend)

    x_pos_all = (np.abs(rng.standard_normal((12, hidden_dim))) + 0.5).astype(np.float32)
    ref_neg_logits_all = x_pos_all @ w_neg_deq.T
    assert float(np.max(ref_neg_logits_all)) < 0.0, "All logits must be strictly negative"

    saw_fallback = False
    for m_tok in range(1, 13):
        xm = x_pos_all[:m_tok]
        ref_ids = np.argmax(ref_neg_logits_all[:m_tok], axis=-1)
        got_ids, fb_mask = shadow_neg.argmax_certified_with_stats(
            _to_backend(xm), exact_int4_head=q4_neg, shortlist_k=128
        )
        got_np = _ids_to_np(got_ids)
        fb_np = _ids_to_np(fb_mask)
        if np.any(fb_np != 0):
            saw_fallback = True
        np.testing.assert_array_equal(got_np, ref_ids)
    assert saw_fallback, "Adversarial all-negative cluster must exercise automatic certificate-failure fallback"

    # 3. Adversarial near-ties (~1e-5 margin) + exact 0.0 tie smallest-index rule + mixed hit/fallback batch!
    w_tie_f32 = (rng.standard_normal((vocab_size, hidden_dim)) * 0.02).astype(np.float32)
    # Make rows 17 and 5432 identical prior to INT4 packing for exact 0.0 tie test
    w_tie_f32[5432] = w_tie_f32[17].copy()
    q4_tie = pack_matrix_int4_g64(w_tie_f32)
    w_tie_deq = q4_tie.dequantize_f32()
    np.testing.assert_array_equal(w_tie_deq[17], w_tie_deq[5432])

    # Craft x_near_tie [4, H]:
    # - Row 0: exact logit of v_win=6100 exceeds v_close=311 by ~1e-5!
    v_win, v_close = 6100, 311
    d_vec = w_tie_deq[v_win] - w_tie_deq[v_close]
    s_vec = w_tie_deq[v_win] + w_tie_deq[v_close]
    # Orthogonalize s_vec against d_vec so s_vec boosts both v_win and v_close equally above all other 8190 rows,
    # while alpha * d_vec sets exact margin (w_win - w_close)^T x = 1.0e-5!
    d_unit = d_vec / float(np.linalg.norm(d_vec))
    s_orth = s_vec - float(np.dot(s_vec, d_unit)) * d_unit
    s_unit = s_orth / float(np.linalg.norm(s_orth))
    target_margin = 1.0e-5
    x_row0 = 40.0 * s_unit + (target_margin / float(np.linalg.norm(d_vec))) * d_unit
    logits_row0 = x_row0 @ w_tie_deq.T
    margin_actual = float(logits_row0[v_win] - logits_row0[v_close])
    assert 5e-6 <= margin_actual <= 2e-5
    assert int(np.argmax(logits_row0)) == v_win

    # - Row 1: aligned with tied row 17 == row 5432 -> exact argmax MUST pick smallest index 17!
    x_row1 = w_tie_deq[17] * (30.0 / float(np.linalg.norm(w_tie_deq[17])))
    assert int(np.argmax(x_row1 @ w_tie_deq.T)) == 17

    # - Row 2: clean shortlist hit on row 2048
    x_row2 = w_tie_deq[2048] * (30.0 / float(np.linalg.norm(w_tie_deq[2048])))
    # - Row 3: near-tie flipped the other way (-1e-5 -> v_close wins!)
    x_row3 = 40.0 * s_unit - (target_margin / float(np.linalg.norm(d_vec))) * d_unit
    assert int(np.argmax(x_row3 @ w_tie_deq.T)) == v_close

    x_mixed = np.stack([x_row0, x_row1, x_row2, x_row3], axis=0).astype(np.float32)
    shadow_tie = Q1ShadowLmHead.from_prepacked_int4(q4_tie, backend=backend)
    got_tie_ids, fb_tie = shadow_tie.argmax_certified_with_stats(
        _to_backend(x_mixed), exact_int4_head=q4_tie, shortlist_k=64
    )
    np.testing.assert_array_equal(_ids_to_np(got_tie_ids), np.array([v_win, 17, 2048, v_close], dtype=np.int64))
    fb_tie_np = _ids_to_np(fb_tie)
    assert fb_tie_np[2] == 0, "Confident row 2 in mixed batch should remain certified without fallback"

    # 4. On Apple MLX Metal: enforce strictly 0 intermediate mx.eval() syncs during forward!
    if backend == "mlx":
        import mlx.core as mx

        orig_eval = mx.eval
        eval_calls = 0

        def _counting_eval(*args: Any, **kwargs: Any) -> Any:
            nonlocal eval_calls
            eval_calls += 1
            return orig_eval(*args, **kwargs)

        xm_hit_mx = mx.array(x_peaked_all[:5])
        xm_fb_mx = mx.array(x_pos_all[:5])
        orig_eval(xm_hit_mx, xm_fb_mx)
        # Warm up Metal kernel compilation cache once before counting runtime mx.eval syncs
        _ = shadow_peaked.argmax_certified(xm_hit_mx, shortlist_k=256)
        orig_eval(_)

        eval_calls = 0
        mx.eval = _counting_eval  # type: ignore[assignment]
        try:
            lazy_hit = shadow_peaked.argmax_certified(xm_hit_mx, shortlist_k=256)
            lazy_fb = shadow_neg.argmax_certified(xm_fb_mx, shortlist_k=128)
            assert eval_calls == 0, f"MLX Q1ShadowLmHead invoked mx.eval {eval_calls} times inside lazy forward!"
        finally:
            mx.eval = orig_eval  # type: ignore[assignment]
        orig_eval(lazy_hit, lazy_fb)
        np.testing.assert_array_equal(
            np.asarray(lazy_hit, dtype=np.int64),
            np.argmax(x_peaked_all[:5] @ w_peaked_deq.T, axis=-1),
        )
        np.testing.assert_array_equal(np.asarray(lazy_fb, dtype=np.int64), np.argmax(ref_neg_logits_all[:5], axis=-1))


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="MLX unavailable")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="PyTorch unavailable")),
    ],
)
def test_model_project_logits_uses_q1_shadow_for_large_vocab_greedy(backend: str) -> None:
    rng = np.random.default_rng(777)
    hidden_dim = 512
    large_vocab = 65536
    model = _make_minimal_model_for_lm_head(vocab_size=large_vocab, hidden_dim=hidden_dim, backend=backend)

    # 1. Must NOT eagerly allocate Q1 shadow before greedy decode requests it
    assert model.q1_shadow_lm_head is None

    h_np = (rng.standard_normal((12, hidden_dim)) * 0.5).astype(np.float16)
    if backend == "mlx":
        import mlx.core as mx

        h_dev: Any = mx.array(h_np)
        mx.eval(h_dev)
    else:
        import torch

        h_dev = torch.as_tensor(h_np, dtype=torch.float16)

    # 2. Full logits path (sampling / PPL / MTP distillation) returns [M, V] seamlessly without building shadow
    full_logits = model.project_logits(h_dev[:5])
    assert tuple(int(d) for d in full_logits.shape) == (5, large_vocab)
    assert model.q1_shadow_lm_head is None

    if backend == "mlx":
        import mlx.core as mx

        mx.eval(full_logits)
        ref_full_argmax_12 = np.asarray(mx.argmax(model.project_logits(h_dev), axis=-1), dtype=np.int64)
    else:
        import torch

        ref_full_argmax_12 = torch.argmax(model.project_logits(h_dev), dim=-1).detach().cpu().numpy().astype(np.int64)

    # 3. Greedy path lazily attaches Q1ShadowLmHead for vocab_size >= 65536 and matches exact full-vocab argmax
    for m_tok in (1, 5, 12):
        g_ids = model.project_logits(h_dev[:m_tok], greedy_only=True)
        g_ids_helper = model.project_greedy_tokens(h_dev[:m_tok])
        assert model.q1_shadow_lm_head is not None
        if backend == "mlx":
            import mlx.core as mx

            mx.eval(g_ids, g_ids_helper)
            got1 = np.asarray(g_ids, dtype=np.int64)
            got2 = np.asarray(g_ids_helper, dtype=np.int64)
        else:
            got1 = g_ids.detach().cpu().numpy().astype(np.int64)
            got2 = g_ids_helper.detach().cpu().numpy().astype(np.int64)
        assert got1.shape == (m_tok,)
        np.testing.assert_array_equal(got1, ref_full_argmax_12[:m_tok])
        np.testing.assert_array_equal(got2, ref_full_argmax_12[:m_tok])

    # 4. Small-vocab model (< 65536) does NOT build Q1 shadow, while greedy_only=True still works seamlessly
    small_model = _make_minimal_model_for_lm_head(vocab_size=2048, hidden_dim=hidden_dim, backend=backend)
    small_greedy = small_model.project_logits(h_dev[:4], greedy_only=True)
    small_full = small_model.project_logits(h_dev[:4], greedy_only=False)
    assert small_model.q1_shadow_lm_head is None
    if backend == "mlx":
        import mlx.core as mx

        mx.eval(small_greedy, small_full)
        np.testing.assert_array_equal(
            np.asarray(small_greedy, dtype=np.int64),
            np.asarray(mx.argmax(small_full, axis=-1), dtype=np.int64),
        )
    else:
        import torch

        np.testing.assert_array_equal(
            small_greedy.detach().cpu().numpy().astype(np.int64),
            torch.argmax(small_full, dim=-1).detach().cpu().numpy().astype(np.int64),
        )


@pytest.mark.parametrize(
    "backend",
    [
        "numpy",
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="MLX unavailable")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="PyTorch unavailable")),
    ],
)
def test_q1_shadow_project_greedy_or_topk_and_float_weights(backend: str) -> None:
    from zeromoe.kernels.q1_shadow_lm_head import Q1ShadowLmHead

    rng = np.random.default_rng(909)
    vocab_size, hidden_dim = 1024, 256
    w_f32 = (rng.standard_normal((vocab_size, hidden_dim)) * 0.05).astype(np.float32)
    q4 = pack_matrix_int4_g64(w_f32)
    w_deq = q4.dequantize_f32()
    x_np = rng.standard_normal((4, hidden_dim)).astype(np.float32)

    if backend == "numpy":
        x_dev: Any = x_np
    elif backend == "mlx":
        import mlx.core as mx

        x_dev = mx.array(x_np)
        mx.eval(x_dev)
    else:
        import torch

        x_dev = torch.as_tensor(x_np, dtype=torch.float32)

    # 1. project_greedy_or_topk with PrepackedInt4Weight (full logits + greedy + shortlist_k >= V)
    sh_q4 = Q1ShadowLmHead.from_prepacked_int4(q4, backend=backend)
    approx, ub = sh_q4.approx_logits_and_upper_bound(x_dev)
    full_logits = sh_q4.project_greedy_or_topk(x_dev, need_full_logits=True)
    greedy_ids = sh_q4.project_greedy_or_topk(x_dev, shortlist_k=128, need_full_logits=False)
    full_k_ids = sh_q4.argmax_certified(x_dev, shortlist_k=vocab_size + 64)

    if backend == "mlx":
        import mlx.core as mx

        mx.eval(approx, ub, full_logits, greedy_ids, full_k_ids)
    ref_logits = x_np @ w_deq.T
    ub_np = np.asarray(ub, dtype=np.float32) if backend != "torch" else ub.detach().cpu().numpy()
    full_np = np.asarray(full_logits, dtype=np.float32) if backend != "torch" else full_logits.detach().cpu().numpy()
    greedy_np = np.asarray(greedy_ids, dtype=np.int64) if backend != "torch" else greedy_ids.detach().cpu().numpy()
    full_k_np = np.asarray(full_k_ids, dtype=np.int64) if backend != "torch" else full_k_ids.detach().cpu().numpy()

    assert np.all(ub_np >= ref_logits)
    np.testing.assert_allclose(full_np, ref_logits, rtol=1e-2, atol=2e-2)
    np.testing.assert_array_equal(greedy_np, np.argmax(ref_logits, axis=-1))
    np.testing.assert_array_equal(full_k_np, np.argmax(ref_logits, axis=-1))

    # 2. from_float_weights path
    w_exact_dev: Any = (
        w_f32
        if backend == "numpy"
        else (mx.array(w_f32) if backend == "mlx" else torch.as_tensor(w_f32, dtype=torch.float32))
    )
    sh_flt = Q1ShadowLmHead.from_float_weights(w_f32, backend=backend, default_exact_head=w_exact_dev)
    flt_ids = sh_flt.argmax_certified(x_dev, shortlist_k=64)
    if backend == "mlx":
        mx.eval(flt_ids)
    flt_np = np.asarray(flt_ids, dtype=np.int64) if backend != "torch" else flt_ids.detach().cpu().numpy()
    np.testing.assert_array_equal(flt_np, np.argmax(x_np @ w_f32.T, axis=-1))


@pytest.mark.parametrize(
    "backend",
    [
        "numpy",
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="MLX unavailable")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="PyTorch unavailable")),
    ],
)
def test_q1_shadow_non_pow2_shortlist_and_zero_norm_inf_guard(backend: str) -> None:
    import inspect

    from zeromoe.kernels.q1_shadow_lm_head import (
        Q1ShadowLmHead,
        triton_q1_shortlist_and_exact_int4_lm_head,
    )

    # Verify Triton Stage-2 uses fixed power-of-2 BLOCK_C=16 and guards x_norm > 0.0 against 0.0 * inf -> NaN
    src = inspect.getsource(triton_q1_shortlist_and_exact_int4_lm_head)
    assert "block_c = 16\n" in src or "block_c = 16 " in src
    assert "if k_eff >= 16 else k_eff" not in src

    rng = np.random.default_rng(314)
    vocab_size, hidden_dim = 512, 256
    w_f32 = (rng.standard_normal((vocab_size, hidden_dim)) * 0.05).astype(np.float32)
    # Row 0 overflows FP16 residual norm (`||r_0||_2 > 65504 -> inf`) to test `0.0 * inf -> NaN` guard
    w_f32[0, ::2] = 5000.0
    w_f32[0, 1::2] = -5000.0
    w_exact_dev: Any
    if backend == "numpy":
        w_exact_dev = w_f32
    elif backend == "mlx":
        import mlx.core as mx

        w_exact_dev = mx.array(w_f32)
        mx.eval(w_exact_dev)
    else:
        import torch

        w_exact_dev = torch.as_tensor(w_f32, dtype=torch.float32)

    sh = Q1ShadowLmHead.from_float_weights(w_f32, backend=backend, default_exact_head=w_exact_dev)

    # Zero-norm row + non-zero rows evaluated across non-power-of-2 shortlists (k = 3, 5, 7)
    x_np = np.zeros((3, hidden_dim), dtype=np.float32)
    x_np[1] = rng.standard_normal((hidden_dim,), dtype=np.float32)
    x_np[2] = w_f32[123] / max(float(np.linalg.norm(w_f32[123])), 1e-6)
    x_dev: Any = (
        x_np
        if backend == "numpy"
        else (mx.array(x_np) if backend == "mlx" else torch.as_tensor(x_np, dtype=torch.float32))
    )
    if backend == "mlx":
        mx.eval(x_dev)

    approx, ub = sh.approx_logits_and_upper_bound(x_dev)
    if backend == "mlx":
        mx.eval(approx, ub)
    ub_np = np.asarray(ub, dtype=np.float32) if backend != "torch" else ub.detach().cpu().numpy()
    assert not np.any(np.isnan(ub_np)), "0.0 * inf produced NaN in upper bound!"

    ref_ids = np.argmax(x_np @ w_f32.T, axis=-1)
    for k_short in (3, 5, 7):
        got = sh.argmax_certified(x_dev, shortlist_k=k_short)
        if backend == "mlx":
            mx.eval(got)
        got_np = np.asarray(got, dtype=np.int64) if backend != "torch" else got.detach().cpu().numpy()
        np.testing.assert_array_equal(got_np, ref_ids)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="MLX unavailable")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="PyTorch unavailable")),
    ],
)
def test_spec_engine_generate_greedy_uses_q1_shadow_and_matches_exact(backend: str) -> None:
    from zeromoe.speculate.engine import MoESpecEngine

    vocab_size, hidden_dim = 65536, 512
    model_q1 = _make_minimal_model_for_lm_head(vocab_size=vocab_size, hidden_dim=hidden_dim, backend=backend)
    if backend == "mlx":
        assert model_q1.q1_shadow_max_m == 1  # MLX default caps Q1_0 at M=1 (+43% vs quantized_matmul)
    model_q1.q1_shadow_max_m = 4
    model_ref = _make_minimal_model_for_lm_head(vocab_size=vocab_size, hidden_dim=hidden_dim, backend=backend)

    # Synthetic drafter proposing 3 tokens so speculative verify (`M=4`) and 1-tok (`M=1`) both execute
    def _dummy_drafter(_h: Any, cur_tok: int, _seq: list[int], k: int) -> list[int]:
        return [(cur_tok + 1 + i) % vocab_size for i in range(k)]

    eng_q1 = MoESpecEngine(
        model_q1,
        max_draft_tokens=3,
        enable_suffix_automaton=True,
        enable_dflash=False,
        enable_native_mtp=False,
        enable_rss_fallback=False,
        external_drafter=_dummy_drafter,
        tree_mode="off",
        use_q1_shadow=True,
    )
    eng_ref = MoESpecEngine(
        model_ref,
        max_draft_tokens=3,
        enable_suffix_automaton=True,
        enable_dflash=False,
        enable_native_mtp=False,
        enable_rss_fallback=False,
        external_drafter=_dummy_drafter,
        tree_mode="off",
        use_q1_shadow=False,
    )

    prompt = [10, 25, 100, 10, 25]
    res_q1 = eng_q1.generate(prompt, max_new_tokens=8, temperature=0.0, use_radix_cache=False)
    res_ref = eng_ref.generate(prompt, max_new_tokens=8, temperature=0.0, use_radix_cache=False)

    assert model_ref.q1_shadow_lm_head is None
    assert model_q1.q1_shadow_lm_head is not None
    assert model_q1.q1_shadow_lm_head.calls >= 2
    assert res_q1.output_tokens == res_ref.output_tokens
    assert len(res_q1.output_tokens) == 8

    # Sampling (`temperature > 0.0`) must keep full [M, V] logits and never allocate/call Q1 shadow
    model_sample = _make_minimal_model_for_lm_head(vocab_size=vocab_size, hidden_dim=hidden_dim, backend=backend)
    eng_sample = MoESpecEngine(
        model_sample,
        max_draft_tokens=0,
        enable_suffix_automaton=False,
        enable_dflash=False,
        enable_native_mtp=False,
        enable_rss_fallback=False,
        tree_mode="off",
    )
    res_sample = eng_sample.generate(prompt, max_new_tokens=4, temperature=0.7, use_radix_cache=False)
    assert len(res_sample.output_tokens) == 4
    assert model_sample.q1_shadow_lm_head is None
