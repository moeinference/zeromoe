"""Unit tests for `.zmoe` Progressive `2+2` Slab, Hardware Budget Planner, and 3-Tier Expert Pool."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from zeromoe.hw_profile import HardwareProfile, plan_tier_allocation
from zeromoe.runtime.expert_pool import TieredExpertPool
from zeromoe.slab_format import (
    ExpertRecordLayout,
    build_zmoe_slab_from_experts,
    dequantize_block_fp8,
    load_dense_trunk,
)


def test_hardware_budget_planner_mode_a_vs_mode_b() -> None:
    layout = ExpertRecordLayout.from_dims(2048, 768)
    # Qwen3.8-Flash-Next 176B shape: 48 layers x 512 experts, top-10, 2.7 GiB dense trunk
    hw_m5_24g = HardwareProfile(
        backend="mlx",
        device_name="Apple M5",
        vram_bytes=20 * 1024**3,
        host_ram_bytes=24 * 1024**3,
        nvme_read_gb_s=6.5,
        is_unified_memory=True,
    )
    # Under Colibri's 16.6 GiB RSS cap (32 cached experts/layer in Colibri) -> Mode B with >160 cached experts (>5x)!
    plan_16g = plan_tier_allocation(
        hw_m5_24g,
        num_layers=48,
        num_experts=512,
        top_k=10,
        dense_trunk_bytes=int(2.7 * 1024**3),
        hot_4bit_expert_bytes=layout.hot_4bit_expert_bytes,
        warm_2bit_expert_bytes=layout.hi_record_bytes,
        memory_budget_gb=16.6,
    )
    assert plan_16g.execution_mode == "mode_b_nvme_stream"
    assert plan_16g.hot_4bit_slots_per_layer + plan_16g.warm_2bit_slots_per_layer >= 160

    # Under 42 GiB budget (vs 130 GiB needed by Colibri FP8!) -> all 512x48 experts fit -> Mode A!
    plan_42g = plan_tier_allocation(
        hw_m5_24g,
        num_layers=48,
        num_experts=512,
        top_k=10,
        dense_trunk_bytes=int(2.7 * 1024**3),
        hot_4bit_expert_bytes=layout.hot_4bit_expert_bytes,
        warm_2bit_expert_bytes=layout.hi_record_bytes,
        memory_budget_gb=42.0,
    )
    assert plan_42g.execution_mode == "mode_a_whole_graph"
    assert plan_42g.tier2_ssd_experts_per_layer == 0


def test_zmoe_2plus2_slab_3tier_pool_promotion_and_turbo_budget(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    num_layers, num_experts, top_k = 2, 12, 4
    k_dim, n_dim = 128, 64

    def _gen_experts():
        for l_i in range(num_layers):
            for e_i in range(num_experts):
                w13 = (rng.standard_normal((2 * n_dim, k_dim)) * 0.05).astype(np.float32)
                w2 = (rng.standard_normal((k_dim, n_dim)) * 0.05).astype(np.float32)
                yield (l_i, e_i, w13, w2)

    slab_dir = tmp_path / "toy.zmoe"
    manifest = build_zmoe_slab_from_experts(
        slab_dir,
        model_id="test/toy-moe",
        model_type="qwen4_moe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=k_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_gen_experts(),
        dense_tensors={
            "model.embed_tokens.weight": np.ones((32, k_dim), dtype=np.float16),
            "visual.patch_embed.weight": np.ones((8, 8), dtype=np.float16),  # must be filtered out!
            "mtp.head.weight": np.ones((16, k_dim), dtype=np.float16),
        },
    )
    assert manifest.skipped_multimodal_tensors == 1
    assert manifest.has_native_mtp is True
    dense = load_dense_trunk(slab_dir)
    assert "visual.patch_embed.weight" not in dense

    # Create 3-tier pool: 3 Hot (0..2), 3 Warm (3..5), 6 Cold on SSD (6..11)
    pool = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=3,
        warm_slots_per_layer=3,
        ssd_stage_slots=8,
        policy="turbo",
        tau_ssd_turbo=0.03,
        nocache_ssd=True,
    )
    # Token 0 hits hot(0), warm(4), high-weight ssd(10), and tiny-weight ssd(11, weight=0.01 -> pruned in turbo!)
    ids = np.array([[0, 4, 10, 11], [1, 3, 10, 2]], dtype=np.int32)
    ws = np.array([[0.50, 0.25, 0.24, 0.01], [0.25, 0.25, 0.25, 0.25]], dtype=np.float32)
    res_ids, res_ws, staged = pool.resolve_step_experts(0, ids, ws)

    assert res_ids[0, 3] == -1  # pruned single-token tiny-weight SSD tail!
    assert abs(float(res_ws[0].sum()) - 1.0) < 1e-5
    assert 10 in staged and 11 not in staged

    # Hammer SSD expert 10 and Warm expert 4 so Online-LFU promotes both into Tier 0 Hot 4-bit!
    for _ in range(12):
        pool.lfu.record_layer(0, [10, 4])
    swaps = pool.rebalance_layer_hot_set(0, hysteresis=2)
    assert swaps == 2
    assert pool.tier_map[0, 10] >= 0
    assert pool.tier_map[0, 4] >= 0


def test_block_fp8_e4m3_dequantizer() -> None:
    # 0x38 in E4M3FN = sign 0, exp 7 (2^0), mant 0 -> 1.0; 0x40 = exp 8 (2^1) -> 2.0
    raw = np.full((128, 128), 0x40, dtype=np.uint8)
    scale = np.array([[0.25]], dtype=np.float32)
    deq = dequantize_block_fp8(raw, scale, block=128)
    assert np.allclose(deq, 0.5)


def test_expertflow_ssd_async_prefetch_session_lfu_and_nucleus(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    num_layers, num_experts, k_dim, n_dim = 2, 16, 128, 64
    slab_dir = tmp_path / "ef_ssd.zmoe"

    def _gen():
        for l_idx in range(num_layers):
            for e_idx in range(num_experts):
                yield (
                    l_idx,
                    e_idx,
                    rng.standard_normal((2 * n_dim, k_dim)).astype(np.float32) * 0.05,
                    rng.standard_normal((k_dim, n_dim)).astype(np.float32) * 0.05,
                )

    build_zmoe_slab_from_experts(
        slab_dir,
        model_id="test-ef-ssd",
        model_type="qwen4_moe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=4,
        hidden_dim=k_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_gen(),
        dense_tensors={"model.embed_tokens.weight": np.ones((16, k_dim), dtype=np.float16)},
    )

    pool = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=0,
        warm_slots_per_layer=4,
        policy="nucleus",
        nucleus_p=0.88,
        min_ssd_weight=0.04,
        nocache_ssd=True,
    )
    assert pool.async_prefetcher is not None

    # 1) Async double-buffered prefetch hits cleanly with zero extra disk miss!
    n_sub = pool.submit_async_prefetch(0, [10, 12])
    assert n_sub == 2
    ids = np.array([[10, 12, 14, 15]], dtype=np.int32)
    # 10 (0.55) + 12 (0.35) already reach 0.90 >= 0.88; 14 (0.08) and 15 (0.02) are uncached SSD tails -> pruned!
    ws = np.array([[0.55, 0.35, 0.08, 0.02]], dtype=np.float32)
    res_ids, res_ws, staged = pool.resolve_step_experts(0, ids, ws)
    assert pool.telemetry.async_prefetch_hits == 2
    assert pool.telemetry.async_prefetch_misses == 0
    assert pool.telemetry.tier2_nucleus_pruned == 2
    assert res_ids[0, 2] == -1 and res_ids[0, 3] == -1
    assert abs(float(res_ws[0].sum()) - 1.0) < 1e-5
    assert 10 in staged and 12 in staged and 14 not in staged

    # 2) Dynamic Session-LFU SSD -> Warm promotion replaces static 0..3 with actual session-hot 10, 12!
    for _ in range(5):
        pool.lfu.record_layer(0, [10, 12])
    swapped = pool.promote_session_lfu_to_warm(0, min_hits=2)
    assert len(swapped) >= 2
    assert pool.tier_map[0, 10] <= -2 and pool.tier_map[0, 12] <= -2
    assert pool.telemetry.lfu_promotions_to_warm >= 2


def test_checkpoint_profiles_and_zipf_calibration_and_reorder(tmp_path: Path) -> None:
    import json

    from zeromoe.checkpoints import (
        ZMoeManifest,
        calibrate_slab_zipf,
        normalize_checkpoint_profile,
        profile_to_runtime_policy,
    )
    from zeromoe.models.registry import HybridMoEModel

    assert normalize_checkpoint_profile("L") == "L"
    assert normalize_checkpoint_profile("lossless") == "L"
    assert normalize_checkpoint_profile("M") == "M"
    assert normalize_checkpoint_profile("S") == "S"
    assert normalize_checkpoint_profile("M", hi_only=True) == "S"
    assert profile_to_runtime_policy("L") == "strict-int4"
    assert profile_to_runtime_policy("M") == "auto"

    rng = np.random.default_rng(77)
    slab_dir = tmp_path / "zipf_qwen3_moe.zmoe"
    num_layers, num_experts, top_k = 2, 8, 2
    k_dim, n_dim, vocab = 64, 64, 32

    def _gen():
        for l_i in range(num_layers):
            for e_i in range(num_experts):
                yield (
                    l_i,
                    e_i,
                    rng.standard_normal((2 * n_dim, k_dim)).astype(np.float32) * 0.08,
                    rng.standard_normal((k_dim, n_dim)).astype(np.float32) * 0.08,
                )

    dense: dict[str, np.ndarray] = {
        "embed_tokens.weight": rng.standard_normal((vocab, k_dim)).astype(np.float16) * 0.1,
        "norm.weight": np.ones((k_dim,), dtype=np.float16),
        "lm_head.weight": rng.standard_normal((vocab, k_dim)).astype(np.float16) * 0.1,
    }
    for l_i in range(num_layers):
        # Bias experts 6 and 7 strongly so Zipf rank puts [7, 6] ahead of [0, 1]
        r_bias = np.linspace(-1.5, 2.0, num_experts, dtype=np.float32)
        dense.update(
            {
                f"layers.{l_i}.input_layernorm.weight": np.ones((k_dim,), dtype=np.float16),
                f"layers.{l_i}.post_attention_layernorm.weight": np.ones((k_dim,), dtype=np.float16),
                f"layers.{l_i}.attn.q_proj.weight": rng.standard_normal((k_dim, k_dim)).astype(np.float16) * 0.05,
                f"layers.{l_i}.attn.k_proj.weight": rng.standard_normal((k_dim, k_dim)).astype(np.float16) * 0.05,
                f"layers.{l_i}.attn.v_proj.weight": rng.standard_normal((k_dim, k_dim)).astype(np.float16) * 0.05,
                f"layers.{l_i}.attn.o_proj.weight": rng.standard_normal((k_dim, k_dim)).astype(np.float16) * 0.05,
                f"layers.{l_i}.attn.q_norm.weight": np.ones((16,), dtype=np.float16),
                f"layers.{l_i}.attn.k_norm.weight": np.ones((16,), dtype=np.float16),
                f"layers.{l_i}.moe.router.weight": rng.standard_normal((num_experts, k_dim)).astype(np.float16) * 0.05,
                f"layers.{l_i}.moe.router.score_bias": r_bias,
            }
        )

    build_zmoe_slab_from_experts(
        slab_dir,
        model_id="test-zipf-qwen3",
        model_type="qwen3_moe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=k_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_gen(),
        dense_tensors=dense,
        profile="L",
    )
    (slab_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "hidden_size": k_dim,
                "num_hidden_layers": num_layers,
                "num_experts": num_experts,
                "num_experts_per_tok": top_k,
                "moe_intermediate_size": n_dim,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 16,
                "vocab_size": vocab,
            }
        ),
        encoding="utf-8",
    )

    def _to_f32_np(x: object) -> np.ndarray:
        if hasattr(x, "detach"):
            return x.detach().float().cpu().numpy()  # type: ignore[union-attr]
        return np.asarray(x, dtype=np.float32)

    m_before = HybridMoEModel.from_zmoe(slab_dir)
    m_before.reset_cache()
    logits_before = _to_f32_np(m_before.forward([1, 5, 9, 13]))

    # 1) Metadata Zipf calibration (`0 ms` cold start ordering in TieredExpertPool)
    zipf_ord = calibrate_slab_zipf(slab_dir, model=m_before, calibration_tokens=[1, 3, 5, 7, 9, 11, 13, 15])
    assert zipf_ord[0][0] in (6, 7)
    pool_meta = TieredExpertPool(slab_dir, hot_slots_per_layer=2, warm_slots_per_layer=2)
    assert pool_meta.hot_slot_owner[0] == zipf_ord[0][:2]
    assert pool_meta.warm_slot_owner[0] == zipf_ord[0][2:4]

    # 2) Physical disk permutation (`experts_hi/lo.bin` + router rows) preserves forward logits!
    ident_ord = calibrate_slab_zipf(
        slab_dir,
        calibration_tokens=[1, 3, 5, 7, 9, 11, 13, 15],
        physically_reorder=True,
    )
    assert ident_ord[0] == list(range(num_experts))
    assert ZMoeManifest.load(slab_dir).physically_zipf_sorted is True

    m_after = HybridMoEModel.from_zmoe(slab_dir)
    m_after.reset_cache()
    logits_after = _to_f32_np(m_after.forward([1, 5, 9, 13]))
    np.testing.assert_allclose(logits_before, logits_after, rtol=1e-3, atol=1e-3)


def test_entropy_weighted_layer_budgets_preserve_total_bytes_and_improve_hit_rate(tmp_path: Path) -> None:
    from zeromoe._rs import PyOnlineLfuTracker
    from zeromoe.checkpoints.calibrate import compute_shannon_entropy_nats
    from zeromoe.hw_profile import allocate_entropy_layer_budgets

    # Layer 0 is sharply peaked on 2 experts (92% mass on {0, 1}); Layer 1 is spread across 10 experts (92% on {0..9})
    p0 = np.array([0.46, 0.46] + [0.08 / 14.0] * 14, dtype=np.float64)
    p1 = np.array([0.092] * 10 + [0.08 / 6.0] * 6, dtype=np.float64)
    h0 = compute_shannon_entropy_nats(p0)
    h1 = compute_shannon_entropy_nats(p1)
    assert h1 > h0 + 1.0

    # Total budget = 12 slots across 2 layers (average 6/layer -> equal total bytes!)
    budgets = allocate_entropy_layer_budgets([h0, h1], total_slots=12, num_experts=16, min_per_layer=1)
    assert sum(budgets) == 12
    assert budgets[1] > budgets[0]
    assert all(1 <= b <= 16 for b in budgets)

    uniform_hit = 0.5 * (float(p0[:6].sum()) + float(p1[:6].sum()))
    entropy_hit = 0.5 * (float(p0[: budgets[0]].sum()) + float(p1[: budgets[1]].sum()))
    assert entropy_hit > uniform_hit + 0.08

    # Verify Markov t -> t+1 transition tracker exposed to Python
    lfu = PyOnlineLfuTracker(2, 16, decay_interval=64)
    for _ in range(5):
        lfu.record_layer(0, [2])
        lfu.record_layer(0, [9, 11])
    lfu.record_layer(0, [2])
    assert lfu.predict_markov_next(0, top_m=2) == [9, 11]

    # Verify TieredExpertPool enforces non-uniform `layer_hot_budgets` while preserving total bytes
    rng = np.random.default_rng(91)
    slab_dir = tmp_path / "moecore.zmoe"

    def _gen():
        for l_i in range(2):
            for e_i in range(8):
                yield (
                    l_i,
                    e_i,
                    (rng.standard_normal((128, 64)) * 0.05).astype(np.float32),
                    (rng.standard_normal((64, 64)) * 0.05).astype(np.float32),
                )

    build_zmoe_slab_from_experts(
        slab_dir,
        model_id="test-moecore",
        model_type="qwen3_moe",
        num_layers=2,
        num_experts=8,
        top_k=2,
        hidden_dim=64,
        moe_inter_dim=64,
        expert_weights_iter=_gen(),
        dense_tensors={"model.embed_tokens.weight": np.ones((16, 64), dtype=np.float16)},
    )
    pool = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=4,
        warm_slots_per_layer=4,
        layer_hot_budgets=[2, 6],
        layer_warm_budgets=[6, 2],
    )
    assert [pool.layer_hot_cap(0), pool.layer_hot_cap(1)] == [2, 6]
    assert [pool.layer_warm_cap(0), pool.layer_warm_cap(1)] == [6, 2]
    assert sum(int(np.sum(pool.tier_map[l_i] >= 0)) for l_i in range(2)) == 8
