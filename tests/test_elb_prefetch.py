"""Unit tests for Task 10 (`Item B9`): `ExpertLookaheadBuffer` (`Specter` + `CCAMoE` Belady pins + `RIVET` RSS skip)."""

from __future__ import annotations

from pathlib import Path

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.models.model import HybridMoEModel
from zeromoe.speculate.elb_prefetch import ExpertLookaheadBuffer
from zeromoe.speculate.engine import MoESpecEngine


def test_elb_belady_pins_protect_upcoming_experts_from_eviction(tmp_path: Path) -> None:
    slab = tmp_path / "elb_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, cold_ssd=True, policy="turbo", backend="torch", device="cpu")
    elb = ExpertLookaheadBuffer(model, lookahead_layers=2, top_m_per_token=2)

    upcoming = elb.arm_belady_pins_and_prefetch([2, 3, 4])
    assert 0 in upcoming
    assert len(upcoming[0]) > 0
    pinned_eid = upcoming[0][0]
    assert model.pool.lfu.is_belady_pinned(0, pinned_eid) is True

    # Simulate hot-set rebalance pressure: pinned_eid if currently hot must NOT be demoted while Belady-pinned
    num_e = model.pool.num_experts
    is_hot = [e == pinned_eid for e in range(num_e)]
    other_eid = (pinned_eid + 1) % num_e
    for _ in range(32):
        model.pool.lfu.record_layer(0, [other_eid])
    _promote, demote = model.pool.lfu.rebalance_diff(0, is_hot, 1, hysteresis=1)
    assert pinned_eid not in demote

    elb.release_belady_pins()
    assert model.pool.lfu.is_belady_pinned(0, pinned_eid) is False


def test_elb_rivet_rss_layer_skipping_preserves_100_percent_lossless_verify(tmp_path: Path) -> None:
    slab = tmp_path / "rivet_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu", mix_hbm_hot_ratio=0.5)
    model.set_deterministic(True)

    # Exact 1-tok greedy reference
    eng_ref = MoESpecEngine(model, max_draft_tokens=0, tree_mode="off")
    res_ref = eng_ref.generate([1, 2, 3, 4], max_new_tokens=8, temperature=0.0, use_radix_cache=False)

    # Pure RSS self-drafting with RIVET skipping 25% (1 of 4) interior MoE layers during draft ONLY
    eng_rivet = MoESpecEngine(
        model,
        max_draft_tokens=3,
        max_rss_draft_tokens=3,
        enable_suffix_automaton=False,
        enable_dflash=False,
        enable_native_mtp=False,
        enable_rss_fallback=True,
        force_rss_only=True,
        tree_mode="off",
        adaptive_survival_gate=False,
        rss_skip_layer_ratio=0.25,
    )
    assert eng_rivet.elb is not None
    eng_rivet.elb.update_layer_importance(0, 0.9)
    eng_rivet.elb.update_layer_importance(1, 0.05)  # Lowest interior MoE layer -> selected for RSS skip
    eng_rivet.elb.update_layer_importance(2, 0.6)
    eng_rivet.elb.update_layer_importance(3, 0.8)
    skip_set = eng_rivet.elb.select_rss_skip_layers(0.25)
    assert skip_set == {1}

    res_rivet = eng_rivet.generate([1, 2, 3, 4], max_new_tokens=8, temperature=0.0, use_radix_cache=False)
    assert res_rivet.rss_drafted > 0
    # Target verification runs all 4 layers -> output tokens must match 1-tok bit-for-bit!
    assert res_rivet.output_tokens == res_ref.output_tokens
    assert all(not b.skip_moe_in_draft for b in model.blocks)
    model.set_deterministic(False)
