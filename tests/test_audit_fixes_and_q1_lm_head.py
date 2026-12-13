"""Milestone 1 audit-integrity tests: Apache-2.0 LICENSE, honest naming, K*(alpha) EcoGate,
deterministic kernel dispatch, --rss-skip-ratio CLI wiring, and pointer-stable hot-expert rebalance.
"""

from __future__ import annotations

import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.model import HybridMoEModel
from zeromoe.speculate.dflash_runner import DFlashRunner
from zeromoe.speculate.eco_gate import EcoTruncationGate, calibrate_bucket_kernels_and_cost_curve
from zeromoe.speculate.engine import MoESpecEngine
from zeromoe.speculate.expert_tree import ExpertTreeBuilder

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_license_and_package_metadata() -> None:
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file(), "Root LICENSE file is missing"
    lic_text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in lic_text
    assert "Version 2.0, January 2004" in lic_text
    assert "http://www.apache.org/licenses/" in lic_text
    assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in lic_text
    assert "END OF TERMS AND CONDITIONS" in lic_text
    assert len(lic_text) >= 10_000

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    py_lic = pyproject["project"]["license"]
    py_lic_id = py_lic.get("text") if isinstance(py_lic, dict) else py_lic
    assert py_lic_id == "Apache-2.0"

    cargo_toml = tomllib.loads((REPO_ROOT / "crates" / "zeromoe-rs" / "Cargo.toml").read_text(encoding="utf-8"))
    assert cargo_toml["package"]["license"] == "Apache-2.0"

    checked_files = [
        REPO_ROOT / "crates" / "zeromoe-rs" / "src" / "lfu_radix.rs",
        REPO_ROOT / "crates" / "zeromoe-rs" / "src" / "nvme_pool.rs",
        REPO_ROOT / "python" / "zeromoe" / "kernels" / "apple_metal_moe.py",
        REPO_ROOT / "python" / "zeromoe" / "runtime" / "expert_pool.py",
        REPO_ROOT / "python" / "zeromoe" / "speculate" / "engine.py",
    ]
    for path in checked_files:
        src = path.read_text(encoding="utf-8")
        assert "W-TinyLFU" not in src, f"Misleading W-TinyLFU claim in {path}"
        assert "Metal 4 Tensor API" not in src, f"Misleading Metal 4 Tensor API claim in {path}"


def test_k_star_table_wired_into_eco_gate(tmp_path: Path) -> None:
    gate = EcoTruncationGate(cost_curve={1: 1.0, 2: 1.15, 4: 1.45, 8: 2.40})
    assert gate.prob_gamma == pytest.approx(1.0)
    assert getattr(gate, "_k_star_table", None) is not None
    assert len(gate._k_star_table) >= 51
    assert gate._k_star_table == gate.build_k_star_table(max_k=15, grid_steps=len(gate._k_star_table))

    # High-confidence draft selects M >= 4; low-confidence draft selects M == 1 (0 extra draft tokens)
    m_hi = gate.select_m([0.92] * 7)
    m_lo = gate.select_m([0.25] * 7)
    assert m_hi >= 4
    assert m_lo == 1
    assert gate.select_m([0.92] * 7, predicted_cold_misses=8) <= m_hi
    # Explicit prob_gamma=0.35 override calibrates 1-step masked DFlash marginals while default 1.0 stays un-inflated
    assert gate.select_m([0.55, 0.48, 0.42, 0.35], prob_gamma=0.35) >= 3
    assert gate.select_m([0.25, 0.22, 0.18, 0.16]) == 1

    # Updating cost curve refreshes precomputed _k_star_table
    prev_table = list(gate._k_star_table)
    gate.update_cost_curve({1: 1.0, 2: 2.20, 4: 4.80, 8: 9.50})
    assert gate._k_star_table != prev_table

    # Verify select_m genuinely consults _k_star_table
    capped_gate = EcoTruncationGate(cost_curve={1: 1.0, 2: 1.15, 4: 1.45, 8: 2.40})
    capped_gate._k_star_table = [(a, min(k, 2)) for a, k in capped_gate._k_star_table]
    assert capped_gate.select_m([0.92] * 7) <= 3

    # Tree-Aware EcoGate: valid shallow depth-1 multi-branch tree (M=4, 3 branches at depth 1) survives,
    # whereas flat uncertain [[0.25, 0.22, 0.18, 0.16]] * 7 truncates cleanly to None (0 draft tokens)!
    tree_gate = EcoTruncationGate(cost_curve={1: 1.0, 2: 1.15, 4: 1.45, 8: 2.40})
    builder = ExpertTreeBuilder(oracle=None, expert_aware=False)
    cands_4 = [[10 + d * 4 + b for b in range(4)] for d in range(7)]
    shallow_probs = [[0.40, 0.35, 0.20, 0.02]] + [[0.15, 0.10, 0.05, 0.02]] * 6
    shallow_plan = builder.build_optimal_for_buckets(
        1, cands_4, shallow_probs, eco_gate=tree_gate, max_k=7, allowed_m_buckets=(4, 6, 8)
    )
    assert shallow_plan is not None
    assert shallow_plan.num_nodes == 4
    assert max(shallow_plan.depth) == 1

    flat_uncertain_probs = [[0.25, 0.22, 0.18, 0.16]] * 7
    flat_plan = builder.build_optimal_for_buckets(
        1, cands_4, flat_uncertain_probs, eco_gate=tree_gate, max_k=7, allowed_m_buckets=(4, 6, 8)
    )
    assert flat_plan is None

    # Verify live MoESpecEngine truncation path uses _k_star_table with realistic top_b=4 candidates
    slab = tmp_path / "kstar_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu")

    class _RealisticTopBMTPStub:
        def __init__(self, row_probs: list[float]) -> None:
            self.row_probs = row_probs

        class _Gate:
            base_threshold = 0.20

            @staticmethod
            def accepts(prob: float, depth: int) -> bool:
                _ = (prob, depth)
                return True

        gate = _Gate()

        def prepare_prompt(self, prompt_tokens: list[int]) -> None:
            _ = prompt_tokens

        def reset_state(self) -> None:
            pass

        def export_state(self) -> Any:
            return None

        def import_state(self, state: Any) -> None:
            _ = state

        def draft_topk(
            self, prev_hidden: Any, cur_token: int, *, max_k: int = 7, top_b: int = 4
        ) -> tuple[list[list[int]], list[list[float]]]:
            _ = (prev_hidden, cur_token)
            b = max(1, min(int(top_b), len(self.row_probs)))
            toks_row = [2, 3, 4, 5][:b]
            probs_row = self.row_probs[:b]
            return [list(toks_row) for _ in range(max_k)], [list(probs_row) for _ in range(max_k)]

    for t_mode in ("off", "expert"):
        live_gate = EcoTruncationGate(cost_curve={1: 1.0, 2: 1.15, 4: 1.45, 8: 2.40})
        eng_hi = MoESpecEngine(
            model,
            max_draft_tokens=7,
            max_mtp_draft_tokens=7,
            enable_suffix_automaton=False,
            enable_dflash=False,
            adaptive_survival_gate=False,
            eco_gate=live_gate,
            tree_mode=t_mode,
        )
        eng_hi.mtp_runner = _RealisticTopBMTPStub([0.92, 0.04, 0.02, 0.01])  # type: ignore[assignment]
        res_hi = eng_hi.generate([1, 2, 3], max_new_tokens=9, use_radix_cache=False)
        assert res_hi.mtp_drafted >= 4, f"tree_mode={t_mode} expected >=4 drafted tokens for high-conf top-4"

        eng_lo = MoESpecEngine(
            model,
            max_draft_tokens=7,
            max_mtp_draft_tokens=7,
            enable_suffix_automaton=False,
            enable_dflash=False,
            adaptive_survival_gate=False,
            eco_gate=live_gate,
            tree_mode=t_mode,
        )
        eng_lo.mtp_runner = _RealisticTopBMTPStub([0.25, 0.22, 0.18, 0.16])  # type: ignore[assignment]
        res_lo = eng_lo.generate([1, 2, 3], max_new_tokens=9, use_radix_cache=False)
        assert res_lo.mtp_drafted == 0, f"tree_mode={t_mode} expected 0 draft tokens for flat [[0.25,0.22,0.18,0.16]]"

    # Verify 1-step masked DFlashRunner specifically receives prob_gamma=0.35 in MoESpecEngine
    seen_gammas: list[float | None] = []
    orig_select_m = live_gate.select_m

    def _spy_select_m(draft_probs: list[float], **kwargs: Any) -> int:
        seen_gammas.append(kwargs.get("prob_gamma"))
        return orig_select_m(draft_probs, **kwargs)

    class _FakeMaskedDFlash(DFlashRunner):
        def __init__(self) -> None:
            pass

        def prepare_prompt(self, prompt_tokens: list[int]) -> None:
            _ = prompt_tokens

        def ingest_target_features(self, captured_layers: list[Any], *, n_valid: int | None = None) -> None:
            _ = (captured_layers, n_valid)

        def step_and_draft(
            self, captured_layers: list[Any], n_valid: int, anchor_token: int, *, max_k: int = 5
        ) -> tuple[list[int], list[float]]:
            _ = (captured_layers, n_valid, anchor_token)
            return [2] * max_k, [0.55] * max_k

        def draft_block(self, anchor_token: int, *, max_k: int = 5) -> tuple[list[int], list[float]]:
            _ = anchor_token
            return [2] * max_k, [0.55] * max_k

        def draft_block_topk(
            self, anchor_token: int, *, max_k: int = 5, top_b: int = 4
        ) -> tuple[list[list[int]], list[list[float]]]:
            _ = anchor_token
            t_row = [2, 3, 4, 5][:top_b]
            p_row = [0.55, 0.05, 0.02, 0.01][:top_b]
            return [list(t_row) for _ in range(max_k)], [list(p_row) for _ in range(max_k)]

        def step_and_draft_topk(
            self,
            captured_layers: list[Any],
            n_valid: int,
            anchor_token: int,
            *,
            max_k: int | None = None,
            top_b: int = 4,
            path_indices: list[int] | None = None,
        ) -> tuple[list[list[int]], list[list[float]]]:
            _ = (captured_layers, n_valid, path_indices)
            eff_k = 5 if max_k is None else int(max_k)
            return self.draft_block_topk(anchor_token, max_k=eff_k, top_b=top_b)

    live_gate.select_m = _spy_select_m  # type: ignore[method-assign]
    eng_df = MoESpecEngine(
        model,
        max_draft_tokens=5,
        enable_suffix_automaton=False,
        enable_dflash=False,
        enable_native_mtp=False,
        adaptive_survival_gate=False,
        eco_gate=live_gate,
        tree_mode="off",
    )
    eng_df.dflash_runner = _FakeMaskedDFlash()
    res_df = eng_df.generate([1, 2, 3], max_new_tokens=7, use_radix_cache=False)
    assert res_df.mtp_drafted > 0
    assert seen_gammas and all(g == pytest.approx(0.35) for g in seen_gammas)


def test_deterministic_kernel_selector_reproducible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zeromoe.kernels.apple_metal_moe import select_metal_moe_bucket_kernel_deterministic
    from zeromoe.kernels.cuda_triton_moe import _CUDA_BUCKET_PER_SLOT, select_moe_bucket_kernel_deterministic

    k1 = select_moe_bucket_kernel_deterministic(4, 256, 8, 768, 8)
    k2 = select_moe_bucket_kernel_deterministic(4, 256, 8, 768, 8)
    assert k1 == k2 == "monomoe_tc"
    assert select_moe_bucket_kernel_deterministic(1, 256, 8, 768, 8) == "per_slot_gemv"
    assert select_moe_bucket_kernel_deterministic(32, 256, 8, 768, 8) == "grouped_gemm"

    # Apple Metal: M=1 is per_slot, M=2..16 is strictly octa_dedup across 64E (OLMoE) and 256E (Qwen4),
    # and simdgroup_matrix engages ONLY at dense prefill (m >= 32 and total_slots >= 4 * n_exp).
    assert select_metal_moe_bucket_kernel_deterministic(1, 64, 8, 768) == "per_slot"
    assert select_metal_moe_bucket_kernel_deterministic(1, 256, 8, 768) == "per_slot"
    for n_exp in (64, 256):
        for m_b in (2, 3, 4, 5, 6, 8, 12, 16):
            assert select_metal_moe_bucket_kernel_deterministic(m_b, n_exp, 8, 768) == "octa_dedup"
    assert select_metal_moe_bucket_kernel_deterministic(32, 64, 8, 768) == "simdgroup_matrix"
    assert select_metal_moe_bucket_kernel_deterministic(32, 256, 8, 768) == "octa_dedup"
    assert select_metal_moe_bucket_kernel_deterministic(128, 256, 8, 768) == "simdgroup_matrix"

    for m_b in (1, 2, 3, 4, 6, 8, 12, 16, 32):
        assert len({select_moe_bucket_kernel_deterministic(m_b, 256, 8, 768, 8) for _ in range(5)}) == 1
        assert len({select_metal_moe_bucket_kernel_deterministic(m_b, 256, 8, 768) for _ in range(5)}) == 1

    # Default startup calibration includes bucket 12 and runs ZERO wall-clock timing races
    slab = tmp_path / "det_kern.zmoe"
    _build_synthetic_qwen4_slab(slab)

    def _forbid_perf_counter() -> float:
        raise AssertionError("Wall-clock perf_counter timing race executed during default deterministic calibration")

    backends = ["torch"] + (["mlx"] if HAS_MLX else [])
    for b_name in backends:
        model = HybridMoEModel.from_zmoe(slab, backend=b_name, device="cpu" if b_name == "torch" else None)
        monkeypatch.setattr(time, "perf_counter", _forbid_perf_counter)
        try:
            c1 = calibrate_bucket_kernels_and_cost_curve(model)
            c2 = calibrate_bucket_kernels_and_cost_curve(model)
            assert c1 == c2
            assert 12 in c1
            assert c1[1] == pytest.approx(1.0)
        finally:
            monkeypatch.undo()
    assert 12 in _CUDA_BUCKET_PER_SLOT


def test_rss_skip_ratio_cli_and_engine_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zeromoe.cli import _load_engine_and_tok, build_arg_parser, build_parser

    assert build_arg_parser is build_parser
    parser = build_arg_parser()

    args_run = parser.parse_args(["run", "qwen4-35b", "--rss-skip-ratio", "0.25"])
    assert args_run.rss_skip_ratio == pytest.approx(0.25)

    slab = tmp_path / "rss_cli_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    args_serve = parser.parse_args(
        ["serve", str(slab), "--backend", "torch", "--mix-hbm-ratio", "0.5", "--rss-skip-ratio", "0.25"]
    )
    assert args_serve.rss_skip_ratio == pytest.approx(0.25)

    engine, _tok = _load_engine_and_tok(args_serve)
    assert engine.rss_skip_ratio == pytest.approx(0.25)
    assert engine.elb is not None
    skip_layers = engine.elb.select_rss_skip_layers(engine.rss_skip_ratio)
    assert len(skip_layers) >= 1
    assert 0 not in skip_layers and (len(engine.model.blocks) - 1) not in skip_layers

    # Verify skip_moe_in_draft toggles ON during BOTH _draft_rss_resident and Profile N _draft_bitplane_hi,
    # and resets cleanly to False afterward.
    observed_rss_skips: list[set[int]] = []
    orig_fwd = engine.model.forward_with_hidden

    def _spy_fwd(*args: Any, **kwargs: Any) -> Any:
        active = {i for i, b in enumerate(engine.model.blocks) if b.skip_moe_in_draft}
        if active:
            observed_rss_skips.append(active)
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(engine.model, "forward_with_hidden", _spy_fwd)
    _ = engine.model.forward([1, 2])
    drafted_rss = engine._draft_rss_resident(2, 2, eos_token_ids=None, allowed_token_ids=None)
    assert len(drafted_rss) == 2
    assert observed_rss_skips and observed_rss_skips[-1] == skip_layers
    assert all(not b.skip_moe_in_draft for b in engine.model.blocks)
    monkeypatch.undo()

    # Profile N (nested-4bit) _draft_bitplane_hi path
    model_n = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu", policy="nested-4bit")
    assert model_n.is_nested_4bit
    eng_n = MoESpecEngine(model_n, max_draft_tokens=3, max_rss_draft_tokens=3, rss_skip_ratio=0.25)
    assert eng_n.elb is not None
    expected_n_skips = eng_n.elb.select_rss_skip_layers(0.25)
    assert len(expected_n_skips) >= 1

    observed_bp_skips: list[set[int]] = []
    orig_fwd_n = model_n.forward_with_hidden

    def _spy_fwd_n(*args: Any, **kwargs: Any) -> Any:
        active = {i for i, b in enumerate(model_n.blocks) if b.skip_moe_in_draft}
        if active:
            observed_bp_skips.append(active)
        return orig_fwd_n(*args, **kwargs)

    monkeypatch.setattr(model_n, "forward_with_hidden", _spy_fwd_n)
    _ = model_n.forward([1, 2])
    drafted_bp = eng_n._draft_bitplane_hi(2, 2, eos_token_ids=None, allowed_token_ids=None)
    assert len(drafted_bp) == 2
    assert observed_bp_skips and observed_bp_skips[-1] == expected_n_skips
    assert all(not b.skip_moe_in_draft for b in model_n.blocks)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_pcie_uva_swap_synchronizes_streams_before_host_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    slab = tmp_path / "uva_sync_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu", mix_hbm_hot_ratio=0.5)

    events: list[str] = []

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def synchronize(self) -> None:
            events.append(f"sync:{self.name}")

    model.device = "cuda:0"
    model._cold_prefetch_stream = _FakeStream("cold_prefetch")
    main_stream = _FakeStream("current")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: main_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # 0 swaps -> 0 stream synchronizations
    assert model.rebalance_hot_experts(hysteresis=2) == 0
    assert events == []

    # Attach _zmoe_host proxy on Layer 0 cold_w13 to verify sync happens BEFORE _zmoe_host mutation
    bank0 = model.blocks[0].moe.cuda_bank
    assert bank0 is not None

    class _HostTensorProxy:
        def __init__(self, backing: Any) -> None:
            self._backing = backing

        def __getitem__(self, idx: int) -> Any:
            events.append("mutate:_zmoe_host")
            return self._backing[idx]

    bank0.cold_w13._zmoe_host = _HostTensorProxy(bank0.cold_w13.clone())  # type: ignore[attr-defined]
    # Restore cpu device only for torch.as_tensor inside tier_map update by keeping tensors on cpu
    orig_as_tensor = torch.as_tensor

    def _cpu_as_tensor(data: Any, dtype: Any = None, device: Any = None) -> Any:
        _ = device
        return orig_as_tensor(data, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch, "as_tensor", _cpu_as_tensor)

    tmap0 = model.pool.tier_map[0]
    warm_eid = next(e for e in range(model.pool.num_experts) if tmap0[e] <= -2)
    for _ in range(10):
        model.pool.lfu.record_layer(0, [warm_eid])

    n_swaps = model.rebalance_hot_experts(hysteresis=1, max_swaps=1)
    assert n_swaps == 1
    assert "sync:current" in events
    assert "sync:cold_prefetch" in events
    first_mutate = events.index("mutate:_zmoe_host")
    assert events.index("sync:current") < first_mutate
    assert events.index("sync:cold_prefetch") < first_mutate


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_pointer_stable_hot_expert_rebalance_and_markov(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    slab = tmp_path / "reb_markov_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu", mix_hbm_hot_ratio=0.5)

    sentinel_graph = ("captured_cg", object(), object(), object())
    model._cg_graphs[(1, False, 0)] = sentinel_graph  # type: ignore[assignment]

    bank0 = model.blocks[0].moe.cuda_bank
    assert bank0 is not None
    tracked_tensors = (
        bank0.tier_map,
        bank0.hot_w13,
        bank0.hot_s13,
        bank0.hot_z13,
        bank0.hot_w2,
        bank0.hot_s2,
        bank0.hot_z2,
        bank0.cold_w13,
        bank0.cold_s13,
        bank0.cold_z13,
        bank0.cold_w2,
        bank0.cold_s2,
        bank0.cold_z2,
    )
    ptrs_before = [(id(t), t.data_ptr()) for t in tracked_tensors]

    assert model.maybe_rebalance_hot_experts_inplace(3, interval=4, max_swaps=1) == 0

    tmap0 = model.pool.tier_map[0]
    hot_eids = [e for e in range(model.pool.num_experts) if tmap0[e] >= 0]
    warm_eids = [e for e in range(model.pool.num_experts) if tmap0[e] <= -2]
    assert len(hot_eids) >= 2 and len(warm_eids) >= 2
    anchor_hot = hot_eids[0]
    w_markov, w_plain = warm_eids[0], warm_eids[1]

    for _ in range(6):
        model.pool.lfu.record_layer(0, [anchor_hot])
        model.pool.lfu.record_layer(0, [w_markov])
    for _ in range(6):
        model.pool.lfu.record_layer(0, [hot_eids[1]])
        model.pool.lfu.record_layer(0, [w_plain])
    model.pool.lfu.record_layer(0, [anchor_hot])

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert model.maybe_rebalance_hot_experts_inplace(4, interval=4, max_swaps=1, hysteresis=1) == 0
    monkeypatch.undo()

    n_swaps = model.maybe_rebalance_hot_experts_inplace(4, interval=4, max_swaps=1, hysteresis=1)
    assert n_swaps == 1
    assert model.pool.tier_map[0, w_markov] >= 0, "Markov-boosted candidate must win promotion"
    assert model.pool.tier_map[0, w_plain] <= -2, "max_swaps=1 must cap promotions to 1 expert"

    ptrs_after = [(id(t), t.data_ptr()) for t in tracked_tensors]
    assert ptrs_after == ptrs_before, "In-place rebalance must preserve every tensor object & data_ptr()"
    assert model._cg_graphs.get((1, False, 0)) is sentinel_graph, "_cg_graphs must NEVER be cleared"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_live_decode_traffic_drives_inplace_rebalance_without_manual_record(tmp_path: Path) -> None:
    import torch

    slab = tmp_path / "live_lfu_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu", mix_hbm_hot_ratio=0.5)

    assert getattr(model, "_lfu_hist_gpu", None) is not None
    assert getattr(model, "_lfu_pair_gpu", None) is not None
    hist_ptr_before = model._lfu_hist_gpu.data_ptr()
    pair_ptr_before = model._lfu_pair_gpu.data_ptr()

    sentinel_graph = ("captured_cg_live", object(), object(), object())
    model._cg_graphs[(1, False, 0)] = sentinel_graph  # type: ignore[assignment]
    bank0 = model.blocks[0].moe.cuda_bank
    assert bank0 is not None
    hot_w13_ptr = bank0.hot_w13.data_ptr()
    cold_w13_ptr = bank0.cold_w13.data_ptr()
    tier_map_ptr = bank0.tier_map.data_ptr()

    # Strongly bias Layer 0 router toward cold expert `target_cold` so every live forward_slots / decode step
    # routes to `target_cold` WITHOUT any manual pool.lfu.record_layer calls!
    tmap0 = model.pool.tier_map[0]
    target_cold = next(e for e in range(model.pool.num_experts) if tmap0[e] <= -2)
    router0 = model.blocks[0].moe.router
    with torch.no_grad():
        router0.wt.zero_()
        router0.bias = torch.full((model.pool.num_experts,), -10.0, dtype=torch.float32)
        router0.bias[target_cold] = 50.0

    # Exercise CUDAGraph-path `forward_slots()` directly first to prove it accumulates into `_lfu_hist_gpu`
    x_dummy = torch.ones((2, model.hidden_dim), dtype=model._torch_dtype)
    _ = model.blocks[0].moe.forward_slots(x_dummy)
    assert int(model._lfu_hist_gpu[0, target_cold].item()) >= 2

    # Run live MoESpecEngine 1-tok decode across rebalance_interval=4 (0 manual record_layer calls!)
    eng = MoESpecEngine(model, max_draft_tokens=0, tree_mode="off", rebalance_interval=4)
    res = eng.generate([1, 2], max_new_tokens=6, use_radix_cache=False)
    assert len(res.output_tokens) == 6
    assert model.pool.tier_map[0, target_cold] >= 0, "Live decode traffic must promote target_cold to Tier 0 Hot-4b"
    assert bank0.hot_w13.data_ptr() == hot_w13_ptr
    assert bank0.cold_w13.data_ptr() == cold_w13_ptr
    assert bank0.tier_map.data_ptr() == tier_map_ptr
    assert model._lfu_hist_gpu.data_ptr() == hist_ptr_before
    assert model._lfu_pair_gpu.data_ptr() == pair_ptr_before
    assert model._cg_graphs.get((1, False, 0)) is sentinel_graph

    if HAS_MLX:
        import mlx.core as mx

        mlx_model = HybridMoEModel.from_zmoe(slab, backend="mlx", mix_hbm_hot_ratio=0.5)
        mbank0 = mlx_model.blocks[0].moe.metal_bank
        assert mbank0 is not None
        mbank0_id = id(mbank0)
        target_cold_mx = next(e for e in range(mlx_model.pool.num_experts) if mlx_model.pool.tier_map[0, e] <= -2)
        r0_mx = mlx_model.blocks[0].moe.router
        r0_mx.wt = mx.zeros_like(r0_mx.wt)
        bias_np = np.full((mlx_model.pool.num_experts,), -10.0, dtype=np.float32)
        bias_np[target_cold_mx] = 50.0
        r0_mx.bias = mx.array(bias_np)

        # Interval=32 -> sampled every stride = 32 // 16 = 2 steps (zero sync on odd steps!), rebalanced at step 32
        eng_mx = MoESpecEngine(mlx_model, max_draft_tokens=0, tree_mode="off", rebalance_interval=32)
        res_mx = eng_mx.generate([1, 2], max_new_tokens=34, use_radix_cache=False)
        assert len(res_mx.output_tokens) == 34
        assert mlx_model.pool.tier_map[0, target_cold_mx] >= 0, "Sampled MLX decode traffic must promote target_cold_mx"
        assert id(mlx_model.blocks[0].moe.metal_bank) == mbank0_id


def _make_dummy_manifest(*, num_layers: int = 16, num_experts: int = 64, full_4b_bytes: int = 3_400_000_000) -> Any:
    from zeromoe.checkpoints.manifest import ZMoeManifest

    hot_b = max(4096, full_4b_bytes // max(1, num_layers * num_experts))
    hi_b = max(2048, int(round(hot_b * (2.5 / 4.5))))
    return ZMoeManifest(
        format_version="1.0",
        model_id=f"dummy-{num_experts}e",
        model_type="olmoe" if num_experts < 128 else "qwen4_moe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=8,
        hidden_dim=2048,
        moe_inter_dim=1024 if num_experts < 128 else 768,
        group_size=64,
        layout={
            "hot_4bit_expert_bytes": hot_b,
            "hi_record_bytes": hi_b,
            "hi_stride_bytes": hi_b,
            "lo_record_bytes": max(1024, hot_b - hi_b),
            "lo_stride_bytes": max(1024, hot_b - hi_b),
        },
        skipped_multimodal_tensors=0,
        classified_tensor_count=128,
    )


def _build_synthetic_olmoe_64e_slab(slab_dir: Path, *, num_layers: int = 2, num_experts: int = 64) -> Any:
    from zeromoe.slab_format import build_zmoe_slab_from_experts

    rng = np.random.default_rng(2026)
    top_k = 8
    h_dim, n_dim, vocab = 64, 64, 96
    dense: dict[str, np.ndarray] = {
        "embed_tokens.weight": (rng.standard_normal((vocab, h_dim)) * 0.05).astype(np.float16),
        "norm.weight": np.ones((h_dim,), dtype=np.float16),
        "lm_head.weight": (rng.standard_normal((vocab, h_dim)) * 0.05).astype(np.float16),
    }
    for l_idx in range(num_layers):
        pfx = f"layers.{l_idx}."
        dense[f"{pfx}input_layernorm.weight"] = np.ones((h_dim,), dtype=np.float16)
        dense[f"{pfx}post_attention_layernorm.weight"] = np.ones((h_dim,), dtype=np.float16)
        dense[f"{pfx}attn.q_proj.weight"] = (rng.standard_normal((h_dim, h_dim)) * 0.04).astype(np.float16)
        dense[f"{pfx}attn.k_proj.weight"] = (rng.standard_normal((32, h_dim)) * 0.04).astype(np.float16)
        dense[f"{pfx}attn.v_proj.weight"] = (rng.standard_normal((32, h_dim)) * 0.04).astype(np.float16)
        dense[f"{pfx}attn.o_proj.weight"] = (rng.standard_normal((h_dim, h_dim)) * 0.04).astype(np.float16)
        dense[f"{pfx}attn.q_norm.weight"] = np.ones((16,), dtype=np.float16)
        dense[f"{pfx}attn.k_norm.weight"] = np.ones((16,), dtype=np.float16)
        dense[f"{pfx}moe.router.weight"] = (rng.standard_normal((num_experts, h_dim)) * 0.1).astype(np.float16)

    def _exp_gen() -> Any:
        for l_idx in range(num_layers):
            for e_idx in range(num_experts):
                w13 = (rng.standard_normal((2 * n_dim, h_dim)) * 0.04).astype(np.float32)
                w2 = (rng.standard_normal((h_dim, n_dim)) * 0.04).astype(np.float32)
                yield l_idx, e_idx, w13, w2

    return build_zmoe_slab_from_experts(
        slab_dir,
        model_id="test/OLMoE-64E-Mini",
        model_type="olmoe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=h_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_exp_gen(),
        dense_tensors=dense,
    )


def test_auto_profile_preserves_full_4bit_for_sub_128_expert_models() -> None:
    from zeromoe.hw_profile import HardwareProfile, plan_tier_allocation
    from zeromoe.models.loader import resolve_effective_mix_hbm_ratio, resolve_use_entropy_budgets

    olmoe_m = _make_dummy_manifest(num_layers=16, num_experts=64, full_4b_bytes=3_400_000_000)
    qwen4_m = _make_dummy_manifest(num_layers=40, num_experts=256, full_4b_bytes=18_500_000_000)
    qwen38_m = _make_dummy_manifest(num_layers=48, num_experts=512, full_4b_bytes=105_000_000_000)

    # Core <128E full-4bit guard vs >=128E MixMoE 25/75 default
    assert resolve_effective_mix_hbm_ratio(olmoe_m, "M", None, 22_000_000_000) == pytest.approx(1.0)
    assert resolve_effective_mix_hbm_ratio(olmoe_m, None, None, 22_000_000_000) == pytest.approx(1.0)
    assert resolve_effective_mix_hbm_ratio(qwen4_m, "M", None, 22_000_000_000) == pytest.approx(0.25)
    assert resolve_effective_mix_hbm_ratio(qwen38_m, "M", None, 22_000_000_000) == pytest.approx(0.25)
    assert resolve_use_entropy_budgets(qwen4_m, None, cold_ssd=False) is False

    # Explicit user requested_ratio always wins
    assert resolve_effective_mix_hbm_ratio(olmoe_m, "M", 0.25, 22_000_000_000) == pytest.approx(0.25)
    assert resolve_effective_mix_hbm_ratio(olmoe_m, "M", 0.50, 22_000_000_000) == pytest.approx(0.50)
    assert resolve_effective_mix_hbm_ratio(qwen4_m, "M", 0.50, 22_000_000_000) == pytest.approx(0.50)

    # Profile L and Profile N preserve full 4-bit contracts without forcing 2-bit cold loss
    assert resolve_effective_mix_hbm_ratio(olmoe_m, "L", None, 22_000_000_000) == pytest.approx(1.0)
    assert resolve_effective_mix_hbm_ratio(qwen4_m, "L", None, 22_000_000_000) == pytest.approx(1.0)
    assert resolve_effective_mix_hbm_ratio(olmoe_m, "N", None, 22_000_000_000) is None
    assert resolve_effective_mix_hbm_ratio(qwen4_m, "N", None, 22_000_000_000) is None

    # Exact 85% headroom boundary & tight-memory fallback for <128E models
    olmoe_full_4b = olmoe_m.num_layers * olmoe_m.num_experts * olmoe_m.layout["hot_4bit_expert_bytes"]
    ample_free = int(olmoe_full_4b / 0.85) + 4096
    tight_free = int(olmoe_full_4b / 0.85) - 100_000_000  # full_4b > int(tight_free * 0.85)
    assert olmoe_full_4b <= int(ample_free * 0.85)
    assert olmoe_full_4b > int(tight_free * 0.85)
    assert resolve_effective_mix_hbm_ratio(olmoe_m, "M", None, ample_free) == pytest.approx(1.0)
    tight_ratio = resolve_effective_mix_hbm_ratio(olmoe_m, "M", None, tight_free)
    assert tight_ratio == pytest.approx(0.25)

    # Verify BOTH CUDA L4 (24 GB discrete) and Apple Silicon M5 (24 GB unified) plan 100% 4-bit (64 Hot + 0 Warm)
    # for OLMoE by default, and gracefully tier without OOM when memory is tight!
    hw_l4 = HardwareProfile(
        backend="cuda",
        device_name="NVIDIA L4",
        vram_bytes=24 * (1024**3),
        host_ram_bytes=64 * (1024**3),
        nvme_read_gb_s=4.5,
        is_unified_memory=False,
    )
    hw_m5 = HardwareProfile(
        backend="mlx",
        device_name="Apple M5",
        vram_bytes=19 * (1024**3),
        host_ram_bytes=24 * (1024**3),
        nvme_read_gb_s=6.5,
        is_unified_memory=True,
    )
    for hw in (hw_l4, hw_m5):
        eff_r = resolve_effective_mix_hbm_ratio(olmoe_m, "M", None, 17 * (1024**3))
        plan_default = plan_tier_allocation(
            hw,
            num_layers=olmoe_m.num_layers,
            num_experts=olmoe_m.num_experts,
            top_k=olmoe_m.top_k,
            dense_trunk_bytes=450_000_000,
            hot_4bit_expert_bytes=olmoe_m.layout["hot_4bit_expert_bytes"],
            warm_2bit_expert_bytes=olmoe_m.layout["hi_record_bytes"],
            kv_reserve_gb=1.25,
            mix_hbm_hot_ratio=eff_r,
        )
        assert plan_default.execution_mode == "mode_a_whole_graph"
        assert plan_default.hot_4bit_slots_per_layer == 64
        assert plan_default.warm_2bit_slots_per_layer == 0
        assert plan_default.tier2_ssd_experts_per_layer == 0

        # Tight 4.6 GiB total budget -> free expert HBM ~3.6 GiB (full_4b 3.4 GB > 85% of 3.6 GiB) -> tiered fit!
        tight_plan = plan_tier_allocation(
            hw,
            num_layers=olmoe_m.num_layers,
            num_experts=olmoe_m.num_experts,
            top_k=olmoe_m.top_k,
            dense_trunk_bytes=450_000_000,
            hot_4bit_expert_bytes=olmoe_m.layout["hot_4bit_expert_bytes"],
            warm_2bit_expert_bytes=olmoe_m.layout["hi_record_bytes"],
            memory_budget_gb=4.6,
            kv_reserve_gb=0.35,
            mix_hbm_hot_ratio=tight_ratio,
        )
        assert tight_plan.hot_4bit_slots_per_layer < 64
        assert tight_plan.warm_2bit_slots_per_layer > 0
        expert_bytes_used = olmoe_m.num_layers * (
            tight_plan.hot_4bit_slots_per_layer * olmoe_m.layout["hot_4bit_expert_bytes"]
            + tight_plan.warm_2bit_slots_per_layer * olmoe_m.layout["hi_record_bytes"]
        )
        assert expert_bytes_used <= int(4.6 * (1024**3)) - 450_000_000 - int(0.35 * (1024**3))

    # Verify `zmoe plan` on a >2 GiB 64-expert OLMoE manifest also preserves full 4-bit (1.0) rather than 0.25
    import argparse
    import io
    import json
    import tempfile
    from contextlib import redirect_stdout

    from zeromoe.cli import cmd_plan

    with tempfile.TemporaryDirectory() as td:
        olmoe_dir = Path(td) / "olmoe_plan.zmoe"
        olmoe_dir.mkdir(parents=True)
        olmoe_m.save(olmoe_dir)
        (olmoe_dir / "dense.safetensors").write_bytes(b"\x00" * 4096)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cmd_plan(
                argparse.Namespace(
                    slab=str(olmoe_dir),
                    profile=None,
                    strict_int4=False,
                    memory_budget_gb=22.0,
                    vram_budget_gb=None,
                    mix_hbm_ratio=None,
                )
            )
        assert rc == 0
        plan_payload = json.loads(buf.getvalue())
        assert plan_payload["mix_hbm_hot_ratio"] == pytest.approx(1.0)
        assert plan_payload["tier_plan"]["hot_4bit_slots_per_layer"] == 64
        assert plan_payload["tier_plan"]["warm_2bit_slots_per_layer"] == 0


def test_entropy_budgets_gated_by_calibration_or_explicit_flag(tmp_path: Path) -> None:
    import json

    from zeromoe.checkpoints.calibrate import calibrate_slab_zipf
    from zeromoe.checkpoints.manifest import ZMoeManifest
    from zeromoe.cli import build_arg_parser
    from zeromoe.models.loader import resolve_use_entropy_budgets

    # 1. Manifest default & legacy manifest.json backwards compatibility (missing field -> 0)
    m_def = _make_dummy_manifest(num_experts=256, full_4b_bytes=18_500_000_000)
    assert m_def.entropy_calibration_tokens == 0

    legacy_dir = tmp_path / "legacy_manifest.zmoe"
    legacy_dir.mkdir(parents=True)
    m_def.save(legacy_dir)
    raw_json = json.loads((legacy_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "entropy_calibration_tokens" in raw_json
    del raw_json["entropy_calibration_tokens"]
    (legacy_dir / "manifest.json").write_text(json.dumps(raw_json, indent=2) + "\n", encoding="utf-8")

    m_legacy = ZMoeManifest.load(legacy_dir)
    assert m_legacy.entropy_calibration_tokens == 0

    # 2. Truth table for resolve_use_entropy_budgets(manifest, explicit_flag, cold_ssd)
    for uncal_toks in (0, 512, 32767):
        m_def.entropy_calibration_tokens = uncal_toks
        assert resolve_use_entropy_budgets(m_def, None, cold_ssd=False) is False
        assert resolve_use_entropy_budgets(m_def, None, cold_ssd=True) is False
        assert resolve_use_entropy_budgets(m_def, True, cold_ssd=False) is True
        assert resolve_use_entropy_budgets(m_def, False, cold_ssd=False) is False

    for cal_toks in (32768, 100_000):
        m_def.entropy_calibration_tokens = cal_toks
        assert resolve_use_entropy_budgets(m_def, None, cold_ssd=False) is True
        assert resolve_use_entropy_budgets(m_def, None, cold_ssd=True) is False
        assert resolve_use_entropy_budgets(m_def, False, cold_ssd=False) is False
        assert resolve_use_entropy_budgets(m_def, True, cold_ssd=False) is True

    # 3. CLI tri-state --entropy-budgets / --no-entropy-budgets
    parser = build_arg_parser()
    assert parser.parse_args(["run", "qwen4-35b"]).entropy_budgets is None
    assert parser.parse_args(["run", "qwen4-35b", "--entropy-budgets"]).entropy_budgets is True
    assert parser.parse_args(["run", "qwen4-35b", "--no-entropy-budgets"]).entropy_budgets is False

    # 4. End-to-end synthetic 64-expert OLMoE smoke test via HybridMoEModel.from_zmoe across available backends
    slab64 = tmp_path / "olmoe_64e.zmoe"
    _build_synthetic_olmoe_64e_slab(slab64, num_layers=2, num_experts=64)

    # Run quick 16-token calibration: writes layer_entropies + entropy_calibration_tokens=16 (< 32768)
    calibrate_slab_zipf(slab64, calibration_tokens=list(range(1, 17)), backend="torch")
    m64 = ZMoeManifest.load(slab64)
    assert m64.entropy_calibration_tokens == 16
    # Inject strongly skewed entropies to verify uncalibrated entropy budgets stay OFF unless explicitly enabled
    m64.layer_entropies = [0.25, 3.85]
    m64.save(slab64)

    backends = (["torch"] if HAS_TORCH else []) + (["mlx"] if HAS_MLX else [])
    assert backends
    for b_name in backends:
        dev = "cpu" if b_name == "torch" else None
        mod_default = HybridMoEModel.from_zmoe(slab64, backend=b_name, device=dev)
        assert mod_default.is_mode_a is True
        assert mod_default.pool.hot_cap == 64
        assert mod_default.pool.warm_cap == 0
        assert mod_default.pool.layer_hot_caps == [64, 64]
        assert mod_default.pool.layer_warm_caps == [0, 0]
        assert mod_default.pool.use_4bit_everywhere is True
        assert mod_default.pool.use_entropy_budgets is False
        assert bool(np.all(mod_default.pool.tier_map >= 0))

        # Even when tiered (explicit mix_hbm_hot_ratio=0.25 -> 16 hot/layer), uncalibrated entropy budgets stay OFF
        mod_mix_uncal = HybridMoEModel.from_zmoe(slab64, backend=b_name, device=dev, mix_hbm_hot_ratio=0.25)
        assert mod_mix_uncal.pool.use_entropy_budgets is False
        assert mod_mix_uncal.pool.layer_hot_caps == [16, 16]

        # Explicit use_entropy_budgets=True enables non-uniform entropy allocation summing to 32
        mod_mix_optin = HybridMoEModel.from_zmoe(
            slab64,
            backend=b_name,
            device=dev,
            mix_hbm_hot_ratio=0.25,
            use_entropy_budgets=True,
        )
        assert mod_mix_optin.pool.use_entropy_budgets is True
        assert sum(mod_mix_optin.pool.layer_hot_caps) == 32
        assert mod_mix_optin.pool.layer_hot_caps[1] > mod_mix_optin.pool.layer_hot_caps[0]

    # Once calibrated on >= 32768 tokens, auto (None) turns ON while explicit False turns OFF
    m64.entropy_calibration_tokens = 32768
    m64.save(slab64)
    mod_cal_auto = HybridMoEModel.from_zmoe(slab64, backend="torch", device="cpu", mix_hbm_hot_ratio=0.25)
    assert mod_cal_auto.pool.use_entropy_budgets is True
    assert mod_cal_auto.pool.layer_hot_caps[1] > mod_cal_auto.pool.layer_hot_caps[0]

    mod_cal_off = HybridMoEModel.from_zmoe(
        slab64,
        backend="torch",
        device="cpu",
        mix_hbm_hot_ratio=0.25,
        use_entropy_budgets=False,
    )
    assert mod_cal_off.pool.use_entropy_budgets is False
    assert mod_cal_off.pool.layer_hot_caps == [16, 16]

    # Verify CLI `_load_engine_and_tok` forwards `--no-entropy-budgets` and `--entropy-budgets` end-to-end
    from zeromoe.cli import _load_engine_and_tok

    cli_off_args = parser.parse_args(
        ["serve", str(slab64), "--backend", "torch", "--mix-hbm-ratio", "0.25", "--no-entropy-budgets"]
    )
    eng_cli_off, _ = _load_engine_and_tok(cli_off_args)
    assert eng_cli_off.model.pool.use_entropy_budgets is False
    assert eng_cli_off.model.pool.layer_hot_caps == [16, 16]

    m64.entropy_calibration_tokens = 16
    m64.save(slab64)
    cli_on_args = parser.parse_args(
        ["serve", str(slab64), "--backend", "torch", "--mix-hbm-ratio", "0.25", "--entropy-budgets"]
    )
    eng_cli_on, _ = _load_engine_and_tok(cli_on_args)
    assert eng_cli_on.model.pool.use_entropy_budgets is True
    assert eng_cli_on.model.pool.layer_hot_caps[1] > eng_cli_on.model.pool.layer_hot_caps[0]

