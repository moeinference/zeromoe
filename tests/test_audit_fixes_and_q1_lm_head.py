"""Milestone 1 audit-integrity tests: Apache-2.0 LICENSE, honest naming, K*(alpha) EcoGate,
deterministic kernel dispatch, --rss-skip-ratio CLI wiring, and pointer-stable hot-expert rebalance.
"""

from __future__ import annotations

import time
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.model import HybridMoEModel
from zeromoe.speculate.eco_gate import EcoTruncationGate, calibrate_bucket_kernels_and_cost_curve
from zeromoe.speculate.engine import MoESpecEngine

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

    # Honest terminology audit across Rust and Python runtime comments/docstrings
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
    assert getattr(gate, "_k_star_table", None) is not None
    assert len(gate._k_star_table) >= 51
    assert gate._k_star_table == gate.build_k_star_table(max_k=15, grid_steps=len(gate._k_star_table))

    # High-confidence draft selects M >= 4; low-confidence draft selects M == 1 (0 extra draft tokens)
    m_hi = gate.select_m([0.92] * 7)
    m_lo = gate.select_m([0.25] * 7)
    assert m_hi >= 4
    assert m_lo == 1
    assert gate.select_m([0.92] * 7, predicted_cold_misses=8) <= m_hi

    # Updating cost curve refreshes precomputed _k_star_table
    prev_table = list(gate._k_star_table)
    gate.update_cost_curve({1: 1.0, 2: 2.20, 4: 4.80, 8: 9.50})
    assert gate._k_star_table != prev_table

    # Verify select_m genuinely consults _k_star_table
    capped_gate = EcoTruncationGate(cost_curve={1: 1.0, 2: 1.15, 4: 1.45, 8: 2.40})
    capped_gate._k_star_table = [(a, min(k, 2)) for a, k in capped_gate._k_star_table]
    assert capped_gate.select_m([0.92] * 7) <= 3

    # Verify live MoESpecEngine truncation path uses _k_star_table (both linear and tree modes)
    slab = tmp_path / "kstar_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu")

    class _ConfigurableProbMTPStub:
        def __init__(self, prob: float) -> None:
            self.prob = prob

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
            _ = (prev_hidden, cur_token, top_b)
            return [[2] for _ in range(max_k)], [[self.prob] for _ in range(max_k)]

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
        eng_hi.mtp_runner = _ConfigurableProbMTPStub(0.92)  # type: ignore[assignment]
        res_hi = eng_hi.generate([1, 2, 3], max_new_tokens=9, use_radix_cache=False)
        assert res_hi.mtp_drafted >= 4, f"tree_mode={t_mode} expected >=4 drafted tokens for [0.92]*7"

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
        eng_lo.mtp_runner = _ConfigurableProbMTPStub(0.25)  # type: ignore[assignment]
        res_lo = eng_lo.generate([1, 2, 3], max_new_tokens=9, use_radix_cache=False)
        assert res_lo.mtp_drafted == 0, f"tree_mode={t_mode} expected 0 extra draft tokens for [0.25]*7"


def test_deterministic_kernel_selector_reproducible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zeromoe.kernels.apple_metal_moe import select_metal_moe_bucket_kernel_deterministic
    from zeromoe.kernels.cuda_triton_moe import select_moe_bucket_kernel_deterministic

    k1 = select_moe_bucket_kernel_deterministic(4, 256, 8, 768, 8)
    k2 = select_moe_bucket_kernel_deterministic(4, 256, 8, 768, 8)
    assert k1 == k2 == "monomoe_tc"
    assert select_moe_bucket_kernel_deterministic(1, 256, 8, 768, 8) == "per_slot_gemv"
    assert select_moe_bucket_kernel_deterministic(32, 256, 8, 768, 8) == "grouped_gemm"

    for m_b in (1, 2, 3, 4, 6, 8, 12, 16, 32):
        choices = {select_moe_bucket_kernel_deterministic(m_b, 256, 8, 768, 8) for _ in range(5)}
        assert len(choices) == 1
        metal_choices = {select_metal_moe_bucket_kernel_deterministic(m_b, 256, 8, 768) for _ in range(5)}
        assert len(metal_choices) == 1

    assert select_metal_moe_bucket_kernel_deterministic(1, 256, 8, 768) == "per_slot"
    assert select_metal_moe_bucket_kernel_deterministic(2, 256, 8, 768) == "octa_dedup"
    assert select_metal_moe_bucket_kernel_deterministic(8, 256, 8, 768) == "simdgroup_matrix"

    # Default startup calibration must NOT invoke wall-clock timing races (unless autotune=True)
    slab = tmp_path / "det_kern.zmoe"
    _build_synthetic_qwen4_slab(slab)

    def _forbid_perf_counter() -> float:
        raise AssertionError("Wall-clock perf_counter timing race executed during default deterministic calibration")

    backends = ["torch"] + (["mlx"] if HAS_MLX else [])
    for b_name in backends:
        model = HybridMoEModel.from_zmoe(slab, backend=b_name, device="cpu" if b_name == "torch" else None)
        monkeypatch.setattr(time, "perf_counter", _forbid_perf_counter)
        try:
            c1 = calibrate_bucket_kernels_and_cost_curve(model, buckets=(1, 2, 3, 4, 8))
            c2 = calibrate_bucket_kernels_and_cost_curve(model, buckets=(1, 2, 3, 4, 8))
            assert c1 == c2
            assert c1[1] == pytest.approx(1.0)
        finally:
            monkeypatch.undo()


def test_rss_skip_ratio_cli_and_engine_wiring(tmp_path: Path) -> None:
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

    # Non-interval step is a strict no-op
    assert model.maybe_rebalance_hot_experts_inplace(3, interval=4, max_swaps=1) == 0

    # Set up Markov tie-breaker on Layer 0:
    # Both w_markov and w_plain have identical raw LFU counts, but [anchor_hot] -> [w_markov] has
    # repeated Markov t -> t+1 transitions and [anchor_hot] is last_active on Layer 0.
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
    # Activate anchor_hot on current step t so Markov t -> t+1 boosts w_markov over w_plain!
    model.pool.lfu.record_layer(0, [anchor_hot])

    # Verify stream-capture safety guard refuses to rebalance during active CUDA graph capture
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert model.maybe_rebalance_hot_experts_inplace(4, interval=4, max_swaps=1, hysteresis=1) == 0
    monkeypatch.undo()

    # Now execute at non-captured step boundary step_idx=4 with max_swaps=1
    n_swaps = model.maybe_rebalance_hot_experts_inplace(4, interval=4, max_swaps=1, hysteresis=1)
    assert n_swaps == 1
    assert model.pool.tier_map[0, w_markov] >= 0, "Markov-boosted candidate must win promotion"
    assert model.pool.tier_map[0, w_plain] <= -2, "max_swaps=1 must cap promotions to 1 expert"

    ptrs_after = [(id(t), t.data_ptr()) for t in tracked_tensors]
    assert ptrs_after == ptrs_before, "In-place rebalance must preserve every tensor object & data_ptr()"
    assert model._cg_graphs.get((1, False, 0)) is sentinel_graph, "_cg_graphs must NEVER be cleared"

    # Verify MoESpecEngine invokes maybe_rebalance_hot_experts_inplace on decode step boundaries
    called_steps: list[int] = []
    orig_fn = model.maybe_rebalance_hot_experts_inplace

    def _spy_rebalance(step_idx: int, interval: int = 256, max_swaps: int = 2, hysteresis: int = 2) -> int:
        called_steps.append(step_idx)
        return orig_fn(step_idx, interval=interval, max_swaps=max_swaps, hysteresis=hysteresis)

    monkeypatch.setattr(model, "maybe_rebalance_hot_experts_inplace", _spy_rebalance)
    eng = MoESpecEngine(model, max_draft_tokens=0, tree_mode="off", rebalance_interval=2)
    res = eng.generate([1, 2], max_new_tokens=3, use_radix_cache=False)
    assert len(res.output_tokens) == 3
    assert 1 in called_steps and 2 in called_steps

    if HAS_MLX:
        mlx_model = HybridMoEModel.from_zmoe(slab, backend="mlx", mix_hbm_hot_ratio=0.5)
        mbank0 = mlx_model.blocks[0].moe.metal_bank
        assert mbank0 is not None
        mbank0_id = id(mbank0)
        tmap_mx = mlx_model.pool.tier_map[0]
        warm_mx = [e for e in range(mlx_model.pool.num_experts) if tmap_mx[e] <= -2]
        for _ in range(10):
            mlx_model.pool.lfu.record_layer(0, [warm_mx[0]])
        sw_mx = mlx_model.maybe_rebalance_hot_experts_inplace(4, interval=4, max_swaps=1, hysteresis=1)
        assert sw_mx == 1
        assert id(mlx_model.blocks[0].moe.metal_bank) == mbank0_id
        assert mlx_model.pool.tier_map[0, warm_mx[0]] >= 0
