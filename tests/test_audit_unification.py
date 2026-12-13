"""Regression tests verifying 100% unification of MixMoE, ExpertFlow, and SpecMoE without silent fallbacks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.cli import cmd_plan
from zeromoe.kernels import cuda_dense_int4
from zeromoe.models.model import HybridMoEModel
from zeromoe.roofline import compute_roofline_prefetch_cap
from zeromoe.speculate.dflash_runner import HAS_MLX, DFlashConfig, _DFlashLayer, _rope_cos_sin
from zeromoe.speculate.engine import MoESpecEngine


def test_cmd_plan_profile_m_enables_mixmoe_25_75_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    args = argparse.Namespace(
        slab=None,
        profile=None,
        strict_int4=False,
        memory_budget_gb=None,
        vram_budget_gb=None,
        mix_hbm_ratio=None,
    )
    rc = cmd_plan(args)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mix_hbm_hot_ratio"] == pytest.approx(0.25)


def test_set_deterministic_propagates_to_dense_int4(tmp_path: Path) -> None:
    slab = tmp_path / "det_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu")
    try:
        model.set_deterministic(True)
        assert cuda_dense_int4._DENSE_DETERMINISTIC_FP32 is True
        # M=1 sequential vs M=4 batch parity
        model.reset_cache()
        lg_m4 = model.forward([1, 2, 3, 4])
        model.reset_cache()
        lg_seq = [model.forward([t])[0] for t in [1, 2, 3, 4]]
        for step_i in range(4):
            diff = float((lg_m4[step_i] - lg_seq[step_i]).abs().max().item())
            assert diff < 2e-3
            assert int(lg_m4[step_i].argmax().item()) == int(lg_seq[step_i].argmax().item())
    finally:
        model.set_deterministic(False)
        assert cuda_dense_int4._DENSE_DETERMINISTIC_FP32 is False


def test_roofline_prefetch_cap_bounds_multitoken_pcie(tmp_path: Path) -> None:
    slab = tmp_path / "rf_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu", mix_hbm_hot_ratio=0.25)
    cap_m1 = compute_roofline_prefetch_cap(model, 1, max_stage_cap=48, device_mem_gb_s=300.0, pcie_gb_s=12.5)
    cap_m8 = compute_roofline_prefetch_cap(model, 8, max_stage_cap=48, device_mem_gb_s=300.0, pcie_gb_s=12.5)
    assert 4 <= cap_m1 <= 48
    assert 6 <= cap_m8 <= 48


def test_rebalance_hot_experts_preserves_cg_graphs(tmp_path: Path) -> None:
    slab = tmp_path / "reb_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu", mix_hbm_hot_ratio=0.5)
    sentinel_graph = ("fake_graph", None, None, None)
    model._cg_graphs[(1, False, 0)] = sentinel_graph
    # Force high LFU hits on warm experts so a real hot/warm swap executes
    for l_idx in range(len(model.blocks)):
        tmap = model.pool.tier_map[l_idx]
        warm_eids = [e for e in range(model.pool.num_experts) if tmap[e] <= -2]
        for _ in range(12):
            model.pool.lfu.record_layer(l_idx, warm_eids)
    n_swaps = model.rebalance_hot_experts(hysteresis=1)
    assert n_swaps > 0
    assert model._cg_graphs.get((1, False, 0)) is sentinel_graph


def test_ecogate_gates_low_prob_native_mtp_drafts(tmp_path: Path) -> None:
    slab = tmp_path / "mtp_eco.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu")
    eng = MoESpecEngine(model, max_draft_tokens=4, max_mtp_draft_tokens=4, tree_mode="off")

    class _LowProbMTPStub:
        class _Gate:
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
            self, prev_hidden: Any, cur_token: int, *, max_k: int = 3, top_b: int = 4
        ) -> tuple[list[list[int]], list[list[float]]]:
            _ = (prev_hidden, cur_token, top_b)
            # Extremely low probability (0.01) -> EcoTruncationGate must truncate to 0 draft tokens!
            return [[3] for _ in range(max_k)], [[0.01] for _ in range(max_k)]

    eng.mtp_runner = _LowProbMTPStub()  # type: ignore[assignment]
    res = eng.generate([1, 2, 3], max_new_tokens=4, use_radix_cache=False)
    assert len(res.output_tokens) == 4
    assert res.mtp_drafted == 0


@pytest.mark.skipif(not HAS_MLX, reason="MLX required")
def test_mlx_dflash_fused_kv_matches_sequential_and_keeps_token_history(tmp_path: Path) -> None:
    import mlx.core as mx

    slab = tmp_path / "df_mlx.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="mlx")
    _ = model.forward([1, 2, 3])
    hist_before = list(model._token_history)
    _ = model.lookup_token_embeddings([4, 99, 99])
    assert list(model._token_history) == hist_before

    rng = np.random.default_rng(42)
    cfg = DFlashConfig(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        block_size=4,
        mask_token_id=7,
        target_layer_ids=(0, 1),
        sliding_window=0,
        layer_types=("full_attention",),
    )
    w: dict[str, np.ndarray] = {
        "layers.0.input_layernorm.weight": np.ones((32,), dtype=np.float32),
        "layers.0.post_attention_layernorm.weight": np.ones((32,), dtype=np.float32),
        "layers.0.self_attn.q_norm.weight": np.ones((8,), dtype=np.float32),
        "layers.0.self_attn.k_norm.weight": np.ones((8,), dtype=np.float32),
        "layers.0.self_attn.q_proj.weight": rng.standard_normal((32, 32)).astype(np.float32) * 0.05,
        "layers.0.self_attn.k_proj.weight": rng.standard_normal((16, 32)).astype(np.float32) * 0.05,
        "layers.0.self_attn.v_proj.weight": rng.standard_normal((16, 32)).astype(np.float32) * 0.05,
        "layers.0.self_attn.o_proj.weight": rng.standard_normal((32, 32)).astype(np.float32) * 0.05,
        "layers.0.mlp.gate_proj.weight": rng.standard_normal((64, 32)).astype(np.float32) * 0.05,
        "layers.0.mlp.up_proj.weight": rng.standard_normal((64, 32)).astype(np.float32) * 0.05,
        "layers.0.mlp.down_proj.weight": rng.standard_normal((32, 64)).astype(np.float32) * 0.05,
    }
    l_seq = _DFlashLayer(0, w, cfg, backend="mlx", device=None)
    l_fus = _DFlashLayer(0, w, cfg, backend="mlx", device=None)

    ctx_h = mx.array(rng.standard_normal((3, 32)).astype(np.float16))
    blk_h = mx.array(rng.standard_normal((4, 32)).astype(np.float16))
    cos_all, sin_all = _rope_cos_sin(0, 7, 8, 10000.0, backend="mlx", device=None)

    l_seq.append_context_kv(ctx_h, cos_all[:3], sin_all[:3])
    out_seq = l_seq.forward_block(blk_h, cos_all[3:], sin_all[3:])
    out_fus = l_fus.forward_block_mlx_fused_kv(blk_h, ctx_h, cos_all, sin_all)
    mx.eval(out_seq, out_fus)
    diff = float(np.max(np.abs(np.asarray(out_seq, dtype=np.float32) - np.asarray(out_fus, dtype=np.float32))))
    assert diff < 2e-3


def test_token_alpha_preserves_sub_unit_norm_on_dropped_experts() -> None:
    import torch

    from zeromoe.blocks.router_residual import MoERouter
    from zeromoe.speculate.expert_budget import apply_expert_budget_torch

    # Give experts 0..7 equal positive weight so top-8 is deterministically {0..7} with equal probs
    w_eq = np.zeros((16, 32), dtype=np.float32)
    w_eq[:8, 0] = 2.0
    w_eq[8:, 0] = -5.0
    router_pt = MoERouter(
        w_eq,
        top_k=8,
        scoring="softmax",
        renormalize=True,
        backend="torch",
        device="cpu",
    )
    mask_np = np.zeros((16,), dtype=bool)
    mask_np[:2] = True
    router_pt.draft_mask = torch.from_numpy(mask_np)
    router_pt.draft_mode = "drop"
    x_pt = torch.zeros((2, 32), dtype=router_pt.wt.dtype)
    x_pt[:, 0] = 1.0
    _, topk_w_pt = router_pt(x_pt)
    row_sums_pt = topk_w_pt.to(torch.float32).sum(dim=-1)
    assert torch.allclose(row_sums_pt, torch.full_like(row_sums_pt, 0.25), atol=1e-3)

    if HAS_MLX:
        import mlx.core as mx

        router_mx = MoERouter(
            w_eq,
            top_k=8,
            scoring="softmax",
            renormalize=True,
            backend="mlx",
        )
        router_mx.draft_mask = mx.array(mask_np)
        router_mx.draft_mode = "drop"
        x_mx = np.zeros((2, 32), dtype=np.float32)
        x_mx[:, 0] = 1.0
        _, topk_w_mx = router_mx(mx.array(x_mx))
        mx.eval(topk_w_mx)
        row_sums_mx = np.asarray(mx.sum(topk_w_mx, axis=-1), dtype=np.float32)
        assert np.allclose(row_sums_mx, 0.25, atol=1e-3)

    # Budgeted verification: 4 tokens, each selecting {0..7} with normalized weight 0.125; budget=2 keeps {0, 1}
    ids_b = torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(4, 8).clone()
    w_b = torch.full((4, 8), 0.125, dtype=torch.float32)
    _, w_out = apply_expert_budget_torch(ids_b, w_b, num_experts=16, budget=2)
    assert torch.allclose(w_out.sum(dim=-1), torch.full((4,), 0.25), atol=1e-4)


def test_monomoe_weight_major_batch_invariance_and_fused_slot_sum(tmp_path: Path) -> None:
    import torch

    from zeromoe.kernels.cuda_fused_ops import (
        triton_hc_apply,
        triton_residual_add_rmsnorm,
        triton_slot_sum_hc_apply,
        triton_slot_sum_residual_add_rmsnorm,
    )

    slab = tmp_path / "monomoe_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev in devs:
        model = HybridMoEModel.from_zmoe(slab, backend="torch", device=dev, mix_hbm_hot_ratio=0.25)
        model.set_deterministic(True)
        moe = model.blocks[0].moe
        top_k = moe.router.top_k
        h_dim = moe.hidden_dim

        torch.manual_seed(42)
        dt = model._torch_dtype
        x_m5 = torch.randn((5, h_dim), device=dev, dtype=dt)
        # Deterministic routing + MoE forward: M=5 vs M=1 row-by-row must be bit-identical (max_diff == 0.0)!
        out_m5 = moe.forward(x_m5)
        out_m1 = torch.cat([moe.forward(x_m5[i : i + 1]) for i in range(5)], dim=0)
        assert float((out_m5.float() - out_m1.float()).abs().max().item()) == 0.0

        # Fused slot-sum into 4-stream HC apply and 1-stream residual+RMSNorm
        slot_out, shared_out = moe.forward_slots(x_m5)
        assert slot_out.shape == (5 * top_k, h_dim)
        summed = slot_out.view(5, top_k, h_dim).sum(dim=1).to(dt)
        if shared_out is not None:
            summed = summed + shared_out

        hyper = torch.randn((5, 4, h_dim), device=dev, dtype=dt)
        inj = torch.randn((5, 4), device=dev, dtype=dt)
        hc_ref = (
            triton_hc_apply(hyper, summed, inj)
            if dev == "cuda"
            else (hyper + inj[:, :, None] * summed[:, None, :])
        )
        hc_fus = triton_slot_sum_hc_apply(hyper, slot_out, shared_out, inj, top_k=top_k)
        assert float((hc_ref.float() - hc_fus.float()).abs().max().item()) < 2e-2

        res_in = torch.randn((5, h_dim), device=dev, dtype=dt)
        nw = torch.ones((h_dim,), device=dev, dtype=dt)
        if dev == "cuda":
            h_ref, n_ref = triton_residual_add_rmsnorm(res_in, summed, nw, 1e-6)
        else:
            h_ref = res_in + summed
            hf = h_ref.float()
            n_ref = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(dt) * nw
        h_fus, n_fus = triton_slot_sum_residual_add_rmsnorm(res_in, slot_out, shared_out, nw, 1e-6, top_k=top_k)
        assert float((h_ref.float() - h_fus.float()).abs().max().item()) < 2e-2
        assert float((n_ref.float() - n_fus.float()).abs().max().item()) < 2e-2
        model.set_deterministic(False)
