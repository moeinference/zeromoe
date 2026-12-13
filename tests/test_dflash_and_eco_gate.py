"""Unit tests for v0.7.0/v0.8.0: Eco-DFlash block diffusion, EcoTruncationGate, and new MoE specs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from zeromoe.checkpoints.dflash_loader import pack_dflash_checkpoint_to_zmoe
from zeromoe.kernels import HAS_TORCH
from zeromoe.models.specs import resolve_model_spec
from zeromoe.speculate.dflash_runner import DFlashRunner
from zeromoe.speculate.eco_gate import EcoTruncationGate


def test_eco_truncation_gate_prevents_expert_scattering() -> None:
    gate_hbm = EcoTruncationGate(regime="hbm_device")
    gate_pcie = EcoTruncationGate(regime="pcie_uva")

    # High confidence block -> picks long block (K >= 6)
    high_p = [0.95] * 12
    assert gate_hbm.select_draft_len(high_p) >= 6

    # Steep drop after token 2 -> truncates early instead of paying M=12 scattering cost
    steep_p = [0.92, 0.88, 0.15, 0.10, 0.10, 0.10]
    k_hbm = gate_hbm.select_draft_len(steep_p)
    assert 1 <= k_hbm <= 3

    # Very low confidence -> rejects drafting (0 tokens, fall back to 1-tok)
    junk_p = [0.15, 0.10, 0.05]
    assert gate_hbm.select_draft_len(junk_p) == 0
    assert gate_pcie.select_draft_len(junk_p) == 0


def test_dflash_pack_and_runner_forward_pass(tmp_path: Path) -> None:
    # Build tiny synthetic DFlash checkpoint (2 layers, H=64, I=128, n_q=4, n_kv=2, hd=16)
    src = tmp_path / "hf_dflash"
    src.mkdir()
    h, inter, n_q, n_kv, hd = 64, 128, 4, 2, 16
    cfg = {
        "dflash_config": {"block_size": 6, "mask_token_id": 15, "target_layer_ids": [0, 1]},
        "num_hidden_layers": 2,
        "hidden_size": h,
        "intermediate_size": inter,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "sliding_window": 32,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention", "full_attention"],
    }
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = np.random.default_rng(42)
    tensors: dict[str, np.ndarray] = {
        "fc.weight": (rng.standard_normal((h, 2 * h)) * 0.02).astype(np.float32),
        "hidden_norm.weight": np.ones((h,), dtype=np.float32),
        "norm.weight": np.ones((h,), dtype=np.float32),
    }
    for i in range(2):
        p = f"layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        tensors[f"{p}.self_attn.q_norm.weight"] = np.ones((hd,), dtype=np.float32)
        tensors[f"{p}.self_attn.k_norm.weight"] = np.ones((hd,), dtype=np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((n_q * hd, h)) * 0.02).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((n_kv * hd, h)) * 0.02).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((n_kv * hd, h)) * 0.02).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((h, n_q * hd)) * 0.02).astype(np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((inter, h)) * 0.02).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((inter, h)) * 0.02).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((h, inter)) * 0.02).astype(np.float32)
    save_file(tensors, str(src / "model.safetensors"))

    slab = tmp_path / "slab.zmoe"
    meta = pack_dflash_checkpoint_to_zmoe(src, slab, quantize_int4=True, delete_hf_cache=False)
    assert meta["block_size"] == 6
    assert (slab / "dflash.safetensors").exists()

    # Build lightweight mock target model on active backend (mlx on macOS, torch on Linux)
    from zeromoe.kernels import HAS_MLX

    class _DummyModel:
        def __init__(self) -> None:
            self.backend = "mlx" if HAS_MLX else "torch"
            self.device = "cpu"
            self.vocab_size = 32
            if self.backend == "mlx":
                import mlx.core as mx

                self.emb = mx.array((rng.standard_normal((32, h)) * 0.02).astype(np.float16))
                self.lm_head_wt = mx.array((rng.standard_normal((h, 32)) * 0.02).astype(np.float16))
            else:
                import torch

                self.emb = torch.as_tensor((rng.standard_normal((32, h)) * 0.02).astype(np.float32))
                self.lm_head_wt = torch.as_tensor((rng.standard_normal((h, 32)) * 0.02).astype(np.float32))

        def embed_tokens(self, ids: list[int]) -> Any:
            if self.backend == "mlx":
                import mlx.core as mx

                return self.emb[mx.array(ids, dtype=mx.int32)]
            import torch

            return self.emb[torch.tensor(ids, dtype=torch.long)]

        def project_logits(self, hidden: Any, *, subset_wt: Any = None, already_normed: bool = False) -> Any:
            wt = subset_wt if subset_wt is not None else self.lm_head_wt
            return hidden @ wt

    m = _DummyModel()
    runner = DFlashRunner.try_load(m, slab, fr_vocab_size=32)
    assert runner is not None
    runner.prepare_prompt([1, 2, 3])

    # Ingest 3 context tokens from 2 target layers
    if m.backend == "mlx":
        import mlx.core as mx

        feats = [mx.zeros((3, h), dtype=mx.float16), mx.zeros((3, h), dtype=mx.float16)]
    else:
        import torch

        feats = [torch.zeros((3, h), dtype=torch.float32), torch.zeros((3, h), dtype=torch.float32)]
    runner.ingest_target_features(feats)
    toks, probs = runner.draft_block(anchor_token=4, max_k=5)
    assert len(toks) == 5
    assert len(probs) == 5
    assert all(0 <= t < 32 for t in toks)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_new_moe_adapter_specs_resolve() -> None:
    assert resolve_model_spec("glm4_moe").family_id == "glm4_moe"
    assert resolve_model_spec("deepseek_v32").family_id == "deepseek_v3"
    assert resolve_model_spec("qwen4_moe").family_id == "qwen4_moe"


@pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")
def test_specmoe_expert_budget_and_overlap_scorer() -> None:
    import torch

    from zeromoe.speculate import apply_expert_budget_torch, score_draft_overlap_torch

    ids = torch.tensor(
        [
            [0, 1, 2, 3],
            [0, 1, 4, 5],
            [0, 6, 7, 8],
            [1, 9, 10, 11],
        ],
        dtype=torch.int32,
    )
    weights = torch.tensor(
        [
            [0.5, 0.3, 0.1, 0.1],
            [0.4, 0.3, 0.2, 0.1],
            [0.5, 0.2, 0.2, 0.1],
            [0.6, 0.2, 0.1, 0.1],
        ],
        dtype=torch.float32,
    )
    res_mask = torch.zeros(16, dtype=torch.bool)
    res_mask[[0, 1, 2]] = True
    m_ids, m_w = apply_expert_budget_torch(ids, weights, num_experts=16, budget=4, resident_mask=res_mask)
    active_unique = {int(x) for x in m_ids.reshape(-1).tolist() if int(x) >= 0}
    assert len(active_unique) <= 4
    row_sums = m_w.sum(dim=-1)
    assert torch.all(row_sums > 0.0) and torch.all(row_sums <= 1.0 + 1e-5)
    assert torch.any(row_sums < 0.99)
    _, m_w_legacy = apply_expert_budget_torch(
        ids, weights, num_experts=16, budget=4, resident_mask=res_mask, preserve_token_alpha=False
    )
    assert torch.allclose(m_w_legacy.sum(dim=-1), torch.ones(4), atol=1e-5)

    base = torch.zeros(16, dtype=torch.bool)
    base[[0, 1]] = True
    new_cnt = score_draft_overlap_torch(torch.tensor([[0, 1, 2, 3], [0, 1, 0, 1]], dtype=torch.int32), base)
    assert new_cnt.tolist() == [2, 0]


def test_mix_hbm_hot_ratio_plan_allocation() -> None:
    from zeromoe.hw_profile import HardwareProfile, plan_tier_allocation

    hw = HardwareProfile(
        backend="cuda",
        device_name="NVIDIA L4",
        vram_bytes=int(22.4 * 1024**3),
        host_ram_bytes=int(53.0 * 1024**3),
        nvme_read_gb_s=2.0,
        is_unified_memory=False,
    )
    plan = plan_tier_allocation(
        hw,
        num_layers=40,
        num_experts=256,
        top_k=8,
        hot_4bit_expert_bytes=1_769_472,
        warm_2bit_expert_bytes=983_040,
        dense_trunk_bytes=2_100_000_000,
        mix_hbm_hot_ratio=0.25,
    )
    assert plan.hot_4bit_slots_per_layer == 64
    assert plan.warm_2bit_slots_per_layer == 192
    assert plan.tier2_ssd_experts_per_layer == 0
    assert plan.execution_mode == "mode_a_whole_graph"


def test_eco_gate_k_star_staircase_monotonic_in_alpha(tmp_path) -> None:
    from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
    from zeromoe.models.model import HybridMoEModel
    from zeromoe.speculate.eco_gate import EcoTruncationGate, calibrate_bucket_kernels_and_cost_curve

    gate = EcoTruncationGate(regime="mix_hbm")
    table = gate.build_k_star_table(max_k=7, allowed_m_buckets=(2, 3, 4, 5, 6, 8), grid_steps=51)
    assert table[0][1] == 0
    ks = [k_val for _, k_val in table]
    assert ks == sorted(ks)
    assert ks[-1] >= 3

    k_default_mid = gate.select_k_star_for_alpha(0.65, max_k=7, allowed_m_buckets=(2, 3, 4, 5, 6, 8))
    gate.update_cost_curve({1: 1.0, 2: 1.12, 3: 1.24, 4: 1.38, 5: 1.52, 6: 1.70, 8: 2.10})
    k_cheaper_mid = gate.select_k_star_for_alpha(0.65, max_k=7, allowed_m_buckets=(2, 3, 4, 5, 6, 8))
    assert k_cheaper_mid >= k_default_mid

    slab = tmp_path / "cal_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu")
    curve = calibrate_bucket_kernels_and_cost_curve(model, buckets=(1, 2, 3, 4))
    assert curve[1] == pytest.approx(1.0)
    assert all(curve[b] >= 0.95 for b in (2, 3, 4))
