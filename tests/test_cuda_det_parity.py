"""TDD tests for Milestone 1 Task 3: 0-ULP deterministic parity (`--deterministic`) & GPU Triton Kernel CI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from zeromoe.blocks import GatedDeltaNetMixer, QwenSparseAttentionMixer, StandardGQAMixer
from zeromoe.checkpoints import pack_matrix_int4_g64
from zeromoe.kernels import HAS_TORCH, cuda_dense_int4, cuda_triton_moe
from zeromoe.models import HybridMoEModel
from zeromoe.slab_format import convert_hf_checkpoint_to_zmoe
from zeromoe.speculate.engine import MoESpecEngine
from zeromoe.speculate.expert_tree import compile_tree_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_synthetic_4stream_hybrid_zmoe(out_dir: Path, *, num_experts: int = 16, inter_dim: int = 256) -> Path:
    """Build a synthetic 4-layer 4-stream HC + GDN + QSA + MixMoE `.zmoe` checkpoint (`h_dim=512`, `G=64`)."""
    hf_dir = out_dir.parent / (out_dir.name + "_hf_src")
    hf_dir.mkdir(parents=True, exist_ok=True)
    h_dim = 512
    vocab = 192
    top_k = 4
    hc_count = 4
    hc_w = hc_count * h_dim
    hc_low = 64

    cfg = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "hidden_size": h_dim,
            "moe_intermediate_size": inter_dim,
            "vocab_size": vocab,
            "hc_count": hc_count,
            "hc_lowrank": hc_low,
            "head_dim": 64,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "indexer_n_heads": 2,
            "indexer_head_dim": 64,
            "indexer_budget": 32,
            "indexer_compress_ratio": 4,
            "eos_token_id": 2,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
        },
    }
    (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = np.random.default_rng(20261213)

    def _rn(shape: tuple[int, ...], scale: float = 0.06) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float16)

    tensors: dict[str, np.ndarray] = {
        "language_model.model.embed_tokens.weight": _rn((vocab, h_dim)),
        "language_model.lm_head.weight": _rn((vocab, h_dim)),
        "language_model.model.hyper_connection_mixer.hc_norm.weight": _rn((hc_w,), 0.02),
        "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight": _rn((hc_low, hc_w)),
        "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight": _rn((hc_w, hc_low)),
    }

    def _add_hc(pfx: str) -> None:
        tensors[f"{pfx}.hc_norm.weight"] = _rn((hc_w,), 0.02)
        tensors[f"{pfx}.input_mix_weight_down.weight"] = _rn((hc_low, hc_w))
        tensors[f"{pfx}.input_mix_weight_up.weight"] = _rn((hc_w, hc_low))
        tensors[f"{pfx}.block_inject_weight.weight"] = _rn((hc_count, hc_w))

    for l_i in range(4):
        lp = f"language_model.model.layers.{l_i}"
        _add_hc(f"{lp}.attn_hyper_connection")
        _add_hc(f"{lp}.mlp_hyper_connection")
        if l_i % 2 == 0:
            qkv_d = 2 * (4 * 64) + 8 * 64
            z_d = 8 * 64
            tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = _rn((qkv_d, h_dim))
            tensors[f"{lp}.linear_attn.in_proj_z.weight"] = _rn((z_d, h_dim))
            tensors[f"{lp}.linear_attn.in_proj_a.weight"] = _rn((8, h_dim))
            tensors[f"{lp}.linear_attn.in_proj_b.weight"] = _rn((8, h_dim))
            tensors[f"{lp}.linear_attn.conv1d.weight"] = _rn((qkv_d, 1, 4))
            tensors[f"{lp}.linear_attn.norm.weight"] = np.ones((64,), dtype=np.float16)
            tensors[f"{lp}.linear_attn.out_proj.weight"] = _rn((h_dim, z_d))
            tensors[f"{lp}.linear_attn.dt_bias"] = np.zeros((8,), dtype=np.float32)
            tensors[f"{lp}.linear_attn.A_log"] = np.zeros((8,), dtype=np.float32)
        else:
            tensors[f"{lp}.self_attn.q_proj.weight"] = _rn((8 * 128, h_dim))
            tensors[f"{lp}.self_attn.k_proj.weight"] = _rn((2 * 64, h_dim))
            tensors[f"{lp}.self_attn.v_proj.weight"] = _rn((2 * 64, h_dim))
            tensors[f"{lp}.self_attn.o_proj.weight"] = _rn((h_dim, 8 * 64))
            tensors[f"{lp}.self_attn.q_norm.weight"] = np.zeros((64,), dtype=np.float16)
            tensors[f"{lp}.self_attn.k_norm.weight"] = np.zeros((64,), dtype=np.float16)
            tensors[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = _rn(((2 + 1) * 64, h_dim))
            tensors[f"{lp}.self_attn.indexer.q_layernorm.weight"] = np.zeros((64,), dtype=np.float16)
            tensors[f"{lp}.self_attn.indexer.k_layernorm.weight"] = np.zeros((64,), dtype=np.float16)

        tensors[f"{lp}.mlp.gate.weight"] = _rn((num_experts, h_dim))
        tensors[f"{lp}.mlp.shared_expert_gate.weight"] = _rn((1, h_dim))
        tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = _rn((inter_dim, h_dim))
        tensors[f"{lp}.mlp.shared_expert.up_proj.weight"] = _rn((inter_dim, h_dim))
        tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = _rn((h_dim, inter_dim))
        tensors[f"{lp}.mlp.experts.gate_up_proj"] = _rn((num_experts, 2 * inter_dim, h_dim))
        tensors[f"{lp}.mlp.experts.down_proj"] = _rn((num_experts, h_dim, inter_dim))

    save_file(tensors, str(hf_dir / "model.safetensors"))
    convert_hf_checkpoint_to_zmoe(hf_dir, out_dir, hi_only=False)
    return out_dir


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_dense_int4_set_deterministic_fp32_zero_row_drift_m1_to_16() -> None:
    import torch

    assert hasattr(cuda_dense_int4, "set_dense_deterministic_fp32")
    assert hasattr(cuda_dense_int4, "_dense_int4_g64_gemv_det_fp32_kernel") or not cuda_dense_int4.HAS_TRITON

    rng = np.random.default_rng(42)
    k_dim, n_out = 2048, 512  # (k_dim // 64) == 32 >= 4 and n_out >= 32
    w_f32 = (rng.standard_normal((n_out, k_dim)) * 0.08).astype(np.float32)
    p4 = pack_matrix_int4_g64(w_f32)

    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    try:
        cuda_dense_int4.set_dense_deterministic_fp32(True)
        assert cuda_dense_int4._DENSE_DETERMINISTIC_FP32 is True

        for dev in devs:
            qw = torch.as_tensor(p4.qweight.view(np.int32), device=dev, dtype=torch.int32).contiguous()
            sc = torch.as_tensor(p4.scales, device=dev, dtype=torch.float16).contiguous()
            zr = torch.as_tensor(p4.biases, device=dev, dtype=torch.float16).contiguous()

            dtypes = [torch.float16, torch.bfloat16]
            for dt in dtypes:
                torch.manual_seed(1234)
                x_all = torch.randn((16, k_dim), device=dev, dtype=dt)
                y_m1_rows = [
                    cuda_dense_int4.triton_int4_g64_matmul(x_all[i : i + 1], qw, sc, zr)[0] for i in range(16)
                ]
                for m in range(1, 17):
                    y_batch = cuda_dense_int4.triton_int4_g64_matmul(x_all[:m], qw, sc, zr)
                    y_ref = torch.stack(y_m1_rows[:m], dim=0)
                    max_diff = float((y_batch.float() - y_ref.float()).abs().max().item())
                    assert max_diff == 0.0, f"dev={dev} dt={dt} M={m} max_diff={max_diff}"
                    assert torch.equal(y_batch.view(torch.int16), y_ref.view(torch.int16))
    finally:
        cuda_dense_int4.set_dense_deterministic_fp32(False)
        assert cuda_dense_int4._DENSE_DETERMINISTIC_FP32 is False


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_moe_set_deterministic_fp32_row_invariance(tmp_path: Path) -> None:
    import torch

    assert hasattr(cuda_triton_moe, "set_moe_deterministic_fp32")
    assert hasattr(cuda_triton_moe, "_MOE_DETERMINISTIC_FP32")

    slab = _build_synthetic_4stream_hybrid_zmoe(tmp_path / "moe_det.zmoe")
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    try:
        cuda_triton_moe.set_moe_deterministic_fp32(True)
        assert cuda_triton_moe._MOE_DETERMINISTIC_FP32 is True
        for dev in devs:
            for mix_ratio in (1.0, 0.25):
                model = HybridMoEModel.from_zmoe(slab, backend="torch", device=dev, mix_hbm_hot_ratio=mix_ratio)
                moe = model.blocks[0].moe
                assert moe.cuda_runner is not None and moe.cuda_bank is not None
                torch.manual_seed(77)
                x = torch.randn((8, moe.hidden_dim), device=dev, dtype=model._torch_dtype)
                ids, sc = moe.router(x)
                y_m1 = [
                    moe.cuda_runner.forward(x[i : i + 1], ids[i : i + 1], sc[i : i + 1], moe.cuda_bank)[0]
                    for i in range(8)
                ]
                for m in (2, 4, 5, 8):
                    y_bm = moe.cuda_runner.forward(x[:m], ids[:m], sc[:m], moe.cuda_bank)
                    y_ref = torch.stack(y_m1[:m], dim=0)
                    assert float((y_bm.float() - y_ref.float()).abs().max().item()) == 0.0
    finally:
        cuda_triton_moe.set_moe_deterministic_fp32(False)
        assert cuda_triton_moe._MOE_DETERMINISTIC_FP32 is False


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_model_set_deterministic_toggles_all_subsystems_and_restores_defaults(tmp_path: Path) -> None:
    import torch

    slab = _build_synthetic_4stream_hybrid_zmoe(tmp_path / "toggle_det.zmoe")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device=dev, mix_hbm_hot_ratio=0.25)

    for blk in model.blocks:
        if isinstance(blk.mixer, GatedDeltaNetMixer):
            blk.mixer.enable_static_spec_ring(12)
        elif isinstance(blk.mixer, StandardGQAMixer):
            blk.mixer.enable_static_kv(256)

    try:
        model.set_deterministic(True)
        assert cuda_dense_int4._DENSE_DETERMINISTIC_FP32 is True
        assert cuda_triton_moe._MOE_DETERMINISTIC_FP32 is True
        for blk in model.blocks:
            assert blk.moe.cuda_runner is not None and blk.moe.cuda_runner.deterministic is True
            if isinstance(blk.mixer, GatedDeltaNetMixer):
                assert blk.mixer.use_tree_wy is False
                assert blk.mixer._cg_ring_state is not None
                assert blk.mixer._cg_wy_u is None
            if isinstance(blk.mixer, StandardGQAMixer):
                assert blk.mixer.force_single_split is True

        # Verify 4-stream HC `read` & `apply_and_read_next` 0.0 row-wise drift
        gr0 = model.blocks[0].attn_gr
        gr1 = model.blocks[0].mlp_gr
        assert gr0 is not None and gr1 is not None
        torch.manual_seed(314)
        h4 = torch.randn((5, 4, model.hidden_dim), device=dev, dtype=model._torch_dtype)
        b_out = torch.randn((5, model.hidden_dim), device=dev, dtype=model._torch_dtype)
        mix_b, inj_b = gr0.read(h4)
        for i in range(5):
            mix_i, inj_i = gr0.read(h4[i : i + 1])
            assert float((mix_b[i].float() - mix_i[0].float()).abs().max().item()) == 0.0
            assert inj_b is not None and inj_i is not None
            assert float((inj_b[i].float() - inj_i[0].float()).abs().max().item()) == 0.0
        hn_b, nm_b, ni_b = gr0.apply_and_read_next(h4, b_out, inj_b, gr1)
        for i in range(5):
            assert inj_b is not None
            hn_i, nm_i, ni_i = gr0.apply_and_read_next(h4[i : i + 1], b_out[i : i + 1], inj_b[i : i + 1], gr1)
            assert float((hn_b[i].float() - hn_i[0].float()).abs().max().item()) == 0.0
            assert float((nm_b[i].float() - nm_i[0].float()).abs().max().item()) == 0.0
            assert ni_b is not None and ni_i is not None
            assert float((ni_b[i].float() - ni_i[0].float()).abs().max().item()) == 0.0

        # Verify QSA row-wise invariance BOTH inside and beyond sparse_budget (32)
        qsa = next(b.mixer for b in model.blocks if isinstance(b.mixer, QwenSparseAttentionMixer))
        qsa.reset_state()
        x_seq = torch.randn((44, model.hidden_dim), device=dev, dtype=model._torch_dtype)
        _ = qsa.forward(x_seq[:36])  # > sparse_budget=32
        snap = qsa.export_state()
        qsa.begin_speculative()
        out_m5 = qsa.forward(x_seq[36:41])
        qsa.import_state(snap)
        out_m1 = torch.cat([qsa.forward(x_seq[36 + i : 36 + i + 1]) for i in range(5)], dim=0)
        assert float((out_m5.float() - out_m1.float()).abs().max().item()) == 0.0

        # Verify clean restore on set_deterministic(False)
        model.set_deterministic(False)
        assert cuda_dense_int4._DENSE_DETERMINISTIC_FP32 is False
        assert cuda_triton_moe._MOE_DETERMINISTIC_FP32 is False
        for blk in model.blocks:
            assert blk.moe.cuda_runner is not None and blk.moe.cuda_runner.deterministic is False
            if isinstance(blk.mixer, GatedDeltaNetMixer):
                assert blk.mixer.use_tree_wy is True
                assert blk.mixer._cg_wy_u is not None
            if isinstance(blk.mixer, StandardGQAMixer):
                assert blk.mixer.force_single_split is False
    finally:
        model.set_deterministic(False)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_cuda_deterministic_greedy_parity_5_of_5(tmp_path: Path) -> None:
    import torch

    slab = _build_synthetic_4stream_hybrid_zmoe(tmp_path / "parity5_det.zmoe")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device=dev, mix_hbm_hot_ratio=0.25)
    try:
        model.set_deterministic(True)
        if dev == "cuda":
            assert model.enable_cuda_graph_decode(max_seq_len=512, max_spec_m=12) is True

        # 1. Exact 0.0 ULP logit parity across M=1 vs M=5 linear AND branching SpecTreePlan
        prompt = [3, 11, 17, 29, 41, 53]
        model.reset_cache()
        _ = model.forward(prompt)
        snap = model.export_prefix_state()

        # Branching 5-node tree: root=0(7), branch A=[1(13)->3(19)], branch B=[2(23)->4(31)]
        tree = compile_tree_metadata(
            tokens=[7, 13, 23, 19, 31],
            parent_idx=[-1, 0, 0, 1, 2],
        )
        branch_nodes = [0, 2, 4]
        model.import_prefix_state(snap)
        model.begin_speculative(save_base_state=True)
        lg_tree_raw, _ = model.forward_with_hidden(tree.tokens, tree_plan=tree)
        lg_tree = lg_tree_raw.clone()
        model.commit_speculative_tree(branch_nodes, tree.num_nodes)
        lg_after_tree = model.forward([99]).clone()

        model.import_prefix_state(snap)
        lg_seq_branch = [model.forward([tree.tokens[idx]])[0].clone() for idx in branch_nodes]
        lg_after_seq = model.forward([99]).clone()

        for step_k, node_idx in enumerate(branch_nodes):
            diff = float((lg_tree[node_idx].float() - lg_seq_branch[step_k].float()).abs().max().item())
            assert diff == 0.0, f"Branch node {node_idx} logit drift={diff}"
        assert float((lg_after_tree[0].float() - lg_after_seq[0].float()).abs().max().item()) == 0.0

        # 2. End-to-end 5/5 prompts greedy token parity (Spec vs 1-tok)
        prompts_5 = [
            [4, 8, 15, 16, 23, 42],
            [10, 20, 30, 10, 20, 30, 40],  # exercises Suffix Automaton hits
            [5, 19, 37, 61, 89, 101, 127, 149],
            [12, 44, 77, 12, 44, 91, 103],
            [31, 62, 93, 124, 155, 13, 27, 54, 108],
        ]
        eng_1tok = MoESpecEngine(model, max_draft_tokens=0, tree_mode="off")
        ref_seqs = [
            eng_1tok.generate(p, max_new_tokens=16, temperature=0.0, use_radix_cache=False).output_tokens
            for p in prompts_5
        ]

        def _adversarial_drafter(_hidden: Any, _cur_tok: int, seq: list[int], k: int) -> list[int]:
            # Mixes occasional exact matches with mismatches to exercise partial acceptances & rollbacks
            base = seq[-1]
            return [((base * 17 + j * 31) % (model.vocab_size - 4)) + 3 for j in range(k)]

        eng_spec = MoESpecEngine(
            model,
            max_draft_tokens=5,
            max_mtp_draft_tokens=5,
            external_drafter=_adversarial_drafter,
            tree_mode="auto",
        )
        matched = 0
        for p, ref_toks in zip(prompts_5, ref_seqs, strict=True):
            got_toks = eng_spec.generate(p, max_new_tokens=16, temperature=0.0, use_radix_cache=False).output_tokens
            if got_toks == ref_toks:
                matched += 1
        assert matched == 5, f"Expected 5/5 greedy parity under set_deterministic(True), got {matched}/5"
    finally:
        model.set_deterministic(False)


def test_cuda_triton_dispatch_routes_det_to_fp32_scalar_and_single_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CUDA Triton dispatch branches route deterministic mode away from BF16 tl.dot / MonoMoE / multi-split."""
    import inspect

    from zeromoe.kernels import cuda_decode_attn

    src_dense = inspect.getsource(cuda_dense_int4.triton_int4_g64_matmul)
    assert "_dense_int4_g64_gemv_det_fp32_kernel" in src_dense
    # Inside `if _DENSE_DETERMINISTIC_FP32`, `_dense_int4_g64_gemv_mb_kernel` must NEVER be called!
    det_block = src_dense.split("if _DENSE_DETERMINISTIC_FP32")[1].split("if m_tok == 1:")[0]
    assert "_dense_int4_g64_gemv_mb_kernel" not in det_block
    assert "_dense_int4_g64_gemv_det_fp32_kernel" in det_block

    src_moe = inspect.getsource(cuda_triton_moe.CudaTwoStreamMoERunner.forward)
    assert "_MOE_DETERMINISTIC_FP32" in src_moe
    bad_branch = "if deterministic and can_monomoe and force_per_slot is None:\n            use_per_slot = False"
    assert bad_branch not in src_moe

    sig_attn = inspect.signature(cuda_decode_attn.triton_gqa_decode_attention)
    assert "num_splits" in sig_attn.parameters


def test_gpu_kernel_ci_script_cpu_self_test() -> None:
    script = REPO_ROOT / "scripts" / "run_gpu_kernel_ci.py"
    assert script.is_file(), f"Missing {script}"
    env = {
        **dict(__import__("os").environ),
        "PYTHONPATH": str(REPO_ROOT / "python"),
    }
    proc = subprocess.run(
        [sys.executable, str(script), "--cpu-self-test", "--strict-parity"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"run_gpu_kernel_ci.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "5/5" in proc.stdout
    assert "ALL GPU/CPU KERNEL CI CHECKS PASSED" in proc.stdout
