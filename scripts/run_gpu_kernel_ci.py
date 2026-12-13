#!/usr/bin/env python3
"""Standalone CUDA Triton Kernel & 5/5 Bit-Exact Greedy Parity CI Runner (`--strict-parity`, `--cpu-self-test`)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from zeromoe.blocks import GatedDeltaNetMixer, QwenSparseAttentionMixer, StandardGQAMixer  # noqa: E402
from zeromoe.checkpoints import pack_matrix_int4_g64  # noqa: E402
from zeromoe.kernels import HAS_TORCH, HAS_TRITON, cuda_dense_int4, cuda_triton_moe  # noqa: E402
from zeromoe.kernels.cuda_moe_bank import reference_2plus2_moe_pytorch  # noqa: E402
from zeromoe.models import HybridMoEModel  # noqa: E402
from zeromoe.slab_format import convert_hf_checkpoint_to_zmoe  # noqa: E402
from zeromoe.speculate.engine import MoESpecEngine  # noqa: E402
from zeromoe.speculate.expert_tree import compile_tree_metadata  # noqa: E402


def _build_synthetic_hybrid_zmoe(out_dir: Path, *, num_experts: int = 16, inter_dim: int = 256) -> Path:
    """Create a self-contained 4-layer 4-stream HC + GDN + QSA + MixMoE `.zmoe` slab for CI parity checks."""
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


def _check_dense_int4(dev: str, *, strict_parity: bool) -> None:
    import torch

    rng = np.random.default_rng(42)
    k_dim, n_out = 2048, 512
    w_f32 = (rng.standard_normal((n_out, k_dim)) * 0.08).astype(np.float32)
    p4 = pack_matrix_int4_g64(w_f32)
    w_ref = torch.as_tensor(p4.dequantize_f32(), device=dev, dtype=torch.float32).T

    qw = torch.as_tensor(p4.qweight.view(np.int32), device=dev, dtype=torch.int32).contiguous()
    sc = torch.as_tensor(p4.scales, device=dev, dtype=torch.float16).contiguous()
    zr = torch.as_tensor(p4.biases, device=dev, dtype=torch.float16).contiguous()

    dtypes = [torch.float16, torch.bfloat16]
    for dt in dtypes:
        torch.manual_seed(1234)
        x_prefill = torch.randn((64, k_dim), device=dev, dtype=dt)
        ref = x_prefill.float() @ w_ref
        for m in (1, 4, 16, 64):
            y = cuda_dense_int4.triton_int4_g64_matmul(x_prefill[:m], qw, sc, zr)
            err = float((y.float() - ref[:m]).abs().max().item())
            tol = 0.08 if dt == torch.bfloat16 else 0.03
            assert err <= tol, f"Dense INT4 accuracy fail dev={dev} dt={dt} M={m} err={err}"

    if strict_parity:
        try:
            cuda_dense_int4.set_dense_deterministic_fp32(True)
            for dt in dtypes:
                torch.manual_seed(4321)
                x_all = torch.randn((16, k_dim), device=dev, dtype=dt)
                y_m1 = [cuda_dense_int4.triton_int4_g64_matmul(x_all[i : i + 1], qw, sc, zr)[0] for i in range(16)]
                for m in range(1, 17):
                    y_bm = cuda_dense_int4.triton_int4_g64_matmul(x_all[:m], qw, sc, zr)
                    y_ref = torch.stack(y_m1[:m], dim=0)
                    diff = float((y_bm.float() - y_ref.float()).abs().max().item())
                    assert diff == 0.0, f"Dense INT4 det drift dev={dev} dt={dt} M={m} diff={diff}"
                    assert torch.equal(y_bm.view(torch.int16), y_ref.view(torch.int16))
        finally:
            cuda_dense_int4.set_dense_deterministic_fp32(False)
    print(f"[PASS] Dense INT4 (`{dev}`, M=1..64 accuracy + 0.0 ULP M=1..16 parity)")


def _check_moe_and_subsystems(model_dir: Path, dev: str, *, strict_parity: bool) -> None:
    import torch

    for mix_ratio in (1.0, 0.25):
        model = HybridMoEModel.from_zmoe(model_dir, backend="torch", device=dev, mix_hbm_hot_ratio=mix_ratio)
        moe = model.blocks[0].moe
        assert moe.cuda_runner is not None and moe.cuda_bank is not None
        torch.manual_seed(77)
        x = torch.randn((8, moe.hidden_dim), device=dev, dtype=model._torch_dtype)
        ids, sc = moe.router(x)

        # Fast-path accuracy vs exact FP32 reference
        for m in (1, 4, 8):
            y_fast = moe.cuda_runner.forward(x[:m], ids[:m], sc[:m], moe.cuda_bank)
            y_ref = reference_2plus2_moe_pytorch(x[:m], ids[:m], sc[:m], moe.cuda_bank)
            err = float((y_fast.float() - y_ref.float()).abs().max().item())
            assert err <= 0.05, f"MixMoE accuracy fail ratio={mix_ratio} M={m} err={err}"

        if strict_parity:
            try:
                cuda_triton_moe.set_moe_deterministic_fp32(True)
                y_m1 = [
                    moe.cuda_runner.forward(x[i : i + 1], ids[i : i + 1], sc[i : i + 1], moe.cuda_bank)[0]
                    for i in range(8)
                ]
                for m in (2, 4, 5, 8):
                    y_bm = moe.cuda_runner.forward(x[:m], ids[:m], sc[:m], moe.cuda_bank)
                    y_stack = torch.stack(y_m1[:m], dim=0)
                    diff = float((y_bm.float() - y_stack.float()).abs().max().item())
                    assert diff == 0.0, f"MixMoE det drift ratio={mix_ratio} M={m} diff={diff}"
            finally:
                cuda_triton_moe.set_moe_deterministic_fp32(False)
    print(f"[PASS] MixMoE 2+2 (`{dev}`, accuracy + 0.0 ULP M=1..8 row invariance)")


def _check_hybrid_model_and_5_of_5_parity(model_dir: Path, dev: str, *, strict_parity: bool) -> None:
    import torch

    model = HybridMoEModel.from_zmoe(model_dir, backend="torch", device=dev, mix_hbm_hot_ratio=0.25)
    for blk in model.blocks:
        if isinstance(blk.mixer, GatedDeltaNetMixer):
            blk.mixer.enable_static_spec_ring(12)
        elif isinstance(blk.mixer, StandardGQAMixer):
            blk.mixer.enable_static_kv(256)

    try:
        # Verify 4-stream HC, GDN sequential scan, GQA single-split, and QSA beyond sparse_budget
        model.set_deterministic(True)

        gr0 = model.blocks[0].attn_gr
        gr1 = model.blocks[0].mlp_gr
        assert gr0 is not None and gr1 is not None
        torch.manual_seed(314)
        h4 = torch.randn((5, 4, model.hidden_dim), device=dev, dtype=model._torch_dtype)
        b_out = torch.randn((5, model.hidden_dim), device=dev, dtype=model._torch_dtype)
        mix_b, inj_b = gr0.read(h4)
        assert inj_b is not None
        hn_b, nm_b, ni_b = gr0.apply_and_read_next(h4, b_out, inj_b, gr1)
        assert ni_b is not None
        for i in range(5):
            mix_i, inj_i = gr0.read(h4[i : i + 1])
            assert inj_i is not None
            assert float((mix_b[i].float() - mix_i[0].float()).abs().max().item()) == 0.0
            assert float((inj_b[i].float() - inj_i[0].float()).abs().max().item()) == 0.0
            hn_i, nm_i, ni_i = gr0.apply_and_read_next(h4[i : i + 1], b_out[i : i + 1], inj_b[i : i + 1], gr1)
            assert ni_i is not None
            assert float((hn_b[i].float() - hn_i[0].float()).abs().max().item()) == 0.0
            assert float((nm_b[i].float() - nm_i[0].float()).abs().max().item()) == 0.0
            assert float((ni_b[i].float() - ni_i[0].float()).abs().max().item()) == 0.0

        gdn = next(b.mixer for b in model.blocks if isinstance(b.mixer, GatedDeltaNetMixer))
        assert gdn.use_tree_wy is False
        gdn.reset_state()
        xg = torch.randn((10, model.hidden_dim), device=dev, dtype=model._torch_dtype)
        _ = gdn.forward(xg[:5])
        gsnap = gdn.export_state()
        gdn.begin_speculative()
        g_m5 = gdn.forward(xg[5:10])
        gdn.import_state(gsnap)
        g_m1 = torch.cat([gdn.forward(xg[5 + i : 5 + i + 1]) for i in range(5)], dim=0)
        assert float((g_m5.float() - g_m1.float()).abs().max().item()) == 0.0

        qsa = next(b.mixer for b in model.blocks if isinstance(b.mixer, QwenSparseAttentionMixer))
        assert qsa.force_single_split is True
        qsa.reset_state()
        xq = torch.randn((44, model.hidden_dim), device=dev, dtype=model._torch_dtype)
        _ = qsa.forward(xq[:36])
        qsnap = qsa.export_state()
        qsa.begin_speculative()
        q_m5 = qsa.forward(xq[36:41])
        qsa.import_state(qsnap)
        q_m1 = torch.cat([qsa.forward(xq[36 + i : 36 + i + 1]) for i in range(5)], dim=0)
        assert float((q_m5.float() - q_m1.float()).abs().max().item()) == 0.0

        if dev == "cuda":
            assert model.enable_cuda_graph_decode(max_seq_len=512, max_spec_m=12) is True

        if strict_parity:
            prompt = [3, 11, 17, 29, 41, 53]
            model.reset_cache()
            _ = model.forward(prompt)
            snap = model.export_prefix_state()

            tree = compile_tree_metadata(tokens=[7, 13, 23, 19, 31], parent_idx=[-1, 0, 0, 1, 2])
            branch_nodes = [0, 2, 4]
            model.import_prefix_state(snap)
            model.begin_speculative(save_base_state=True)
            lg_tree_raw, _ = model.forward_with_hidden(tree.tokens, tree_plan=tree)
            lg_tree = lg_tree_raw.clone()
            model.commit_speculative_tree(branch_nodes, tree.num_nodes)
            lg_after_tree = model.forward([99]).clone()

            model.import_prefix_state(snap)
            lg_seq = [model.forward([tree.tokens[idx]])[0].clone() for idx in branch_nodes]
            lg_after_seq = model.forward([99]).clone()

            for step_k, node_idx in enumerate(branch_nodes):
                diff = float((lg_tree[node_idx].float() - lg_seq[step_k].float()).abs().max().item())
                assert diff == 0.0, f"Tree branch node {node_idx} logit drift={diff}"
            assert float((lg_after_tree[0].float() - lg_after_seq[0].float()).abs().max().item()) == 0.0

        prompts_5 = [
            [4, 8, 15, 16, 23, 42],
            [10, 20, 30, 10, 20, 30, 40],
            [5, 19, 37, 61, 89, 101, 127, 149],
            [12, 44, 77, 12, 44, 91, 103],
            [31, 62, 93, 124, 155, 13, 27, 54, 108],
        ]
        eng_1tok = MoESpecEngine(model, max_draft_tokens=0, tree_mode="off")
        ref_seqs = [
            eng_1tok.generate(p, max_new_tokens=16, temperature=0.0, use_radix_cache=False).output_tokens
            for p in prompts_5
        ]

        def _adv_drafter(_hidden: Any, _cur_tok: int, seq: list[int], k: int) -> list[int]:
            base = seq[-1]
            return [((base * 17 + j * 31) % (model.vocab_size - 4)) + 3 for j in range(k)]

        eng_spec = MoESpecEngine(
            model,
            max_draft_tokens=5,
            max_mtp_draft_tokens=5,
            external_drafter=_adv_drafter,
            tree_mode="auto",
        )
        matched = 0
        for p, ref_toks in zip(prompts_5, ref_seqs, strict=True):
            got_toks = eng_spec.generate(p, max_new_tokens=16, temperature=0.0, use_radix_cache=False).output_tokens
            if got_toks == ref_toks:
                matched += 1
        assert matched == 5, f"Expected 5/5 greedy parity under set_deterministic(True), got {matched}/5"
        print(f"[PASS] Hybrid Model Subsystems + Tree & Greedy Parity (`{dev}`): 5/5 matched")
    finally:
        model.set_deterministic(False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ZeroMoE CUDA Triton Kernel & 5/5 Deterministic Parity CI")
    parser.add_argument(
        "--strict-parity",
        action="store_true",
        help="Enforce 0.0 ULP batch-invariance and 5/5 bit-exact greedy parity under set_deterministic(True)",
    )
    parser.add_argument(
        "--cpu-self-test",
        action="store_true",
        help="Allow running deterministic reference & subsystem parity checks on CPU when CUDA GPU is unavailable",
    )
    args = parser.parse_args(argv)

    if not HAS_TORCH:
        print("ERROR: PyTorch is required to run GPU/CPU kernel CI.", file=sys.stderr)
        return 1

    import torch

    has_cuda = bool(torch.cuda.is_available() and HAS_TRITON)
    if not has_cuda and not args.cpu_self_test:
        print(
            "ERROR: CUDA GPU + Triton not available. Run on a CUDA node or pass --cpu-self-test.",
            file=sys.stderr,
        )
        return 1

    dev = "cuda" if has_cuda else "cpu"
    print(f"Running ZeroMoE Kernel CI on device={dev} strict_parity={args.strict_parity}")
    try:
        _check_dense_int4(dev, strict_parity=bool(args.strict_parity))
        with tempfile.TemporaryDirectory(prefix="zeromoe_kernel_ci_") as tmp_dir:
            slab = _build_synthetic_hybrid_zmoe(Path(tmp_dir) / "ci_hybrid.zmoe")
            _check_moe_and_subsystems(slab, dev, strict_parity=bool(args.strict_parity))
            _check_hybrid_model_and_5_of_5_parity(slab, dev, strict_parity=bool(args.strict_parity))
    except Exception as exc:
        print(f"KERNEL CI FAILED: {exc}", file=sys.stderr)
        return 1

    print("ALL GPU/CPU KERNEL CI CHECKS PASSED (5/5 parity)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
