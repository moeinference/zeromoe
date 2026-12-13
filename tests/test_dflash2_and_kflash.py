"""TDD unit & integration tests for Milestone 2 Tasks 9 & 10:
- Task 9: Native `DFlash 2` Block-Diffusion Engine (`DFlash2DraftModel`, `GroupedDynamicCausalConv`,
  `DFlash2CandidateSelector`, zero-copy target `embed_tokens`/`lm_head` sharing, static CUDA & MLX ring KV,
  rollback invariance `Review Focus #4`, and `model_hub.py` companion auto-resolution).
- Task 10: Single-CTA 32-Thread GPU `KFlash x ExpertTree` Builder & 16-Cycle Online Logistic Calibration
  with 32-cycle lock-out recovery and zero-`.item()` device metadata packing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from zeromoe.checkpoints.dflash_loader import pack_dflash_checkpoint_to_zmoe
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.kernels.cuda_kflash_tree import (
    GpuKFlashExpertTreeBuilder,
    KFlashLogisticCalibrator,
    pack_expert_ids_to_bitmask_words,
)
from zeromoe.model_hub import MODEL_ALIASES, ensure_model_ready
from zeromoe.speculate.dflash_runner import (
    DFlash2CandidateSelector,
    DFlashRunner,
    GroupedDynamicCausalConv,
)
from zeromoe.speculate.engine import MoESpecEngine
from zeromoe.speculate.expert_tree import KFlashExpertTreeBuilder, Layer0ExpertOracle, compile_tree_metadata


def _write_synthetic_dflash2_hf_dir(
    dst: Path,
    *,
    num_layers: int = 5,
    hidden_size: int = 128,
    intermediate_size: int = 384,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 512,
    block_size: int = 8,
    target_layer_ids: list[int] | None = None,
    mask_token_id: int = 500,
    conv_kernel_size: int = 2,
    conv_group_size: int = 16,
    selector_rank: int = 32,
    selector_top_k: int = 16,
    sliding_window: int = 64,
    seed: int = 202612,
    include_redundant_embed: bool = False,
) -> dict[str, np.ndarray]:
    """Create a synthetic `DFlash2DraftModel` HF directory matching `incoai/Qwen4-35B-A3B-DFlash2` schema."""
    dst.mkdir(parents=True, exist_ok=True)
    t_lids = [0, 1] if target_layer_ids is None else list(target_layer_ids)
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen4_dflash2",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "sliding_window": sliding_window,
        "vocab_size": vocab_size,
        "layer_types": ["sliding_attention"] * num_layers,
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": t_lids,
            "mask_token_id": mask_token_id,
            "conv_kernel_size": conv_kernel_size,
            "conv_group_size": conv_group_size,
            "selector_rank": selector_rank,
            "selector_top_k": selector_top_k,
        },
    }
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rng = np.random.default_rng(seed)
    n_groups = hidden_size // conv_group_size
    conv_proj_out = 2 * conv_kernel_size * n_groups

    tensors: dict[str, np.ndarray] = {
        "fc.weight": (rng.standard_normal((hidden_size, len(t_lids) * hidden_size)) * 0.04).astype(np.float32),
        "hidden_norm.weight": (1.0 + 0.05 * rng.standard_normal((hidden_size,))).astype(np.float32),
        "norm.weight": (1.0 + 0.05 * rng.standard_normal((hidden_size,))).astype(np.float32),
        "candidate_selector.hidden_projection.weight": (
            rng.standard_normal((selector_rank, hidden_size)) * 0.08
        ).astype(np.float32),
        "candidate_selector.predecessor_codebook": (
            rng.standard_normal((vocab_size, selector_rank)) * 0.15
        ).astype(np.float32),
        "candidate_selector.successor_codebook": (
            rng.standard_normal((vocab_size, selector_rank)) * 0.15
        ).astype(np.float32),
    }
    if include_redundant_embed:
        # Must be stripped by loader so drafter shares target model's embed_tokens / lm_head zero-copy
        tensors["model.embed_tokens.weight"] = rng.standard_normal((vocab_size, hidden_size)).astype(np.float32)
        tensors["lm_head.weight"] = rng.standard_normal((vocab_size, hidden_size)).astype(np.float32)

    for idx in range(num_layers):
        p = f"layers.{idx}"
        tensors[f"{p}.input_layernorm.weight"] = np.ones((hidden_size,), dtype=np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = np.ones((hidden_size,), dtype=np.float32)
        tensors[f"{p}.self_attn.q_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
        tensors[f"{p}.self_attn.k_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = (
            rng.standard_normal((num_q_heads * head_dim, hidden_size)) * 0.04
        ).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = (
            rng.standard_normal((num_kv_heads * head_dim, hidden_size)) * 0.04
        ).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = (
            rng.standard_normal((num_kv_heads * head_dim, hidden_size)) * 0.04
        ).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = (
            rng.standard_normal((hidden_size, num_q_heads * head_dim)) * 0.04
        ).astype(np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = (
            rng.standard_normal((intermediate_size, hidden_size)) * 0.04
        ).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = (
            rng.standard_normal((intermediate_size, hidden_size)) * 0.04
        ).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = (
            rng.standard_normal((hidden_size, intermediate_size)) * 0.04
        ).astype(np.float32)

        for cname in ("attention_conv", "mlp_conv"):
            bk = (rng.standard_normal((2, conv_kernel_size, hidden_size)) * 0.12).astype(np.float32)
            bk[:, 0, :] += 1.0
            tensors[f"{p}.{cname}.base_kernel"] = bk
            tensors[f"{p}.{cname}.kernel_projection.weight"] = (
                rng.standard_normal((conv_proj_out, hidden_size)) * 0.08
            ).astype(np.float32)

    save_file(tensors, str(dst / "model.safetensors"))
    return tensors


class _SharedTargetMockModel:
    """Mock `HybridMoEModel` verifying zero-copy `lookup_token_embeddings` and `lm_head_wt` sharing."""

    def __init__(self, backend: str, vocab_size: int = 512, hidden_size: int = 128, seed: int = 77) -> None:
        self.backend = backend
        self.device = "cpu"
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_size
        self._token_history: list[int] = []
        rng = np.random.default_rng(seed)
        emb_np = (rng.standard_normal((vocab_size, hidden_size)) * 0.06).astype(np.float32)
        head_np = (rng.standard_normal((hidden_size, vocab_size)) * 0.06).astype(np.float32)
        if backend == "mlx":
            import mlx.core as mx

            self.embed_w: Any = mx.array(emb_np.astype(np.float16))
            self.lm_head_wt: Any = mx.array(head_np.astype(np.float16))
        else:
            import torch

            self._torch_dtype = torch.float32
            self.embed_w = torch.as_tensor(emb_np, dtype=torch.float32)
            self.lm_head_wt = torch.as_tensor(head_np, dtype=torch.float32)

    def lookup_token_embeddings(self, ids_list: list[int]) -> Any:
        if self.backend == "mlx":
            import mlx.core as mx

            return self.embed_w[mx.array(ids_list, dtype=mx.int32)]
        import torch

        return self.embed_w.index_select(0, torch.tensor(ids_list, dtype=torch.int64))

    def embed_tokens(self, ids_list: list[int]) -> Any:
        self._token_history.extend(int(t) for t in ids_list)
        return self.lookup_token_embeddings(ids_list)

    def project_logits(self, hidden: Any, *, subset_wt: Any = None, already_normed: bool = False) -> Any:
        wt = self.lm_head_wt if subset_wt is None else subset_wt
        return hidden @ wt


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
    ],
)
def test_dflash2_checkpoint_loader_exact_incoai_qwen4_schema_and_zero_copy_embed_sharing(
    tmp_path: Path, backend: str
) -> None:
    hf_dir = tmp_path / "hf_qwen4_dflash2"
    _write_synthetic_dflash2_hf_dir(
        hf_dir,
        num_layers=5,
        hidden_size=128,
        intermediate_size=384,
        vocab_size=512,
        block_size=8,
        target_layer_ids=[19, 23, 27, 31, 35],
        mask_token_id=500,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=16,
        sliding_window=2048,
        include_redundant_embed=True,
    )
    slab = tmp_path / f"qwen4_dflash2_{backend}.zmoe"
    meta = pack_dflash_checkpoint_to_zmoe(hf_dir, slab, quantize_int4=True, delete_hf_cache=False)

    assert meta["is_dflash2"] is True
    assert "DFlash2DraftModel" in meta["architectures"]
    assert meta["block_size"] == 8
    assert meta["target_layer_ids"] == [19, 23, 27, 31, 35]
    assert meta["conv_kernel_size"] == 2
    assert meta["conv_group_size"] == 16
    assert meta["selector_rank"] == 32
    assert meta["selector_top_k"] == 16
    assert meta["sliding_window"] == 2048

    with safe_open(str(slab / "dflash.safetensors"), framework="numpy") as sf:
        st_keys = set(sf.keys())
    # Must NEVER duplicate embed_tokens or lm_head in dflash.safetensors!
    assert not any("embed_tokens" in k or "lm_head" in k for k in st_keys)
    assert "layers.0.attention_conv.base_kernel" in st_keys
    assert "layers.4.mlp_conv.base_kernel" in st_keys
    assert "candidate_selector.predecessor_codebook" in st_keys
    assert "candidate_selector.successor_codebook" in st_keys

    target = _SharedTargetMockModel(backend=backend, vocab_size=512, hidden_size=128)
    runner = DFlashRunner.try_load(target, slab, fr_vocab_size=512)
    assert runner is not None
    assert runner.cfg.is_dflash2 is True
    assert runner.candidate_selector is not None
    assert not hasattr(runner, "embed_w")
    # FRVocabHead shares target.lm_head_wt zero-copy when fr_vocab_size >= vocab_size
    assert runner.fr_head._subset_wt is target.lm_head_wt

    # Drafting must use `lookup_token_embeddings` without mutating target._token_history
    if backend == "mlx":
        import mlx.core as mx

        caps = [mx.zeros((3, 128), dtype=mx.float16) for _ in range(5)]
    else:
        import torch

        caps = [torch.zeros((3, 128), dtype=torch.float32) for _ in range(5)]
    runner.ingest_target_features(caps)
    toks, probs = runner.draft_block(anchor_token=7)
    assert len(toks) == 7  # block_size=8 -> 7 proposals
    assert len(probs) == 7
    assert target._token_history == []


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
    ],
)
def test_grouped_dynamic_causal_conv_exact_math_and_2048_dim_broadcast(backend: str) -> None:
    """Verify `2048 // 16 = 128` groups -> `512` projection broadcast + `base_kernel [2, 2, 2048]` causal taps."""
    rng = np.random.default_rng(19)
    b_len, h_dim, k_sz, g_sz = 8, 2048, 2, 16
    n_groups = h_dim // g_sz
    assert n_groups == 128
    base_kernel = (rng.standard_normal((2, k_sz, h_dim)) * 0.1).astype(np.float32)
    base_kernel[:, 0, :] += 1.0
    proj_w = (rng.standard_normal((2 * k_sz * n_groups, h_dim)) * 0.05).astype(np.float32)
    assert proj_w.shape == (512, 2048)

    conv = GroupedDynamicCausalConv(
        base_kernel=base_kernel,
        proj_raw={"conv.kernel_projection.weight": proj_w},
        proj_stem="conv.kernel_projection",
        hidden_size=h_dim,
        kernel_size=k_sz,
        group_size=g_sz,
        backend=backend,
        device="cpu" if backend == "torch" else None,
    )

    x_np = (rng.standard_normal((b_len, h_dim)) * 0.25).astype(np.float32)
    sub_np = (rng.standard_normal((b_len, h_dim)) * 0.25).astype(np.float32)

    # Pure-NumPy exact mathematical reference
    delta_g = (x_np @ proj_w.T).reshape(b_len, 2, k_sz, n_groups)
    delta_full = np.repeat(delta_g, g_sz, axis=-1)  # [B, 2, 2, 2048]
    k_prep = base_kernel[0][None, :, :] + delta_full[:, 0, :, :]
    k_fin = base_kernel[1][None, :, :] + delta_full[:, 1, :, :]
    x_prev = np.vstack([np.zeros((1, h_dim), dtype=np.float32), x_np[:-1]])
    sub_prev = np.vstack([np.zeros((1, h_dim), dtype=np.float32), sub_np[:-1]])
    ref_prep = k_prep[:, 0, :] * x_np + k_prep[:, 1, :] * x_prev
    ref_fin = k_fin[:, 0, :] * sub_np + k_fin[:, 1, :] * sub_prev

    if backend == "mlx":
        import mlx.core as mx

        x_dev = mx.array(x_np)
        sub_dev = mx.array(sub_np)
        got_prep, fin_state = conv.prepare(x_dev)
        got_fin = conv.finish(sub_dev, fin_state)
        mx.eval(got_prep, got_fin)
        got_prep_np = np.asarray(got_prep, dtype=np.float32)
        got_fin_np = np.asarray(got_fin, dtype=np.float32)
    else:
        import torch

        x_dev = torch.as_tensor(x_np, dtype=torch.float32)
        sub_dev = torch.as_tensor(sub_np, dtype=torch.float32)
        got_prep, fin_state = conv.prepare(x_dev)
        got_fin = conv.finish(sub_dev, fin_state)
        got_prep_np = got_prep.detach().cpu().numpy()
        got_fin_np = got_fin.detach().cpu().numpy()

    np.testing.assert_allclose(got_prep_np, ref_prep, rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(got_fin_np, ref_fin, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
    ],
)
def test_dflash2_candidate_selector_viterbi_rescues_coherent_bigram_without_full_softmax(backend: str) -> None:
    """Rank-256 Viterbi beam selection picks coherent multi-token trajectory over incoherent unary top-1."""
    vocab_size, h_dim, rank, top_k = 256, 64, 256, 16
    pred_cb = np.zeros((vocab_size, rank), dtype=np.float32)
    succ_cb = np.zeros((vocab_size, rank), dtype=np.float32)
    hid_w = np.zeros((rank, h_dim), dtype=np.float32)
    hid_w[0, 0] = 1.0  # Gate channel 0 reads hidden_states[:, 0]

    # Anchor = 5 -> coherent path is 5 -> 21 -> 42 -> 84; incoherent unary top-1 is 10 -> 20 -> 30
    pred_cb[5, 0] = 2.0
    succ_cb[21, 0] = 2.0
    pred_cb[21, 0] = 2.5
    succ_cb[42, 0] = 2.5
    pred_cb[42, 0] = 2.5
    succ_cb[84, 0] = 2.5

    selector = DFlash2CandidateSelector(
        raw={
            "candidate_selector.hidden_projection.weight": hid_w,
            "candidate_selector.predecessor_codebook": pred_cb,
            "candidate_selector.successor_codebook": succ_cb,
        },
        rank=rank,
        top_k=top_k,
        backend=backend,
        device="cpu" if backend == "torch" else None,
    )

    h_np = np.ones((3, h_dim), dtype=np.float32)
    unary_np = np.full((3, vocab_size), -5.0, dtype=np.float32)
    # Unary slightly prefers (10, 20, 30) at 3.0 vs coherent (21, 42, 84) at 2.2
    unary_np[0, 10], unary_np[0, 21] = 3.0, 2.2
    unary_np[1, 20], unary_np[1, 42] = 3.0, 2.2
    unary_np[2, 30], unary_np[2, 84] = 3.0, 2.2

    if backend == "mlx":
        import mlx.core as mx

        cand_toks, cand_probs = selector.select_topk(
            mx.array(unary_np), mx.array(h_np), anchor_token=5, top_b=4
        )
    else:
        import torch

        cand_toks, cand_probs = selector.select_topk(
            torch.as_tensor(unary_np), torch.as_tensor(h_np), anchor_token=5, top_b=4
        )

    assert [row[0] for row in cand_toks] == [21, 42, 84]
    assert all(len(row) == 4 for row in cand_toks)
    assert all(0.0 < row[0] <= 1.0 for row in cand_probs)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
    ],
)
def test_dflash2_dynamic_conv_rollback_invariance(tmp_path: Path, backend: str) -> None:
    """Review Focus #4: Rejected speculative draft tokens must NEVER leak across dynamic causal conv or KV."""
    hf_dir = tmp_path / f"hf_rb_{backend}"
    _write_synthetic_dflash2_hf_dir(
        hf_dir,
        num_layers=3,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=256,
        block_size=8,
        target_layer_ids=[0, 1],
        mask_token_id=250,
        sliding_window=64,
    )
    slab = tmp_path / f"rb_{backend}.zmoe"
    pack_dflash_checkpoint_to_zmoe(hf_dir, slab, quantize_int4=False, delete_hf_cache=False)

    rng = np.random.default_rng(314)
    ctx_np = (rng.standard_normal((10, 2, 128)) * 0.2).astype(np.float32)

    def _feat_slice(start: int, end: int) -> list[Any]:
        if backend == "mlx":
            import mlx.core as mx

            return [
                mx.array(ctx_np[start:end, 0].astype(np.float16)),
                mx.array(ctx_np[start:end, 1].astype(np.float16)),
            ]
        import torch

        return [torch.as_tensor(ctx_np[start:end, 0]), torch.as_tensor(ctx_np[start:end, 1])]

    target = _SharedTargetMockModel(backend=backend, vocab_size=256, hidden_size=128)
    runner = DFlashRunner(target, slab, fr_vocab_size=256)

    runner.ingest_accepted(_feat_slice(0, 4), accepted_ids=[10, 11, 12, 13])
    draft_a = runner.propose_block(anchor_id=13, anchor_feat=_feat_slice(4, 5))

    # Simulate partial accept of 2 tokens + extra speculative proposals that touch conv & KV tail, then rollback to 4
    runner.ingest_accepted(_feat_slice(5, 7), accepted_ids=[21, 22])
    _ = runner.propose_block(anchor_id=22, anchor_feat=_feat_slice(7, 8))
    runner.rollback_to(ctx_len=4)
    draft_b = runner.propose_block(anchor_id=13, anchor_feat=_feat_slice(4, 5))

    np.testing.assert_array_equal(draft_a.token_ids, draft_b.token_ids)
    np.testing.assert_array_equal(draft_a.topk_token_ids, draft_b.topk_token_ids)
    np.testing.assert_allclose(draft_a.probs, draft_b.probs, rtol=0.0, atol=0.0)

    # Also test partial acceptance `accepted = 1..6` matches a brand-new runner from scratch (0 state leakage)
    for acc_k in (1, 3, 6):
        runner.rollback_to(ctx_len=4)
        _ = runner.propose_block(anchor_id=13, anchor_feat=_feat_slice(4, 5))  # advances ctx to 5 + runs conv on 8
        runner.ingest_accepted(_feat_slice(5, 5 + acc_k), accepted_ids=list(range(30, 30 + acc_k)))
        draft_after_reject = runner.propose_block(
            anchor_id=30 + acc_k, anchor_feat=_feat_slice(5 + acc_k, 6 + acc_k)
        )

        clean_runner = DFlashRunner(target, slab, fr_vocab_size=256)
        clean_runner.ingest_accepted(
            _feat_slice(0, 5 + acc_k), accepted_ids=[10, 11, 12, 13, 13, *range(30, 30 + acc_k)]
        )
        draft_clean = clean_runner.propose_block(
            anchor_id=30 + acc_k, anchor_feat=_feat_slice(5 + acc_k, 6 + acc_k)
        )
        np.testing.assert_array_equal(draft_after_reject.token_ids, draft_clean.token_ids)
        np.testing.assert_allclose(draft_after_reject.probs, draft_clean.probs, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not HAS_MLX, reason="Apple MLX required")
def test_dflash2_mlx_static_ring_kv_executes_zero_mx_concatenate_and_wraps_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlx.core as mx

    hf_dir = tmp_path / "hf_mlx_ring"
    _write_synthetic_dflash2_hf_dir(
        hf_dir,
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        vocab_size=128,
        block_size=6,
        target_layer_ids=[0, 1],
        mask_token_id=120,
        sliding_window=16,
    )
    slab = tmp_path / "mlx_ring.zmoe"
    pack_dflash_checkpoint_to_zmoe(hf_dir, slab, quantize_int4=True, delete_hf_cache=False)
    target = _SharedTargetMockModel(backend="mlx", vocab_size=128, hidden_size=64)
    runner = DFlashRunner(target, slab, fr_vocab_size=128, static_max_ctx=24)

    orig_concat = mx.concatenate
    concat_calls = 0

    def _counted_concat(*args: Any, **kwargs: Any) -> Any:
        nonlocal concat_calls
        concat_calls += 1
        return orig_concat(*args, **kwargs)

    monkeypatch.setattr(mx, "concatenate", _counted_concat)

    rng = np.random.default_rng(99)
    # Run 10 steps (3 tokens ingested per step = 30 tokens > static_max_ctx=24 & sliding_window=16!)
    for step in range(10):
        c0 = mx.array((rng.standard_normal((3, 64)) * 0.1).astype(np.float16))
        c1 = mx.array((rng.standard_normal((3, 64)) * 0.1).astype(np.float16))
        toks_2d, probs_2d = runner.step_and_draft_topk([c0, c1], 3, anchor_token=(step + 1) % 64, top_b=4)
        assert len(toks_2d) == 5
        assert len(probs_2d) == 5

    assert concat_calls == 0


def test_model_hub_auto_resolves_qwen4_35b_companion_dflash2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert MODEL_ALIASES["qwen4-35b"].dflash_repo == "incoai/Qwen4-35B-A3B-DFlash2"
    assert MODEL_ALIASES["qwen4-35b-a3b"].dflash_repo == "incoai/Qwen4-35B-A3B-DFlash2"

    slab_dir = tmp_path / "qwen4-35b-a3b.zmoe"
    slab_dir.mkdir(parents=True)
    (slab_dir / "manifest.json").write_text("{}", encoding="utf-8")

    called_with: list[tuple[str, Path]] = []

    def _fake_pack(repo: str | Path, sdir: str | Path, **kwargs: Any) -> dict[str, Any]:
        called_with.append((str(repo), Path(sdir)))
        (Path(sdir) / "dflash.safetensors").write_bytes(b"stub")
        (Path(sdir) / "dflash_config.json").write_text('{"is_dflash2": true}', encoding="utf-8")
        return {"is_dflash2": True}

    monkeypatch.setattr("zeromoe.model_hub.pack_dflash_checkpoint_to_zmoe", _fake_pack)
    out_path = ensure_model_ready("qwen4-35b", models_dir=tmp_path, auto_calibrate=False)
    assert out_path == slab_dir
    assert called_with == [("incoai/Qwen4-35B-A3B-DFlash2", slab_dir)]


def test_kflash_logistic_calibrator_16_cycle_update_and_32_cycle_lockout_recovery() -> None:
    cal = KFlashLogisticCalibrator(max_depths=8, update_interval=16, lockout_cycles=32)

    # Initial identity calibration: p_d(logit(q)) == q
    q_init = 0.72
    logit_q = float(np.log(q_init / (1.0 - q_init)))
    assert cal.predict_prob(0, logit_q) == pytest.approx(q_init, abs=1e-5)

    # Feed 15 cycles where depth 0 always accepts (y=1) and depth 2 always rejects (y=0) even at high logit
    for _ in range(15):
        cal.record_cycle([(0, 1.5, 1), (1, 1.2, 1), (2, 1.5, 0)], selected_m=6)
    # Not yet updated before cycle 16
    assert cal.predict_prob(2, 1.5) == pytest.approx(1.0 / (1.0 + np.exp(-1.5)), abs=1e-5)

    # Cycle 16 triggers online Newton logistic fit!
    cal.record_cycle([(0, 1.5, 1), (1, 1.2, 1), (2, 1.5, 0)], selected_m=6)
    assert cal.predict_prob(0, 1.5) > 0.80
    assert cal.predict_prob(2, 1.5) < 0.35

    # Now simulate pessimistic collapse + 32 consecutive truncated cycles (`selected_m < 4`)
    cal.alpha[1:] = -6.5
    for step in range(31):
        cal.record_cycle([(0, 0.2, 0)], selected_m=2)
        assert cal.should_force_full_probe() is False, f"Triggered early at step {step}"

    # 32nd consecutive short cycle (< 4) triggers lock-out recovery & forces full-depth probe!
    cal.record_cycle([(0, 0.2, 0)], selected_m=2)
    assert cal.should_force_full_probe() is True
    # Collapsed depth parameters must relax toward neutral prior (alpha=0, beta=1)
    assert cal.alpha[1] > -4.0
    assert cal.consume_full_probe_flag() is True
    assert cal.should_force_full_probe() is False


def test_kflash_expert_tree_prefers_resident_branch_and_writes_device_metadata() -> None:
    builder = KFlashExpertTreeBuilder(max_m=8, cold_miss_penalty=0.18, lockout_cycles=32)

    # 64 experts across Layer 0 (2 uint32 bitmask words); experts 0..31 resident, 32..63 cold
    resident_mask = np.zeros((64,), dtype=np.bool_)
    resident_mask[:32] = True
    resident_words = pack_expert_ids_to_bitmask_words([list(range(32))], num_experts_total=64)[0]

    # Depth 0 (tree depth 1):
    #   Candidate 0 (Branch B): token 200, p=0.72, 4 COLD misses (40..43) -> U = 0.72 - 0.72 = 0.00
    #   Candidate 1 (Branch A): token 100, p=0.68, 0 cold misses (1..4) -> U = 0.68
    # Depth 1 (tree depth 2):
    #   Candidate 0: token 101, p=0.80, resident experts (2, 3, 5, 6)
    cand_ids = np.array(
        [
            [200, 100, 300, 400],
            [101, 201, 301, 401],
            [102, 202, 302, 402],
        ],
        dtype=np.int32,
    )
    cand_probs = np.array(
        [
            [0.72, 0.68, 0.15, 0.05],
            [0.80, 0.20, 0.05, 0.02],
            [0.75, 0.10, 0.05, 0.02],
        ],
        dtype=np.float32,
    )
    cand_logits = np.log(cand_probs / (1.0 - cand_probs)).astype(np.float32)

    tok_experts = {
        99: [0, 1, 2, 3],  # anchor
        200: [40, 41, 42, 43],  # 4 cold misses
        100: [1, 2, 3, 4],  # 0 cold misses (resident_A)
        300: [50, 51, 52, 53],
        400: [54, 55, 56, 57],
        101: [2, 3, 5, 6],
        201: [40, 41, 42, 43],
        301: [7, 8, 9, 10],
        401: [11, 12, 13, 14],
        102: [1, 4, 5, 7],
        202: [44, 45, 46, 47],
        302: [8, 9, 10, 11],
        402: [12, 13, 14, 15],
    }
    pred_expert_words = np.zeros((3, 4, 32), dtype=np.int32)
    for d in range(3):
        rows = [tok_experts[int(cand_ids[d, c])] for c in range(4)]
        w2 = pack_expert_ids_to_bitmask_words(rows, num_experts_total=64)
        pred_expert_words[d, :, : w2.shape[1]] = w2
    res_words_32 = np.full((32,), -1, dtype=np.int32)
    res_words_32[: resident_words.shape[0]] = resident_words
    anchor_words = np.zeros((32,), dtype=np.int32)
    anchor_w2 = pack_expert_ids_to_bitmask_words([tok_experts[99]], num_experts_total=64)[0]
    anchor_words[: anchor_w2.shape[0]] = anchor_w2

    plan = builder.build_tree(
        anchor_token=99,
        cand_ids=cand_ids,
        cand_logits=cand_logits,
        pred_expert_bitmasks=pred_expert_words,
        resident_bitmask=res_words_32,
        anchor_expert_bitmask=anchor_words,
        target_m=4,
    )
    # Node 1 (first selected depth-1 branch) MUST be resident token 100 ("resident_A"), beating cold token 200!
    assert plan.tokens[0] == 99
    assert plan.tokens[1] == 100
    ref_meta = compile_tree_metadata(plan.tokens, plan.parent_idx, conv_kernel=4)
    assert plan.depth == ref_meta.depth
    assert plan.anc_mask == ref_meta.anc_mask
    assert plan.conv_src == ref_meta.conv_src

    if HAS_TORCH:
        import torch

        gpu_builder = GpuKFlashExpertTreeBuilder(max_m=8, cold_miss_penalty=0.18, lockout_cycles=32, device="cpu")
        packed_dev = torch.zeros((7 * 4,), dtype=torch.int32)
        out_tokens_dev = torch.zeros((4,), dtype=torch.int32)

        # Ensure zero `.item()` stalls occur inside `build_tree_into_device_buffers`
        orig_item = torch.Tensor.item
        item_calls = 0

        def _forbid_item(self_t: Any) -> Any:
            nonlocal item_calls
            item_calls += 1
            return orig_item(self_t)

        torch.Tensor.item = _forbid_item  # type: ignore[method-assign]
        try:
            gpu_builder.build_tree_into_device_buffers(
                anchor_token=99,
                cand_ids_dev=torch.as_tensor(cand_ids, dtype=torch.int32),
                cand_logits_dev=torch.as_tensor(cand_logits, dtype=torch.float32),
                pred_cold_masks_dev=torch.as_tensor(
                    pred_expert_words & (~res_words_32[None, None, :]), dtype=torch.int32
                ),
                packed_tree_dev=packed_dev,
                out_tokens_dev=out_tokens_dev,
                m_bucket=4,
            )
        finally:
            torch.Tensor.item = orig_item  # type: ignore[method-assign]

        assert item_calls == 0
        assert out_tokens_dev.tolist() == plan.tokens
        assert packed_dev[0:4].tolist() == plan.parent_idx
        assert packed_dev[4:8].tolist() == plan.depth
        assert packed_dev[8:12].tolist() == plan.anc_mask
        assert packed_dev[12:28].reshape(4, 4).tolist() == plan.conv_src


def test_moe_spec_engine_dflash2_and_kflash_greedy_lossless_parity(tmp_path: Path) -> None:
    """End-to-end `MoESpecEngine` with `DFlash 2` + `KFlash` guarantees 100% greedy parity vs 1-tok decode."""
    from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
    from zeromoe.models.model import HybridMoEModel

    backend = "mlx" if HAS_MLX else "torch"
    slab = tmp_path / "q4_e2e.zmoe"
    _build_synthetic_qwen4_slab(slab)

    model_1tok = HybridMoEModel.from_zmoe(slab, backend=backend, device="cpu")
    model_spec = HybridMoEModel.from_zmoe(slab, backend=backend, device="cpu")

    # Pack companion DFlash 2 checkpoint directly into `slab` matching synthetic model dimensions
    hf_df2 = tmp_path / "hf_q4_df2"
    _write_synthetic_dflash2_hf_dir(
        hf_df2,
        num_layers=2,
        hidden_size=model_spec.hidden_dim,
        intermediate_size=model_spec.hidden_dim * 2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=model_spec.hidden_dim // 4,
        vocab_size=model_spec.vocab_size,
        block_size=8,
        target_layer_ids=[0, 1],
        mask_token_id=model_spec.vocab_size - 1,
        conv_kernel_size=2,
        conv_group_size=min(16, model_spec.hidden_dim),
        selector_rank=16,
        selector_top_k=8,
        sliding_window=32,
    )
    pack_dflash_checkpoint_to_zmoe(hf_df2, slab, quantize_int4=False, delete_hf_cache=False)

    prompt = [1, 2, 3, 4, 5, 6]
    max_new = 14

    # Ground-truth 1-token greedy decode
    model_1tok.reset_cache()
    lg, _ = model_1tok.forward_with_hidden(prompt, last_logits_only=True)
    if backend == "mlx":
        import mlx.core as mx

        cur = int(mx.argmax(lg[-1]).item())
    else:
        import torch

        cur = int(torch.argmax(lg[-1]).item())
    ref_tokens = [cur]
    for _ in range(max_new - 1):
        lg, _ = model_1tok.forward_with_hidden([cur])
        if backend == "mlx":
            cur = int(mx.argmax(lg[0]).item())
        else:
            cur = int(torch.argmax(lg[0]).item())
        ref_tokens.append(cur)

    engine = MoESpecEngine(
        model_spec,
        max_draft_tokens=7,
        enable_suffix_automaton=False,
        enable_dflash=True,
        tree_mode="kflash",
    )
    assert isinstance(engine.dflash_runner, DFlashRunner)
    assert engine.dflash_runner.cfg.is_dflash2 is True
    assert engine.kflash_builder is not None

    res = engine.generate(prompt, max_new_tokens=max_new, temperature=0.0, use_radix_cache=False)
    assert res.output_tokens == ref_tokens


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
    ],
)
def test_dflash2_int8_codebook_packing_and_selection_accuracy(tmp_path: Path, backend: str) -> None:
    """Verify vocab>=32768 packs selector codebooks to INT8+.scale and DFlash2CandidateSelector decodes accurately."""
    hf_dir = tmp_path / f"hf_int8_{backend}"
    _write_synthetic_dflash2_hf_dir(
        hf_dir,
        num_layers=1,
        hidden_size=64,
        intermediate_size=128,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        vocab_size=32768,
        block_size=4,
        target_layer_ids=[0],
        mask_token_id=32760,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
        sliding_window=32,
    )
    slab = tmp_path / f"int8_{backend}.zmoe"
    pack_dflash_checkpoint_to_zmoe(hf_dir, slab, quantize_int4=True, delete_hf_cache=False)

    with safe_open(str(slab / "dflash.safetensors"), framework="numpy") as sf:
        pred_q8 = sf.get_tensor("candidate_selector.predecessor_codebook")
        pred_sc = sf.get_tensor("candidate_selector.predecessor_codebook.scale")
        assert pred_q8.dtype == np.int8
        assert pred_sc.shape == (32768,)

    target = _SharedTargetMockModel(backend=backend, vocab_size=32768, hidden_size=64)
    runner = DFlashRunner(target, slab, fr_vocab_size=512)
    assert runner.candidate_selector is not None
    assert runner.candidate_selector.pred_scale is not None

    if backend == "mlx":
        import mlx.core as mx

        caps = [mx.zeros((2, 64), dtype=mx.float16)]
    else:
        import torch

        caps = [torch.zeros((2, 64), dtype=torch.float32)]
    runner.ingest_target_features(caps)
    toks_2d, probs_2d = runner.draft_block_topk(anchor_token=5, top_b=4)
    assert len(toks_2d) == 3
    assert all(len(r) == 4 for r in toks_2d)
    assert all(0.0 < r[0] <= 1.0 for r in probs_2d)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
    ],
)
def test_dflash2_is_causal_block_mask_and_sliding_window_expiry(tmp_path: Path, backend: str) -> None:
    """Findings #1 & #2: `is_causal=True` isolates future block tokens; sliding window expires old ctx."""
    # 1. Loader default: DFlash2 -> is_causal=True; DFlash1 -> is_causal=False
    hf_df2 = tmp_path / f"hf_causal_df2_{backend}"
    _write_synthetic_dflash2_hf_dir(
        hf_df2,
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        vocab_size=128,
        block_size=6,
        target_layer_ids=[0, 1],
        mask_token_id=120,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=16,
        selector_top_k=8,
        sliding_window=4,  # strictly < static_max_ctx=24 so slot 0 is NOT overwritten by wrap-around!
    )
    slab_df2 = tmp_path / f"causal_df2_{backend}.zmoe"
    meta_df2 = pack_dflash_checkpoint_to_zmoe(hf_df2, slab_df2, quantize_int4=False, delete_hf_cache=False)
    assert meta_df2["is_causal"] is True

    target = _SharedTargetMockModel(backend=backend, vocab_size=128, hidden_size=64)
    runner = DFlashRunner(target, slab_df2, fr_vocab_size=128, static_max_ctx=24)
    assert runner.cfg.is_causal is True

    rng = np.random.default_rng(777)
    ctx_np = (rng.standard_normal((6, 2, 64)) * 0.2).astype(np.float32)

    def _to_dev(arr: np.ndarray) -> Any:
        if backend == "mlx":
            import mlx.core as mx

            return mx.array(arr.astype(np.float16))
        import torch

        return torch.as_tensor(arr, dtype=torch.float32)

    # Check causal block attention inside layer directly:
    # Perturb block positions j >= 2 in `h` -> position 1 output MUST be identical (0.0 diff) when is_causal=True!
    h_a = (rng.standard_normal((6, 64)) * 0.3).astype(np.float32)
    h_b = h_a.copy()
    h_b[2:] += 5.0  # Massive perturbation on future block slots 2..5
    runner.ingest_target_features([_to_dev(ctx_np[:3, 0]), _to_dev(ctx_np[:3, 1])])

    if backend == "mlx":
        import mlx.core as mx

        runner._update_static_mask(active_blk_len=6)
        out_a = runner.layers[0].forward_block_mlx_static(_to_dev(h_a), runner._ctx_pos, runner._mlx_attn_mask)
        out_b = runner.layers[0].forward_block_mlx_static(_to_dev(h_b), runner._ctx_pos, runner._mlx_attn_mask)
        mx.eval(out_a, out_b)
        diff_pos1 = float(
            np.max(np.abs(np.asarray(out_a[1], dtype=np.float32) - np.asarray(out_b[1], dtype=np.float32)))
        )
    else:
        cos_b, sin_b = (
            runner._cg_rope_cos[runner._ctx_pos : runner._ctx_pos + 6]
            if runner._cg_enabled
            else (None, None)
        )
        if cos_b is None:
            from zeromoe.speculate.dflash_runner import _rope_cos_sin

            cos_b, sin_b = _rope_cos_sin(runner._ctx_pos, 6, 16, runner.cfg.rope_theta, backend="torch", device="cpu")
        out_a = runner.layers[0].forward_block(_to_dev(h_a), cos_b, sin_b)
        out_b = runner.layers[0].forward_block(_to_dev(h_b), cos_b, sin_b)
        diff_pos1 = float((out_a[1] - out_b[1]).abs().max().item())

    assert diff_pos1 < 1e-5, f"Future block slots leaked into position 1 under is_causal=True: diff={diff_pos1}"

    # Check Sliding-Window expiry: sliding_window=4, static_max_ctx=24.
    # Ingest 6 tokens (positions 0..5); positions 0 & 1 are OUTSIDE sliding_window=4 ([2,3,4,5])!
    # Perturbing position 0 context must cause 0.0 change in static mask / draft output.
    ctx_alt = ctx_np.copy()
    ctx_alt[0] += 8.0
    runner_1 = DFlashRunner(target, slab_df2, fr_vocab_size=128, static_max_ctx=24)
    runner_2 = DFlashRunner(target, slab_df2, fr_vocab_size=128, static_max_ctx=24)
    runner_1.ingest_target_features([_to_dev(ctx_np[:, 0]), _to_dev(ctx_np[:, 1])])
    runner_2.ingest_target_features([_to_dev(ctx_alt[:, 0]), _to_dev(ctx_alt[:, 1])])
    t1, p1 = runner_1.draft_block_topk(anchor_token=7, top_b=4)
    t2, p2 = runner_2.draft_block_topk(anchor_token=7, top_b=4)
    assert t1 == t2
    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-5)


def test_cli_tree_mode_kflash_and_engine_auto_kflash_and_calibrator_isolation(tmp_path: Path) -> None:
    """Findings #3 & #4: `--tree-mode kflash`, auto-KFlash for DFlash2, SA never contaminates calibrator."""
    from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
    from zeromoe.cli import build_parser
    from zeromoe.models.model import HybridMoEModel

    args = build_parser().parse_args(["run", "qwen4-35b", "--tree-mode", "kflash"])
    assert args.tree_mode == "kflash"

    backend = "mlx" if HAS_MLX else "torch"
    slab = tmp_path / "q4_kflash_auto.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend=backend, device="cpu")

    hf_df2 = tmp_path / "hf_q4_df2_auto"
    _write_synthetic_dflash2_hf_dir(
        hf_df2,
        num_layers=2,
        hidden_size=model.hidden_dim,
        intermediate_size=model.hidden_dim * 2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=model.hidden_dim // 4,
        vocab_size=model.vocab_size,
        block_size=8,
        target_layer_ids=[0, 1],
        mask_token_id=model.vocab_size - 1,
        conv_kernel_size=2,
        conv_group_size=min(16, model.hidden_dim),
        selector_rank=16,
        selector_top_k=8,
        sliding_window=32,
    )
    pack_dflash_checkpoint_to_zmoe(hf_df2, slab, quantize_int4=False, delete_hf_cache=False)

    # Default tree_mode="expert" auto-upgrades to KFlash when DFlash 2 is loaded!
    eng = MoESpecEngine(model, max_draft_tokens=7, enable_suffix_automaton=True, enable_dflash=True, tree_mode="expert")
    assert eng.kflash_builder is not None

    # Resident bitmask cache invalidation reflects updated tier_map
    res_before = eng.kflash_builder._get_resident_bitmask().copy()
    model.blocks[0].moe.pool.tier_map[0][:] = -1  # mark all SSD cold
    eng.kflash_builder.invalidate_resident_cache()
    res_after = eng.kflash_builder._get_resident_bitmask()
    assert not np.array_equal(res_before, res_after)
    assert int(res_after[0]) == 0

    # SelectiveColdCache residency invalidation also updates bitmask
    model.blocks[0].moe.pool.tier_map[0][0] = -2
    model.blocks[0].moe.use_cuda_uva_for_warm = True
    model._cold_cache_enabled = True
    model._cold_cache_map_cpu = [np.array([0], dtype=np.int32)]
    eng.kflash_builder.invalidate_resident_cache()
    res_cold_cached = eng.kflash_builder._get_resident_bitmask()
    assert int(res_cold_cached[0]) & 1 == 1

    # SuffixAutomaton draft must NEVER record into kflash_builder.calibrator
    eng.kflash_builder.calibrator._cycle_count = 0
    _ = eng.generate([1, 2, 3, 4] * 4, max_new_tokens=6, temperature=0.0, use_radix_cache=False)
    # Only actual kflash-built steps increment calibrator; on repeated prompt SA fires with 0 kflash contamination
    assert eng.kflash_builder.calibrator._cycle_count == 0


@pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")
def test_dflash2_candidate_selector_torch_select_topk_tensors_zero_cpu_sync() -> None:
    """Finding #3: Torch `select_topk_tensors` runs Viterbi on-device with zero `.numpy()` syncs."""
    import torch

    vocab_size, h_dim, rank, top_k = 128, 32, 32, 8
    pred_cb = np.zeros((vocab_size, rank), dtype=np.float32)
    succ_cb = np.zeros((vocab_size, rank), dtype=np.float32)
    hid_w = np.zeros((rank, h_dim), dtype=np.float32)
    hid_w[0, 0] = 1.0
    pred_cb[5, 0], succ_cb[21, 0] = 2.0, 2.0
    pred_cb[21, 0], succ_cb[42, 0] = 2.5, 2.5

    selector = DFlash2CandidateSelector(
        raw={
            "candidate_selector.hidden_projection.weight": hid_w,
            "candidate_selector.predecessor_codebook": pred_cb,
            "candidate_selector.successor_codebook": succ_cb,
        },
        rank=rank,
        top_k=top_k,
        backend="torch",
        device="cpu",
    )
    h_t = torch.ones((2, h_dim), dtype=torch.float32)
    unary_t = torch.full((2, vocab_size), -5.0, dtype=torch.float32)
    unary_t[0, 10], unary_t[0, 21] = 3.0, 2.2
    unary_t[1, 20], unary_t[1, 42] = 3.0, 2.2

    orig_item, orig_np, orig_tl = torch.Tensor.item, torch.Tensor.numpy, torch.Tensor.tolist
    sync_calls = 0

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        nonlocal sync_calls
        sync_calls += 1
        raise AssertionError("CPU sync forbidden inside select_topk_tensors")

    torch.Tensor.item = _forbid  # type: ignore[method-assign]
    torch.Tensor.numpy = _forbid  # type: ignore[method-assign]
    torch.Tensor.tolist = _forbid  # type: ignore[method-assign]
    try:
        toks_t, probs_t = selector.select_topk_tensors(unary_t, h_t, anchor_token=5, top_b=4)
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_np  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tl  # type: ignore[method-assign]

    assert sync_calls == 0
    assert toks_t.shape == (2, 4)
    assert probs_t.shape == (2, 4)
    assert toks_t[:, 0].tolist() == [21, 42]


@pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")
def test_gpu_kflash_spec_tree_plan_populates_device_tensors_and_replays_without_pinned_h2d(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-H2D pipeline: `build_tree_from_device` populates device tensors & CUDAGraph skips `pinned_cpu`."""
    import torch

    from zeromoe.models.cuda_graph import CUDAGraphDecodeMixin

    vocab_size, h_dim, num_experts, top_k = 64, 32, 64, 4

    class _FakeRouter:
        def __init__(self) -> None:
            self.top_k = top_k
            self.draft_mask = None

        def predict_top_m(self, rin: Any, *, top_m: int = 4) -> Any:
            # Deterministic experts per token embedding norm bucket
            idx = torch.arange(top_m, device=rin.device, dtype=torch.int32).unsqueeze(0).expand(rin.shape[0], -1)
            # Offset cold tokens (> 31) when rin[:, 0] < 0
            cold_shift = (rin[:, 0:1] < 0).to(torch.int32) * 40
            return idx + cold_shift

    class _FakePool:
        def __init__(self) -> None:
            self.tier_map = [np.array([0] * 32 + [-2] * 32, dtype=np.int32)]
            self.lfu = type("_Lfu", (), {"step_and_maybe_decay": lambda self: None})()

    class _FakeMoE:
        def __init__(self, pool: Any) -> None:
            self.pool = pool
            self.num_experts = num_experts
            self.router = _FakeRouter()
            self.is_mode_a = True
            self.use_cuda_uva_for_warm = True
            self.cuda_bank = None

    class _FakeBlock:
        def __init__(self, pool: Any) -> None:
            self.moe = _FakeMoE(pool)
            self.post_attn_norm = lambda x: x
            self.input_norm = None
            self.skip_moe_in_draft = False
            self.mixer = type("_M", (), {"_pos": 0})()

    class _FakeCGModel(CUDAGraphDecodeMixin):
        def __init__(self) -> None:
            self.backend = "torch"
            self.device = "cpu"
            self.vocab_size = vocab_size
            self.hidden_dim = h_dim
            self.pool = _FakePool()
            self.blocks = [_FakeBlock(self.pool)]
            self.ple_layer = None
            self.q38_ple_layer = None
            self._mtp_observer = None
            self._spec_hist_len = 0
            self._spec_last_bucket_m = 0
            self._spec_verify_tokens = None
            self._spec_verify_hidden = None
            self._cg_enabled = True
            self._cg_max_seq_len = 128
            self._cg_max_spec_m = 8
            self._cg_qsa_budget = 0
            self.embed_w = torch.randn((vocab_size, h_dim), dtype=torch.float32)
            # Mark anchor 5 & token 20 positive -> resident [0..3], token 10 negative -> cold experts [40..43]
            self.embed_w[5, 0] = 2.0
            self.embed_w[10, 0] = -2.0
            self.embed_w[20, 0] = 2.0

            m_b = 4
            packed_dev = torch.zeros((7 * m_b,), dtype=torch.int32)

            class _PoisonedPinned:
                def copy_(self, *args: Any, **kwargs: Any) -> None:
                    raise AssertionError("pinned_cpu.copy_ must NOT be called when packed_tree_dev is present!")

            self._cg_tree_bufs = {
                (m_b, True, 0): {
                    "packed_dev": packed_dev,
                    "pinned_cpu": _PoisonedPinned(),
                }
            }
            self._in_h = torch.zeros((m_b, h_dim), dtype=torch.float32)
            out_l = torch.zeros((m_b, vocab_size), dtype=torch.float32)
            out_h = torch.zeros((m_b, h_dim), dtype=torch.float32)
            fake_g = type("_G", (), {"replay": lambda self: None})()
            self._cg_graphs = {(m_b, True, 0): (fake_g, self._in_h, out_l, out_h)}

        def seq_len(self) -> int:
            return 4

        def lookup_token_embeddings_from_dev(self, ids_dev: Any) -> Any:
            return self.embed_w.index_select(0, ids_dev.to(torch.int64))

        def embed_tokens(self, ids_list: list[int]) -> Any:
            raise AssertionError("CPU embed_tokens(list) must NOT be called when tokens_dev is present!")

    model = _FakeCGModel()
    oracle = Layer0ExpertOracle(model)
    gpu_kf = GpuKFlashExpertTreeBuilder(max_m=8, cold_miss_penalty=0.18, device="cpu")
    kf = KFlashExpertTreeBuilder(oracle=oracle, max_m=8, cold_miss_penalty=0.18)
    kf.gpu_builder = gpu_kf

    cand_ids_dev = torch.tensor([[10, 20, 30, 40], [21, 11, 31, 41], [22, 12, 32, 42]], dtype=torch.int32)
    cand_probs_dev = torch.tensor(
        [[0.72, 0.68, 0.15, 0.05], [0.80, 0.20, 0.05, 0.02], [0.75, 0.10, 0.05, 0.02]],
        dtype=torch.float32,
    )

    # Forbid CPU NumPy tree argmax inside `build_tree_from_device`!
    orig_np_argmax = np.argmax

    def _forbid_np_argmax(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("CPU np.argmax tree builder must NOT run on build_tree_from_device!")

    monkeypatch.setattr(np, "argmax", _forbid_np_argmax)
    try:
        plan = kf.build_tree_from_device(
            anchor_token=5,
            cand_ids_dev=cand_ids_dev,
            cand_probs_dev=cand_probs_dev,
            target_m=4,
        )
    finally:
        monkeypatch.setattr(np, "argmax", orig_np_argmax)

    assert plan.tokens == []  # Deferred until post-verify materialization!
    assert plan.num_nodes == 4
    assert plan.packed_tree_dev is not None
    assert plan.tokens_dev is not None
    assert int(plan.packed_tree_dev.numel()) == 7 * 4
    assert int(plan.tokens_dev.numel()) == 4

    # Replay CUDAGraph directly from `plan.packed_tree_dev` & `plan.tokens_dev` (zero pinned_cpu, zero embed_tokens)
    _ = model._try_replay_cuda_graph([], tree_plan=plan)
    assert model._cg_tree_bufs[(4, True, 0)]["packed_dev"].tolist() == plan.packed_tree_dev.tolist()
    torch.testing.assert_close(model._in_h, model.embed_w.index_select(0, plan.tokens_dev.to(torch.int64)))

    plan.materialize_from_device()
    assert plan.tokens[0] == 5
    assert plan.tokens[1] == 20  # Resident token 20 beats cold token 10!
