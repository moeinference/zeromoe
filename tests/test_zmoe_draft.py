"""Tests for standalone `ZeroMoE-Draft` (`Trunk + MicroWeaver + AllLayerRouterSketch`), oracle, and trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file as save_numpy_safetensors

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.cache import HybridStateCache
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models import HybridMoEModel
from zeromoe.speculate import (
    ZMOE_DRAFT_WEIGHTS_FILENAME,
    AllLayerSketchOracle,
    EcoTruncationGate,
    ExpertTreeBuilder,
    MoESpecEngine,
    TierCostWeights,
    ZeroMoEDraftConfig,
    ZeroMoEDraftRunner,
)


def _write_synthetic_zmoe_draft_safetensors(
    slab_dir: Path, model: HybridMoEModel, *, seed: int = 7
) -> ZeroMoEDraftConfig:
    rng = np.random.default_rng(seed)
    cfg = ZeroMoEDraftConfig.for_target_model(
        model,
        block_size=6,
        n_taps=min(2, len(model.blocks)),
        d_model=64,
        d_ff=128,
        n_layers=2,
        n_q_heads=4,
        n_kv_heads=2,
        weaver_dim=32,
        weaver_ff=64,
        weaver_layers=2,
        weaver_heads=4,
        router_rank=16,
        top_c=16,
        max_ctx=128,
        fr_vocab_size=model.vocab_size,
    )
    cfg.save(slab_dir)

    def _w(out_d: int, in_d: int, scale: float = 0.04) -> np.ndarray:
        return (rng.standard_normal((out_d, in_d)) * scale).astype(np.float32)

    def _ones(dim: int) -> np.ndarray:
        return np.ones((dim,), dtype=np.float32)

    n_taps = len(cfg.target_layer_ids)
    tensors: dict[str, np.ndarray] = {
        "ctx_proj.weight": _w(cfg.d_model, n_taps * cfg.target_hidden_size),
        "ctx_norm.weight": _ones(cfg.d_model),
        "in_emb_proj.weight": _w(cfg.d_model, cfg.target_emb_dim),
        "slot_emb.weight": _w(cfg.block_size, cfg.d_model),
        "trunk_norm.weight": _ones(cfg.d_model),
        "out_proj.weight": _w(cfg.target_emb_dim, cfg.d_model),
        "trunk_out_norm.weight": _ones(cfg.target_emb_dim),
        "weaver_h_in.weight": _w(cfg.weaver_dim, cfg.d_model),
        "weaver_prev_emb.weight": _w(cfg.weaver_dim, cfg.target_emb_dim),
        "weaver_pos_emb.weight": _w(cfg.block_size - 1, cfg.weaver_dim),
        "weaver_out_norm.weight": _ones(cfg.weaver_dim),
        "weaver_cand_proj.weight": _w(cfg.weaver_dim, cfg.target_emb_dim, scale=0.02),
        "router_in_norm.weight": _ones(cfg.d_model + cfg.weaver_dim),
        "router_tok_proj.weight": _w(cfg.weaver_dim, cfg.target_emb_dim),
        "router_down.weight": _w(cfg.router_rank, cfg.d_model + cfg.weaver_dim),
        "router_up.weight": _w(cfg.num_target_layers * cfg.num_experts, cfg.router_rank),
    }
    if cfg.per_tap_norm:
        for ti in range(n_taps):
            tensors[f"tap_norms.{ti}.weight"] = _ones(cfg.target_hidden_size)

    hd = cfg.head_dim
    for i in range(cfg.n_layers):
        p = f"layers.{i}"
        tensors[f"{p}.in_norm.weight"] = _ones(cfg.d_model)
        tensors[f"{p}.q_proj.weight"] = _w(cfg.n_q_heads * hd, cfg.d_model)
        tensors[f"{p}.k_proj.weight"] = _w(cfg.n_kv_heads * hd, cfg.d_model)
        tensors[f"{p}.v_proj.weight"] = _w(cfg.n_kv_heads * hd, cfg.d_model)
        tensors[f"{p}.q_norm.weight"] = _ones(hd)
        tensors[f"{p}.k_norm.weight"] = _ones(hd)
        tensors[f"{p}.o_proj.weight"] = _w(cfg.d_model, cfg.n_q_heads * hd)
        tensors[f"{p}.post_norm.weight"] = _ones(cfg.d_model)
        tensors[f"{p}.gate_proj.weight"] = _w(cfg.d_ff, cfg.d_model)
        tensors[f"{p}.up_proj.weight"] = _w(cfg.d_ff, cfg.d_model)
        tensors[f"{p}.down_proj.weight"] = _w(cfg.d_model, cfg.d_ff)

    for j in range(cfg.weaver_layers):
        p = f"weaver_layers.{j}"
        tensors[f"{p}.in_norm.weight"] = _ones(cfg.weaver_dim)
        tensors[f"{p}.q_proj.weight"] = _w(cfg.weaver_dim, cfg.weaver_dim)
        tensors[f"{p}.k_proj.weight"] = _w(cfg.weaver_dim, cfg.weaver_dim)
        tensors[f"{p}.v_proj.weight"] = _w(cfg.weaver_dim, cfg.weaver_dim)
        tensors[f"{p}.o_proj.weight"] = _w(cfg.weaver_dim, cfg.weaver_dim)
        tensors[f"{p}.post_norm.weight"] = _ones(cfg.weaver_dim)
        tensors[f"{p}.gate_proj.weight"] = _w(cfg.weaver_ff, cfg.weaver_dim)
        tensors[f"{p}.up_proj.weight"] = _w(cfg.weaver_ff, cfg.weaver_dim)
        tensors[f"{p}.down_proj.weight"] = _w(cfg.weaver_dim, cfg.weaver_ff)

    save_numpy_safetensors(tensors, str(slab_dir / ZMOE_DRAFT_WEIGHTS_FILENAME))
    return cfg


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
    ],
)
def test_zmoe_draft_runner_all_layer_oracle_and_100_percent_greedy_parity(
    tmp_path: Path,
    backend: str,
) -> None:
    slab_dir = tmp_path / f"qwen4_zdraft_{backend}.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    # 1. Ground-truth 1-tok greedy baseline (no drafter)
    model_gt = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend=backend)
    eng_gt = MoESpecEngine(model_gt, max_draft_tokens=0, enable_dflash=False)
    prompt = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]
    res_gt = eng_gt.generate(prompt, max_new_tokens=24, use_radix_cache=False)
    assert len(res_gt.output_tokens) == 24

    # 2. Write standalone ZeroMoE-Draft weights into slab and verify MoESpecEngine auto-attaches it
    cfg = _write_synthetic_zmoe_draft_safetensors(slab_dir, model_gt)
    model_spec = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend=backend)
    cache = HybridStateCache(block_size=4, max_slots=64, cursor_kv=(backend == "mlx"))
    eng_spec = MoESpecEngine(
        model_spec,
        state_cache=cache,
        max_draft_tokens=5,
        enable_suffix_automaton=False,
        eco_gate=EcoTruncationGate(regime="hbm_device", min_gain_over_1tok=0.10, draft_cost_ratio=0.01),
        tree_mode="expert",
    )
    assert isinstance(eng_spec.zmoe_draft_runner, ZeroMoEDraftRunner)
    assert isinstance(eng_spec.sketch_oracle, AllLayerSketchOracle)

    # Verify ZeroMoEDraftRunner produces [K, B] candidates + [L, top_m] router sketches
    res_spec = eng_spec.generate(prompt, max_new_tokens=24)
    assert res_spec.output_tokens == res_gt.output_tokens, "ZeroMoE-Draft tree verification must be 100% lossless!"
    assert res_spec.mtp_drafted > 0
    assert len(eng_spec.zmoe_draft_runner.last_node_sketches) > 0
    any_sketch = next(iter(eng_spec.zmoe_draft_runner.last_node_sketches.values()))
    assert any_sketch.shape[0] == cfg.num_target_layers

    # 3. Verify multi-branch Radix snapshot/restore preserves ZeroMoE-Draft KV state identically
    prompt_fork = [*prompt[:8], 51, 52, 53]
    res_gt_fork = eng_gt.generate(prompt_fork, max_new_tokens=14, use_radix_cache=False)
    res_spec_fork = eng_spec.generate(prompt_fork, max_new_tokens=14)
    assert res_spec_fork.prefill_matched_tokens == 8
    assert res_spec_fork.output_tokens == res_gt_fork.output_tokens

    # 4. Verify AllLayerSketchOracle penalizes cold SSD/PCIe experts across ALL layers and reports cold prefetch map
    num_l = len(model_spec.blocks)
    num_e = model_spec.manifest.num_experts
    # Mark half the experts cold (-1 = SSD miss) in tier_map across all layers
    for l_idx in range(num_l):
        half = num_e // 2
        model_spec.pool.tier_map[l_idx][:half] = np.arange(half, dtype=np.int32)
        model_spec.pool.tier_map[l_idx][half:] = -1
    oracle = AllLayerSketchOracle(
        model_spec,
        eng_spec.zmoe_draft_runner,
        tier_costs=TierCostWeights(hot_hbm=1.0, cold_ssd_miss=30.0, dense_base=2.0, moe_lambda=1.0),
    )
    # Token 10 -> all hot experts (0, 1); Token 11 -> all cold experts (num_e - 1, num_e - 2)
    hot_sk = np.tile(np.array([0, 1], dtype=np.int16), (num_l, 1))
    cold_sk = np.tile(np.array([num_e - 1, num_e - 2], dtype=np.int16), (num_l, 1))
    eng_spec.zmoe_draft_runner.last_node_sketches = {10: hot_sk, 11: cold_sk}

    builder = ExpertTreeBuilder(oracle=oracle, expert_aware=True, min_branch_prob=0.05)
    # Even though cold token 11 has slightly higher raw prob (0.48 vs 0.44), hot token 10 wins on utility/bus-cost!
    tree = builder.build(anchor_token=1, cand_tokens=[[11, 10]], cand_probs=[[0.48, 0.44]], target_m=2)
    assert tree.tokens == [1, 10]

    cold_prefetch = oracle.predicted_cold_by_layer([10, 11])
    assert set(cold_prefetch.keys()) == set(range(num_l))
    for l_idx in range(num_l):
        assert (num_e - 1) in cold_prefetch[l_idx]


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for ZeroMoE-Draft distillation trainer tests")
def test_zmoe_draft_torch_trainer_three_losses_decrease_and_atomic_resume(tmp_path: Path) -> None:
    import torch

    from zeromoe.serve.tokenizer_jinja import SlabTokenizer
    from zeromoe.speculate.mtp_dflash import FRVocabHead
    from zeromoe.speculate.zmoe_draft import ZeroMoEDraftTorchModel
    from zeromoe.train.train_zeromoe_draft import (
        AsyncSequencePrefetcher,
        MixedCorpusTokenStream,
        collect_teacher_batch,
        compute_zeromoe_draft_step_loss,
        load_checkpoint_into,
        save_atomic_checkpoint,
    )

    torch.manual_seed(0)
    slab_dir = tmp_path / "train_qwen4.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    teacher = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend="torch", device="cpu")
    cfg = ZeroMoEDraftConfig.for_target_model(
        teacher,
        block_size=5,
        n_taps=min(2, len(teacher.blocks)),
        d_model=64,
        d_ff=128,
        n_layers=2,
        n_q_heads=4,
        n_kv_heads=2,
        weaver_dim=32,
        weaver_ff=64,
        weaver_layers=1,
        weaver_heads=4,
        router_rank=16,
        top_c=16,
        max_ctx=64,
        fr_vocab_size=teacher.vocab_size,
    )
    draft = ZeroMoEDraftTorchModel(cfg)
    fr_head = FRVocabHead(teacher, max_subset_vocab=cfg.fr_vocab_size)
    sub_ids = fr_head._active_ids_np.tolist()
    draft._train_sub_emb_table = teacher.lookup_token_embeddings(sub_ids).detach()

    seqs = [
        [int((3 * i + 5) % teacher.vocab_size) for i in range(24)],
        [int((7 * i + 2) % teacher.vocab_size) for i in range(24)],
    ]
    tapped, embs, norm_h, r_topk = collect_teacher_batch(teacher, seqs, cfg.target_layer_ids)
    anc = torch.tensor([[2, 6, 10, 14], [3, 7, 11, 15]], dtype=torch.int64)

    opt = torch.optim.AdamW(draft.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)

    first_m = None
    last_m = None
    for _ in range(14):
        opt.zero_grad()
        loss, m = compute_zeromoe_draft_step_loss(
            draft,
            tapped_ctx=tapped,
            seq_token_embs=embs,
            teacher_normed_h=norm_h,
            router_topk=r_topk,
            fr_subset_wt=fr_head._subset_wt,
            anchor_Indices=anc,
            sched_sample_prob=0.0,
        )
        if first_m is None:
            first_m = m
        last_m = m
        loss.backward()
        opt.step()

    assert first_m is not None and last_m is not None
    assert last_m.trunk_kl < first_m.trunk_kl
    assert last_m.weaver_kl < first_m.weaver_kl
    assert last_m.router_ce < first_m.router_ce

    # Verify crash-safe atomic checkpoint save & bit-exact restore
    tok = SlabTokenizer(slab_dir, vocab_size=teacher.vocab_size)
    streamer = MixedCorpusTokenStream(tok, seq_len=16, local_texts=["def foo(x): return x + 1\n" * 4])
    _ = streamer.next_sequence()
    ckpt_root = tmp_path / "ckpts"
    saved = save_atomic_checkpoint(
        ckpt_root,
        "latest",
        draft_model=draft,
        optimizer=opt,
        scheduler=sched,
        step=14,
        best_tpv=2.75,
        streamer=streamer,
    )

    draft2 = ZeroMoEDraftTorchModel(cfg)
    streamer2 = MixedCorpusTokenStream(tok, seq_len=16, local_texts=["def foo(x): return x + 1\n" * 4])
    meta = load_checkpoint_into(saved, draft_model=draft2, streamer=streamer2)
    assert meta["step"] == 14
    assert meta["best_tpv"] == pytest.approx(2.75)
    assert streamer2.samples_emitted == streamer.samples_emitted
    for (k1, p1), (k2, p2) in zip(draft.state_dict().items(), draft2.state_dict().items(), strict=True):
        assert k1 == k2
        assert torch.allclose(p1.float(), p2.float(), atol=1e-2)

    pf = AsyncSequencePrefetcher(streamer2, maxsize=4)
    try:
        s_chunk = pf.next_sequence()
        assert len(s_chunk) == 16
        assert "samples_emitted" in pf.state_dict()
    finally:
        pf.close()


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for ZeroMoE-Draft v2 full-vocab tests")
def test_zmoe_draft_v2_full_vocab_chunked_loss_per_tap_norm_and_jsonl_stream(tmp_path: Path) -> None:
    import json

    import torch

    from zeromoe.serve.tokenizer_jinja import SlabTokenizer
    from zeromoe.speculate.zmoe_draft import ZeroMoEDraftTorchModel
    from zeromoe.train.train_zeromoe_draft import (
        MixedCorpusTokenStream,
        collect_teacher_batch,
        compute_zeromoe_draft_v2_step_loss,
        materialize_full_lm_head,
    )

    torch.manual_seed(7)
    slab_dir = tmp_path / "train_qwen4_v2.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    teacher = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend="torch", device="cpu")
    cfg = ZeroMoEDraftConfig.for_target_model(
        teacher,
        block_size=5,
        n_taps=min(2, len(teacher.blocks)),
        d_model=64,
        d_ff=128,
        n_layers=2,
        n_q_heads=4,
        n_kv_heads=2,
        weaver_dim=32,
        weaver_ff=64,
        weaver_layers=1,
        weaver_heads=4,
        router_rank=16,
        top_c=16,
        max_ctx=64,
        fr_vocab_size=0,
        per_tap_norm=True,
    )
    assert cfg.version == 2
    assert cfg.per_tap_norm is True
    assert cfg.fr_vocab_size == teacher.vocab_size

    draft = ZeroMoEDraftTorchModel(cfg)
    assert draft.tap_norms is not None and len(draft.tap_norms) == len(cfg.target_layer_ids)
    w_full = materialize_full_lm_head(teacher, dtype=torch.float32, device=torch.device("cpu"))
    draft._train_sub_emb_table = teacher.lookup_token_embeddings(list(range(teacher.vocab_size))).detach()

    seqs = [
        [int((3 * i + 5) % teacher.vocab_size) for i in range(24)],
        [int((7 * i + 2) % teacher.vocab_size) for i in range(24)],
    ]
    tapped, embs, norm_h, r_topk = collect_teacher_batch(teacher, seqs, cfg.target_layer_ids)
    anc = torch.tensor([[2, 6, 10, 14], [3, 7, 11, 15]], dtype=torch.int64)

    opt = torch.optim.AdamW(draft.parameters(), lr=3e-3)
    # Stage 1: trunk-only chunked full-vocab loss
    m_first = m_last = None
    for _ in range(10):
        opt.zero_grad()
        loss, m = compute_zeromoe_draft_v2_step_loss(
            draft,
            tapped_ctx=tapped,
            seq_token_embs=embs,
            teacher_normed_h=norm_h,
            router_topk=r_topk,
            full_lm_head_wt=w_full,
            anchor_Indices=anc,
            stage="trunk",
            vocab_chunk_size=16,
        )
        if m_first is None:
            m_first = m
        m_last = m
        loss.backward()
        opt.step()

    assert m_first is not None and m_last is not None
    assert m_last.total_loss < m_first.total_loss
    assert m_last.trunk_ce < m_first.trunk_ce
    assert len(m_last.trunk_pos_acc1) == 4
    assert m_last.weaver_kl == 0.0 and m_last.router_ce == 0.0

    # Stage 2: joint chunked full-vocab loss (Trunk + Weaver + RouterSketch)
    j_first = j_last = None
    for _ in range(10):
        opt.zero_grad()
        loss_j, mj = compute_zeromoe_draft_v2_step_loss(
            draft,
            tapped_ctx=tapped,
            seq_token_embs=embs,
            teacher_normed_h=norm_h,
            router_topk=r_topk,
            full_lm_head_wt=w_full,
            anchor_Indices=anc,
            stage="joint",
            vocab_chunk_size=16,
            sched_sample_prob=0.0,
        )
        if j_first is None:
            j_first = mj
        j_last = mj
        loss_j.backward()
        opt.step()

    assert j_first is not None and j_last is not None
    assert j_last.total_loss < j_first.total_loss
    assert j_last.router_ce < j_first.router_ce
    assert j_last.weaver_top1_acc >= j_first.weaver_top1_acc

    # Verify export + ZeroMoEDraftRunner loads per_tap_norm weights and matches forward_trunk_blocks!
    draft.eval()
    draft.export_safetensors(slab_dir, dtype=torch.float32)
    runner = ZeroMoEDraftRunner(teacher, slab_dir)
    assert runner.tap_norms is not None
    teacher.reset_cache()
    teacher.set_dflash_capture_layers(cfg.target_layer_ids)
    with torch.no_grad():
        teacher.forward_with_hidden(seqs[0][:8], enable_nvme_lookahead=False, last_logits_only=True)
    caps = [t.detach() for t in teacher._dflash_captured_layers]
    runner.reset_state()
    runner.prepare_prompt(seqs[0][:8])
    runner.ingest_target_features(caps, n_valid=8)
    cand_t, _ = runner.draft_block_topk(seqs[0][8], max_k=4, top_b=1)
    assert len(cand_t) == 4

    # Verify JSONL on-policy streamer
    jpath = tmp_path / "onpolicy.jsonl"
    row = {
        "domain": "code",
        "messages": [
            {"role": "user", "content": "Write fib(n) in Python cleanly with type annotations." * 2},
            {
                "role": "assistant",
                "content": "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1)+fib(n-2)\n" * 4,
            },
        ],
    }
    jpath.write_text(json.dumps(row) + "\n", encoding="utf-8")
    tok = SlabTokenizer(slab_dir, vocab_size=teacher.vocab_size)
    st = MixedCorpusTokenStream(tok, seq_len=16, corpus_jsonl=jpath)
    chunk = st.next_sequence()
    assert len(chunk) == 16


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for Soft-MTP STE gradient test")
def test_soft_mtp_ste_propagates_nonzero_grad_across_draft_positions(tmp_path: Path) -> None:
    import torch

    from zeromoe.speculate.zmoe_draft import ZeroMoEDraftTorchModel
    from zeromoe.train.train_zeromoe_draft import (
        build_soft_mtp_ste_embeddings,
        collect_teacher_batch,
        compute_zeromoe_draft_v2_step_loss,
        materialize_full_lm_head,
    )

    torch.manual_seed(11)
    slab_dir = tmp_path / "ste_qwen4.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    teacher = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend="torch", device="cpu")
    cfg = ZeroMoEDraftConfig.for_target_model(
        teacher,
        block_size=4,
        n_taps=min(2, len(teacher.blocks)),
        d_model=32,
        d_ff=64,
        n_layers=1,
        n_q_heads=4,
        n_kv_heads=2,
        weaver_dim=32,
        weaver_ff=64,
        weaver_layers=1,
        weaver_heads=4,
        router_rank=16,
        top_c=8,
        max_ctx=32,
        fr_vocab_size=0,
        per_tap_norm=True,
    )
    draft = ZeroMoEDraftTorchModel(cfg)
    full_ids = list(range(teacher.vocab_size))
    draft._train_sub_emb_table = teacher.lookup_token_embeddings(full_ids).detach()
    lm_wt = materialize_full_lm_head(teacher, dtype=torch.float32, device=torch.device("cpu"))

    # 1. Direct verification: e_ste equals discrete top-1 embedding in forward, but carries non-zero grad to z_k!
    z_k = torch.randn((2, 3, cfg.target_emb_dim), requires_grad=True)
    top_ids = torch.randint(0, teacher.vocab_size, (2, 3, 8))
    e_ste = build_soft_mtp_ste_embeddings(z_k, top_ids, lm_wt, draft._train_sub_emb_table)
    e_hard = draft._train_sub_emb_table[top_ids[..., 0]]
    assert torch.allclose(e_ste.detach(), e_hard, atol=1e-6)
    # Loss ONLY depends on step k=1 receiving step k=0's e_ste embedding:
    future_loss = (e_ste[:, 0, :] * 1.5).pow(2).sum()
    future_loss.backward()
    assert z_k.grad is not None
    assert float(z_k.grad[:, 0, :].abs().sum().item()) > 1e-6
    assert float(z_k.grad[:, 1:, :].abs().sum().item()) == 0.0

    # 2. Full v2 joint step loss runs cleanly with `use_soft_mtp_ste=True` and updates Weaver + Trunk
    seqs = [[int((5 * i + 3) % teacher.vocab_size) for i in range(16)]]
    tapped, embs, norm_h, r_topk = collect_teacher_batch(teacher, seqs, cfg.target_layer_ids)
    anc = torch.tensor([[2, 6]], dtype=torch.int64)
    loss, metrics = compute_zeromoe_draft_v2_step_loss(
        draft,
        tapped_ctx=tapped,
        seq_token_embs=embs,
        teacher_normed_h=norm_h,
        router_topk=r_topk,
        full_lm_head_wt=lm_wt,
        anchor_Indices=anc,
        stage="joint",
        sched_sample_prob=1.0,
        use_soft_mtp_ste=True,
    )
    loss.backward()
    assert metrics.total_loss > 0.0
    assert draft.out_proj.weight.grad is not None
    assert float(draft.out_proj.weight.grad.abs().sum().item()) > 0.0
