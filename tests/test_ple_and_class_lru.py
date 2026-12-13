"""TDD unit tests for Milestone 1 Tasks 7 & 8:

- Task 7: Cross-platform Direct-I/O `PleDirectClockTable` (`resident_cache_bytes`, `prefetch_rows_async`,
  sector-aligned reads, bounded Clock cache), `Qwen38PLELayer` / `PLEEngramLayer` draft-time async PLE
  prefetch wired in `MoESpecEngine`, and full `CUDAGraph` unification (`ple_layer` `_cg_engram_bufs` +
  `skip_moe_in_draft` `draft_kind = 3`).
- Task 8: 8-class `ClassLruColdCache` (`CRF` `half_life=128.0`), zero-sync lazy `cudaEvent` promotion
  (`0` `stream.synchronize()` stalls), and layer-group (`G = 4`) RAM-offload prefill.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from zeromoe._rs import PyPleMmapTable
from zeromoe.blocks.aux_memory import PLEEngramLayer, Qwen38PLELayer
from zeromoe.checkpoints.shard_reader import pack_ple_q4_g32_rows, quantize_ple_rows_q4_g32
from zeromoe.kernels import HAS_TORCH
from zeromoe.models import HybridMoEModel
from zeromoe.slab_format import build_zmoe_slab_from_experts
from zeromoe.speculate.engine import MoESpecEngine
from zeromoe.speculate.expert_tree import SpecTreePlan

if HAS_TORCH:
    import torch


def _build_synthetic_hybrid_slab(
    slab_dir: Path,
    *,
    num_layers: int = 6,
    num_experts: int = 8,
    top_k: int = 2,
    has_engram_ple: bool = True,
) -> None:
    rng = np.random.default_rng(31415)
    h_dim, n_dim, vocab = 64, 64, 128
    num_h, dk, dv = 4, 16, 16
    qkv_d = num_h * (2 * dk + dv)
    z_d = num_h * dv

    dense: dict[str, np.ndarray] = {
        "embed_tokens.weight": (rng.standard_normal((vocab, h_dim)) * 0.05).astype(np.float16),
        "norm.weight": (rng.standard_normal((h_dim,)) * 0.02).astype(np.float16),
        "lm_head.weight": (rng.standard_normal((vocab, h_dim)) * 0.05).astype(np.float16),
    }
    if has_engram_ple:
        dense["ple.proj.weight"] = (rng.standard_normal((h_dim, 4 * 16)) * 0.02).astype(np.float16)

    for l_idx in range(num_layers):
        pfx = f"layers.{l_idx}."
        dense[f"{pfx}input_layernorm.weight"] = np.zeros((h_dim,), dtype=np.float16)
        dense[f"{pfx}post_attention_layernorm.weight"] = np.zeros((h_dim,), dtype=np.float16)
        dense[f"{pfx}moe.router.weight"] = (rng.standard_normal((num_experts, h_dim)) * 0.1).astype(np.float16)
        dense[f"{pfx}moe.shared_w13.weight"] = (rng.standard_normal((2 * n_dim, h_dim)) * 0.04).astype(np.float16)
        dense[f"{pfx}moe.shared_w2.weight"] = (rng.standard_normal((h_dim, n_dim)) * 0.04).astype(np.float16)
        dense[f"{pfx}moe.shared_gate.weight"] = (rng.standard_normal((1, h_dim)) * 0.04).astype(np.float16)

        if (l_idx % 4) != 3:
            dense[f"{pfx}mixer.in_proj.weight"] = (rng.standard_normal((qkv_d + z_d + 2 * num_h, h_dim)) * 0.04).astype(
                np.float16
            )
            dense[f"{pfx}mixer.conv1d.weight"] = (rng.standard_normal((qkv_d, 4)) * 0.05).astype(np.float16)
            dense[f"{pfx}mixer.norm.weight"] = np.ones((z_d,), dtype=np.float16)
            dense[f"{pfx}mixer.out_proj.weight"] = (rng.standard_normal((h_dim, z_d)) * 0.04).astype(np.float16)
            dense[f"{pfx}mixer.dt_bias"] = np.zeros((num_h,), dtype=np.float32)
            dense[f"{pfx}mixer.A_log"] = np.zeros((num_h,), dtype=np.float32)
        else:
            dense[f"{pfx}attn.q_proj.weight"] = (rng.standard_normal((2 * h_dim, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.k_proj.weight"] = (rng.standard_normal((32, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.v_proj.weight"] = (rng.standard_normal((32, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.o_proj.weight"] = (rng.standard_normal((h_dim, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.q_norm.weight"] = np.ones((16,), dtype=np.float16)
            dense[f"{pfx}attn.k_norm.weight"] = np.ones((16,), dtype=np.float16)
            dense[f"{pfx}attn.idx_q.weight"] = (rng.standard_normal((16, h_dim)) * 0.04).astype(np.float16)
            dense[f"{pfx}attn.idx_k.weight"] = (rng.standard_normal((16, h_dim)) * 0.04).astype(np.float16)

    def _exp_gen():
        for l_idx in range(num_layers):
            for e_idx in range(num_experts):
                w13 = (rng.standard_normal((2 * n_dim, h_dim)) * 0.04).astype(np.float32)
                w2 = (rng.standard_normal((h_dim, n_dim)) * 0.04).astype(np.float32)
                yield l_idx, e_idx, w13, w2

    manifest = build_zmoe_slab_from_experts(
        slab_dir,
        model_id="test/Qwen4-T7T8",
        model_type="qwen4_moe",
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=h_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_exp_gen(),
        dense_tensors=dense,
    )
    if has_engram_ple:
        (slab_dir / "ple_ngram.bin").write_bytes(rng.integers(-64, 64, size=(256, 16), dtype=np.int8).tobytes())
        manifest.has_ple_table = True
        manifest.ple_row_bytes = 16
        manifest.save(slab_dir)


def test_ple_direct_clock_table_async_prefetch_and_bounded_bytes(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    rows, dim = 512, 256
    row_bytes = dim * 2  # 512 B/row -> 256 KiB total slab
    expected = rng.standard_normal((rows, dim)).astype(np.float16)
    slab = tmp_path / "ple_ngram.bin"
    slab.write_bytes(expected.tobytes())

    tbl = PyPleMmapTable(str(slab), row_bytes, direct_threshold_bytes=1024, max_cache_bytes=64 * 1024)
    assert tbl.is_direct_cached() is True
    assert tbl.cache_capacity_bytes() <= 64 * 1024
    assert tbl.resident_cache_bytes() == 0

    req = [3, 19, 257, 511]
    tbl.prefetch_rows_async(req)
    tbl.wait_prefetch()
    assert 0 < tbl.resident_cache_bytes() <= 64 * 1024

    raw = tbl.gather_rows_by_index(req)
    got = np.frombuffer(raw, dtype=np.float16).reshape(len(req), dim)
    np.testing.assert_array_equal(got, expected[req])

    # Thrash all 512 rows (256 KiB > 64 KiB budget) including unaligned/straddling offsets
    all_ids = list(range(rows))
    tbl.prefetch_rows_async(all_ids)
    tbl.wait_prefetch()
    assert tbl.resident_cache_bytes() <= 64 * 1024
    got_all = np.frombuffer(tbl.gather_rows_by_index(all_ids), dtype=np.float16).reshape(rows, dim)
    np.testing.assert_array_equal(got_all, expected)

    # Also test unaligned row_bytes (100 B, straddling 4096 B sector boundaries + unaligned EOF)
    unaligned_rows = 123  # 12,300 bytes -> spans 3 x 4096B pages + 12B tail
    unaligned_rb = 100
    u_data = rng.integers(0, 256, size=(unaligned_rows, unaligned_rb), dtype=np.uint8)
    u_slab = tmp_path / "ple_unaligned.bin"
    u_slab.write_bytes(u_data.tobytes())
    u_tbl = PyPleMmapTable(str(u_slab), unaligned_rb, direct_threshold_bytes=512, max_cache_bytes=4096)
    assert u_tbl.is_direct_cached() is True
    # Row 40 starts at 4000..4100 (straddles 4096!), Row 81 starts at 8100..8200 (straddles 8192!), Row 122 is EOF tail
    edge_ids = [0, 40, 41, 81, 82, 122]
    u_tbl.prefetch_rows_async(edge_ids)
    u_tbl.wait_prefetch()
    u_got = np.frombuffer(u_tbl.gather_rows_by_index(edge_ids), dtype=np.uint8).reshape(len(edge_ids), unaligned_rb)
    np.testing.assert_array_equal(u_got, u_data[edge_ids])


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_qwen38_and_engram_ple_async_draft_prefetch_and_spec_engine_wiring(tmp_path: Path) -> None:
    from zeromoe.blocks.qwen38_ple import PLEEngramLayer as PLEEngramReexport
    from zeromoe.blocks.qwen38_ple import Qwen38PLELayer as Qwen38PLEReexport

    assert PLEEngramReexport is PLEEngramLayer
    assert Qwen38PLEReexport is Qwen38PLELayer

    rng = np.random.default_rng(77)
    h, c, hd_ple, n_h = 64, 4, 32, 4
    n_rows = 256
    raw_table = rng.standard_normal((n_rows, hd_ple)).astype(np.float32) * 0.2
    q_u32, sc, bi = quantize_ple_rows_q4_g32(raw_table)
    packed = pack_ple_q4_g32_rows(q_u32, sc, bi)
    q38_bin = tmp_path / "q38_ple.bin"
    q38_bin.write_bytes(packed.tobytes())
    row_bytes = int(packed.shape[1])
    ple_dim = n_h * hd_ple
    w = c * h

    q38 = Qwen38PLELayer(
        q38_bin,
        row_bytes=row_bytes,
        hidden_dim=h,
        num_streams=c,
        ngram_size=3,
        heads_per_ngram=2,
        conv_kernel=4,
        eos_id=999,
        multipliers=np.array([3, 5, 7], dtype=np.int64),
        head_vocab=np.array([64, 64, 64, 64], dtype=np.int64),
        head_offset=np.array([0, 64, 128, 192], dtype=np.int64),
        key_proj_w=rng.standard_normal((w, ple_dim)).astype(np.float32) * 0.05,
        value_proj_w=rng.standard_normal((h, ple_dim)).astype(np.float32) * 0.05,
        norm_key_w=rng.standard_normal(w).astype(np.float32) * 0.1,
        norm_query_w=rng.standard_normal(w).astype(np.float32) * 0.1,
        norm_conv_w=rng.standard_normal(w).astype(np.float32) * 0.1,
        conv_w=rng.standard_normal((w, 1, 4)).astype(np.float32) * 0.05,
        backend="torch",
        device="cpu",
    )
    # Swap table to DirectClock mode so resident_cache_bytes reflects async background warming
    q38.table = PyPleMmapTable(str(q38_bin), row_bytes, direct_threshold_bytes=128, max_cache_bytes=4096)
    assert q38.table.is_direct_cached() is True
    assert q38.table.resident_cache_bytes() == 0

    q38._history = [5, 9]
    n_warmed = q38.prefetch_draft_tokens_async([[12, 13], [14, 15]], cur_tok=11)
    q38.table.wait_prefetch()
    assert n_warmed > 0
    assert q38.table.resident_cache_bytes() > 0
    assert q38._history == [5, 9]  # Async prefetch must never mutate live N-gram history!

    # Verify PLEEngramLayer CPU feature gather + GPU projection parity (linear + tree) and engine wiring
    slab_dir = tmp_path / "engram_spec.zmoe"
    _build_synthetic_hybrid_slab(slab_dir, num_layers=4, has_engram_ple=True)
    model = HybridMoEModel.from_zmoe(
        slab_dir, memory_budget_gb=4.0, policy="strict-int4", backend="torch", device="cpu"
    )
    assert model.ple_layer is not None
    model.ple_layer.table = PyPleMmapTable(
        str(slab_dir / "ple_ngram.bin"), 16, direct_threshold_bytes=64, max_cache_bytes=2048
    )

    tree = SpecTreePlan(
        tokens=[10, 11, 12, 13],
        parent_idx=[-1, 0, 0, 1],
        depth=[0, 1, 1, 2],
        anc_mask=[1, 3, 5, 11],
        children=[[1, 2], [3], [], []],
        conv_src=[[-3, -2, -1, 0], [-2, -1, 0, 1], [-2, -1, 0, 2], [-1, 0, 1, 3]],
        expected_tokens=2.0,
        predicted_unique_experts=4,
        predicted_cold_experts=0,
    )
    feat_lin = model.ple_layer.gather_features_cpu([3, 7], [10, 11, 13])
    out_gpu_lin = model.ple_layer.forward_from_feat_gpu(torch.from_numpy(feat_lin).to(model._torch_dtype))
    out_ref_lin = model.ple_layer.forward([3, 7, 10, 11, 13], 3)
    assert torch.allclose(out_gpu_lin, out_ref_lin, atol=1e-4)

    feat_tree = model.ple_layer.gather_features_cpu([3, 7], tree.tokens, tree_plan=tree)
    out_gpu_tree = model.ple_layer.forward_from_feat_gpu(torch.from_numpy(feat_tree).to(model._torch_dtype))
    # Path [0, 1, 3] == tokens [10, 11, 13], so rows 0, 1, 3 of tree must match linear [10, 11, 13]
    assert torch.allclose(out_gpu_tree[[0, 1, 3]], out_ref_lin, atol=1e-4)

    # Verify MoESpecEngine invokes PLE async draft prefetch during speculative drafting
    calls: list[Any] = []
    orig_pf = model.ple_layer.prefetch_draft_tokens_async

    def _spy_pf(*args: Any, **kwargs: Any) -> int:
        calls.append((args, kwargs))
        return orig_pf(*args, **kwargs)

    with patch.object(model.ple_layer, "prefetch_draft_tokens_async", side_effect=_spy_pf):
        eng = MoESpecEngine(
            model,
            max_draft_tokens=3,
            max_mtp_draft_tokens=3,
            enable_suffix_automaton=False,
            enable_dflash=False,
            enable_native_mtp=False,
            external_drafter=lambda _h, tok, _seq, k: [(tok + i + 1) % 64 for i in range(k)],
        )
        res = eng.generate([2, 4, 6, 8], max_new_tokens=6, use_radix_cache=False)
    assert len(res.output_tokens) == 6
    assert len(calls) > 0
    model.ple_layer.table.wait_prefetch()
    assert model.ple_layer.table.resident_cache_bytes() > 0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_cudagraph_unblocks_ple_engram_and_skip_moe_draft_kind_3(tmp_path: Path) -> None:
    slab_dir = tmp_path / "cg_ple_skip.zmoe"
    _build_synthetic_hybrid_slab(slab_dir, num_layers=4, has_engram_ple=True)
    model = HybridMoEModel.from_zmoe(
        slab_dir, memory_budget_gb=4.0, policy="strict-int4", backend="torch", device="cpu"
    )
    assert model.ple_layer is not None

    # 1. `self.ple_layer is not None` must no longer cause `enable_cuda_graph_decode` to reject capture
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.synchronize", return_value=None),
        patch("torch.cuda.graph_pool_handle", return_value="dummy_pool"),
    ):
        assert model.enable_cuda_graph_decode(max_seq_len=256, max_spec_m=8) is True

    # 2. `skip_moe_in_draft` must route cleanly to `draft_kind = 3` instead of returning `None`
    captured_calls: list[tuple[int, bool, int]] = []

    class _DummyGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    def _fake_capture(m_tok: int, is_spec: bool, draft_kind: int = 0):
        captured_calls.append((m_tok, is_spec, draft_kind))
        g = _DummyGraph()
        in_h = torch.zeros((m_tok, model.hidden_dim), dtype=model._torch_dtype)
        out_l = torch.zeros((m_tok, model.vocab_size), dtype=model._torch_dtype)
        out_h = torch.zeros((m_tok, model.hidden_dim), dtype=model._torch_dtype)
        entry = (g, in_h, out_l, out_h)
        model._cg_graphs[(m_tok, is_spec, draft_kind)] = entry
        in_ef = torch.zeros((m_tok, model.ple_layer.feat_dim), dtype=model._torch_dtype)
        cpu_ef = torch.zeros((m_tok, model.ple_layer.feat_dim), dtype=model._torch_dtype)
        if not hasattr(model, "_cg_engram_bufs"):
            model._cg_engram_bufs = {}
        model._cg_engram_bufs[(m_tok, is_spec, draft_kind)] = (in_ef, cpu_ef)
        return entry

    model._cg_graphs[(1, False, 0)] = (_DummyGraph(), torch.zeros((1, 64)), torch.zeros((1, 128)), torch.zeros((1, 64)))
    base_sentinel = model._cg_graphs[(1, False, 0)]

    model.begin_speculative()
    model.blocks[1].skip_moe_in_draft = True
    model.blocks[2].skip_moe_in_draft = True
    with patch.object(model, "_capture_cuda_graph", side_effect=_fake_capture):
        replay_res = model._try_replay_cuda_graph([7])
        assert replay_res is not None
        assert captured_calls == [(1, True, 3)]
        assert (1, True, 3) in model._cg_graphs
        # Second token with identical skip_mask reuses cached (1, True, 3) graph without recapture
        replay_res2 = model._try_replay_cuda_graph([9])
        assert replay_res2 is not None
        assert len(captured_calls) == 1
        # Changing skip_mask invalidates stale draft_kind=3 entry while preserving (1, False, 0)
        model.blocks[2].skip_moe_in_draft = False
        replay_res3 = model._try_replay_cuda_graph([11])
        assert replay_res3 is not None
        assert len(captured_calls) == 2
        assert model._cg_graphs[(1, False, 0)] is base_sentinel
    for blk in model.blocks:
        blk.skip_moe_in_draft = False
    model.commit_speculative(0, 3)


def test_class_lru_crf_retains_recurrent_expert_over_single_burst() -> None:
    from zeromoe.models.cold_prefetch import ClassLruColdCache

    cache = ClassLruColdCache(num_layers=2, capacity_per_layer=4, half_life=128.0)
    for step in range(1, 40, 4):
        cache.record_access(layer=0, expert_id=10, step=step)  # high CRF (~9.05 -> class 6)
    assert cache.expert_class(layer=0, expert_id=10, step=37) >= 5

    for idx, eid in enumerate([20, 21, 22, 23], start=41):
        cache.record_access(layer=0, expert_id=eid, step=idx)  # 1-hit burst (CRF=1.0 -> class 0)

    assert cache.is_resident(layer=0, expert_id=10) is True
    # Intra-class 0 LRU victim is eid=20 (oldest in class 0), while 21, 22, 23 remain
    assert cache.is_resident(layer=0, expert_id=20) is False
    assert cache.is_resident(layer=0, expert_id=21) is True
    assert cache.is_resident(layer=0, expert_id=22) is True
    assert cache.is_resident(layer=0, expert_id=23) is True


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_zero_sync_lazy_cuda_event_promotion_no_host_synchronize(tmp_path: Path) -> None:
    slab_dir = tmp_path / "lazy_event.zmoe"
    _build_synthetic_hybrid_slab(slab_dir, num_layers=2, num_experts=8, top_k=2, has_engram_ple=False)
    model = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=0.0001, cold_ssd=False, backend="torch", device="cpu")
    # Configure layer 0 & 1 banks as simulated host-backed cold UVA (`tier_map <= -2`, `_zmoe_host` attached)
    for l_idx, blk in enumerate(model.blocks):
        bank = blk.moe.cuda_bank
        assert bank is not None
        n_e = model.manifest.num_experts
        model.pool.tier_map[l_idx][:] = np.array([-(i + 2) for i in range(n_e)], dtype=np.int32)
        bank.tier_map = torch.as_tensor(model.pool.tier_map[l_idx], dtype=torch.int32)
        bank.has_cold = True
        k, n = bank.hidden_dim, bank.inter_dim
        bank.cold_w13 = torch.ones((n_e, 2 * n, k // 16), dtype=torch.int32)
        bank.cold_s13 = torch.ones((n_e, 2 * n, k // 64), dtype=torch.float16)
        bank.cold_z13 = torch.zeros((n_e, 2 * n, k // 64), dtype=torch.float16)
        bank.cold_w2 = torch.ones((n_e, k, n // 16), dtype=torch.int32)
        bank.cold_s2 = torch.ones((n_e, k, n // 64), dtype=torch.float16)
        bank.cold_z2 = torch.zeros((n_e, k, n // 64), dtype=torch.float16)
        for attr in ("cold_w13", "cold_s13", "cold_z13", "cold_w2", "cold_s2", "cold_z2"):
            t = getattr(bank, attr)
            t._zmoe_host = t.clone()
        model.pool.warm_slot_owner[l_idx] = list(range(n_e))
        blk.moe.use_cuda_uva_for_warm = True
        assert bank.enable_cold_cache(4) is True

    class _NoSyncStream:
        def synchronize(self) -> None:
            raise AssertionError("blocking stream.synchronize() is strictly forbidden!")

        def wait_stream(self, _other: Any) -> None:
            return None

    class _FakeCudaEvent:
        def __init__(self) -> None:
            self.ready = False
            self.recorded = False

        def record(self, _stream: Any = None) -> None:
            self.recorded = True

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            raise AssertionError("blocking event.synchronize() is strictly forbidden!")

    events: list[_FakeCudaEvent] = []

    def _make_ev() -> _FakeCudaEvent:
        ev = _FakeCudaEvent()
        events.append(ev)
        return ev

    from contextlib import nullcontext

    with (
        patch("torch.cuda.Stream", return_value=_NoSyncStream()),
        patch("torch.cuda.stream", side_effect=lambda _s: nullcontext()),
        patch("torch.cuda.current_stream", return_value=_NoSyncStream()),
    ):
        model._cuda_event_factory = _make_ev
        assert model.enable_selective_cold_cache(cache_cap=4) is True

        # Enqueue cold promotion for expert 2 on layer 0 -> event not ready yet!
        copied = model.prefetch_cold_experts_by_layer({0: [2]})
        assert copied == 1
        assert len(events) == 1 and events[0].recorded is True
        bank0 = model.blocks[0].moe.cuda_bank
        assert bank0 is not None
        # Must NOT be published in cache_map yet while event.query() is False!
        assert int(bank0.cache_map[2].item()) == -1
        assert int(model._cold_cache_map_cpu[0][2].item()) == -1

        # Token boundary while DMA still in flight -> still unpublished, 0 sync stalls
        assert model.poll_ready_cold_promotions() == 0
        assert int(bank0.cache_map[2].item()) == -1

        # DMA completes before next token boundary -> event.query() == True -> published!
        events[0].ready = True
        assert model.poll_ready_cold_promotions() == 1
        slot_2 = int(bank0.cache_map[2].item())
        assert slot_2 >= 0
        assert int(model._cold_cache_map_cpu[0][2].item()) == slot_2

        # Saturate all 4 slots with new in-flight DMAs while events remain unready:
        # 5th expert must NOT overwrite an in-flight slot!
        assert model.prefetch_cold_experts_by_layer({0: [0, 1, 3, 5]}) == 4
        assert model.prefetch_cold_experts_by_layer({0: [4]}) == 0
        for ev in events[1:]:
            ev.ready = True
        assert model.poll_ready_cold_promotions() == 4
        assert model.prefetch_cold_experts_by_layer({0: [4]}) == 1


def test_class_lru_crf_decays_stale_experts_after_half_life() -> None:
    from zeromoe.models.cold_prefetch import ClassLruColdCache

    cache = ClassLruColdCache(num_layers=1, capacity_per_layer=2, half_life=128.0)
    for s in range(1, 20, 2):
        cache.record_access(layer=0, expert_id=5, step=s)
    assert cache.expert_class(layer=0, expert_id=5, step=19) >= 4
    # After 4 half-lives (512 steps) without access, stale expert 5 decays back to class 0
    assert cache.expert_class(layer=0, expert_id=5, step=19 + 512) == 0
    cache.record_access(layer=0, expert_id=6, step=531)
    cache.record_access(layer=0, expert_id=7, step=532)
    assert cache.is_resident(layer=0, expert_id=5) is False
    assert cache.is_resident(layer=0, expert_id=6) is True
    assert cache.is_resident(layer=0, expert_id=7) is True


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_layer_group_ram_offload_prefill_parity_and_no_token_thrash(tmp_path: Path) -> None:
    slab_dir = tmp_path / "lg_prefill.zmoe"
    _build_synthetic_hybrid_slab(slab_dir, num_layers=6, num_experts=8, top_k=2, has_engram_ple=True)

    ref_model = HybridMoEModel.from_zmoe(
        slab_dir, memory_budget_gb=4.0, policy="strict-int4", backend="torch", device="cpu"
    )
    off_model = HybridMoEModel.from_zmoe(
        slab_dir, memory_budget_gb=4.0, policy="strict-int4", backend="torch", device="cpu"
    )

    prompt = [(i * 7 + 3) % 96 for i in range(60)]
    ref_logits, ref_hidden = ref_model.forward_with_hidden(prompt)

    stage_counts: dict[int, int] = {}

    def _on_stage(l_idx: int) -> None:
        stage_counts[l_idx] = stage_counts.get(l_idx, 0) + 1

    off_logits, off_hidden = off_model.forward_prefill_chunked_ram_offload(
        prompt,
        layer_group=4,
        sub_chunk_size=20,
        _stage_hook=_on_stage,
    )
    assert torch.allclose(ref_logits, off_logits, atol=1e-4)
    assert torch.allclose(ref_hidden, off_hidden, atol=1e-4)
    # 60 tokens / 20 sub_chunk_size = 3 sub-chunks, yet each of the 6 layers is staged strictly ONCE (not 3x6=18)!
    assert stage_counts == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1}

    # Verify subsequent decode token matches (KV cache + GDN recurrent state + token_history 100% intact)
    ref_next, _ = ref_model.forward_with_hidden([42])
    off_next, _ = off_model.forward_with_hidden([42])
    assert torch.allclose(ref_next, off_next, atol=1e-4)
