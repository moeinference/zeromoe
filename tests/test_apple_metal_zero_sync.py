"""Milestone 2 Task 11: Zero-Sync Apple Silicon Decode (`0` Intermediate `mx.eval()` Walls).

Verifies:
1. In-kernel `(q_hi << 2) | q_lo` register merge in Apple Metal (`M=1` `per_slot`, `M>=2` `octa_dedup`,
   and `M>=4` `simdgroup_matrix`) reading static `cold_w*` + `cold_lo_w*` + `lo_slot_map` (`-1` -> unbiased
   `+1.5 * scale` `Hi`-only reconstruction) with `0` intermediate `mx.eval()` and `0` `mx.concatenate()`.
2. Persistent 16KB-page-aligned Rust `PyArenaMetadataRing` shared zero-copy via `mx.from_dlpack` (`0` per-layer
   `mx.array` metadata uploads), `MTLSharedEvent` + atomic epoch completion in `PyDirectArenaPrefetcher`,
   and `0` intermediate `mx.eval()` on 100%-resident `DirectArena` cache-hit layers.
3. Fused Metal `W2` `slot_sum + gated/ungated shared_expert_add (+ residual)` epilogue.
4. SLRU prefill probation (`is_prefill=True`) capping cold prefill hits at probation weight `1` inside
   `_direct_probation` so prompt bursts never evict protected hot decode experts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe import py_dequant_cold_hi2_g64, py_dequant_int4_g64, py_merge_hi_lo_to_int4, py_pack_2plus2_g64
from zeromoe.blocks import MoERouter, SharedExpertFFN, TieredMoELayer
from zeromoe.checkpoints import convert_hf_checkpoint_to_zmoe
from zeromoe.kernels import HAS_MLX, build_metal_bank_from_numpy, metal_moe_2plus2_forward
from zeromoe.kernels import apple_metal_moe as metal_mod
from zeromoe.models import HybridMoEModel
from zeromoe.runtime.expert_pool import TieredExpertPool


def _numpy_moe_ref(
    x: np.ndarray,
    ids: np.ndarray,
    scores: np.ndarray,
    deq_w13: list[np.ndarray],
    deq_w2: list[np.ndarray],
    n_dim: int,
) -> np.ndarray:
    m_tok, k_dim = x.shape
    out = np.zeros((m_tok, k_dim), dtype=np.float32)
    for m in range(m_tok):
        for s in range(ids.shape[1]):
            eid = int(ids[m, s])
            sc = float(scores[m, s])
            if eid < 0 or sc == 0.0:
                continue
            gu = deq_w13[eid] @ x[m]
            gate, up = gu[:n_dim], gu[n_dim:]
            act = (gate / (1.0 + np.exp(-gate))) * up
            out[m] += (deq_w2[eid] @ act) * sc
    return out


def _build_mixed_nested_bank_and_ref(
    num_e: int,
    k_dim: int,
    n_dim: int,
    is_hot_mask: np.ndarray,
    cold_has_lo_mask: np.ndarray,
) -> tuple[Any, list[np.ndarray], list[np.ndarray]]:
    """Build a `Metal2Plus2LayerBank` with Hot-4b, Cold `Hi+Lo` (exact 4b), and Cold `Hi`-only (`+1.5*s`)."""
    import mlx.core as mx

    rng = np.random.default_rng(20261213)
    hot_list = []
    cold_list = []
    lo_list = []
    lo_slot_map = np.full((num_e,), -1, dtype=np.int32)
    deq_w13: list[np.ndarray] = []
    deq_w2: list[np.ndarray] = []

    c_idx = 0
    for e in range(num_e):
        w13 = (rng.standard_normal((2 * n_dim, k_dim)) * 0.06).astype(np.float32)
        w2 = (rng.standard_normal((k_dim, n_dim)) * 0.06).astype(np.float32)
        hi13, lo13, s13, z13 = py_pack_2plus2_g64(w13.tobytes(), 2 * n_dim, k_dim)
        hi2, lo2, s2, z2 = py_pack_2plus2_g64(w2.tobytes(), k_dim, n_dim)

        if is_hot_mask[e]:
            q4_13 = py_merge_hi_lo_to_int4(hi13, lo13)
            q4_2 = py_merge_hi_lo_to_int4(hi2, lo2)
            hot_list.append(
                (
                    np.frombuffer(q4_13, dtype=np.uint32).reshape(2 * n_dim, k_dim // 8),
                    np.frombuffer(s13, dtype=np.float16).reshape(2 * n_dim, k_dim // 64),
                    np.frombuffer(z13, dtype=np.float16).reshape(2 * n_dim, k_dim // 64),
                    np.frombuffer(q4_2, dtype=np.uint32).reshape(k_dim, n_dim // 8),
                    np.frombuffer(s2, dtype=np.float16).reshape(k_dim, n_dim // 64),
                    np.frombuffer(z2, dtype=np.float16).reshape(k_dim, n_dim // 64),
                )
            )
            deq_w13.append(
                np.frombuffer(py_dequant_int4_g64(q4_13, s13, z13, 2 * n_dim, k_dim), dtype=np.float32).reshape(
                    2 * n_dim, k_dim
                )
            )
            deq_w2.append(
                np.frombuffer(py_dequant_int4_g64(q4_2, s2, z2, k_dim, n_dim), dtype=np.float32).reshape(k_dim, n_dim)
            )
        else:
            cold_list.append(
                (
                    np.frombuffer(hi13, dtype=np.uint32).reshape(2 * n_dim, k_dim // 16),
                    np.frombuffer(s13, dtype=np.float16).reshape(2 * n_dim, k_dim // 64),
                    np.frombuffer(z13, dtype=np.float16).reshape(2 * n_dim, k_dim // 64),
                    np.frombuffer(hi2, dtype=np.uint32).reshape(k_dim, n_dim // 16),
                    np.frombuffer(s2, dtype=np.float16).reshape(k_dim, n_dim // 64),
                    np.frombuffer(z2, dtype=np.float16).reshape(k_dim, n_dim // 64),
                )
            )
            if cold_has_lo_mask[c_idx]:
                lo_slot_map[e] = len(lo_list)
                lo_list.append(
                    (
                        np.frombuffer(lo13, dtype=np.uint32).reshape(2 * n_dim, k_dim // 16),
                        np.frombuffer(lo2, dtype=np.uint32).reshape(k_dim, n_dim // 16),
                    )
                )
                q4_13 = py_merge_hi_lo_to_int4(hi13, lo13)
                q4_2 = py_merge_hi_lo_to_int4(hi2, lo2)
                deq_w13.append(
                    np.frombuffer(py_dequant_int4_g64(q4_13, s13, z13, 2 * n_dim, k_dim), dtype=np.float32).reshape(
                        2 * n_dim, k_dim
                    )
                )
                deq_w2.append(
                    np.frombuffer(py_dequant_int4_g64(q4_2, s2, z2, k_dim, n_dim), dtype=np.float32).reshape(
                        k_dim, n_dim
                    )
                )
            else:
                deq_w13.append(
                    np.frombuffer(py_dequant_cold_hi2_g64(hi13, s13, z13, 2 * n_dim, k_dim), dtype=np.float32).reshape(
                        2 * n_dim, k_dim
                    )
                )
                deq_w2.append(
                    np.frombuffer(py_dequant_cold_hi2_g64(hi2, s2, z2, k_dim, n_dim), dtype=np.float32).reshape(
                        k_dim, n_dim
                    )
                )
            c_idx += 1

    bank = build_metal_bank_from_numpy(is_hot_mask, hot_list, cold_list, k_dim, n_dim, sync_eval=True)
    bank.has_nested_lo = len(lo_list) > 0
    bank.lo_slot_map = mx.array(lo_slot_map, dtype=mx.int32)
    if lo_list:
        bank.cold_lo_w13 = mx.array(np.stack([it[0] for it in lo_list], axis=0))
        bank.cold_lo_w2 = mx.array(np.stack([it[1] for it in lo_list], axis=0))
        mx.eval(bank.lo_slot_map, bank.cold_lo_w13, bank.cold_lo_w2)
    return bank, deq_w13, deq_w2


def _build_tiny_multilayer_hf_zmoe(tmp_path: Path, *, num_layers: int = 3, num_e: int = 8) -> Path:
    hf_dir = tmp_path / "hf_multi"
    hf_dir.mkdir()
    k_dim, n_dim, top_k = 128, 64, 4
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "num_hidden_layers": num_layers,
                "num_experts": num_e,
                "num_experts_per_tok": top_k,
                "hidden_size": k_dim,
                "moe_intermediate_size": n_dim,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
            }
        ),
        encoding="utf-8",
    )
    rng = np.random.default_rng(909)
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((64, k_dim)) * 0.05).astype(np.float16),
        "model.norm.weight": np.ones((k_dim,), dtype=np.float16),
        "lm_head.weight": (rng.standard_normal((64, k_dim)) * 0.05).astype(np.float16),
    }
    for l_i in range(num_layers):
        lp = f"model.layers.{l_i}."
        tensors[lp + "input_layernorm.weight"] = np.ones((k_dim,), dtype=np.float16)
        tensors[lp + "post_attention_layernorm.weight"] = np.ones((k_dim,), dtype=np.float16)
        tensors[lp + "self_attn.q_proj.weight"] = (rng.standard_normal((k_dim, k_dim)) * 0.05).astype(np.float16)
        tensors[lp + "self_attn.k_proj.weight"] = (rng.standard_normal((64, k_dim)) * 0.05).astype(np.float16)
        tensors[lp + "self_attn.v_proj.weight"] = (rng.standard_normal((64, k_dim)) * 0.05).astype(np.float16)
        tensors[lp + "self_attn.o_proj.weight"] = (rng.standard_normal((k_dim, k_dim)) * 0.05).astype(np.float16)
        tensors[lp + "mlp.gate.weight"] = (rng.standard_normal((num_e, k_dim)) * 0.25).astype(np.float16)
        for e in range(num_e):
            ep = f"{lp}mlp.experts.{e}."
            tensors[ep + "gate_proj.weight"] = (rng.standard_normal((n_dim, k_dim)) * 0.07).astype(np.float16)
            tensors[ep + "up_proj.weight"] = (rng.standard_normal((n_dim, k_dim)) * 0.07).astype(np.float16)
            tensors[ep + "down_proj.weight"] = (rng.standard_normal((k_dim, n_dim)) * 0.07).astype(np.float16)
    save_file(tensors, str(hf_dir / "model.safetensors"))
    slab_dir = tmp_path / "multi.zmoe"
    convert_hf_checkpoint_to_zmoe(hf_dir, slab_dir)
    return slab_dir


@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX Metal required")
@pytest.mark.parametrize("m_tok", [1, 5])
def test_profile_n_multi_layer_forward_zero_intermediate_mx_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    m_tok: int,
) -> None:
    """Assert `0` intermediate `mx.eval()` calls inside `forward_with_hidden` on multi-layer `Profile N`."""
    import mlx.core as mx

    assert not hasattr(metal_mod, "_materialize_nested_active_metal_bank"), (
        "_materialize_nested_active_metal_bank must be eliminated in favor of in-kernel (q_hi << 2) | q_lo merge"
    )

    slab_dir = tmp_path / f"qwen4_zerosync_m{m_tok}.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    model_l = HybridMoEModel.from_zmoe(slab_dir, profile="L", memory_budget_gb=4.0, backend="mlx")
    model_n = HybridMoEModel.from_zmoe(
        slab_dir,
        profile="N",
        memory_budget_gb=4.0,
        mix_hbm_hot_ratio=0.25,
        backend="mlx",
    )
    assert model_n.is_nested_4bit is True
    assert len(model_n.blocks) >= 4

    tokens = [11, 23, 37, 41, 53][:m_tok]
    ref_logits, _ = model_l.forward_with_hidden(tokens)
    mx.eval(ref_logits)
    ref_np = np.asarray(ref_logits, dtype=np.float32)

    orig_eval = mx.eval
    eval_calls = 0

    def _counted_eval(*args: Any, **kwargs: Any) -> Any:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _counted_eval)

    logits_n, hidden_n = model_n.forward_with_hidden(tokens)
    assert eval_calls == 0, f"Expected 0 intermediate mx.eval() calls in forward_with_hidden, got {eval_calls}"

    # Single caller end-of-step mx.eval(logits)
    mx.eval(logits_n, hidden_n)
    assert eval_calls == 1

    got_np = np.asarray(logits_n, dtype=np.float32)
    max_diff = float(np.max(np.abs(got_np - ref_np)))
    assert max_diff < 1e-3, f"Profile N M={m_tok} drifted from exact INT4 Profile L: max_diff={max_diff}"


@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX Metal required")
@pytest.mark.parametrize("all_lo_resident", [True, False])
@pytest.mark.parametrize("m_tok", [1, 5])
def test_in_kernel_2plus2_lo_slot_map_exact_and_mixed_hi_fallback(
    monkeypatch: pytest.MonkeyPatch,
    all_lo_resident: bool,
    m_tok: int,
) -> None:
    """Verify `< 1e-3` match for both 100% `lo`-resident and mixed `lo`-resident + `Hi`-only (`-1`) across M=1,5."""
    import mlx.core as mx

    num_e, k_dim, n_dim, top_k = 12, 256, 128, 4
    is_hot = np.array([True, False, False, True, False, False, True, False, False, False, True, False])
    n_cold = int(np.count_nonzero(~is_hot))
    if all_lo_resident:
        cold_has_lo = np.ones((n_cold,), dtype=bool)
    else:
        # Half of cold experts have Lo resident (exact 4-bit), half have lo_slot_map == -1 (unbiased +1.5*s Hi-only)
        cold_has_lo = np.array([(i % 2) == 0 for i in range(n_cold)], dtype=bool)

    bank, deq_w13, deq_w2 = _build_mixed_nested_bank_and_ref(num_e, k_dim, n_dim, is_hot, cold_has_lo)

    rng = np.random.default_rng(700 + m_tok + int(all_lo_resident) * 17)
    x_np = (rng.standard_normal((m_tok, k_dim)) * 0.45).astype(np.float16)
    ids_np = np.zeros((m_tok, top_k), dtype=np.int32)
    for m in range(m_tok):
        # Guarantee every token touches hot, lo-resident cold, AND lo-missing (-1) cold experts
        ids_np[m] = np.array([(3 * m + s * 2 + 1) % num_e for s in range(top_k)], dtype=np.int32)
    if m_tok >= 3:
        # Force duplicate cold expert across multiple tokens to exercise octa_dedup coalescing!
        ids_np[1, 0] = 1
        ids_np[2, 0] = 1
        ids_np[0, -1] = -1
    sc_np = np.full((m_tok, top_k), 0.25, dtype=np.float16)
    if m_tok >= 3:
        sc_np[0, -1] = 0.0

    ref = _numpy_moe_ref(x_np.astype(np.float32), ids_np, sc_np.astype(np.float32), deq_w13, deq_w2, n_dim)

    x_mx = mx.array(x_np)
    ids_mx = mx.array(ids_np)
    sc_mx = mx.array(sc_np)
    mx.eval(x_mx, ids_mx, sc_mx)

    orig_eval = mx.eval
    orig_concat = mx.concatenate
    eval_calls = 0
    concat_calls = 0

    def _no_eval(*args: Any, **kwargs: Any) -> Any:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    def _no_concat(*args: Any, **kwargs: Any) -> Any:
        nonlocal concat_calls
        concat_calls += 1
        return orig_concat(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _no_eval)
    monkeypatch.setattr(mx, "concatenate", _no_concat)

    y_mx = metal_moe_2plus2_forward(x_mx, ids_mx, sc_mx, bank)
    assert eval_calls == 0, f"Expected 0 mx.eval in metal_moe_2plus2_forward, got {eval_calls}"
    assert concat_calls == 0, f"Expected 0 mx.concatenate in metal_moe_2plus2_forward, got {concat_calls}"

    orig_eval(y_mx)
    y_np = np.asarray(y_mx, dtype=np.float32)
    denom = max(1.0, float(np.max(np.abs(ref))))
    rel_err = float(np.max(np.abs(y_np - ref))) / denom
    assert rel_err < 1e-3, f"In-kernel 2+2 mismatch (all_lo={all_lo_resident}, M={m_tok}): rel_err={rel_err}"


@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX Metal required")
@pytest.mark.parametrize("gated_shared", [False, True])
@pytest.mark.parametrize("m_tok", [1, 5])
def test_fused_metal_w2_slot_sum_and_shared_expert_epilogue(
    monkeypatch: pytest.MonkeyPatch,
    gated_shared: bool,
    m_tok: int,
) -> None:
    """Verify fused `slot_sum + shared_expert_add` epilogue matches reference with `0` intermediate `mx.eval`."""
    import mlx.core as mx

    num_e, k_dim, n_dim, top_k = 8, 256, 128, 4
    is_hot = np.array([True, False, True, False, False, True, False, True])
    cold_has_lo = np.array([True, False, True, False])
    bank, deq_w13, deq_w2 = _build_mixed_nested_bank_and_ref(num_e, k_dim, n_dim, is_hot, cold_has_lo)

    rng = np.random.default_rng(314 + m_tok + int(gated_shared))
    x_np = (rng.standard_normal((m_tok, k_dim)) * 0.4).astype(np.float16)
    ids_np = rng.integers(0, num_e, size=(m_tok, top_k), dtype=np.int32)
    sc_np = np.full((m_tok, top_k), 0.25, dtype=np.float16)
    sh_raw_np = (rng.standard_normal((m_tok, k_dim)) * 0.3).astype(np.float16)
    gate_np = (rng.standard_normal((m_tok, 1)) * 0.8).astype(np.float16) if gated_shared else None

    routed_ref = _numpy_moe_ref(x_np.astype(np.float32), ids_np, sc_np.astype(np.float32), deq_w13, deq_w2, n_dim)
    if gate_np is not None:
        g_sig = 1.0 / (1.0 + np.exp(-gate_np.astype(np.float32)))
        total_ref = routed_ref + sh_raw_np.astype(np.float32) * g_sig
    else:
        total_ref = routed_ref + sh_raw_np.astype(np.float32)

    x_mx = mx.array(x_np)
    ids_mx = mx.array(ids_np)
    sc_mx = mx.array(sc_np)
    sh_mx = mx.array(sh_raw_np)
    gate_mx = mx.array(gate_np) if gate_np is not None else None
    mx.eval(*([x_mx, ids_mx, sc_mx, sh_mx] + ([gate_mx] if gate_mx is not None else [])))

    orig_eval = mx.eval
    eval_calls = 0

    def _no_eval(*args: Any, **kwargs: Any) -> Any:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _no_eval)

    y_fused = metal_moe_2plus2_forward(
        x_mx,
        ids_mx,
        sc_mx,
        bank,
        shared_out=sh_mx,
        shared_gate_logit=gate_mx,
    )
    assert eval_calls == 0
    orig_eval(y_fused)

    got_np = np.asarray(y_fused, dtype=np.float32)
    denom = max(1.0, float(np.max(np.abs(total_ref))))
    rel_err = float(np.max(np.abs(got_np - total_ref))) / denom
    assert rel_err < 1e-3, f"Fused W2 epilogue mismatch: rel_err={rel_err}"


@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX Metal required")
def test_arena_shared_metadata_ring_zero_uploads_and_zero_eval_on_resident_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero-copy `PyArenaMetadataRing` (`0` `mx.array` uploads) and `0` `mx.eval` on 100%-resident hits."""
    import mlx.core as mx

    from zeromoe._rs import PyArenaMetadataRing
    from zeromoe.kernels.apple_metal_arena_moe import metal_moe_2plus2_arena_forward

    slab_dir = _build_tiny_multilayer_hf_zmoe(tmp_path, num_layers=3, num_e=8)
    k_dim, n_dim, top_k = 128, 64, 4
    rng = np.random.default_rng(404)

    pool_ref = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=2,
        warm_slots_per_layer=2,
        use_direct_arena=False,
        nocache_ssd=True,
    )
    pool_dir = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=2,
        warm_slots_per_layer=2,
        use_direct_arena=True,
        direct_arena_slots=32,
        nocache_ssd=True,
    )

    # Verify page-aligned Rust metadata ring + mx.from_dlpack zero-copy view
    assert isinstance(pool_dir.arena_meta_ring, PyArenaMetadataRing)
    assert pool_dir.arena_meta_ring.ptr_address() % 16384 == 0
    meta_mx = mx.from_dlpack(pool_dir.arena_meta_u32_view)
    arena_mx = mx.from_dlpack(pool_dir.direct_arena_u32_view)

    # Verify DirectArenaPrefetcher atomic / MTLSharedEvent completion signaling
    assert pool_dir.direct_prefetcher is not None
    sub_cnt = pool_dir.submit_direct_prefetch(0, [4, 5, 6, 7])
    assert sub_cnt > 0
    pool_dir.wait_direct_prefetch()
    assert pool_dir.direct_prefetcher.is_complete() is True
    assert pool_dir.direct_prefetcher.completed_epoch() == pool_dir.direct_prefetcher.submitted_epoch()

    layers_ref: list[TieredMoELayer] = []
    layers_dir: list[TieredMoELayer] = []
    for l_i in range(3):
        rw = (rng.standard_normal((8, k_dim)) * 0.25).astype(np.float32)
        sw13 = (rng.standard_normal((2 * n_dim, k_dim)) * 0.05).astype(np.float16)
        sw2 = (rng.standard_normal((k_dim, n_dim)) * 0.05).astype(np.float16)
        layers_ref.append(
            TieredMoELayer(
                layer_idx=l_i,
                router=MoERouter(rw, top_k=top_k, backend="mlx"),
                pool=pool_ref,
                shared_expert=SharedExpertFFN(sw13, sw2, backend="mlx"),
                backend="mlx",
            )
        )
        layers_dir.append(
            TieredMoELayer(
                layer_idx=l_i,
                router=MoERouter(rw, top_k=top_k, backend="mlx"),
                pool=pool_dir,
                shared_expert=SharedExpertFFN(sw13, sw2, backend="mlx"),
                backend="mlx",
                direct_arena_mx=arena_mx,
            )
        )

    # Check direct `metal_moe_2plus2_arena_forward` with `meta_ring` performs ZERO `mx.array(...)` uploads!
    x_test = mx.array((rng.standard_normal((5, k_dim)) * 0.4).astype(np.float16))
    mx.eval(x_test)
    ids_raw = np.array([[0, 1, 4, 5], [2, 3, 6, 7], [0, 4, 6, 7], [1, 2, 5, 7], [3, 4, 5, 6]], dtype=np.int32)
    w_raw = np.full((5, top_k), 0.25, dtype=np.float32)
    enc_ids, res_w = pool_dir.resolve_step_experts_direct_arena(0, ids_raw, w_raw)

    # Pre-warm params cache for this shape, then assert 0 mx.array() allocations during arena forward!
    _ = metal_moe_2plus2_arena_forward(
        x_test,
        enc_ids,
        res_w,
        layers_dir[0].metal_bank,  # type: ignore[arg-type]
        arena_mx,
        pool_dir.direct_arena_stride_u32,
        meta_ring=pool_dir.arena_meta_ring,
        meta_ring_mx=meta_mx,
        layer_idx=0,
    )
    mx.eval(_)

    orig_mx_array = mx.array
    array_uploads = 0

    def _counted_mx_array(*args: Any, **kwargs: Any) -> Any:
        nonlocal array_uploads
        array_uploads += 1
        return orig_mx_array(*args, **kwargs)

    monkeypatch.setattr(mx, "array", _counted_mx_array)
    y_ring = metal_moe_2plus2_arena_forward(
        x_test,
        enc_ids,
        res_w,
        layers_dir[0].metal_bank,  # type: ignore[arg-type]
        arena_mx,
        pool_dir.direct_arena_stride_u32,
        meta_ring=pool_dir.arena_meta_ring,
        meta_ring_mx=meta_mx,
        layer_idx=0,
    )
    monkeypatch.setattr(mx, "array", orig_mx_array)
    mx.eval(y_ring)
    assert array_uploads == 0, f"Expected 0 mx.array metadata uploads with shared ring, got {array_uploads}"

    # Warm all 3 layers' cold experts into DirectArena SLRU so every layer is 100% resident!
    all_ids = np.arange(8, dtype=np.int32).reshape(2, 4)
    all_w = np.full((2, 4), 0.25, dtype=np.float32)
    for l_i in range(3):
        pool_dir.resolve_step_experts_direct_arena(l_i, all_ids, all_w)
        assert pool_dir.layer_is_fully_arena_resident(l_i) is True

    # Run a 3-layer forward chain: first against reference, then with mx.eval counted on DirectArena!
    x_in = mx.array((rng.standard_normal((2, k_dim)) * 0.45).astype(np.float16))
    mx.eval(x_in)

    h_ref = x_in
    for lyr in layers_ref:
        h_ref = lyr.forward(h_ref)
    mx.eval(h_ref)
    ref_out_np = np.asarray(h_ref, dtype=np.float32)

    # Warm LUT upload once, then verify steady 100%-resident multi-layer decode executes ZERO intermediate mx.eval()!
    h_warm = x_in
    for lyr in layers_dir:
        h_warm = lyr.forward(h_warm)
    mx.eval(h_warm)

    bytes_before = pool_dir.telemetry.nvme_bytes_read
    orig_eval = mx.eval
    eval_calls = 0

    def _counted_eval(*args: Any, **kwargs: Any) -> Any:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _counted_eval)

    h_dir = x_in
    for lyr in layers_dir:
        h_dir = lyr.forward(h_dir)
    assert eval_calls == 0, f"Expected 0 intermediate mx.eval() on 100%-resident DirectArena layers, got {eval_calls}"

    orig_eval(h_dir)
    assert pool_dir.telemetry.nvme_bytes_read == bytes_before
    dir_out_np = np.asarray(h_dir, dtype=np.float32)
    max_diff = float(np.max(np.abs(dir_out_np - ref_out_np)))
    assert max_diff < 1e-2, f"DirectArena 3-layer resident chain mismatch: max_diff={max_diff}"


def test_slru_prefill_probation_protects_hot_decode_experts(tmp_path: Path) -> None:
    """Verify `is_prefill=True` caps cold prefill hits at weight `1` in probation without evicting protected decode."""
    slab_dir = _build_tiny_multilayer_hf_zmoe(tmp_path, num_layers=1, num_e=16)

    # 0 hot, 0 warm, 8 DirectArena slots -> 100% of experts live in SLRU DirectArena (6 protected + 2 probation)
    pool = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=0,
        warm_slots_per_layer=0,
        use_direct_arena=True,
        direct_arena_slots=8,
        nocache_ssd=True,
    )

    hot_decode_eids = [0, 1, 2, 3]
    # Simulate decode steps accessing hot_decode_eids 4 times each (promotes all 4 into _direct_protected!)
    for _ in range(4):
        ids = np.array([hot_decode_eids], dtype=np.int32)
        w = np.full((1, 4), 0.25, dtype=np.float32)
        pool.resolve_step_experts_direct_arena(0, ids, w, is_prefill=False)

    for e in hot_decode_eids:
        assert (0, e) in pool._direct_protected, f"Hot decode expert {e} should be in _direct_protected"
        assert pool.lfu.layer_counts(0)[e] == 4

    # Now flood with a heavy multi-chunk prompt prefill burst touching cold experts 4..15, each repeated 20x!
    for chunk_eids in ([4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [8, 9, 10, 11]):
        burst_ids = np.tile(np.array([chunk_eids], dtype=np.int32), (20, 1))
        burst_w = np.full((20, 4), 0.25, dtype=np.float32)
        pool.resolve_step_experts_direct_arena(0, burst_ids, burst_w, is_prefill=True)

    # 1. Every single protected hot decode expert MUST remain protected and un-evicted!
    for e in hot_decode_eids:
        assert (0, e) in pool._direct_protected, (
            f"Protected hot decode expert {e} was evicted by prefill burst!"
        )

    # 2. Every cold prefill burst expert MUST have probation LFU weight == 1 (never inflated to 20 or 40)
    #    and MUST NOT have entered _direct_protected!
    lfu_counts = pool.lfu.layer_counts(0)
    for cold_e in range(4, 16):
        assert lfu_counts[cold_e] == 1, (
            f"Cold prefill expert {cold_e} LFU count inflated to {lfu_counts[cold_e]} instead of probation weight 1"
        )
        assert int(pool._lfu_np[0, cold_e]) == 1
        assert (0, cold_e) not in pool._direct_protected, (
            f"Cold prefill expert {cold_e} polluted _direct_protected during prefill!"
        )


@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX Metal required")
@pytest.mark.parametrize("all_lo_resident", [True, False])
def test_simdgroup_matrix_in_kernel_2plus2_lo_slot_map(
    monkeypatch: pytest.MonkeyPatch,
    all_lo_resident: bool,
) -> None:
    """Verify `simdgroup_matrix` `M=5` path performs in-kernel `2+2` merge with `0` `mx.eval`/`mx.concatenate`."""
    import mlx.core as mx

    num_e, k_dim, n_dim, top_k, m_tok = 8, 256, 128, 4, 5
    is_hot = np.array([True, False, False, True, False, False, True, False])
    cold_has_lo = np.ones((5,), dtype=bool) if all_lo_resident else np.array([True, False, True, False, True])
    bank, deq_w13, deq_w2 = _build_mixed_nested_bank_and_ref(num_e, k_dim, n_dim, is_hot, cold_has_lo)

    rng = np.random.default_rng(808 + int(all_lo_resident))
    x_np = (rng.standard_normal((m_tok, k_dim)) * 0.4).astype(np.float16)
    ids_np = np.array([[0, 1, 2, 3], [1, 2, 4, 5], [3, 4, 6, 7], [0, 2, 5, 7], [1, 3, 4, 6]], dtype=np.int32)
    sc_np = np.full((m_tok, top_k), 0.25, dtype=np.float16)
    ref = _numpy_moe_ref(x_np.astype(np.float32), ids_np, sc_np.astype(np.float32), deq_w13, deq_w2, n_dim)

    x_mx, ids_mx, sc_mx = mx.array(x_np), mx.array(ids_np), mx.array(sc_np)
    mx.eval(x_mx, ids_mx, sc_mx)

    orig_eval = mx.eval
    eval_calls = 0

    def _no_eval(*args: Any, **kwargs: Any) -> Any:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _no_eval)
    y_mx = metal_moe_2plus2_forward(x_mx, ids_mx, sc_mx, bank, use_simdgroup_matrix=True)
    assert eval_calls == 0
    orig_eval(y_mx)
    rel_err = float(np.max(np.abs(np.asarray(y_mx, dtype=np.float32) - ref))) / max(1.0, float(np.max(np.abs(ref))))
    assert rel_err < 1e-3


@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX Metal required")
@pytest.mark.parametrize("m_tok", [600, 1025])
def test_direct_arena_multichunk_prefill_does_not_overwrite_metadata_ring(
    tmp_path: Path,
    m_tok: int,
) -> None:
    """Verify `m_tok > 512` cold-miss `DirectArena` prefill on `layer_idx=1` matches reference (`max_diff < 1e-3`)."""
    import mlx.core as mx

    slab_dir = _build_tiny_multilayer_hf_zmoe(tmp_path, num_layers=3, num_e=8)
    k_dim, n_dim, top_k = 128, 64, 4
    rng = np.random.default_rng(600 + m_tok)

    pool_ref = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=2,
        warm_slots_per_layer=2,
        use_direct_arena=False,
        nocache_ssd=True,
    )
    pool_dir = TieredExpertPool(
        slab_dir,
        hot_slots_per_layer=2,
        warm_slots_per_layer=2,
        use_direct_arena=True,
        direct_arena_slots=32,
        nocache_ssd=True,
    )
    arena_mx = mx.from_dlpack(pool_dir.direct_arena_u32_view)

    rw = (rng.standard_normal((8, k_dim)) * 0.25).astype(np.float32)
    sw13 = (rng.standard_normal((2 * n_dim, k_dim)) * 0.05).astype(np.float16)
    sw2 = (rng.standard_normal((k_dim, n_dim)) * 0.05).astype(np.float16)

    lyr_ref = TieredMoELayer(
        layer_idx=1,
        router=MoERouter(rw, top_k=top_k, backend="mlx"),
        pool=pool_ref,
        shared_expert=SharedExpertFFN(sw13, sw2, backend="mlx"),
        backend="mlx",
    )
    lyr_dir = TieredMoELayer(
        layer_idx=1,
        router=MoERouter(rw, top_k=top_k, backend="mlx"),
        pool=pool_dir,
        shared_expert=SharedExpertFFN(sw13, sw2, backend="mlx"),
        backend="mlx",
        direct_arena_mx=arena_mx,
    )

    x_in = mx.array((rng.standard_normal((m_tok, k_dim)) * 0.4).astype(np.float16))
    mx.eval(x_in)

    y_ref = lyr_ref.forward(x_in)
    y_dir = lyr_dir.forward(x_in)
    mx.eval(y_ref, y_dir)

    max_diff = float(np.max(np.abs(np.asarray(y_dir, dtype=np.float32) - np.asarray(y_ref, dtype=np.float32))))
    assert max_diff < 1e-3, f"Multi-chunk m_tok={m_tok} DirectArena mismatch on layer_idx=1: max_diff={max_diff}"
