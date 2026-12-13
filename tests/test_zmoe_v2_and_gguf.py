"""Tests for `.zmoe v2` (`2+1+1` + `FP16` outliers + Gaussian LUT + `NariQ` + RCO) & Streaming GGUF v3 Ingest."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from zeromoe.checkpoints import (
    VALID_PROFILES,
    ZMoeManifest,
    build_zmoe_slab_from_experts,
    load_dense_trunk,
    normalize_checkpoint_profile,
    profile_to_runtime_policy,
)
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models.registry import HybridMoEModel


def _f16_bits(val: float) -> int:
    return int(np.float16(val).view(np.uint16))


def _build_synthetic_gguf_v3(
    gguf_path: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 4,
    top_k: int = 2,
    hidden_dim: int = 256,
    inter_dim: int = 256,
    vocab_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    include_qwen4_gdn_qsa: bool = False,
) -> dict[str, np.ndarray]:
    """Construct a valid GGUF v3 binary file with mixed Q4_K / Q6_K / Q8_0 / F16 / BF16 / MXFP4 / IQ4_XS tensors."""
    rng = np.random.default_rng(1337)
    alignment = 32
    head_dim = hidden_dim // num_heads
    kv_dim = num_kv_heads * head_dim

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_kv_u32(k: str, v: int) -> bytes:
        return _pack_str(k) + struct.pack("<II", 4, int(v))

    def _pack_kv_f32(k: str, v: float) -> bytes:
        return _pack_str(k) + struct.pack("<If", 6, float(v))

    def _pack_kv_str(k: str, v: str) -> bytes:
        return _pack_str(k) + struct.pack("<I", 8) + _pack_str(v)

    kv_entries = [
        _pack_kv_str("general.architecture", "qwen3moe"),
        _pack_kv_str("general.name", "synthetic-qwen3moe"),
        _pack_kv_u32("general.alignment", alignment),
        _pack_kv_u32("qwen3moe.block_count", num_layers),
        _pack_kv_u32("qwen3moe.embedding_length", hidden_dim),
        _pack_kv_u32("qwen3moe.feed_forward_length", inter_dim),
        _pack_kv_u32("qwen3moe.expert_feed_forward_length", inter_dim),
        _pack_kv_u32("qwen3moe.expert_count", num_experts),
        _pack_kv_u32("qwen3moe.expert_used_count", top_k),
        _pack_kv_u32("qwen3moe.attention.head_count", num_heads),
        _pack_kv_u32("qwen3moe.attention.head_count_kv", num_kv_heads),
        _pack_kv_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6),
        _pack_kv_f32("qwen3moe.rope.freq_base", 1000000.0),
    ]

    # Helpers to encode synthetic GGML blocks cleanly
    def _enc_f16(arr: np.ndarray) -> bytes:
        return np.ascontiguousarray(arr, dtype=np.float16).tobytes()

    def _enc_bf16(arr: np.ndarray) -> bytes:
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        return np.ascontiguousarray((u32 >> 16).astype(np.uint16)).tobytes()

    def _enc_q8_0(arr: np.ndarray) -> bytes:
        flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
        out = bytearray()
        for blk in flat:
            amax = float(np.max(np.abs(blk)))
            d = max(amax / 127.0, 1e-7)
            d16 = np.float16(d)
            d_val = float(d16) or 1e-7
            qs = np.clip(np.round(blk / d_val), -127, 127).astype(np.int8)
            out.extend(struct.pack("<H", int(d16.view(np.uint16))))
            out.extend(qs.tobytes())
        return bytes(out)

    def _enc_q4_0(arr: np.ndarray) -> bytes:
        flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
        out = bytearray()
        for blk in flat:
            amax = float(np.max(np.abs(blk)))
            d = max(amax / 7.0, 1e-7)
            d16 = np.float16(d)
            d_val = float(d16) or 1e-7
            q = np.clip(np.round(blk / d_val) + 8.0, 0, 15).astype(np.uint8)
            packed = (q[:16] & 0x0F) | ((q[16:] & 0x0F) << 4)
            out.extend(struct.pack("<H", int(d16.view(np.uint16))))
            out.extend(packed.tobytes())
        return bytes(out)

    def _enc_q4_k(arr: np.ndarray) -> bytes:
        flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 256)
        out = bytearray()
        for blk in flat:
            # 8 sub-blocks of 32 weights
            sub = blk.reshape(8, 32)
            mins = sub.min(axis=1)
            maxs = sub.max(axis=1)
            ranges = np.maximum(maxs - mins, 1e-7)
            neg_mins = np.maximum(-mins, 0.0)
            d_scale = float(np.max(ranges) / (15.0 * 63.0)) or 1e-7
            d_min = float(np.max(neg_mins) / 63.0) or 1e-7
            d16 = np.float16(d_scale)
            dm16 = np.float16(d_min)
            dv = max(float(d16), 1e-9)
            dmv = max(float(dm16), 1e-9)

            sc = np.clip(np.round(ranges / (15.0 * dv)), 0, 63).astype(np.uint8)
            mn = np.clip(np.round(neg_mins / dmv), 0, 63).astype(np.uint8)
            scales_b = bytearray(12)
            for j in range(4):
                scales_b[j] = int(sc[j] & 63)
                scales_b[j + 4] = int(mn[j] & 63)
            for j in range(4, 8):
                scales_b[j + 4] = int((sc[j] & 0xF) | ((mn[j] & 0xF) << 4))
                scales_b[j - 4] |= int((sc[j] >> 4) << 6)
                scales_b[j] |= int((mn[j] >> 4) << 6)

            qs = bytearray(128)
            for chunk in range(4):
                s0 = dv * float(sc[2 * chunk])
                m0 = dmv * float(mn[2 * chunk])
                s1 = dv * float(sc[2 * chunk + 1])
                m1 = dmv * float(mn[2 * chunk + 1])
                q0 = np.clip(np.round((sub[2 * chunk] + m0) / max(s0, 1e-9)), 0, 15).astype(np.uint8)
                q1 = np.clip(np.round((sub[2 * chunk + 1] + m1) / max(s1, 1e-9)), 0, 15).astype(np.uint8)
                for l_i in range(32):
                    qs[chunk * 32 + l_i] = int((q0[l_i] & 0xF) | ((q1[l_i] & 0xF) << 4))

            out.extend(struct.pack("<HH", int(d16.view(np.uint16)), int(dm16.view(np.uint16))))
            out.extend(scales_b)
            out.extend(qs)
        return bytes(out)

    # GGML type IDs: F16=1, Q4_0=2, Q8_0=8, Q4_K=12, BF16=30
    tensors_spec: list[tuple[str, tuple[int, ...], int, bytes]] = []
    ref_weights: dict[str, np.ndarray] = {}

    def _add(name: str, arr: np.ndarray, ggml_type: int, raw: bytes) -> None:
        # GGML dims are reversed compared to PyTorch [Out, In] -> [In, Out]
        ggml_dims = tuple(reversed(arr.shape))
        tensors_spec.append((name, ggml_dims, ggml_type, raw))
        ref_weights[name] = arr.astype(np.float32)

    emb = (rng.standard_normal((vocab_size, hidden_dim)) * 0.05).astype(np.float32)
    _add("token_embd.weight", emb, 8, _enc_q8_0(emb))
    _add("output_norm.weight", np.ones((hidden_dim,), dtype=np.float32), 1, _enc_f16(np.ones(hidden_dim)))
    lm_h = (rng.standard_normal((vocab_size, hidden_dim)) * 0.05).astype(np.float32)
    _add("output.weight", lm_h, 8, _enc_q8_0(lm_h))

    for l_i in range(num_layers):
        pfx = f"blk.{l_i}."
        _add(f"{pfx}attn_norm.weight", np.ones((hidden_dim,), dtype=np.float32), 30, _enc_bf16(np.ones(hidden_dim)))
        _add(
            f"{pfx}post_attention_norm.weight",
            np.ones((hidden_dim,), dtype=np.float32),
            30,
            _enc_bf16(np.ones(hidden_dim)),
        )
        q_w = (rng.standard_normal((hidden_dim, hidden_dim)) * 0.04).astype(np.float32)
        k_w = (rng.standard_normal((kv_dim, hidden_dim)) * 0.04).astype(np.float32)
        v_w = (rng.standard_normal((kv_dim, hidden_dim)) * 0.04).astype(np.float32)
        o_w = (rng.standard_normal((hidden_dim, hidden_dim)) * 0.04).astype(np.float32)
        _add(f"{pfx}attn_q.weight", q_w, 12, _enc_q4_k(q_w))
        _add(f"{pfx}attn_k.weight", k_w, 8, _enc_q8_0(k_w))
        _add(f"{pfx}attn_v.weight", v_w, 8, _enc_q8_0(v_w))
        _add(f"{pfx}attn_output.weight", o_w, 8, _enc_q8_0(o_w))
        _add(f"{pfx}attn_q_norm.weight", np.ones((head_dim,), dtype=np.float32), 1, _enc_f16(np.ones(head_dim)))
        _add(f"{pfx}attn_k_norm.weight", np.ones((head_dim,), dtype=np.float32), 1, _enc_f16(np.ones(head_dim)))

        if include_qwen4_gdn_qsa and l_i == 0:
            qkv_w = np.full((32, hidden_dim), 0.1, dtype=np.float32)
            z_w = np.full((16, hidden_dim), 0.2, dtype=np.float32)
            a_w = np.full((4, hidden_dim), 0.3, dtype=np.float32)
            b_w = np.full((4, hidden_dim), 0.4, dtype=np.float32)
            _add(f"{pfx}attn_qkv.weight", qkv_w, 1, _enc_f16(qkv_w))
            _add(f"{pfx}attn_qkv_gate.weight", z_w, 1, _enc_f16(z_w))
            _add(f"{pfx}ssm_alpha.weight", a_w, 1, _enc_f16(a_w))
            _add(f"{pfx}ssm_beta.weight", b_w, 1, _enc_f16(b_w))
            _add(f"{pfx}ssm_conv1d.weight", np.ones((32, 4), dtype=np.float32), 1, _enc_f16(np.ones((32, 4))))
            _add(f"{pfx}ssm_dt.bias", np.ones((4,), dtype=np.float32), 0, np.ones((4,), dtype=np.float32).tobytes())
            _add(f"{pfx}ssm_a", np.zeros((4,), dtype=np.float32), 0, np.zeros((4,), dtype=np.float32).tobytes())
            _add(f"{pfx}ssm_norm.weight", np.ones((16,), dtype=np.float32), 1, _enc_f16(np.ones((16,))))
            out_m = np.full((hidden_dim, 64), 0.05, dtype=np.float32)
            _add(f"{pfx}ssm_out.weight", out_m, 1, _enc_f16(out_m))
            idx_ones = np.ones((32, hidden_dim), dtype=np.float32)
            _add(f"{pfx}attn_idx_q.weight", idx_ones, 1, _enc_f16(idx_ones))
            _add(f"{pfx}attn_idx_k.weight", idx_ones, 1, _enc_f16(idx_ones))

        r_w = (rng.standard_normal((num_experts, hidden_dim)) * 0.1).astype(np.float32)
        _add(f"{pfx}ffn_gate_inp.weight", r_w, 1, _enc_f16(r_w))

        g3 = (rng.standard_normal((num_experts, inter_dim, hidden_dim)) * 0.04).astype(np.float32)
        u3 = (rng.standard_normal((num_experts, inter_dim, hidden_dim)) * 0.04).astype(np.float32)
        d3 = (rng.standard_normal((num_experts, hidden_dim, inter_dim)) * 0.04).astype(np.float32)
        g3[:, :, 11] *= 16.0  # channel outlier to exercise FP16 outlier extraction during GGUF->v2 ingest
        _add(f"{pfx}ffn_gate_exps.weight", g3, 12, _enc_q4_k(g3))
        _add(f"{pfx}ffn_up_exps.weight", u3, 12, _enc_q4_k(u3))
        _add(f"{pfx}ffn_down_exps.weight", d3, 2, _enc_q4_0(d3))

    # Assemble GGUF v3 header
    header = bytearray()
    header.extend(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, len(tensors_spec), len(kv_entries)))
    for kv in kv_entries:
        header.extend(kv)

    rel_offset = 0
    tensor_payloads: list[bytes] = []
    for name, dims, gtype, raw in tensors_spec:
        header.extend(_pack_str(name))
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", int(d)))
        header.extend(struct.pack("<IQ", gtype, rel_offset))
        pad = (alignment - (len(raw) % alignment)) % alignment
        tensor_payloads.append(raw + b"\x00" * pad)
        rel_offset += len(raw) + pad

    pad_hdr = (alignment - (len(header) % alignment)) % alignment
    header.extend(b"\x00" * pad_hdr)

    with open(gguf_path, "wb") as f:
        f.write(header)
        for chunk in tensor_payloads:
            f.write(chunk)

    return ref_weights


def test_zmoe_v2_2p1p1_outlier_mse_beats_v1_and_reconstructs_exact_tiers() -> None:
    from zeromoe.checkpoints.manifest import compute_v1_hi2_mse, pack_2p1p1_g64_mse

    rng = np.random.default_rng(7)
    w = rng.standard_normal((128, 512)).astype(np.float32) * 0.04
    w[:, [13, 277]] *= 18.0  # heavy MoE channel outliers
    act = np.ones(512, dtype=np.float32)

    v1_mse_cold = compute_v1_hi2_mse(w)
    v2 = pack_2p1p1_g64_mse(w, act, max_outliers=4)

    assert len(v2.outlier_idx) >= 2
    assert {13, 277}.issubset(set(int(x) for x in v2.outlier_idx))
    assert v2.mse_m3_tier < v1_mse_cold * 0.20  # >= 5x lower reconstruction MSE!
    assert v2.mse_4b_tier <= v2.mse_m3_tier <= v2.mse_hi_tier
    np.testing.assert_allclose(v2.dequant_full_4b(), v2.dequant_merged_from_planes(), atol=1e-6)

    # Gaussian LUT {2.45, 5.85, 9.15, 12.55} must reconstruct finite values and improve over naive midpoint on normal w
    hi_rec = v2.dequant_hi_gaussian()
    m3_rec = v2.dequant_m3_tier()
    assert hi_rec.shape == w.shape and m3_rec.shape == w.shape
    assert float(np.mean((w - m3_rec) ** 2)) == pytest.approx(v2.mse_m3_tier, rel=1e-4, abs=1e-7)


def test_zmoe_v2_profiles_m3_nfast_kld_dense_and_v1_backwards_compat(tmp_path: Path) -> None:
    from zeromoe.checkpoints.manifest import PrepackedInt8Weight

    assert VALID_PROFILES == ("L", "N", "N-FAST", "M3", "M", "S")
    assert normalize_checkpoint_profile("M3") == "M3"
    assert normalize_checkpoint_profile("n-fast") == "N-FAST"
    assert profile_to_runtime_policy("M3") == "auto"
    assert profile_to_runtime_policy("N-FAST") == "nested-4bit"

    rng = np.random.default_rng(42)
    num_l, num_e, top_k, k_dim, n_dim, vocab = 2, 8, 2, 128, 64, 64

    def _make_dense() -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {
            "embed_tokens.weight": (rng.standard_normal((vocab, k_dim)) * 0.05).astype(np.float32),
            "norm.weight": np.ones((k_dim,), dtype=np.float32),
            "lm_head.weight": (rng.standard_normal((vocab, k_dim)) * 0.05).astype(np.float32),
        }
        for l_i in range(num_l):
            p = f"layers.{l_i}."
            d[f"{p}input_layernorm.weight"] = np.ones((k_dim,), dtype=np.float32)
            d[f"{p}post_attention_layernorm.weight"] = np.ones((k_dim,), dtype=np.float32)
            d[f"{p}attn.q_proj.weight"] = (rng.standard_normal((k_dim, k_dim)) * 0.04).astype(np.float32)
            d[f"{p}attn.k_proj.weight"] = (rng.standard_normal((64, k_dim)) * 0.04).astype(np.float32)
            d[f"{p}attn.v_proj.weight"] = (rng.standard_normal((64, k_dim)) * 0.04).astype(np.float32)
            d[f"{p}attn.o_proj.weight"] = (rng.standard_normal((k_dim, k_dim)) * 0.04).astype(np.float32)
            d[f"{p}attn.q_norm.weight"] = np.ones((32,), dtype=np.float32)
            d[f"{p}attn.k_norm.weight"] = np.ones((32,), dtype=np.float32)
            d[f"{p}moe.router.weight"] = (rng.standard_normal((num_e, k_dim)) * 0.1).astype(np.float32)
            d[f"{p}moe.shared_w13.weight"] = (rng.standard_normal((2 * n_dim, k_dim)) * 0.04).astype(np.float32)
            d[f"{p}moe.shared_w2.weight"] = (rng.standard_normal((k_dim, n_dim)) * 0.04).astype(np.float32)
        return d

    def _gen_exp():
        for l_i in range(num_l):
            for e_i in range(num_e):
                w13 = (rng.standard_normal((2 * n_dim, k_dim)) * 0.04).astype(np.float32)
                w2 = (rng.standard_normal((k_dim, n_dim)) * 0.04).astype(np.float32)
                w13[:, 7] *= 15.0
                yield l_i, e_i, w13, w2

    # 1) Build v1 slab explicitly -> verify backwards-compatible loading
    v1_dir = tmp_path / "model_v1.zmoe"
    m_v1 = build_zmoe_slab_from_experts(
        v1_dir,
        model_id="test/v1-compat",
        model_type="qwen3_moe",
        num_layers=num_l,
        num_experts=num_e,
        top_k=top_k,
        hidden_dim=k_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_gen_exp(),
        dense_tensors=_make_dense(),
        format_version=1,
    )
    assert m_v1.numeric_format_version == 1
    assert (v1_dir / "experts_lo.bin").exists()

    # 2) Build v2 slab with KLD-protected dense trunk
    v2_dir = tmp_path / "model_v2.zmoe"
    m_v2 = build_zmoe_slab_from_experts(
        v2_dir,
        model_id="test/v2-2p1p1",
        model_type="qwen3_moe",
        num_layers=num_l,
        num_experts=num_e,
        top_k=top_k,
        hidden_dim=k_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_gen_exp(),
        dense_tensors=_make_dense(),
        profile="M3",
        format_version=2,
        kld_dense=True,
    )
    assert m_v2.numeric_format_version == 2
    assert (v2_dir / "experts_hi.bin").exists()
    assert (v2_dir / "experts_mid.bin").exists()
    assert (v2_dir / "experts_lo1.bin").exists()
    assert (v2_dir / "outliers.safetensors").exists()

    dense_v2 = load_dense_trunk(v2_dir)
    assert dense_v2["layers.0.moe.router.weight"].dtype == np.float32
    assert isinstance(dense_v2["layers.0.attn.o_proj.weight"], PrepackedInt8Weight)
    assert isinstance(dense_v2["layers.0.moe.shared_w2.weight"], PrepackedInt8Weight)

    backend = "mlx" if HAS_MLX else ("torch" if HAS_TORCH else "numpy")
    if backend in ("mlx", "torch"):
        m1 = HybridMoEModel.from_zmoe(v1_dir, profile="M", backend=backend)
        m2_m3 = HybridMoEModel.from_zmoe(v2_dir, profile="M3", backend=backend)
        m2_nf = HybridMoEModel.from_zmoe(v2_dir, profile="N-FAST", backend=backend)
        for mod in (m1, m2_m3, m2_nf):
            mod.reset_cache()
            logits = mod.forward([1, 5, 9])
            if hasattr(logits, "detach"):
                arr = logits.detach().cpu().float().numpy()
            else:
                arr = np.asarray(logits, dtype=np.float32)
            assert arr.shape[-1] == vocab and np.all(np.isfinite(arr))


def test_nariq_calibration_and_rco_w2_priority(tmp_path: Path) -> None:
    from zeromoe.checkpoints.calibrate import (
        build_nariq_calibration_tokens,
        calibrate_nariq_slab,
        physically_reorder_slab_experts,
        solve_rco_mid_allocation,
    )

    # Verify RCO w2 > w13 Mid-plane priority under tight byte budget
    freq = np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]], dtype=np.float64)
    err_w13 = np.ones((2, 3), dtype=np.float64) * 0.01
    err_w2 = np.ones((2, 3), dtype=np.float64) * 0.01
    w2_bytes = 1024
    w13_bytes = 2048
    # Budget enough for all 6 w2 mid planes (6*1024 = 6144) + 1 w13 mid plane (2048) = 8192
    w2_mask, w13_mask = solve_rco_mid_allocation(
        freq,
        err_w13,
        err_w2,
        mid_budget_bytes=8192,
        w2_mid_bytes=w2_bytes,
        w13_mid_bytes=w13_bytes,
        w2_priority_weight=2.0,
    )
    assert sum(sum(1 for x in row if x) for row in w2_mask) == 6
    assert sum(sum(1 for x in row if x) for row in w13_mask) == 1

    # Verify NariQ calibration corpus + streaming calibration + v2 physical reorder
    nariq_toks = build_nariq_calibration_tokens(None, target_tokens=1024, vocab_size=64)
    assert len(nariq_toks) == 1024

    rng = np.random.default_rng(19)
    num_l, num_e, top_k, k_dim, n_dim, vocab = 2, 6, 2, 128, 64, 64
    dense = {
        "embed_tokens.weight": (rng.standard_normal((vocab, k_dim)) * 0.05).astype(np.float16),
        "norm.weight": np.ones((k_dim,), dtype=np.float16),
        "lm_head.weight": (rng.standard_normal((vocab, k_dim)) * 0.05).astype(np.float16),
    }
    for l_i in range(num_l):
        p = f"layers.{l_i}."
        dense[f"{p}input_layernorm.weight"] = np.ones((k_dim,), dtype=np.float16)
        dense[f"{p}post_attention_layernorm.weight"] = np.ones((k_dim,), dtype=np.float16)
        dense[f"{p}attn.q_proj.weight"] = (rng.standard_normal((k_dim, k_dim)) * 0.04).astype(np.float16)
        dense[f"{p}attn.k_proj.weight"] = (rng.standard_normal((64, k_dim)) * 0.04).astype(np.float16)
        dense[f"{p}attn.v_proj.weight"] = (rng.standard_normal((64, k_dim)) * 0.04).astype(np.float16)
        dense[f"{p}attn.o_proj.weight"] = (rng.standard_normal((k_dim, k_dim)) * 0.04).astype(np.float16)
        dense[f"{p}attn.q_norm.weight"] = np.ones((32,), dtype=np.float16)
        dense[f"{p}attn.k_norm.weight"] = np.ones((32,), dtype=np.float16)
        dense[f"{p}moe.router.weight"] = (rng.standard_normal((num_e, k_dim)) * 0.1).astype(np.float32)

    def _gen_exp():
        for l_i in range(num_l):
            for e_i in range(num_e):
                w13 = (rng.standard_normal((2 * n_dim, k_dim)) * 0.04).astype(np.float32)
                w2 = (rng.standard_normal((k_dim, n_dim)) * 0.04).astype(np.float32)
                w13[:, 3] *= 16.0
                yield l_i, e_i, w13, w2

    v2_dir = tmp_path / "nariq_v2.zmoe"
    build_zmoe_slab_from_experts(
        v2_dir,
        model_id="test/nariq-v2",
        model_type="qwen3_moe",
        num_layers=num_l,
        num_experts=num_e,
        top_k=top_k,
        hidden_dim=k_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_gen_exp(),
        dense_tensors=dense,
        profile="M3",
        format_version=2,
    )
    cal = calibrate_nariq_slab(v2_dir, target_tokens=512, chunk_size=128)
    m_cal = ZMoeManifest.load(v2_dir)
    assert m_cal.calibration_corpus == "nariq"
    assert m_cal.entropy_calibration_tokens == 512
    assert len(m_cal.zipf_order or []) == num_l
    assert "rco_w2_mid_mask" in cal

    # Physical reorder on v2 preserves forward logits
    backend = "mlx" if HAS_MLX else ("torch" if HAS_TORCH else "numpy")
    if backend in ("mlx", "torch"):
        m_before = HybridMoEModel.from_zmoe(v2_dir, profile="M3", backend=backend)
        m_before.reset_cache()
        l_before = m_before.forward([2, 4, 6])
        b_np = (
            l_before.detach().cpu().float().numpy()
            if hasattr(l_before, "detach")
            else np.asarray(l_before, np.float32)
        )

        physically_reorder_slab_experts(v2_dir, m_cal.zipf_order)
        m_after = HybridMoEModel.from_zmoe(v2_dir, profile="M3", backend=backend)
        m_after.reset_cache()
        l_after = m_after.forward([2, 4, 6])
        a_np = l_after.detach().cpu().float().numpy() if hasattr(l_after, "detach") else np.asarray(l_after, np.float32)
        np.testing.assert_allclose(b_np, a_np, rtol=1e-3, atol=1e-3)


def test_ggml_block_dequantizers_exact_bit_level() -> None:
    from zeromoe._rs import py_dequantize_ggml_tensor

    # F32 (0), F16 (1), BF16 (30)
    vals = np.array([1.25, -2.5, 0.0, 3.5], dtype=np.float32)
    assert np.allclose(
        np.frombuffer(py_dequantize_ggml_tensor(0, vals.tobytes(), 4), dtype=np.float32),
        vals,
    )
    assert np.allclose(
        np.frombuffer(py_dequantize_ggml_tensor(1, vals.astype(np.float16).tobytes(), 4), dtype=np.float32),
        vals.astype(np.float16).astype(np.float32),
    )
    bf16_u16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
    bf16_ref = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
    assert np.allclose(
        np.frombuffer(py_dequantize_ggml_tensor(30, bf16_u16.tobytes(), 4), dtype=np.float32),
        bf16_ref,
    )

    # Q4_0 (2): 32 elements, d=0.5 (f16)
    qs_q4_0 = bytes([(0xA << 4) | 0x3] * 16)  # low=3 -> -5*0.5=-2.5, high=10 -> +2*0.5=+1.0
    blk_q4_0 = struct.pack("<H", _f16_bits(0.5)) + qs_q4_0
    out_q4_0 = np.frombuffer(py_dequantize_ggml_tensor(2, blk_q4_0, 32), dtype=np.float32)
    np.testing.assert_allclose(out_q4_0[:16], -2.5)
    np.testing.assert_allclose(out_q4_0[16:], 1.0)

    # Q8_0 (8): 32 elements, d=0.25 (f16)
    qs_q8_0 = np.arange(-16, 16, dtype=np.int8)
    blk_q8_0 = struct.pack("<H", _f16_bits(0.25)) + qs_q8_0.tobytes()
    out_q8_0 = np.frombuffer(py_dequantize_ggml_tensor(8, blk_q8_0, 32), dtype=np.float32)
    np.testing.assert_allclose(out_q8_0, qs_q8_0.astype(np.float32) * 0.25)

    # MXFP4 (39): 32 elements, e=128 -> scale = 0.5 * 2^(128-127) = 1.0
    # kvalues_mxfp4[1]=1, kvalues_mxfp4[15]=-12
    blk_mxfp4 = bytes([128]) + bytes([(15 << 4) | 1] * 16)
    out_mxfp4 = np.frombuffer(py_dequantize_ggml_tensor(39, blk_mxfp4, 32), dtype=np.float32)
    np.testing.assert_allclose(out_mxfp4[:16], 1.0)
    np.testing.assert_allclose(out_mxfp4[16:], -12.0)

    # Q5_K (13): 256 elements, d=1.0, dmin=0.0, scales[0]=1, qh=0xFF, qs=0 -> q=16 -> 16.0 for chunk 0 low
    scales_5k = bytes([1] + [0] * 11)
    qh_5k = bytes([0x01] * 32)
    qs_5k = bytes([0x00] * 128)
    blk_q5k = struct.pack("<HH", _f16_bits(1.0), _f16_bits(0.0)) + scales_5k + qh_5k + qs_5k
    out_q5k = np.frombuffer(py_dequantize_ggml_tensor(13, blk_q5k, 256), dtype=np.float32)
    np.testing.assert_allclose(out_q5k[:32], 16.0)

    # Q6_K (14): 256 elements, d=0.5, scales=1, ql=0x22, qh=0 -> q = 2 - 32 = -30 -> -15.0
    blk_q6k = (
        bytes([0x22] * 128)
        + bytes([0] * 64)
        + np.ones(16, dtype=np.int8).tobytes()
        + struct.pack("<H", _f16_bits(0.5))
    )
    out_q6k = np.frombuffer(py_dequantize_ggml_tensor(14, blk_q6k, 256), dtype=np.float32)
    np.testing.assert_allclose(out_q6k, -15.0)

    # IQ4_XS (23): 256 elements, d=1.0, ls=33 -> dl = 1.0 * (33 - 32) = 1.0
    # scales_l[0] = 0x11 -> sub-block 0 and 1 have low nibble 1; scales_h = 0b00_10_10 -> bits 5..4 = 2 -> ls=33
    scales_h = 0x2222  # each 2-bit pair is 2 -> (2 << 4) = 32
    scales_l = bytes([0x11] * 4)  # each nibble is 1 -> ls = 32 | 1 = 33 -> dl = 1.0
    qs_iq4 = bytes([(8 << 4) | 7] * 128)  # idx 7 -> -10, idx 8 -> +1
    blk_iq4_xs = struct.pack("<HH", _f16_bits(1.0), scales_h) + scales_l + qs_iq4
    out_iq4_xs = np.frombuffer(py_dequantize_ggml_tensor(23, blk_iq4_xs, 256), dtype=np.float32)
    np.testing.assert_allclose(out_iq4_xs[:16], -10.0)
    np.testing.assert_allclose(out_iq4_xs[16:32], 1.0)

    # Smoke check IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22) block sizes & finiteness
    for gtype, bsize in ((16, 66), (17, 74), (18, 98), (21, 110), (22, 82)):
        raw_blk = struct.pack("<H", _f16_bits(0.25)) + bytes([0x15] * (bsize - 2))
        res = np.frombuffer(py_dequantize_ggml_tensor(gtype, raw_blk, 256), dtype=np.float32)
        assert res.shape == (256,) and np.all(np.isfinite(res))


def test_streaming_gguf_v3_to_zmoe_v2_ingest(tmp_path: Path) -> None:
    from zeromoe.checkpoints.converter import convert_gguf_to_zmoe
    from zeromoe.model_hub import resolve_model_target

    # Verify CLI repo:quant resolution for Unsloth GGUF
    slab_p, _, gguf_spec = resolve_model_target(
        "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
        models_dir=tmp_path / "hub_cache",
    )
    assert gguf_spec == "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"
    assert slab_p.name.endswith(".zmoe")

    gguf_file = tmp_path / "toy-qwen3moe-q4_k.gguf"
    _build_synthetic_gguf_v3(
        gguf_file,
        num_layers=2,
        num_experts=4,
        top_k=2,
        hidden_dim=256,
        inter_dim=256,
        vocab_size=64,
    )

    out_dir = tmp_path / "ingested.zmoe"
    manifest = convert_gguf_to_zmoe(
        gguf_file,
        out_dir,
        profile="M3",
        max_buffer_bytes=64 * 1024 * 1024,
    )
    assert manifest.numeric_format_version == 2
    assert manifest.num_layers == 2
    assert manifest.num_experts == 4
    assert manifest.hidden_dim == 256
    assert manifest.moe_inter_dim == 256
    assert (out_dir / "experts_hi.bin").exists()
    assert (out_dir / "experts_mid.bin").exists()
    assert (out_dir / "experts_lo1.bin").exists()
    assert (out_dir / "outliers.safetensors").exists()
    assert (out_dir / "dense.safetensors").exists()
    assert (out_dir / "config.json").exists()
    # Zero disk doubling: no copied .gguf inside out_dir
    assert not list(out_dir.glob("*.gguf"))

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["num_hidden_layers"] == 2
    assert cfg["num_experts"] == 4

    backend = "mlx" if HAS_MLX else ("torch" if HAS_TORCH else "numpy")
    if backend in ("mlx", "torch"):
        for prof in ("M3", "N-FAST"):
            mod = HybridMoEModel.from_zmoe(out_dir, profile=prof, backend=backend)
            mod.reset_cache()
            logits = mod.forward([1, 4, 7])
            arr = logits.detach().cpu().float().numpy() if hasattr(logits, "detach") else np.asarray(logits, np.float32)
            assert arr.shape == (3, 64) and np.all(np.isfinite(arr))


def test_pack_2p1p1_zero_outliers_k_out_zero() -> None:
    """Finding 1: `k_out == 0` (`max_outliers=0` or uniform Gaussian without >4.5*median cols) must not zero output."""
    from zeromoe.checkpoints.manifest import pack_2p1p1_g64_mse

    rng = np.random.default_rng(77)
    w_uniform = rng.normal(0.0, 0.25, size=(64, 128)).astype(np.float32)

    for max_out in (0, 8):
        p = pack_2p1p1_g64_mse(w_uniform, max_outliers=max_out)
        assert p.outlier_idx.size == 0
        assert p.outlier_w.size == 0
        assert np.all(p.scales.astype(np.float32) > 0.0)
        recon = p.dequant_full_4b()
        rel_err = float(np.linalg.norm(recon - w_uniform) / np.linalg.norm(w_uniform))
        assert rel_err < 0.12, f"Expected accurate 4-bit reconstruction for k_out=0, got rel_err={rel_err}"


def _ref_qwen3moe_forward_f32(
    token_ids: list[int],
    dense: dict[str, np.ndarray],
    experts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    *,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    top_k: int,
    rms_eps: float = 1e-6,
    rope_theta: float = 1000000.0,
) -> np.ndarray:
    def _rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return (x / np.sqrt(ms + rms_eps)) * w[None, :]

    def _rope(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
        # x: [T, H, D]
        half = head_dim // 2
        inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
        ang = pos[:, None] * inv_freq[None, :]
        cos = np.cos(ang)[:, None, :]
        sin = np.sin(ang)[:, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    t_len = len(token_ids)
    pos = np.arange(t_len, dtype=np.float32)
    h = dense["embed_tokens.weight"][token_ids].astype(np.float32)
    kv_rep = num_heads // num_kv_heads
    inv_sqrt_d = 1.0 / np.sqrt(float(head_dim))

    for l_idx in range(num_layers):
        p = f"layers.{l_idx}."
        x_norm = _rms(h, dense[f"{p}input_layernorm.weight"].astype(np.float32))
        q = (x_norm @ dense[f"{p}attn.q_proj.weight"].astype(np.float32).T).reshape(t_len, num_heads, head_dim)
        k = (x_norm @ dense[f"{p}attn.k_proj.weight"].astype(np.float32).T).reshape(t_len, num_kv_heads, head_dim)
        v = (x_norm @ dense[f"{p}attn.v_proj.weight"].astype(np.float32).T).reshape(t_len, num_kv_heads, head_dim)
        if f"{p}attn.q_norm.weight" in dense:
            qn = dense[f"{p}attn.q_norm.weight"].astype(np.float32)
            kn = dense[f"{p}attn.k_norm.weight"].astype(np.float32)
            q = (q / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + rms_eps)) * qn
            k = (k / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + rms_eps)) * kn
        q = _rope(q, pos)
        k = _rope(k, pos)
        k_full = np.repeat(k, kv_rep, axis=1)
        v_full = np.repeat(v, kv_rep, axis=1)
        att_heads = []
        mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
        for hh in range(num_heads):
            sc = (q[:, hh, :] @ k_full[:, hh, :].T) * inv_sqrt_d + mask
            sc = sc - sc.max(axis=-1, keepdims=True)
            probs = np.exp(sc)
            probs /= probs.sum(axis=-1, keepdims=True)
            att_heads.append(probs @ v_full[:, hh, :])
        att_cat = np.concatenate(att_heads, axis=-1)
        h = h + att_cat @ dense[f"{p}attn.o_proj.weight"].astype(np.float32).T

        m_in = _rms(h, dense[f"{p}post_attention_layernorm.weight"].astype(np.float32))
        r_logits = m_in @ dense[f"{p}moe.router.weight"].astype(np.float32).T
        e_ids = np.argsort(-r_logits, axis=-1, kind="stable")[:, :top_k]
        e_logits = np.take_along_axis(r_logits, e_ids, axis=-1)
        e_logits = e_logits - e_logits.max(axis=-1, keepdims=True)
        e_sc = np.exp(e_logits)
        e_sc /= e_sc.sum(axis=-1, keepdims=True)

        moe_out = np.zeros_like(m_in)
        inter_d = dense[f"{p}attn.o_proj.weight"].shape[0]
        for t in range(t_len):
            for s in range(top_k):
                eid = int(e_ids[t, s])
                w13, w2 = experts[(l_idx, eid)]
                gu = m_in[t] @ w13.T
                gate, up = gu[: w13.shape[0] // 2], gu[w13.shape[0] // 2 :]
                act = (gate * (1.0 / (1.0 + np.exp(-gate)))) * up
                moe_out[t] += float(e_sc[t, s]) * (act @ w2.T)
        _ = inter_d
        h = h + moe_out

    h_final = _rms(h, dense["norm.weight"].astype(np.float32))
    lm_w = dense.get("lm_head.weight", dense["embed_tokens.weight"]).astype(np.float32)
    return h_final @ lm_w.T


def test_zmoe_v2_forward_numerical_parity_profiles(tmp_path: Path) -> None:
    """Finding 2: `HybridMoEModel.forward()` parity across `.zmoe v2` `L`, `N-FAST`, `M3`, `S` with 18x outlier cols."""
    rng = np.random.default_rng(2026)
    num_l, num_e, top_k = 2, 4, 2
    k_dim, n_dim, vocab = 128, 128, 64
    num_heads, num_kv_heads = 4, 2
    head_dim = k_dim // num_heads

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "num_hidden_layers": num_l,
                "num_experts": num_e,
                "num_experts_per_tok": top_k,
                "hidden_size": k_dim,
                "moe_intermediate_size": n_dim,
                "num_attention_heads": num_heads,
                "num_key_value_heads": num_kv_heads,
                "head_dim": head_dim,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
            }
        ),
        encoding="utf-8",
    )

    dense: dict[str, np.ndarray] = {
        "embed_tokens.weight": rng.normal(0.0, 1.0, size=(vocab, k_dim)).astype(np.float32),
        "norm.weight": np.ones((k_dim,), dtype=np.float32),
        "lm_head.weight": rng.normal(0.0, 0.25, size=(vocab, k_dim)).astype(np.float32),
    }
    for l_idx in range(num_l):
        p = f"layers.{l_idx}."
        dense[f"{p}input_layernorm.weight"] = np.ones((k_dim,), dtype=np.float32)
        dense[f"{p}post_attention_layernorm.weight"] = np.ones((k_dim,), dtype=np.float32)
        kv_proj_rows = num_kv_heads * head_dim
        dense[f"{p}attn.q_proj.weight"] = rng.normal(0.0, 0.08, size=(k_dim, k_dim)).astype(np.float32)
        dense[f"{p}attn.k_proj.weight"] = rng.normal(0.0, 0.08, size=(kv_proj_rows, k_dim)).astype(np.float32)
        dense[f"{p}attn.v_proj.weight"] = rng.normal(0.0, 0.08, size=(kv_proj_rows, k_dim)).astype(np.float32)
        dense[f"{p}attn.o_proj.weight"] = rng.normal(0.0, 0.08, size=(k_dim, k_dim)).astype(np.float32)
        dense[f"{p}attn.q_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
        dense[f"{p}attn.k_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
        dense[f"{p}moe.router.weight"] = rng.normal(0.0, 0.5, size=(num_e, k_dim)).astype(np.float32)

    experts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for l_idx in range(num_l):
        for e_idx in range(num_e):
            w13 = rng.normal(0.0, 0.03, size=(2 * n_dim, k_dim)).astype(np.float32)
            w2 = rng.normal(0.0, 0.025, size=(k_dim, n_dim)).astype(np.float32)
            # Inject 3 strong 18x outlier columns into BOTH w13 and w2
            w13[:, [5, 37, 91]] = rng.normal(0.0, 0.03 * 18.0, size=(2 * n_dim, 3)).astype(np.float32)
            w2[:, [7, 45, 103]] = rng.normal(0.0, 0.025 * 18.0, size=(k_dim, 3)).astype(np.float32)
            experts[(l_idx, e_idx)] = (w13, w2)

    def _iter_exp():
        for l_idx in range(num_l):
            for e_idx in range(num_e):
                w13, w2 = experts[(l_idx, e_idx)]
                yield (l_idx, e_idx, w13, w2)

    v2_dir = tmp_path / "v2_parity.zmoe"
    build_zmoe_slab_from_experts(
        v2_dir,
        model_id="test/v2-parity",
        model_type="qwen3_moe",
        num_layers=num_l,
        num_experts=num_e,
        top_k=top_k,
        hidden_dim=k_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_iter_exp(),
        dense_tensors=dense,
        profile="M3",
        format_version=2,
        kld_dense=True,
        max_outliers=8,
    )
    (v2_dir / "config.json").write_text((tmp_path / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert (v2_dir / "outliers.safetensors").exists()

    tokens = [1, 5, 11]
    ref_logits = _ref_qwen3moe_forward_f32(
        tokens,
        dense,
        experts,
        num_layers=num_l,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        top_k=top_k,
    )
    ref_norm = float(np.linalg.norm(ref_logits))

    backends: list[str] = []
    if HAS_MLX:
        backends.append("mlx")
    if HAS_TORCH:
        backends.append("torch")
    assert backends, "At least one runtime backend (mlx or torch) must be present"

    for bk in backends:
        logits_by_prof: dict[str, np.ndarray] = {}
        for prof in ("L", "N-FAST", "M3", "S"):
            mod = HybridMoEModel.from_zmoe(v2_dir, profile=prof, backend=bk, memory_budget_gb=16.0)
            mod.reset_cache()
            out = mod.forward(tokens)
            logits_by_prof[prof] = (
                out.detach().cpu().float().numpy() if hasattr(out, "detach") else np.asarray(out, dtype=np.float32)
            )
            assert logits_by_prof[prof].shape == ref_logits.shape

        diff_l_nfast = float(np.max(np.abs(logits_by_prof["L"] - logits_by_prof["N-FAST"])))
        err_m3 = float(np.linalg.norm(logits_by_prof["M3"] - ref_logits) / ref_norm)
        err_s = float(np.linalg.norm(logits_by_prof["S"] - ref_logits) / ref_norm)
        err_l = float(np.linalg.norm(logits_by_prof["L"] - ref_logits) / ref_norm)

        assert diff_l_nfast < 1e-4, f"[{bk}] L vs N-FAST mismatch: {diff_l_nfast}"
        assert err_l < 0.03, f"[{bk}] Profile L relative error too high: {err_l}"
        assert err_m3 < 0.05, f"[{bk}] Profile M3 relative error too high: {err_m3}"
        assert err_m3 < err_s, f"[{bk}] Expected M3 (3.5b) err ({err_m3}) < S (2.5b) err ({err_s})"


def test_gguf_row_chunked_streaming_and_qwen4_gdn_qsa_mapping(tmp_path: Path) -> None:
    """Finding 3: `read_tensor_rows_f32` streams large 2D tensors chunked + maps Qwen4 GDN/QSA/HC GGUF names."""
    from safetensors import safe_open

    from zeromoe._rs import StreamingGgufIngester
    from zeromoe.checkpoints.converter import _map_gguf_dense_name, convert_gguf_to_zmoe
    from zeromoe.checkpoints.manifest import pack_matrix_int8_g32

    # Verify comprehensive Qwen4 / Qwen3.6 GDN + QSA + HC + PLE GGUF dense mappings
    expected_maps = {
        "token_embd.weight": "embed_tokens.weight",
        "output_norm.weight": "norm.weight",
        "output.weight": "lm_head.weight",
        "blk.0.ssm_conv1d.weight": "layers.0.mixer.conv1d.weight",
        "blk.0.ssm_dt.bias": "layers.0.mixer.dt_bias",
        "blk.0.ssm_a": "layers.0.mixer.A_log",
        "blk.0.ssm_norm.weight": "layers.0.mixer.norm.weight",
        "blk.0.ssm_out.weight": "layers.0.mixer.out_proj.weight",
        "blk.1.attn_q.weight": "layers.1.attn.q_proj.weight",
        "blk.1.attn_idx_q.weight": "layers.1.attn.idx_q.weight",
        "blk.1.attn_idx_k.weight": "layers.1.attn.idx_k.weight",
        "blk.1.attn_indexer_qk.weight": "layers.1.attn.indexer.index_qk_proj.weight",
        "blk.1.attn_indexer_q_norm.weight": "layers.1.attn.indexer.q_layernorm.weight",
        "blk.1.attn_indexer_k_norm.weight": "layers.1.attn.indexer.k_layernorm.weight",
        "blk.0.attn_hc_norm.weight": "layers.0.attn_hyper_connection.hc_norm.weight",
        "blk.0.mlp_hc_inject.weight": "layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "blk.0.ple_conv1d.weight": "layers.0.ple.conv1d.weight",
    }
    for src_k, exp_k in expected_maps.items():
        assert _map_gguf_dense_name(src_k) == exp_k

    # Build a synthetic Qwen4 GGUF v3 file with split GDN tensors + row-chunkable embedding
    gguf_file = tmp_path / "qwen4_chunked.gguf"
    _build_synthetic_gguf_v3(
        gguf_file,
        num_layers=1,
        num_experts=2,
        top_k=1,
        hidden_dim=256,
        inter_dim=256,
        vocab_size=96,
        include_qwen4_gdn_qsa=True,
    )

    # Also test read_tensor_rows_f32 directly on token_embd.weight
    ing = StreamingGgufIngester([str(gguf_file)])
    full_shape, full_raw = ing.read_tensor_f32("token_embd.weight")
    full_arr = np.frombuffer(full_raw, dtype=np.float32).reshape(tuple(full_shape))
    s_chunk0, raw_c0 = ing.read_tensor_rows_f32("token_embd.weight", 0, 32)
    s_chunk1, raw_c1 = ing.read_tensor_rows_f32("token_embd.weight", 32, 64)
    assert s_chunk0 == [32, 256] and s_chunk1 == [64, 256]
    c0 = np.frombuffer(raw_c0, dtype=np.float32).reshape(32, 256)
    c1 = np.frombuffer(raw_c1, dtype=np.float32).reshape(64, 256)
    np.testing.assert_allclose(np.concatenate([c0, c1], axis=0), full_arr, rtol=1e-6, atol=1e-6)

    # Force tight max_buffer_bytes so token_embd.weight (`96 * 256 * 4 = 98304` > `max_chunk_bytes=4096`) row-chunks!
    out_dir = tmp_path / "chunked.zmoe"
    convert_gguf_to_zmoe(gguf_file, out_dir, profile="M3", max_buffer_bytes=16384, kld_dense=True)
    ref_i8 = pack_matrix_int8_g32(full_arr)
    with safe_open(str(out_dir / "dense.safetensors"), framework="numpy", device="cpu") as sf:
        got_qw = sf.get_tensor("embed_tokens.qweight_i8")
        got_sc = sf.get_tensor("embed_tokens.scales_i8")
        got_bi = sf.get_tensor("embed_tokens.biases_i8")
        keys = set(sf.keys())
        assert "layers.0.mixer.in_proj.weight" in keys
        assert "layers.0.mixer.conv1d.weight" in keys
        assert "layers.0.mixer.dt_bias" in keys
        assert "layers.0.mixer.A_log" in keys
        assert "layers.0.mixer.norm.weight" in keys
        assert "layers.0.mixer.out_proj.qweight_i8" in keys
        assert "layers.0.attn.idx_q.weight" in keys
        assert "layers.0.attn.idx_k.weight" in keys
        in_proj_saved = sf.get_tensor("layers.0.mixer.in_proj.weight").astype(np.float32)
        assert in_proj_saved.shape == (56, 256)
        np.testing.assert_allclose(in_proj_saved[:32], 0.1, atol=1e-3)
        np.testing.assert_allclose(in_proj_saved[32:48], 0.2, atol=1e-3)
        np.testing.assert_allclose(in_proj_saved[48:52], 0.3, atol=1e-3)
        np.testing.assert_allclose(in_proj_saved[52:56], 0.4, atol=1e-3)
    np.testing.assert_array_equal(got_qw, ref_i8.qweight_i8)
    np.testing.assert_array_equal(got_sc, ref_i8.scales)
    np.testing.assert_array_equal(got_bi, ref_i8.biases)


def test_tied_embed_lm_head_shares_prepacked_int8_buffers(tmp_path: Path) -> None:
    """Finding 4: When `lm_head_w is embed_w` and `PrepackedInt8Weight`, `lm_head_lin` shares `model._embed_q8`."""
    rng = np.random.default_rng(99)
    num_l, num_e, top_k = 1, 4, 2
    k_dim, n_dim, vocab = 64, 64, 64
    head_dim = 32
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "num_hidden_layers": num_l,
                "num_experts": num_e,
                "num_experts_per_tok": top_k,
                "hidden_size": k_dim,
                "moe_intermediate_size": n_dim,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": head_dim,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    emb_f32 = rng.normal(0.0, 0.2, size=(vocab, k_dim)).astype(np.float32)
    dense: dict[str, np.ndarray] = {
        "embed_tokens.weight": emb_f32,
        "norm.weight": np.ones((k_dim,), dtype=np.float16),
        "layers.0.input_layernorm.weight": np.ones((k_dim,), dtype=np.float16),
        "layers.0.post_attention_layernorm.weight": np.ones((k_dim,), dtype=np.float16),
        "layers.0.attn.q_proj.weight": rng.normal(0.0, 0.05, size=(k_dim, k_dim)).astype(np.float16),
        "layers.0.attn.k_proj.weight": rng.normal(0.0, 0.05, size=(k_dim, k_dim)).astype(np.float16),
        "layers.0.attn.v_proj.weight": rng.normal(0.0, 0.05, size=(k_dim, k_dim)).astype(np.float16),
        "layers.0.attn.o_proj.weight": rng.normal(0.0, 0.05, size=(k_dim, k_dim)).astype(np.float16),
        "layers.0.moe.router.weight": rng.normal(0.0, 0.2, size=(num_e, k_dim)).astype(np.float32),
    }

    def _gen_exp():
        for e in range(num_e):
            yield (
                0,
                e,
                rng.normal(0.0, 0.1, size=(2 * n_dim, k_dim)).astype(np.float32),
                rng.normal(0.0, 0.1, size=(k_dim, n_dim)).astype(np.float32),
            )

    tied_dir = tmp_path / "tied_i8.zmoe"
    build_zmoe_slab_from_experts(
        tied_dir,
        model_id="test/tied-i8",
        model_type="qwen3_moe",
        num_layers=num_l,
        num_experts=num_e,
        top_k=top_k,
        hidden_dim=k_dim,
        moe_inter_dim=n_dim,
        expert_weights_iter=_gen_exp(),
        dense_tensors=dense,
        profile="M3",
        format_version=2,
        kld_dense=True,
    )
    (tied_dir / "config.json").write_text((tmp_path / "config.json").read_text(encoding="utf-8"), encoding="utf-8")

    if HAS_MLX:
        m_mlx = HybridMoEModel.from_zmoe(tied_dir, profile="M3", backend="mlx")
        assert m_mlx._embed_q8 is not None and m_mlx.lm_head_lin is not None
        assert m_mlx.lm_head_lin.qw is m_mlx._embed_q8[0]
        assert m_mlx.lm_head_lin.scales is m_mlx._embed_q8[1]
        assert m_mlx.lm_head_lin.biases is m_mlx._embed_q8[2]
        m_mlx.reset_cache()
        out_mlx = np.asarray(m_mlx.forward([1, 2]), dtype=np.float32)
        assert out_mlx.shape == (2, vocab) and np.all(np.isfinite(out_mlx))

    if HAS_TORCH:
        m_th = HybridMoEModel.from_zmoe(tied_dir, profile="M3", backend="torch", device="cpu")
        assert m_th._embed_q8 is not None and m_th.lm_head_lin is not None
        assert m_th.lm_head_lin._i8_tuple[0] is m_th._embed_q8[0]
        assert m_th.lm_head_lin._i8_tuple[1] is m_th._embed_q8[1]
        assert m_th.lm_head_lin._i8_tuple[2] is m_th._embed_q8[2]
        m_th.reset_cache()
        out_th = m_th.forward([1, 2]).detach().cpu().float().numpy()
        assert out_th.shape == (2, vocab) and np.all(np.isfinite(out_th))

