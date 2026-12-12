"""Streaming HuggingFace / MLX Shard-Delete Converter into `.zmoe` (`L` / `M` / `S` Profiles)."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from zeromoe._rs import py_repack_mlx_q4_switch_layer
from zeromoe.checkpoints.manifest import (
    GROUP_SIZE,
    ExpertRecordLayout,
    PrepackedInt4Weight,
    ZMoeManifest,
    dequantize_block_fp8,
    flatten_dense_for_safetensors,
    is_skipped_multimodal_tensor,
    normalize_checkpoint_profile,
    pack_single_expert_record,
    should_quantize_dense_int4,
)
from zeromoe.checkpoints.mtp_graft import (
    graft_mtp_from_hf_repo,
    infer_default_mtp_repo,
    write_mtp_expert_minislab,
)
from zeromoe.checkpoints.shard_reader import (
    build_zmoe_slab_from_experts,
    canonicalize_dense_key,
    dequantize_mlx_packed_u32,
    fast_copy_slab_dir,
    pack_ple_q4_g32_rows,
    pull_and_build_hf_slab,
    quantize_ple_rows_q4_g32,
    read_safetensor_as_f32,
    split_q4_u32_to_hi_lo,
    tensor_to_f32,
)

__all__ = [
    "build_zmoe_slab_from_experts",
    "convert_hf_checkpoint_to_zmoe",
    "fast_copy_slab_dir",
    "pull_and_build_hf_slab",
]


def convert_hf_checkpoint_to_zmoe(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    model_id: str | None = None,
    delete_shards_after_pack: bool = False,
    hi_only: bool = False,
    profile: str | None = None,
    shard_iterator: Any | None = None,
    mtp_repo_id: str | None = None,
) -> ZMoeManifest:
    """Convert a local HuggingFace / MLX MoE checkpoint directory into a `.zmoe` (`L`/`M`/`S`) slab."""
    from safetensors import safe_open

    norm_prof = normalize_checkpoint_profile(profile, hi_only=hi_only)
    eff_hi_only = hi_only or (norm_prof == "S")

    sdir = Path(src_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    cfg = raw_cfg.get("text_config", raw_cfg)
    q_cfg = raw_cfg.get("quantization") or raw_cfg.get("quantization_config") or {}
    mlx_gs_hint = int(q_cfg["group_size"]) if "group_size" in q_cfg else None
    mtype = str(cfg.get("model_type", raw_cfg.get("model_type", "qwen3_moe")))
    num_layers = int(cfg["num_hidden_layers"])
    num_experts = int(cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts"))
    top_k = int(cfg.get("num_experts_per_tok", 8))
    hidden_dim = int(cfg["hidden_size"])
    moe_inter_dim = int(cfg.get("moe_intermediate_size") or cfg.get("intermediate_size"))
    layer_types = cfg.get("layer_types")

    layout = ExpertRecordLayout.from_dims(hidden_dim, moe_inter_dim)
    hi_path = odir / "experts_hi.bin"
    lo_path = odir / "experts_lo.bin"

    if shard_iterator is not None:
        shard_stream = shard_iterator
    else:
        shard_paths = sorted(sdir.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {sdir}")
        shard_stream = iter(shard_paths)

    pfx_pat = r"(?:model\.language_model\.|language_model\.model\.|language_model\.|model\.)?"
    re_3d_gu = re.compile(rf"{pfx_pat}layers\.(\d+)\.mlp\.experts\.gate_up_proj(?:\.weight)?$")
    re_3d_dn = re.compile(rf"{pfx_pat}layers\.(\d+)\.mlp\.experts\.down_proj(?:\.weight)?$")
    re_mtp_3d_gu = re.compile(r"mtp\.layers\.0\.mlp\.experts\.gate_up_proj(?:\.weight)?$")
    re_mtp_3d_dn = re.compile(r"mtp\.layers\.0\.mlp\.experts\.down_proj(?:\.weight)?$")
    re_sw_g = re.compile(rf"{pfx_pat}layers\.(\d+)\.mlp\.switch_mlp\.gate_proj\.weight$")
    re_sw_u = re.compile(rf"{pfx_pat}layers\.(\d+)\.mlp\.switch_mlp\.up_proj\.weight$")
    re_sw_d = re.compile(rf"{pfx_pat}layers\.(\d+)\.mlp\.switch_mlp\.down_proj\.weight$")
    re_2d = re.compile(rf"{pfx_pat}layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    re_shared_gu = re.compile(rf"{pfx_pat}layers\.(\d+)\.mlp\.shared_experts?\.(gate_proj|up_proj)\.weight$")
    re_mtp_shared_gu = re.compile(r"mtp\.layers\.0\.mlp\.shared_experts?\.(gate_proj|up_proj)\.weight$")
    re_gdn_split = re.compile(rf"{pfx_pat}layers\.(\d+)\.linear_attn\.in_proj_(qkv|z|a|b)\.weight$")
    re_ple_shard = re.compile(
        rf"{pfx_pat}layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(?:shards\.|shard_)(\d+)\.weight$"
    )

    index_weight_map: dict[str, str] = {}
    idx_json = sdir / "model.safetensors.index.json"
    if idx_json.exists():
        index_weight_map = json.loads(idx_json.read_text(encoding="utf-8")).get("weight_map", {})

    expected_ple_parts = len([k for k in index_weight_map if re_ple_shard.match(k)])
    written_ple_parts: dict[int, Path] = {}
    ple_layer_idx_found = -1
    ple_row_bytes_found = 0
    ple_format_found = "int8"

    pending_experts: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    pending_3d: dict[int, dict[str, Any]] = {}
    pending_mtp_3d: dict[str, np.ndarray] = {}
    pending_shared: dict[int, dict[str, np.ndarray]] = {}
    pending_mtp_shared: dict[str, np.ndarray] = {}
    pending_gdn_in: dict[int, dict[str, np.ndarray]] = {}
    deferred_quant: dict[str, dict[str, Any]] = {}
    dense_tensors: dict[str, Any] = {}
    written_experts: set[tuple[int, int]] = set()
    skipped_mm = 0
    classified_count = 0

    def _maybe_finalize_ple_bin(force_partial: bool = False) -> None:
        ready = (expected_ple_parts > 0 and len(written_ple_parts) == expected_ple_parts) or (
            force_partial and bool(written_ple_parts)
        )
        if ready and not (odir / "ple_ngram.bin").exists():
            with open(odir / "ple_ngram.bin", "wb") as f_ple:
                for p_i in sorted(written_ple_parts):
                    part_p = written_ple_parts[p_i]
                    with open(part_p, "rb") as fp_in:
                        shutil.copyfileobj(fp_in, f_ple, length=16 * 1024 * 1024)
                    part_p.unlink(missing_ok=True)
                f_ple.flush()

    def _write_ple_q4_g32_part(l_i: int, p_i: int, q_u32: np.ndarray, sc_f16: np.ndarray, bi_f16: np.ndarray) -> None:
        nonlocal ple_layer_idx_found, ple_row_bytes_found, ple_format_found
        ple_layer_idx_found = l_i
        ple_format_found = "q4_g32"
        packed_rows = pack_ple_q4_g32_rows(q_u32, sc_f16, bi_f16)
        ple_row_bytes_found = int(packed_rows.shape[1])
        part_path = odir / f".ple_part_{p_i:03d}.bin"
        part_path.write_bytes(packed_rows.tobytes())
        written_ple_parts[p_i] = part_path
        _maybe_finalize_ple_bin()

    with open(hi_path, "wb") as f_hi, open(lo_path, "wb") as f_lo:
        f_hi.truncate(num_layers * num_experts * layout.hi_stride_bytes)
        f_lo.truncate(0 if eff_hi_only else num_layers * num_experts * layout.lo_stride_bytes)

        def _flush_expert(l_i: int, e_i: int, w13_arr: np.ndarray, w2_arr: np.ndarray) -> None:
            if hidden_dim != 2 * moe_inter_dim and w13_arr.shape == (hidden_dim, 2 * moe_inter_dim):
                w13_arr = w13_arr.T
            if moe_inter_dim != hidden_dim and w2_arr.shape == (moe_inter_dim, hidden_dim):
                w2_arr = w2_arr.T
            hi_rec, lo_rec = pack_single_expert_record(w13_arr, w2_arr, layout)
            slot = l_i * num_experts + e_i
            f_hi.seek(slot * layout.hi_stride_bytes)
            f_hi.write(hi_rec)
            if not eff_hi_only:
                f_lo.seek(slot * layout.lo_stride_bytes)
                f_lo.write(lo_rec)
            written_experts.add((l_i, e_i))

        def _ingest_resolved_f32(k_name: str, arr_f32: np.ndarray) -> None:
            nonlocal classified_count
            for tag_pair in (("gu", "dn", re_mtp_3d_gu), ("dn", "gu", re_mtp_3d_dn)):
                own_tag, peer_tag, rx_mtp = tag_pair
                if rx_mtp.match(k_name):
                    pending_mtp_3d[own_tag] = arr_f32.astype(np.float16)
                    classified_count += 1
                    if peer_tag in pending_mtp_3d:
                        write_mtp_expert_minislab(
                            odir,
                            model_id=model_id or sdir.name,
                            model_type=mtype,
                            num_experts=num_experts,
                            top_k=top_k,
                            hidden_dim=hidden_dim,
                            moe_inter_dim=moe_inter_dim,
                            gu_3d=pending_mtp_3d.pop("gu"),
                            dn_3d=pending_mtp_3d.pop("dn"),
                            hi_only=eff_hi_only,
                        )
                    return

            m_mtp_sh = re_mtp_shared_gu.match(k_name)
            if m_mtp_sh:
                pending_mtp_shared[m_mtp_sh.group(1)] = arr_f32
                classified_count += 1
                if "gate_proj" in pending_mtp_shared and "up_proj" in pending_mtp_shared:
                    w13_ms = np.concatenate(
                        [pending_mtp_shared.pop("gate_proj"), pending_mtp_shared.pop("up_proj")], axis=0
                    )
                    dense_tensors["mtp.layers.0.moe.shared_w13.weight"] = w13_ms.astype(np.float16)
                return

            if k_name in (
                "mtp.layers.0.mlp.shared_expert.down_proj.weight",
                "mtp.layers.0.mlp.shared_experts.down_proj.weight",
            ):
                dense_tensors["mtp.layers.0.moe.shared_w2.weight"] = arr_f32.astype(np.float16)
                classified_count += 1
                return

            m_ple_s = re_ple_shard.match(k_name)
            if m_ple_s:
                l_i, p_i = int(m_ple_s.group(1)), int(m_ple_s.group(2))
                q_u32, sc, bi = quantize_ple_rows_q4_g32(arr_f32)
                _write_ple_q4_g32_part(l_i, p_i, q_u32, sc, bi)
                classified_count += 1
                return

            m_3gu = re_3d_gu.match(k_name)
            if m_3gu:
                l_i = int(m_3gu.group(1))
                pending_3d.setdefault(l_i, {})["gu"] = arr_f32.astype(np.float16)
                classified_count += 1
                if "dn" in pending_3d[l_i]:
                    gu_3d = pending_3d[l_i].pop("gu")
                    dn_3d = pending_3d[l_i].pop("dn")
                    for e_i in range(num_experts):
                        _flush_expert(l_i, e_i, gu_3d[e_i].astype(np.float32), dn_3d[e_i].astype(np.float32))
                    pending_3d.pop(l_i, None)
                return

            m_3dn = re_3d_dn.match(k_name)
            if m_3dn:
                l_i = int(m_3dn.group(1))
                pending_3d.setdefault(l_i, {})["dn"] = arr_f32.astype(np.float16)
                classified_count += 1
                if "gu" in pending_3d[l_i]:
                    gu_3d = pending_3d[l_i].pop("gu")
                    dn_3d = pending_3d[l_i].pop("dn")
                    for e_i in range(num_experts):
                        _flush_expert(l_i, e_i, gu_3d[e_i].astype(np.float32), dn_3d[e_i].astype(np.float32))
                    pending_3d.pop(l_i, None)
                return

            for rx, tag in ((re_sw_g, "g"), (re_sw_u, "u"), (re_sw_d, "d")):
                msw = rx.match(k_name)
                if msw:
                    l_i = int(msw.group(1))
                    pending_3d.setdefault(l_i, {})[tag] = arr_f32.astype(np.float16)
                    classified_count += 1
                    d3 = pending_3d[l_i]
                    if "g" in d3 and "u" in d3 and "d" in d3:
                        g3, u3, dn3 = d3.pop("g"), d3.pop("u"), d3.pop("d")
                        for e_i in range(num_experts):
                            w13_e = np.concatenate([g3[e_i].astype(np.float32), u3[e_i].astype(np.float32)], axis=0)
                            _flush_expert(l_i, e_i, w13_e, dn3[e_i].astype(np.float32))
                        pending_3d.pop(l_i, None)
                    return

            m2 = re_2d.match(k_name)
            if m2:
                l_i, e_i, proj_kind = int(m2.group(1)), int(m2.group(2)), m2.group(3)
                pe = pending_experts.setdefault((l_i, e_i), {})
                pe[proj_kind] = arr_f32
                classified_count += 1
                if len(pe) == 3:
                    w13 = np.concatenate([pe.pop("gate_proj"), pe.pop("up_proj")], axis=0)
                    w2 = pe.pop("down_proj")
                    pending_experts.pop((l_i, e_i), None)
                    _flush_expert(l_i, e_i, w13, w2)
                return

            m_sh = re_shared_gu.match(k_name)
            if m_sh:
                l_i, p_kind = int(m_sh.group(1)), m_sh.group(2)
                ps = pending_shared.setdefault(l_i, {})
                ps[p_kind] = arr_f32
                classified_count += 1
                if "gate_proj" in ps and "up_proj" in ps:
                    w13_s = np.concatenate([ps.pop("gate_proj"), ps.pop("up_proj")], axis=0)
                    dense_tensors[f"layers.{l_i}.moe.shared_w13.weight"] = w13_s.astype(np.float16)
                return

            m_gdn = re_gdn_split.match(k_name)
            if m_gdn:
                l_i, part_k = int(m_gdn.group(1)), m_gdn.group(2)
                pg = pending_gdn_in.setdefault(l_i, {})
                pg[part_k] = arr_f32
                classified_count += 1
                if all(x in pg for x in ("qkv", "z", "a", "b")):
                    fused_in = np.concatenate([pg.pop("qkv"), pg.pop("z"), pg.pop("a"), pg.pop("b")], axis=0)
                    dense_tensors[f"layers.{l_i}.mixer.in_proj.weight"] = fused_in.astype(np.float16)
                return

            canon = canonicalize_dense_key(k_name)
            if canon is None:
                raise ValueError(f"100% Tensor Accounting Ledger failure: unclassified tensor {k_name!r}")
            if np.issubdtype(arr_f32.dtype, np.integer):
                dense_tensors[canon] = np.ascontiguousarray(arr_f32.astype(np.int64))
            else:
                dt_save = np.float32 if canon.endswith(("dt_bias", "A_log", "score_bias")) else np.float16
                dense_tensors[canon] = np.ascontiguousarray(arr_f32.astype(dt_save))
            classified_count += 1

        def _flush_mlx_q4_expert(
            l_i: int,
            e_i: int,
            w13_q4: np.ndarray,
            w13_s: np.ndarray,
            w13_z: np.ndarray,
            w2_q4: np.ndarray,
            w2_s: np.ndarray,
            w2_z: np.ndarray,
        ) -> None:
            hi13, lo13 = split_q4_u32_to_hi_lo(w13_q4, need_lo=not eff_hi_only)
            hi2, lo2 = split_q4_u32_to_hi_lo(w2_q4, need_lo=not eff_hi_only)
            hi_payload = b"".join(
                [
                    hi13.tobytes(),
                    np.ascontiguousarray(w13_s, dtype=np.float16).tobytes(),
                    np.ascontiguousarray(w13_z, dtype=np.float16).tobytes(),
                    hi2.tobytes(),
                    np.ascontiguousarray(w2_s, dtype=np.float16).tobytes(),
                    np.ascontiguousarray(w2_z, dtype=np.float16).tobytes(),
                ]
            )
            hi_rec = hi_payload + b"\x00" * (layout.hi_stride_bytes - layout.hi_record_bytes)
            slot = l_i * num_experts + e_i
            f_hi.seek(slot * layout.hi_stride_bytes)
            f_hi.write(hi_rec)
            if not eff_hi_only:
                assert lo13 is not None and lo2 is not None
                lo_payload = b"".join([lo13.tobytes(), lo2.tobytes()])
                lo_rec = lo_payload + b"\x00" * (layout.lo_stride_bytes - layout.lo_record_bytes)
                f_lo.seek(slot * layout.lo_stride_bytes)
                f_lo.write(lo_rec)
            written_experts.add((l_i, e_i))

        def _try_flush_mlx_switch_3d(l_i: int) -> None:
            d3 = pending_3d.get(l_i)
            if not d3 or not all(t in d3 for t in ("g_mlx", "u_mlx", "d_mlx")):
                return
            gq, gs, gb, src_gs_g = d3.pop("g_mlx")
            uq, us, ub, src_gs_u = d3.pop("u_mlx")
            dq, ds, db, src_gs_d = d3.pop("d_mlx")
            pending_3d.pop(l_i, None)
            if src_gs_g == 64 and src_gs_u == 64 and src_gs_d == 64:
                for e_i in range(num_experts):
                    w13_q4 = np.concatenate([gq[e_i], uq[e_i]], axis=0)
                    w13_s = np.concatenate([gs[e_i], us[e_i]], axis=0)
                    w13_z = np.concatenate([gb[e_i], ub[e_i]], axis=0)
                    _flush_mlx_q4_expert(l_i, e_i, w13_q4, w13_s, w13_z, dq[e_i], ds[e_i], db[e_i])
                return

            assert src_gs_g == src_gs_u == src_gs_d
            hi_layer_b, lo_layer_b = py_repack_mlx_q4_switch_layer(
                np.ascontiguousarray(gq, dtype=np.uint32).tobytes(),
                np.ascontiguousarray(gs, dtype=np.float16).tobytes(),
                np.ascontiguousarray(gb, dtype=np.float16).tobytes(),
                np.ascontiguousarray(uq, dtype=np.uint32).tobytes(),
                np.ascontiguousarray(us, dtype=np.float16).tobytes(),
                np.ascontiguousarray(ub, dtype=np.float16).tobytes(),
                np.ascontiguousarray(dq, dtype=np.uint32).tobytes(),
                np.ascontiguousarray(ds, dtype=np.float16).tobytes(),
                np.ascontiguousarray(db, dtype=np.float16).tobytes(),
                num_experts,
                hidden_dim,
                moe_inter_dim,
                int(src_gs_g),
                layout.hi_stride_bytes,
                layout.lo_stride_bytes,
                not eff_hi_only,
            )
            base_slot = l_i * num_experts
            f_hi.seek(base_slot * layout.hi_stride_bytes)
            f_hi.write(hi_layer_b)
            if not eff_hi_only:
                f_lo.seek(base_slot * layout.lo_stride_bytes)
                f_lo.write(lo_layer_b)
            for e_i in range(num_experts):
                written_experts.add((l_i, e_i))

        def _try_ingest_mlx_q4_triplet(w_key: str, q_raw: np.ndarray, sc_raw: np.ndarray, bi_raw: np.ndarray) -> bool:
            nonlocal classified_count
            m_ple = re_ple_shard.match(w_key)
            if m_ple and q_raw.ndim == 2:
                if q_raw.shape[-1] * 8 == sc_raw.shape[-1] * 32:
                    _write_ple_q4_g32_part(
                        int(m_ple.group(1)),
                        int(m_ple.group(2)),
                        q_raw,
                        sc_raw.astype(np.float16),
                        bi_raw.astype(np.float16),
                    )
                    classified_count += 1
                    return True
                if q_raw.shape[-1] * 8 == sc_raw.shape[-1] * 64:
                    _write_ple_q4_g32_part(
                        int(m_ple.group(1)),
                        int(m_ple.group(2)),
                        q_raw,
                        np.repeat(sc_raw.astype(np.float16), 2, axis=-1),
                        np.repeat(bi_raw.astype(np.float16), 2, axis=-1),
                    )
                    classified_count += 1
                    return True

            for rx, tag in ((re_sw_g, "g_mlx"), (re_sw_u, "u_mlx"), (re_sw_d, "d_mlx")):
                msw = rx.match(w_key)
                if msw and q_raw.ndim == 3 and (q_raw.shape[-1] * 8) % sc_raw.shape[-1] == 0:
                    src_gs = (q_raw.shape[-1] * 8) // sc_raw.shape[-1]
                    if src_gs in (32, 64, 128):
                        l_i = int(msw.group(1))
                        pending_3d.setdefault(l_i, {})[tag] = (
                            q_raw,
                            sc_raw.astype(np.float16),
                            bi_raw.astype(np.float16),
                            src_gs,
                        )
                        classified_count += 1
                        _try_flush_mlx_switch_3d(l_i)
                        return True

            if (
                q_raw.ndim == 2
                and q_raw.shape[-1] * 8 == sc_raw.shape[-1] * 64
                and not re_shared_gu.match(w_key)
                and not re_gdn_split.match(w_key)
                and not re_mtp_shared_gu.match(w_key)
            ):
                canon = canonicalize_dense_key(w_key)
                if canon is not None and should_quantize_dense_int4(
                    canon, int(q_raw.shape[0]), int(q_raw.shape[1]) * 8
                ):
                    dense_tensors[canon] = PrepackedInt4Weight(
                        qweight=np.ascontiguousarray(q_raw, dtype=np.uint32),
                        scales=np.ascontiguousarray(sc_raw, dtype=np.float16),
                        biases=np.ascontiguousarray(bi_raw, dtype=np.float16),
                    )
                    classified_count += 1
                    return True
            return False

        def _try_flush_deferred(stem_or_wkey: str) -> None:
            dq = deferred_quant.get(stem_or_wkey)
            if dq is None:
                return
            if "mlx_q" in dq and "scales" in dq and "biases" in dq:
                deferred_quant.pop(stem_or_wkey, None)
                w_key = f"{stem_or_wkey}.weight"
                if _try_ingest_mlx_q4_triplet(w_key, dq["mlx_q"], dq["scales"], dq["biases"]):
                    return
                arr_f32 = dequantize_mlx_packed_u32(
                    dq["mlx_q"], dq["scales"], dq["biases"], group_size_hint=mlx_gs_hint
                )
                _ingest_resolved_f32(w_key, arr_f32)
            elif "fp8_w" in dq and "scale_inv" in dq:
                deferred_quant.pop(stem_or_wkey, None)
                w_raw, sc_inv = dq["fp8_w"], dq["scale_inv"]
                if w_raw.ndim == 2:
                    arr_f32 = dequantize_block_fp8(w_raw, sc_inv)
                else:
                    arr_f32 = np.stack([dequantize_block_fp8(w_raw[e], sc_inv[e]) for e in range(w_raw.shape[0])])
                _ingest_resolved_f32(stem_or_wkey, arr_f32)

        for sp in shard_stream:
            with safe_open(str(sp), framework="numpy") as st:
                keys = set(st.keys())
                for k_name in sorted(keys):
                    if is_skipped_multimodal_tensor(k_name):
                        skipped_mm += 1
                        continue
                    if k_name.endswith((".scales", ".biases")):
                        classified_count += 1
                        stem, suffix = k_name.rsplit(".", 1)
                        w_key = f"{stem}.weight"
                        if w_key not in keys:
                            deferred_quant.setdefault(stem, {})[suffix] = tensor_to_f32(st, sp, k_name)
                            _try_flush_deferred(stem)
                        continue
                    if k_name.endswith("_scale_inv"):
                        classified_count += 1
                        base_wkey = k_name[: -len("_scale_inv")]
                        if base_wkey not in keys:
                            deferred_quant.setdefault(base_wkey, {})["scale_inv"] = tensor_to_f32(st, sp, k_name)
                            _try_flush_deferred(base_wkey)
                        continue

                    if k_name.endswith(".weight"):
                        stem = k_name[: -len(".weight")]
                        sc_k, bi_k = f"{stem}.scales", f"{stem}.biases"
                        if sc_k in keys and bi_k in keys:
                            q_raw = st.get_tensor(k_name)
                            sc_raw = tensor_to_f32(st, sp, sc_k)
                            bi_raw = tensor_to_f32(st, sp, bi_k)
                            if _try_ingest_mlx_q4_triplet(k_name, q_raw, sc_raw, bi_raw):
                                continue

                        needs_mlx_q = (sc_k in index_weight_map or bi_k in index_weight_map) and (
                            sc_k not in keys or bi_k not in keys
                        )
                        if needs_mlx_q:
                            dq = deferred_quant.setdefault(stem, {})
                            dq["mlx_q"] = st.get_tensor(k_name)
                            if sc_k in keys:
                                dq["scales"] = tensor_to_f32(st, sp, sc_k)
                            if bi_k in keys:
                                dq["biases"] = tensor_to_f32(st, sp, bi_k)
                            _try_flush_deferred(stem)
                            continue

                    sc_inv_k = f"{k_name}_scale_inv"
                    if sc_inv_k in index_weight_map and sc_inv_k not in keys:
                        deferred_quant.setdefault(k_name, {})["fp8_w"] = tensor_to_f32(st, sp, k_name)
                        _try_flush_deferred(k_name)
                        continue

                    if k_name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
                        _ingest_resolved_f32(k_name, st.get_tensor(k_name).astype(np.int64))
                        continue

                    _ingest_resolved_f32(
                        k_name, read_safetensor_as_f32(st, sp, k_name, keys, mlx_group_size=mlx_gs_hint)
                    )

            if delete_shards_after_pack:
                sp.unlink(missing_ok=True)

        f_hi.flush()
        f_lo.flush()

    _maybe_finalize_ple_bin(force_partial=True)

    expected_e = num_layers * num_experts
    if len(written_experts) != expected_e:
        raise RuntimeError(f"Expected {expected_e} routed experts, wrote {len(written_experts)}")

    eff_mtp_repo = mtp_repo_id if mtp_repo_id is not None else infer_default_mtp_repo(model_id)
    if eff_mtp_repo and not any(k.startswith("mtp.") for k in dense_tensors):
        try:
            graft_mtp_from_hf_repo(
                eff_mtp_repo,
                odir,
                dense_tensors,
                model_type=mtype,
                num_experts=num_experts,
                top_k=top_k,
                hidden_dim=hidden_dim,
                moe_inter_dim=moe_inter_dim,
                hi_only=eff_hi_only,
            )
        except Exception as exc:
            print(f"[zmoe mtp] Warning: could not graft MTP from {eff_mtp_repo}: {exc}", flush=True)

    save_file(flatten_dense_for_safetensors(dense_tensors), str(odir / "dense.safetensors"))

    meta_names = (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    )
    for meta_file in meta_names:
        src_m = sdir / meta_file
        if src_m.exists():
            shutil.copy2(src_m, odir / meta_file)

    has_ple = (odir / "ple_ngram.bin").exists()
    manifest = ZMoeManifest(
        format_version="zmoe-2plus2-v1",
        model_id=model_id or sdir.name,
        model_type=mtype,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        moe_inter_dim=moe_inter_dim,
        group_size=GROUP_SIZE,
        layout=asdict(layout),
        skipped_multimodal_tensors=skipped_mm,
        classified_tensor_count=classified_count,
        has_ple_table=has_ple,
        ple_row_bytes=ple_row_bytes_found if has_ple else 0,
        has_native_mtp=any(k.startswith("mtp.") for k in dense_tensors),
        layer_types=layer_types,
        hi_only=eff_hi_only,
        ple_layer_idx=ple_layer_idx_found if has_ple else -1,
        ple_format=ple_format_found if has_ple else "int8",
        profile=norm_prof,
    )
    manifest.save(odir)
    return manifest
