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

from zeromoe._rs import StreamingGgufIngester, py_repack_mlx_q4_switch_layer
from zeromoe.checkpoints.manifest import (
    GROUP_SIZE,
    ExpertRecordLayout,
    PrepackedInt4Weight,
    PrepackedInt8Weight,
    ZMoeManifest,
    classify_dense_kld_tier,
    dequantize_block_fp8,
    flatten_dense_for_safetensors,
    is_skipped_multimodal_tensor,
    normalize_checkpoint_profile,
    pack_matrix_int4_g64,
    pack_matrix_int8_g32,
    pack_single_expert_record,
    pack_single_expert_record_v2,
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
    "convert_gguf_to_zmoe",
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
    format_version: int = 1,
    kld_dense: bool | None = None,
    max_outliers: int = 8,
    act_scales_by_layer: dict[int, tuple[np.ndarray | None, np.ndarray | None]] | None = None,
) -> ZMoeManifest:
    """Convert a local HuggingFace / MLX MoE checkpoint directory into a `.zmoe` (`v1` or `v2`) slab."""
    from safetensors import safe_open

    norm_prof = normalize_checkpoint_profile(profile, hi_only=hi_only)
    eff_hi_only = hi_only or (norm_prof == "S")
    eff_v2 = int(format_version) == 2 or norm_prof in ("M3", "N-FAST")
    eff_kld = (norm_prof in ("M3", "N-FAST")) if kld_dense is None else bool(kld_dense)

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
    mid_path = odir / "experts_mid.bin"
    lo1_path = odir / "experts_lo1.bin"
    outlier_tensors: dict[str, np.ndarray] = {}
    total_outlier_cols = 0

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

    f_hi = open(hi_path, "wb")
    f_lo = None if eff_v2 else open(lo_path, "wb")
    f_mid = open(mid_path, "wb") if eff_v2 else None
    f_lo1 = open(lo1_path, "wb") if eff_v2 else None
    try:
        f_hi.truncate(num_layers * num_experts * layout.hi_stride_bytes)
        if f_lo is not None:
            f_lo.truncate(0 if eff_hi_only else num_layers * num_experts * layout.lo_stride_bytes)
        if f_mid is not None and f_lo1 is not None:
            f_mid.truncate(0 if eff_hi_only else num_layers * num_experts * layout.mid_stride_bytes)
            f_lo1.truncate(0 if eff_hi_only else num_layers * num_experts * layout.lo1_stride_bytes)

        def _flush_expert(l_i: int, e_i: int, w13_arr: np.ndarray, w2_arr: np.ndarray) -> None:
            nonlocal total_outlier_cols
            if hidden_dim != 2 * moe_inter_dim and w13_arr.shape == (hidden_dim, 2 * moe_inter_dim):
                w13_arr = w13_arr.T
            if moe_inter_dim != hidden_dim and w2_arr.shape == (moe_inter_dim, hidden_dim):
                w2_arr = w2_arr.T
            slot = l_i * num_experts + e_i
            if eff_v2:
                assert f_mid is not None and f_lo1 is not None
                act_w13, act_w2 = (None, None)
                if act_scales_by_layer is not None and int(l_i) in act_scales_by_layer:
                    act_w13, act_w2 = act_scales_by_layer[int(l_i)]
                hi_rec, mid_rec, lo1_rec, out_dict = pack_single_expert_record_v2(
                    w13_arr, w2_arr, layout, act_w13=act_w13, act_w2=act_w2, max_outliers=max_outliers
                )
                f_hi.seek(slot * layout.hi_stride_bytes)
                f_hi.write(hi_rec)
                if not eff_hi_only:
                    f_mid.seek(slot * layout.mid_stride_bytes)
                    f_mid.write(mid_rec)
                    f_lo1.seek(slot * layout.lo1_stride_bytes)
                    f_lo1.write(lo1_rec)
                if out_dict["w13_outlier_idx"].size > 0:
                    outlier_tensors[f"layers.{l_i}.experts.{e_i}.w13_outlier_idx"] = out_dict["w13_outlier_idx"]
                    outlier_tensors[f"layers.{l_i}.experts.{e_i}.w13_outlier_w"] = out_dict["w13_outlier_w"]
                    total_outlier_cols += int(out_dict["w13_outlier_idx"].size)
                if out_dict["w2_outlier_idx"].size > 0:
                    outlier_tensors[f"layers.{l_i}.experts.{e_i}.w2_outlier_idx"] = out_dict["w2_outlier_idx"]
                    outlier_tensors[f"layers.{l_i}.experts.{e_i}.w2_outlier_w"] = out_dict["w2_outlier_w"]
                    total_outlier_cols += int(out_dict["w2_outlier_idx"].size)
            else:
                assert f_lo is not None
                hi_rec, lo_rec = pack_single_expert_record(w13_arr, w2_arr, layout)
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
                fp32_suffixes = ("dt_bias", "A_log", "score_bias") + (("router.weight",) if eff_kld else ())
                dt_save = np.float32 if canon.endswith(fp32_suffixes) else np.float16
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
            if eff_v2:
                for e_i in range(num_experts):
                    g_f = dequantize_mlx_packed_u32(gq[e_i], gs[e_i], gb[e_i], group_size_hint=src_gs_g)
                    u_f = dequantize_mlx_packed_u32(uq[e_i], us[e_i], ub[e_i], group_size_hint=src_gs_u)
                    d_f = dequantize_mlx_packed_u32(dq[e_i], ds[e_i], db[e_i], group_size_hint=src_gs_d)
                    _flush_expert(l_i, e_i, np.concatenate([g_f, u_f], axis=0), d_f)
                return
            if src_gs_g == 64 and src_gs_u == 64 and src_gs_d == 64:
                for e_i in range(num_experts):
                    w13_q4 = np.concatenate([gq[e_i], uq[e_i]], axis=0)
                    w13_s = np.concatenate([gs[e_i], us[e_i]], axis=0)
                    w13_z = np.concatenate([gb[e_i], ub[e_i]], axis=0)
                    _flush_mlx_q4_expert(l_i, e_i, w13_q4, w13_s, w13_z, dq[e_i], ds[e_i], db[e_i])
                return

            assert src_gs_g == src_gs_u == src_gs_d
            assert f_lo is not None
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
        if f_lo is not None:
            f_lo.flush()
        if f_mid is not None:
            f_mid.flush()
        if f_lo1 is not None:
            f_lo1.flush()
    finally:
        f_hi.close()
        if f_lo is not None:
            f_lo.close()
        if f_mid is not None:
            f_mid.close()
        if f_lo1 is not None:
            f_lo1.close()

    if eff_v2:
        if outlier_tensors:
            save_file(outlier_tensors, str(odir / "outliers.safetensors"))
        else:
            save_file({"_outlier_empty": np.zeros((0,), dtype=np.uint16)}, str(odir / "outliers.safetensors"))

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

    save_file(flatten_dense_for_safetensors(dense_tensors, kld_protect=eff_kld), str(odir / "dense.safetensors"))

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
        format_version=2 if eff_v2 else "zmoe-2plus2-v1",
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
        outlier_cols={"max_outliers": int(max_outliers), "total_outlier_cols": int(total_outlier_cols)}
        if eff_v2
        else None,
    )
    manifest.save(odir)
    return manifest


_GGUF_ARCH_TO_MODEL_TYPE = {
    "qwen3moe": "qwen3_moe",
    "qwen3_moe": "qwen3_moe",
    "qwen35moe": "qwen3_5_moe",
    "qwen36moe": "qwen3_6_moe",
    "qwen4moe": "qwen4_moe",
    "qwen4_moe": "qwen4_moe",
    "olmoe": "olmoe",
    "deepseek2": "deepseek_v3",
    "glm4moe": "glm4_moe",
}


def _gguf_meta_dict(ingester: StreamingGgufIngester) -> dict[str, Any]:
    raw = json.loads(ingester.metadata_json())
    return dict(raw) if isinstance(raw, dict) else {}


def _map_gguf_dense_name(gguf_name: str) -> str | None:
    top_map = {
        "token_embd.weight": "embed_tokens.weight",
        "output_norm.weight": "norm.weight",
        "output.weight": "lm_head.weight",
    }
    if gguf_name in top_map:
        return top_map[gguf_name]
    m = re.match(r"^blk\.(\d+)\.(.+)$", gguf_name)
    if not m:
        return None
    l_idx, rest = m.group(1), m.group(2)
    layer_map = {
        "attn_norm.weight": "input_layernorm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        # Attention / QSA (Sparse Indexer)
        "attn_q.weight": "attn.q_proj.weight",
        "attn_k.weight": "attn.k_proj.weight",
        "attn_v.weight": "attn.v_proj.weight",
        "attn_output.weight": "attn.o_proj.weight",
        "attn_q_norm.weight": "attn.q_norm.weight",
        "attn_k_norm.weight": "attn.k_norm.weight",
        "attn_idx_q.weight": "attn.idx_q.weight",
        "attn_idx_k.weight": "attn.idx_k.weight",
        "idx_q.weight": "attn.idx_q.weight",
        "idx_k.weight": "attn.idx_k.weight",
        "attn_indexer_qk.weight": "attn.indexer.index_qk_proj.weight",
        "idx_qk.weight": "attn.indexer.index_qk_proj.weight",
        "attn_indexer_q_norm.weight": "attn.indexer.q_layernorm.weight",
        "idx_q_norm.weight": "attn.indexer.q_layernorm.weight",
        "attn_indexer_k_norm.weight": "attn.indexer.k_layernorm.weight",
        "idx_k_norm.weight": "attn.indexer.k_layernorm.weight",
        # GDN (GatedDeltaNet)
        "ssm_in.weight": "mixer.in_proj.weight",
        "ssm_conv1d.weight": "mixer.conv1d.weight",
        "ssm_norm.weight": "mixer.norm.weight",
        "ssm_out.weight": "mixer.out_proj.weight",
        "ssm_dt.bias": "mixer.dt_bias",
        "ssm_a": "mixer.A_log",
        "ssm_a.weight": "mixer.A_log",
        # MoE dense
        "ffn_gate_inp.weight": "moe.router.weight",
        "ffn_exp_probs_b.bias": "moe.router.score_bias",
        "ffn_down_shexp.weight": "moe.shared_w2.weight",
        "ffn_gate_inp_shexp.weight": "moe.shared_gate.weight",
        # HyperConnections
        "attn_hc_norm.weight": "attn_hyper_connection.hc_norm.weight",
        "attn_hc_mix_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hc_mix_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
        "attn_hc_inject.weight": "attn_hyper_connection.block_inject_weight.weight",
        "mlp_hc_norm.weight": "mlp_hyper_connection.hc_norm.weight",
        "mlp_hc_mix_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hc_mix_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
        "mlp_hc_inject.weight": "mlp_hyper_connection.block_inject_weight.weight",
        # Per-Layer Embeddings (PLE)
        "ple_conv1d.weight": "ple.conv1d.weight",
        "ple_key_proj.weight": "ple.key_proj.weight",
        "ple_value_proj.weight": "ple.value_proj.weight",
        "ple_norm_conv.weight": "ple.norm_conv.weight",
        "ple_norm_key.weight": "ple.norm_key.weight",
        "ple_norm_query.weight": "ple.norm_query.weight",
        "ple_proj.weight": "ple.proj.weight",
    }
    if rest in layer_map:
        return f"layers.{l_idx}.{layer_map[rest]}"
    return None


def _concat_packed_dense(chunks: list[Any]) -> Any:
    if len(chunks) == 1:
        return chunks[0]
    first = chunks[0]
    if isinstance(first, PrepackedInt8Weight):
        return PrepackedInt8Weight(
            qweight_i8=np.ascontiguousarray(np.concatenate([c.qweight_i8 for c in chunks], axis=0)),
            scales=np.ascontiguousarray(np.concatenate([c.scales for c in chunks], axis=0)),
            biases=np.ascontiguousarray(np.concatenate([c.biases for c in chunks], axis=0)),
        )
    if isinstance(first, PrepackedInt4Weight):
        return PrepackedInt4Weight(
            qweight=np.ascontiguousarray(np.concatenate([c.qweight for c in chunks], axis=0)),
            scales=np.ascontiguousarray(np.concatenate([c.scales for c in chunks], axis=0)),
            biases=np.ascontiguousarray(np.concatenate([c.biases for c in chunks], axis=0)),
        )
    return np.ascontiguousarray(np.concatenate(chunks, axis=0))


def _pack_dense_with_tier(canon: str, arr_f32: np.ndarray, *, tier: str, quant_int4: bool) -> Any:
    if tier == "int8_g32" and arr_f32.ndim == 2:
        return pack_matrix_int8_g32(arr_f32)
    if tier == "int4_g64" and arr_f32.ndim == 2 and quant_int4:
        return pack_matrix_int4_g64(arr_f32)
    if tier == "fp32":
        return np.ascontiguousarray(arr_f32, dtype=np.float32)
    return np.ascontiguousarray(arr_f32, dtype=np.float16)


def _stream_pack_gguf_dense(
    ingester: StreamingGgufIngester,
    t_name: str,
    canon: str,
    info_map: dict[str, dict[str, Any]],
    *,
    kld_dense: bool,
    max_chunk_bytes: int,
) -> Any:
    """Pack a GGUF dense tensor using bounded row-chunked streaming for large 2D matrices."""
    t_info = info_map.get(t_name)
    if t_info is not None and len(t_info.get("dims", ())) == 2:
        in_d = int(t_info["dims"][0])
        out_d = int(t_info["dims"][1])
        if out_d * in_d * 4 > max_chunk_bytes and out_d > 1:
            chunk_rows = max(1, max_chunk_bytes // max(1, in_d * 4))
            if chunk_rows < out_d:
                if kld_dense:
                    tier = classify_dense_kld_tier(canon, out_d, in_d)
                    q4_ok = tier == "int4_g64" and should_quantize_dense_int4(canon, out_d, in_d)
                else:
                    q4_ok = should_quantize_dense_int4(canon, out_d, in_d)
                    if q4_ok:
                        tier = "int4_g64"
                    elif canon.endswith(("dt_bias", "A_log", "score_bias")):
                        tier = "fp32"
                    else:
                        tier = "fp16"
                chunks: list[Any] = []
                for row_start in range(0, out_d, chunk_rows):
                    cnt = min(chunk_rows, out_d - row_start)
                    c_shape, c_raw = ingester.read_tensor_rows_f32(t_name, row_start, cnt)
                    c_arr = np.frombuffer(c_raw, dtype=np.float32).reshape(tuple(c_shape))
                    chunks.append(_pack_dense_with_tier(canon, c_arr, tier=tier, quant_int4=q4_ok))
                return _concat_packed_dense(chunks)
    shape, raw_f32 = ingester.read_tensor_f32(t_name)
    arr = np.frombuffer(raw_f32, dtype=np.float32).reshape(tuple(shape))
    return _pack_dense_tensor_bounded(canon, arr, kld_dense=kld_dense)


def _pack_dense_tensor_bounded(canon: str, arr_f32: np.ndarray, *, kld_dense: bool) -> Any:
    if not kld_dense:
        if arr_f32.ndim == 2 and should_quantize_dense_int4(canon, int(arr_f32.shape[0]), int(arr_f32.shape[1])):
            return pack_matrix_int4_g64(arr_f32)
        dt_save = np.float32 if canon.endswith(("dt_bias", "A_log", "score_bias")) else np.float16
        return np.ascontiguousarray(arr_f32.astype(dt_save))
    tier = classify_dense_kld_tier(
        canon,
        int(arr_f32.shape[0]) if arr_f32.ndim >= 1 else 1,
        int(arr_f32.shape[1]) if arr_f32.ndim >= 2 else 1,
    )
    if tier == "int8_g32" and arr_f32.ndim == 2:
        return pack_matrix_int8_g32(arr_f32)
    if (
        tier == "int4_g64"
        and arr_f32.ndim == 2
        and should_quantize_dense_int4(canon, int(arr_f32.shape[0]), int(arr_f32.shape[1]))
    ):
        return pack_matrix_int4_g64(arr_f32)
    if tier == "fp32":
        return np.ascontiguousarray(arr_f32, dtype=np.float32)
    return np.ascontiguousarray(arr_f32, dtype=np.float16)


def _write_tokenizer_from_gguf_meta(meta: dict[str, Any], odir: Path) -> None:
    """Reconstruct HuggingFace `tokenizer.json` and `tokenizer_config.json` from GGUF metadata when present."""
    tokens = meta.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        return
    merges_raw = meta.get("tokenizer.ggml.merges")
    merges: list[str] = [str(m) for m in merges_raw] if isinstance(merges_raw, list) else []
    tok_model = str(meta.get("tokenizer.ggml.model", "gpt2")).lower()
    vocab = {str(tok): idx for idx, tok in enumerate(tokens)}

    eos_id = meta.get("tokenizer.ggml.eos_token_id")
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    pad_id = meta.get("tokenizer.ggml.padding_token_id")
    unk_id = meta.get("tokenizer.ggml.unknown_token_id")
    eos_tok = str(tokens[int(eos_id)]) if isinstance(eos_id, int) and 0 <= eos_id < len(tokens) else None
    bos_tok = str(tokens[int(bos_id)]) if isinstance(bos_id, int) and 0 <= bos_id < len(tokens) else None
    unk_tok = str(tokens[int(unk_id)]) if isinstance(unk_id, int) and 0 <= unk_id < len(tokens) else None

    added_tokens: list[dict[str, Any]] = []
    seen_special: set[int] = set()
    for tid in (bos_id, eos_id, pad_id, unk_id):
        if isinstance(tid, int) and 0 <= tid < len(tokens) and tid not in seen_special:
            seen_special.add(tid)
            added_tokens.append(
                {
                    "id": tid,
                    "content": str(tokens[tid]),
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
            )

    if tok_model in ("gpt2", "bpe") or merges:
        is_byte_level = tok_model == "gpt2" or any("Ġ" in t for t in tokens[:2048])
        pre_tok = (
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
            if is_byte_level
            else {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": True}
        )
        decoder = (
            {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True}
            if is_byte_level
            else {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": True}
        )
        tok_json: dict[str, Any] = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added_tokens,
            "normalizer": None,
            "pre_tokenizer": pre_tok,
            "post_processor": None,
            "decoder": decoder,
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": unk_tok,
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": not is_byte_level,
                "ignore_merges": False,
                "vocab": vocab,
                "merges": merges,
            },
        }
        (odir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    tcfg: dict[str, Any] = {}
    if eos_tok is not None:
        tcfg["eos_token"] = eos_tok
    if bos_tok is not None:
        tcfg["bos_token"] = bos_tok
    chat_tmpl = meta.get("tokenizer.chat_template")
    if isinstance(chat_tmpl, str) and chat_tmpl.strip():
        tcfg["chat_template"] = chat_tmpl
    if tcfg:
        (odir / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2) + "\n", encoding="utf-8")


def convert_gguf_to_zmoe(
    gguf_paths: str | Path | list[str | Path],
    out_dir: str | Path,
    *,
    model_id: str | None = None,
    profile: str | None = "M3",
    format_version: int = 2,
    kld_dense: bool = True,
    max_outliers: int = 8,
    max_buffer_bytes: int = 1_500_000_000,
    act_scales_by_layer: dict[int, tuple[np.ndarray | None, np.ndarray | None]] | None = None,
    delete_gguf_after_pack: bool = False,
) -> ZMoeManifest:
    """Zero-disk-doubling streaming GGUF v3 -> `.zmoe v2` (`2+1+1` + `FP16` outliers) converter.

    Reads GGUF headers once, then streams tensors layer-by-layer (and expert-by-expert for 3D expert tensors)
    keeping peak temporary buffer strictly below `max_buffer_bytes` (`< 1.5 GiB` default).
    """
    if isinstance(gguf_paths, str | Path):
        p_list = [Path(gguf_paths)]
    else:
        p_list = [Path(p) for p in gguf_paths]
    if not p_list:
        raise ValueError("At least one GGUF path is required")
    if max_buffer_bytes <= 0:
        raise ValueError("max_buffer_bytes must be positive")

    norm_prof = normalize_checkpoint_profile(profile)
    eff_hi_only = norm_prof == "S"
    eff_v2 = int(format_version) == 2 or norm_prof in ("M3", "N-FAST")
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    ingester = StreamingGgufIngester([str(p) for p in p_list])
    meta = _gguf_meta_dict(ingester)
    arch = str(meta.get("general.architecture", "qwen3moe")).lower()
    mtype = _GGUF_ARCH_TO_MODEL_TYPE.get(arch, arch)

    num_layers = int(meta.get(f"{arch}.block_count", 0))
    num_experts = int(meta.get(f"{arch}.expert_count", 0))
    top_k = int(meta.get(f"{arch}.expert_used_count", 8))
    hidden_dim = int(meta.get(f"{arch}.embedding_length", 0))
    moe_inter_dim = int(
        meta.get(f"{arch}.expert_feed_forward_length") or meta.get(f"{arch}.feed_forward_length", 0)
    )
    if num_layers <= 0 or num_experts <= 0 or hidden_dim <= 0 or moe_inter_dim <= 0:
        raise ValueError(
            f"Incomplete GGUF MoE metadata for arch={arch!r}: layers={num_layers}, "
            f"experts={num_experts}, hidden={hidden_dim}, inter={moe_inter_dim}"
        )

    num_heads = int(meta.get(f"{arch}.attention.head_count", max(1, hidden_dim // 128)))
    num_kv_heads = int(meta.get(f"{arch}.attention.head_count_kv", num_heads))
    rms_eps = float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
    rope_theta = float(meta.get(f"{arch}.rope.freq_base", 1000000.0))

    cfg_dict: dict[str, Any] = {
        "model_type": mtype,
        "num_hidden_layers": num_layers,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "hidden_size": hidden_dim,
        "moe_intermediate_size": moe_inter_dim,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_theta,
    }
    if f"{arch}.attention.key_length" in meta:
        cfg_dict["head_dim"] = int(meta[f"{arch}.attention.key_length"])
    if mtype == "olmoe":
        cfg_dict["norm_topk_prob"] = False
    (odir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    _write_tokenizer_from_gguf_meta(meta, odir)

    layout = ExpertRecordLayout.from_dims(hidden_dim, moe_inter_dim)
    info_map = {str(it["name"]): it for it in ingester.tensor_infos()}
    tensor_names = set(info_map.keys())
    max_chunk_bytes = max(1024, min(int(max_buffer_bytes) // 4, 64 * 1024 * 1024))
    dense_tensors: dict[str, Any] = {}
    outlier_tensors: dict[str, np.ndarray] = {}
    total_outlier_cols = 0
    classified_count = 0

    def _read_2d_or_nd(t_name: str) -> np.ndarray:
        shape, raw_f32 = ingester.read_tensor_f32(t_name)
        return np.frombuffer(raw_f32, dtype=np.float32).reshape(tuple(shape)).copy()

    # 1) Stream global non-layer dense tensors (row-chunked if large 2D matrix)
    for t_name in ("token_embd.weight", "output_norm.weight", "output.weight"):
        if t_name in tensor_names:
            canon = _map_gguf_dense_name(t_name)
            assert canon is not None
            dense_tensors[canon] = _stream_pack_gguf_dense(
                ingester, t_name, canon, info_map, kld_dense=kld_dense, max_chunk_bytes=max_chunk_bytes
            )
            classified_count += 1

    hi_path = odir / "experts_hi.bin"
    mid_path = odir / "experts_mid.bin"
    lo1_path = odir / "experts_lo1.bin"
    lo_path = odir / "experts_lo.bin"

    f_hi = open(hi_path, "wb")
    f_mid = open(mid_path, "wb") if eff_v2 else None
    f_lo1 = open(lo1_path, "wb") if eff_v2 else None
    f_lo = None if eff_v2 else open(lo_path, "wb")
    written_experts = 0

    try:
        f_hi.truncate(num_layers * num_experts * layout.hi_stride_bytes)
        if f_mid is not None and f_lo1 is not None:
            f_mid.truncate(0 if eff_hi_only else num_layers * num_experts * layout.mid_stride_bytes)
            f_lo1.truncate(0 if eff_hi_only else num_layers * num_experts * layout.lo1_stride_bytes)
        if f_lo is not None:
            f_lo.truncate(0 if eff_hi_only else num_layers * num_experts * layout.lo_stride_bytes)

        # 2) Stream strictly layer-by-layer (each dense tensor + each individual expert slice)
        for l_idx in range(num_layers):
            pfx = f"blk.{l_idx}."
            layer_names = sorted(n for n in tensor_names if n.startswith(pfx))
            pending_sh: dict[str, np.ndarray] = {}
            pending_gdn: dict[str, np.ndarray] = {}

            for t_name in layer_names:
                rest = t_name[len(pfx) :]
                if rest in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
                    continue
                if re.match(r"^ffn_(gate|up|down)\.\d+\.weight$", rest):
                    continue
                if rest in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight"):
                    pending_sh[rest] = _read_2d_or_nd(t_name)
                    classified_count += 1
                    if "ffn_gate_shexp.weight" in pending_sh and "ffn_up_shexp.weight" in pending_sh:
                        w13_s = np.concatenate(
                            [pending_sh.pop("ffn_gate_shexp.weight"), pending_sh.pop("ffn_up_shexp.weight")],
                            axis=0,
                        )
                        c_key = f"layers.{l_idx}.moe.shared_w13.weight"
                        dense_tensors[c_key] = _pack_dense_tensor_bounded(c_key, w13_s, kld_dense=kld_dense)
                    continue
                gdn_part = {
                    "attn_qkv.weight": "qkv",
                    "ssm_qkv.weight": "qkv",
                    "attn_qkv_gate.weight": "z",
                    "attn_gate.weight": "z",
                    "ssm_z.weight": "z",
                    "ssm_alpha.weight": "a",
                    "ssm_beta.weight": "b",
                }.get(rest)
                if gdn_part is not None:
                    pending_gdn[gdn_part] = _read_2d_or_nd(t_name)
                    classified_count += 1
                elif rest == "ssm_beta_alpha.weight":
                    ba_arr = _read_2d_or_nd(t_name)
                    half_r = int(ba_arr.shape[0]) // 2
                    pending_gdn["b"] = np.ascontiguousarray(ba_arr[:half_r])
                    pending_gdn["a"] = np.ascontiguousarray(ba_arr[half_r:])
                    classified_count += 1
                if gdn_part is not None or rest == "ssm_beta_alpha.weight":
                    if all(k in pending_gdn for k in ("qkv", "z", "a", "b")):
                        in_proj_w = np.concatenate(
                            [pending_gdn.pop("qkv"), pending_gdn.pop("z"), pending_gdn.pop("a"), pending_gdn.pop("b")],
                            axis=0,
                        )
                        c_key = f"layers.{l_idx}.mixer.in_proj.weight"
                        dense_tensors[c_key] = _pack_dense_tensor_bounded(c_key, in_proj_w, kld_dense=kld_dense)
                    continue
                canon = _map_gguf_dense_name(t_name)
                if canon is None:
                    continue
                dense_tensors[canon] = _stream_pack_gguf_dense(
                    ingester, t_name, canon, info_map, kld_dense=kld_dense, max_chunk_bytes=max_chunk_bytes
                )
                classified_count += 1

            has_3d = all(
                f"{pfx}{fn}" in tensor_names
                for fn in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
            )
            for e_idx in range(num_experts):
                if has_3d:
                    sg, g_raw = ingester.read_tensor_slice_f32(f"{pfx}ffn_gate_exps.weight", e_idx)
                    su, u_raw = ingester.read_tensor_slice_f32(f"{pfx}ffn_up_exps.weight", e_idx)
                    sd, d_raw = ingester.read_tensor_slice_f32(f"{pfx}ffn_down_exps.weight", e_idx)
                    g_arr = np.frombuffer(g_raw, dtype=np.float32).reshape(tuple(sg))
                    u_arr = np.frombuffer(u_raw, dtype=np.float32).reshape(tuple(su))
                    w13_arr = np.concatenate([g_arr, u_arr], axis=0)
                    w2_arr = np.frombuffer(d_raw, dtype=np.float32).reshape(tuple(sd))
                    classified_count += 3
                else:
                    g_arr = _read_2d_or_nd(f"{pfx}ffn_gate.{e_idx}.weight")
                    u_arr = _read_2d_or_nd(f"{pfx}ffn_up.{e_idx}.weight")
                    w13_arr = np.concatenate([g_arr, u_arr], axis=0)
                    w2_arr = _read_2d_or_nd(f"{pfx}ffn_down.{e_idx}.weight")
                    classified_count += 3

                if hidden_dim != 2 * moe_inter_dim and w13_arr.shape == (hidden_dim, 2 * moe_inter_dim):
                    w13_arr = w13_arr.T
                if moe_inter_dim != hidden_dim and w2_arr.shape == (moe_inter_dim, hidden_dim):
                    w2_arr = w2_arr.T

                slot = l_idx * num_experts + e_idx
                if eff_v2:
                    assert f_mid is not None and f_lo1 is not None
                    act_w13, act_w2 = (None, None)
                    if act_scales_by_layer is not None and l_idx in act_scales_by_layer:
                        act_w13, act_w2 = act_scales_by_layer[l_idx]
                    hi_rec, mid_rec, lo1_rec, out_dict = pack_single_expert_record_v2(
                        w13_arr, w2_arr, layout, act_w13=act_w13, act_w2=act_w2, max_outliers=max_outliers
                    )
                    f_hi.seek(slot * layout.hi_stride_bytes)
                    f_hi.write(hi_rec)
                    if not eff_hi_only:
                        f_mid.seek(slot * layout.mid_stride_bytes)
                        f_mid.write(mid_rec)
                        f_lo1.seek(slot * layout.lo1_stride_bytes)
                        f_lo1.write(lo1_rec)
                    if out_dict["w13_outlier_idx"].size > 0:
                        outlier_tensors[f"layers.{l_idx}.experts.{e_idx}.w13_outlier_idx"] = out_dict["w13_outlier_idx"]
                        outlier_tensors[f"layers.{l_idx}.experts.{e_idx}.w13_outlier_w"] = out_dict["w13_outlier_w"]
                        total_outlier_cols += int(out_dict["w13_outlier_idx"].size)
                    if out_dict["w2_outlier_idx"].size > 0:
                        outlier_tensors[f"layers.{l_idx}.experts.{e_idx}.w2_outlier_idx"] = out_dict["w2_outlier_idx"]
                        outlier_tensors[f"layers.{l_idx}.experts.{e_idx}.w2_outlier_w"] = out_dict["w2_outlier_w"]
                        total_outlier_cols += int(out_dict["w2_outlier_idx"].size)
                else:
                    assert f_lo is not None
                    hi_rec, lo_rec = pack_single_expert_record(w13_arr, w2_arr, layout)
                    f_hi.seek(slot * layout.hi_stride_bytes)
                    f_hi.write(hi_rec)
                    if not eff_hi_only:
                        f_lo.seek(slot * layout.lo_stride_bytes)
                        f_lo.write(lo_rec)
                written_experts += 1

        f_hi.flush()
        if f_mid is not None:
            f_mid.flush()
        if f_lo1 is not None:
            f_lo1.flush()
        if f_lo is not None:
            f_lo.flush()
    finally:
        f_hi.close()
        if f_mid is not None:
            f_mid.close()
        if f_lo1 is not None:
            f_lo1.close()
        if f_lo is not None:
            f_lo.close()

    if eff_v2:
        if outlier_tensors:
            save_file(outlier_tensors, str(odir / "outliers.safetensors"))
        else:
            save_file({"_outlier_empty": np.zeros((0,), dtype=np.uint16)}, str(odir / "outliers.safetensors"))

    save_file(flatten_dense_for_safetensors(dense_tensors, kld_protect=kld_dense), str(odir / "dense.safetensors"))

    if delete_gguf_after_pack:
        for gp in p_list:
            gp.unlink(missing_ok=True)

    manifest = ZMoeManifest(
        format_version=2 if eff_v2 else "zmoe-2plus2-v1",
        model_id=model_id or p_list[0].stem,
        model_type=mtype,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        moe_inter_dim=moe_inter_dim,
        group_size=GROUP_SIZE,
        layout=asdict(layout),
        skipped_multimodal_tensors=0,
        classified_tensor_count=classified_count,
        hi_only=eff_hi_only,
        profile=norm_prof,
        outlier_cols={"max_outliers": int(max_outliers), "total_outlier_cols": int(total_outlier_cols)}
        if eff_v2
        else None,
    )
    manifest.save(odir)
    return manifest
