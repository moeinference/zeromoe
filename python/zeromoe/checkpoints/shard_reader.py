"""Safetensors Shard Helpers, Synthetic Slab Builder, and Streaming Hub Puller."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from zeromoe.checkpoints.manifest import (
    GROUP_SIZE,
    ExpertRecordLayout,
    ZMoeManifest,
    dequantize_block_fp8,
    flatten_dense_for_safetensors,
    is_skipped_multimodal_tensor,
    normalize_checkpoint_profile,
    pack_single_expert_record,
    pack_single_expert_record_v2,
)


def build_zmoe_slab_from_experts(
    out_dir: str | Path,
    *,
    model_id: str,
    model_type: str,
    num_layers: int,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    moe_inter_dim: int,
    expert_weights_iter: Any,
    dense_tensors: dict[str, np.ndarray],
    skipped_multimodal_count: int = 0,
    profile: str = "M",
    format_version: int = 1,
    kld_dense: bool = False,
    max_outliers: int = 8,
    act_scales_by_layer: dict[int, tuple[np.ndarray | None, np.ndarray | None]] | None = None,
) -> ZMoeManifest:
    """Stream-build a `.zmoe` v1 (`2+2`) or v2 (`2+1+1` + `FP16` outliers) directory from an expert iterator."""
    norm_prof = normalize_checkpoint_profile(profile)
    hi_only = norm_prof == "S"
    eff_v2 = int(format_version) == 2 or norm_prof in ("M3", "N-FAST")
    eff_kld = bool(kld_dense or norm_prof in ("M3", "N-FAST"))
    slab_path = Path(out_dir)
    slab_path.mkdir(parents=True, exist_ok=True)
    layout = ExpertRecordLayout.from_dims(hidden_dim, moe_inter_dim)

    hi_path = slab_path / "experts_hi.bin"
    total_hi = num_layers * num_experts * layout.hi_stride_bytes
    seen: set[tuple[int, int]] = set()
    outlier_tensors: dict[str, np.ndarray] = {}
    total_outlier_cols = 0

    if eff_v2:
        mid_path = slab_path / "experts_mid.bin"
        lo1_path = slab_path / "experts_lo1.bin"
        total_mid = 0 if hi_only else num_layers * num_experts * layout.mid_stride_bytes
        total_lo1 = 0 if hi_only else num_layers * num_experts * layout.lo1_stride_bytes
        with open(hi_path, "wb") as f_hi, open(mid_path, "wb") as f_mid, open(lo1_path, "wb") as f_lo1:
            f_hi.truncate(total_hi)
            f_mid.truncate(total_mid)
            f_lo1.truncate(total_lo1)
            for l_idx, e_idx, w13, w2 in expert_weights_iter:
                act_w13, act_w2 = (None, None)
                if act_scales_by_layer is not None and int(l_idx) in act_scales_by_layer:
                    act_w13, act_w2 = act_scales_by_layer[int(l_idx)]
                hi_rec, mid_rec, lo1_rec, out_dict = pack_single_expert_record_v2(
                    w13,
                    w2,
                    layout,
                    act_w13=act_w13,
                    act_w2=act_w2,
                    max_outliers=max_outliers,
                )
                slot = int(l_idx) * num_experts + int(e_idx)
                f_hi.seek(slot * layout.hi_stride_bytes)
                f_hi.write(hi_rec)
                if not hi_only:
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
                seen.add((int(l_idx), int(e_idx)))
            f_hi.flush()
            f_mid.flush()
            f_lo1.flush()
        if outlier_tensors:
            save_file(outlier_tensors, str(slab_path / "outliers.safetensors"))
        else:
            save_file({"_outlier_empty": np.zeros((0,), dtype=np.uint16)}, str(slab_path / "outliers.safetensors"))
    else:
        lo_path = slab_path / "experts_lo.bin"
        total_lo = 0 if hi_only else num_layers * num_experts * layout.lo_stride_bytes
        with open(hi_path, "wb") as f_hi, open(lo_path, "wb") as f_lo:
            f_hi.truncate(total_hi)
            f_lo.truncate(total_lo)
            for l_idx, e_idx, w13, w2 in expert_weights_iter:
                hi_rec, lo_rec = pack_single_expert_record(w13, w2, layout)
                slot = int(l_idx) * num_experts + int(e_idx)
                f_hi.seek(slot * layout.hi_stride_bytes)
                f_hi.write(hi_rec)
                if not hi_only:
                    f_lo.seek(slot * layout.lo_stride_bytes)
                    f_lo.write(lo_rec)
                seen.add((int(l_idx), int(e_idx)))
            f_hi.flush()
            f_lo.flush()

    expected_total = num_layers * num_experts
    if len(seen) != expected_total:
        raise RuntimeError(f"Incomplete expert coverage: wrote {len(seen)} of {expected_total} experts")

    clean_dense: dict[str, np.ndarray] = {}
    skipped = skipped_multimodal_count
    for k_name, arr in dense_tensors.items():
        if is_skipped_multimodal_tensor(k_name):
            skipped += 1
            continue
        clean_dense[k_name] = np.ascontiguousarray(arr)

    if clean_dense:
        save_file(flatten_dense_for_safetensors(clean_dense, kld_protect=eff_kld), str(slab_path / "dense.safetensors"))
    else:
        save_file({"_placeholder": np.zeros((1,), dtype=np.float32)}, str(slab_path / "dense.safetensors"))

    has_mtp = any("mtp" in k_name.lower() for k_name in clean_dense)
    manifest = ZMoeManifest(
        format_version=2 if eff_v2 else "zmoe-2plus2-v1",
        model_id=model_id,
        model_type=model_type,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        moe_inter_dim=moe_inter_dim,
        group_size=GROUP_SIZE,
        layout=asdict(layout),
        skipped_multimodal_tensors=skipped,
        classified_tensor_count=len(clean_dense) + expected_total * 2,
        has_native_mtp=has_mtp,
        hi_only=hi_only,
        profile=norm_prof,
        outlier_cols={"max_outliers": int(max_outliers), "total_outlier_cols": int(total_outlier_cols)}
        if eff_v2
        else None,
    )
    manifest.save(slab_path)
    return manifest


def read_safetensor_as_f32(
    st_handle: Any,
    shard_path: Path,
    key: str,
    all_keys: set[str],
    mlx_group_size: int | None = None,
) -> np.ndarray:
    """Read a safetensor slice as float32, transparently handling BF16 (`uint16` raw), Block-FP8, and MLX 4/8-bit."""
    scale_inv_key = f"{key}_scale_inv"
    if key.endswith(".weight"):
        stem = key[: -len(".weight")]
        mlx_scales = f"{stem}.scales"
        mlx_biases = f"{stem}.biases"
        if mlx_scales in all_keys and mlx_biases in all_keys:
            q_u32 = st_handle.get_tensor(key)
            sc = tensor_to_f32(st_handle, shard_path, mlx_scales)
            bi = tensor_to_f32(st_handle, shard_path, mlx_biases)
            return dequantize_mlx_packed_u32(q_u32, sc, bi, group_size_hint=mlx_group_size)
    arr = tensor_to_f32(st_handle, shard_path, key)
    if scale_inv_key in all_keys:
        sc_inv = tensor_to_f32(st_handle, shard_path, scale_inv_key)
        if arr.ndim == 2:
            return dequantize_block_fp8(arr, sc_inv)
        if arr.ndim == 3:
            return np.stack([dequantize_block_fp8(arr[e], sc_inv[e]) for e in range(arr.shape[0])], axis=0)
    return arr


def tensor_to_f32(st_handle: Any, shard_path: Path, key: str) -> np.ndarray:
    try:
        t = st_handle.get_tensor(key)
        return t.astype(np.float32)
    except (TypeError, AttributeError):
        from safetensors import safe_open as torch_safe_open

        with torch_safe_open(str(shard_path), framework="pt", device="cpu") as pt_f:
            pt_t = pt_f.get_tensor(key)
            return pt_t.to(dtype=pt_t.dtype).float().numpy()


def split_q4_u32_to_hi_lo(q4_u32: np.ndarray, *, need_lo: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    out_r, words4 = q4_u32.shape
    pair = q4_u32.reshape(out_r, words4 // 2, 2)
    w0, w1 = pair[:, :, 0], pair[:, :, 1]
    hi = np.zeros((out_r, words4 // 2), dtype=np.uint32)
    lo = np.zeros((out_r, words4 // 2), dtype=np.uint32) if need_lo else None
    for j in range(8):
        hi |= ((w0 >> (4 * j + 2)) & np.uint32(0x3)) << np.uint32(2 * j)
        hi |= ((w1 >> (4 * j + 2)) & np.uint32(0x3)) << np.uint32(16 + 2 * j)
        if lo is not None:
            lo |= ((w0 >> (4 * j)) & np.uint32(0x3)) << np.uint32(2 * j)
            lo |= ((w1 >> (4 * j)) & np.uint32(0x3)) << np.uint32(16 + 2 * j)
    return np.ascontiguousarray(hi), (np.ascontiguousarray(lo) if lo is not None else None)


def dequantize_mlx_packed_u32(
    q_u32: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    group_size_hint: int | None = None,
) -> np.ndarray:
    in_groups = scales.shape[-1]
    packed_words = q_u32.shape[-1]
    if (
        group_size_hint is not None
        and (in_groups * group_size_hint) % packed_words == 0
        and ((in_groups * group_size_hint) // packed_words) in (4, 8, 16)
    ):
        per_word = (in_groups * group_size_hint) // packed_words
        bits = 32 // per_word
    elif (packed_words * 8) % in_groups == 0 and (packed_words * 8) // in_groups == 64:
        bits, per_word = 4, 8
    elif (packed_words * 4) % in_groups == 0 and (packed_words * 4) // in_groups == 64:
        bits, per_word = 8, 4
    elif (packed_words * 8) % in_groups == 0 and (packed_words * 8) // in_groups in (32, 128):
        bits, per_word = 4, 8
    elif (packed_words * 4) % in_groups == 0:
        bits, per_word = 8, 4
    else:
        bits, per_word = 4, 8
    mask = (1 << bits) - 1
    shifts = np.arange(0, 32, bits, dtype=np.uint32)[:per_word]
    unpacked = ((q_u32[..., None].astype(np.uint32) >> shifts) & mask).astype(np.float32)
    flat = unpacked.reshape(*q_u32.shape[:-1], packed_words * per_word)
    gs = flat.shape[-1] // in_groups
    sc_rep = np.repeat(scales, gs, axis=-1)
    bi_rep = np.repeat(biases, gs, axis=-1)
    return flat * sc_rep + bi_rep


def canonicalize_dense_key(raw_key: str) -> str | None:
    k = raw_key
    for pfx in ("model.language_model.", "language_model.model.", "language_model.", "model."):
        if k.startswith(pfx):
            k = k[len(pfx) :]
            break

    if k in ("embed_tokens.weight", "norm.weight", "lm_head.weight"):
        return k
    if k.startswith("hyper_connection_mixer."):
        return k
    if k.startswith("layers."):
        parts = k.split(".")
        l_idx = parts[1]
        rest = ".".join(parts[2:])
        direct_map = {
            "input_layernorm.weight": "input_layernorm.weight",
            "post_attention_layernorm.weight": "post_attention_layernorm.weight",
            "attn_hyper_connection.hc_norm.weight": "attn_hyper_connection.hc_norm.weight",
            "attn_hyper_connection.input_mix_weight_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
            "attn_hyper_connection.input_mix_weight_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
            "attn_hyper_connection.block_inject_weight.weight": "attn_hyper_connection.block_inject_weight.weight",
            "mlp_hyper_connection.hc_norm.weight": "mlp_hyper_connection.hc_norm.weight",
            "mlp_hyper_connection.input_mix_weight_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
            "mlp_hyper_connection.input_mix_weight_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
            "mlp_hyper_connection.block_inject_weight.weight": "mlp_hyper_connection.block_inject_weight.weight",
            "self_attn.q_proj.weight": "attn.q_proj.weight",
            "self_attn.k_proj.weight": "attn.k_proj.weight",
            "self_attn.v_proj.weight": "attn.v_proj.weight",
            "self_attn.o_proj.weight": "attn.o_proj.weight",
            "self_attn.q_norm.weight": "attn.q_norm.weight",
            "self_attn.k_norm.weight": "attn.k_norm.weight",
            "self_attn.idx_q.weight": "attn.idx_q.weight",
            "self_attn.idx_k.weight": "attn.idx_k.weight",
            "self_attn.indexer.index_qk_proj.weight": "attn.indexer.index_qk_proj.weight",
            "self_attn.indexer.q_layernorm.weight": "attn.indexer.q_layernorm.weight",
            "self_attn.indexer.k_layernorm.weight": "attn.indexer.k_layernorm.weight",
            "linear_attn.in_proj.weight": "mixer.in_proj.weight",
            "linear_attn.conv1d.weight": "mixer.conv1d.weight",
            "linear_attn.norm.weight": "mixer.norm.weight",
            "linear_attn.out_proj.weight": "mixer.out_proj.weight",
            "linear_attn.dt_bias": "mixer.dt_bias",
            "linear_attn.A_log": "mixer.A_log",
            "mlp.gate.weight": "moe.router.weight",
            "mlp.gate.e_score_correction_bias": "moe.router.score_bias",
            "mlp.shared_expert_gate.weight": "moe.shared_gate.weight",
            "mlp.shared_expert.down_proj.weight": "moe.shared_w2.weight",
            "mlp.shared_experts.down_proj.weight": "moe.shared_w2.weight",
            "ple.conv1d.weight": "ple.conv1d.weight",
            "ple.key_proj.weight": "ple.key_proj.weight",
            "ple.value_proj.weight": "ple.value_proj.weight",
            "ple.norm_conv.weight": "ple.norm_conv.weight",
            "ple.norm_key.weight": "ple.norm_key.weight",
            "ple.norm_query.weight": "ple.norm_query.weight",
            "ple.ple_embedding.layer_multipliers": "ple.layer_multipliers",
            "ple.ple_embedding.ngram_heads_offsets": "ple.ngram_heads_offsets",
            "ple.ple_embedding.ngram_heads_vocab_sizes": "ple.ngram_heads_vocab_sizes",
        }
        if rest in direct_map:
            return f"layers.{l_idx}.{direct_map[rest]}"
    if k.startswith("mtp."):
        return k
    return None


def quantize_ple_rows_q4_g32(arr_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize a 2D PLE n-gram shard `[rows, hidden]` into Group-32 INT4 `(q_u32, scales_f16, biases_f16)`."""
    rows_p, hd_p = arr_f32.shape
    n_grp = hd_p // 32
    grp = arr_f32.reshape(rows_p, n_grp, 32)
    bi = grp.min(axis=-1).astype(np.float16)
    sc = np.maximum((grp.max(axis=-1) - bi.astype(np.float32)) / 15.0, 1e-6).astype(np.float16)
    q_nibble = np.clip(
        np.round((grp - bi[:, :, None].astype(np.float32)) / np.maximum(sc[:, :, None].astype(np.float32), 1e-7)),
        0,
        15,
    ).astype(np.uint32)
    q_w = q_nibble.reshape(rows_p, hd_p // 8, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    q_u32 = np.bitwise_or.reduce(q_w << shifts, axis=-1).astype(np.uint32)
    return q_u32, sc, bi


def pack_ple_q4_g32_rows(q_u32: np.ndarray, sc_f16: np.ndarray, bi_f16: np.ndarray) -> np.ndarray:
    """Pack `(q_u32, sc_f16, bi_f16)` into contiguous `[rows, row_bytes]` `uint8` rows for `ple_ngram.bin`."""
    qb = np.ascontiguousarray(q_u32, dtype=np.uint32).view(np.uint8)
    sb = np.ascontiguousarray(sc_f16, dtype=np.float16).view(np.uint8)
    bb = np.ascontiguousarray(bi_f16, dtype=np.float16).view(np.uint8)
    return np.ascontiguousarray(np.concatenate([qb, sb, bb], axis=1))


def fast_copy_slab_dir(src_slab: Path, dst_slab: Path, chunk_bytes: int = 16 * 1024 * 1024) -> None:
    """High-throughput 16 MiB sequential stream copy (ideal for Google Drive FUSE <-> local NVMe `/content`)."""
    if src_slab.resolve() == dst_slab.resolve():
        return
    dst_slab.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_slab.iterdir()):
        if item.is_dir():
            fast_copy_slab_dir(item, dst_slab / item.name, chunk_bytes=chunk_bytes)
        elif item.is_file():
            with open(item, "rb") as f_in, open(dst_slab / item.name, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=chunk_bytes)


def pull_and_build_hf_slab(
    repo_id: str,
    out_dir: str | Path,
    *,
    delete_shards_after_pack: bool = True,
    cache_dir: str | Path | None = None,
    hi_only: bool = False,
    profile: str | None = None,
    mtp_repo_id: str | None = None,
    format_version: int = 1,
    kld_dense: bool | None = None,
    max_outliers: int = 8,
) -> ZMoeManifest:
    """True shard-by-shard streaming downloader & `.zmoe` converter (`<= 1` shard temp disk overhead!)."""
    from huggingface_hub import HfApi, hf_hub_download

    from zeromoe.checkpoints.converter import convert_hf_checkpoint_to_zmoe

    norm_prof = normalize_checkpoint_profile(profile, hi_only=hi_only)
    eff_hi_only = hi_only or (norm_prof == "S")
    odir = Path(out_dir)
    slug = repo_id.strip("/").replace("/", "--") + f"-{norm_prof.lower()}"
    cached_slab = (Path(cache_dir) / f"{slug}.zmoe") if cache_dir is not None else None

    if cached_slab is not None and (cached_slab / "manifest.json").exists():
        fast_copy_slab_dir(cached_slab, odir)
        return ZMoeManifest.load(odir)

    stage_dir = odir.parent / f".stage_{odir.name}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.model_info(repo_id)
    siblings = [s.rfilename for s in info.siblings]

    meta_files = [
        fn
        for fn in siblings
        if not fn.endswith((".safetensors", ".bin", ".gguf", ".msgpack", ".h5"))
        and "visual" not in fn
        and "vision" not in fn
    ]
    for fn in meta_files:
        hf_hub_download(repo_id=repo_id, filename=fn, local_dir=str(stage_dir))

    st_shards = sorted(fn for fn in siblings if fn.endswith(".safetensors") and "visual" not in fn)
    idx_file = stage_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wm = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        needed_files = {sf for k, sf in wm.items() if not is_skipped_multimodal_tensor(k)}
        if needed_files:
            st_shards = [fn for fn in st_shards if fn in needed_files]

    if not st_shards:
        raise FileNotFoundError(f"No .safetensors shards found in {repo_id}")

    def _stream_shards():
        for idx, shard_fn in enumerate(st_shards, 1):
            print(f"[zmoe pull] Streaming shard {idx}/{len(st_shards)}: {shard_fn}", flush=True)
            local_sp: Path | None = None
            for attempt in range(3):
                try:
                    if delete_shards_after_pack:
                        dl_cache = stage_dir / ".cache"
                        if attempt > 0 and dl_cache.exists():
                            shutil.rmtree(dl_cache, ignore_errors=True)
                        local_sp = Path(hf_hub_download(repo_id=repo_id, filename=shard_fn, local_dir=str(stage_dir)))
                    else:
                        local_sp = Path(hf_hub_download(repo_id=repo_id, filename=shard_fn))
                    break
                except OSError as exc:
                    if attempt == 2:
                        raise
                    print(f"[zmoe pull] Retry {attempt + 1}/3 for {shard_fn} after {exc}", flush=True)
            assert local_sp is not None
            yield local_sp
            if delete_shards_after_pack:
                local_sp.unlink(missing_ok=True)
                dl_cache = stage_dir / ".cache"
                if dl_cache.exists():
                    shutil.rmtree(dl_cache, ignore_errors=True)

    manifest = convert_hf_checkpoint_to_zmoe(
        stage_dir,
        odir,
        model_id=repo_id,
        delete_shards_after_pack=delete_shards_after_pack,
        hi_only=eff_hi_only,
        profile=norm_prof,
        shard_iterator=_stream_shards(),
        mtp_repo_id=mtp_repo_id,
        format_version=format_version,
        kld_dense=kld_dense,
        max_outliers=max_outliers,
    )
    if delete_shards_after_pack:
        shutil.rmtree(stage_dir, ignore_errors=True)
    if cached_slab is not None:
        fast_copy_slab_dir(odir, cached_slab)
    return manifest
