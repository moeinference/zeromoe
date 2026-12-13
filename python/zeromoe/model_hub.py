"""Model alias registry, cache resolution, and one-command `zmoe run` bootstrap."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zeromoe.checkpoints import (
    ZMoeManifest,
    calibrate_slab_zipf,
    convert_gguf_to_zmoe,
    normalize_checkpoint_profile,
    pull_and_build_hf_slab,
)
from zeromoe.checkpoints.dflash_loader import pack_dflash_checkpoint_to_zmoe


@dataclass(frozen=True)
class ModelAliasSpec:
    """Curated model alias mapping a short user-friendly name to an HF repo and optimal defaults."""

    slug: str
    hf_repo: str
    mtp_repo: str | None = None
    dflash_repo: str | None = None
    zmoe_draft_repo: str | None = None
    prebuilt_zmoe_repo: str | None = None
    default_profile: str = "M"
    hi_only: bool = False
    description: str = ""


MODEL_ALIASES: dict[str, ModelAliasSpec] = {
    "qwen3.6-35b": ModelAliasSpec(
        slug="qwen3.6-35b-a3b",
        hf_repo="mlx-community/Qwen3.6-35B-A3B-4bit",
        mtp_repo="Qwen/Qwen3.6-35B-A3B",
        dflash_repo="z-lab/Qwen3.6-35B-A3B-DFlash",
        zmoe_draft_repo="moeinference/ZeroMoE-Draft-Qwen3.6-35B-A3B",
        prebuilt_zmoe_repo="moeinference/Qwen3.6-35B-A3B-zmoe",
        default_profile="M",
        description="Qwen3.6 35B-A3B coding/agent MoE (40L x 256E top-8, Eco-DFlash + NativeMTP)",
    ),
    "qwen3.6-35b-a3b": ModelAliasSpec(
        slug="qwen3.6-35b-a3b",
        hf_repo="mlx-community/Qwen3.6-35B-A3B-4bit",
        mtp_repo="Qwen/Qwen3.6-35B-A3B",
        dflash_repo="z-lab/Qwen3.6-35B-A3B-DFlash",
        zmoe_draft_repo="moeinference/ZeroMoE-Draft-Qwen3.6-35B-A3B",
        prebuilt_zmoe_repo="moeinference/Qwen3.6-35B-A3B-zmoe",
        default_profile="M",
        description="Qwen3.6 35B-A3B coding/agent MoE (40L x 256E top-8, Eco-DFlash + NativeMTP)",
    ),
    "qwen4-35b": ModelAliasSpec(
        slug="qwen4-35b-a3b",
        hf_repo="lmstudio-community/Qwen4-35B-A3B-MLX-4bit",
        mtp_repo="Qwen/Qwen4-35B-A3B",
        dflash_repo="incoai/Qwen4-35B-A3B-DFlash2",
        zmoe_draft_repo="moeinference/ZeroMoE-Draft-Qwen4-35B-A3B",
        prebuilt_zmoe_repo="moeinference/Qwen4-35B-A3B-zmoe",
        default_profile="M3",
        description="Qwen4 35B-A3B flagship coding/agent MoE (40L x 256E, GDN+QSA+HC+PLE, DFlash 2 + NativeMTP)",
    ),
    "qwen4-35b-a3b": ModelAliasSpec(
        slug="qwen4-35b-a3b",
        hf_repo="lmstudio-community/Qwen4-35B-A3B-MLX-4bit",
        mtp_repo="Qwen/Qwen4-35B-A3B",
        dflash_repo="incoai/Qwen4-35B-A3B-DFlash2",
        zmoe_draft_repo="moeinference/ZeroMoE-Draft-Qwen4-35B-A3B",
        prebuilt_zmoe_repo="moeinference/Qwen4-35B-A3B-zmoe",
        default_profile="M3",
        description="Qwen4 35B-A3B flagship coding/agent MoE (40L x 256E, GDN+QSA+HC+PLE, DFlash 2 + NativeMTP)",
    ),
    "glm4.5-air": ModelAliasSpec(
        slug="glm4.5-air",
        hf_repo="mlx-community/GLM-4.5-Air-4bit",
        mtp_repo=None,
        dflash_repo=None,
        default_profile="S",
        description="GLM-4.5-Air 106B-A12B MoE (sigmoid router + shared expert)",
    ),
    "deepseek-v3": ModelAliasSpec(
        slug="deepseek-v3",
        hf_repo="mlx-community/DeepSeek-V3-4bit",
        mtp_repo=None,
        dflash_repo=None,
        default_profile="S",
        hi_only=True,
        description="DeepSeek-V3 frontier MoE (Hi-2bit NVMe SSD ready)",
    ),
    "qwen3.8-200b": ModelAliasSpec(
        slug="qwen3.8-flash-next-200b",
        hf_repo="mlx-community/Qwen3.8-Flash-Next-4bit",
        mtp_repo=None,
        default_profile="S",
        description="Qwen3.8-Flash-Next ~200B giant (48L x 512E top-10, NVMe SSD ready)",
    ),
    "qwen3.8-flash-next": ModelAliasSpec(
        slug="qwen3.8-flash-next-200b",
        hf_repo="mlx-community/Qwen3.8-Flash-Next-4bit",
        mtp_repo=None,
        default_profile="S",
        description="Qwen3.8-Flash-Next ~200B giant (48L x 512E top-10, NVMe SSD ready)",
    ),
    "qwen3.5-397b": ModelAliasSpec(
        slug="qwen3.5-397b-a17b",
        hf_repo="mlx-community/Qwen3.5-397B-A17B-4bit",
        mtp_repo=None,
        default_profile="S",
        hi_only=True,
        description="Qwen3.5 397B-A17B frontier MoE (60L x 512E, Hi-2bit SSD)",
    ),
    "olmoe": ModelAliasSpec(
        slug="olmoe-1b-7b",
        hf_repo="mlx-community/OLMoE-1B-7B-0125-Instruct-4bit",
        mtp_repo=None,
        prebuilt_zmoe_repo="moeinference/OLMoE-1B-7B-zmoe",
        default_profile="L",
        description="OLMoE 1B-7B compact test MoE (16L x 64E top-8)",
    ),
    "olmoe-1b-7b": ModelAliasSpec(
        slug="olmoe-1b-7b",
        hf_repo="mlx-community/OLMoE-1B-7B-0125-Instruct-4bit",
        mtp_repo=None,
        prebuilt_zmoe_repo="moeinference/OLMoE-1B-7B-zmoe",
        default_profile="L",
        description="OLMoE 1B-7B compact test MoE (16L x 64E top-8)",
    ),
}


def default_models_dir() -> Path:
    """Return the local ZeroMoE slab cache directory (`$ZEROMOE_HOME/models` or `~/.cache/zeromoe/models`)."""
    override = os.environ.get("ZEROMOE_HOME")
    if override:
        return Path(override).expanduser() / "models"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "zeromoe" / "models"


def resolve_model_target(
    target: str,
    *,
    models_dir: Path | None = None,
) -> tuple[Path, ModelAliasSpec | None, str | None]:
    """Resolve a user model specifier (local `.zmoe` / `.gguf` path, alias, HF `org/repo`, or `org/repo:quant`).

    Returns `(slab_path, matched_alias, hf_or_gguf_spec)`.
    """
    raw = target.strip()
    local_p = Path(raw).expanduser()
    if local_p.exists() and (local_p / "manifest.json").exists():
        return local_p, None, None

    root = models_dir if models_dir is not None else default_models_dir()
    if local_p.is_file() and local_p.suffix.lower() == ".gguf":
        safe_stem = local_p.stem.lower()
        return root / f"{safe_stem}.zmoe", None, str(local_p)

    key = raw.lower()
    alias = MODEL_ALIASES.get(key)
    if alias is not None:
        return root / f"{alias.slug}.zmoe", alias, alias.hf_repo

    # Support Hugging Face GGUF `org/repo-GGUF:QUANT` specifiers & standard `org/model-name`
    if "/" in raw and not raw.startswith(("/", "./", "../", "~")):
        if ":" in raw:
            repo_part, quant_part = raw.split(":", 1)
            safe_name = f"{repo_part.replace('/', '__')}__{quant_part}".lower()
            return root / f"{safe_name}.zmoe", None, raw
        safe_name = raw.replace("/", "__").lower()
        return root / f"{safe_name}.zmoe", None, raw

    raise FileNotFoundError(
        f"Unknown model or missing .zmoe directory: {target!r}. "
        f"Use a local .zmoe/.gguf path, a Hugging Face repo (`org/repo[:QUANT]`), or an alias: "
        f"{', '.join(sorted(set(MODEL_ALIASES.keys())))}"
    )


def _select_gguf_repo_files(siblings: list[str], quant_tag: str | None) -> list[str]:
    ggufs = sorted(fn for fn in siblings if fn.lower().endswith(".gguf"))
    if not ggufs:
        return []
    if quant_tag:
        qt = quant_tag.strip().lower()
        matched = [fn for fn in ggufs if qt in Path(fn).name.lower()]
        if matched:
            return matched
    return ggufs


def _pull_and_build_gguf_slab(
    repo_spec: str,
    slab_path: Path,
    *,
    profile: str = "M3",
    status_cb: Any | None = None,
) -> ZMoeManifest:
    """Download/stream HF GGUF shards (`org/repo:QUANT`) into `.zmoe v2` with zero disk doubling."""
    from huggingface_hub import HfApi, hf_hub_download

    if ":" in repo_spec:
        repo_id, quant_tag = repo_spec.split(":", 1)
    else:
        repo_id, quant_tag = repo_spec, None

    info = HfApi().repo_info(repo_id=repo_id, repo_type="model")
    siblings = [s.rfilename for s in (info.siblings or [])]
    gguf_files = _select_gguf_repo_files(siblings, quant_tag)
    if not gguf_files:
        raise FileNotFoundError(f"No .gguf files matching {quant_tag!r} in {repo_id}")

    stage_dir = slab_path.parent / f".stage_gguf_{slab_path.name}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    local_paths: list[Path] = []
    try:
        for idx, fn in enumerate(gguf_files, 1):
            if status_cb is not None:
                status_cb(f"Fetching GGUF {idx}/{len(gguf_files)}: {repo_id}/{fn}...")
            lp = Path(hf_hub_download(repo_id=repo_id, filename=fn, local_dir=str(stage_dir)))
            local_paths.append(lp)
        return convert_gguf_to_zmoe(
            local_paths,
            slab_path,
            model_id=repo_spec,
            profile=profile,
            delete_gguf_after_pack=True,
        )
    finally:
        import shutil

        shutil.rmtree(stage_dir, ignore_errors=True)


def _try_download_prebuilt_zmoe(
    repo_id: str,
    slab_path: Path,
    *,
    hi_only: bool = False,
    status_cb: Any | None = None,
) -> bool:
    """Download a pre-built, calibrated `.zmoe` (v1 or v2) repository directly into `slab_path`."""
    try:
        from huggingface_hub import HfApi, snapshot_download

        info = HfApi().repo_info(repo_id=repo_id, repo_type="model")
        files = {s.rfilename for s in (info.siblings or [])}
        if not {"manifest.json", "experts_hi.bin", "dense.safetensors"}.issubset(files):
            return False
        allow = None
        if hi_only:
            # Skip downloading lo/mid/lo1 planes when user explicitly requests compact 2.5-bit Hi-only Profile S
            allow = [f for f in files if f not in ("experts_lo.bin", "experts_mid.bin", "experts_lo1.bin")]
        if status_cb is not None:
            status_cb(f"Downloading pre-calibrated .zmoe slab {repo_id} -> {slab_path}...")
        snapshot_download(repo_id=repo_id, repo_type="model", local_dir=str(slab_path), allow_patterns=allow)
        if hi_only:
            if "experts_mid.bin" in files and not (slab_path / "experts_mid.bin").exists():
                (slab_path / "experts_mid.bin").touch()
                (slab_path / "experts_lo1.bin").touch()
            elif not (slab_path / "experts_lo.bin").exists():
                (slab_path / "experts_lo.bin").touch()
        return (slab_path / "manifest.json").exists()
    except Exception:
        return False


def ensure_model_ready(
    target: str,
    *,
    profile: str | None = None,
    mtp_repo: str | None = None,
    dflash_repo: str | None = None,
    auto_calibrate: bool = True,
    models_dir: Path | None = None,
    status_cb: Any | None = None,
) -> Path:
    """Ensure a model slab exists locally (downloading pre-built `.zmoe` if available, else building & calibrating)."""
    slab_path, alias, hf_repo = resolve_model_target(target, models_dir=models_dir)
    if not (slab_path / "manifest.json").exists():
        if hf_repo is None:
            raise FileNotFoundError(f"Slab directory not found: {slab_path}")
        slab_path.parent.mkdir(parents=True, exist_ok=True)
        eff_prof = normalize_checkpoint_profile(
            profile or (alias.default_profile if alias else "M"),
            hi_only=bool(alias.hi_only) if alias else False,
        )
        want_hi_only = (eff_prof == "S") or (bool(alias.hi_only) if alias else False)
        prebuilt_candidates = [
            c for c in ((alias.prebuilt_zmoe_repo if alias else None), hf_repo) if c is not None
        ]
        downloaded_prebuilt = False
        for cand_repo in dict.fromkeys(prebuilt_candidates):
            if _try_download_prebuilt_zmoe(cand_repo, slab_path, hi_only=want_hi_only, status_cb=status_cb):
                downloaded_prebuilt = True
                break
        if not downloaded_prebuilt:
            if hf_repo.lower().endswith(".gguf") and Path(hf_repo).is_file():
                if status_cb is not None:
                    status_cb(f"Streaming local GGUF {hf_repo} -> {slab_path} (profile={eff_prof})...")
                convert_gguf_to_zmoe(hf_repo, slab_path, profile=eff_prof)
            elif ":" in hf_repo or "gguf" in hf_repo.lower():
                if status_cb is not None:
                    status_cb(f"Streaming GGUF {hf_repo} -> {slab_path} (profile={eff_prof})...")
                _pull_and_build_gguf_slab(hf_repo, slab_path, profile=eff_prof, status_cb=status_cb)
            else:
                eff_mtp = mtp_repo if mtp_repo is not None else (alias.mtp_repo if alias else None)
                if status_cb is not None:
                    status_cb(f"Pulling {hf_repo} -> {slab_path} (profile={eff_prof})...")
                pull_and_build_hf_slab(
                    hf_repo,
                    slab_path,
                    delete_shards_after_pack=True,
                    hi_only=want_hi_only,
                    profile=eff_prof,
                    mtp_repo_id=eff_mtp,
                )

    eff_zdraft = alias.zmoe_draft_repo if alias is not None else None
    has_zdraft = (slab_path / "zmoe_draft.safetensors").exists() and (slab_path / "zmoe_draft_config.json").exists()
    eff_dflash = dflash_repo if dflash_repo is not None else (alias.dflash_repo if alias else None)

    if (not has_zdraft) and eff_dflash and not (slab_path / "dflash.safetensors").exists():
        if status_cb is not None:
            status_cb(f"Packing DFlash block-diffusion drafter {eff_dflash} -> {slab_path.name}/dflash.safetensors...")
        pack_dflash_checkpoint_to_zmoe(eff_dflash, slab_path, quantize_int4=True, delete_hf_cache=True)

    if eff_zdraft and not has_zdraft and not (slab_path / "dflash.safetensors").exists():
        try:
            from huggingface_hub import hf_hub_download

            if status_cb is not None:
                status_cb(f"Checking standalone ZeroMoE-Draft {eff_zdraft}...")
            hf_hub_download(repo_id=eff_zdraft, filename="zmoe_draft_config.json", local_dir=str(slab_path))
            hf_hub_download(repo_id=eff_zdraft, filename="zmoe_draft.safetensors", local_dir=str(slab_path))
            has_zdraft = True
        except Exception:
            has_zdraft = False

    if auto_calibrate:
        manifest = ZMoeManifest.load(slab_path)
        if not manifest.zipf_order:
            if status_cb is not None:
                status_cb(f"Running one-time offline Zipf calibration on {slab_path.name}...")
            calibrate_slab_zipf(slab_path)

    return slab_path


def list_local_slabs(models_dir: Path | None = None) -> list[dict[str, Any]]:
    """List cached `.zmoe` slabs in `models_dir` with size and calibration metadata."""
    root = models_dir if models_dir is not None else default_models_dir()
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not (child / "manifest.json").exists():
            continue
        try:
            m = ZMoeManifest.load(child)
            total_b = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
            items.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "model_id": m.model_id,
                    "profile": m.profile,
                    "layers": m.num_layers,
                    "experts": m.num_experts,
                    "top_k": m.top_k,
                    "calibrated": bool(m.zipf_order),
                    "has_native_mtp": bool(m.has_native_mtp),
                    "size_gb": round(total_b / (1024**3), 2),
                }
            )
        except Exception:
            continue
    return items
