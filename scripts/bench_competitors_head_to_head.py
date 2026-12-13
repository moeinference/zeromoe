#!/usr/bin/env python3
"""Head-to-Head Competitor & Multi-Profile `.zmoe v2` Benchmark Runner (`ZeroMoE v1.0.0`).

Executes reproducible, same-hardware benchmarks for `ZeroMoE v1.0.0` (`.zmoe v2` `2+1+1` + `DFlash 2` +
`KFlash × ExpertTree` + `SMEM MonoMoE` + `ClassLruColdCache`) and `llama.cpp` (`llama-bench` CUDA / Metal,
including `-ncmoe` / `--moe-cache-mib`), emitting a single structured JSON artifact.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from zeromoe.bench_suite import run_standardized_benchmark
from zeromoe.checkpoints import ZMoeManifest, calibrate_slab_zipf, pull_and_build_hf_slab
from zeromoe.checkpoints.dflash_loader import pack_dflash_checkpoint_to_zmoe
from zeromoe.hw_profile import probe_hardware


def _run_cmd(cmd: list[str], *, timeout: float = 900.0, env: dict[str, str] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
        check=False,
    )
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def build_calibrated_v2_slab(
    hf_repo: str,
    out_dir: Path,
    *,
    mtp_repo: str | None = None,
    dflash_repo: str | None = None,
    max_outliers: int = 8,
) -> Path:
    """Build or reuse a `.zmoe v2` (`2+1+1` + `FP16` outliers + KLD INT8 dense + Zipf) slab."""
    manifest_p = out_dir / "manifest.json"
    need_build = True
    if manifest_p.exists():
        m = ZMoeManifest.load(out_dir)
        if m.numeric_format_version == 2 and (out_dir / "experts_mid.bin").exists():
            need_build = False

    if need_build:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"[v2-build] Packing {hf_repo} -> {out_dir} (.zmoe v2 2+1+1, max_outliers={max_outliers})...", flush=True)
        pull_and_build_hf_slab(
            hf_repo,
            out_dir,
            delete_shards_after_pack=True,
            hi_only=False,
            profile="M3",
            mtp_repo_id=mtp_repo,
            format_version=2,
            kld_dense=True,
            max_outliers=max_outliers,
        )

    if dflash_repo and not (out_dir / "dflash.safetensors").exists():
        print(f"[v2-build] Packing companion DFlash2 {dflash_repo} -> {out_dir}/dflash.safetensors...", flush=True)
        pack_dflash_checkpoint_to_zmoe(dflash_repo, out_dir, quantize_int4=True, delete_hf_cache=True)

    m = ZMoeManifest.load(out_dir)
    if not m.zipf_order:
        print(f"[v2-build] Running offline Zipf router calibration on {out_dir.name}...", flush=True)
        calibrate_slab_zipf(out_dir)
    return out_dir


def parse_llama_bench_json(stdout_text: str) -> list[dict[str, Any]]:
    """Parse `llama-bench -o json` output rows."""
    start = stdout_text.find("[")
    end = stdout_text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        rows = json.loads(stdout_text[start : end + 1])
    except Exception:
        return []
    parsed: list[dict[str, Any]] = []
    for r in rows:
        parsed.append(
            {
                "model_type": r.get("model_type"),
                "model_size_gib": round(float(r.get("model_size", 0)) / (1024**3), 3),
                "n_gpu_layers": r.get("n_gpu_layers"),
                "n_cpu_moe": r.get("n_cpu_moe"),
                "n_prompt": r.get("n_prompt"),
                "n_gen": r.get("n_gen"),
                "avg_ts": round(float(r.get("avg_ts", 0.0)), 2),
                "stddev_ts": round(float(r.get("stddev_ts", 0.0)), 3),
                "build_commit": r.get("build_commit"),
                "backends": r.get("backends"),
            }
        )
    return parsed


def run_llama_bench_suite(
    llama_bench_bin: Path,
    gguf_path: Path,
    *,
    ncmoe_values: list[int],
    moe_cache_mib_values: list[int] | None = None,
) -> dict[str, Any]:
    """Run `llama-bench` across Full-GPU and RAM-offload configurations on `gguf_path`."""
    env = dict(os.environ)
    bin_dir = str(llama_bench_bin.parent)
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    help_res = _run_cmd([str(llama_bench_bin), "--help"], timeout=30.0, env=env)
    supports_moe_cache = "--moe-cache-mib" in (help_res["stdout"] + help_res["stderr"])

    results: dict[str, Any] = {
        "binary": str(llama_bench_bin),
        "gguf": str(gguf_path),
        "supports_moe_cache_mib": supports_moe_cache,
        "configs": {},
    }

    base_cmd = [
        str(llama_bench_bin),
        "-m",
        str(gguf_path),
        "-ngl",
        "99",
        "-fa",
        "1",
        "-p",
        "512",
        "-n",
        "128",
        "-r",
        "3",
        "-o",
        "json",
    ]
    full_res = _run_cmd(base_cmd, timeout=600.0, env=env)
    results["configs"]["full_gpu_ngl99"] = {
        "returncode": full_res["returncode"],
        "rows": parse_llama_bench_json(full_res["stdout"]),
        "stderr_tail": full_res["stderr"][-600:],
    }

    for ncm in ncmoe_values:
        cmd = [*base_cmd, "-ncmoe", str(ncm)]
        res = _run_cmd(cmd, timeout=600.0, env=env)
        results["configs"][f"ram_offload_ncmoe_{ncm}"] = {
            "returncode": res["returncode"],
            "rows": parse_llama_bench_json(res["stdout"]),
            "stderr_tail": res["stderr"][-600:],
        }

    if supports_moe_cache and moe_cache_mib_values:
        for mib in moe_cache_mib_values:
            cmd = [*base_cmd, "-ot", "exps=CPU", "--moe-cache-mib", str(mib)]
            res = _run_cmd(cmd, timeout=600.0, env=env)
            results["configs"][f"ram_offload_moe_cache_{mib}mib"] = {
                "returncode": res["returncode"],
                "rows": parse_llama_bench_json(res["stdout"]),
                "stderr_tail": res["stderr"][-600:],
            }
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="ZeroMoE v1.0.0 Head-to-Head & .zmoe v2 Benchmark Suite")
    ap.add_argument("--work-dir", type=Path, default=Path("/workspace/zmoe_bench"))
    ap.add_argument("--json-out", type=Path, required=True)
    ap.add_argument("--llama-bench", type=Path, default=None)
    ap.add_argument("--olmoe-gguf", type=Path, default=None)
    ap.add_argument("--qwen4-gguf", type=Path, default=None)
    ap.add_argument("--skip-qwen4", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    hw = probe_hardware()
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {
            "platform": platform.platform(),
            "backend": hw.backend,
            "device_name": hw.device_name,
            "vram_gib": round(hw.vram_bytes / (1024**3), 2),
            "host_ram_gib": round(hw.host_ram_bytes / (1024**3), 2),
            "pcie_h2d_gbps": hw.pcie_h2d_gbps,
            "nvme_read_gb_s": hw.nvme_read_gb_s,
        },
        "gpu_kernel_ci": None,
        "olmoe_v2": None,
        "qwen4_v2_full_gpu": None,
        "qwen4_v2_ram_offload_12gb": None,
        "llama_cpp": {},
    }

    repo_root = Path(__file__).resolve().parents[1]
    ci_script = repo_root / "scripts" / "run_gpu_kernel_ci.py"
    if ci_script.exists():
        ci_flag = "--strict-parity" if hw.backend == "cuda" else "--cpu-self-test"
        print(f"[gate] Running {ci_script.name} {ci_flag}...", flush=True)
        ci_res = _run_cmd(["python3", str(ci_script), ci_flag], timeout=600.0)
        report["gpu_kernel_ci"] = {
            "returncode": ci_res["returncode"],
            "elapsed_s": ci_res["elapsed_s"],
            "stdout_tail": ci_res["stdout"][-2500:],
            "stderr_tail": ci_res["stderr"][-1000:],
        }
        if ci_res["returncode"] != 0:
            raise RuntimeError(f"GPU kernel CI failed:\n{ci_res['stdout']}\n{ci_res['stderr']}")

    olmoe_dir = build_calibrated_v2_slab(
        "mlx-community/OLMoE-1B-7B-0125-Instruct-4bit",
        args.work_dir / "olmoe-1b-7b-v2.zmoe",
        max_outliers=8,
    )
    print("[bench] Running ZeroMoE v1.0.0 standardized suite on OLMoE-1B-7B (.zmoe v2: L, M3, M, S)...", flush=True)
    report["olmoe_v2"] = run_standardized_benchmark(
        str(olmoe_dir),
        profiles=["L", "M3", "M", "S"],
        runs=args.runs,
        ctx_lengths=[512, 4096],
        max_new_tokens=64,
        verify_parity=True,
        tree_mode="kflash" if hw.backend == "cuda" else "expert",
    )

    if not args.skip_qwen4:
        qwen4_dir = build_calibrated_v2_slab(
            "lmstudio-community/Qwen4-35B-A3B-MLX-4bit",
            args.work_dir / "qwen4-35b-a3b-v2.zmoe",
            mtp_repo="Qwen/Qwen4-35B-A3B",
            dflash_repo="incoai/Qwen4-35B-A3B-DFlash2",
            max_outliers=8,
        )
        print("[bench] Running ZeroMoE v1.0.0 Full-GPU suite on Qwen4-35B-A3B (.zmoe v2: M3, M)...", flush=True)
        report["qwen4_v2_full_gpu"] = run_standardized_benchmark(
            str(qwen4_dir),
            profiles=["M3", "M"],
            runs=args.runs,
            ctx_lengths=[512, 4096],
            max_new_tokens=64,
            verify_parity=True,
            tree_mode="kflash" if hw.backend == "cuda" else "expert",
        )
        if hw.backend == "cuda":
            print("[bench] Running ZeroMoE v1.0.0 12 GB RAM-Offload suite on Qwen4-35B-A3B (.zmoe v2)...", flush=True)
            report["qwen4_v2_ram_offload_12gb"] = run_standardized_benchmark(
                str(qwen4_dir),
                profiles=["M3"],
                runs=args.runs,
                ctx_lengths=[512, 4096],
                max_new_tokens=64,
                verify_parity=True,
                vram_budget_gb=12.0,
                tree_mode="kflash",
            )

    if args.llama_bench and args.llama_bench.exists():
        if args.olmoe_gguf and args.olmoe_gguf.exists():
            print("[bench] Running llama-bench on OLMoE GGUF...", flush=True)
            report["llama_cpp"]["olmoe"] = run_llama_bench_suite(
                args.llama_bench,
                args.olmoe_gguf,
                ncmoe_values=[8],
                moe_cache_mib_values=[1024],
            )
        if args.qwen4_gguf and args.qwen4_gguf.exists():
            print("[bench] Running llama-bench on Qwen4-35B-A3B GGUF...", flush=True)
            report["llama_cpp"]["qwen4"] = run_llama_bench_suite(
                args.llama_bench,
                args.qwen4_gguf,
                ncmoe_values=[16, 24],
                moe_cache_mib_values=[6144, 10240],
            )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote head-to-head benchmark artifact -> {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
