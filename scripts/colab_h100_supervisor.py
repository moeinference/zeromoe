#!/usr/bin/env python3
"""Kernel-Resident Colab H100 Supervisor for 8-10h Preemption-Proof `ZeroMoE-Draft` Training.

Designed to execute directly inside `colab exec -s zmoe-h100-train -f scripts/colab_h100_supervisor.py`
so the Colab IPython kernel stays `BUSY` (preventing 90-minute idle disconnects), while supervising
`zeromoe.train.train_zeromoe_draft` with automatic `--resume` recovery and 60s hardware heartbeats.
"""

from __future__ import annotations

import os
import selectors
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _gpu_summary() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        return out.splitlines()[0]
    except Exception as exc:
        return f"gpu_query_err={exc}"


def _disk_free_gb(path: str = "/content") -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024.0**3), 1)


def ensure_teacher_slab(slab_dir: Path, prebuilt_repo: str) -> None:
    if (slab_dir / "manifest.json").exists() and (slab_dir / "experts_hi.bin").exists():
        # Strip any external DFlash weights so evaluation measures 100% pure standalone ZeroMoE-Draft
        for legacy in ("dflash.safetensors", "dflash_config.json"):
            lp = slab_dir / legacy
            if lp.exists():
                lp.unlink()
        print(f"[H100-Supervisor] Teacher slab already present at {slab_dir}", flush=True)
        return

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import snapshot_download

    slab_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[H100-Supervisor] Pulling pre-calibrated teacher slab {prebuilt_repo} -> {slab_dir}...", flush=True)
    t0 = time.time()
    snapshot_download(
        repo_id=prebuilt_repo,
        repo_type="model",
        local_dir=str(slab_dir),
        ignore_patterns=["dflash.safetensors", "dflash_config.json"],
    )
    print(f"[H100-Supervisor] Teacher slab downloaded in {time.time() - t0:.1f}s", flush=True)


def run_supervisor() -> int:
    sup_log = open("/content/supervisor.log", "a", encoding="utf-8")

    def _emit(msg: str, *, end: str = "\n") -> None:
        print(msg, end=end, flush=True)
        sup_log.write(msg + end)
        sup_log.flush()

    repo_root = Path(os.environ.get("ZEROMOE_REPO_DIR", "/content/zeromoe"))
    slab_dir = Path(os.environ.get("ZEROMOE_SLAB_DIR", "/content/zmoe_cache/models/qwen4-35b-a3b.zmoe"))
    ckpt_dir = Path(os.environ.get("ZEROMOE_CKPT_DIR", "/content/zmoe_draft_qwen4_v2_ckpt"))
    prebuilt_repo = os.environ.get("ZEROMOE_TEACHER_REPO", "moeinference/Qwen4-35B-A3B-zmoe")
    hf_ckpt_repo = os.environ.get("ZEROMOE_HF_CKPT_REPO", "moeinference/ZeroMoE-Draft-Qwen4-35B-v2-ckpt")
    hf_final_repo = os.environ.get("ZEROMOE_HF_FINAL_REPO", "moeinference/ZeroMoE-Draft-Qwen4-35B-A3B")
    corpus_jsonl = os.environ.get("ZEROMOE_CORPUS_JSONL", "")
    hf_corpus_repo = os.environ.get("ZEROMOE_HF_CORPUS_REPO", "moeinference/qwen4-35b-onpolicy-corpus")
    stage = os.environ.get("ZEROMOE_STAGE", "trunk")
    kill_after_min = float(os.environ.get("ZEROMOE_KILL_AFTER_MIN", "45.0"))
    min_kill_raw_tpv = float(os.environ.get("ZEROMOE_MIN_KILL_RAW_TPV", "2.5"))
    max_hours = float(os.environ.get("ZEROMOE_MAX_HOURS", "9.0"))
    max_steps = int(os.environ.get("ZEROMOE_MAX_STEPS", "28000"))
    warmup_steps = int(os.environ.get("ZEROMOE_WARMUP_STEPS", "300"))
    lr = os.environ.get("ZEROMOE_LR", "3e-4")
    ckpt_every_sec = int(os.environ.get("ZEROMOE_CKPT_EVERY_SEC", "900"))
    eval_every_sec = int(os.environ.get("ZEROMOE_EVAL_EVERY_SEC", "900"))
    seq_len = int(os.environ.get("ZEROMOE_SEQ_LEN", "2048"))
    micro_batch = int(os.environ.get("ZEROMOE_MICRO_BATCH", "2"))
    grad_accum = int(os.environ.get("ZEROMOE_GRAD_ACCUM", "4"))
    anchors_per_seq = int(os.environ.get("ZEROMOE_ANCHORS_PER_SEQ", "192"))
    student_passes = int(os.environ.get("ZEROMOE_STUDENT_PASSES", "1"))
    on_policy_every = int(os.environ.get("ZEROMOE_ON_POLICY_EVERY", "0"))
    on_policy_gen_tokens = int(os.environ.get("ZEROMOE_ON_POLICY_GEN_TOKENS", "128"))
    d_model = int(os.environ.get("ZEROMOE_D_MODEL", "2048"))
    d_ff = int(os.environ.get("ZEROMOE_D_FF", "6144"))
    n_layers = int(os.environ.get("ZEROMOE_N_LAYERS", "5"))
    n_q_heads = int(os.environ.get("ZEROMOE_N_Q_HEADS", "16"))
    fr_vocab_size = int(os.environ.get("ZEROMOE_FR_VOCAB_SIZE", "0"))
    max_restarts = int(os.environ.get("ZEROMOE_MAX_RESTARTS", "5"))

    _emit(
        f"[H100-Supervisor] Starting ZeroMoE-Draft v2 ({stage}) | GPU: {_gpu_summary()} | "
        f"Disk Free: {_disk_free_gb()} GiB | KillGate={kill_after_min:.0f}m @ raw_tpv>={min_kill_raw_tpv:.2f}"
    )
    ensure_teacher_slab(slab_dir, prebuilt_repo)

    t0 = time.monotonic()
    attempt = 0
    while attempt <= max_restarts:
        rem_hours = max(0.05, max_hours - (time.monotonic() - t0) / 3600.0)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "zeromoe.train.train_zeromoe_draft",
            "--slab-dir",
            str(slab_dir),
            "--ckpt-dir",
            str(ckpt_dir),
            "--hf-ckpt-repo",
            hf_ckpt_repo,
            "--hf-final-repo",
            hf_final_repo,
            "--teacher-profile",
            os.environ.get("ZEROMOE_TEACHER_PROFILE", "L"),
            "--stage",
            stage,
            "--kill-after-min",
            f"{kill_after_min:.2f}",
            "--min-kill-raw-tpv",
            f"{min_kill_raw_tpv:.3f}",
            "--resume",
            "--max-hours",
            f"{rem_hours:.4f}",
            "--max-steps",
            str(max_steps),
            "--warmup-steps",
            str(warmup_steps),
            "--lr",
            str(lr),
            "--seq-len",
            str(seq_len),
            "--micro-batch",
            str(micro_batch),
            "--grad-accum",
            str(grad_accum),
            "--anchors-per-seq",
            str(anchors_per_seq),
            "--student-passes-per-batch",
            str(student_passes),
            "--on-policy-every",
            str(on_policy_every),
            "--on-policy-gen-tokens",
            str(on_policy_gen_tokens),
            "--d-model",
            str(d_model),
            "--d-ff",
            str(d_ff),
            "--n-layers",
            str(n_layers),
            "--n-q-heads",
            str(n_q_heads),
            "--fr-vocab-size",
            str(fr_vocab_size),
            "--per-tap-norm",
            "--ckpt-every-sec",
            str(ckpt_every_sec),
            "--eval-every-sec",
            str(eval_every_sec),
        ]
        if corpus_jsonl:
            cmd.extend(["--corpus-jsonl", corpus_jsonl])
        if hf_corpus_repo:
            cmd.extend(["--hf-corpus-repo", hf_corpus_repo])
        if os.environ.get("ZEROMOE_SKIP_FINAL_EVAL") == "1":
            cmd.append("--skip-final-eval")
        if os.environ.get("ZEROMOE_CKPT_EVERY_STEPS"):
            cmd.extend(["--ckpt-every-steps", os.environ["ZEROMOE_CKPT_EVERY_STEPS"]])

        env = os.environ.copy()
        py_path = str(repo_root / "python")
        env["PYTHONPATH"] = f"{py_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_path

        _emit(f"[H100-Supervisor] Attempt {attempt + 1}/{max_restarts + 1}: launching trainer...")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        last_hb = time.monotonic()

        while True:
            events = sel.select(timeout=10.0)
            for key, _ in events:
                line = key.fileobj.readline()
                if line:
                    _emit(line, end="")
            now = time.monotonic()
            if now - last_hb >= 20.0:
                el_m = (now - t0) / 60.0
                _emit(f"[H100-Heartbeat | {el_m:6.1f}m] GPU: {_gpu_summary()} | DiskFree: {_disk_free_gb()} GiB")
                last_hb = now
            if proc.poll() is not None:
                rem = proc.stdout.read()
                if rem:
                    _emit(rem, end="")
                break

        sel.close()
        rc = int(proc.returncode or 0)
        if rc == 0:
            _emit("[H100-Supervisor] Training completed cleanly with exit code 0!")
            return 0

        attempt += 1
        _emit(
            f"[H100-Supervisor] Warning: trainer exited with rc={rc}; "
            f"restarting in 10s (attempt {attempt}/{max_restarts})..."
        )
        time.sleep(10.0)

    print("[H100-Supervisor] Exhausted max_restarts; exiting non-zero.", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(run_supervisor())
