#!/usr/bin/env python3
"""High-Throughput Batched On-Policy `Qwen4-35B-A3B` Corpus Generator (A100/H100).

Generates 100% on-policy `Qwen4-35B-A3B` trajectories across Code (45%), Agent Tool-Use (15%),
Russian (20%), and English (20%) via batched `llama-server -np 32` (or `vLLM` if already listening),
writes `/content/qwen4_onpolicy.jsonl`, and syncs periodically to a private Hugging Face dataset.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

AGENT_TOOL_PROMPT_TEMPLATES: tuple[str, ...] = (
    "You are an autonomous coding agent. Inspect `src/{mod}.py`, explain the bug causing race conditions in `{sym}`, "
    "and write a complete fixed version with unit tests.",
    "Write a concise JSON tool call to run `pytest -q tests/test_{mod}.py`, then implement `{sym}` in Python.",
    "Refactor `{sym}` in `src/{mod}.rs` to avoid heap allocations on the hot path and show the exact diff.",
    "Write a Triton kernel `{sym}` for `{mod}` with warp-coalesced loads and a PyTorch test verifying `atol=1e-3`.",
    "Создай файл `src/{mod}.py` с реализацией `{sym}`, обработкой крайних случаев и коротким объяснением сложности.",
)
AGENT_MODS: tuple[str, ...] = (
    "kv_cache",
    "radix_tree",
    "ring_buffer",
    "moe_router",
    "async_prefetch",
    "token_bucket",
    "slab_reader",
    "cuda_graph",
    "spec_tree",
    "scheduler",
)
AGENT_SYMS: tuple[str, ...] = (
    "TieredExpertCache",
    "PrefixRadixNode",
    "LockFreeRing",
    "TopKRouter",
    "DirectArenaLoader",
    "AsyncRateLimiter",
    "EcoTruncationGate",
    "SpeculativeTreeVerifier",
    "GatedDeltaNetStep",
    "FlashDecodeKernel",
)


def _extract_user_prompt(row: dict[str, Any]) -> str:
    if "messages" in row and isinstance(row["messages"], list):
        for m in row["messages"]:
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                return m["content"].strip()
    if "conversation" in row and isinstance(row["conversation"], list):
        for m in row["conversation"]:
            if isinstance(m, dict) and m.get("role") in ("user", "human") and isinstance(m.get("content"), str):
                return m["content"].strip()
    for key in ("problem", "instruction", "prompt", "question"):
        val = row.get(key)
        if isinstance(val, str) and len(val.strip()) >= 20:
            return val.strip()
    return ""


def collect_diverse_prompts(target_count: int, seed: int = 42) -> list[tuple[str, str]]:
    """Stream `(domain, user_prompt)` tuples from Code, RU, EN, and synthetic Agentic tasks."""
    from datasets import load_dataset

    rng = random.Random(seed)
    sources = [
        ("code", 0.25, "ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train"),
        ("code", 0.25, "ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train"),
        ("prose_ru", 0.20, "Vikhrmodels/GrandMaster-PRO-MAX", None, "train"),
        ("prose_en", 0.20, "HuggingFaceH4/ultrachat_200k", None, "train_sft"),
    ]
    iters: list[tuple[str, float, Any]] = []
    for dom, wt, repo, sub, split in sources:
        try:
            ds = load_dataset(repo, sub, split=split, streaming=True)
            iters.append((dom, wt, iter(ds)))
        except Exception as exc:
            print(f"[CorpusGen] Warning: dataset {repo} unavailable ({exc})", flush=True)

    prompts: list[tuple[str, str]] = []
    seen: set[int] = set()
    agent_quota = max(200, int(target_count * 0.10))
    for i in range(agent_quota):
        tpl = AGENT_TOOL_PROMPT_TEMPLATES[i % len(AGENT_TOOL_PROMPT_TEMPLATES)]
        mod = AGENT_MODS[(i // len(AGENT_TOOL_PROMPT_TEMPLATES)) % len(AGENT_MODS)]
        sym = AGENT_SYMS[(i * 7 + 3) % len(AGENT_SYMS)]
        p = tpl.format(mod=mod, sym=sym)
        if i >= len(AGENT_TOOL_PROMPT_TEMPLATES) * len(AGENT_MODS):
            p += f" (Variant #{i}: include edge-case handling and benchmarks.)"
        prompts.append(("agent_tool", p))

    weights = [w for _, w, _ in iters]
    while len(prompts) < target_count and iters:
        idx = rng.choices(range(len(iters)), weights=weights, k=1)[0]
        dom, _w, it = iters[idx]
        try:
            row = next(it)
        except StopIteration:
            iters.pop(idx)
            weights = [w for _, w, _ in iters]
            continue
        txt = _extract_user_prompt(row)
        if not (24 <= len(txt) <= 3500):
            continue
        h = hash(txt[:256])
        if h in seen:
            continue
        seen.add(h)
        prompts.append((dom, txt))

    rng.shuffle(prompts)
    print(f"[CorpusGen] Collected {len(prompts):,} unique prompts across code/ru/en/agent", flush=True)
    return prompts


def _wait_for_server(base_url: str, timeout_s: float = 300.0) -> bool:
    t0 = time.monotonic()
    health_urls = [f"{base_url.rstrip('/')}/health", f"{base_url.rstrip('/')}/v1/models"]
    while time.monotonic() - t0 < timeout_s:
        for u in health_urls:
            try:
                with urllib.request.urlopen(u, timeout=3.0) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except Exception:
                pass
        time.sleep(2.0)
    return False


def _upload_corpus_hf(jsonl_path: Path, repo_id: str, commit_msg: str) -> None:
    if not repo_id:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(jsonl_path),
            path_in_repo="onpolicy_corpus.jsonl",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=commit_msg,
        )
        print(f"[CorpusGen-HF] Uploaded {jsonl_path.name} -> dataset:{repo_id} ({commit_msg})", flush=True)
    except Exception as exc:
        print(f"[CorpusGen-HF] Warning: upload failed ({exc})", flush=True)


async def _run_generation_pool(
    *,
    base_url: str,
    model_name: str,
    prompts: list[tuple[str, str]],
    out_path: Path,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    target_tokens: int,
    max_minutes: float,
    hf_corpus_repo: str,
    upload_every_rows: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    import aiohttp

    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = 0
    existing_tokens = 0
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    existing_rows += 1
                    try:
                        obj = json.loads(line)
                        existing_tokens += int(obj.get("total_tokens", 0))
                    except Exception:
                        pass
        print(
            f"[CorpusGen] Resuming {out_path}: {existing_rows:,} existing rows (~{existing_tokens / 1e6:.2f}M tok)",
            flush=True,
        )

    q: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
    for item in prompts[existing_rows:]:
        q.put_nowait(item)
    for _ in range(concurrency):
        q.put_nowait(None)

    t0 = time.monotonic()
    max_sec = float(max_minutes) * 60.0
    stats = {
        "rows_written": existing_rows,
        "new_rows": 0,
        "total_tokens": existing_tokens,
        "new_tokens": 0,
        "errors": 0,
    }
    write_lock = asyncio.Lock()
    stop_event = asyncio.Event()
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"

    timeout = aiohttp.ClientTimeout(total=240.0)
    connector = aiohttp.TCPConnector(limit=concurrency + 8)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        fh = out_path.open("a", encoding="utf-8")
        last_log_t = t0
        last_upload_rows = existing_rows

        async def _worker() -> None:
            nonlocal last_log_t, last_upload_rows
            while not stop_event.is_set():
                item = await q.get()
                if item is None:
                    return
                if (time.monotonic() - t0) >= max_sec or stats["total_tokens"] >= target_tokens:
                    stop_event.set()
                    return
                dom, user_txt = item
                payload: dict[str, Any] = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": user_txt}],
                    "max_tokens": int(max_tokens),
                    "temperature": float(temperature),
                    "top_p": 0.95 if temperature > 0.0 else 1.0,
                }
                if disable_thinking:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                try:
                    async with session.post(endpoint, json=payload) as resp:
                        if resp.status != 200:
                            stats["errors"] += 1
                            continue
                        data = await resp.json()
                    ch = (data.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    ans = str(msg.get("content") or "").strip()
                    if len(ans) < 32:
                        continue
                    usage = data.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens") or max(16, len(user_txt) // 4))
                    c_tok = int(usage.get("completion_tokens") or max(16, len(ans) // 4))
                    tot_tok = p_tok + c_tok
                    rec = {
                        "domain": dom,
                        "messages": [
                            {"role": "user", "content": user_txt},
                            {"role": "assistant", "content": ans},
                        ],
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": tot_tok,
                    }
                    async with write_lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        stats["rows_written"] += 1
                        stats["new_rows"] += 1
                        stats["total_tokens"] += tot_tok
                        stats["new_tokens"] += tot_tok
                        now = time.monotonic()
                        if now - last_log_t >= 20.0:
                            fh.flush()
                            el = max(1e-3, now - t0)
                            tps = stats["new_tokens"] / el
                            print(
                                f"[CorpusGen | {el / 60.0:5.1f}m] rows={stats['rows_written']:,} "
                                f"tokens={stats['total_tokens'] / 1e6:.2f}M/{target_tokens / 1e6:.1f}M "
                                f"({tps:,.0f} tok/s | err={stats['errors']})",
                                flush=True,
                            )
                            last_log_t = now
                        if (
                            hf_corpus_repo
                            and upload_every_rows > 0
                            and (stats["rows_written"] - last_upload_rows) >= upload_every_rows
                        ):
                            fh.flush()
                            last_upload_rows = stats["rows_written"]
                            await asyncio.to_thread(
                                _upload_corpus_hf,
                                out_path,
                                hf_corpus_repo,
                                f"checkpoint rows={stats['rows_written']} tokens={stats['total_tokens']}",
                            )
                        if stats["total_tokens"] >= target_tokens or (now - t0) >= max_sec:
                            stop_event.set()
                except Exception:
                    stats["errors"] += 1

        workers = [asyncio.create_task(_worker()) for _ in range(concurrency)]
        await asyncio.gather(*workers)
        fh.flush()
        fh.close()

    if hf_corpus_repo and stats["new_rows"] > 0:
        _upload_corpus_hf(
            out_path,
            hf_corpus_repo,
            f"final rows={stats['rows_written']} tokens={stats['total_tokens']}",
        )
    return stats


def _find_gguf_shards(repo_id: str, pattern_substr: str = "Q4_K_M") -> tuple[str, list[str]]:
    """Find the primary model `.gguf` shard(s) in `repo_id`, skipping `MTP/` and `mmproj`."""
    from huggingface_hub import HfApi

    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    ggufs = sorted(
        f
        for f in files
        if f.endswith(".gguf") and not f.startswith("MTP/") and "mmproj" not in f.lower() and "engram" not in f.lower()
    )
    for pat in (pattern_substr, "UD-Q4_K_M", "UD-Q4_K_XL", "UD-Q4_K_S", "Q4_K_M", "Q8_0"):
        matches = [f for f in ggufs if pat.lower() in f.lower()]
        if matches:
            # Group by parent directory so sharded models download all shards together
            first_dir = matches[0].rsplit("/", 1)[0] if "/" in matches[0] else ""
            if first_dir:
                shards = sorted(f for f in ggufs if f.startswith(first_dir + "/"))
            else:
                shards = [matches[0]]
            return shards[0], shards
    if ggufs:
        return ggufs[0], [ggufs[0]]
    raise FileNotFoundError(f"No model .gguf file found in {repo_id}")


def _ensure_llama_server(bin_path: Path, release_tag: str = "b13171") -> Path:
    if bin_path.exists():
        return bin_path
    import tarfile

    out_dir = bin_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}"
    for name in (
        f"cudart-llama-{release_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        f"llama-{release_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ):
        url = f"{base}/{name}"
        tgz = out_dir / name
        print(f"[CorpusGen] Downloading {url}...", flush=True)
        urllib.request.urlretrieve(url, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(out_dir)
        tgz.unlink(missing_ok=True)

    # Locate extracted llama-server binary (may be inside a subdir)
    if not bin_path.exists():
        found = list(out_dir.rglob("llama-server"))
        if not found:
            raise FileNotFoundError(f"llama-server binary not found under {out_dir}")
        bin_path = found[0]
    os.chmod(bin_path, 0o755)
    return bin_path


def main() -> int:
    p = argparse.ArgumentParser(description="Generate batched on-policy Qwen4-35B-A3B corpus")
    p.add_argument("--out-jsonl", default="/content/qwen4_onpolicy.jsonl")
    p.add_argument("--hf-corpus-repo", default="moeinference/qwen4-35b-onpolicy-corpus")
    p.add_argument("--server-url", default="", help="Existing OpenAI server URL; if empty, launches llama-server")
    p.add_argument("--model-name", default="Qwen4-35B-A3B")
    p.add_argument("--gguf-repo", default="unsloth/Qwen4-35B-A3B-GGUF")
    p.add_argument("--gguf-quant", default="UD-Q4_K_M")
    p.add_argument("--llama-server-bin", default="/content/llama_bin/llama-server")
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--parallel", type=int, default=24)
    p.add_argument("--ctx-size", type=int, default=49152)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--target-tokens", type=int, default=15_000_000)
    p.add_argument("--target-prompts", type=int, default=25000)
    p.add_argument("--max-minutes", type=float, default=60.0)
    p.add_argument("--upload-every-rows", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enable-thinking", action="store_true")
    args = p.parse_args()

    server_proc: subprocess.Popen[str] | None = None
    base_url = args.server_url.strip()
    try:
        if not base_url:
            os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
            from huggingface_hub import snapshot_download

            server_bin = _ensure_llama_server(Path(args.llama_server_bin))
            first_shard, all_shards = _find_gguf_shards(args.gguf_repo, args.gguf_quant)
            gguf_dir = Path("/content/qwen4_gguf")
            print(f"[CorpusGen] Downloading {len(all_shards)} GGUF shard(s): {all_shards}", flush=True)
            snapshot_download(
                repo_id=args.gguf_repo,
                repo_type="model",
                local_dir=str(gguf_dir),
                allow_patterns=all_shards,
            )
            gguf_path = str(gguf_dir / first_shard)
            env = os.environ.copy()
            lib_dirs = {str(server_bin.parent), str(Path(args.llama_server_bin).parent)}
            for p_so in Path(args.llama_server_bin).parent.rglob("*.so*"):
                lib_dirs.add(str(p_so.parent))
            env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + (
                ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
            )
            cmd = [
                str(server_bin),
                "-m",
                gguf_path,
                "--port",
                str(args.port),
                "-ngl",
                "99",
                "-np",
                str(args.parallel),
                "-c",
                str(args.ctx_size),
                "-fa",
                "on",
                "--jinja",
                "--alias",
                args.model_name,
            ]
            print(f"[CorpusGen] Launching llama-server: {' '.join(cmd)}", flush=True)
            log_fh = open("/content/llama_corpus_server.log", "w", encoding="utf-8")
            server_proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
            base_url = f"http://127.0.0.1:{args.port}"
            if not _wait_for_server(base_url, timeout_s=300.0):
                raise RuntimeError(
                    "llama-server failed to become ready within 300s; check /content/llama_corpus_server.log"
                )
            print(f"[CorpusGen] Server ready at {base_url}", flush=True)

        prompts = collect_diverse_prompts(args.target_prompts, seed=args.seed)
        stats = asyncio.run(
            _run_generation_pool(
                base_url=base_url,
                model_name=args.model_name,
                prompts=prompts,
                out_path=Path(args.out_jsonl),
                concurrency=args.parallel,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                target_tokens=args.target_tokens,
                max_minutes=args.max_minutes,
                hf_corpus_repo=args.hf_corpus_repo,
                upload_every_rows=args.upload_every_rows,
                disable_thinking=not args.enable_thinking,
            )
        )
        print(f"[CorpusGen] DONE: {json.dumps(stats)}", flush=True)
        return 0
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
