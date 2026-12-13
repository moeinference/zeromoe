"""Zero-Config Coding Agent Launchers (`zmoe claude`, `zmoe codex`, `zmoe opencode`).

Ensures a local `ZeroMoE` HTTP server (`/v1` + `/v1/messages`) is listening on `--port` (reusing an
already-running server when healthy), builds the agent's exact environment variables, and launches
the coding agent subprocess with clean lifecycle teardown.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from zeromoe.model_hub import ensure_model_ready
from zeromoe.serve.raw_http import OpenAIConnectorServer

SUPPORTED_AGENTS = ("claude", "codex", "opencode")


def build_agent_env(
    agent: str,
    *,
    model: str,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> dict[str, str]:
    """Build exact environment variable overrides for `claude`, `codex`, or `opencode`."""
    ag = agent.strip().lower()
    if ag not in SUPPORTED_AGENTS:
        raise ValueError(f"Unsupported coding agent {agent!r}; expected one of {SUPPORTED_AGENTS}")
    if ag == "claude":
        return {
            "ANTHROPIC_BASE_URL": f"http://{host}:{port}",
            "ANTHROPIC_AUTH_TOKEN": "zeromoe-local",
            "ANTHROPIC_MODEL": model,
        }
    return {
        "OPENAI_BASE_URL": f"http://{host}:{port}/v1",
        "OPENAI_API_KEY": "zeromoe-local",
        "OPENAI_MODEL": model,
    }


def probe_running_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    timeout_s: float = 0.5,
) -> dict[str, Any] | None:
    """Return `/health` snapshot dict if a `ZeroMoE` HTTP server is already listening on `(host, port)`."""
    if port <= 0:
        return None
    url = f"http://{host}:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("status") == "ok":
                return data
    except (OSError, urllib.error.URLError, ValueError):
        return None
    return None


def _build_loader_namespace(slab_path: Path, cli_args: argparse.Namespace | None) -> argparse.Namespace:
    defaults: dict[str, Any] = {
        "slab": str(slab_path),
        "profile": None,
        "memory_budget_gb": None,
        "vram_budget_gb": None,
        "max_seq_len": 8192,
        "no_spec": False,
        "expert_budget": 0,
        "margin_gate_tau": 0.0,
        "top_lo_k": None,
        "mix_hbm_ratio": None,
        "tree_mode": "expert",
        "rss_skip_ratio": 0.0,
        "deterministic": False,
        "cold_ssd": False,
        "backend": None,
        "strict_int4": False,
        "nucleus": False,
        "turbo": False,
    }
    if cli_args is not None:
        for k in list(defaults.keys()):
            if k != "slab" and hasattr(cli_args, k):
                defaults[k] = getattr(cli_args, k)
    return argparse.Namespace(**defaults)


def launch_agent(
    agent: str,
    model: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    dry_run_env: bool = False,
    agent_args: list[str] | None = None,
    cli_args: argparse.Namespace | None = None,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> int:
    """Ensure local `ZeroMoE` server is active on `(host, port)` and execute the requested coding agent."""
    ag = agent.strip().lower()
    if ag not in SUPPORTED_AGENTS:
        raise ValueError(f"Unsupported coding agent {agent!r}; expected one of {SUPPORTED_AGENTS}")

    clean_args = list(agent_args or ())
    if clean_args and clean_args[0] == "--":
        clean_args = clean_args[1:]

    existing = probe_running_server(host, port)
    if dry_run_env:
        env_overrides = build_agent_env(ag, model=model, host=host, port=port)
        payload = {
            **env_overrides,
            "agent": ag,
            "binary": ag,
            "model": model,
            "host": host,
            "port": port,
            "server_reused": existing is not None,
            "extra_args": clean_args,
            "env": env_overrides,
        }
        print(json.dumps(payload, indent=2))
        return 0

    bin_path = which_fn(ag)
    if bin_path is None:
        raise FileNotFoundError(
            f"Agent binary {ag!r} was not found on PATH. Install `{ag}` first or inspect with `--dry-run-env`."
        )

    if existing is not None:
        env_overrides = build_agent_env(ag, model=model, host=host, port=port)
        proc = runner([bin_path, *clean_args], env={**os.environ, **env_overrides})
        return int(getattr(proc, "returncode", 0))

    slab_path = ensure_model_ready(
        model,
        profile=getattr(cli_args, "profile", None) if cli_args is not None else None,
        auto_calibrate=not bool(getattr(cli_args, "no_calibrate", False)) if cli_args is not None else True,
        status_cb=lambda msg: sys.stderr.write(f"[ZeroMoE] {msg}\n"),
    )
    load_ns = _build_loader_namespace(slab_path, cli_args)

    from zeromoe.cli import _load_engine_and_tok

    ready_ev = threading.Event()
    srv_box: dict[str, Any] = {}

    def _server_worker() -> None:
        try:
            engine, tok = _load_engine_and_tok(load_ns)
            httpd = OpenAIConnectorServer((host, port), engine, tok)
            srv_box["httpd"] = httpd
            srv_box["port"] = int(httpd.server_address[1])
            srv_box["model_id"] = str(engine.model.manifest.model_id)
        except BaseException as exc:
            srv_box["error"] = exc
            ready_ev.set()
            return
        ready_ev.set()
        try:
            httpd.serve_forever()
        finally:
            httpd.server_close()

    srv_thread = threading.Thread(target=_server_worker, name=f"zeromoe-{ag}-http", daemon=True)
    srv_thread.start()
    ready_ev.wait()
    if "error" in srv_box:
        raise srv_box["error"]

    httpd: OpenAIConnectorServer = srv_box["httpd"]
    eff_port = int(srv_box["port"])
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if probe_running_server(host, eff_port, timeout_s=0.25) is not None:
            break
        time.sleep(0.02)

    eff_model_name = str(srv_box["model_id"]) if Path(model).exists() else model
    env_overrides = build_agent_env(ag, model=eff_model_name, host=host, port=eff_port)
    try:
        proc = runner([bin_path, *clean_args], env={**os.environ, **env_overrides})
        return int(getattr(proc, "returncode", 0))
    finally:
        httpd.shutdown()
        srv_thread.join(timeout=3.0)


def cmd_agent_launcher(args: argparse.Namespace) -> int:
    """CLI handler for `zmoe claude`, `zmoe codex`, and `zmoe opencode`."""
    return launch_agent(
        args.agent_name,
        args.model,
        host=getattr(args, "host", "127.0.0.1"),
        port=int(getattr(args, "port", 8000)),
        dry_run_env=bool(getattr(args, "dry_run_env", False)),
        agent_args=list(getattr(args, "agent_args", None) or ()),
        cli_args=args,
    )


__all__ = ["SUPPORTED_AGENTS", "build_agent_env", "cmd_agent_launcher", "launch_agent", "probe_running_server"]
