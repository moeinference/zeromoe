"""Zero-dependency ANSI live telemetry monitor (`zmoe top`) for MoE Inference Lab."""

from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any

from zeromoe.hw_profile import probe_hardware
from zeromoe.model_hub import MODEL_ALIASES, list_local_slabs

# MoE Inference Lab ANSI palette (Signal Orange #F04E23 + monochrome ink)
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_ORANGE = "\033[38;5;202m"
_WHITE = "\033[97m"
_GRAY = "\033[38;5;244m"
_SPARK = "▁▂▃▄▅▆▇█"


def _bar(ratio: float, width: int = 24, *, color: str = _ORANGE) -> str:
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = int(round(clamped * width))
    return f"{color}{'█' * filled}{_GRAY}{'░' * (width - filled)}{_RESET}"


def _sparkline(values: list[float], width: int = 32) -> str:
    if not values:
        return f"{_GRAY}{'·' * width}{_RESET}"
    tail = values[-width:]
    hi = max(max(tail), 1e-6)
    chars = [_SPARK[min(len(_SPARK) - 1, int((max(0.0, v) / hi) * (len(_SPARK) - 1)))] for v in tail]
    pad = " " * max(0, width - len(chars))
    return f"{_ORANGE}{pad}{''.join(chars)}{_RESET}"


def fetch_server_metrics(url: str, *, timeout_s: float = 1.0) -> dict[str, Any] | None:
    """Poll `/v1/metrics` (fallback `/health`) from a live `zmoe serve` / `zmoe run --serve` instance."""
    base = url.rstrip("/")
    for suffix in ("/v1/metrics", "/health"):
        try:
            req = urllib.request.Request(f"{base}{suffix}", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, dict):
                        return data
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            continue
    return None


def render_top_frame(
    metrics: dict[str, Any] | None,
    *,
    url: str,
    tps_history: list[float] | None = None,
    width: int | None = None,
    local_slabs: list[dict[str, Any]] | None = None,
    hw_info: dict[str, Any] | None = None,
) -> str:
    """Render a single zero-dependency ANSI frame for `zmoe top`."""
    from zeromoe import __version__

    cols = max(68, min(110, width or shutil.get_terminal_size((88, 28)).columns))
    rule = f"{_GRAY}{'─' * cols}{_RESET}"
    lines: list[str] = [
        f"{_ORANGE}{_BOLD}■ MoE Inference Lab{_RESET} {_WHITE}{_BOLD}ZeroMoE v{__version__} Top{_RESET}  "
        f"{_DIM}({url}){_RESET}",
        rule,
    ]

    if metrics is None:
        hw = hw_info
        if hw is None:
            h = probe_hardware()
            hw = {
                "platform": h.backend,
                "device_name": h.device_name,
                "ram_gb": round(h.host_ram_bytes / (1024**3), 1),
                "vram_gb": round(h.vram_bytes / (1024**3), 1),
                "ssd_gbps": round(h.nvme_read_gb_s, 2),
            }
        slabs = local_slabs if local_slabs is not None else list_local_slabs()
        lines.append(f"{_GRAY}Status:{_RESET} {_ORANGE}OFFLINE{_RESET} — no ZeroMoE server responding at {url}")
        lines.append(
            f"{_GRAY}Host  :{_RESET} {hw.get('device_name', 'unknown')} ({hw.get('platform', '-')})  "
            f"RAM {hw.get('ram_gb', 0)} GiB  VRAM {hw.get('vram_gb', 0)} GiB  NVMe {hw.get('ssd_gbps', 0)} GB/s"
        )
        lines.append(rule)
        lines.append(f"{_BOLD}Cached local .zmoe models ({len(slabs)}):{_RESET}")
        if slabs:
            for s in slabs[:8]:
                cal = "Zipf" if s.get("calibrated") else "uncalibrated"
                mtp = "+MTP" if s.get("has_native_mtp") else ""
                lines.append(
                    f"  {_ORANGE}●{_RESET} {s['name']:<28s}  profile={s['profile']}  "
                    f"{s['layers']}L×{s['experts']}E  {s['size_gb']:5.1f} GB  [{cal}{mtp}]"
                )
        else:
            lines.append(f"  {_DIM}(none cached yet — run `zmoe run qwen3.6-35b` to pull and start){_RESET}")
        lines.append(rule)
        aliases = sorted({v.slug for v in MODEL_ALIASES.values()})
        lines.append(f"{_DIM}Quick start: `zmoe run qwen3.6-35b --serve`  |  Aliases: {', '.join(aliases)}{_RESET}")
        lines.append(f"{_DIM}Press Ctrl+C to exit.{_RESET}")
        return "\n".join(lines)

    # Online live server telemetry
    mid = metrics.get("model_id", "unknown")
    prof = metrics.get("profile", "M")
    mode = metrics.get("execution_mode", "-")
    regime = metrics.get("spec_regime", "-")
    backend = metrics.get("backend", "-")
    uptime = metrics.get("uptime_s", 0.0)
    reqs = metrics.get("requests_served", 0)
    tot_tok = metrics.get("total_tokens_generated", 0)
    last_tps = float(metrics.get("last_tok_per_sec", 0.0))
    last_ttft = float(metrics.get("last_prefill_ms", 0.0))
    last_tpv = float(metrics.get("last_tokens_per_verify", 1.0))

    t0 = int(metrics.get("tier0_hot_hits", 0))
    t1 = int(metrics.get("tier1_warm_hits", 0))
    t2 = int(metrics.get("tier2_ssd_hits", 0))
    t_tot = max(1, t0 + t1 + t2)
    r_hot, r_warm, r_ssd = t0 / t_tot, t1 / t_tot, t2 / t_tot

    rad_m = int(metrics.get("radix_matched_tokens", 0))
    rad_c = int(metrics.get("radix_computed_tokens", 0))
    rad_hit = rad_m / float(max(1, rad_m + rad_c))
    nvme_mb = float(metrics.get("nvme_bytes_read", 0)) / (1024.0**2)

    rss_gb = float(metrics.get("rss_gb", 0.0))
    vram_a = float(metrics.get("vram_allocated_gb", 0.0))
    vram_t = float(metrics.get("vram_total_gb", 0.0))

    lines.extend(
        [
            f"{_ORANGE}● LIVE{_RESET}  {_BOLD}{mid}{_RESET}  [Profile {prof} · {backend} · {mode} · {regime}]",
            f"{_GRAY}Uptime:{_RESET} {uptime:6.1f}s   {_GRAY}Requests:{_RESET} {reqs:<5d}   "
            f"{_GRAY}Tokens:{_RESET} {tot_tok:<8d}   "
            f"{_GRAY}Slots/L:{_RESET} {metrics.get('hot_4bit_slots_per_layer', 0)} Hot / "
            f"{metrics.get('warm_2bit_slots_per_layer', 0)} Warm",
            rule,
            f"{_BOLD}Throughput & Speculation{_RESET}",
            f"  Decode   : {_ORANGE}{_BOLD}{last_tps:6.2f} tok/s{_RESET}   "
            f"{_sparkline(tps_history or ([last_tps] if last_tps > 0 else []), width=28)}",
            f"  TTFT     : {last_ttft:6.1f} ms       "
            f"Tokens/Verify: {_BOLD}{last_tpv:4.2f}x{_RESET}   "
            f"Radix Prefix Hit: {_BOLD}{rad_hit * 100:5.1f}%{_RESET}",
            rule,
            f"{_BOLD}3-Tier Expert Routing & Memory{_RESET}",
            f"  Tier 0 Hot-4bit  {_bar(r_hot)} {r_hot * 100:5.1f}%  ({t0:,} hits)",
            f"  Tier 1 Warm-2bit {_bar(r_warm)} {r_warm * 100:5.1f}%  ({t1:,} hits)",
            f"  Tier 2 Cold SSD  {_bar(r_ssd)} {r_ssd * 100:5.1f}%  ({t2:,} hits · {nvme_mb:6.1f} MiB read)",
        ]
    )
    if vram_t > 0:
        lines.append(
            f"  CUDA VRAM        {_bar(vram_a / vram_t)} {vram_a:5.2f} / {vram_t:5.2f} GiB   Host RSS: {rss_gb:.2f} GiB"
        )
    else:
        lines.append(f"  Host / Unified   RSS: {_BOLD}{rss_gb:.2f} GiB{_RESET}")
    lines.append(rule)
    lines.append(f"{_DIM}Polling {url}/v1/metrics · Press Ctrl+C to exit.{_RESET}")
    return "\n".join(lines)


def run_top_loop(url: str = "http://127.0.0.1:8000", *, interval_s: float = 0.5, once: bool = False) -> int:
    """Run live `zmoe top` TUI loop (or print one frame if `once=True`)."""
    history: deque[float] = deque(maxlen=48)
    try:
        while True:
            metrics = fetch_server_metrics(url)
            if metrics is not None:
                tps = float(metrics.get("last_tok_per_sec", 0.0))
                if tps > 0:
                    history.append(tps)
            frame = render_top_frame(metrics, url=url, tps_history=list(history))
            if once:
                print(frame)
                return 0
            sys.stdout.write("\033[2J\033[H" + frame + "\n")
            sys.stdout.flush()
            time.sleep(max(0.1, float(interval_s)))
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        return 0
