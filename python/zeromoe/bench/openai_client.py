"""Zero-Dependency OpenAI `/v1/chat/completions` SSE Streaming Benchmark Client.

Measures identical wall-clock `TTFT`, `TPOT`, `decode tok/s`, and `JCT` against ANY OpenAI-compatible server:
`zmoe serve`, `mirai server` (`trymirai/uzu`), `llama-server` (`llama.cpp`), `mlx_lm.server`, or `vllm serve`.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any


@dataclass
class EndpointTurnMetrics:
    text: str
    completion_tokens: int
    prompt_tokens: int
    ttft_ms: float
    decode_ms: float
    total_ms: float
    decode_tok_s: float
    tpot_ms_p50: float


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def query_openai_chat_sse(
    endpoint_base: str,
    messages: list[dict[str, Any]],
    *,
    model_name: str | None = None,
    max_tokens: int = 128,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    timeout_s: float = 300.0,
) -> EndpointTurnMetrics:
    """Execute one streaming `POST /v1/chat/completions` call and measure exact TTFT & decode `tok/s`."""
    base = endpoint_base.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    parsed = urllib.parse.urlparse(f"{base}/chat/completions")
    is_tls = parsed.scheme == "https"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if is_tls else 80)
    path = parsed.path or "/v1/chat/completions"

    if model_name is None:
        model_name = discover_endpoint_model(base, timeout_s=min(10.0, timeout_s))

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools

    body = json.dumps(payload).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if is_tls else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    chunk_times: list[float] = []
    pieces: list[str] = []
    chunk_events = 0
    usage_comp_tokens = 0
    usage_prompt_tokens = 0

    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Endpoint HTTP {resp.status}: {err_body}")

        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = evt.get("usage")
            if isinstance(usage, dict):
                usage_comp_tokens = int(usage.get("completion_tokens") or usage_comp_tokens)
                usage_prompt_tokens = int(usage.get("prompt_tokens") or usage_prompt_tokens)

            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
            t_calls = delta.get("tool_calls")
            if txt or t_calls:
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                elif last_tok_t is not None:
                    chunk_times.append((now - last_tok_t) * 1000.0)
                last_tok_t = now
                chunk_events += 1
                if txt:
                    pieces.append(str(txt))
    finally:
        conn.close()

    t_end = time.perf_counter()
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else total_ms
    decode_ms = (
        max(1e-3, (last_tok_t - first_tok_t) * 1000.0)
        if (first_tok_t is not None and last_tok_t is not None and last_tok_t > first_tok_t)
        else max(1e-3, total_ms - ttft_ms)
    )
    comp_toks = usage_comp_tokens if usage_comp_tokens > 0 else chunk_events
    decoded_after_first = max(0, comp_toks - 1)
    tok_s = (decoded_after_first / (decode_ms / 1000.0)) if decoded_after_first > 0 else 0.0

    return EndpointTurnMetrics(
        text="".join(pieces),
        completion_tokens=comp_toks,
        prompt_tokens=usage_prompt_tokens,
        ttft_ms=round(ttft_ms, 2),
        decode_ms=round(decode_ms, 2),
        total_ms=round(total_ms, 2),
        decode_tok_s=round(tok_s, 2),
        tpot_ms_p50=round(_percentile(chunk_times, 50.0), 2),
    )


def discover_endpoint_model(v1_base: str, timeout_s: float = 5.0) -> str:
    """Query `GET /v1/models` to auto-discover the served model ID (`uzu`, `llama-server`, `vLLM`, `zmoe`)."""
    parsed = urllib.parse.urlparse(f"{v1_base.rstrip('/')}/models")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = conn_cls(parsed.hostname or "127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request("GET", parsed.path or "/v1/models")
        resp = conn.getresponse()
        if resp.status == 200:
            data = json.loads(resp.read().decode("utf-8", errors="replace")).get("data") or []
            if data and isinstance(data[0], dict) and "id" in data[0]:
                return str(data[0]["id"])
    except Exception:
        pass
    finally:
        conn.close()
    return "default"
